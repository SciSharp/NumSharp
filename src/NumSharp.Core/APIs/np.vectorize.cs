using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Linq.Expressions;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Text.RegularExpressions;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;

namespace NumSharp
{
    // =====================================================================================
    //  np.vectorize / np.frompyfunc — apply an arbitrary C# function element-wise (or per
    //  gufunc core sub-array) across broadcast arrays.
    //
    //  Port of NumPy 2.x numpy.vectorize (numpy/lib/_function_base_impl.py) and numpy.frompyfunc
    //  (numpy/_core/src/umath/umathmodule.c). NumPy's own structure, followed here:
    //
    //    * ELEMENT-WISE (no signature): broadcast the inputs, call pyfunc on each element-tuple,
    //      collect the results. NumPy builds a `frompyfunc` OBJECT-array ufunc and casts the
    //      result to `otypes`; we instead compose over NDExpr.Call + np.evaluate — the SAME fused
    //      single-pass NDIter kernel the library already uses (docs point vectorize users here).
    //      This is not merely faithful, it is far faster: a C# delegate call is ~1-2 ns where
    //      NumPy pays ~50-100 ns of CPython call overhead PER ELEMENT, so even this straight
    //      composition outruns NumPy 10-100x — the delegate dispatch, not the plumbing, is the
    //      cost, exactly as NumPy documents ("provided primarily for convenience, not performance;
    //      the implementation is essentially a for loop").
    //
    //    * SIGNATURE / gufunc ((m,n),(n)->(m)): call pyfunc on core SUB-ARRAYS, iterating the
    //      broadcast shape with np.ndindex — a straight composition over broadcast_to / GetData /
    //      copyto (the apply_along_axis pattern), a move-for-move port of NumPy's
    //      _vectorize_call_with_signature. The per-slice call is coarse (one per broadcast index,
    //      not per element), so there is no data-parallel kernel to emit.
    //
    //  THREE deliberate C# adaptations of NumPy's model, each a consequence of static typing
    //  (all documented on the members that expose them):
    //
    //    1. The OUTPUT DTYPE IS THE DELEGATE'S RETURN TYPE. NumPy has no static return type, so it
    //       must call pyfunc once on the first element JUST to learn the output dtype (and demands
    //       `otypes` when the input is empty, since there is no first element to probe). C# knows
    //       the return type at compile time, so `otypes` is only ever an OVERRIDE (a trailing cast),
    //       and an empty input works with no `otypes` at all — a strict improvement over NumPy,
    //       whose "cannot call `vectorize` on size 0 inputs unless `otypes` is set" error we do not
    //       reproduce for the element-wise path.
    //
    //    2. The typed shorthand needs no type-discovery call. The configurable wrapper exposes the
    //       Python callback-count and exclusion semantics through its normal typed execution engines.
    //
    //    3. `frompyfunc` produces TYPED arrays, not object arrays. NumSharp has no object dtype, so
    //       the returned callable applies the delegate with the delegate's own typed output rather
    //       than NumPy's PyObject result. Its NumPy-only surface (ufunc.reduce/accumulate/identity)
    //       has no NumSharp analog and is out of scope; `nin`/`nout` are VALIDATED against the
    //       delegate (which carries the truth) rather than defining it as they do in Python.
    // =====================================================================================

    /// <summary>
    ///     A reusable vectorized wrapper around a C# delegate — the object <see cref="np.vectorize(Delegate, DType[])"/>
    ///     and <see cref="np.frompyfunc(Delegate, int, int)"/> return, mirroring NumPy's <c>vectorize</c> class.
    ///     An element-wise instance is a thin wrapper: every closure of one lambda runs one compiled kernel, so building
    ///     one per call costs no compilation, and nothing keeps the closure alive but the wrapper.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         Two modes, fixed at construction by whether a gufunc <c>signature</c> was supplied:
    ///         <b>element-wise</b> (no signature) broadcasts the inputs and applies the delegate per element via a
    ///         single fused <see cref="NDExpr.Call(Delegate, NDExpr[])"/> pass; <b>signature</b> mode applies the
    ///         delegate to core sub-arrays, iterating the broadcast shape (one call per index, not per element).
    ///     </para>
    ///     <para>
    ///         <b>Calls.</b> With the typed shorthand the delegate runs exactly once per element of the broadcast, whatever it
    ///         returns: a <see cref="ValueTuple"/> of N components fills N arrays from the same call, so the outputs of a
    ///         generator or a counter belong together. The configurable mode can also run the type-discovery callback
    ///         on the first element. The elements are visited in the memory order of
    ///         the result, as NumPy's ufunc does: column by column over a column-major array.
    ///     </para>
    ///     <para>
    ///         <b>Ownership (signature mode).</b> The core sub-array views handed to the delegate and every array
    ///         the delegate returns stay the CALLER's: each result is copied into the output and never disposed,
    ///         because a delegate may return an array it keeps using (the core view itself, a held constant). A
    ///         delegate that ALLOCATES a fresh result per core slice therefore leaves those to a GC — run the call
    ///         inside an <see cref="NDScope"/> (yielding the outputs) when deterministic release matters. The
    ///         wrapper's own broadcast views are released before the call returns.
    ///     </para>
    /// </remarks>
    public sealed partial class Vectorized
    {
        // The wrapped user function.
        private readonly Delegate _pyfunc;

        // Output dtype override(s), or null to use the delegate's own return type(s). Length == nout
        // when non-null (validated at construction).
        private DType[] _otypes;

        // The verbatim gufunc signature string, or null for element-wise mode.
        private readonly string _signature;

        // Parsed signature core dimensions (per input / per output), null in element-wise mode.
        private readonly string[][] _inputCoreDims;
        private readonly string[][] _outputCoreDims;

        // Arity of the delegate (number of input arrays consumed).
        private readonly int _nin;

        // Number of outputs. Element-wise: the delegate's return component count (1, or the tuple
        // arity). Signature: the signature's output-argument count (which the delegate's return must
        // match at each call).
        private readonly int _nout;

        // The delegate's parameter CLR types (element-wise dtype targets); the return component CLR
        // types (one entry, or the ValueTuple's members). Used to build multi-output adapters.
        private readonly Type[] _paramTypes;
        private readonly Type[] _returnComponentTypes;

        // Multi-output element-wise mode, built at the first call: makes the delegate one call evaluates. It runs _pyfunc,
        // puts the components after the first into the arrays given, and returns the first, so that NDExpr.Call can drive it
        // like a function of one output.
        private Func<NDArray[], Delegate> _collectInto;

        // Signature-mode per-slice invoker, built once at construction. A typed direct call for the
        // common Func<NDArray,...,NDArray> single-output shapes (avoids DynamicInvoke's reflection
        // cost — measured ~0.3-1 µs/slice, the dominant signature-mode overhead); a DynamicInvoke +
        // NormalizeSignatureResult fallback for multi-output (tuple / NDArray[]) returns. Null in
        // element-wise mode.
        private readonly Func<NDArray[], NDArray[]> _signatureInvoker;

        /// <summary>The number of input arrays this callable consumes (the delegate's parameter count).</summary>
        public int nin => CurrentFunction._nin;

        /// <summary>
        ///     The number of output arrays this callable produces. For an element-wise callable this is the
        ///     delegate's return component count (1, or the arity of the returned <see cref="ValueTuple"/>); for a
        ///     signature callable it is the signature's output-argument count. Use <see cref="CallMany"/> when this
        ///     exceeds 1.
        /// </summary>
        public int nout => CurrentFunction._nout;

        /// <summary>The gufunc signature string this callable was built with, or <c>null</c> for element-wise mode.</summary>
        public string signature => _signature;

        /// <summary>
        ///     Builds the wrapper. Not called directly — reach it through <see cref="np.vectorize(Delegate, DType[])"/>,
        ///     the typed <c>np.vectorize</c> overloads, or <see cref="np.frompyfunc(Delegate, int, int)"/>.
        /// </summary>
        /// <param name="pyfunc">The user function to vectorize.</param>
        /// <param name="otypes">
        ///     Output dtype override, one per output, or <c>null</c> to use the delegate's own return type(s).
        ///     Unlike NumPy this is only ever an override cast (C# knows the return type), so it is rarely needed.
        /// </param>
        /// <param name="signature">A gufunc signature (e.g. <c>"(m,n),(n)->(m)"</c>), or <c>null</c> for element-wise mode.</param>
        /// <exception cref="ArgumentNullException"><paramref name="pyfunc"/> is null.</exception>
        /// <exception cref="ArgumentException">
        ///     A parameter of <paramref name="pyfunc"/> is <see cref="NDArray"/> but no <paramref name="signature"/>
        ///     was given (element-wise mode requires scalar element types), or a return component is not one of the
        ///     15 supported dtypes in element-wise mode.
        /// </exception>
        /// <exception cref="ValueError">
        ///     <paramref name="signature"/> is not a valid gufunc signature, its input-argument count does not match
        ///     the delegate's arity, or <paramref name="otypes"/> length does not match the output count.
        /// </exception>
        internal Vectorized(Delegate pyfunc, DType[] otypes, string signature, IEnumerable<object> excluded = null, bool? cache = null)
        {
            _pyfunc = pyfunc ?? throw new ArgumentNullException(nameof(pyfunc));
            _excluded = excluded is null ? null : new HashSet<object>(excluded);
            _probeCache = cache;

            MethodInfo mi = pyfunc.GetType().GetMethod("Invoke");
            _paramTypes = mi.GetParameters().Select(p => p.ParameterType).ToArray();
            _nin = _paramTypes.Length;
            _returnComponentTypes = ReturnComponentTypes(mi.ReturnType);

            _signature = signature;
            if (signature != null)
            {
                // Signature mode: the delegate operates on NDArray core sub-arrays and the OUTPUT
                // count comes from the signature, not the delegate's return (which may be a runtime
                // NDArray[] whose length is only known per call). Parse first so a malformed
                // signature fails before any input inspection (NumPy's construction order).
                (_inputCoreDims, _outputCoreDims) = ParseGufuncSignature(signature);
                _nout = _outputCoreDims.Length;

                if (_inputCoreDims.Length != _nin && excluded is null)
                    throw new ValueError(
                        string.Create(CultureInfo.InvariantCulture, $"vectorize signature has {_inputCoreDims.Length} input argument(s) but the delegate takes {_nin}"));

                _signatureInvoker = BuildSignatureInvoker();
            }
            else
            {
                // Element-wise mode: nout is the delegate's return component count, and every param
                // AND return component must be a supported scalar dtype (NDExpr.Call would reject an
                // NDArray element type, but the error there is opaque — give a directed one here).
                _nout = _returnComponentTypes.Length;

                for (int i = 0; i < _paramTypes.Length; i++)
                    if (_paramTypes[i] == typeof(NDArray) && !IsExcludedParameter(i))
                        throw new ArgumentException(
                            "vectorize: an NDArray parameter means the delegate takes whole sub-arrays — pass a gufunc " +
                            "signature (e.g. \"(n)->()\") to use signature mode. Element-wise mode needs scalar element types.",
                            nameof(pyfunc));

                foreach (Type rt in _returnComponentTypes)
                    if (rt.GetTypeCode() == NPTypeCode.Empty || rt == typeof(NDArray))
                        throw new ArgumentException(
                            $"vectorize: return type {rt.Name} is not one of the 15 supported element dtypes; " +
                            "a delegate returning NDArray needs a gufunc signature.",
                            nameof(pyfunc));
            }

            ValidateOutputTypes(otypes, _nout);
            _otypes = otypes;
        }

        /// <summary>
        ///     Applies the wrapper and returns the single output array. The common case: element-wise application
        ///     over broadcast <paramref name="args"/>, or one gufunc pass in signature mode.
        /// </summary>
        /// <param name="args">
        ///     The input arrays, one per <see cref="nin"/>. C# scalars convert implicitly to 0-d arrays, so
        ///     <c>vf.Call(a, 2)</c> broadcasts the scalar as NumPy's <c>vfunc(a, 2)</c> does.
        /// </param>
        /// <returns>
        ///     The result array. In element-wise mode its dtype is the delegate's return type (or <c>otypes[0]</c>
        ///     if given) and its shape is the broadcast of the inputs; in signature mode its shape is the broadcast
        ///     of the non-core dimensions plus the output core dimensions.
        /// </returns>
        /// <exception cref="ArgumentNullException"><paramref name="args"/> or any element is null.</exception>
        /// <exception cref="ArgumentException"><paramref name="args"/> length is not <see cref="nin"/>.</exception>
        /// <exception cref="InvalidOperationException">
        ///     This callable produces more than one output — use <see cref="CallMany"/> instead.
        /// </exception>
        /// <exception cref="IncorrectShapeException">The inputs do not broadcast together (message lists every operand shape, as NumPy does).</exception>
        public NDArray Call(params NDArray[] args)
        {
            return SingleOutput(CallCore(args));
        }

        /// <summary>
        ///     Applies the wrapper and returns ALL outputs, in the delegate's tuple / signature order. Use this for
        ///     a multi-output callable (<see cref="nout"/> &gt; 1); it also works for a single-output callable
        ///     (returns a length-1 array).
        /// </summary>
        /// <param name="args">The input arrays, one per <see cref="nin"/> (C# scalars convert implicitly to 0-d arrays).</param>
        /// <returns>One array per output, all of one shape and memory order: element-wise, the k-th holds the k-th component
        ///     of what each call of the delegate returned.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="args"/> or any element is null.</exception>
        /// <exception cref="ArgumentException"><paramref name="args"/> length is not <see cref="nin"/>.</exception>
        /// <exception cref="IncorrectShapeException">The inputs do not broadcast together.</exception>
        /// <exception cref="ValueError">Signature mode: the delegate returned a different number of outputs than the signature declares.</exception>
        public NDArray[] CallMany(params NDArray[] args) => CallCore(args);

        // Validates arity and dispatches to the element-wise or signature path.
        private NDArray[] RunArrayCall(NDArray[] args, DType[] outputTypes, bool? probeCache)
        {
            if (args is null) throw new ArgumentNullException(nameof(args));
            for (int i = 0; i < args.Length; i++)
                if (args[i] is null)
                    throw new ArgumentNullException(nameof(args), string.Create(CultureInfo.InvariantCulture, $"argument {i} is null"));
            if (args.Length != _nin)
                throw new ArgumentException(
                    string.Create(CultureInfo.InvariantCulture, $"vectorize: expected {_nin} input array(s), got {args.Length}."), nameof(args));

            if (_signature is not null || probeCache.HasValue && outputTypes is null)
                foreach (NDArray input in args)
                    ObjectDisposedException.ThrowIf(input.IsDisposed, input);

            if (_signature is not null)
                return CallWithSignature(args, outputTypes);
            if (probeCache.HasValue && outputTypes is null && args.Length != 0)
                ProbeFirst(args, probeCache.Value);
            return CallElementwise(args, outputTypes);
        }

        // ---------------------------------------------------------------------------------
        //  Element-wise mode — the fused NDExpr.Call fast path.
        // ---------------------------------------------------------------------------------
        private NDArray[] CallElementwise(NDArray[] args, DType[] outputTypes)
        {
            var leaves = new NDExpr[args.Length];
            for (int i = 0; i < args.Length; i++)
                leaves[i] = NDExpr.Arr(args[i]);

            // One fused pass: broadcast + per-element delegate + typed store, kernel cached by structure.
            // otypes (if any) is a trailing cast, matching NumPy's asanyarray(out, dtype).
            if (_nout == 1)
                return new[] { InOutputDtype(np.evaluate(NDExpr.Call(_pyfunc, leaves)), outputTypes?[0]) };

            // Several outputs are one pass too. The expression's value is the first component; the others are put aside as the
            // delegate returns them, in the order the pass visits the elements, which is the memory order of its result. NumPy's
            // ufunc lays all its outputs out alike, so what was put aside has only to be read in the first one's strides.
            var collectInto = _collectInto ??= BuildCollector();
            long size = 1;
            foreach (long dim in DefaultEngine.BroadcastInputDims(args))   // NumPy's refusal of shapes that do not fit
                size *= dim;
            var aside = new NDArray[_nout - 1];
            var results = new NDArray[_nout];
            bool done = false;
            try
            {
                for (int k = 0; k < aside.Length; k++)
                    aside[k] = new NDArray(_returnComponentTypes[k + 1].GetTypeCode(), new Shape(size), false);
                var first = results[0] = np.evaluate(NDExpr.Call(collectInto(aside), leaves));
                for (int k = 1; k < results.Length; k++)
                    results[k] = InMemoryOrderOf(first, aside[k - 1]);
                for (int k = 0; k < results.Length; k++)
                    results[k] = InOutputDtype(results[k], outputTypes?[k]);
                done = true;
                return results;
            }
            finally
            {
                foreach (var a in aside)
                    a?.Dispose();
                if (!done)
                    foreach (var r in results)
                        r?.Dispose();
            }
        }

        /// <summary>An output in the dtype <c>otypes</c> asks for.</summary>
        /// <param name="result">The output in the delegate's dtype; released when another array takes its place.</param>
        /// <param name="dtype">The output descriptor, or null to keep the delegate's.</param>
        /// <returns>The output, cast when its dtype is another one; a matrix stays one, as in NumPy's
        ///     <c>asanyarray(result, dtype)</c>.</returns>
        [NDScoped]
        private static NDArray InOutputDtype(NDArray result, DType dtype)
        {
            if (dtype is null || Equals(result.dtype, dtype))
                return result;
            using (result)
                return NDSubclass.ArrayWrap(result.astype(dtype), null, result, null, null);
        }

        /// <summary>The values of a flat array as an array laid out like another, and of its class.</summary>
        /// <param name="model">A dense array of any axis order, as an evaluation makes them: a matrix when an argument is
        ///     one.</param>
        /// <param name="values">As many values, in the order of <paramref name="model"/>'s memory.</param>
        /// <returns>A new array of <paramref name="model"/>'s shape and strides.</returns>
        /// <remarks>NumPy's ufunc gives every output the class of its arguments. The values are laid out over a plain view, because
        ///     library code never hands a matrix to a function of np, and the class is put on at the end.</remarks>
        [NDScoped]
        private static unsafe NDArray InMemoryOrderOf(NDArray model, NDArray values)
        {
            var result = np.empty_like(NDSubclass.PlainView(model), values.dtype);
            long bytes = values.size * values.dtypesize;
            Buffer.MemoryCopy(values.Address, result.Address, bytes, bytes);
            return NDSubclass.ArrayWrap(result, null, model, null, null);
        }

        /// <summary>Where one component of what the delegate returns is put aside.</summary>
        /// <typeparam name="TTuple">The delegate's return type.</typeparam>
        private abstract class Aside<TTuple>
        {
            /// <summary>The same component, going into an array.</summary>
            /// <param name="array">A flat array with room for one value per call.</param>
            /// <returns>A new object: the wrapper may be called by several threads, and by its own delegate.</returns>
            internal abstract Aside<TTuple> Into(NDArray array);

            /// <summary>Takes the component of one call.</summary>
            /// <param name="returned">What the delegate returned.</param>
            internal abstract void Take(in TTuple returned);
        }

        /// <summary><see cref="Aside{TTuple}"/> for a component's type.</summary>
        /// <typeparam name="TTuple">The delegate's return type.</typeparam>
        /// <typeparam name="T">The component's type.</typeparam>
        private sealed unsafe class Aside<TTuple, T> : Aside<TTuple> where T : unmanaged
        {
            private readonly Func<TTuple, T> _component;
            private T* _next;

            /// <summary>Prepares a component.</summary>
            /// <param name="component">Reads it from the tuple.</param>
            public Aside(Func<TTuple, T> component) => _component = component;

            /// <inheritdoc/>
            internal override Aside<TTuple> Into(NDArray array) => new Aside<TTuple, T>(_component) { _next = (T*)array.Address };

            /// <inheritdoc/>
            internal override void Take(in TTuple returned) => *_next++ = _component(returned);
        }

        /// <summary>Builds the maker of <see cref="_collectInto"/>.</summary>
        /// <returns>The maker. Its reflection runs here, once; making a call's delegate is a few allocations.</returns>
        /// <exception cref="NotSupportedException">The delegate takes more than four arguments.</exception>
        /// <remarks>The delegates it makes are ordinary closures: NDExpr.Call reads the dtypes off a method's parameters, calls
        ///     the method itself, and runs one kernel for all of them.</remarks>
        private Func<NDArray[], Delegate> BuildCollector()
        {
            Type tuple = _pyfunc.Method.ReturnType;
            MethodInfo collect = typeof(Vectorized).GetMethod(
                "Collect" + _paramTypes.Length, BindingFlags.NonPublic | BindingFlags.Static)
                ?? throw new NotSupportedException(
                    string.Create(CultureInfo.InvariantCulture, $"vectorize: multi-output element-wise is supported for arities 0-4, not {_paramTypes.Length}. ") +
                    "Use a gufunc signature, or split the outputs into separate single-output calls.");

            Delegate Component(int k)
            {
                ParameterExpression t = Expression.Parameter(tuple, "t");
                return Expression.Lambda(Expression.GetFuncType(tuple, _returnComponentTypes[k]), Expression.Field(t, "Item" + (k + 1)), t).Compile();
            }

            var rest = Array.CreateInstance(typeof(Aside<>).MakeGenericType(tuple), _nout - 1);
            for (int k = 1; k < _nout; k++)
                rest.SetValue(Activator.CreateInstance(typeof(Aside<,>).MakeGenericType(tuple, _returnComponentTypes[k]), Component(k)), k - 1);

            // A delegate of another type than Func, but with its signature, is called through one.
            Type func = Expression.GetFuncType(_paramTypes.Append(tuple).ToArray());
            Delegate pyfunc = func.IsInstanceOfType(_pyfunc) ? _pyfunc : Delegate.CreateDelegate(func, _pyfunc, _pyfunc.GetType().GetMethod("Invoke"));
            Type[] types = _paramTypes.Append(tuple).Append(_returnComponentTypes[0]).ToArray();
            return (Func<NDArray[], Delegate>)collect.MakeGenericMethod(types).Invoke(null, new object[] { pyfunc, Component(0), rest });
        }

        /// <summary>The components after the first, going into a call's arrays.</summary>
        /// <typeparam name="TTuple">The delegate's return type.</typeparam>
        /// <param name="rest">The components.</param>
        /// <param name="arrays">One flat array each.</param>
        /// <returns>The call's own.</returns>
        private static Aside<TTuple>[] Into<TTuple>(Aside<TTuple>[] rest, NDArray[] arrays)
        {
            var own = new Aside<TTuple>[rest.Length];
            for (int k = 0; k < own.Length; k++)
                own[k] = rest[k].Into(arrays[k]);
            return own;
        }

        /// <summary>Puts the components after the first aside.</summary>
        /// <typeparam name="TTuple">The delegate's return type.</typeparam>
        /// <typeparam name="T">The first component's type.</typeparam>
        /// <param name="returned">What the delegate returned.</param>
        /// <param name="first">Reads the first component.</param>
        /// <param name="rest">The others.</param>
        /// <returns>The first component, the value of the expression.</returns>
        private static T FirstOf<TTuple, T>(TTuple returned, Func<TTuple, T> first, Aside<TTuple>[] rest)
        {
            foreach (var component in rest)
                component.Take(in returned);
            return first(returned);
        }

        /// <summary>
        ///     The maker for a function of no argument: given one call's arrays, the delegate that the call evaluates.
        ///     <see cref="BuildCollector"/> finds it by its name.
        /// </summary>
        /// <typeparam name="TTuple">What the function returns, a tuple of the outputs.</typeparam>
        /// <typeparam name="T">The first output's type, which the evaluation returns.</typeparam>
        /// <param name="f">The function.</param>
        /// <param name="first">Reads the first output.</param>
        /// <param name="rest">The other outputs.</param>
        /// <returns>The maker. Each delegate it makes writes to arrays of its own, so a function may call its own
        ///     wrapper.</returns>
        private static Func<NDArray[], Delegate> Collect0<TTuple, T>(Func<TTuple> f, Func<TTuple, T> first, Aside<TTuple>[] rest)
            => arrays =>
            {
                var own = Into(rest, arrays);
                return (Func<T>)(() => FirstOf(f(), first, own));
            };

        /// <summary>
        ///     The maker for a function of one argument: given one call's arrays, the delegate that the call evaluates.
        ///     <see cref="BuildCollector"/> finds it by its name.
        /// </summary>
        /// <typeparam name="T1">The type of the argument.</typeparam>
        /// <typeparam name="TTuple">What the function returns, a tuple of the outputs.</typeparam>
        /// <typeparam name="T">The first output's type, which the evaluation returns.</typeparam>
        /// <param name="f">The function.</param>
        /// <param name="first">Reads the first output.</param>
        /// <param name="rest">The other outputs.</param>
        /// <returns>The maker. Each delegate it makes writes to arrays of its own, so a function may call its own
        ///     wrapper.</returns>
        private static Func<NDArray[], Delegate> Collect1<T1, TTuple, T>(Func<T1, TTuple> f, Func<TTuple, T> first, Aside<TTuple>[] rest)
            => arrays =>
            {
                var own = Into(rest, arrays);
                return (Func<T1, T>)(a => FirstOf(f(a), first, own));
            };

        /// <summary>
        ///     The maker for a function of two arguments: given one call's arrays, the delegate that the call evaluates.
        ///     <see cref="BuildCollector"/> finds it by its name.
        /// </summary>
        /// <typeparam name="T1">The type of the first argument.</typeparam>
        /// <typeparam name="T2">The type of the second argument.</typeparam>
        /// <typeparam name="TTuple">What the function returns, a tuple of the outputs.</typeparam>
        /// <typeparam name="T">The first output's type, which the evaluation returns.</typeparam>
        /// <param name="f">The function.</param>
        /// <param name="first">Reads the first output.</param>
        /// <param name="rest">The other outputs.</param>
        /// <returns>The maker. Each delegate it makes writes to arrays of its own, so a function may call its own
        ///     wrapper.</returns>
        private static Func<NDArray[], Delegate> Collect2<T1, T2, TTuple, T>(Func<T1, T2, TTuple> f, Func<TTuple, T> first, Aside<TTuple>[] rest)
            => arrays =>
            {
                var own = Into(rest, arrays);
                return (Func<T1, T2, T>)((a, b) => FirstOf(f(a, b), first, own));
            };

        /// <summary>
        ///     The maker for a function of three arguments: given one call's arrays, the delegate that the call evaluates.
        ///     <see cref="BuildCollector"/> finds it by its name.
        /// </summary>
        /// <typeparam name="T1">The type of the first argument.</typeparam>
        /// <typeparam name="T2">The type of the second argument.</typeparam>
        /// <typeparam name="T3">The type of the third argument.</typeparam>
        /// <typeparam name="TTuple">What the function returns, a tuple of the outputs.</typeparam>
        /// <typeparam name="T">The first output's type, which the evaluation returns.</typeparam>
        /// <param name="f">The function.</param>
        /// <param name="first">Reads the first output.</param>
        /// <param name="rest">The other outputs.</param>
        /// <returns>The maker. Each delegate it makes writes to arrays of its own, so a function may call its own
        ///     wrapper.</returns>
        private static Func<NDArray[], Delegate> Collect3<T1, T2, T3, TTuple, T>(Func<T1, T2, T3, TTuple> f, Func<TTuple, T> first, Aside<TTuple>[] rest)
            => arrays =>
            {
                var own = Into(rest, arrays);
                return (Func<T1, T2, T3, T>)((a, b, c) => FirstOf(f(a, b, c), first, own));
            };

        /// <summary>
        ///     The maker for a function of four arguments: given one call's arrays, the delegate that the call evaluates.
        ///     <see cref="BuildCollector"/> finds it by its name.
        /// </summary>
        /// <typeparam name="T1">The type of the first argument.</typeparam>
        /// <typeparam name="T2">The type of the second argument.</typeparam>
        /// <typeparam name="T3">The type of the third argument.</typeparam>
        /// <typeparam name="T4">The type of the fourth argument.</typeparam>
        /// <typeparam name="TTuple">What the function returns, a tuple of the outputs.</typeparam>
        /// <typeparam name="T">The first output's type, which the evaluation returns.</typeparam>
        /// <param name="f">The function.</param>
        /// <param name="first">Reads the first output.</param>
        /// <param name="rest">The other outputs.</param>
        /// <returns>The maker. Each delegate it makes writes to arrays of its own, so a function may call its own
        ///     wrapper.</returns>
        private static Func<NDArray[], Delegate> Collect4<T1, T2, T3, T4, TTuple, T>(Func<T1, T2, T3, T4, TTuple> f, Func<TTuple, T> first, Aside<TTuple>[] rest)
            => arrays =>
            {
                var own = Into(rest, arrays);
                return (Func<T1, T2, T3, T4, T>)((a, b, c, d) => FirstOf(f(a, b, c, d), first, own));
            };

        // ---------------------------------------------------------------------------------
        //  Signature (gufunc) mode — port of NumPy's _vectorize_call_with_signature.
        // ---------------------------------------------------------------------------------
        private NDArray[] CallWithSignature(NDArray[] args, DType[] outputTypes)
        {
            // 1. Broadcast + core dimensions: split each arg into leading (broadcast) and trailing
            //    (core) dims, record core-dim sizes, broadcast the leading parts together.
            (long[] broadcastShape, Dictionary<string, long> dimSizes) = ParseInputDimensions(args, _inputCoreDims);

            // 2. Broadcast each input to broadcastShape + its own core shape.
            long[][] inputShapes = CalculateShapes(broadcastShape, dimSizes, _inputCoreDims);
            var bargs = new NDArray[args.Length];
            try
            {
                for (int i = 0; i < args.Length; i++)
                    bargs[i] = np.broadcast_to(args[i], new Shape(inputShapes[i], copy: false));

                NDArray[] outputs = null;
                // Byte size of one broadcast-index slot per output (product of that output's core dims x
                // itemsize), computed once the outputs exist. ndindex walks broadcastShape in C-order and
                // each output is laid out broadcastShape ++ coreShape (also C-order), so the k-th slice is
                // exactly the k-th contiguous slot — WriteSignatureSlot blits straight into it, skipping
                // copyto's per-call broadcast/cast setup (measured the dominant per-slice cost). This is
                // the same contiguous-slot trick NumPy's own apply_along_axis uses.
                long[] slotBytes = null;
                long k = 0;   // C-order slice counter == flat index over the broadcast dimensions

                // Reused per-iteration scratch: the index buffer (filled from the allocation-free AsSpans
                // stream — GetData never retains it) and the core-args array (a container of transient
                // views). Reusing both keeps the hot loop from allocating a long[] and an NDArray[] per
                // slice; only the input sub-array views themselves are unavoidably fresh each step.
                long[] idxBuf = broadcastShape.Length == 0 ? Array.Empty<long>() : new long[broadcastShape.Length];
                var coreArgs = new NDArray[bargs.Length];

                // 3. Iterate the broadcast index space; each step hands the delegate the core sub-arrays.
                foreach (ReadOnlySpan<long> index in np.ndindex(broadcastShape).AsSpans())
                {
                    index.CopyTo(idxBuf);
                    for (int i = 0; i < bargs.Length; i++)
                        coreArgs[i] = bargs[i].GetData(idxBuf);   // index the leading dims → core sub-array

                    NDArray[] results = _signatureInvoker(coreArgs);
                    if (results.Length != _nout)
                        throw new ValueError(
                            string.Create(CultureInfo.InvariantCulture, $"wrong number of outputs from pyfunc: expected {_nout}, got {results.Length}"));

                    // The FIRST result fixes any new output core-dim sizes (e.g. k in (n),(m)->(k)) and,
                    // with otypes absent, the output dtypes — so allocate the outputs here, once.
                    if (outputs is null)
                    {
                        for (int j = 0; j < _nout; j++)
                            UpdateDimSizes(dimSizes, results[j], _outputCoreDims[j]);
                        outputs = CreateArrays(broadcastShape, dimSizes, _outputCoreDims, outputTypes, results);

                        slotBytes = new long[_nout];
                        for (int j = 0; j < _nout; j++)
                        {
                            long coreSize = 1;
                            foreach (string d in _outputCoreDims[j]) coreSize *= dimSizes[d];
                            slotBytes[j] = coreSize * outputs[j].dtypesize;
                        }
                    }

                    for (int j = 0; j < _nout; j++)
                        WriteSignatureSlot(outputs[j], idxBuf, k, results[j], slotBytes[j]);

                    k++;
                }

                // 4. Never called (a broadcast dimension was 0): NumPy needs otypes to know the dtype and
                //    cannot invent an unknown output core dim without running the function.
                if (outputs is null)
                {
                    if (outputTypes is null)
                        throw new ValueError(
                            "cannot call `vectorize` on size 0 inputs unless `otypes` is set");
                    foreach (string[] dims in _outputCoreDims)
                        foreach (string dim in dims)
                            if (!dimSizes.ContainsKey(dim))
                                throw new ValueError(
                                    "cannot call `vectorize` with a signature including new output dimensions on size 0 inputs");
                    outputs = CreateArrays(broadcastShape, dimSizes, _outputCoreDims, outputTypes, results: null);
                }

                return outputs;
            }
            finally
            {
                // The broadcast views are this method's own (broadcast_to always returns a NEW view) and are
                // never handed to the delegate — the per-slice core views are re-wrapped from them — so they
                // are released on every path, the delegate throwing included. The core views and whatever the
                // delegate returns stay the caller's (see the class remarks on ownership).
                foreach (var b in bargs)
                    b?.Dispose();
            }
        }

        // Writes one gufunc result into its C-order slot. The blit fast path handles the common case
        // (result matches the slot verbatim — same dtype, contiguous, exact core size, output fits a
        // Span): a raw byte copy into the k-th contiguous block, no copyto. Everything else — a
        // differently-shaped result NumPy would broadcast, a strided/cast result, or an output too
        // large for a 32-bit Span — falls back to NumPy's `output[index] = result` (broadcast + cast).
        private static void WriteSignatureSlot(NDArray output, long[] index, long k, NDArray result, long slotBytes)
        {
            if (output.nbytes <= int.MaxValue
                && result.dtype == output.dtype
                && result.Shape.IsContiguous
                && result.size * result.dtypesize == slotBytes)
            {
                Span<byte> dst = output.Unsafe.Bytes();
                result.Unsafe.ReadOnlyBytes().CopyTo(dst.Slice((int)(k * slotBytes), (int)slotBytes));
                return;
            }
            np.copyto(output.GetData(index), result, casting: "unsafe");
        }

        // ---- signature helpers (ports of the NumPy _function_base_impl.py helpers) ----

        // Port of _parse_input_dimensions: records/validates core-dim sizes and broadcasts the
        // leading (non-core) shapes together into the common broadcast shape.
        private static (long[] broadcastShape, Dictionary<string, long> dimSizes) ParseInputDimensions(
            NDArray[] args, string[][] inputCoreDims)
        {
            var dimSizes = new Dictionary<string, long>();
            var leadingShapes = new Shape[args.Length];
            for (int i = 0; i < args.Length; i++)
            {
                UpdateDimSizes(dimSizes, args[i], inputCoreDims[i]);
                long[] dims = args[i].Shape.dimensions;
                int lead = dims.Length - inputCoreDims[i].Length;   // # of broadcast (non-core) dims
                var leading = new long[lead];
                Array.Copy(dims, 0, leading, 0, lead);
                leadingShapes[i] = new Shape(leading, copy: false);
            }
            // broadcast_shapes is NumPy's _broadcast_shape over the non-core leading shapes. A 0-d
            // result (all inputs entirely core) exposes a null/empty dimension array — normalize to
            // an empty long[] so np.ndindex() yields exactly one (empty) index, matching NumPy.
            long[] broadcastShape = np.broadcast_shapes(leadingShapes).dimensions ?? Array.Empty<long>();
            return (broadcastShape, dimSizes);
        }

        // Port of _update_dim_sizes: reads the trailing core dims off `arg`, checking each named
        // dimension is consistent with sizes already seen.
        private static void UpdateDimSizes(Dictionary<string, long> dimSizes, NDArray arg, string[] coreDims)
        {
            if (coreDims.Length == 0) return;

            long[] dims = arg.Shape.dimensions;
            if (dims.Length < coreDims.Length)
                throw new ValueError(
                    string.Create(CultureInfo.InvariantCulture, $"{dims.Length}-dimensional argument does not have enough dimensions for all core dimensions ({string.Join(", ", coreDims)})"));

            int start = dims.Length - coreDims.Length;
            for (int d = 0; d < coreDims.Length; d++)
            {
                long size = dims[start + d];
                string name = coreDims[d];
                if (dimSizes.TryGetValue(name, out long existing))
                {
                    if (size != existing)
                        throw new ValueError(
                            string.Create(CultureInfo.InvariantCulture, $"inconsistent size for core dimension '{name}': {size} vs {existing}"));
                }
                else
                {
                    dimSizes[name] = size;
                }
            }
        }

        // Port of _calculate_shapes: broadcastShape ++ [dimSizes[d] for d in coreDims], per operand.
        private static long[][] CalculateShapes(long[] broadcastShape, Dictionary<string, long> dimSizes, string[][] coreDimsList)
        {
            var shapes = new long[coreDimsList.Length][];
            for (int i = 0; i < coreDimsList.Length; i++)
            {
                string[] core = coreDimsList[i];
                var shape = new long[broadcastShape.Length + core.Length];
                Array.Copy(broadcastShape, 0, shape, 0, broadcastShape.Length);
                for (int d = 0; d < core.Length; d++)
                    shape[broadcastShape.Length + d] = dimSizes[core[d]];
                shapes[i] = shape;
            }
            return shapes;
        }

        /// <summary>
        ///     NumPy's <c>_create_arrays</c> (<c>numpy/lib/_function_base_impl.py</c>): one output per output-core-dim group,
        ///     shaped as the broadcast shape plus the group's core dimensions. With <paramref name="results"/> given an absent
        ///     otype takes that result's dtype (<c>empty_like(result, dtype, shape=...)</c>); otherwise the otypes supply them.
        /// </summary>
        /// <param name="broadcastShape">The loop dimensions every output starts with.</param>
        /// <param name="dimSizes">The core dimension sizes by name.</param>
        /// <param name="outputCoreDims">Each output's core dimension names.</param>
        /// <param name="dtypes">The otypes (an entry may be null when <paramref name="results"/> is given), or null.</param>
        /// <param name="results">The first call's results whose dtypes an absent otype takes, or null for the size-0 path.</param>
        /// <returns>The uninitialized output arrays.</returns>
        /// <remarks>empty_like's shape is passed by name: NumPy's positional order puts <c>order</c> before it.</remarks>
        private static NDArray[] CreateArrays(long[] broadcastShape, Dictionary<string, long> dimSizes,
            string[][] outputCoreDims, DType[] dtypes, NDArray[] results)
        {
            long[][] shapes = CalculateShapes(broadcastShape, dimSizes, outputCoreDims);
            var arrays = new NDArray[shapes.Length];
            for (int j = 0; j < shapes.Length; j++)
            {
                DType dtype = dtypes?[j];
                arrays[j] = results != null
                    ? np.empty_like(results[j], dtype, shape: new Shape(shapes[j], copy: false))
                    : np.empty(new Shape(shapes[j], copy: false), dtype);   // size-0 path: dtype is otypes[j], never null
            }
            return arrays;
        }

        /// <summary>
        ///     Builds the signature mode's per-slice invoker once (see the field's remarks): the typed delegate shapes (one to
        ///     three <see cref="NDArray"/> arguments, one <see cref="NDArray"/> result) are called directly; any other shape
        ///     (a multi-output tuple or <see cref="NDArray"/>[] result, four or more core arguments) boxes its arguments and
        ///     goes through <see cref="Delegate.DynamicInvoke"/>, whose <see cref="TargetInvocationException"/> is unwrapped
        ///     so the caller sees exactly what the function threw, as NumPy's vectorize propagates it (parity QA-43).
        /// </summary>
        /// <returns>The invoker: the core slices in, the function's outputs (normalized to an <see cref="NDArray"/>[]) out.</returns>
        /// <remarks>The invoker rethrows the function's own exception with its original stack trace
        ///     (<see cref="ExceptionDispatchInfo"/>); a null or unrecognized result raises the ValueError of
        ///     <see cref="NormalizeSignatureResult"/>.</remarks>
        private Func<NDArray[], NDArray[]> BuildSignatureInvoker()
        {
            switch (_pyfunc)
            {
                case Func<NDArray, NDArray> f:
                    return a => new[] { f(a[0]) };
                case Func<NDArray, NDArray, NDArray> f:
                    return a => new[] { f(a[0], a[1]) };
                case Func<NDArray, NDArray, NDArray, NDArray> f:
                    return a => new[] { f(a[0], a[1], a[2]) };
                default:
                    // Multi-output (tuple / NDArray[]) or an arity beyond the typed cases: reflect.
                    return a =>
                    {
                        var boxed = new object[a.Length];
                        for (int i = 0; i < a.Length; i++)
                            boxed[i] = a[i];
                        object raw;
                        try
                        {
                            raw = _pyfunc.DynamicInvoke(boxed);
                        }
                        catch (TargetInvocationException e) when (e.InnerException is not null)
                        {
                            // NumPy's vectorize propagates the function's own exception: drop reflection's wrapper and
                            // rethrow the inner exception with its original stack (parity QA-43).
                            ExceptionDispatchInfo.Capture(e.InnerException).Throw();
                            throw;   // unreachable: Throw() never returns, but the path must end for the compiler
                        }
                        return NormalizeSignatureResult(raw);
                    };
            }
        }

        // Normalizes a signature-mode delegate result (NDArray, NDArray[], or a ValueTuple of
        // NDArrays) into a flat NDArray[] so the loop can index each output uniformly.
        private static NDArray[] NormalizeSignatureResult(object raw)
        {
            switch (raw)
            {
                case null:
                    throw new ValueError("vectorize: pyfunc returned null");
                case NDArray single:
                    return new[] { single };
                case NDArray[] many:
                    return many;
                case ITuple tuple:
                    var arr = new NDArray[tuple.Length];
                    for (int i = 0; i < tuple.Length; i++)
                        arr[i] = tuple[i] as NDArray
                            ?? throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"vectorize: pyfunc tuple element {i} is not an NDArray"));
                    return arr;
                default:
                    throw new ValueError(
                        $"vectorize: pyfunc returned {raw.GetType().Name}; signature-mode functions must return NDArray, NDArray[], or a tuple of NDArray");
            }
        }

        // ---- gufunc signature grammar (port of _parse_gufunc_signature + its regexes) ----

        // NumPy's _DIMENSION_NAME=\w+, _CORE_DIMENSION_LIST=(?:\w+(?:,\w+)*)?, _ARGUMENT=\(list\),
        // _ARGUMENT_LIST=arg(?:,arg)*, _SIGNATURE=^args->args$. Whitespace is stripped before matching.
        private const string CoreDimList = @"(?:\w+(?:,\w+)*)?";
        private static readonly Regex SignatureRegex = new(
            $@"^\({CoreDimList}\)(?:,\({CoreDimList}\))*->\({CoreDimList}\)(?:,\({CoreDimList}\))*$",
            RegexOptions.Compiled);
        private static readonly Regex ArgumentRegex = new(@"\([^)]*\)", RegexOptions.Compiled);
        private static readonly Regex DimNameRegex = new(@"\w+", RegexOptions.Compiled);

        /// <summary>
        ///     Parses a gufunc signature such as <c>"(m,n),(n)->(m)"</c> into per-input and per-output core
        ///     dimension-name lists — the port of NumPy's <c>_parse_gufunc_signature</c>.
        /// </summary>
        /// <param name="signature">The signature string; whitespace anywhere is ignored.</param>
        /// <returns>A pair of jagged arrays: the input arguments' core dims and the output arguments' core dims.</returns>
        /// <exception cref="ValueError">The string is not a valid gufunc signature.</exception>
        private static (string[][] inputs, string[][] outputs) ParseGufuncSignature(string signature)
        {
            string s = Regex.Replace(signature, @"\s+", "");
            if (!SignatureRegex.IsMatch(s))
                throw new ValueError($"not a valid gufunc signature: {signature}");

            int arrow = s.IndexOf("->", StringComparison.Ordinal);
            return (ParseArgList(s.Substring(0, arrow)), ParseArgList(s.Substring(arrow + 2)));

            static string[][] ParseArgList(string argList)
            {
                MatchCollection argMatches = ArgumentRegex.Matches(argList);
                var res = new string[argMatches.Count][];
                for (int i = 0; i < argMatches.Count; i++)
                {
                    MatchCollection dims = DimNameRegex.Matches(argMatches[i].Value);
                    var names = new string[dims.Count];
                    for (int d = 0; d < dims.Count; d++)
                        names[d] = dims[d].Value;
                    res[i] = names;
                }
                return res;
            }
        }

        // Splits a delegate return type into its output component CLR types: the whole type for a
        // scalar return, or the ValueTuple's members for a tuple return (arity 2-7).
        private static Type[] ReturnComponentTypes(Type returnType)
        {
            if (returnType.IsGenericType)
            {
                Type def = returnType.GetGenericTypeDefinition();
                if (def == typeof(ValueTuple<,>) || def == typeof(ValueTuple<,,>) ||
                    def == typeof(ValueTuple<,,,>) || def == typeof(ValueTuple<,,,,>) ||
                    def == typeof(ValueTuple<,,,,,>) || def == typeof(ValueTuple<,,,,,,>))
                    return returnType.GetGenericArguments();
            }
            return new[] { returnType };
        }
    }

    public static partial class np
    {
        // =================================================================================
        //  np.vectorize — element-wise (typed delegate → Func) fast-path overloads.
        //
        //  Each returns a Func<NDArray,...,NDArray> so the result reads exactly like NumPy's
        //  vfunc(a, b): the returned delegate wraps ONE reusable Vectorized (built here), so
        //  repeated calls reuse a single compiled fused kernel. otypes (rarely needed in C#,
        //  since the return type IS the dtype) casts the result.
        // =================================================================================

        /// <summary>
        ///     Vectorizes a one-argument scalar function into a broadcasting element-wise operation. The returned
        ///     delegate reads like NumPy's <c>vfunc(a)</c>: apply it to an array of any layout and it returns a fresh
        ///     array of <typeparamref name="TR"/> whose shape is the input's.
        /// </summary>
        /// <typeparam name="T1">The element type the function consumes; inputs are cast to it (NEP50 at the edge).</typeparam>
        /// <typeparam name="TR">The element type the function returns; the result array's dtype (unless <paramref name="otypes"/> overrides).</typeparam>
        /// <param name="pyfunc">The per-element function.</param>
        /// <param name="otypes">Optional single output-dtype override (a trailing cast); usually unnecessary since <typeparamref name="TR"/> already fixes the dtype.</param>
        /// <returns>A delegate applying <paramref name="pyfunc"/> element-wise across a broadcast input.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="pyfunc"/> is null.</exception>
        /// <exception cref="ArgumentException"><typeparamref name="TR"/> is not one of the 15 supported dtypes.</exception>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.vectorize.html</remarks>
        public static Func<NDArray, NDArray> vectorize<T1, TR>(Func<T1, TR> pyfunc, DType[] otypes = null)
        {
            var v = new Vectorized(pyfunc, otypes, signature: null);
            return a => v.Call(a);
        }

        /// <summary>
        ///     Vectorizes a two-argument scalar function into a broadcasting element-wise operation. The two inputs
        ///     broadcast together (NumPy rules); the returned delegate reads like <c>vfunc(a, b)</c>.
        /// </summary>
        /// <typeparam name="T1">First argument's element type.</typeparam>
        /// <typeparam name="T2">Second argument's element type.</typeparam>
        /// <typeparam name="TR">Return element type (the result dtype unless <paramref name="otypes"/> overrides).</typeparam>
        /// <param name="pyfunc">The per-element function.</param>
        /// <param name="otypes">Optional single output-dtype override.</param>
        /// <returns>A delegate applying <paramref name="pyfunc"/> element-wise across the broadcast of its two inputs.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="pyfunc"/> is null.</exception>
        /// <exception cref="ArgumentException"><typeparamref name="TR"/> is not one of the 15 supported dtypes.</exception>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.vectorize.html</remarks>
        public static Func<NDArray, NDArray, NDArray> vectorize<T1, T2, TR>(Func<T1, T2, TR> pyfunc, DType[] otypes = null)
        {
            var v = new Vectorized(pyfunc, otypes, signature: null);
            return (a, b) => v.Call(a, b);
        }

        /// <summary>
        ///     Vectorizes a three-argument scalar function into a broadcasting element-wise operation (all three
        ///     inputs broadcast together).
        /// </summary>
        /// <typeparam name="T1">First argument's element type.</typeparam>
        /// <typeparam name="T2">Second argument's element type.</typeparam>
        /// <typeparam name="T3">Third argument's element type.</typeparam>
        /// <typeparam name="TR">Return element type.</typeparam>
        /// <param name="pyfunc">The per-element function.</param>
        /// <param name="otypes">Optional single output-dtype override.</param>
        /// <returns>A delegate applying <paramref name="pyfunc"/> element-wise across the broadcast of its three inputs.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="pyfunc"/> is null.</exception>
        /// <exception cref="ArgumentException"><typeparamref name="TR"/> is not one of the 15 supported dtypes.</exception>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.vectorize.html</remarks>
        public static Func<NDArray, NDArray, NDArray, NDArray> vectorize<T1, T2, T3, TR>(Func<T1, T2, T3, TR> pyfunc, DType[] otypes = null)
        {
            var v = new Vectorized(pyfunc, otypes, signature: null);
            return (a, b, c) => v.Call(a, b, c);
        }

        /// <summary>
        ///     Vectorizes a four-argument scalar function into a broadcasting element-wise operation (all four
        ///     inputs broadcast together) — the widest element-wise arity with a typed <c>Func</c> return. For more
        ///     inputs, build a <see cref="Vectorized"/> via <see cref="vectorize(Delegate, DType[])"/> and call <c>.Call</c>.
        /// </summary>
        /// <typeparam name="T1">First argument's element type.</typeparam>
        /// <typeparam name="T2">Second argument's element type.</typeparam>
        /// <typeparam name="T3">Third argument's element type.</typeparam>
        /// <typeparam name="T4">Fourth argument's element type.</typeparam>
        /// <typeparam name="TR">Return element type.</typeparam>
        /// <param name="pyfunc">The per-element function.</param>
        /// <param name="otypes">Optional single output-dtype override.</param>
        /// <returns>A delegate applying <paramref name="pyfunc"/> element-wise across the broadcast of its four inputs.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="pyfunc"/> is null.</exception>
        /// <exception cref="ArgumentException"><typeparamref name="TR"/> is not one of the 15 supported dtypes.</exception>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.vectorize.html</remarks>
        public static Func<NDArray, NDArray, NDArray, NDArray, NDArray> vectorize<T1, T2, T3, T4, TR>(Func<T1, T2, T3, T4, TR> pyfunc, DType[] otypes = null)
        {
            var v = new Vectorized(pyfunc, otypes, signature: null);
            return (a, b, c, d) => v.Call(a, b, c, d);
        }

        // =================================================================================
        //  np.vectorize — multi-output element-wise (tuple-returning delegate → Vectorized).
        //
        //  A ValueTuple return binds these (a constructed generic 2nd type arg is more specific
        //  than the plain TR of the single-output overloads), so `np.vectorize(x => (x+1, x-1))`
        //  yields a Vectorized whose .CallMany returns both outputs, filled by one pass that runs the
        //  delegate once per element.
        // =================================================================================

        /// <summary>Vectorizes a one-argument function returning TWO components; call the result's <see cref="Vectorized.CallMany"/> for both outputs.</summary>
        /// <typeparam name="T1">Argument element type.</typeparam>
        /// <typeparam name="TR1">First output element type.</typeparam>
        /// <typeparam name="TR2">Second output element type.</typeparam>
        /// <param name="pyfunc">The per-element function returning a 2-tuple.</param>
        /// <param name="otypes">Optional per-output dtype overrides (length 2 if given).</param>
        /// <returns>A <see cref="Vectorized"/> producing two arrays.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="pyfunc"/> is null.</exception>
        /// <exception cref="ArgumentException">A return component is not a supported dtype.</exception>
        /// <exception cref="ValueError"><paramref name="otypes"/> length is not 2.</exception>
        public static Vectorized vectorize<T1, TR1, TR2>(Func<T1, (TR1, TR2)> pyfunc, DType[] otypes = null)
            => new Vectorized(pyfunc, otypes, signature: null);

        /// <summary>Vectorizes a one-argument function returning THREE components; call the result's <see cref="Vectorized.CallMany"/> for all outputs.</summary>
        /// <typeparam name="T1">Argument element type.</typeparam>
        /// <typeparam name="TR1">First output element type.</typeparam>
        /// <typeparam name="TR2">Second output element type.</typeparam>
        /// <typeparam name="TR3">Third output element type.</typeparam>
        /// <param name="pyfunc">The per-element function returning a 3-tuple.</param>
        /// <param name="otypes">Optional per-output dtype overrides (length 3 if given).</param>
        /// <returns>A <see cref="Vectorized"/> producing three arrays.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="pyfunc"/> is null.</exception>
        /// <exception cref="ArgumentException">A return component is not a supported dtype.</exception>
        /// <exception cref="ValueError"><paramref name="otypes"/> length is not 3.</exception>
        public static Vectorized vectorize<T1, TR1, TR2, TR3>(Func<T1, (TR1, TR2, TR3)> pyfunc, DType[] otypes = null)
            => new Vectorized(pyfunc, otypes, signature: null);

        /// <summary>Vectorizes a two-argument function returning TWO components; the inputs broadcast together and <see cref="Vectorized.CallMany"/> returns both outputs.</summary>
        /// <typeparam name="T1">First argument element type.</typeparam>
        /// <typeparam name="T2">Second argument element type.</typeparam>
        /// <typeparam name="TR1">First output element type.</typeparam>
        /// <typeparam name="TR2">Second output element type.</typeparam>
        /// <param name="pyfunc">The per-element function returning a 2-tuple.</param>
        /// <param name="otypes">Optional per-output dtype overrides (length 2 if given).</param>
        /// <returns>A <see cref="Vectorized"/> producing two arrays.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="pyfunc"/> is null.</exception>
        /// <exception cref="ArgumentException">A return component is not a supported dtype.</exception>
        /// <exception cref="ValueError"><paramref name="otypes"/> length is not 2.</exception>
        public static Vectorized vectorize<T1, T2, TR1, TR2>(Func<T1, T2, (TR1, TR2)> pyfunc, DType[] otypes = null)
            => new Vectorized(pyfunc, otypes, signature: null);

        // =================================================================================
        //  np.vectorize — signature (gufunc) mode: delegate over NDArray core sub-arrays.
        //  The required `signature` string disambiguates these from the element-wise overloads.
        // =================================================================================

        /// <summary>
        ///     Builds a signature (gufunc) vectorizer over a one-argument function that consumes and returns
        ///     <see cref="NDArray"/> core sub-arrays — e.g. <c>signature: "(n)->()"</c> to reduce each 1-D slice.
        ///     Call <see cref="Vectorized.Call"/> (single output) or <see cref="Vectorized.CallMany"/> (a tuple / array return).
        /// </summary>
        /// <param name="pyfunc">Applied to each core sub-array; receives an <see cref="NDArray"/> of the input core shape.</param>
        /// <param name="signature">The gufunc signature (input side must have exactly one argument to match the arity).</param>
        /// <param name="otypes">Optional per-output dtype overrides; when absent the first result's dtype is used.</param>
        /// <returns>A <see cref="Vectorized"/> in signature mode.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="pyfunc"/> is null.</exception>
        /// <exception cref="ValueError"><paramref name="signature"/> is malformed or its input arity is not 1.</exception>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.vectorize.html</remarks>
        public static Vectorized vectorize(Func<NDArray, NDArray> pyfunc, string signature, DType[] otypes = null)
            => new Vectorized(pyfunc, otypes, signature);

        /// <summary>Builds a signature (gufunc) vectorizer over a two-argument function on <see cref="NDArray"/> core sub-arrays (e.g. <c>"(m,n),(n)->(m)"</c>).</summary>
        /// <param name="pyfunc">Applied to each pair of core sub-arrays.</param>
        /// <param name="signature">The gufunc signature (input side must have exactly two arguments).</param>
        /// <param name="otypes">Optional per-output dtype overrides.</param>
        /// <returns>A <see cref="Vectorized"/> in signature mode.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="pyfunc"/> is null.</exception>
        /// <exception cref="ValueError"><paramref name="signature"/> is malformed or its input arity is not 2.</exception>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.vectorize.html</remarks>
        public static Vectorized vectorize(Func<NDArray, NDArray, NDArray> pyfunc, string signature, DType[] otypes = null)
            => new Vectorized(pyfunc, otypes, signature);

        /// <summary>Builds a signature (gufunc) vectorizer over a three-argument function on <see cref="NDArray"/> core sub-arrays.</summary>
        /// <param name="pyfunc">Applied to each triple of core sub-arrays.</param>
        /// <param name="signature">The gufunc signature (input side must have exactly three arguments).</param>
        /// <param name="otypes">Optional per-output dtype overrides.</param>
        /// <returns>A <see cref="Vectorized"/> in signature mode.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="pyfunc"/> is null.</exception>
        /// <exception cref="ValueError"><paramref name="signature"/> is malformed or its input arity is not 3.</exception>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.vectorize.html</remarks>
        public static Vectorized vectorize(Func<NDArray, NDArray, NDArray, NDArray> pyfunc, string signature, DType[] otypes = null)
            => new Vectorized(pyfunc, otypes, signature);

        // =================================================================================
        //  np.vectorize — the general object form (any Delegate). Reachable by casting a
        //  concrete delegate to Delegate, e.g. np.vectorize((Delegate)f, otypes) — the escape
        //  hatch for arities/output-counts the typed overloads above do not spell.
        // =================================================================================

        /// <summary>
        ///     Builds a <see cref="Vectorized"/> from any delegate — the general element-wise (no signature) form.
        ///     Reach it by casting a concrete delegate to <see cref="Delegate"/> (<c>np.vectorize((Delegate)f)</c>);
        ///     a bare lambda binds the typed overloads instead. Supports any arity and multi-output (a
        ///     <see cref="ValueTuple"/> return) via <see cref="Vectorized.CallMany"/>.
        /// </summary>
        /// <param name="pyfunc">The per-element function (any supported arity; may return a tuple for multi-output).</param>
        /// <param name="otypes">Optional per-output dtype overrides (length must equal the output count).</param>
        /// <returns>A <see cref="Vectorized"/> in element-wise mode.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="pyfunc"/> is null.</exception>
        /// <exception cref="ArgumentException">A parameter is <see cref="NDArray"/> (needs a signature) or a return component is not a supported dtype.</exception>
        /// <exception cref="ValueError"><paramref name="otypes"/> length does not match the output count.</exception>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.vectorize.html</remarks>
        public static Vectorized vectorize(Delegate pyfunc, DType[] otypes = null)
            => new Vectorized(pyfunc, otypes, signature: null);

        /// <summary>
        ///     Builds a signature-mode <see cref="Vectorized"/> from any delegate — the general gufunc form for
        ///     arities or multi-output shapes the typed signature overloads do not spell. Reach it by casting to
        ///     <see cref="Delegate"/>.
        /// </summary>
        /// <param name="pyfunc">Applied to core sub-arrays; must take/return <see cref="NDArray"/> (a tuple / array for multi-output).</param>
        /// <param name="signature">The gufunc signature; its input arity must equal the delegate's parameter count.</param>
        /// <param name="otypes">Optional per-output dtype overrides.</param>
        /// <returns>A <see cref="Vectorized"/> in signature mode.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="pyfunc"/> is null.</exception>
        /// <exception cref="ValueError"><paramref name="signature"/> is malformed or its input arity mismatches the delegate.</exception>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.vectorize.html</remarks>
        public static Vectorized vectorize(Delegate pyfunc, string signature, DType[] otypes = null)
            => new Vectorized(pyfunc, otypes, signature);

        // =================================================================================
        //  np.frompyfunc — the typed-sibling ufunc factory.
        // =================================================================================

        /// <summary>
        ///     Builds a broadcasting callable from an arbitrary delegate — NumSharp's typed analog of NumPy's
        ///     <c>frompyfunc(func, nin, nout)</c>. <b>Divergence:</b> NumPy's <c>frompyfunc</c> returns a ufunc over
        ///     OBJECT arrays; NumSharp has no object dtype, so this returns a <see cref="Vectorized"/> that produces
        ///     TYPED arrays of the delegate's own return type(s). The ufunc-only surface (<c>reduce</c>/<c>accumulate</c>/
        ///     <c>identity</c>) has no NumSharp analog and is not provided.
        /// </summary>
        /// <param name="func">The scalar function to broadcast (any supported arity; may return a tuple for multi-output).</param>
        /// <param name="nin">Declared input count. <b>Validated</b> against the delegate's parameter count (C# knows the arity), unlike NumPy where it DEFINES the count.</param>
        /// <param name="nout">Declared output count. Validated against the delegate's return (1, or its <see cref="ValueTuple"/> arity).</param>
        /// <returns>A <see cref="Vectorized"/> applying <paramref name="func"/> element-wise; use <see cref="Vectorized.Call"/> or <see cref="Vectorized.CallMany"/>.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="func"/> is null.</exception>
        /// <exception cref="ValueError"><paramref name="nin"/> or <paramref name="nout"/> disagrees with the delegate's actual arity / return-component count.</exception>
        /// <remarks>https://numpy.org/doc/stable/reference/generated/numpy.frompyfunc.html</remarks>
        public static Vectorized frompyfunc(Delegate func, int nin, int nout)
        {
            var v = new Vectorized(func, otypes: null, signature: null);
            if (v.nin != nin)
                throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"frompyfunc: nin ({nin}) does not match the delegate's parameter count ({v.nin})"));
            if (v.nout != nout)
                throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"frompyfunc: nout ({nout}) does not match the delegate's return-component count ({v.nout})"));
            return v;
        }
    }
}
