using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.Linq.Expressions;
using System.Reflection;
using System.Runtime.ExceptionServices;
using System.Threading;
using NumSharp.Utilities;

namespace NumSharp
{
    public sealed partial class Vectorized
    {
        private Vectorized _replacement;
        private bool? _probeCache;
        private HashSet<object> _excluded;
        private ConcurrentDictionary<int, Vectorized> _typedCallees;
        private ConcurrentDictionary<ulong, Func<Delegate, object[], Delegate>> _bindings;

        private Vectorized CurrentFunction => Volatile.Read(ref _replacement) ?? this;

        /// <summary>The delegate used by calls that require a new callable.</summary>
        public Delegate pyfunc
        {
            get => CurrentFunction._pyfunc;
            set
            {
                Vectorized replacement = new(value, _otypes, _signature, _excluded);
                _probeCache ??= false;
                Volatile.Write(ref _replacement, replacement);
            }
        }

        /// <summary>The explicit output descriptors, or null to infer them from the delegate.</summary>
        public DType[] otypes
        {
            get => _otypes;
            set
            {
                ValidateOutputTypes(value, nout);
                _otypes = value;
                _probeCache ??= false;
            }
        }

        /// <summary>Whether a call with inferred output types reuses the first callback result.</summary>
        /// <remarks>Setting the property opts into NumPy's element-wise type-discovery behavior. A wrapper from the
        /// typed shorthand otherwise uses the static return type and runs its callback once per element.</remarks>
        public bool cache
        {
            get => _probeCache ?? false;
            set => _probeCache = value;
        }

        /// <summary>The positional indices and keyword names passed through to the delegate as whole values.</summary>
        public HashSet<object> excluded
        {
            get => LazyInitializer.EnsureInitialized(ref _excluded);
            set => _excluded = value ?? throw new ArgumentNullException(nameof(value));
        }

        /// <summary>Applies the wrapper with named arguments, using delegate parameter names.</summary>
        public NDArray CallNamed(NDArray[] args, IReadOnlyDictionary<string, NDArray> kwargs)
            => SingleOutput(CallManyNamed(args, kwargs));

        /// <summary>Applies the wrapper with named arguments and returns every output.</summary>
        public NDArray[] CallManyNamed(NDArray[] args, IReadOnlyDictionary<string, NDArray> kwargs)
            => kwargs is null || kwargs.Count == 0 ? CallCore(args) : CallConfigured(args, kwargs);

        private bool IsExcludedParameter(int index) => _excluded is not null &&
            (_excluded.Contains(index) || _excluded.Contains(Parameters()[index].Name));

        private ParameterInfo[] Parameters()
        {
            ParameterInfo[] parameters = _pyfunc.Method.GetParameters();
            return parameters.Length == _nin ? parameters : _pyfunc.GetType().GetMethod("Invoke").GetParameters();
        }

        private static void ValidateOutputTypes(DType[] descriptors, int nout)
        {
            if (descriptors is not null && descriptors.Length != nout)
                throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                    $"vectorize: otypes has {descriptors.Length} entr(y/ies) but the function has {nout} output(s)"));
        }

        private static NDArray SingleOutput(NDArray[] results)
        {
            if (results.Length == 1)
                return results[0];
            foreach (NDArray result in results)
                result.Dispose();
            throw new InvalidOperationException(string.Create(CultureInfo.InvariantCulture,
                $"vectorize: this function has {results.Length} outputs; use CallMany(...) to receive all of them."));
        }

        private NDArray[] CallCore(NDArray[] args)
        {
            if (_excluded is { Count: > 0 })
                return CallConfigured(args, null);
            Vectorized function = CurrentFunction;
            DType[] descriptors = _signature is null && args is { Length: 0 } ? null : _otypes;
            if (_signature is null && descriptors is not null && args is { Length: > 0 } && args.Length == function._nin)
                function = LazyInitializer.EnsureInitialized(ref _typedCallees).GetOrAdd(args.Length, function);
            return function.RunArrayCall(args, descriptors, _probeCache);
        }

        private NDArray[] CallConfigured(NDArray[] args, IReadOnlyDictionary<string, NDArray> kwargs)
        {
            ArgumentNullException.ThrowIfNull(args);
            Vectorized function = CurrentFunction;
            ParameterInfo[] parameters = function.Parameters();
            if (args.Length > parameters.Length)
                throw new ArgumentException(string.Create(CultureInfo.InvariantCulture,
                    $"vectorize: expected {parameters.Length} input array(s), got {args.Length}."), nameof(args));

            HashSet<object> excludes = _excluded;
            NDArray[] ordered = new NDArray[parameters.Length];
            args.CopyTo(ordered, 0);
            if (kwargs is not null)
            {
                foreach ((string name, NDArray value) in kwargs)
                {
                    int parameter = Array.FindIndex(parameters, item => item.Name == name);
                    if (parameter < 0)
                        throw new TypeError($"{function._pyfunc.Method.Name}() got an unexpected keyword argument '{name}'");
                    if (parameter < args.Length)
                        throw new TypeError($"{function._pyfunc.Method.Name}() got multiple values for argument '{name}'");
                    ordered[parameter] = value ?? throw new ArgumentNullException(nameof(kwargs), name);
                }
            }

            ulong heldMask = 0;
            int heldCount = 0;
            bool scalarInputs = _signature is null;
            for (int i = 0; i < ordered.Length; i++)
            {
                NDArray input = ordered[i] ?? throw new ArgumentNullException(nameof(args),
                    string.Create(CultureInfo.InvariantCulture, $"argument {i} is null or missing"));
                ObjectDisposedException.ThrowIf(input.IsDisposed, input);
                bool excluded = excludes is not null &&
                    (i < args.Length ? excludes.Contains(i) : excludes.Contains(parameters[i].Name));
                if (!excluded)
                    continue;
                if (parameters.Length > 64)
                    throw new NotSupportedException("vectorize: excluding arguments requires a delegate with at most 64 parameters.");
                heldMask |= 1UL << i;
                heldCount++;
                scalarInputs &= input.ndim == 0 && parameters[i].ParameterType.IsValueType;
            }

            bool direct = _signature is null && heldCount == ordered.Length;
            DType[] descriptors = direct ? null : _otypes;
            bool? probeCache = direct ? null : _probeCache ?? false;
            if (heldCount == 0)
                return function.RunArrayCall(ordered, descriptors, probeCache);
            if (scalarInputs)
                return function.CallWithFixedScalars(ordered, heldMask, descriptors, probeCache);

            NDArray[] varying = new NDArray[ordered.Length - heldCount];
            object[] held = new object[ordered.Length];
            for (int i = 0, output = 0; i < ordered.Length; i++)
            {
                if ((heldMask & (1UL << i)) == 0)
                    varying[output++] = ordered[i];
                else
                    held[i] = WholeArgument(ordered[i], parameters[i].ParameterType);
            }
            Func<Delegate, object[], Delegate> binder = LazyInitializer.EnsureInitialized(ref function._bindings)
                .GetOrAdd(heldMask, static (mask, owner) => owner.BuildBinding(mask), function);
            Vectorized bound = new(binder(function._pyfunc, held), descriptors, _signature);
            return bound.RunArrayCall(varying, descriptors, probeCache);
        }

        private NDArray[] CallWithFixedScalars(NDArray[] ordered, ulong heldMask, DType[] descriptors, bool? probeCache)
        {
            NDArray[] snapshots = new NDArray[ordered.Length];
            try
            {
                for (int i = 0; i < ordered.Length; i++)
                    if ((heldMask & (1UL << i)) != 0)
                        ordered[i] = snapshots[i] = ordered[i].copy();
                // The held scalars have no broadcast axes. A snapshot also fixes their values for the
                // duration of the call, even if a callback writes to the caller's 0-d array.
                return RunArrayCall(ordered, descriptors, probeCache);
            }
            finally
            {
                foreach (NDArray snapshot in snapshots)
                    snapshot?.Dispose();
            }
        }

        private static object WholeArgument(NDArray input, Type type)
        {
            if (type.IsInstanceOfType(input))
                return input;
            if (input.ndim != 0)
                throw new TypeError($"vectorize: an excluded array needs a delegate parameter of type {nameof(NDArray)}");
            return ConvertScalar(input.GetAtIndex(0), type);
        }

        private static object ConvertScalar(object input, Type type)
            => type.IsInstanceOfType(input) ? input : Converts.ChangeType(input, type.GetTypeCode());

        private Func<Delegate, object[], Delegate> BuildBinding(ulong heldMask)
        {
            ParameterExpression target = Expression.Parameter(typeof(Delegate), "function");
            ParameterExpression values = Expression.Parameter(typeof(object[]), "values");
            ParameterExpression function = Expression.Variable(_pyfunc.GetType(), "boundFunction");
            List<ParameterExpression> locals = new() { function };
            List<ParameterExpression> varying = new();
            List<Expression> setup = new() { Expression.Assign(function, Expression.Convert(target, function.Type)) };
            Expression[] arguments = new Expression[_nin];
            for (int i = 0; i < arguments.Length; i++)
            {
                if ((heldMask & (1UL << i)) != 0)
                {
                    ParameterExpression held = Expression.Variable(_paramTypes[i], $"held{i}");
                    locals.Add(held);
                    setup.Add(Expression.Assign(held, Expression.Convert(Expression.ArrayIndex(values, Expression.Constant(i)), held.Type)));
                    arguments[i] = held;
                }
                else
                {
                    ParameterExpression argument = Expression.Parameter(_paramTypes[i], $"arg{i}");
                    varying.Add(argument);
                    arguments[i] = argument;
                }
            }
            // A per-call closure retains the excluded values in typed slots. The inner call does not
            // allocate argument arrays or use DynamicInvoke for each vectorized element.
            setup.Add(Expression.Convert(Expression.Lambda(Expression.Invoke(function, arguments), varying), typeof(Delegate)));
            return Expression.Lambda<Func<Delegate, object[], Delegate>>(Expression.Block(locals, setup), target, values).Compile();
        }

        private void ProbeFirst(NDArray[] args, bool retainResult)
        {
            foreach (NDArray input in args)
                if (input.size == 0)
                    throw new ValueError("cannot call `vectorize` on size 0 inputs unless `otypes` is set");
            if (retainResult)
                return; // The delegate's static result type lets the first kernel call supply both dtype and value.

            object[] values = new object[args.Length];
            for (int i = 0; i < args.Length; i++)
                values[i] = ConvertScalar(args[i].GetAtIndex(0), _paramTypes[i]);
            try
            {
                _pyfunc.DynamicInvoke(values);
            }
            catch (TargetInvocationException error) when (error.InnerException is not null)
            {
                ExceptionDispatchInfo.Capture(error.InnerException).Throw();
            }
        }
    }

    public static partial class np
    {
        /// <summary>Builds a configurable vectorized function with NumPy's callback-count behavior.</summary>
        public static Vectorized vectorize(Delegate pyfunc, bool cache, DType[] otypes = null,
            IEnumerable<object> excluded = null, string signature = null)
            => new(pyfunc, otypes, signature, excluded, cache);

        /// <summary>Builds a configurable vectorized function that passes the excluded arguments through.</summary>
        public static Vectorized vectorize(Delegate pyfunc, IEnumerable<object> excluded, DType[] otypes = null,
            string signature = null)
            => new(pyfunc, otypes, signature, excluded, cache: false);
    }
}
