using System;
using System.Collections.Generic;
using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;

namespace NumSharp
{
    /// <summary>A NumPy universal function as a reusable object. Obtain one with <see cref="np.ufunc.Get"/>.</summary>
    public sealed class NDUFunc
    {
        internal delegate NDArray Unary(NDArray x, NDArray output, NDArray where, DType dtype);
        internal delegate NDArray Binary(NDArray x1, NDArray x2, NDArray output, NDArray where, DType dtype);
        internal delegate (NDArray, NDArray) UnaryPair(NDArray x, (NDArray, NDArray) output, NDArray where, DType dtype);
        internal delegate (NDArray, NDArray) BinaryPair(NDArray x1, NDArray x2, (NDArray, NDArray) output, NDArray where, DType dtype);
        internal delegate NDArray Generalized(NDArray x1, NDArray x2, NDArray output, int[][] axes, int? axis,
            bool? keepdims, DType dtype, string casting, char order);
        internal delegate NDArray Reduce(NDArray array, NDAxis? axis, DType dtype, NDArray output, bool keepdims, object initial, NDArray where);
        internal delegate NDArray Accumulate(NDArray array, NDAxis? axis, DType dtype, NDArray output);
        internal delegate NDArray ReduceAt(NDArray array, object indices, NDAxis? axis, DType dtype, NDArray output);
        internal delegate void UnaryAt(NDArray array, object indices);
        internal delegate void BinaryAt(NDArray array, object indices, object operand);
        internal delegate (DType, DType) ResolveUnary((object, object) dtypes, object signature, string casting, bool reduction);
        internal delegate (DType, DType, DType) ResolveBinary((object, object, object) dtypes, object signature, string casting, bool reduction);
        internal delegate (DType, DType, DType, DType) ResolveBinaryPair((object, object, object, object) dtypes, object signature,
            string casting, bool reduction);

        internal Unary CallUnary { get; init; }
        internal Binary CallBinary { get; init; }
        internal UnaryPair CallUnaryPair { get; init; }
        internal BinaryPair CallBinaryPair { get; init; }
        internal Generalized CallGeneralized { get; init; }
        internal Reduce ReduceRoute { get; init; }
        internal Accumulate AccumulateRoute { get; init; }
        internal ReduceAt ReduceAtRoute { get; init; }
        internal Binary OuterRoute { get; init; }
        internal BinaryPair OuterPairRoute { get; init; }
        internal UnaryAt AtUnaryRoute { get; init; }
        internal BinaryAt AtBinaryRoute { get; init; }
        internal ResolveUnary ResolveUnaryRoute { get; init; }
        internal ResolveBinary ResolveBinaryRoute { get; init; }
        internal ResolveBinaryPair ResolveBinaryPairRoute { get; init; }

        private readonly string _loopSignatures;

        internal NDUFunc(string name, int inputs, int outputs, object identity, string signature, int loopCount, string loopSignatures)
        {
            __name__ = name;
            nin = inputs;
            nout = outputs;
            this.identity = identity;
            this.signature = signature;
            ntypes = loopCount;
            _loopSignatures = loopSignatures;
        }

        public string __name__ { get; }
        public int nin { get; }
        public int nout { get; }
        public int nargs => nin + nout;
        public object identity { get; }
        /// <summary>The core dimension signature for a generalized ufunc, or null for an elementwise ufunc.</summary>
        public string signature { get; }
        /// <summary>The number of loops in the NumPy 2.5.4 ufunc.</summary>
        public int ntypes { get; }
        /// <summary>Returns a fresh list of NumPy's loop type signatures.</summary>
        public string[] types => _loopSignatures.Split(',');
        public string __doc__ => NDUFuncRegistry.GetDoc(__name__);
        /// <summary>The text of the Python call signature, including its positional and keyword-only markers.</summary>
        public string __signature__ => NDUFuncRegistry.GetCallSignature(__name__);
        public string __repr__() => $"<ufunc '{__name__}'>";
        public string __str__() => __repr__();
        public override string ToString() => __str__();

        /// <summary>Invokes a ufunc method through NumPy's array override protocol.</summary>
        /// <remarks>Use this entry point for override-aware reductions, outer products and in-place updates,
        /// or when the operands and results are custom CLR types.</remarks>
        public object Invoke(string method, object[] inputs, IReadOnlyDictionary<string, object> kwargs = null)
            => NDUFuncDispatch.Invoke(this, method, inputs, kwargs);

        /// <summary>Calls the ufunc. The result is an NDArray or a pair of NDArrays for a two-output ufunc.</summary>
        /// <remarks>Elementwise calls use the same casting and output-order defaults as the corresponding np methods.
        /// Generalized ufuncs also accept the explicit casting and order supported by their np methods.</remarks>
        public object __call__(NDArray x1, NDArray x2 = null, NDArray output1 = null, NDArray output2 = null,
            NDArray @out = null, NDArray where = null, DType dtype = null,
            int[][] axes = null, int? axis = null, bool? keepdims = null, string casting = "same_kind", char order = 'K')
        {
            if (nin == 1)
            {
                if (output2 is not null)
                    throw CallArityError(4);
                output2 = output1;
                output1 = x2;
                x2 = null;
            }

            CheckInputs(x1, x2);
            if (nout == 1 && output2 is not null)
                throw CallArityError(nin + 2);
            if (@out is not null && (output1 is not null || output2 is not null))
                throw new TypeError("cannot specify 'out' as both a positional and keyword argument");
            if (nout == 2 && @out is not null)
                throw new TypeError("'out' must be a tuple of arrays");
            @out ??= output1;
            if (x1 is INDArrayUFunc || x2 is INDArrayUFunc || @out is INDArrayUFunc ||
                output2 is INDArrayUFunc || where is INDArrayUFunc)
                return CallOverride(x1, x2, (@out, output2), where, dtype, axes, axis, keepdims, casting, order);
            if (CallGeneralized is not null)
            {
                if (where is not null)
                    throw UnexpectedKeyword("where");
                return CallGeneralized(x1, x2, @out, axes, axis, keepdims, dtype, casting, order);
            }

            if (axes is not null)
                throw UnexpectedKeyword("axes");
            if (axis.HasValue)
                throw UnexpectedKeyword("axis");
            if (keepdims.HasValue)
                throw UnexpectedKeyword("keepdims");
            if (casting != "same_kind" || order != 'K')
                throw new NotSupportedException("Only the default casting and order are supported for elementwise ufunc calls.");

            if (CallUnary is not null)
                return CallUnary(x1, @out, where, dtype);
            if (CallBinary is not null)
                return CallBinary(x1, x2, @out, where, dtype);
            return CallPair(x1, x2, (output1, output2), where, dtype);
        }

        public (NDArray, NDArray) __call__(NDArray x, (NDArray, NDArray) @out, NDArray where = null, DType dtype = null)
            => __call__(x, null, @out, where, dtype);

        public (NDArray, NDArray) __call__(NDArray x1, NDArray x2, (NDArray, NDArray) @out, NDArray where = null, DType dtype = null)
        {
            CheckInputs(x1, x2);
            if (nout != 2)
                throw new ValueError("The 'out' tuple must have exactly one entry per ufunc output");
            if (x1 is INDArrayUFunc || x2 is INDArrayUFunc || @out.Item1 is INDArrayUFunc ||
                @out.Item2 is INDArrayUFunc || where is INDArrayUFunc)
                return ((NDArray, NDArray))CallOverride(x1, x2, @out, where, dtype);
            return CallPair(x1, x2, @out, where, dtype);
        }

        private object CallOverride(NDArray x1, NDArray x2, (NDArray First, NDArray Second) output, NDArray where,
            DType dtype, int[][] axes = null, int? axis = null, bool? keepdims = null, string casting = "same_kind", char order = 'K')
        {
            Dictionary<string, object> keywords = new();
            if (output.First is not null || output.Second is not null)
                keywords["out"] = nout == 1 ? new object[] { output.First } : new object[] { output.First, output.Second };
            if (where is not null)
                keywords["where"] = where;
            if (dtype is not null)
                keywords["dtype"] = dtype;
            if (axes is not null)
                keywords["axes"] = axes;
            if (axis.HasValue)
                keywords["axis"] = axis.Value;
            if (keepdims.HasValue)
                keywords["keepdims"] = keepdims.Value;
            if (casting != "same_kind")
                keywords["casting"] = casting;
            if (order != 'K')
                keywords["order"] = order;
            return Invoke("__call__", nin == 1 ? [x1] : [x1, x2], keywords);
        }

        public NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
            [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
            [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
            [Optional, DefaultParameterValue(null)] NDArray where)
            => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, where);

        public NDArray reduce(NDArray array, NDAxis? axis,
            [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
            [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial,
            [Optional, DefaultParameterValue(null)] NDArray where)
        {
            CheckReduction(nameof(reduce));
            return (ReduceRoute ?? throw MissingRoute(nameof(reduce)))(array, axis, dtype, @out, keepdims, initial, where);
        }

        public NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
            => accumulate(array, (NDAxis?)axis, dtype, @out);

        public NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
        {
            CheckReduction(nameof(accumulate));
            return (AccumulateRoute ?? throw MissingRoute(nameof(accumulate)))(array, axis, dtype, @out);
        }

        public NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
            => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

        public NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
        {
            CheckReduction(nameof(reduceat));
            return (ReduceAtRoute ?? throw MissingRoute(nameof(reduceat)))(array, indices, axis, dtype, @out);
        }

        public object outer(NDArray a, NDArray b, NDArray @out = null, NDArray where = null, DType dtype = null)
        {
            CheckOuter();
            if (OuterRoute is not null)
                return OuterRoute(a, b, @out, where, dtype);
            if (@out is not null)
                throw new TypeError("'out' must be a tuple of arrays");
            return (OuterPairRoute ?? throw MissingRoute(nameof(outer)))(a, b, default, where, dtype);
        }

        public (NDArray, NDArray) outer(NDArray a, NDArray b, (NDArray, NDArray) @out, NDArray where = null, DType dtype = null)
        {
            CheckOuter();
            if (nout != 2)
                throw new ValueError("The 'out' tuple must have exactly one entry per ufunc output");
            return (OuterPairRoute ?? throw MissingRoute(nameof(outer)))(a, b, @out, where, dtype);
        }

        public void at(NDArray a, object indices, [Optional] object b)
        {
            CheckAt(!ReferenceEquals(b, Missing.Value));
            if (nin == 1)
                (AtUnaryRoute ?? throw MissingRoute(nameof(at)))(a, indices);
            else
                (AtBinaryRoute ?? throw MissingRoute(nameof(at)))(a, indices, b);
        }

        internal void CheckAt(bool hasSecond)
        {
            if (signature is not null)
                throw new TypeError($"{__name__}.at does not support ufunc with non-trivial signature: {__name__} has signature {signature}.");
            if (nout != 1)
                throw new ValueError("Only single output ufuncs supported at this time");

            if (nin == 1 && hasSecond)
                throw new ValueError("second operand provided when ufunc is unary");
            if (nin == 2 && !hasSecond)
                throw new ValueError("second operand needed for ufunc");
        }

        public (DType, DType) resolve_dtypes((object, object) dtypes, object signature = null, string casting = "same_kind",
            bool reduction = false)
        {
            CheckTypeCount(2);
            return (ResolveUnaryRoute ?? throw MissingRoute(nameof(resolve_dtypes)))(dtypes, signature, casting, reduction);
        }

        public (DType, DType, DType) resolve_dtypes((object, object, object) dtypes, object signature = null,
            string casting = "same_kind", bool reduction = false)
        {
            CheckTypeCount(3);
            return (ResolveBinaryRoute ?? throw MissingRoute(nameof(resolve_dtypes)))(dtypes, signature, casting, reduction);
        }

        public (DType, DType, DType, DType) resolve_dtypes((object, object, object, object) dtypes, object signature = null,
            string casting = "same_kind", bool reduction = false)
        {
            CheckTypeCount(4);
            return (ResolveBinaryPairRoute ?? throw MissingRoute(nameof(resolve_dtypes)))(dtypes, signature, casting, reduction);
        }

        private (NDArray, NDArray) CallPair(NDArray x1, NDArray x2, (NDArray, NDArray) output, NDArray where, DType dtype)
        {
            if (CallUnaryPair is not null)
                return CallUnaryPair(x1, output, where, dtype);
            if (CallBinaryPair is not null)
                return CallBinaryPair(x1, x2, output, where, dtype);
            throw new ValueError("The 'out' tuple must have exactly one entry per ufunc output");
        }

        private void CheckInputs(NDArray x1, NDArray x2)
        {
            int supplied = (x1 is null ? 0 : 1) + (x2 is null ? 0 : 1);
            if (supplied != nin)
                throw CallArityError(supplied);
        }

        private TypeError CallArityError(int supplied) => new TypeError(string.Create(CultureInfo.InvariantCulture,
            $"{__name__}() takes from {nin} to {nargs} positional arguments but {supplied} {(supplied == 1 ? "was" : "were")} given"));

        internal void CheckReduction(string method)
        {
            if (signature is not null)
                throw new RuntimeError("Reduction not defined on ufunc with signature");
            if (nin != 2)
                throw new ValueError($"{method} only supported for binary functions");
            if (nout != 1)
                throw new ValueError($"{method} only supported for functions returning a single value");
        }

        internal void CheckOuter()
        {
            if (signature is not null)
                throw new TypeError("method outer is not allowed in ufunc with non-trivial signature");
            if (nin != 2)
                throw new ValueError("outer product only supported for binary functions");
        }

        private void CheckTypeCount(int count)
        {
            if (nargs != count)
                throw new TypeError("resolve_dtypes: The dtypes must be a tuple of `ufunc.nargs` length.");
        }

        private TypeError UnexpectedKeyword(string name) => new TypeError($"{__name__}() got an unexpected keyword argument '{name}'");

        private NotSupportedException MissingRoute(string method)
            => new NotSupportedException($"NumSharp does not implement {__name__}.{method}.");
    }
}
