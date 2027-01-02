using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// Test element-wise for NaN (Not a Number).
        /// Returns False for all integer types (cannot be NaN), and checks float/double values.
        /// </summary>
        /// <param name="a">Input array</param>
        /// <returns>Boolean array where True indicates the element is NaN</returns>
        /// <remarks>
        /// NumPy behavior:
        /// - Float/Double: True if value is NaN
        /// - Integer types: Always False (integers cannot be NaN)
        /// - Infinity: Returns False (Inf is not NaN)
        /// - Empty arrays: Returns empty bool array
        /// </remarks>
        public override NDArray IsNan(NDArray a, DType dtype = null, NDArray @out = null, NDArray where = null)
        {
            NPTypeCode? typeCode = UfuncLoopCode(dtype, "isnan", a, null, @out, where);
            // StringDType has an isnan loop of its own (an NA cell of a NaN-like descriptor is True); its checks run in
            // NumPy's order inside, a numeric dtype= other than bool being the dispatcher's refusal.
            if (Strings.NDStringUfuncs.IsVString(a))
                return Strings.NDStringUfuncs.VStringIsNaN(a, typeCode, @out, where);
            // typeCode is validate-only: isnan has bool-output loops only
            // (NumPy: dtype=bool is a no-op, anything else raises no-loop).
            ValidateBoolLoopDtype(typeCode, "isnan");
            // isnan has no string loop; under dtype=bool the input cast to the bool loop is what fails (probed).
            Strings.NDStringUfuncs.ThrowIfUnary("isnan", a, UfuncLoopCode(dtype));

            return ExecuteClassification(a, UnaryOp.IsNan, @out, where);
        }
    }
}
