using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// Test element-wise for positive or negative infinity.
        /// </summary>
        /// <param name="a">Input array</param>
        /// <returns>Boolean array where True indicates the element is +/-Inf</returns>
        /// <remarks>
        /// NumPy behavior:
        /// - Float/Double/Half: True if value is +Inf or -Inf
        /// - Complex: True if either real or imaginary part is Inf
        /// - Integer types: Always False (integers cannot be Inf)
        /// - NaN: Returns False (NaN is not infinity)
        /// - Empty arrays: Returns empty bool array
        /// </remarks>
        public override NDArray IsInf(NDArray a, DType dtype = null, NDArray @out = null, NDArray where = null)
        {
            NPTypeCode? typeCode = UfuncLoopCode(dtype, "isinf", a, null, @out, where);
            // typeCode is validate-only: isinf has bool-output loops only
            // (NumPy: dtype=bool is a no-op, anything else raises no-loop).
            ValidateBoolLoopDtype(typeCode, "isinf", a);
            // isinf has no string loop; under dtype=bool the input cast to the bool loop is what fails (probed).
            Strings.NDStringUfuncs.ThrowIfUnary("isinf", a, UfuncLoopCode(dtype));

            return ExecuteClassification(a, UnaryOp.IsInf, @out, where);
        }
    }
}
