using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// Test element-wise for finiteness (not infinity and not NaN).
        /// Returns True for all integer types (always finite), and checks float/double values.
        /// </summary>
        /// <param name="a">Input array</param>
        /// <returns>Boolean array where True indicates the element is finite</returns>
        /// <remarks>
        /// NumPy behavior:
        /// - Float/Double: True if not infinity and not NaN
        /// - Integer types: Always True (integers cannot be Inf or NaN)
        /// - Empty arrays: Returns empty bool array
        /// </remarks>
        public override NDArray IsFinite(NDArray a, DType dtype = null, NDArray @out = null, NDArray where = null)
        {
            NPTypeCode? typeCode = UfuncLoopCode(dtype, "isfinite", a, null, @out, where);
            // typeCode is validate-only: isfinite has bool-output loops only
            // (NumPy: dtype=bool is a no-op, anything else raises no-loop).
            ValidateBoolLoopDtype(typeCode, "isfinite", a);
            // isfinite has no string loop; under dtype=bool the input cast to the bool loop is what fails (probed).
            Strings.NDStringUfuncs.ThrowIfUnary("isfinite", a, UfuncLoopCode(dtype));

            return ExecuteClassification(a, UnaryOp.IsFinite, @out, where);
        }
    }
}
