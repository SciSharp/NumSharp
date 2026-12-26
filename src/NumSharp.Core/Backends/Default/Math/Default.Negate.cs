using System;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// Element-wise negation using IL-generated kernels.
        /// </summary>
        public override NDArray Negate(NDArray nd, DType dtype = null, NDArray @out = null, NDArray where = null)
        {
            NPTypeCode? typeCode = UfuncLoopCode(dtype ?? NDArray.LoopOfInt(nd), "negative", nd, null, @out, where);
            // negative has no string loop: the class-named UFuncTypeError, or the input-cast text under dtype=.
            Strings.NDStringUfuncs.ThrowIfUnary("negative", nd, typeCode);
            // NumPy rejects boolean negative (unary `-` / np.negative) at LOOP
            // resolution: there is no negative ufunc loop for the bool dtype.
            // An explicit dtype= picks the loop, so negative(bool, dtype=f64)
            // is legal ([-1., -0.]) while negative(f64, dtype=bool) raises the
            // same TypeError as plain negative(bool) — both probed on 2.4.2.
            // Callers that want a boolean flip use `~` (np.invert) or
            // np.logical_not.
            var loopType = typeCode ?? nd.GetTypeCode;
            if (loopType == NPTypeCode.Boolean)
                throw new TypeError(
                    "The numpy boolean negative, the `-` operator, is not supported, " +
                    "use the `~` operator or the logical_not function instead.");

            // dtype= runs the loop in that dtype: the input must reach it via
            // a same_kind cast (negative(f64, dtype=i32) raises, probed).
            if (typeCode.HasValue)
                ValidateUnaryInputCast(nd.GetTypeCode, typeCode.Value, "negative");

            return ExecuteUnaryOp(nd, UnaryOp.Negate, typeCode, @out, where);
        }
    }
}
