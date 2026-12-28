using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private NDArray ExecuteTrackedUnary(NDArray input, UnaryOp op, NPTypeCode loop, NDArray output, NDArray where)
        {
            FloatingPointErrors.State state = FloatingPointErrors.Active;
            if (state is null)
                return ExecuteUnaryOp(input, op, loop, output, where);
            FloatingPointStatus relevant = op switch
            {
                UnaryOp.Sqrt or UnaryOp.ASin or UnaryOp.ACos or UnaryOp.Acosh => FloatingPointStatus.Invalid,
                UnaryOp.Log or UnaryOp.Log2 or UnaryOp.Log10 or UnaryOp.Atanh => FloatingPointStatus.Divide | FloatingPointStatus.Invalid,
                UnaryOp.Log1p => FloatingPointStatus.Divide | FloatingPointStatus.Invalid | FloatingPointStatus.Underflow,
                UnaryOp.Reciprocal => FloatingPointStatus.All,
                _ => FloatingPointStatus.Overflow | FloatingPointStatus.Underflow | FloatingPointStatus.Invalid,
            };
            FloatingPointStatus status = FloatingPointErrors.Scan(input, null, where, output, loop, state.Needed & relevant, op);
            NDArray result = ExecuteUnaryOp(input, op, loop, output, where);
            return status == FloatingPointStatus.None ? result : FloatingPointErrors.ReportResult(state, UfuncName(op), status, result, output);
        }
    }
}
