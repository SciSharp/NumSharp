using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private NDArray ExecuteTrackedUnary(NDArray input, UnaryOp op, NPTypeCode loop, NDArray output, NDArray where)
        {
            FloatingPointErrors.State state = FloatingPointErrors.Active;
            FloatingPointStatus relevant = op == UnaryOp.Sqrt ? FloatingPointStatus.Invalid
                : FloatingPointStatus.Overflow | FloatingPointStatus.Underflow | FloatingPointStatus.Invalid;
            FloatingPointStatus status = state is null ? FloatingPointStatus.None
                : FloatingPointErrors.Scan(input, null, where, output, loop, state.Needed & relevant, op);
            NDArray result = ExecuteUnaryOp(input, op, loop, output, where);
            return status == FloatingPointStatus.None ? result : FloatingPointErrors.ReportResult(state, UfuncName(op), status, result, output);
        }
    }
}
