using System;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// NumPy add.accumulate and multiply.accumulate with a float16 loop. The caller has
        /// normalized the axis and handled scalars, empty inputs and single-element vectors.
        /// </summary>
        private unsafe NDArray ScanHalf(NDArray input, int? axis, bool multiply)
        {
            var shape = input.Shape;
            if (axis is null || input.ndim == 1)
            {
                // A single line can be read directly, including reversed and broadcast vectors.
                // Otherwise do NumPy's C-order ravel and loop cast in the output buffer itself.
                bool direct = input.GetTypeCode == NPTypeCode.Half && (input.ndim == 1 || shape.IsContiguous);
                var result = direct
                    ? NewArray(NPTypeCode.Half, Shape.Vector(input.size), false)
                    : NDIter.CopyAs(NPTypeCode.Half, input, 'C');
                if (result.ndim != 1)
                    result.Storage.Reshape(Shape.Vector(input.size));

                ushort* dst = (ushort*)result.Address;
                ushort* src = direct ? (ushort*)input.Address + shape.offset : dst;
                long step = direct && input.ndim == 1 ? shape.strides[0] : 1;
                ILKernelGenerator.ScanHalfLine(src, step, dst, 1, input.size, multiply);
                GC.KeepAlive(input);
                return result;
            }

            int ax = axis.Value;
            var layout = AccumulateOutputLayout(shape);
            using var cast = input.GetTypeCode == NPTypeCode.Half ? null : CastInUfuncLayout(input, NPTypeCode.Half);
            var operand = cast ?? input;
            if (TryScanRows(operand, ax, NPTypeCode.Half, layout, multiply, out var rows))
                return rows;

            return AccumulateAxis(operand, ax, NPTypeCode.Half, layout,
                multiply ? ILKernelGenerator.ScanHalfProduct : ILKernelGenerator.ScanHalfSum);
        }
    }
}
