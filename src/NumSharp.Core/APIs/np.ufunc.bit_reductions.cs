using System;
using System.Reflection;
using System.Runtime.InteropServices;
using NumSharp.Backends.Kernels;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            public static partial class logical_and
            {
                /// <summary>Applies logical AND along an axis. The default axis is 0.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the given axes together, or every axis when null.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceBits(array, axis, dtype, @out, keepdims, initial, @where, BinaryOp.BitwiseAnd, logical: true);

                /// <summary>Accumulates along one axis, starting from its first element.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates along the axis in a single-axis tuple.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateBits(array, axis, dtype, @out, BinaryOp.BitwiseAnd, logical: true);

                /// <summary>Reduces each indexed segment along an axis.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtBits(array, indices, axis, dtype, @out, BinaryOp.BitwiseAnd, logical: true);
            }

            public static partial class logical_or
            {
                /// <summary>Applies logical OR along an axis. The default axis is 0.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the given axes together, or every axis when null.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceBits(array, axis, dtype, @out, keepdims, initial, @where, BinaryOp.BitwiseOr, logical: true);

                /// <summary>Accumulates along one axis, starting from its first element.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates along the axis in a single-axis tuple.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateBits(array, axis, dtype, @out, BinaryOp.BitwiseOr, logical: true);

                /// <summary>Reduces each indexed segment along an axis.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtBits(array, indices, axis, dtype, @out, BinaryOp.BitwiseOr, logical: true);
            }

            public static partial class logical_xor
            {
                /// <summary>Applies logical XOR along an axis. The default axis is 0.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the given axes together, or every axis when null.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceBits(array, axis, dtype, @out, keepdims, initial, @where, BinaryOp.BitwiseXor, logical: true);

                /// <summary>Accumulates along one axis, starting from its first element.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates along the axis in a single-axis tuple.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateBits(array, axis, dtype, @out, BinaryOp.BitwiseXor, logical: true);

                /// <summary>Reduces each indexed segment along an axis.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtBits(array, indices, axis, dtype, @out, BinaryOp.BitwiseXor, logical: true);
            }

            public static partial class bitwise_and
            {
                /// <summary>Applies bitwise AND along an axis. The default axis is 0.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the given axes together, or every axis when null.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceBits(array, axis, dtype, @out, keepdims, initial, @where, BinaryOp.BitwiseAnd, logical: false);

                /// <summary>Accumulates along one axis, starting from its first element.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates along the axis in a single-axis tuple.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateBits(array, axis, dtype, @out, BinaryOp.BitwiseAnd, logical: false);

                /// <summary>Reduces each indexed segment along an axis.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtBits(array, indices, axis, dtype, @out, BinaryOp.BitwiseAnd, logical: false);
            }

            public static partial class bitwise_or
            {
                /// <summary>Applies bitwise OR along an axis. The default axis is 0.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the given axes together, or every axis when null.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceBits(array, axis, dtype, @out, keepdims, initial, @where, BinaryOp.BitwiseOr, logical: false);

                /// <summary>Accumulates along one axis, starting from its first element.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates along the axis in a single-axis tuple.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateBits(array, axis, dtype, @out, BinaryOp.BitwiseOr, logical: false);

                /// <summary>Reduces each indexed segment along an axis.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtBits(array, indices, axis, dtype, @out, BinaryOp.BitwiseOr, logical: false);
            }

            public static partial class bitwise_xor
            {
                /// <summary>Applies bitwise XOR along an axis. The default axis is 0.</summary>
                public static NDArray reduce(NDArray array, [Optional, DefaultParameterValue(0)] int axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces the given axes together, or every axis when null.</summary>
                public static NDArray reduce(NDArray array, int[] axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => reduce(array, (NDAxis?)axis, dtype, @out, keepdims, initial, @where);

                /// <summary>Reduces with NumPy's axis, dtype, output, initial and mask arguments.</summary>
                public static NDArray reduce(NDArray array, NDAxis? axis,
                    [Optional, DefaultParameterValue(null)] DType dtype, [Optional, DefaultParameterValue(null)] NDArray @out,
                    [Optional, DefaultParameterValue(false)] bool keepdims, [Optional] object initial, [Optional, DefaultParameterValue(null)] NDArray @where)
                    => ReduceBits(array, axis, dtype, @out, keepdims, initial, @where, BinaryOp.BitwiseXor, logical: false);

                /// <summary>Accumulates along one axis, starting from its first element.</summary>
                public static NDArray accumulate(NDArray array, int axis = 0, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates along the axis in a single-axis tuple.</summary>
                public static NDArray accumulate(NDArray array, int[] axis, DType dtype = null, NDArray @out = null)
                    => accumulate(array, (NDAxis?)axis, dtype, @out);

                /// <summary>Accumulates with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray accumulate(NDArray array, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => AccumulateBits(array, axis, dtype, @out, BinaryOp.BitwiseXor, logical: false);

                /// <summary>Reduces each indexed segment along an axis.</summary>
                public static NDArray reduceat(NDArray array, object indices, int axis = 0, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments along the axis in a single-axis tuple.</summary>
                public static NDArray reduceat(NDArray array, object indices, int[] axis, DType dtype = null, NDArray @out = null)
                    => reduceat(array, indices, (NDAxis?)axis, dtype, @out);

                /// <summary>Reduces indexed segments with NumPy's axis, dtype and output arguments.</summary>
                public static NDArray reduceat(NDArray array, object indices, NDAxis? axis, DType dtype = null, NDArray @out = null)
                    => ReduceAtBits(array, indices, axis, dtype, @out, BinaryOp.BitwiseXor, logical: false);
            }

            [ArrayWrap(nameof(array))]
            private static NDArray ReduceBits(NDArray array, NDAxis? axis, DType dtype, NDArray @out, bool keepdims,
                object initial, NDArray @where, BinaryOp operation, bool logical)
            {
                ArgumentNullException.ThrowIfNull(array);
                return array.TensorEngine.ReduceBits(array, axis, dtype, @out, keepdims, initial != Missing.Value,
                    initial == Missing.Value ? null : initial, @where, operation, logical);
            }

            [ArrayWrap(nameof(array))]
            private static NDArray AccumulateBits(NDArray array, NDAxis? axis, DType dtype, NDArray @out, BinaryOp operation,
                bool logical)
            {
                ArgumentNullException.ThrowIfNull(array);
                return array.TensorEngine.AccumulateBits(array, axis, dtype, @out, operation, logical);
            }

            [ArrayWrap(nameof(array))]
            private static NDArray ReduceAtBits(NDArray array, object indices, NDAxis? axis, DType dtype, NDArray @out,
                BinaryOp operation, bool logical)
            {
                ArgumentNullException.ThrowIfNull(array);
                return array.TensorEngine.ReduceAtBits(array, indices, axis, dtype, @out, operation, logical);
            }
        }
    }
}
