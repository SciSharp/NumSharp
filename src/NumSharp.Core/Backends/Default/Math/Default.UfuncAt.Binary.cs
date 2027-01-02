using System;
using System.Numerics;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        private static bool IsAdditionalIndexedBinary(BinaryOp operation) => operation is
            BinaryOp.FloorDivide or BinaryOp.Power or BinaryOp.FloatPower or BinaryOp.Fmod or
            BinaryOp.LeftShift or BinaryOp.RightShift or BinaryOp.Gcd or BinaryOp.Lcm or
            BinaryOp.ATan2 or BinaryOp.Hypot or BinaryOp.LogAddExp or BinaryOp.LogAddExp2 or
            BinaryOp.NextAfter or BinaryOp.CopySign or BinaryOp.Heaviside or BinaryOp.Ldexp;

        private static unsafe (DType Left, DType Right, DType Output, NDInnerLoopFunc Kernel) ResolveAdditionalIndexedBinary(
            NDArray left, NDArray right, BinaryOp operation)
        {
            string name = UfuncName(operation);
            DType a = left.dtype, b = right.dtype;
            if (operation == BinaryOp.Ldexp)
                return ResolveIndexedLdexp(a, b);
            if (a.Meta is VStringDTypeMeta || b.Meta is VStringDTypeMeta)
                throw NDStringUfuncs.VStringNoLoop(name, [a.Meta, b.Meta]);
            if (a.kind is 'V' or 'S' or 'U' || b.kind is 'V' or 'S' or 'U')
                throw operation is BinaryOp.Gcd or BinaryOp.Lcm
                    ? NDStringUfuncs.NoLoop(name, a, b) : IndexedSafeLoopError(name);
            if (IsTemporal(a) || IsTemporal(b))
            {
                if (operation == BinaryOp.FloorDivide)
                {
                    BinaryUfuncLoop time = ResolveTemporalUfuncDTypes(name, a, b, a.Meta, b.Meta, default, false, a.Meta);
                    if (time.Output == DType.Int64)
                        return (time.Left, time.Right, time.Output, IndexedTimeDeltaFloorRatio);
                    return ResolveIndexedTemporal(a, b, BinaryOp.Divide);
                }
                throw operation is BinaryOp.Gcd or BinaryOp.Lcm
                    ? NDStringUfuncs.VStringNoLoop(name, [a.Meta, b.Meta]) : IndexedSafeLoopError(name);
            }

            bool floatTier = IsFloatTierUfunc(name);
            bool complex = a.kind == 'c' || b.kind == 'c';
            if (floatTier && complex)
                throw IndexedSafeLoopError(name);
            NPTypeCode type;
            if (operation == BinaryOp.FloatPower)
                type = FloatPowerLoop(a.Meta, b.Meta).TypeCode;
            else if (floatTier)
            {
                (NPTypeCode l, NPTypeCode r) = ResolveAtOperandTypes(left, right);
                type = PromoteATan2Binary(l, r);
            }
            else
                type = ResolveAtLoop(left, right);

            if (type == NPTypeCode.Boolean && operation is BinaryOp.FloorDivide or BinaryOp.Power or BinaryOp.Fmod or
                BinaryOp.LeftShift or BinaryOp.RightShift)
                type = NPTypeCode.SByte;
            if (operation is BinaryOp.LeftShift or BinaryOp.RightShift && !type.IsInteger() && type != NPTypeCode.Char ||
                operation is BinaryOp.FloorDivide or BinaryOp.Fmod && complex)
                throw IndexedSafeLoopError(name);
            if (operation is BinaryOp.Gcd or BinaryOp.Lcm && !type.IsInteger() && type != NPTypeCode.Char)
                throw NDStringUfuncs.VStringNoLoop(name, [a.Meta, b.Meta]);

            DType loop = DType.From(type);
            NDInnerLoopFunc kernel = operation switch
            {
                BinaryOp.Power => IndexedPowerKernel(type),
                BinaryOp.FloatPower => IndexedNumericKernel(BinaryOp.Power, type),
                _ => null
            };
            return (loop, loop, loop, kernel);
        }

        private static unsafe void IndexedTimeDeltaFloorRatio(void** pointers, long* strides, long count, void* state)
        {
            long a = *(long*)pointers[0], b = *(long*)pointers[1];
            *(long*)pointers[2] = a == long.MinValue || b == long.MinValue ? 0 : NDDivision.FloorDivInt64(a, b);
        }

        private static bool TryRunIndexedBinary1D(NDArray target, NDArray value, NDArray.PreparedIndex prepared, NDInnerLoopFunc kernel)
        {
            NDArray indices = GetIndexed1DIndices(target, value, prepared);
            if (indices is null)
                return false;
            if (indices.typecode == NPTypeCode.Int64)
                RunIndexedBinary1D<long>(target, value, indices, kernel);
            else
                RunIndexedBinary1D<int>(target, value, indices, kernel);
            return true;
        }

        private static unsafe void RunIndexedBinary1D<TIndex>(NDArray target, NDArray value, NDArray indices, NDInnerLoopFunc kernel)
            where TIndex : unmanaged, IBinaryInteger<TIndex>
        {
            int targetSize = target.dtype.itemsize, valueSize = value.dtype.itemsize;
            byte* lhs = (byte*)target.Address + target.Shape.offset * targetSize;
            byte* rhs = (byte*)value.Address + value.Shape.offset * valueSize;
            TIndex* keys = (TIndex*)indices.Address + indices.Shape.offset;
            long length = target.size, count = indices.size;
            long lhsStride = target.Shape.strides[0] * targetSize;
            long rhsStride = value.size <= 1 ? 0 : value.Shape.strides[0] * valueSize;
            long indexStride = indices.Shape.strides[0];
            void** pointers = stackalloc void*[3];
            long* strides = stackalloc long[3] { targetSize, valueSize, targetSize };
            bool negativePower = false;

            for (long i = 0; i < count; i++)
            {
                long index = long.CreateTruncating(keys[i * indexStride]);
                byte* cell = lhs + (index < 0 ? index + length : index) * lhsStride;
                pointers[0] = cell;
                pointers[1] = rhs + i * rhsStride;
                pointers[2] = cell;
                kernel(pointers, strides, 1, &negativePower);
            }
            GC.KeepAlive(target);
            GC.KeepAlive(value);
            GC.KeepAlive(indices);
            if (negativePower)
                throw new ValueError("Integers to negative integer powers are not allowed.");
        }
    }
}
