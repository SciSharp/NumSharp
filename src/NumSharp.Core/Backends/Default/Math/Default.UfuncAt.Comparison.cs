using System;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        [NDScoped]
        internal override unsafe void UpdateAt(NDArray a, object indices, object b, ComparisonOp operation)
        {
            ValidateAtArray(a);
            NDArray value = PrepareIndexedValue(b);
            BinaryUfuncLoop loop = ResolveIndexedComparison(a, value, operation);
            NDArray.PreparedIndex prepared = NDArray.PrepareUfuncAtIndex(a.Shape, indices);
            bool copy = ValidateAtSelection(a, value, prepared);
            NDArray target = copy ? a.copy('A') : a;
            if (loop.Left.Meta is VStringDTypeMeta || loop.Right.Meta is VStringDTypeMeta)
                RunIndexedVStringComparison(target, value, prepared, operation);
            else
                RunIndexedAt(target, value, prepared, loop.Left, loop.Right, DType.Boolean,
                    IndexedComparisonKernel(loop.Left, loop.Right, operation), default, null,
                    comparison: true, unalignedText: loop.Left.Meta is StringDTypeMeta);
            if (copy)
                UnmanagedStorage.Copyto(a, target, NPY_CASTING.NPY_NO_CASTING);
        }

        private static BinaryUfuncLoop ResolveIndexedComparison(NDArray a, NDArray b, ComparisonOp operation)
        {
            DType left = a.dtype, right = b.dtype;
            string name = UfuncName(operation);
            bool lv = left.Meta is VStringDTypeMeta, rv = right.Meta is VStringDTypeMeta;
            if (lv || rv)
            {
                if (lv && (rv || right.kind == 'U') || rv && left.kind == 'U')
                    return new BinaryUfuncLoop(left, right, DType.Boolean);
                throw NDStringUfuncs.VStringNoLoop(name, [left.Meta, right.Meta]);
            }
            if (left.Meta is StringDTypeMeta || right.Meta is StringDTypeMeta || left.kind == 'V' || right.kind == 'V')
            {
                if (left.Meta is StringDTypeMeta && left.Meta == right.Meta)
                    return new BinaryUfuncLoop(left, right, DType.Boolean);
                throw NDStringUfuncs.VStringNoLoop(name, [left.Meta, right.Meta]);
            }
            if (IsTemporal(left) || IsTemporal(right))
                return ResolveTemporalUfuncDTypes(name, left, right, left.Meta, right.Meta, default, true, left.Meta);

            (NPTypeCode l, NPTypeCode r) = ResolveAtOperandTypes(a, b);
            if (l == NPTypeCode.UInt64 && DType.From(r).kind == 'i')
                return new BinaryUfuncLoop(DType.UInt64, DType.Int64, DType.Boolean);
            if (r == NPTypeCode.UInt64 && DType.From(l).kind == 'i')
                return new BinaryUfuncLoop(DType.Int64, DType.UInt64, DType.Boolean);
            NPTypeCode type = l == r ? l : DTypePromotion.PromoteTypes(l, r);
            // A widening to complex128 preserves both binary32 components for the existing comparison kernel.
            DType computation = DType.From(type == NPTypeCode.Complex64 ? NPTypeCode.Complex : type);
            return new BinaryUfuncLoop(computation, computation, DType.Boolean);
        }

        private static (TextCompareOp Operation, int First) IndexedTextCompare(ComparisonOp operation)
            => operation switch
            {
                ComparisonOp.Equal => (TextCompareOp.Equal, 0),
                ComparisonOp.NotEqual => (TextCompareOp.NotEqual, 0),
                ComparisonOp.Less => (TextCompareOp.Less, 0),
                ComparisonOp.LessEqual => (TextCompareOp.LessEqual, 0),
                ComparisonOp.Greater => (TextCompareOp.Less, 1),
                _ => (TextCompareOp.LessEqual, 1)
            };

        private static unsafe NDInnerLoopFunc IndexedComparisonKernel(DType left, DType right, ComparisonOp operation)
        {
            if (left.Meta is StringDTypeMeta)
            {
                (TextCompareOp op, int first) = IndexedTextCompare(operation);
                int unit = left.kind == 'U' ? 4 : 1;
                return NDStringComparison.ManagedKernel(op, unit, first == 0 ? left.itemsize : right.itemsize,
                    first == 0 ? right.itemsize : left.itemsize, first);
            }
            if (IsTemporal(left))
            {
                return (p, _, _, _) =>
                {
                    long a = *(long*)p[0], b = *(long*)p[1];
                    *(bool*)p[2] = a == long.MinValue || b == long.MinValue
                        ? operation == ComparisonOp.NotEqual
                        : operation switch
                        {
                            ComparisonOp.Equal => a == b,
                            ComparisonOp.NotEqual => a != b,
                            ComparisonOp.Less => a < b,
                            ComparisonOp.LessEqual => a <= b,
                            ComparisonOp.Greater => a > b,
                            _ => a >= b
                        };
                };
            }
            ComparisonKernel kernel = DirectILKernelGenerator.GetComparisonKernel(
                new ComparisonKernelKey(left.typecode, right.typecode, operation, ExecutionPath.SimdFull));
            return (p, _, _, _) => kernel(p[0], p[1], (bool*)p[2], null, null, null, 1, 1);
        }

        private static unsafe void RunIndexedVStringComparison(NDArray target, NDArray value, NDArray.PreparedIndex prepared,
            ComparisonOp operation)
        {
            DType descriptor = DTypeRegistry.VString.default_descr();
            using NDArray leftCell = target.Storage.IsVString ? null : new NDArray(descriptor, Shape.NewScalar(), fillZeros: true);
            using NDArray rightCell = value.Storage.IsVString ? null : new NDArray(descriptor, Shape.NewScalar(), fillZeros: true);
            VStringAllocator left = GetAtAllocator(leftCell ?? target), right = GetAtAllocator(rightCell ?? value);
            NDCastInfo castLeft = leftCell is null ? null : AtTextCast(target, leftCell);
            NDCastInfo castRight = rightCell is null ? null : AtTextCast(value, rightCell);
            DType na = NDVStringCells.EffectiveNADescr((leftCell ?? target).dtype, (rightCell ?? value).dtype);
            byte[] defaultText = NDUtf8.Encode(na.VString.default_string);
            (TextCompareOp op, int first) = IndexedTextCompare(operation);
            NDInnerLoopFunc compare = NDVStringComparison.ManagedKernel(op, first);
            NDInnerLoopFunc kernel = (p, strides, count, _) =>
            {
                if (leftCell is not null)
                {
                    castLeft.Run((byte*)p[0], 0, (byte*)leftCell.Address, 0, 1);
                    p[0] = leftCell.Address;
                }
                if (rightCell is not null)
                {
                    castRight.Run((byte*)p[1], 0, (byte*)rightCell.Address, 0, 1);
                    p[1] = rightCell.Address;
                }
                fixed (byte* data = defaultText)
                {
                    VStringPairAux context = new()
                    {
                        ArenaA = (first == 0 ? left : right).ArenaBase,
                        ArenaB = (first == 0 ? right : left).ArenaBase,
                        DefaultText = defaultText.Length == 0 ? null : data,
                        DefaultSize = defaultText.Length,
                        Rule = NDVStringCells.RuleOf(na),
                        Ufunc = (byte)operation
                    };
                    compare(p, strides, count, &context);
                }
            };
            RunIndexedAt(target, value, prepared, target.dtype, value.dtype, DType.Boolean, kernel, default, null,
                comparison: true, unalignedText: true);
        }
    }
}
