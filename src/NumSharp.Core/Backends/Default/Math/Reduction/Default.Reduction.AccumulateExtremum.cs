using System;
using System.Numerics;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;
using static NumSharp.Backends.NumPyMinMaxReduce;

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        [NDAnchored]
        internal override NDArray AccumulateExtremum(NDArray array, NDAxis? axis, DType dtype, NDArray @out, BinaryOp operation)
        {
            UfuncLoopCode(dtype);
            if (HasTemporalReductionOperand(array, dtype, @out))
                return AccumulateTemporal(array, axis, dtype, @out, operation);
            ReductionArguments.ValidateParsedArguments(@out, null);
            int ax = NDAxis.NormalizeUfuncSingleAxis(axis, array.ndim, "accumulate");

            MinMaxOp op = ExtremumReductionOperation(operation);
            string name = NumPyMinMaxReduce.UfuncName(op);
            bool maximum = IsMaxLike(op);
            bool ignoreNaN = op is MinMaxOp.FMax or MinMaxOp.FMin;
            DType inputType = array.dtype;
            DType first = dtype ?? @out?.dtype ?? inputType;
            if (ignoreNaN && (inputType.Meta is VStringDTypeMeta || first.Meta is VStringDTypeMeta))
                throw NDStringUfuncs.VStringNoLoop(name, [dtype?.Meta ?? @out?.dtype.Meta, inputType.Meta], dtype?.Meta);
            if (!ignoreNaN && dtype is null && inputType.Meta is VStringDTypeMeta && first.Meta is VStringDTypeMeta)
                return AccumulateTextExtremum(array, ax, @out, name, maximum);
            if (inputType.Meta is VStringDTypeMeta || first.GetTypeCode() == NPTypeCode.String ||
                (dtype is null && inputType.GetTypeCode() == NPTypeCode.String))
            {
                if (dtype is not null)
                    throw NDStringUfuncs.VStringNoLoop(name, [first.Meta, inputType.Meta], first.Meta);
                throw NDStringUfuncs.NoLoop(name, first, inputType);
            }

            DType loop = dtype ?? (@out is null ? inputType : DTypePromotion.PromoteTypes(first, inputType));
            if (!loop.isnative)
                loop = loop.WithByteOrder(DType.NPY_NATIVE);
            if (@out is not null && !SameDimensions(@out.Shape, array.Shape))
                throw MisfitOutError(@out, array, ax, loop);
            if (@out is not null && array.size == 0)
                return @out;

            // Dtypes that share a storage lane may differ in byte order. Copy using the full descriptor.
            using NDArray cast = inputType == loop && array.Storage.IsDataAligned ? null : array.astype(loop);
            NDArray input = cast ?? array;
            bool direct = @out is not null && @out.dtype == loop && @out.Storage.IsDataAligned &&
                (NDMemOverlap.IsElementwiseAlias(input, @out) ||
                 NDMemOverlap.SolveMayShareMemory(@out, input, maxWork: 1) == MemOverlap.No);
            NDArray result = direct ? @out : @out?.typecode == NPTypeCode.String
                ? @out.astype(loop) // The iterator reads a read/write text operand into the temporary before writing it back.
                : NewArray(loop, AccumulateOutputLayout(array.Shape), fillZeros: false);
            try
            {
                if (result.size != 0)
                    RunExtremumScan(input.Storage, result.Storage, ax, maximum, ignoreNaN);
                if (@out is null || direct)
                    return result;
                UnmanagedStorage.Copyto(@out, result, NPY_CASTING.NPY_UNSAFE_CASTING);
                result.Dispose();
                return @out;
            }
            catch
            {
                if (!direct)
                    result.Dispose();
                throw;
            }
        }

        private NDArray AccumulateTextExtremum(NDArray array, int axis, NDArray @out, string name, bool maximum)
        {
            if (NDStringUfuncs.VStringReduceLoopAnswer(maximum ? "max" : "min", array, null, @out) is Exception error)
                throw error;
            DType loop = @out?.dtype ?? array.dtype;
            if (@out is not null && loop.VString.HasNAObject && !array.dtype.VString.HasNAObject)
                throw new TypeError($"the resolved dtypes are not compatible with {name}.accumulate. " +
                    $"Resolved ({loop.ToString(true)}, {array.dtype.ToString(true)}, {loop.ToString(true)})");
            if (@out is not null && !SameDimensions(@out.Shape, array.Shape))
                throw MisfitOutError(@out, array, axis, loop);

            NDArray result = @out ?? NewArray(loop, AccumulateOutputLayout(array.Shape), fillZeros: true);
            try
            {
                if (result.size != 0)
                    NDVStringReduction.AccumulateExtremum(array, result, axis, maximum);
                return result;
            }
            catch
            {
                if (@out is null)
                    result.Dispose();
                throw;
            }
        }

        private static void RunExtremumScan(UnmanagedStorage input, UnmanagedStorage output, int axis, bool maximum, bool ignoreNaN)
        {
            switch (output.TypeCode)
            {
                case NPTypeCode.Boolean: RunExtremumScan<bool, BoolOrScan, BoolAndScan>(input, output, axis, maximum); break;
                case NPTypeCode.Byte: RunOrdinaryExtremumScan<byte>(input, output, axis, maximum); break;
                case NPTypeCode.SByte: RunOrdinaryExtremumScan<sbyte>(input, output, axis, maximum); break;
                case NPTypeCode.Int16: RunOrdinaryExtremumScan<short>(input, output, axis, maximum); break;
                case NPTypeCode.UInt16: RunOrdinaryExtremumScan<ushort>(input, output, axis, maximum); break;
                case NPTypeCode.Int32: RunOrdinaryExtremumScan<int>(input, output, axis, maximum); break;
                case NPTypeCode.UInt32: RunOrdinaryExtremumScan<uint>(input, output, axis, maximum); break;
                case NPTypeCode.Int64: RunOrdinaryExtremumScan<long>(input, output, axis, maximum); break;
                case NPTypeCode.UInt64: RunOrdinaryExtremumScan<ulong>(input, output, axis, maximum); break;
                case NPTypeCode.Char: RunExtremumScan<char, CharMaxRule, CharMinRule>(input, output, axis, maximum); break;
                case NPTypeCode.Half:
                    if (ignoreNaN)
                        RunExtremumScan<Half, HalfFMaxRule, HalfFMinRule>(input, output, axis, maximum);
                    else
                        RunExtremumScan<Half, HalfMaxRule, HalfMinRule>(input, output, axis, maximum);
                    break;
                case NPTypeCode.Single: RunFloatingExtremumScan<float>(input, output, axis, maximum, ignoreNaN); break;
                case NPTypeCode.Double: RunFloatingExtremumScan<double>(input, output, axis, maximum, ignoreNaN); break;
                case NPTypeCode.Decimal: RunExtremumScan<decimal, DecimalMaxRule, DecimalMinRule>(input, output, axis, maximum); break;
                case NPTypeCode.Complex64:
                    if (ignoreNaN)
                        RunExtremumScan<Complex64, Complex64FMaxRule, Complex64FMinRule>(input, output, axis, maximum);
                    else
                        RunExtremumScan<Complex64, Complex64MaxRule, Complex64MinRule>(input, output, axis, maximum);
                    break;
                case NPTypeCode.Complex:
                    if (ignoreNaN)
                        RunExtremumScan<Complex, ComplexFMaxRule, ComplexFMinRule>(input, output, axis, maximum);
                    else
                        RunExtremumScan<Complex, ComplexMaxRule, ComplexMinRule>(input, output, axis, maximum);
                    break;
                default: throw new NotSupportedException($"Cannot accumulate extrema with dtype {output.Descr}.");
            }
        }

        private static void RunFloatingExtremumScan<T>(UnmanagedStorage input, UnmanagedStorage output, int axis,
            bool maximum, bool ignoreNaN) where T : unmanaged, IFloatingPointIeee754<T>
        {
            if (ignoreNaN)
                RunExtremumScan<T, LaneScan<T, FMaxLane<T>>, LaneScan<T, FMinLane<T>>>(input, output, axis, maximum);
            else
                RunOrdinaryExtremumScan<T>(input, output, axis, maximum);
        }

        private static void RunOrdinaryExtremumScan<T>(UnmanagedStorage input, UnmanagedStorage output, int axis, bool maximum)
            where T : unmanaged, INumber<T>
            => RunExtremumScan<T, LaneScan<T, MaxLane<T>>, LaneScan<T, MinLane<T>>>(input, output, axis, maximum);

        private static void RunExtremumScan<T, TMax, TMin>(UnmanagedStorage input, UnmanagedStorage output, int axis, bool maximum)
            where T : unmanaged
            where TMax : struct, ISequentialNanRule<T>
            where TMin : struct, ISequentialNanRule<T>
        {
            if (maximum)
                NDAxisIter.ExecuteSameType<T, SequentialScan<T, TMax>>(input, output, axis);
            else
                NDAxisIter.ExecuteSameType<T, SequentialScan<T, TMin>>(input, output, axis);
        }

        private readonly struct LaneScan<T, TLane> : ISequentialNanRule<T>
            where T : unmanaged, INumber<T>
            where TLane : struct, ILane<T>
        {
            public static T Fold(T acc, T next) => TLane.S(acc, next);
        }

        private readonly struct BoolOrScan : ISequentialNanRule<bool>
        {
            public static bool Fold(bool acc, bool next) => acc | next;
        }

        private readonly struct BoolAndScan : ISequentialNanRule<bool>
        {
            public static bool Fold(bool acc, bool next) => acc & next;
        }

        private readonly struct SequentialScan<T, TRule> : INDAxisSameTypeKernel<T>
            where T : unmanaged
            where TRule : struct, ISequentialNanRule<T>
        {
            public static unsafe void Execute(T* src, T* dst, long srcStride, long dstStride, long length)
            {
                T acc = *src;
                *dst = acc;
                for (long i = 1; i < length; i++)
                {
                    src += srcStride;
                    dst += dstStride;
                    acc = TRule.Fold(acc, *src);
                    *dst = acc;
                }
            }
        }
    }
}
