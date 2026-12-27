using System;
using System.Numerics;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;
using System.Threading;

namespace NumSharp.Backends.Kernels
{
    public static partial class DirectILKernelGenerator
    {
        // In these dense cases the input dtype determines the entire key. Keep a
        // direct reference to the cached delegate so short calls avoid hashing it.
        private static readonly UnaryKernel[] SignSlots = new UnaryKernel[(int)NPTypeCode.Half + 1];
        private static readonly UnaryKernel[] AngleSlots = new UnaryKernel[(int)NPTypeCode.Half + 1];

        private static UnaryKernel DenseUnaryKernel(UnaryKernel[] slots, UnaryKernelKey key)
        {
            ref var slot = ref slots[(int)key.InputType];
            if (Volatile.Read(ref slot) is { } cached)
                return cached;
            var kernel = _unaryCache.GetOrAdd(key, GenerateUnaryKernel);
            Volatile.Write(ref slot, kernel);
            return kernel;
        }

        internal static void ClearUnaryKernels()
        {
            _unaryCache.Clear();
            Array.Clear(SignSlots);
            Array.Clear(AngleSlots);
        }

        // NumPy loops.c.src: x > 0 ? 1 : x < 0 ? -1 : x == 0 ? 0 : x.
        // A true integer mask already is -1. The unsigned result can only be 0 or 1.
        private static void EmitVectorSign(ILGenerator il, VectorLane lane, NPTypeCode type)
        {
            void Call(MethodInfo method) => il.EmitCall(OpCodes.Call, method, null);
            // For narrow integers a clamp takes just one or two packed min/max
            // instructions. This also handles the most negative value without abs.
            if (type is NPTypeCode.Byte or NPTypeCode.UInt16 or NPTypeCode.UInt32 or
                        NPTypeCode.SByte or NPTypeCode.Int16 or NPTypeCode.Int32)
            {
                if (type is NPTypeCode.SByte or NPTypeCode.Int16 or NPTypeCode.Int32)
                {
                    EmitIntegerVector(il, lane, -1);
                    Call(lane.Binary("Max"));
                }
                Call(VectorMethodCache.One(lane.Bits, lane.Element));
                Call(lane.Binary("Min"));
                return;
            }

            if (type == NPTypeCode.Half)
            {
                // A Half has no BCL arithmetic lane. Compare the magnitude as a signed
                // word, retaining NaN bits and clearing the sign on either zero.
                var word = new VectorLane(lane.Bits, NPTypeCode.Int16);
                lane.As(il, word.Element);
                var raw = il.DeclareLocal(word.Register);
                il.Emit(OpCodes.Stloc, raw);
                EmitMagnitudeIsNaN(il, word, raw, short.MaxValue, 0x7c00);
                il.Emit(OpCodes.Ldloc, raw);
                il.Emit(OpCodes.Ldloc, raw);
                EmitIntegerVector(il, word, short.MaxValue);
                Call(word.Binary("BitwiseAnd"));
                Call(VectorMethodCache.Zero(word.Bits, word.Element));
                Call(VectorMethodCache.Equals(word.Bits, word.Element));
                Call(VectorMethodCache.Zero(word.Bits, word.Element));
                il.Emit(OpCodes.Ldloc, raw);
                EmitIntegerVector(il, word, short.MinValue);
                Call(word.Binary("BitwiseAnd"));
                EmitIntegerVector(il, word, 0x3c00);
                Call(word.Binary("BitwiseOr"));
                Call(VectorMethodCache.ConditionalSelect(word.Bits, word.Element));
                Call(VectorMethodCache.ConditionalSelect(word.Bits, word.Element));
                lane.From(il, word.Element);
                return;
            }

            var x = il.DeclareLocal(lane.Register);
            il.Emit(OpCodes.Stloc, x);
            void Load() => il.Emit(OpCodes.Ldloc, x);
            // SSE2 lacks a packed 64-bit compare. Extract the sign bits of x
            // and -x instead. Their OR is nonzero for every nonzero unsigned x.
            if (type is NPTypeCode.Int64 or NPTypeCode.UInt64 && Sse2.IsSupported && !Sse42.IsSupported)
            {
                void HighBit()
                {
                    il.Emit(OpCodes.Ldc_I4, 63);
                    Call(VectorMethodCache.ShiftByScalar(lane.Bits, lane.Element, "ShiftRightLogical"));
                }

                Call(VectorMethodCache.Zero(lane.Bits, lane.Element));
                Load();
                Call(lane.Binary("Subtract"));
                if (type == NPTypeCode.Int64)
                {
                    HighBit();
                    Call(VectorMethodCache.Zero(lane.Bits, lane.Element));
                    Load();
                    HighBit();
                    Call(lane.Binary("Subtract"));
                    Call(lane.Binary("BitwiseOr"));
                }
                else
                {
                    Load();
                    Call(lane.Binary("BitwiseOr"));
                    HighBit();
                }
                return;
            }

            bool real = type is NPTypeCode.Single or NPTypeCode.Double;
            if (real)
            {
                Load();
                Load();
                Call(VectorMethodCache.Equals(lane.Bits, lane.Element));
            }

            Load();
            Call(VectorMethodCache.Zero(lane.Bits, lane.Element));
            Call(VectorMethodCache.GreaterThan(lane.Bits, lane.Element));
            Call(VectorMethodCache.One(lane.Bits, lane.Element));
            Call(lane.Binary("BitwiseAnd"));
            if (real || type == NPTypeCode.Int64)
            {
                Load();
                Call(VectorMethodCache.Zero(lane.Bits, lane.Element));
                Call(VectorMethodCache.LessThan(lane.Bits, lane.Element));
                if (real)
                {
                    if (type == NPTypeCode.Single) il.Emit(OpCodes.Ldc_R4, -1f);
                    else il.Emit(OpCodes.Ldc_R8, -1d);
                    Call(VectorMethodCache.CreateBroadcast(lane.Bits, lane.Element));
                    Call(lane.Binary("BitwiseAnd"));
                }
                Call(lane.Binary("BitwiseOr"));
            }
            if (real)
            {
                Load();
                Call(VectorMethodCache.ConditionalSelect(lane.Bits, lane.Element));
            }
        }

        // Keep the scalar fallback and tails independent of Math.Sign's NaN
        // exception and its branches on the sign of every element.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float SignSingle(float value)
        {
            int bits = BitConverter.SingleToInt32Bits(value);
            int magnitude = bits & int.MaxValue;
            return magnitude > 0x7f800000 ? value : magnitude == 0 ? 0f :
                BitConverter.Int32BitsToSingle((bits & int.MinValue) | 0x3f800000);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static double SignDouble(double value)
        {
            long bits = BitConverter.DoubleToInt64Bits(value);
            long magnitude = bits & long.MaxValue;
            return magnitude > 0x7ff0000000000000L ? value : magnitude == 0 ? 0d :
                BitConverter.Int64BitsToDouble((bits & long.MinValue) | 0x3ff0000000000000L);
        }

        // Dense real angle is atan2(+0, x). Unsigned arrays are zero-filled by the driver.
        // Both the allocating API and a staged expression use the same dense kernel.
        internal static unsafe void RealAngle(NPTypeCode type, void* input, void* output, long n)
        {
            if (type == NPTypeCode.Decimal || !Enabled)
            {
                ScalarRealAngle(type, input, output, n);
                return;
            }
            var key = new UnaryKernelKey(type, DefaultEngine.AngleRealTier(type), UnaryOp.Angle, true);
            DenseUnaryKernel(AngleSlots, key)(input, output, null, null, 0, n);
        }

        private static bool IsDenseRealAngle(UnaryKernelKey key)
            => key.InputType is NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double or
                   NPTypeCode.SByte or NPTypeCode.Int16 or NPTypeCode.Int32 or NPTypeCode.Int64
               && key.OutputType == DefaultEngine.AngleRealTier(key.InputType);

        private static NPTypeCode AngleLane(NPTypeCode type) => type switch
        {
            NPTypeCode.Half => NPTypeCode.Int16,
            NPTypeCode.Single => NPTypeCode.Int32,
            NPTypeCode.Double => NPTypeCode.Int64,
            _ => type
        };

        private static void EmitLaneConstant(ILGenerator il, Type element, long value)
        {
            if (element == typeof(long)) il.Emit(OpCodes.Ldc_I8, value);
            else il.Emit(OpCodes.Ldc_I4, (int)value);
        }

        private static void EmitIntegerVector(ILGenerator il, VectorLane lane, long value)
        {
            EmitLaneConstant(il, lane.Element, value);
            il.EmitCall(OpCodes.Call, VectorMethodCache.CreateBroadcast(lane.Bits, lane.Element), null);
        }

        private static void EmitMagnitudeIsNaN(ILGenerator il, VectorLane lane, LocalBuilder raw, long mask, long infinity)
        {
            il.Emit(OpCodes.Ldloc, raw);
            EmitIntegerVector(il, lane, mask);
            il.EmitCall(OpCodes.Call, lane.Binary("BitwiseAnd"), null);
            EmitIntegerVector(il, lane, infinity);
            il.EmitCall(OpCodes.Call, VectorMethodCache.GreaterThan(lane.Bits, lane.Element), null);
        }

        private const short HalfPiBits = 0x4248;

        // .NET 8 can fold the constant back into a memory operand on every
        // packed AND, twice per signed-byte input vector. Broadcast it once.
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static short AnglePi16() => HalfPiBits;

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static long AnglePi64() => BitConverter.DoubleToInt64Bits(Math.PI);

        private static (long pi, long magnitude, long infinity, long quiet) AngleBits(NPTypeCode output)
            => output switch
            {
                NPTypeCode.Half => (HalfPiBits, (long)short.MaxValue, 0x7c00L, 0x0200L),
                NPTypeCode.Single => ((long)BitConverter.SingleToInt32Bits(MathF.PI), (long)int.MaxValue, 0x7f800000L, 0x00400000L),
                _ => (BitConverter.DoubleToInt64Bits(Math.PI), long.MaxValue, 0x7ff0000000000000L, 0x0008000000000000L)
            };

        // Load and store the raw signed representation. Integer inputs need only
        // a sign mask, including the three cases that widen the output.
        private static void EmitRealAngleScalar(ILGenerator il, UnaryKernelKey key)
        {
            var input = AngleLane(key.InputType);
            var output = AngleLane(key.OutputType);
            var element = GetClrType(output);
            var (pi, _, infinity, quiet) = AngleBits(key.OutputType);
            EmitLoadIndirect(il, input);
            if (key.IsSameType)
            {
                EmitLaneConstant(il, element, pi);
                EmitLaneConstant(il, element, infinity);
                EmitLaneConstant(il, element, quiet);
                il.EmitCall(OpCodes.Call, GetGenericHelper(nameof(FloatAngleValue), element), null);
            }
            else
            {
                EmitLaneConstant(il, GetClrType(input), 0);
                il.Emit(OpCodes.Clt);
                il.Emit(OpCodes.Neg);
                if (output == NPTypeCode.Int64) il.Emit(OpCodes.Conv_I8);
                EmitLaneConstant(il, element, pi);
                il.Emit(OpCodes.And);
            }
            EmitStoreIndirect(il, output);
        }

        // Signed bit patterns include negative zero. Quiet NaNs without losing the payload.
        private static void EmitRealAngleVector(ILGenerator il, UnaryKernelKey key, VectorLane input, VectorLane output,
            LocalBuilder pi)
        {
            var (_, magnitude, infinity, quiet) = AngleBits(key.OutputType);
            void Call(MethodInfo method) => il.EmitCall(OpCodes.Call, method, null);
            void SelectPi()
            {
                il.Emit(OpCodes.Ldloc, pi);
                Call(output.Binary("BitwiseAnd"));
            }

            if (key.IsSameType)
            {
                var raw = il.DeclareLocal(input.Register);
                il.Emit(OpCodes.Stloc, raw);
                EmitMagnitudeIsNaN(il, input, raw, magnitude, infinity);
                il.Emit(OpCodes.Ldloc, raw);
                EmitIntegerVector(il, input, quiet);
                Call(input.Binary("BitwiseOr"));
                il.Emit(OpCodes.Ldloc, raw);
            }

            Call(VectorMethodCache.Zero(input.Bits, input.Element));
            Call(VectorMethodCache.LessThan(input.Bits, input.Element));
            if (input.Count != output.Count)
            {
                // Sign-extend the mask. Push upper first so the loop stores lower first.
                var mask = il.DeclareLocal(input.Register);
                il.Emit(OpCodes.Stloc, mask);
                il.Emit(OpCodes.Ldloc, mask);
                Call(VectorMethodCache.WidenUpper(input.Bits, input.Element));
                SelectPi();
                il.Emit(OpCodes.Ldloc, mask);
                Call(VectorMethodCache.WidenLower(input.Bits, input.Element));
            }
            SelectPi();
            if (key.IsSameType)
                Call(VectorMethodCache.ConditionalSelect(output.Bits, output.Element));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static T FloatAngleValue<T>(T x, T pi, T inf, T quiet)
            where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
            => (x & T.MaxValue) > inf ? x | quiet : (x >> (Unsafe.SizeOf<T>() * 8 - 1)) & pi;

        // Decimal has no SIMD representation. Also keep the dense path usable
        // when the caller explicitly disables dynamic code generation.
        private static unsafe void ScalarRealAngle(NPTypeCode type, void* input, void* output, long n)
        {
            if (type == NPTypeCode.Decimal)
            {
                for (long i = 0; i < n; i++)
                    ((double*)output)[i] = decimal.IsNegative(((decimal*)input)[i]) ? Math.PI : 0d;
                return;
            }

            var (pi, _, inf, quiet) = AngleBits(DefaultEngine.AngleRealTier(type));
            for (long i = 0; i < n; i++)
            {
                switch (type)
                {
                    case NPTypeCode.Half:
                        ((short*)output)[i] = FloatAngleValue(((short*)input)[i], (short)pi, (short)inf, (short)quiet);
                        break;
                    case NPTypeCode.Single:
                        ((int*)output)[i] = FloatAngleValue(((int*)input)[i], (int)pi, (int)inf, (int)quiet);
                        break;
                    case NPTypeCode.Double:
                        ((long*)output)[i] = FloatAngleValue(((long*)input)[i], pi, inf, quiet);
                        break;
                    case NPTypeCode.SByte:
                        ((short*)output)[i] = ((sbyte*)input)[i] < 0 ? (short)pi : (short)0;
                        break;
                    case NPTypeCode.Int16:
                        ((int*)output)[i] = ((short*)input)[i] < 0 ? (int)pi : 0;
                        break;
                    case NPTypeCode.Int32:
                        ((long*)output)[i] = ((int*)input)[i] < 0 ? pi : 0;
                        break;
                    case NPTypeCode.Int64:
                        ((long*)output)[i] = ((long*)input)[i] < 0 ? pi : 0;
                        break;
                    default:
                        throw new NotSupportedException();
                }
            }
        }
    }
}
