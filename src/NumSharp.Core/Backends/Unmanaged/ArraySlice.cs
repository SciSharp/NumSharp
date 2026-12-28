using System;
using System.Globalization;
using System.Numerics;
using System.Runtime.CompilerServices;
using NumSharp.Unmanaged.Memory;
using NumSharp.Utilities;

namespace NumSharp.Backends.Unmanaged
{
    public static class ArraySlice
    {
        private static readonly StackedMemoryPool _buffer = ScalarMemoryPool.Instance;

        /// <summary>
        ///     Wrap a <paramref name="val"/> inside <see cref="ArraySlice{T}"/>.
        /// </summary>
        /// <param name="val">The value to wrap into an arrayslice.</param>
        /// <returns></returns>
        public static IArraySlice Scalar(object val)
        {
            switch (val.GetType().GetTypeCode())
            {
	            // %foreach supported_dtypes,supported_dtypes_lowercase%
	            // case NPTypeCode.#1: return new ArraySlice<#1>(UnmanagedMemoryBlock<#1>.FromPool(_buffer)) {[0] = ((IConvertible)val).To#1(CultureInfo.InvariantCulture)};
	            // %
	            // default:
		            // throw new NotSupportedException();

                // Use Converts.ToXxx for NumPy-compatible unchecked wrapping on integer overflow
                case NPTypeCode.Boolean: return new ArraySlice<Boolean>(UnmanagedMemoryBlock<Boolean>.FromPool(_buffer)) {[0] = Converts.ToBoolean(val)};
                case NPTypeCode.SByte: return new ArraySlice<SByte>(UnmanagedMemoryBlock<SByte>.FromPool(_buffer)) {[0] = Converts.ToSByte(val)};
                case NPTypeCode.Byte: return new ArraySlice<Byte>(UnmanagedMemoryBlock<Byte>.FromPool(_buffer)) {[0] = Converts.ToByte(val)};
                case NPTypeCode.Int16: return new ArraySlice<Int16>(UnmanagedMemoryBlock<Int16>.FromPool(_buffer)) {[0] = Converts.ToInt16(val)};
                case NPTypeCode.UInt16: return new ArraySlice<UInt16>(UnmanagedMemoryBlock<UInt16>.FromPool(_buffer)) {[0] = Converts.ToUInt16(val)};
                case NPTypeCode.Int32: return new ArraySlice<Int32>(UnmanagedMemoryBlock<Int32>.FromPool(_buffer)) {[0] = Converts.ToInt32(val)};
                case NPTypeCode.UInt32: return new ArraySlice<UInt32>(UnmanagedMemoryBlock<UInt32>.FromPool(_buffer)) {[0] = Converts.ToUInt32(val)};
                case NPTypeCode.Int64: return new ArraySlice<Int64>(UnmanagedMemoryBlock<Int64>.FromPool(_buffer)) {[0] = Converts.ToInt64(val)};
                case NPTypeCode.UInt64: return new ArraySlice<UInt64>(UnmanagedMemoryBlock<UInt64>.FromPool(_buffer)) {[0] = Converts.ToUInt64(val)};
                case NPTypeCode.Char: return new ArraySlice<Char>(UnmanagedMemoryBlock<Char>.FromPool(_buffer)) {[0] = Converts.ToChar(val)};
                case NPTypeCode.Half: return new ArraySlice<Half>(UnmanagedMemoryBlock<Half>.FromPool(_buffer)) {[0] = Converts.ToHalf(val)};
                case NPTypeCode.Double: return new ArraySlice<Double>(UnmanagedMemoryBlock<Double>.FromPool(_buffer)) {[0] = Converts.ToDouble(val)};
                case NPTypeCode.Single: return new ArraySlice<Single>(UnmanagedMemoryBlock<Single>.FromPool(_buffer)) {[0] = Converts.ToSingle(val)};
                case NPTypeCode.Decimal: return new ArraySlice<Decimal>(UnmanagedMemoryBlock<Decimal>.FromPool(_buffer)) {[0] = Converts.ToDecimal(val)};
                case NPTypeCode.Complex64: return Scalar(Converts.ToComplex64(val));
                case NPTypeCode.Complex: return new ArraySlice<Complex>(UnmanagedMemoryBlock<Complex>.FromPool(_buffer)) {[0] = Converts.ToComplex(val)};
                default:
                    throw new NotSupportedException();
            }
        }

        /// <summary>
        ///     Wrap a <typeparamref name="T"/> inside <see cref="ArraySlice{T}"/>.
        /// </summary>
        /// <param name="val">The value to wrap into an arrayslice.</param>
        /// <param name="typeCode">The type expected to be returned</param>
        /// <returns></returns>
        public static IArraySlice Scalar(object val, NPTypeCode typeCode)
        {
            switch (typeCode)
            {
	            // %foreach supported_dtypes,supported_dtypes_lowercase%
	            // case NPTypeCode.#1: return new ArraySlice<#1>(UnmanagedMemoryBlock<#1>.FromPool(_buffer)) {[0] = ((IConvertible)val).To#1(CultureInfo.InvariantCulture)};
	            // %
	            // default:
		            // throw new NotSupportedException();

                // Use Converts.ToXxx for NumPy-compatible unchecked wrapping on integer overflow
                case NPTypeCode.Boolean: return new ArraySlice<Boolean>(UnmanagedMemoryBlock<Boolean>.FromPool(_buffer)) {[0] = Converts.ToBoolean(val)};
                case NPTypeCode.SByte: return new ArraySlice<SByte>(UnmanagedMemoryBlock<SByte>.FromPool(_buffer)) {[0] = Converts.ToSByte(val)};
                case NPTypeCode.Byte: return new ArraySlice<Byte>(UnmanagedMemoryBlock<Byte>.FromPool(_buffer)) {[0] = Converts.ToByte(val)};
                case NPTypeCode.Int16: return new ArraySlice<Int16>(UnmanagedMemoryBlock<Int16>.FromPool(_buffer)) {[0] = Converts.ToInt16(val)};
                case NPTypeCode.UInt16: return new ArraySlice<UInt16>(UnmanagedMemoryBlock<UInt16>.FromPool(_buffer)) {[0] = Converts.ToUInt16(val)};
                case NPTypeCode.Int32: return new ArraySlice<Int32>(UnmanagedMemoryBlock<Int32>.FromPool(_buffer)) {[0] = Converts.ToInt32(val)};
                case NPTypeCode.UInt32: return new ArraySlice<UInt32>(UnmanagedMemoryBlock<UInt32>.FromPool(_buffer)) {[0] = Converts.ToUInt32(val)};
                case NPTypeCode.Int64: return new ArraySlice<Int64>(UnmanagedMemoryBlock<Int64>.FromPool(_buffer)) {[0] = Converts.ToInt64(val)};
                case NPTypeCode.UInt64: return new ArraySlice<UInt64>(UnmanagedMemoryBlock<UInt64>.FromPool(_buffer)) {[0] = Converts.ToUInt64(val)};
                case NPTypeCode.Char: return new ArraySlice<Char>(UnmanagedMemoryBlock<Char>.FromPool(_buffer)) {[0] = Converts.ToChar(val)};
                case NPTypeCode.Half: return new ArraySlice<Half>(UnmanagedMemoryBlock<Half>.FromPool(_buffer)) {[0] = Converts.ToHalf(val)};
                case NPTypeCode.Double: return new ArraySlice<Double>(UnmanagedMemoryBlock<Double>.FromPool(_buffer)) {[0] = Converts.ToDouble(val)};
                case NPTypeCode.Single: return new ArraySlice<Single>(UnmanagedMemoryBlock<Single>.FromPool(_buffer)) {[0] = Converts.ToSingle(val)};
                case NPTypeCode.Decimal: return new ArraySlice<Decimal>(UnmanagedMemoryBlock<Decimal>.FromPool(_buffer)) {[0] = Converts.ToDecimal(val)};
                case NPTypeCode.Complex64: return Scalar(Converts.ToComplex64(val));
                case NPTypeCode.Complex: return new ArraySlice<Complex>(UnmanagedMemoryBlock<Complex>.FromPool(_buffer)) {[0] = Converts.ToComplex(val)};
                default:
                    throw new NotSupportedException();
            }
        }

        /// <summary>
        ///     Wrap a <typeparamref name="T"/> inside <see cref="ArraySlice{T}"/>.
        /// </summary>
        /// <param name="val"></param>
        /// <returns></returns>
        public static ArraySlice<T> Scalar<T>(T val) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromPool(_buffer)) {[0] = val};
        }

        [MethodImpl(Inline)]
        public static ArraySlice<T> FromArray<T>(T[] array, bool copy = false) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromArray(array, copy));
        }

        [MethodImpl(Inline)]
        public static ArraySlice<T> FromArray<T>(T[,] array, bool copy = false) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromArray(array, copy));
        }

        [MethodImpl(Inline)]
        public static ArraySlice<T> FromArray<T>(T[,,] array, bool copy = false) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromArray(array, copy));
        }

        [MethodImpl(Inline)]
        public static ArraySlice<T> FromArray<T>(T[,,,] array, bool copy = false) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromArray(array, copy));
        }

        [MethodImpl(Inline)]
        public static ArraySlice<T> FromArray<T>(T[,,,,] array, bool copy = false) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromArray(array, copy));
        }

        [MethodImpl(Inline)]
        public static ArraySlice<T> FromArray<T>(T[,,,,,] array, bool copy = false) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromArray(array, copy));
        }

        [MethodImpl(Inline)]
        public static ArraySlice<T> FromArray<T>(T[,,,,,,] array, bool copy = false) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromArray(array, copy));
        }

        [MethodImpl(Inline)]
        public static ArraySlice<T> FromArray<T>(T[,,,,,,,] array, bool copy = false) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromArray(array, copy));
        }

        [MethodImpl(Inline)]
        public static ArraySlice<T> FromArray<T>(T[,,,,,,,,] array, bool copy = false) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromArray(array, copy));
        }

        [MethodImpl(Inline)]
        public static ArraySlice<T> FromArray<T>(T[,,,,,,,,,] array, bool copy = false) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromArray(array, copy));
        }

        [MethodImpl(Inline)]
        public static ArraySlice<T> FromArray<T>(T[,,,,,,,,,,] array, bool copy = false) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromArray(array, copy));
        }

        [MethodImpl(Inline)]
        public static ArraySlice<T> FromArray<T>(T[,,,,,,,,,,,] array, bool copy = false) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromArray(array, copy));
        }

        [MethodImpl(Inline)]
        public static ArraySlice<T> FromArray<T>(T[,,,,,,,,,,,,] array, bool copy = false) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromArray(array, copy));
        }

        [MethodImpl(Inline)]
        public static ArraySlice<T> FromArray<T>(T[,,,,,,,,,,,,,] array, bool copy = false) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromArray(array, copy));
        }

        [MethodImpl(Inline)]
        public static ArraySlice<T> FromArray<T>(T[,,,,,,,,,,,,,,] array, bool copy = false) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromArray(array, copy));
        }

        [MethodImpl(Inline)]
        public static ArraySlice<T> FromArray<T>(T[,,,,,,,,,,,,,,,] array, bool copy = false) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromArray(array, copy));
        }

        [MethodImpl(Inline)]
        public static ArraySlice<T> FromBuffer<T>(byte[] arr, bool copy = false) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromBuffer(arr, copy));
        }

        /// <param name="count">The length in objects of <typeparamref name="T"/> and not in bytes.</param>
        [MethodImpl(Inline)]
        public static ArraySlice<T> FromPool<T>(StackedMemoryPool pool) where T : unmanaged
        {
            return new ArraySlice<T>(UnmanagedMemoryBlock<T>.FromPool(pool));
        }

        [MethodImpl(OptimizeAndInline)]
        public static IArraySlice FromArray(Array arr, bool copy = false)
        {
            var elementType = arr.GetType().GetElementType();

            // ReSharper disable once PossibleNullReferenceException
            while (elementType.IsArray)
                elementType = elementType.GetElementType();

            switch (elementType.GetTypeCode())
            {
	            // %foreach supported_dtypes,supported_dtypes_lowercase%
	            // case NPTypeCode.#1: return new ArraySlice<#2>(UnmanagedMemoryBlock<#2>.FromArray(copy ? (#2[])arr.Clone() : (#2[])arr));
	            // %
	            // default:
		            // throw new NotSupportedException();
                case NPTypeCode.Boolean: return new ArraySlice<bool>(UnmanagedMemoryBlock<bool>.FromArray(copy ? (bool[])arr.Clone() : (bool[])arr));
                case NPTypeCode.SByte: return new ArraySlice<sbyte>(UnmanagedMemoryBlock<sbyte>.FromArray(copy ? (sbyte[])arr.Clone() : (sbyte[])arr));
                case NPTypeCode.Byte: return new ArraySlice<byte>(UnmanagedMemoryBlock<byte>.FromArray(copy ? (byte[])arr.Clone() : (byte[])arr));
                case NPTypeCode.Int16: return new ArraySlice<short>(UnmanagedMemoryBlock<short>.FromArray(copy ? (short[])arr.Clone() : (short[])arr));
                case NPTypeCode.UInt16: return new ArraySlice<ushort>(UnmanagedMemoryBlock<ushort>.FromArray(copy ? (ushort[])arr.Clone() : (ushort[])arr));
                case NPTypeCode.Int32: return new ArraySlice<int>(UnmanagedMemoryBlock<int>.FromArray(copy ? (int[])arr.Clone() : (int[])arr));
                case NPTypeCode.UInt32: return new ArraySlice<uint>(UnmanagedMemoryBlock<uint>.FromArray(copy ? (uint[])arr.Clone() : (uint[])arr));
                case NPTypeCode.Int64: return new ArraySlice<long>(UnmanagedMemoryBlock<long>.FromArray(copy ? (long[])arr.Clone() : (long[])arr));
                case NPTypeCode.UInt64: return new ArraySlice<ulong>(UnmanagedMemoryBlock<ulong>.FromArray(copy ? (ulong[])arr.Clone() : (ulong[])arr));
                case NPTypeCode.Char: return new ArraySlice<char>(UnmanagedMemoryBlock<char>.FromArray(copy ? (char[])arr.Clone() : (char[])arr));
                case NPTypeCode.Half: return new ArraySlice<Half>(UnmanagedMemoryBlock<Half>.FromArray(copy ? (Half[])arr.Clone() : (Half[])arr));
                case NPTypeCode.Double: return new ArraySlice<double>(UnmanagedMemoryBlock<double>.FromArray(copy ? (double[])arr.Clone() : (double[])arr));
                case NPTypeCode.Single: return new ArraySlice<float>(UnmanagedMemoryBlock<float>.FromArray(copy ? (float[])arr.Clone() : (float[])arr));
                case NPTypeCode.Decimal: return new ArraySlice<decimal>(UnmanagedMemoryBlock<decimal>.FromArray(copy ? (decimal[])arr.Clone() : (decimal[])arr));
                case NPTypeCode.Complex64: return FromArray((Complex64[])arr, copy);
                case NPTypeCode.DateTime64: return FromArray((DateTime64Value[])arr, copy);
                case NPTypeCode.TimeDelta64: return FromArray((TimeDelta64Value[])arr, copy);
                case NPTypeCode.Complex: return new ArraySlice<Complex>(UnmanagedMemoryBlock<Complex>.FromArray(copy ? (Complex[])arr.Clone() : (Complex[])arr));
                default:
                    throw new NotSupportedException();
            }
        }

        [MethodImpl(OptimizeAndInline)]
        public static IArraySlice FromMemoryBlock(IMemoryBlock block, bool copy = false)
        {
            if (block is IArraySlice arr)
                block = arr.MemoryBlock;

            var type = block.GetType();

            if (type.IsGenericType && type.GetGenericTypeDefinition() == typeof(UnmanagedMemoryBlock<>))

                switch (type.GetGenericArguments()[0].GetTypeCode())
                {
	                // %foreach supported_dtypes,supported_dtypes_lowercase%
	                // case NPTypeCode.#1: return new ArraySlice<#2>(copy ? ((UnmanagedMemoryBlock<#2>)block).Clone() : (UnmanagedMemoryBlock<#2>)block);
	                // %
	                // default:
		                // throw new NotSupportedException();

                    case NPTypeCode.Boolean: return new ArraySlice<bool>(copy ? ((UnmanagedMemoryBlock<bool>)block).Clone() : (UnmanagedMemoryBlock<bool>)block);
                    case NPTypeCode.SByte: return new ArraySlice<sbyte>(copy ? ((UnmanagedMemoryBlock<sbyte>)block).Clone() : (UnmanagedMemoryBlock<sbyte>)block);
                    case NPTypeCode.Byte: return new ArraySlice<byte>(copy ? ((UnmanagedMemoryBlock<byte>)block).Clone() : (UnmanagedMemoryBlock<byte>)block);
                    case NPTypeCode.Int16: return new ArraySlice<short>(copy ? ((UnmanagedMemoryBlock<short>)block).Clone() : (UnmanagedMemoryBlock<short>)block);
                    case NPTypeCode.UInt16: return new ArraySlice<ushort>(copy ? ((UnmanagedMemoryBlock<ushort>)block).Clone() : (UnmanagedMemoryBlock<ushort>)block);
                    case NPTypeCode.Int32: return new ArraySlice<int>(copy ? ((UnmanagedMemoryBlock<int>)block).Clone() : (UnmanagedMemoryBlock<int>)block);
                    case NPTypeCode.UInt32: return new ArraySlice<uint>(copy ? ((UnmanagedMemoryBlock<uint>)block).Clone() : (UnmanagedMemoryBlock<uint>)block);
                    case NPTypeCode.Int64: return new ArraySlice<long>(copy ? ((UnmanagedMemoryBlock<long>)block).Clone() : (UnmanagedMemoryBlock<long>)block);
                    case NPTypeCode.UInt64: return new ArraySlice<ulong>(copy ? ((UnmanagedMemoryBlock<ulong>)block).Clone() : (UnmanagedMemoryBlock<ulong>)block);
                    case NPTypeCode.Char: return new ArraySlice<char>(copy ? ((UnmanagedMemoryBlock<char>)block).Clone() : (UnmanagedMemoryBlock<char>)block);
                    case NPTypeCode.Half: return new ArraySlice<Half>(copy ? ((UnmanagedMemoryBlock<Half>)block).Clone() : (UnmanagedMemoryBlock<Half>)block);
                    case NPTypeCode.Double: return new ArraySlice<double>(copy ? ((UnmanagedMemoryBlock<double>)block).Clone() : (UnmanagedMemoryBlock<double>)block);
                    case NPTypeCode.Single: return new ArraySlice<float>(copy ? ((UnmanagedMemoryBlock<float>)block).Clone() : (UnmanagedMemoryBlock<float>)block);
                    case NPTypeCode.Decimal: return new ArraySlice<decimal>(copy ? ((UnmanagedMemoryBlock<decimal>)block).Clone() : (UnmanagedMemoryBlock<decimal>)block);
                    case NPTypeCode.Complex64: return new ArraySlice<Complex64>(copy ? ((UnmanagedMemoryBlock<Complex64>)block).Clone() : (UnmanagedMemoryBlock<Complex64>)block);
                    case NPTypeCode.DateTime64: return new ArraySlice<DateTime64Value>(copy ? ((UnmanagedMemoryBlock<DateTime64Value>)block).Clone() : (UnmanagedMemoryBlock<DateTime64Value>)block);
                    case NPTypeCode.TimeDelta64: return new ArraySlice<TimeDelta64Value>(copy ? ((UnmanagedMemoryBlock<TimeDelta64Value>)block).Clone() : (UnmanagedMemoryBlock<TimeDelta64Value>)block);
                    case NPTypeCode.Complex: return new ArraySlice<Complex>(copy ? ((UnmanagedMemoryBlock<Complex>)block).Clone() : (UnmanagedMemoryBlock<Complex>)block);
                    default:
                        throw new NotSupportedException();
                }

            throw new NotSupportedException($"IMemoryBlock of type {block.GetType().Name} is not supported for ArraySlice.FromMemoryBlock(...)");
        }

        // %foreach supported_dtypes,supported_dtypes_lowercase%
        // public static ArraySlice<#2> FromArray(#2[] #2s, bool copy = false) => new ArraySlice<#2>(UnmanagedMemoryBlock<#2>.FromArray(#2s, copy));
        // %
        public static ArraySlice<bool> FromArray(bool[] bools, bool copy = false) => new ArraySlice<bool>(UnmanagedMemoryBlock<bool>.FromArray(bools, copy));
        public static ArraySlice<sbyte> FromArray(sbyte[] sbytes, bool copy = false) => new ArraySlice<sbyte>(UnmanagedMemoryBlock<sbyte>.FromArray(sbytes, copy));
        public static ArraySlice<byte> FromArray(byte[] bytes, bool copy = false) => new ArraySlice<byte>(UnmanagedMemoryBlock<byte>.FromArray(bytes, copy));
        public static ArraySlice<short> FromArray(short[] shorts, bool copy = false) => new ArraySlice<short>(UnmanagedMemoryBlock<short>.FromArray(shorts, copy));
        public static ArraySlice<ushort> FromArray(ushort[] ushorts, bool copy = false) => new ArraySlice<ushort>(UnmanagedMemoryBlock<ushort>.FromArray(ushorts, copy));
        public static ArraySlice<int> FromArray(int[] ints, bool copy = false) => new ArraySlice<int>(UnmanagedMemoryBlock<int>.FromArray(ints, copy));
        public static ArraySlice<uint> FromArray(uint[] uints, bool copy = false) => new ArraySlice<uint>(UnmanagedMemoryBlock<uint>.FromArray(uints, copy));
        public static ArraySlice<long> FromArray(long[] longs, bool copy = false) => new ArraySlice<long>(UnmanagedMemoryBlock<long>.FromArray(longs, copy));
        public static ArraySlice<ulong> FromArray(ulong[] ulongs, bool copy = false) => new ArraySlice<ulong>(UnmanagedMemoryBlock<ulong>.FromArray(ulongs, copy));
        public static ArraySlice<char> FromArray(char[] chars, bool copy = false) => new ArraySlice<char>(UnmanagedMemoryBlock<char>.FromArray(chars, copy));
        public static ArraySlice<Half> FromArray(Half[] halfs, bool copy = false) => new ArraySlice<Half>(UnmanagedMemoryBlock<Half>.FromArray(halfs, copy));
        public static ArraySlice<double> FromArray(double[] doubles, bool copy = false) => new ArraySlice<double>(UnmanagedMemoryBlock<double>.FromArray(doubles, copy));
        public static ArraySlice<float> FromArray(float[] floats, bool copy = false) => new ArraySlice<float>(UnmanagedMemoryBlock<float>.FromArray(floats, copy));
        public static ArraySlice<decimal> FromArray(decimal[] decimals, bool copy = false) => new ArraySlice<decimal>(UnmanagedMemoryBlock<decimal>.FromArray(decimals, copy));
        public static ArraySlice<Complex> FromArray(Complex[] complexes, bool copy = false) => new ArraySlice<Complex>(UnmanagedMemoryBlock<Complex>.FromArray(complexes, copy));

        /// <summary>
        /// Backwards-compatible overload accepting int count.
        /// </summary>
        public static IArraySlice Allocate(Type elementType, int count, object fill)
            => Allocate(elementType, (long)count, fill);

        /// <summary>
        /// Backwards-compatible overload accepting int count.
        /// </summary>
        public static IArraySlice Allocate(Type elementType, int count, bool fillDefault)
            => Allocate(elementType, (long)count, fillDefault);

        /// <summary>
        /// Backwards-compatible overload accepting int count.
        /// </summary>
        public static IArraySlice Allocate(Type elementType, int count)
            => Allocate(elementType, (long)count);

        /// <summary>
        /// Backwards-compatible overload accepting int count.
        /// </summary>
        public static IArraySlice Allocate(NPTypeCode typeCode, int count, object fill)
            => Allocate(typeCode, (long)count, fill);

        /// <summary>
        /// Backwards-compatible overload accepting int count.
        /// </summary>
        public static IArraySlice Allocate(NPTypeCode typeCode, int count, bool fillDefault)
            => Allocate(typeCode, (long)count, fillDefault);

        /// <summary>
        /// Backwards-compatible overload accepting int count.
        /// </summary>
        public static IArraySlice Allocate(NPTypeCode typeCode, int count)
            => Allocate(typeCode, (long)count);

        // Long overloads for int64 indexing support
        public static IArraySlice Allocate(NPTypeCode typeCode, long count)
        {
            switch (typeCode)
            {
                case NPTypeCode.Boolean: return new ArraySlice<bool>(new UnmanagedMemoryBlock<bool>(count));
                case NPTypeCode.SByte: return new ArraySlice<sbyte>(new UnmanagedMemoryBlock<sbyte>(count));
                case NPTypeCode.Byte: return new ArraySlice<byte>(new UnmanagedMemoryBlock<byte>(count));
                case NPTypeCode.Int16: return new ArraySlice<short>(new UnmanagedMemoryBlock<short>(count));
                case NPTypeCode.UInt16: return new ArraySlice<ushort>(new UnmanagedMemoryBlock<ushort>(count));
                case NPTypeCode.Int32: return new ArraySlice<int>(new UnmanagedMemoryBlock<int>(count));
                case NPTypeCode.UInt32: return new ArraySlice<uint>(new UnmanagedMemoryBlock<uint>(count));
                case NPTypeCode.Int64: return new ArraySlice<long>(new UnmanagedMemoryBlock<long>(count));
                case NPTypeCode.UInt64: return new ArraySlice<ulong>(new UnmanagedMemoryBlock<ulong>(count));
                case NPTypeCode.Char: return new ArraySlice<char>(new UnmanagedMemoryBlock<char>(count));
                case NPTypeCode.Half: return new ArraySlice<Half>(new UnmanagedMemoryBlock<Half>(count));
                case NPTypeCode.Double: return new ArraySlice<double>(new UnmanagedMemoryBlock<double>(count));
                case NPTypeCode.Single: return new ArraySlice<float>(new UnmanagedMemoryBlock<float>(count));
                case NPTypeCode.Decimal: return new ArraySlice<decimal>(new UnmanagedMemoryBlock<decimal>(count));
                case NPTypeCode.Complex64: return new ArraySlice<Complex64>(new UnmanagedMemoryBlock<Complex64>(count));
                case NPTypeCode.DateTime64: return new ArraySlice<DateTime64Value>(new UnmanagedMemoryBlock<DateTime64Value>(count));
                case NPTypeCode.TimeDelta64: return new ArraySlice<TimeDelta64Value>(new UnmanagedMemoryBlock<TimeDelta64Value>(count));
                case NPTypeCode.Complex: return new ArraySlice<Complex>(new UnmanagedMemoryBlock<Complex>(count));
                default:
                    throw new NotSupportedException();
            }
        }

        public static IArraySlice Allocate(NPTypeCode typeCode, long count, bool fillDefault)
        {
            if (!fillDefault)
                return Allocate(typeCode, count);

            // fillDefault == fill with default(T), whose bit pattern is all-zero
            // for every supported dtype — so route to the calloc-backed zeroed
            // allocation (lazy OS demand-zero pages) instead of an explicit fill.
            switch (typeCode)
            {
                case NPTypeCode.Boolean: return new ArraySlice<bool>(UnmanagedMemoryBlock<bool>.AllocateZeroed(count));
                case NPTypeCode.SByte: return new ArraySlice<sbyte>(UnmanagedMemoryBlock<sbyte>.AllocateZeroed(count));
                case NPTypeCode.Byte: return new ArraySlice<byte>(UnmanagedMemoryBlock<byte>.AllocateZeroed(count));
                case NPTypeCode.Int16: return new ArraySlice<short>(UnmanagedMemoryBlock<short>.AllocateZeroed(count));
                case NPTypeCode.UInt16: return new ArraySlice<ushort>(UnmanagedMemoryBlock<ushort>.AllocateZeroed(count));
                case NPTypeCode.Int32: return new ArraySlice<int>(UnmanagedMemoryBlock<int>.AllocateZeroed(count));
                case NPTypeCode.UInt32: return new ArraySlice<uint>(UnmanagedMemoryBlock<uint>.AllocateZeroed(count));
                case NPTypeCode.Int64: return new ArraySlice<long>(UnmanagedMemoryBlock<long>.AllocateZeroed(count));
                case NPTypeCode.UInt64: return new ArraySlice<ulong>(UnmanagedMemoryBlock<ulong>.AllocateZeroed(count));
                case NPTypeCode.Char: return new ArraySlice<char>(UnmanagedMemoryBlock<char>.AllocateZeroed(count));
                case NPTypeCode.Half: return new ArraySlice<Half>(UnmanagedMemoryBlock<Half>.AllocateZeroed(count));
                case NPTypeCode.Double: return new ArraySlice<double>(UnmanagedMemoryBlock<double>.AllocateZeroed(count));
                case NPTypeCode.Single: return new ArraySlice<float>(UnmanagedMemoryBlock<float>.AllocateZeroed(count));
                case NPTypeCode.Decimal: return new ArraySlice<decimal>(UnmanagedMemoryBlock<decimal>.AllocateZeroed(count));
                case NPTypeCode.Complex64: return new ArraySlice<Complex64>(UnmanagedMemoryBlock<Complex64>.AllocateZeroed(count));
                case NPTypeCode.DateTime64: return new ArraySlice<DateTime64Value>(UnmanagedMemoryBlock<DateTime64Value>.AllocateZeroed(count));
                case NPTypeCode.TimeDelta64: return new ArraySlice<TimeDelta64Value>(UnmanagedMemoryBlock<TimeDelta64Value>.AllocateZeroed(count));
                case NPTypeCode.Complex: return new ArraySlice<Complex>(UnmanagedMemoryBlock<Complex>.AllocateZeroed(count));
                default:
                    throw new NotSupportedException();
            }
        }

        public static IArraySlice Allocate(NPTypeCode typeCode, long count, object fill)
        {
            // Route via Converts.ToXxx(object) dispatchers — handles all 15 dtypes including
            // Half/Complex which don't implement IConvertible.
            switch (typeCode)
            {
                case NPTypeCode.Boolean: return new ArraySlice<bool>(new UnmanagedMemoryBlock<bool>(count, Converts.ToBoolean(fill)));
                case NPTypeCode.SByte: return new ArraySlice<sbyte>(new UnmanagedMemoryBlock<sbyte>(count, Converts.ToSByte(fill)));
                case NPTypeCode.Byte: return new ArraySlice<byte>(new UnmanagedMemoryBlock<byte>(count, Converts.ToByte(fill)));
                case NPTypeCode.Int16: return new ArraySlice<short>(new UnmanagedMemoryBlock<short>(count, Converts.ToInt16(fill)));
                case NPTypeCode.UInt16: return new ArraySlice<ushort>(new UnmanagedMemoryBlock<ushort>(count, Converts.ToUInt16(fill)));
                case NPTypeCode.Int32: return new ArraySlice<int>(new UnmanagedMemoryBlock<int>(count, Converts.ToInt32(fill)));
                case NPTypeCode.UInt32: return new ArraySlice<uint>(new UnmanagedMemoryBlock<uint>(count, Converts.ToUInt32(fill)));
                case NPTypeCode.Int64: return new ArraySlice<long>(new UnmanagedMemoryBlock<long>(count, Converts.ToInt64(fill)));
                case NPTypeCode.UInt64: return new ArraySlice<ulong>(new UnmanagedMemoryBlock<ulong>(count, Converts.ToUInt64(fill)));
                case NPTypeCode.Char: return new ArraySlice<char>(new UnmanagedMemoryBlock<char>(count, Converts.ToChar(fill)));
                case NPTypeCode.Half: return new ArraySlice<Half>(new UnmanagedMemoryBlock<Half>(count, Converts.ToHalf(fill)));
                case NPTypeCode.Double: return new ArraySlice<double>(new UnmanagedMemoryBlock<double>(count, Converts.ToDouble(fill)));
                case NPTypeCode.Single: return new ArraySlice<float>(new UnmanagedMemoryBlock<float>(count, Converts.ToSingle(fill)));
                case NPTypeCode.Decimal: return new ArraySlice<decimal>(new UnmanagedMemoryBlock<decimal>(count, Converts.ToDecimal(fill)));
                case NPTypeCode.Complex64: return new ArraySlice<Complex64>(new UnmanagedMemoryBlock<Complex64>(count, Converts.ToComplex64(fill)));
                case NPTypeCode.Complex: return new ArraySlice<Complex>(new UnmanagedMemoryBlock<Complex>(count, Converts.ToComplex(fill)));
                default:
                    throw new NotSupportedException();
            }
        }

        public static IArraySlice Allocate(Type elementType, long count)
        {
            switch (elementType.GetTypeCode())
            {
                case NPTypeCode.Boolean: return new ArraySlice<bool>(new UnmanagedMemoryBlock<bool>(count));
                case NPTypeCode.SByte: return new ArraySlice<sbyte>(new UnmanagedMemoryBlock<sbyte>(count));
                case NPTypeCode.Byte: return new ArraySlice<byte>(new UnmanagedMemoryBlock<byte>(count));
                case NPTypeCode.Int16: return new ArraySlice<short>(new UnmanagedMemoryBlock<short>(count));
                case NPTypeCode.UInt16: return new ArraySlice<ushort>(new UnmanagedMemoryBlock<ushort>(count));
                case NPTypeCode.Int32: return new ArraySlice<int>(new UnmanagedMemoryBlock<int>(count));
                case NPTypeCode.UInt32: return new ArraySlice<uint>(new UnmanagedMemoryBlock<uint>(count));
                case NPTypeCode.Int64: return new ArraySlice<long>(new UnmanagedMemoryBlock<long>(count));
                case NPTypeCode.UInt64: return new ArraySlice<ulong>(new UnmanagedMemoryBlock<ulong>(count));
                case NPTypeCode.Char: return new ArraySlice<char>(new UnmanagedMemoryBlock<char>(count));
                case NPTypeCode.Half: return new ArraySlice<Half>(new UnmanagedMemoryBlock<Half>(count));
                case NPTypeCode.Double: return new ArraySlice<double>(new UnmanagedMemoryBlock<double>(count));
                case NPTypeCode.Single: return new ArraySlice<float>(new UnmanagedMemoryBlock<float>(count));
                case NPTypeCode.Decimal: return new ArraySlice<decimal>(new UnmanagedMemoryBlock<decimal>(count));
                case NPTypeCode.Complex64: return new ArraySlice<Complex64>(new UnmanagedMemoryBlock<Complex64>(count));
                case NPTypeCode.DateTime64: return new ArraySlice<DateTime64Value>(new UnmanagedMemoryBlock<DateTime64Value>(count));
                case NPTypeCode.TimeDelta64: return new ArraySlice<TimeDelta64Value>(new UnmanagedMemoryBlock<TimeDelta64Value>(count));
                case NPTypeCode.Complex: return new ArraySlice<Complex>(new UnmanagedMemoryBlock<Complex>(count));
                default:
                    throw new NotSupportedException();
            }
        }

        public static IArraySlice Allocate(Type elementType, long count, bool fillDefault)
        {
            if (!fillDefault)
                return Allocate(elementType, count);

            // fillDefault == fill with default(T), whose bit pattern is all-zero
            // for every supported dtype — so route to the calloc-backed zeroed
            // allocation (lazy OS demand-zero pages) instead of an explicit fill.
            switch (elementType.GetTypeCode())
            {
                case NPTypeCode.Boolean: return new ArraySlice<bool>(UnmanagedMemoryBlock<bool>.AllocateZeroed(count));
                case NPTypeCode.SByte: return new ArraySlice<sbyte>(UnmanagedMemoryBlock<sbyte>.AllocateZeroed(count));
                case NPTypeCode.Byte: return new ArraySlice<byte>(UnmanagedMemoryBlock<byte>.AllocateZeroed(count));
                case NPTypeCode.Int16: return new ArraySlice<short>(UnmanagedMemoryBlock<short>.AllocateZeroed(count));
                case NPTypeCode.UInt16: return new ArraySlice<ushort>(UnmanagedMemoryBlock<ushort>.AllocateZeroed(count));
                case NPTypeCode.Int32: return new ArraySlice<int>(UnmanagedMemoryBlock<int>.AllocateZeroed(count));
                case NPTypeCode.UInt32: return new ArraySlice<uint>(UnmanagedMemoryBlock<uint>.AllocateZeroed(count));
                case NPTypeCode.Int64: return new ArraySlice<long>(UnmanagedMemoryBlock<long>.AllocateZeroed(count));
                case NPTypeCode.UInt64: return new ArraySlice<ulong>(UnmanagedMemoryBlock<ulong>.AllocateZeroed(count));
                case NPTypeCode.Char: return new ArraySlice<char>(UnmanagedMemoryBlock<char>.AllocateZeroed(count));
                case NPTypeCode.Half: return new ArraySlice<Half>(UnmanagedMemoryBlock<Half>.AllocateZeroed(count));
                case NPTypeCode.Double: return new ArraySlice<double>(UnmanagedMemoryBlock<double>.AllocateZeroed(count));
                case NPTypeCode.Single: return new ArraySlice<float>(UnmanagedMemoryBlock<float>.AllocateZeroed(count));
                case NPTypeCode.Decimal: return new ArraySlice<decimal>(UnmanagedMemoryBlock<decimal>.AllocateZeroed(count));
                case NPTypeCode.Complex64: return new ArraySlice<Complex64>(UnmanagedMemoryBlock<Complex64>.AllocateZeroed(count));
                case NPTypeCode.DateTime64: return new ArraySlice<DateTime64Value>(UnmanagedMemoryBlock<DateTime64Value>.AllocateZeroed(count));
                case NPTypeCode.TimeDelta64: return new ArraySlice<TimeDelta64Value>(UnmanagedMemoryBlock<TimeDelta64Value>.AllocateZeroed(count));
                case NPTypeCode.Complex: return new ArraySlice<Complex>(UnmanagedMemoryBlock<Complex>.AllocateZeroed(count));
                default:
                    throw new NotSupportedException();
            }
        }

        public static IArraySlice Allocate(Type elementType, long count, object fill)
        {
            // Route via Converts.ToXxx(object) dispatchers — handles all 15 dtypes including
            // Half/Complex which don't implement IConvertible.
            switch (elementType.GetTypeCode())
            {
                case NPTypeCode.Boolean: return new ArraySlice<bool>(new UnmanagedMemoryBlock<bool>(count, Converts.ToBoolean(fill)));
                case NPTypeCode.SByte: return new ArraySlice<sbyte>(new UnmanagedMemoryBlock<sbyte>(count, Converts.ToSByte(fill)));
                case NPTypeCode.Byte: return new ArraySlice<byte>(new UnmanagedMemoryBlock<byte>(count, Converts.ToByte(fill)));
                case NPTypeCode.Int16: return new ArraySlice<short>(new UnmanagedMemoryBlock<short>(count, Converts.ToInt16(fill)));
                case NPTypeCode.UInt16: return new ArraySlice<ushort>(new UnmanagedMemoryBlock<ushort>(count, Converts.ToUInt16(fill)));
                case NPTypeCode.Int32: return new ArraySlice<int>(new UnmanagedMemoryBlock<int>(count, Converts.ToInt32(fill)));
                case NPTypeCode.UInt32: return new ArraySlice<uint>(new UnmanagedMemoryBlock<uint>(count, Converts.ToUInt32(fill)));
                case NPTypeCode.Int64: return new ArraySlice<long>(new UnmanagedMemoryBlock<long>(count, Converts.ToInt64(fill)));
                case NPTypeCode.UInt64: return new ArraySlice<ulong>(new UnmanagedMemoryBlock<ulong>(count, Converts.ToUInt64(fill)));
                case NPTypeCode.Char: return new ArraySlice<char>(new UnmanagedMemoryBlock<char>(count, Converts.ToChar(fill)));
                case NPTypeCode.Half: return new ArraySlice<Half>(new UnmanagedMemoryBlock<Half>(count, Converts.ToHalf(fill)));
                case NPTypeCode.Double: return new ArraySlice<double>(new UnmanagedMemoryBlock<double>(count, Converts.ToDouble(fill)));
                case NPTypeCode.Single: return new ArraySlice<float>(new UnmanagedMemoryBlock<float>(count, Converts.ToSingle(fill)));
                case NPTypeCode.Decimal: return new ArraySlice<decimal>(new UnmanagedMemoryBlock<decimal>(count, Converts.ToDecimal(fill)));
                case NPTypeCode.Complex64: return new ArraySlice<Complex64>(new UnmanagedMemoryBlock<Complex64>(count, Converts.ToComplex64(fill)));
                case NPTypeCode.Complex: return new ArraySlice<Complex>(new UnmanagedMemoryBlock<Complex>(count, Converts.ToComplex(fill)));
                default:
                    throw new NotSupportedException();
            }
        }

        /// <summary>
        ///     Allocate an array filled filled with <paramref name="fill"/>.
        /// </summary>
        /// <param name="count">How many items this array will have (aka Count).</param>
        /// <param name="fill">The item to fill the newly allocated memory with.</param>
        /// <returns>A newly allocated array.</returns>
        public static ArraySlice<T> Allocate<T>(long count, T fill) where T : unmanaged
            => new ArraySlice<T>(new UnmanagedMemoryBlock<T>(count, fill));

        /// <summary>
        ///     Allocate an array filled with default value of <typeparamref name="T"/>.
        /// </summary>
        /// <param name="count">How many items this array will have (aka Count).</param>
        /// <param name="fillDefault">Should the newly allocated memory be filled with the default of <typeparamref name="T"/></param>
        /// <returns>A newly allocated array.</returns>
        public static ArraySlice<T> Allocate<T>(long count, bool fillDefault) where T : unmanaged
            => !fillDefault ? Allocate<T>(count) : new ArraySlice<T>(UnmanagedMemoryBlock<T>.AllocateZeroed(count));

        /// <summary>
        ///     Allocate an array filled with noisy memory.
        /// </summary>
        /// <param name="count">How many items this array will have (aka Count).</param>
        /// <returns>A newly allocated array.</returns>
        public static ArraySlice<T> Allocate<T>(long count) where T : unmanaged
            => new ArraySlice<T>(new UnmanagedMemoryBlock<T>(count));

        /// <summary>
        ///     Wrap around a <paramref name="address"/> with given <paramref name="count"/> without claiming ownership of the address.
        /// </summary>
        /// <param name="address">The address at which the memory block starts</param>
        /// <param name="count">The count of items of type <typeparamref name="T"/> (not bytes count)</param>
        /// <returns>A wrapped memory block as <see cref="ArraySlice{T}"/></returns>
        public static unsafe ArraySlice<T> Wrap<T>(T* address, long count) where T : unmanaged => new ArraySlice<T>(new UnmanagedMemoryBlock<T>(address, count));

        /// <summary>
        ///     Wrap around a <paramref name="address"/> with given <paramref name="count"/> without claiming ownership of the address.
        /// </summary>
        /// <param name="address">The address at which the memory block starts</param>
        /// <param name="count">The count of items of type <typeparamref name="T"/> (not bytes count)</param>
        /// <returns>A wrapped memory block as <see cref="ArraySlice{T}"/></returns>
        public static unsafe ArraySlice<T> Wrap<T>(void* address, long count) where T : unmanaged => new ArraySlice<T>(new UnmanagedMemoryBlock<T>((T*)address, count));

        /// <summary>
        ///     Wrap an ALIAS of memory another array owns — reinterpreted as <typeparamref name="T"/> — whose reference
        ///     counting is the owner's. Use it for every byte-reinterpreting view (a complex lane, <c>view(dtype)</c>,
        ///     <c>getfield</c>): an <see cref="NDArray"/> over the returned slice keeps the owner's buffer alive until the
        ///     alias itself is disposed, exactly as an ordinary view sharing the owner's slice does. (A plain
        ///     <see cref="Wrap{T}(void*, long)"/> counts nothing, so disposing the owner freed the buffer under the alias.)
        /// </summary>
        /// <param name="address">The first aliased element (inside <paramref name="arcOwner"/>'s buffer).</param>
        /// <param name="count">The count of items of type <typeparamref name="T"/> (not bytes count).</param>
        /// <param name="arcOwner">The owner's slice — the source storage's <c>InternalArray</c>.</param>
        /// <returns>A non-owning slice whose ARC operations forward to <paramref name="arcOwner"/>.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="arcOwner"/> is null.</exception>
        /// <remarks>
        ///     The route a bridge package takes to lay a typed view over memory a NumSharp array already owns without
        ///     risking a free under it. Footgun: nothing checks that <paramref name="address"/> and <paramref name="count"/>
        ///     stay inside <paramref name="arcOwner"/>'s buffer - an alias past its end reads and writes memory the owner
        ///     never had.
        /// </remarks>
        public static unsafe ArraySlice<T> WrapShared<T>(void* address, long count, IArraySlice arcOwner) where T : unmanaged
            => new ArraySlice<T>(new UnmanagedMemoryBlock<T>((T*)address, count, arcOwner));

        /// <summary>
        ///     Wraps <paramref name="count"/> elements of <paramref name="typeCode"/> at <paramref name="address"/> in a slice
        ///     that OWNS the memory through <paramref name="release"/>: the block calls it once, when the last array over
        ///     the slice is released (or the block is finalized). <c>np.ndarray(shape, buffer=...)</c> hands it the pin of a
        ///     managed buffer, so the pin lives exactly as long as an array over the buffer does.
        /// </summary>
        /// <param name="typeCode">The element type.</param>
        /// <param name="address">The first element (pinned or otherwise stable for the slice's lifetime).</param>
        /// <param name="count">The count of elements (not bytes).</param>
        /// <param name="release">Frees what keeps <paramref name="address"/> valid (a <c>GCHandle</c>, a
        ///     <c>MemoryHandle</c>). Called at most once.</param>
        /// <returns>The owning slice.</returns>
        /// <exception cref="NotSupportedException"><paramref name="typeCode"/> is not a storage type.</exception>
        internal static unsafe IArraySlice WrapOwned(NPTypeCode typeCode, void* address, long count, Action release)
        {
            switch (typeCode)
            {
                case NPTypeCode.Boolean: return new ArraySlice<bool>(new UnmanagedMemoryBlock<bool>((bool*)address, count, release));
                case NPTypeCode.SByte: return new ArraySlice<sbyte>(new UnmanagedMemoryBlock<sbyte>((sbyte*)address, count, release));
                case NPTypeCode.Byte: return new ArraySlice<byte>(new UnmanagedMemoryBlock<byte>((byte*)address, count, release));
                case NPTypeCode.Int16: return new ArraySlice<short>(new UnmanagedMemoryBlock<short>((short*)address, count, release));
                case NPTypeCode.UInt16: return new ArraySlice<ushort>(new UnmanagedMemoryBlock<ushort>((ushort*)address, count, release));
                case NPTypeCode.Int32: return new ArraySlice<int>(new UnmanagedMemoryBlock<int>((int*)address, count, release));
                case NPTypeCode.UInt32: return new ArraySlice<uint>(new UnmanagedMemoryBlock<uint>((uint*)address, count, release));
                case NPTypeCode.Int64: return new ArraySlice<long>(new UnmanagedMemoryBlock<long>((long*)address, count, release));
                case NPTypeCode.UInt64: return new ArraySlice<ulong>(new UnmanagedMemoryBlock<ulong>((ulong*)address, count, release));
                case NPTypeCode.Char: return new ArraySlice<char>(new UnmanagedMemoryBlock<char>((char*)address, count, release));
                case NPTypeCode.Half: return new ArraySlice<Half>(new UnmanagedMemoryBlock<Half>((Half*)address, count, release));
                case NPTypeCode.Single: return new ArraySlice<float>(new UnmanagedMemoryBlock<float>((float*)address, count, release));
                case NPTypeCode.Double: return new ArraySlice<double>(new UnmanagedMemoryBlock<double>((double*)address, count, release));
                case NPTypeCode.Decimal: return new ArraySlice<decimal>(new UnmanagedMemoryBlock<decimal>((decimal*)address, count, release));
                case NPTypeCode.Complex64: return new ArraySlice<Complex64>(new UnmanagedMemoryBlock<Complex64>((Complex64*)address, count, release));
                case NPTypeCode.DateTime64: return new ArraySlice<DateTime64Value>(new UnmanagedMemoryBlock<DateTime64Value>((DateTime64Value*)address, count, release));
                case NPTypeCode.TimeDelta64: return new ArraySlice<TimeDelta64Value>(new UnmanagedMemoryBlock<TimeDelta64Value>((TimeDelta64Value*)address, count, release));
                case NPTypeCode.Complex: return new ArraySlice<Complex>(new UnmanagedMemoryBlock<Complex>((Complex*)address, count, release));
                default:
                    throw new NotSupportedException($"{typeCode} is not a storage type.");
            }
        }

        /// <summary>
        ///     <see cref="WrapShared{T}(void*, long, IArraySlice)"/> for an element type known only at run time: an alias of
        ///     <paramref name="count"/> elements of <paramref name="typeCode"/> at <paramref name="address"/>, whose reference
        ///     counting forwards to <paramref name="arcOwner"/>. <c>np.ndarray(shape, dtype, buffer=...)</c> lays its result
        ///     over a buffer this way, in one step instead of a byte view reinterpreted afterwards.
        /// </summary>
        /// <param name="typeCode">The element type of the alias.</param>
        /// <param name="address">The first aliased element (inside <paramref name="arcOwner"/>'s memory). It need not be
        ///     aligned for <paramref name="typeCode"/>: NumSharp reads elements with unaligned loads.</param>
        /// <param name="count">The count of elements (not bytes).</param>
        /// <param name="arcOwner">The slice whose block owns the memory (or forwards to the one that does).</param>
        /// <returns>A non-owning slice whose ARC operations forward to <paramref name="arcOwner"/>.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="arcOwner"/> is null.</exception>
        /// <exception cref="NotSupportedException"><paramref name="typeCode"/> is not a storage type.</exception>
        /// <remarks>Footgun, as for the generic form: nothing checks that the alias stays inside
        ///     <paramref name="arcOwner"/>'s buffer.</remarks>
        public static unsafe IArraySlice WrapShared(NPTypeCode typeCode, void* address, long count, IArraySlice arcOwner)
        {
            switch (typeCode)
            {
                case NPTypeCode.Boolean: return WrapShared<bool>(address, count, arcOwner);
                case NPTypeCode.SByte: return WrapShared<sbyte>(address, count, arcOwner);
                case NPTypeCode.Byte: return WrapShared<byte>(address, count, arcOwner);
                case NPTypeCode.Int16: return WrapShared<short>(address, count, arcOwner);
                case NPTypeCode.UInt16: return WrapShared<ushort>(address, count, arcOwner);
                case NPTypeCode.Int32: return WrapShared<int>(address, count, arcOwner);
                case NPTypeCode.UInt32: return WrapShared<uint>(address, count, arcOwner);
                case NPTypeCode.Int64: return WrapShared<long>(address, count, arcOwner);
                case NPTypeCode.UInt64: return WrapShared<ulong>(address, count, arcOwner);
                case NPTypeCode.Char: return WrapShared<char>(address, count, arcOwner);
                case NPTypeCode.Half: return WrapShared<Half>(address, count, arcOwner);
                case NPTypeCode.Single: return WrapShared<float>(address, count, arcOwner);
                case NPTypeCode.Double: return WrapShared<double>(address, count, arcOwner);
                case NPTypeCode.Decimal: return WrapShared<decimal>(address, count, arcOwner);
                case NPTypeCode.Complex64: return WrapShared<Complex64>(address, count, arcOwner);
                case NPTypeCode.DateTime64: return WrapShared<DateTime64Value>(address, count, arcOwner);
                case NPTypeCode.TimeDelta64: return WrapShared<TimeDelta64Value>(address, count, arcOwner);
                case NPTypeCode.Complex: return WrapShared<Complex>(address, count, arcOwner);
                default:
                    throw new NotSupportedException($"{typeCode} is not a storage type.");
            }
        }
    }
}
