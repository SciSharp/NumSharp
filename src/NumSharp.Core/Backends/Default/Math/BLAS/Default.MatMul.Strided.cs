using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

// =============================================================================
// Stride-native generic GEMM for all 12 NumSharp dtypes.
// =============================================================================
//
// Every dtype goes through the same stride-aware code path: direct pointer
// arithmetic with Shape.strides absorbs transposes, slicing, and offsets
// without ever materializing a contiguous copy. Float and Double flow through
// the SIMD kernel in SimdMatMul; everything else goes through the INumber<T>
// generic kernel below.
//
// Layout:
//   same-type : MatMulStridedSame<T>  — JIT-specialized per T via INumber<T>.
//               Branches once on bStride1 == 1 to give the compiler a
//               "contig-B" inner loop it can auto-vectorize.
//   mixed-type: MatMulStridedMixed<TResult> — accumulates in double using
//               typed pointer reads (no GetValue(coords)). Used when the
//               operand dtypes differ from the result dtype.
//   bool      : MatMulStridedBool — OR of ANDs; short-circuits when aik=false.
//
// All paths handle Shape.offset on the base pointer, so sliced views with
// non-zero offset work natively.
// =============================================================================

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        /// <summary>
        /// Stride-native entry point. Reads strides and offset from each
        /// array's Shape, then dispatches on (sameType, dtype) to the
        /// specialized kernel.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void MatMulStridedGeneric(NDArray left, NDArray right, NDArray result, long M, long K, long N)
        {
            var lShape = left.Shape;
            var rShape = right.Shape;
            long aStride0 = lShape.strides[0];
            long aStride1 = lShape.strides[1];
            long bStride0 = rShape.strides[0];
            long bStride1 = rShape.strides[1];

            bool sameType = left.typecode == result.typecode && right.typecode == result.typecode;
            if (sameType)
                MatMulStridedSameDispatch(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
            else
                MatMulStridedMixedDispatch(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
        }

        // =====================================================================
        // Same-type path: T : INumber<T> (except bool)
        // =====================================================================

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void MatMulStridedSameDispatch(
            NDArray left, NDArray right, NDArray result,
            long aStride0, long aStride1, long bStride0, long bStride1,
            long M, long N, long K)
        {
            var code = result.typecode;
            int size = result.dtypesize;
            MatMulSameCore(code,
                (byte*)left.Address + left.Shape.offset * size,
                (byte*)right.Address + right.Shape.offset * size,
                (byte*)result.Address + result.Shape.offset * size,
                aStride0, aStride1, bStride0, bStride1, M, N, K, result.Shape.IsContiguous);
            GC.KeepAlive(left);
            GC.KeepAlive(right);
            GC.KeepAlive(result);
        }

        // Both a single 2-D product and every core of a gufunc batch enter
        // with the address of their logical [0,0] and strides in elements.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void MatMulSameCore(
            NPTypeCode code, void* left, void* right, void* result,
            long aStride0, long aStride1, long bStride0, long bStride1,
            long M, long N, long K, bool contiguous)
        {
            if (code is NPTypeCode.Single or NPTypeCode.Double && contiguous && DirectILKernelGenerator.Enabled)
            {
                MatMulSimd(code, left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                return;
            }

            switch (code)
            {
                case NPTypeCode.Boolean:
                    RunBool(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Byte:
                    RunSame<byte>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.SByte:
                    RunSame<sbyte>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Int16:
                    RunSame<short>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.UInt16:
                    RunSame<ushort>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Int32:
                    RunSame<int>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.UInt32:
                    RunSame<uint>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Int64:
                    RunSame<long>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.UInt64:
                    RunSame<ulong>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Char:
                    RunSame<char>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Half:
                    // NOT RunSame<Half>: NumPy accumulates half products in FLOAT32 and rounds
                    // once at the end (matmul_inner_noblas: `float sum = 0; ... *(op) =
                    // npy_float_to_half(sum)`). Half is the one dtype where that matters and the
                    // one float dtype NumPy does NOT send to cblas (USEBLAS=0 in matmul.c.src),
                    // so this loop IS the reference implementation and can be matched exactly.
                    RunHalf(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Single:
                    // Usually handled by the SIMD path in MatMulSimd — this
                    // branch covers the rare fall-through (ILKernel disabled etc.).
                    RunSame<float>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Double:
                    RunSame<double>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Decimal:
                    RunSame<decimal>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Complex:
                    // Complex doesn't implement INumber<Complex> (no total ordering), so use a dedicated kernel.
                    RunComplex(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                default:
                    throw new NotSupportedException($"MatMul not supported for type {code}");
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void RunSame<T>(
            void* left, void* right, void* result,
            long aStride0, long aStride1, long bStride0, long bStride1,
            long M, long N, long K)
            where T : unmanaged, INumber<T>
        {
            T* a = (T*)left;
            T* b = (T*)right;
            T* c = (T*)result;
            if (N == 1 && K > 0 && typeof(T) != typeof(float) && typeof(T) != typeof(double))
            {
                // A single column is one dot per row. Integer addition wraps in
                // the result dtype, so the existing unrolled row kernel is exact.
                // Char stores uint16 values and has no BCL vector representation.
                if (typeof(T) == typeof(char))
                    MatVecSame((ushort*)a, aStride0, aStride1, (ushort*)b, bStride0, (ushort*)c, M, K);
                else
                    MatVecSame(a, aStride0, aStride1, b, bStride0, c, M, K);
                return;
            }
            if (M == 1 && K >= 16 && N > 1 && bStride0 == 1 && bStride1 != 1 &&
                typeof(T) != typeof(float) && typeof(T) != typeof(double) && typeof(T) != typeof(decimal))
            {
                // NumPy's vector-matrix order reversal. Integer products wrap,
                // so the existing row GEMV can read B's columns as its rows.
                if (typeof(T) == typeof(char))
                    MatVecSame((ushort*)b, bStride1, bStride0, (ushort*)a, aStride1, (ushort*)c, N, K);
                else
                    MatVecSame(b, bStride1, bStride0, a, aStride1, c, N, K);
                return;
            }
            new UnmanagedSpan<T>(c, M * N).Clear();
            // Matmul uses the low bits of each integer product. The sign of
            // the operands does not change those bits. Vectorize independent
            // columns while keeping the original K walk and all row strides.
            if (bStride1 == 1 && Vector256.IsHardwareAccelerated && DirectILKernelGenerator.Enabled)
            {
                if ((typeof(T) == typeof(int) || typeof(T) == typeof(uint)) && N >= Vector256<int>.Count)
                {
                    IntegerRows((int*)a, aStride0, aStride1, (int*)b, bStride0, (int*)c, M, N, K);
                    return;
                }
                if ((typeof(T) == typeof(short) || typeof(T) == typeof(ushort) || typeof(T) == typeof(char)) &&
                    N >= Vector256<short>.Count)
                {
                    IntegerRows((short*)a, aStride0, aStride1, (short*)b, bStride0, (short*)c, M, N, K);
                    return;
                }
            }
            MatMulStridedSame(a, aStride0, aStride1, b, bStride0, bStride1, c, M, N, K);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void IntegerRows<T>(T* a, long rowStep, long innerStep, T* b, long rightStep,
            T* c, long rows, long cols, long depth) where T : unmanaged, IBinaryInteger<T>
        {
            for (long i = 0; i < rows; i++, a += rowStep, c += cols)
            for (long k = 0; k < depth; k++)
            {
                T scalar = a[k * innerStep];
                var factor = Vector256.Create(scalar);
                T* right = b + k * rightStep;
                long j = 0;
                for (; j <= cols - Vector256<T>.Count; j += Vector256<T>.Count)
                    (Vector256.Load(c + j) + factor * Vector256.Load(right + j)).Store(c + j);
                for (; j < cols; j++)
                    c[j] = unchecked(c[j] + scalar * right[j]);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void MatVecSame<T>(T* a, long rowStride, long columnStride,
            T* x, long stride, T* result, long rows, long depth) where T : unmanaged, INumber<T>
        {
            // .NET 8 lowers byte and 64-bit Vector256 products to expensive
            // lane emulation. One scalar dot per row is faster on that runtime.
#if NET8_0
            bool fastProduct = sizeof(T) == 2 || sizeof(T) == 4;
#else
            const bool fastProduct = true;
#endif
            if (fastProduct && Vector256.IsHardwareAccelerated && Vector256<T>.IsSupported && DirectILKernelGenerator.Enabled)
            {
                if (columnStride == 1 && stride == 1 && depth >= 4 * Vector256<T>.Count)
                {
                    DirectILKernelGenerator.GemvHelperSameType<T>(a, rowStride, x, result, rows, depth);
                    return;
                }
                if (rowStride == 1 && SimdMatMul.TryColumnGemv(a, columnStride, x, stride, result, rows, depth))
                    return;
            }
            for (long i = 0; i < rows; i++)
                result[i] = DotValues(a + i * rowStride, x, columnStride, stride, depth);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void RunBool(
            void* left, void* right, void* result,
            long aStride0, long aStride1, long bStride0, long bStride1,
            long M, long N, long K)
        {
            bool* a = (bool*)left;
            bool* b = (bool*)right;
            bool* c = (bool*)result;
            if (N == 1 && K > 0)
            {
                for (long i = 0; i < M; i++)
                    c[i] = DotBoolValues(a + i * aStride0, b, aStride1, bStride0, K);
                return;
            }
            // A true left element contributes an entire row of the
            // right matrix. Stop a block once all its columns are true,
            // just as BOOL_matmul_inner_noblas stops each scalar dot.
            if (bStride1 == 1 && N >= 16 && K >= 8 && Vector128.IsHardwareAccelerated &&
                DirectILKernelGenerator.Enabled)
            {
                for (long i = 0; i < M; i++)
                {
                    bool* row = a + i * aStride0;
                    long first = 0;
                    while (first < K && !row[first * aStride1]) first++;
                    for (long j = 0; j < N; j += 16)
                    {
                        // The last vector may overlap its predecessor.
                        // Both read only the original rows and agree on
                        // the overlap. Neither runs beyond column N.
                        long col = Math.Min(j, N - 16);
                        var bits = Vector128<byte>.Zero;
                        for (long k = first; k < K; k++)
                        {
                            if (!row[k * aStride1]) continue;
                            bits |= Vector128.Load((byte*)b + k * bStride0 + col);
                            if (!Vector128.EqualsAny(bits, Vector128<byte>.Zero)) break;
                        }
                        // A nonzero input byte need not be canonical.
                        var zero = Vector128.Equals(bits, Vector128<byte>.Zero);
                        (Vector128.Create((byte)1) & ~zero).Store((byte*)c + i * N + col);
                    }
                }
                return;
            }
            new UnmanagedSpan<bool>(c, M * N).Clear();
            MatMulStridedBool(a, aStride0, aStride1, b, bStride0, bStride1, c, M, N, K);
        }

        /// <summary>
        /// Half GEMM with a FLOAT32 accumulator — the exact shape of NumPy's half loop.
        /// Accumulating in Half instead does not merely lose a ulp, it SATURATES: half's spacing
        /// above 2048 is 2, so <c>2048 + 1 == 2048</c> and <c>ones(4096)·ones(4096)</c> stalls at
        /// 2048 where NumPy returns 4096.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void RunHalf(
            void* left, void* right, void* result,
            long aStride0, long aStride1, long bStride0, long bStride1,
            long M, long N, long K)
        {
            Half* a = (Half*)left;
            Half* b = (Half*)right;
            Half* c = (Half*)result;
            if (N == 1 && K > 0)
            {
                for (long i = 0; i < M; i++)
                    c[i] = DotHalfValues(a + i * aStride0, b, aStride1, bStride0, K);
                return;
            }
            if (M == 1 && N >= 32 && K >= 8 && DirectILKernelGenerator.Enabled &&
                System.Runtime.Intrinsics.X86.Avx2.IsSupported)
            {
                VecMatHalf(a, aStride1, b, bStride0, bStride1, c, N, K);
                return;
            }
            new UnmanagedSpan<Half>(c, M * N).Clear();
            if (M == 0 || N == 0 || K == 0)
                return;                       // k == 0 is the empty sum: the cleared C is the answer
            MatMulStridedHalf(a, aStride0, aStride1, b, bStride0, bStride1, c, M, N, K);
        }

        // One lane per output column. Widen the left factor once per eight
        // columns and preserve HALF_dot's sequential float32 accumulation.
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void VecMatHalf(Half* x, long inc, Half* b, long row, long col, Half* y, long n, long k)
        {
            long j = 0;
            for (; j <= n - 8; j += 8)
            {
                var sum = Vector256<float>.Zero;
                ushort* q = (ushort*)(b + j * col);
                for (long i = 0; i < k; i++, q += row)
                {
                    var bits = col == 1 ? Vector128.Load(q) :
                        Vector128.Create(q[0], q[col], q[2 * col], q[3 * col], q[4 * col], q[5 * col], q[6 * col], q[7 * col]);
                    var factor = Vector256.Create((float)x[i * inc]);
                    sum += factor * DirectILKernelGenerator.HalfWiden8V(bits);
                }
                for (int lane = 0; lane < 8; lane++)
                {
                    float value = sum[lane];
                    if (float.IsNaN(value))
                        value = NDHalfDot.Sum(x, inc, b + (j + lane) * col, row, k);
                    y[j + lane] = (Half)value;
                }
            }
            for (; j < n; j++)
                y[j] = DotHalfValues(x, b + j * col, inc, row, k);
        }

        /// <summary>
        /// Stride-native Half GEMM. Every product is formed in float32 — exact, since the product
        /// of two halves needs at most 22 significand bits and float32 has 24 — and accumulated in
        /// float32, with a single narrowing back to Half per output cell.
        /// <para>
        /// The accumulator is a ROW (like <see cref="MatMulStridedMixed{TResult}"/>'s), not the
        /// scalar NumPy uses, purely to keep the cache-friendly j-inner loop. The bits are
        /// identical either way: for a given output cell the additions still run over k in
        /// ascending order, which is all that fixes the result.
        /// </para>
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void MatMulStridedHalf(
            Half* A, long aStride0, long aStride1,
            Half* B, long bStride0, long bStride1,
            Half* C, long M, long N, long K)
        {
            var accBuf = new float[N];
            fixed (float* accBase = accBuf)
            {
                float* acc = accBase;
                for (long i = 0; i < M; i++)
                {
                    new UnmanagedSpan<float>(acc, N).Clear();
                    long aRowBase = i * aStride0;
                    for (long k = 0; k < K; k++)
                    {
                        float aik = (float)A[aRowBase + k * aStride1];
                        long bRowBase = k * bStride0;
                        if (bStride1 == 1)
                        {
                            for (long j = 0; j < N; j++)
                                acc[j] += aik * (float)B[bRowBase + j];
                        }
                        else
                        {
                            for (long j = 0; j < N; j++)
                                acc[j] += aik * (float)B[bRowBase + j * bStride1];
                        }
                    }

                    // A NaN cell carries NumPy's NaN only through NumPy's operand order (NDHalfDot): recompute it.
                    // Any other cell does not depend on the order (a non-NaN float32 multiply and add are commutative).
                    Half* cRow = C + i * N;
                    for (long j = 0; j < N; j++)
                    {
                        float s = acc[j];
                        if (float.IsNaN(s))
                            s = NDHalfDot.Sum(A + aRowBase, aStride1, B + j * bStride1, bStride0, K);
                        cRow[j] = (Half)s;
                    }
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void RunComplex(
            void* left, void* right, void* result,
            long aStride0, long aStride1, long bStride0, long bStride1,
            long M, long N, long K)
        {
            Complex* a = (Complex*)left;
            Complex* b = (Complex*)right;
            Complex* c = (Complex*)result;
            if (N == 1 && K > 0)
            {
                for (long i = 0; i < M; i++)
                    c[i] = DotValues(a + i * aStride0, b, aStride1, bStride0, K);
                return;
            }
            new UnmanagedSpan<Complex>(c, M * N).Clear();
            MatMulStridedComplex(a, aStride0, aStride1, b, bStride0, bStride1, c, M, N, K);
        }

        /// <summary>
        /// Stride-native same-type Complex GEMM. Mirrors MatMulStridedSame (no INumber&lt;Complex&gt; in .NET), with NumPy's textbook
        /// product: <see cref="NDComplexMath.TextbookMultiply"/>, which is the same on every runtime.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void MatMulStridedComplex(
            Complex* A, long aStride0, long aStride1,
            Complex* B, long bStride0, long bStride1,
            Complex* C, long M, long N, long K)
        {
            if (bStride1 == 1)
            {
                for (long i = 0; i < M; i++)
                {
                    Complex* cRow = C + i * N;
                    long aRowBase = i * aStride0;
                    for (long k = 0; k < K; k++)
                    {
                        Complex aik = A[aRowBase + k * aStride1];
                        Complex* bRow = B + k * bStride0;
                        for (long j = 0; j < N; j++)
                            cRow[j] += NDComplexMath.TextbookMultiply(aik, bRow[j]);
                    }
                }
            }
            else
            {
                for (long i = 0; i < M; i++)
                {
                    Complex* cRow = C + i * N;
                    long aRowBase = i * aStride0;
                    for (long k = 0; k < K; k++)
                    {
                        Complex aik = A[aRowBase + k * aStride1];
                        long bRowBase = k * bStride0;
                        for (long j = 0; j < N; j++)
                            cRow[j] += NDComplexMath.TextbookMultiply(aik, B[bRowBase + j * bStride1]);
                    }
                }
            }
        }

        /// <summary>
        /// Stride-native same-type GEMM. Two JIT-specialized loops:
        ///   bStride1 == 1 → the inner loop reads a contiguous B row, which
        ///   the JIT can auto-vectorize for primitive T.
        ///   bStride1 != 1 → fully-scalar strided access (TransB case).
        /// C is row-major contiguous, already zeroed by the caller.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void MatMulStridedSame<T>(
            T* A, long aStride0, long aStride1,
            T* B, long bStride0, long bStride1,
            T* C, long M, long N, long K)
            where T : unmanaged, INumber<T>
        {
            if (bStride1 == 1)
            {
                for (long i = 0; i < M; i++)
                {
                    T* cRow = C + i * N;
                    long aRowBase = i * aStride0;
                    for (long k = 0; k < K; k++)
                    {
                        T aik = A[aRowBase + k * aStride1];
                        T* bRow = B + k * bStride0;
                        for (long j = 0; j < N; j++)
                            cRow[j] += aik * bRow[j];
                    }
                }
            }
            else
            {
                for (long i = 0; i < M; i++)
                {
                    T* cRow = C + i * N;
                    long aRowBase = i * aStride0;
                    for (long k = 0; k < K; k++)
                    {
                        T aik = A[aRowBase + k * aStride1];
                        long bRowBase = k * bStride0;
                        for (long j = 0; j < N; j++)
                            cRow[j] += aik * B[bRowBase + j * bStride1];
                    }
                }
            }
        }

        /// <summary>
        /// Stride-native bool matmul. NumPy semantics:
        ///   C[i,j] = OR over k of (A[i,k] AND B[k,j]).
        /// Short-circuits when A[i,k] is false (common enough to matter).
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void MatMulStridedBool(
            bool* A, long aStride0, long aStride1,
            bool* B, long bStride0, long bStride1,
            bool* C, long M, long N, long K)
        {
            if (bStride1 == 1)
            {
                for (long i = 0; i < M; i++)
                {
                    bool* cRow = C + i * N;
                    long aRowBase = i * aStride0;
                    for (long k = 0; k < K; k++)
                    {
                        if (!A[aRowBase + k * aStride1]) continue;
                        bool* bRow = B + k * bStride0;
                        for (long j = 0; j < N; j++)
                            cRow[j] |= bRow[j];
                    }
                }
            }
            else
            {
                for (long i = 0; i < M; i++)
                {
                    bool* cRow = C + i * N;
                    long aRowBase = i * aStride0;
                    for (long k = 0; k < K; k++)
                    {
                        if (!A[aRowBase + k * aStride1]) continue;
                        long bRowBase = k * bStride0;
                        for (long j = 0; j < N; j++)
                            cRow[j] |= B[bRowBase + j * bStride1];
                    }
                }
            }
        }

        // =====================================================================
        // Mixed-type path — typed reads + double accumulator.
        // =====================================================================

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void MatMulStridedMixedDispatch(
            NDArray left, NDArray right, NDArray result,
            long aStride0, long aStride1, long bStride0, long bStride1,
            long M, long N, long K)
        {
            switch (result.typecode)
            {
                case NPTypeCode.Boolean:
                    MatMulStridedMixed<bool>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Byte:
                    MatMulStridedMixed<byte>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.SByte:
                    MatMulStridedMixed<sbyte>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Int16:
                    MatMulStridedMixed<short>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.UInt16:
                    MatMulStridedMixed<ushort>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Int32:
                    MatMulStridedMixed<int>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.UInt32:
                    MatMulStridedMixed<uint>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Int64:
                    MatMulStridedMixed<long>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.UInt64:
                    MatMulStridedMixed<ulong>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Char:
                    MatMulStridedMixed<char>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Half:
                    // Half needs a FLOAT32 accumulator, not the double one — see RunHalf. Reached
                    // when the operand dtypes differ but still promote to float16, i.e. half against
                    // bool / int8 / uint8 (every value of those is exact in half, so reading them
                    // through float loses nothing NumPy's own input cast would have kept).
                    MatMulStridedMixedHalf(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Single:
                    MatMulStridedMixed<float>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Double:
                    MatMulStridedMixed<double>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Decimal:
                    MatMulStridedMixed<decimal>(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                case NPTypeCode.Complex:
                    // Complex needs a Complex accumulator, not double. Use the dedicated path.
                    MatMulStridedMixedComplex(left, right, result, aStride0, aStride1, bStride0, bStride1, M, N, K);
                    break;
                default:
                    throw new NotSupportedException($"MatMul not supported for type {result.typecode}");
            }
        }

        /// <summary>
        /// Mixed-type stride-native matmul. Accumulator is double (NumPy's
        /// promotion rule for cross-type matmul). Reads operands via typed
        /// pointer arithmetic — no GetValue(coords) boxing.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void MatMulStridedMixed<TResult>(
            NDArray left, NDArray right, NDArray result,
            long aStride0, long aStride1, long bStride0, long bStride1,
            long M, long N, long K)
            where TResult : unmanaged
        {
            TResult* c = (TResult*)result.Address + result.Shape.offset;
            void* aBase = (byte*)left.Address  + left.Shape.offset  * left.dtypesize;
            void* bBase = (byte*)right.Address + right.Shape.offset * right.dtypesize;
            var aTc = left.typecode;
            var bTc = right.typecode;

            new UnmanagedSpan<TResult>(c, M * N).Clear();

            // Single-row double accumulator, reused per i.
            var accBuf = new double[N];
            fixed (double* accBase = accBuf)
            {
                double* acc = accBase;
                for (long i = 0; i < M; i++)
                {
                    new UnmanagedSpan<double>(acc, N).Clear();
                    long aRowBase = i * aStride0;
                    for (long k = 0; k < K; k++)
                    {
                        double aik = ReadAsDouble(aBase, aTc, aRowBase + k * aStride1);
                        long bRowBase = k * bStride0;
                        if (bStride1 == 1)
                        {
                            for (long j = 0; j < N; j++)
                                acc[j] += aik * ReadAsDouble(bBase, bTc, bRowBase + j);
                        }
                        else
                        {
                            for (long j = 0; j < N; j++)
                                acc[j] += aik * ReadAsDouble(bBase, bTc, bRowBase + j * bStride1);
                        }
                    }

                    TResult* cRow = c + i * N;
                    for (long j = 0; j < N; j++)
                        cRow[j] = Converts.ChangeType<TResult>(acc[j]);
                }
            }
        }

        /// <summary>
        /// Mixed-type matmul whose RESULT is Half. Identical to
        /// <see cref="MatMulStridedMixed{TResult}"/> but accumulates in float32 rather than double,
        /// because that is the width NumPy's half loop uses.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void MatMulStridedMixedHalf(
            NDArray left, NDArray right, NDArray result,
            long aStride0, long aStride1, long bStride0, long bStride1,
            long M, long N, long K)
        {
            Half* c = (Half*)result.Address + result.Shape.offset;
            void* aBase = (byte*)left.Address  + left.Shape.offset  * left.dtypesize;
            void* bBase = (byte*)right.Address + right.Shape.offset * right.dtypesize;
            var aTc = left.typecode;
            var bTc = right.typecode;

            new UnmanagedSpan<Half>(c, M * N).Clear();
            if (M == 0 || N == 0 || K == 0)
                return;

            var accBuf = new float[N];
            fixed (float* accBase = accBuf)
            {
                float* acc = accBase;
                for (long i = 0; i < M; i++)
                {
                    new UnmanagedSpan<float>(acc, N).Clear();
                    long aRowBase = i * aStride0;
                    for (long k = 0; k < K; k++)
                    {
                        float aik = (float)ReadAsDouble(aBase, aTc, aRowBase + k * aStride1);
                        long bRowBase = k * bStride0;
                        if (bStride1 == 1)
                        {
                            for (long j = 0; j < N; j++)
                                acc[j] += aik * (float)ReadAsDouble(bBase, bTc, bRowBase + j);
                        }
                        else
                        {
                            for (long j = 0; j < N; j++)
                                acc[j] += aik * (float)ReadAsDouble(bBase, bTc, bRowBase + j * bStride1);
                        }
                    }

                    // A NaN cell carries NumPy's NaN only through NumPy's operand order (NDHalfDot): recompute it from
                    // the operands as the half loop reads them (NumPy casts the bool / int8 / uint8 operand to half,
                    // which is exact, then runs the same loop).
                    Half* cRow = c + i * N;
                    for (long j = 0; j < N; j++)
                    {
                        float s = acc[j];
                        if (float.IsNaN(s))
                        {
                            s = 0f;
                            for (long k = 0; k < K; k++)
                            {
                                float x = (float)ReadAsDouble(aBase, aTc, aRowBase + k * aStride1);
                                float y = (float)ReadAsDouble(bBase, bTc, k * bStride0 + j * bStride1);
                                s = NDHalfDot.Add(s, NDHalfDot.Multiply(x, y));
                            }
                        }

                        cRow[j] = (Half)s;
                    }
                }
            }
        }

        /// <summary>
        /// Reads element at <paramref name="idx"/> from a typed buffer, returns
        /// as double. JIT eliminates the non-matching branches per call site
        /// when <paramref name="tc"/> is enregistered.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static unsafe double ReadAsDouble(void* basePtr, NPTypeCode tc, long idx)
        {
            switch (tc)
            {
                case NPTypeCode.Boolean: return ((bool*)basePtr)[idx] ? 1.0 : 0.0;
                case NPTypeCode.Byte:    return ((byte*)basePtr)[idx];
                case NPTypeCode.SByte:   return ((sbyte*)basePtr)[idx];
                case NPTypeCode.Int16:   return ((short*)basePtr)[idx];
                case NPTypeCode.UInt16:  return ((ushort*)basePtr)[idx];
                case NPTypeCode.Int32:   return ((int*)basePtr)[idx];
                case NPTypeCode.UInt32:  return ((uint*)basePtr)[idx];
                case NPTypeCode.Int64:   return ((long*)basePtr)[idx];
                // Rounded once like NumPy's cast: .NET 8's own (double)ulong rounds twice from 2^63 on.
                case NPTypeCode.UInt64:  return Converts.ToDouble(((ulong*)basePtr)[idx]);
                case NPTypeCode.Char:    return ((char*)basePtr)[idx];
                case NPTypeCode.Half:    return (double)((Half*)basePtr)[idx];
                case NPTypeCode.Single:  return ((float*)basePtr)[idx];
                case NPTypeCode.Double:  return ((double*)basePtr)[idx];
                case NPTypeCode.Decimal: return (double)((decimal*)basePtr)[idx];
                case NPTypeCode.Complex: return ((Complex*)basePtr)[idx].Real;
                default: throw new NotSupportedException($"Unsupported type {tc}");
            }
        }

        /// <summary>
        /// Reads an element and returns it as Complex. Used by the Complex mixed-type matmul
        /// kernel to preserve imaginary components.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
        private static unsafe Complex ReadAsComplex(void* basePtr, NPTypeCode tc, long idx)
        {
            switch (tc)
            {
                case NPTypeCode.Boolean: return new Complex(((bool*)basePtr)[idx] ? 1.0 : 0.0, 0);
                case NPTypeCode.Byte:    return new Complex(((byte*)basePtr)[idx], 0);
                case NPTypeCode.SByte:   return new Complex(((sbyte*)basePtr)[idx], 0);
                case NPTypeCode.Int16:   return new Complex(((short*)basePtr)[idx], 0);
                case NPTypeCode.UInt16:  return new Complex(((ushort*)basePtr)[idx], 0);
                case NPTypeCode.Int32:   return new Complex(((int*)basePtr)[idx], 0);
                case NPTypeCode.UInt32:  return new Complex(((uint*)basePtr)[idx], 0);
                case NPTypeCode.Int64:   return new Complex(((long*)basePtr)[idx], 0);
                case NPTypeCode.UInt64:  return new Complex(Converts.ToDouble(((ulong*)basePtr)[idx]), 0);   // once, as above
                case NPTypeCode.Char:    return new Complex(((char*)basePtr)[idx], 0);
                case NPTypeCode.Half:    return new Complex((double)((Half*)basePtr)[idx], 0);
                case NPTypeCode.Single:  return new Complex(((float*)basePtr)[idx], 0);
                case NPTypeCode.Double:  return new Complex(((double*)basePtr)[idx], 0);
                case NPTypeCode.Decimal: return new Complex((double)((decimal*)basePtr)[idx], 0);
                case NPTypeCode.Complex: return ((Complex*)basePtr)[idx];
                default: throw new NotSupportedException($"Unsupported type {tc}");
            }
        }

        /// <summary>
        /// Complex-specific mixed-type matmul. Uses Complex accumulator so the imaginary
        /// component is preserved — matches NumPy's complex matmul semantics.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static unsafe void MatMulStridedMixedComplex(
            NDArray left, NDArray right, NDArray result,
            long aStride0, long aStride1, long bStride0, long bStride1,
            long M, long N, long K)
        {
            Complex* c = (Complex*)result.Address + result.Shape.offset;
            void* aBase = (byte*)left.Address  + left.Shape.offset  * left.dtypesize;
            void* bBase = (byte*)right.Address + right.Shape.offset * right.dtypesize;
            var aTc = left.typecode;
            var bTc = right.typecode;

            new UnmanagedSpan<Complex>(c, M * N).Clear();

            var accBuf = new Complex[N];
            fixed (Complex* accBase = accBuf)
            {
                Complex* acc = accBase;
                for (long i = 0; i < M; i++)
                {
                    new UnmanagedSpan<Complex>(acc, N).Clear();
                    long aRowBase = i * aStride0;
                    for (long k = 0; k < K; k++)
                    {
                        Complex aik = ReadAsComplex(aBase, aTc, aRowBase + k * aStride1);
                        long bRowBase = k * bStride0;
                        if (bStride1 == 1)
                        {
                            for (long j = 0; j < N; j++)
                                acc[j] += NDComplexMath.TextbookMultiply(aik, ReadAsComplex(bBase, bTc, bRowBase + j));
                        }
                        else
                        {
                            for (long j = 0; j < N; j++)
                                acc[j] += NDComplexMath.TextbookMultiply(aik, ReadAsComplex(bBase, bTc, bRowBase + j * bStride1));
                        }
                    }

                    Complex* cRow = c + i * N;
                    for (long j = 0; j < N; j++)
                        cRow[j] = acc[j];
                }
            }
        }
    }
}
