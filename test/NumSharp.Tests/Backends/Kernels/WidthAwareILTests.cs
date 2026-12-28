using System;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.Intrinsics.X86;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Unmanaged;
using G = NumSharp.Backends.Kernels.DirectILKernelGenerator;

namespace NumSharp.Tests.Backends.Kernels;

[TestClass]
public unsafe class WidthAwareILTests
{
    [ThreadStatic] private static int _vectors;

    private static void CountVector() => _vectors++;

    // Use private test cache keys so that the probe never replaces a production body.
    private static void CountedAdd(ILGenerator il, NPTypeCode t)
    {
        il.EmitCall(OpCodes.Call, typeof(WidthAwareILTests).GetMethod(nameof(CountVector),
            BindingFlags.NonPublic | BindingFlags.Static)!, null);
        G.EmitVectorOperation(il, BinaryOp.Add, t, NaNOperandOrder.NumPyUfunc);
    }

    private static void RequireFences()
    {
        if (!FencedMemory.IsSupported)
            Assert.Inconclusive("Protected pages are unavailable on this platform.");
    }

    [TestMethod]
    public void GatherReadsEveryLaneAndScattersInLogicalOrder()
    {
        RequireFences();
        using var left = new FencedMemory(1);
        using var right = new FencedMemory(1);
        using var output = new FencedMemory(1);
        Check<int>(NPTypeCode.Int32);
        Check<uint>(NPTypeCode.UInt32);
        Check<float>(NPTypeCode.Single);
        Check<long>(NPTypeCode.Int64);
        Check<ulong>(NPTypeCode.UInt64);
        Check<double>(NPTypeCode.Double);

        void Check<T>(NPTypeCode t) where T : unmanaged, System.Numerics.INumber<T>
        {
            var fn = G.CompileInnerLoop([t, t, t],
                il => G.EmitScalarOperation(il, BinaryOp.Add, t, NaNOperandOrder.NumPyUfunc),
                il => CountedAdd(il, t), "WidthAwareGather_" + t);
            int width = G.GetVectorCount(t);
            void** ptrs = stackalloc void*[3];
            long* stride = stackalloc long[3];
            foreach (bool end in new[] { false, true })
            foreach (int n in new[] { width - 1, width, width + 1, 4 * width, 4 * width + 3 })
            foreach (int step in new[] { 1, 2 })
            {
                int span = System.Math.Max(1, 2 * n - 1);
                T* a = (T*)left.Place(span * sizeof(T), end);
                T* b = (T*)right.Place(span * sizeof(T), end);
                T* result = (T*)output.Place(span * sizeof(T), end);
                for (int i = 0; i < span; i++)
                {
                    a[i] = T.CreateChecked(3 * i + 7);
                    b[i] = T.CreateChecked(i + 1);
                    result[i] = T.Zero;
                }
                ptrs[0] = a + span - 1;
                ptrs[1] = b;
                ptrs[2] = result;
                stride[0] = -2 * sizeof(T);
                stride[1] = 2 * sizeof(T);
                stride[2] = step * sizeof(T);
                _vectors = 0;
                fn(ptrs, stride, n, null);
                Assert.AreEqual(Avx2.IsSupported ? n / width : 0, _vectors);
                for (int i = 0; i < span; i++)
                {
                    int j = i / step;
                    T expected = j < n && i % step == 0 ? T.CreateChecked(3 * (span - 1 - 2 * j) + 2 * j + 8) : T.Zero;
                    Assert.AreEqual(expected, result[i]);
                }
            }
        }
    }

    [TestMethod]
    public void GatherReductionUsesElementStridesAndFinishesTheTail()
    {
        // x = np.arange(257, dtype=np.int32)[::-2]
        RequireFences();
        using var data = new FencedMemory(1);
        int* x = (int*)data.Place(257 * sizeof(int), atEnd: false);
        for (int i = 0; i < 257; i++) x[i] = i;
        foreach (var (op, expected) in new[] { (ReductionOp.Sum, 16512), (ReductionOp.Min, 0), (ReductionOp.Max, 256) })
        {
            var fn = G.GetTypedElementReductionKernel<int>(new(NPTypeCode.Int32, NPTypeCode.Int32, op, false));
            long stride = -2, n = 129;
            Assert.AreEqual(expected, fn(x + 256, &stride, &n, 1, n));
        }
    }

    [TestMethod]
    public void ZeroStrideOutputSeesEachPreviousWrite()
    {
        // np.add.reduce(np.arange(1, 68, dtype=np.int32), initial=5)
        const int n = 67;
        int* x = stackalloc int[n];
        for (int i = 0; i < n; i++) x[i] = i + 1;
        int sum = 5;
        void** p = stackalloc void*[3] { x, &sum, &sum };
        long* steps = stackalloc long[3] { sizeof(int), 0, 0 };
        const NPTypeCode t = NPTypeCode.Int32;
        var fn = G.CompileInnerLoop([t, t, t],
            il => G.EmitScalarOperation(il, BinaryOp.Add, t, NaNOperandOrder.NumPyUfunc),
            il => CountedAdd(il, t), "WidthAwareGather_Accumulator");
        _vectors = 0;
        fn(p, steps, n, null);
        Assert.AreEqual(2283, sum);
        Assert.AreEqual(0, _vectors);

        // The fused kernel also supports REDUCE_OK. This row spans several groups at every width.
        using var input = np.array(Enumerable.Range(1, n).ToArray());
        using var initial = np.array(new[] { 5 });
        using var repeated = np.lib.stride_tricks.as_strided(initial, new Shape(n), new long[] { 0 }, writeable: true);
        using var iter = NDIterRef.MultiNew(3, [input, repeated, repeated],
            NDIterGlobalFlags.EXTERNAL_LOOP | NDIterGlobalFlags.REDUCE_OK, NPY_ORDER.NPY_CORDER, NPY_CASTING.NPY_SAFE_CASTING,
            [NDIterPerOpFlags.READONLY, NDIterPerOpFlags.READONLY, NDIterPerOpFlags.READWRITE]);
        iter.ExecuteExpression(NDExpr.Input(0) + NDExpr.Input(1), [t, t], t);
        Assert.AreEqual(2283, initial.GetAtIndex<int>(0));
    }

    [TestMethod]
    public void EveryMaskedTailRespectsPageEndsAndUntouchedOutput()
    {
        RequireFences();
        using var left = new FencedMemory(1);
        using var right = new FencedMemory(1);
        using var output = new FencedMemory(1);
        using var mask = new FencedMemory(1);
        Check<int>(NPTypeCode.Int32);
        Check<uint>(NPTypeCode.UInt32);
        Check<float>(NPTypeCode.Single);
        Check<long>(NPTypeCode.Int64);
        Check<ulong>(NPTypeCode.UInt64);
        Check<double>(NPTypeCode.Double);

        void Check<T>(NPTypeCode t) where T : unmanaged, System.Numerics.INumber<T>
        {
            var fn = G.Compile2DMaskedElementwiseKernel([t, t, t],
                il => G.EmitScalarOperation(il, BinaryOp.Add, t, NaNOperandOrder.NumPyUfunc),
                il => CountedAdd(il, t), "WidthAwareRows_" + t);
            int width = G.GetVectorCount(t);
            bool vector = (t is NPTypeCode.Single or NPTypeCode.Double ? Avx.IsSupported : Avx2.IsSupported)
                && G.InlineMaskCreationSupported(G.VectorBits, sizeof(T));
            void** p = stackalloc void*[4];
            long* inner = stackalloc long[4] { sizeof(T), sizeof(T), sizeof(T), 1 };
            long* outer = stackalloc long[4];
            const int rows = 3;
            for (int n = 1; n <= 2 * width + 1; n++)
            foreach (bool end in new[] { false, true })
            {
                int count = rows * n;
                var a = (T*)left.Place(count * sizeof(T), end);
                var b = (T*)right.Place(count * sizeof(T), end);
                var z = (T*)output.Place(count * sizeof(T), end);
                var m = mask.Place(count, end);
                for (int i = 0; i < count; i++)
                {
                    a[i] = T.CreateChecked(i);
                    b[i] = T.CreateChecked(2 * i + 7);
                    z[i] = T.One;
                    m[i] = (byte)(i % 3 == 1 ? 0 : i % 2 == 0 ? 1 : 0x80);
                }
                p[0] = a; p[1] = b; p[2] = z; p[3] = m;
                outer[0] = outer[1] = outer[2] = n * sizeof(T);
                outer[3] = n;
                _vectors = 0;
                fn(p, inner, n, outer, rows);
                Assert.AreEqual(vector ? rows * ((n + width - 1) / width) : 0, _vectors);
                for (int i = 0; i < count; i++)
                    Assert.AreEqual(i % 3 == 1 ? T.One : T.CreateChecked(3 * i + 7), z[i]);
            }
        }
    }

    [TestMethod]
    public void MixedWidthReadsOnlyTheLogicalInputLanes()
    {
        RequireFences();
        using var fence = new FencedMemory(1);
        int lanes = G.GetVectorCount(NPTypeCode.Double);
        var widthPlan = NDExpr.Input(0) + NDExpr.Input(1);
        NPTypeCode[] types = [NPTypeCode.UInt32, NPTypeCode.Double];
        widthPlan.ResolveNumPyTypes(types, out var resolved);
        bool planned = NDExprVectorPlan.TryPlan(widthPlan, types, resolved, out _, out bool mixed, out _, null);
        Assert.AreEqual(G.VectorBits != 0, planned && mixed);

        // NumPy 2.5.4, (uint32 + float64) + float64, including the high unsigned bit.
        uint[] u = [0, 1, 0x80000000, uint.MaxValue];
        double[] expected = [2, 5, 2147483654, 4294967303];
        foreach (int n in new[] { 2, 4, 8, 16, 32, 64, 67, 16 * lanes })
        {
            uint* p = (uint*)fence.Place(n * sizeof(uint), atEnd: true);
            for (int i = 0; i < n; ++i) p[i] = u[i % 4];
            var slice = new ArraySlice<uint>(new UnmanagedMemoryBlock<uint>(p, n));
            using var a = new NDArray(new UnmanagedStorage(slice, new Shape(n)));
            using var b = np.array(Enumerable.Range(0, n).Select(i => (double)(1 + i % 4)).ToArray());
            using var result = np.evaluate(((NDExpr)a + b) + b);
            CollectionAssert.AreEqual(Enumerable.Range(0, n).Select(i => expected[i % 4]).ToArray(), result.ToArray<double>());
        }
    }

    [TestMethod]
    public void FusedHalfRoundsEveryNodeAndSelectsTheNumPyNaN()
    {
        // NumPy 2.5.4. Repeat the odd period across vector groups and the tail.
        ushort[] x = [0, 0x8000, 1, 0x3c00, 0x3c01, 0x7bff, 0x0400, 0x03ff, 0xfc00, 0x7c00, 0x7e22, 0xff23, 0x7c01];
        ushort[] y = [0x8000, 0x8000, 0x4000, 0x1000, 0x1000, 0x4000, 0x3800, 0x3800, 0x7c00, 0, 0xfd55, 0x7e01, 0x4200];
        ushort[] product = [0, 0, 2, 0x3c00, 0x3c03, 0x7c00, 0x0200, 0x0200, 0xfe00, 0x7c00, 0x7e22, 0xff23, 0x7e01];
        ushort[] quotient = [0xfe00, 0xfe00, 0xbc00, 0x67ff, 0x6800, 0x77ff, 0xbc00, 0xbc00, 0xfe00, 0x7c00, 0x7e22, 0xff23, 0x7e01];
        const int n = 521;
        Half[] Values(ushort[] raw) => Enumerable.Range(0, n).Select(i => BitConverter.UInt16BitsToHalf(raw[i % raw.Length])).ToArray();
        using var a = np.array(Values(x));
        using var b = np.array(Values(y));
        NDExpr lhs = a, rhs = b;
        using var mul = np.evaluate((lhs + rhs) * lhs);
        using var div = np.evaluate((lhs - rhs) / rhs);
        Assert.AreEqual(G.VectorBits != 0, G.FusedHalfArithAvailable);
        for (int i = 0; i < n; ++i)
        {
            Assert.AreEqual(product[i % x.Length], BitConverter.HalfToUInt16Bits(mul.GetAtIndex<Half>(i)));
            Assert.AreEqual(quotient[i % x.Length], BitConverter.HalfToUInt16Bits(div.GetAtIndex<Half>(i)));
        }
    }

    [TestMethod]
    public void HalfInvalidResultsUseThePinnedNaNWithoutChangingInputNaNs()
    {
        // NumPy 2.5.4, float16 arrays viewed as uint16. The last two pairs
        // distinguish an invalid result from two competing operand NaNs.
        ushort[] left = [0x7c00, 0xfc00, 0x7c00, 0, 0x8000, 0x7c00, 0x7e34, 0xff35];
        ushort[] right = [0xfc00, 0x7c00, 0x7c00, 0x8000, 0, 0, 0xfd55, 0x7e02];
        foreach (int n in new[] { 8, 521 })
        {
            Half[] Values(ushort[] bits) => Enumerable.Range(0, n)
                .Select(i => BitConverter.UInt16BitsToHalf(bits[i % bits.Length])).ToArray();
            using var a = np.array(Values(left));
            using var b = np.array(Values(right));
            using var add = np.add(a, b);
            using var sub = np.subtract(a, b);
            using var mul = np.multiply(a, b);
            using var div = np.divide(a, b);
            Check(add, [0xfe00, 0xfe00, 0x7c00, 0, 0, 0x7c00, 0xff55, 0x7e02]);
            Check(sub, [0x7c00, 0xfc00, 0xfe00, 0, 0x8000, 0x7c00, 0x7e34, 0xff35]);
            Check(mul, [0xfc00, 0xfc00, 0x7c00, 0x8000, 0x8000, 0xfe00, 0xff55, 0x7e02]);
            Check(div, [0xfe00, 0xfe00, 0xfe00, 0xfe00, 0xfe00, 0x7c00, 0x7e34, 0xff35]);

            void Check(NDArray result, ushort[] expected)
            {
                Assert.AreEqual(NPTypeCode.Half, result.typecode);
                for (int i = 0; i < n; ++i)
                    Assert.AreEqual(expected[i % expected.Length], BitConverter.HalfToUInt16Bits(result.GetAtIndex<Half>(i)));
            }
        }
    }

    [TestMethod]
    public void ComparisonMasksAreInOrderAndStoreOneBytePerLane()
    {
        RequireFences();
        using var space = new FencedMemory(1);
        Check<short>(NPTypeCode.Int16);
        Check<int>(NPTypeCode.Int32);
        Check<long>(NPTypeCode.Int64);
        Check<float>(NPTypeCode.Single);
        Check<double>(NPTypeCode.Double);

        void Check<T>(NPTypeCode type) where T : unmanaged, System.Numerics.INumber<T>
        {
            var fn = G.GetComparisonKernel(new ComparisonKernelKey(type, type, ComparisonOp.Less, ExecutionPath.SimdFull));
            int width = G.GetVectorCount(type);
            T* x = stackalloc T[257];
            T* y = stackalloc T[257];
            for (int i = 0; i < 257; i++)
            {
                x[i] = T.CreateChecked((13 * i + 17) % 47);
                y[i] = T.CreateChecked((3 * i + 11) % 53);
            }
            foreach (int n in new[] { 4 * width - 1, 4 * width, 4 * width + 1, 8 * width + 1 })
            {
                byte* z = space.Place(n, atEnd: true);
                new Span<byte>(z, n).Fill(0xa5);
                fn(x, y, (bool*)z, null, null, null, 1, n);
                for (int i = 0; i < n; ++i)
                    Assert.AreEqual((byte)(x[i] < y[i] ? 1 : 0), z[i]);
            }
        }
    }
}
