using System;
using System.Linq;
using System.Numerics;
using System.Runtime.Intrinsics.X86;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Backends.Kernels;

[TestClass]
public class DenseIntegerKernelTests
{
    [TestMethod]
    public void DivisionUsesNumPyFloorAndWrapsOverflowInEveryLane()
    {
        // NumPy 2.5.4 floor_divide and remainder on the same-dtype pairs below.
        // The odd periods move each special case through both widening halves.
        const int min = int.MinValue, max = int.MaxValue;
        Pairs<int>(
            [min, min, 0, max, min, max, max, -1, -10, 10, -10, 0, 1, -max, 16777217],
            [0, -1, 0, -1, max, min, 1, min, 3, -3, -3, 1, min, 2, 16777216],
            [0, min, 0, -max, -2, -1, max, 0, -4, -4, 3, 0, -1, -1073741824, 1],
            [0, 0, 0, 0, max - 1, -1, 0, -1, 2, -2, -1, 0, -max, 1, 1]);

        const uint top = uint.MaxValue, high = 1u << 31;
        Pairs<uint>(
            [0, 1, top, top, top, high, high + 1, 16777217, top - 1, high - 1, top],
            [0, 0, 1, 2, high, 1, high - 1, 16777216, top, 7, 65536],
            [0, 0, top, high - 1, 1, high, 1, 1, 0, 306783378, 65535],
            [0, 0, 0, 1, high - 1, 0, 2, 1, top - 1, 1, 65535]);

        static void Pairs<T>(T[] left, T[] right, T[] quotient, T[] remainder) where T : unmanaged
        {
            T[] Repeat(T[] values) => Enumerable.Range(0, 259).Select(i => values[i % values.Length]).ToArray();
            using var a = np.array(Repeat(left));
            using var b = np.array(Repeat(right));
            using var q = np.floor_divide(a, b);
            using var r = np.remainder(a, b);
            CollectionAssert.AreEqual(Repeat(quotient), q.ToArray<T>());
            CollectionAssert.AreEqual(Repeat(remainder), r.ToArray<T>());
        }
    }

    [TestMethod]
    public unsafe void DensePairsAndBothScalarOrientationsStayInsideTheirBuffers()
    {
        if (!FencedMemory.IsSupported)
            Assert.Inconclusive("Fenced memory needs protected pages.");

        using var lhs = new FencedMemory(pages: 1);
        using var rhs = new FencedMemory(pages: 1);
        using var dst = new FencedMemory(pages: 1);
        Check<int>(NPTypeCode.Int32, BinaryOp.FloorDivide);
        Check<int>(NPTypeCode.Int32, BinaryOp.Mod);
        Check<uint>(NPTypeCode.UInt32, BinaryOp.FloorDivide);
        Check<uint>(NPTypeCode.UInt32, BinaryOp.Mod);
        Check<long>(NPTypeCode.Int64, BinaryOp.Multiply);
        Check<ulong>(NPTypeCode.UInt64, BinaryOp.Multiply);

        void Check<T>(NPTypeCode type, BinaryOp op) where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
        {
            T[] values = [T.MinValue, T.MaxValue, T.Zero, T.One, T.AllBitsSet, T.CreateChecked(2),
                T.CreateTruncating(-7), T.CreateChecked(7), T.CreateTruncating(0x80000001ffffffffUL)];
            foreach (var path in new[] { ExecutionPath.SimdFull, ExecutionPath.SimdScalarLeft, ExecutionPath.SimdScalarRight })
            {
                var kernel = DirectILKernelGenerator.GetMixedTypeKernel(new MixedTypeKernelKey(type, type, type, op, path));
                // An empty invocation must return before loading even a broadcast scalar.
                if (kernel.Method.Name.StartsWith("Integer_", StringComparison.Ordinal))
                    kernel(null, null, null, null, null, null, 1, 0);
                bool left = path == ExecutionPath.SimdScalarLeft;
                bool right = path == ExecutionPath.SimdScalarRight;
                foreach (bool end in new[] { false, true })
                foreach (int n in new[] { 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65 })
                {
                    T* a = (T*)lhs.Place((left ? 1 : n) * sizeof(T), end);
                    T* b = (T*)rhs.Place((right ? 1 : n) * sizeof(T), end);
                    T* result = (T*)dst.Place(n * sizeof(T), end);
                    for (int i = 0; i < n; i++)
                    {
                        if (!left) a[i] = values[i % values.Length];
                        if (!right) b[i] = values[(i * 5 + 2) % values.Length];
                    }
                    foreach (T factor in values)
                    {
                        if (left) *a = factor;
                        if (right) *b = factor;
                        var xInput = new ReadOnlySpan<T>(a, left ? 1 : n);
                        var yInput = new ReadOnlySpan<T>(b, right ? 1 : n);
                        T[] originalX = xInput.ToArray(), originalY = yInput.ToArray();
                        kernel(a, b, result, null, null, null, 1, n);
                        Assert.IsTrue(xInput.SequenceEqual(originalX) && yInput.SequenceEqual(originalY));
                        for (int i = 0; i < n; i++)
                        {
                            BigInteger x = BigInteger.CreateChecked(originalX[left ? 0 : i]);
                            BigInteger y = BigInteger.CreateChecked(originalY[right ? 0 : i]);
                            BigInteger expected = 0;
                            if (op == BinaryOp.Multiply)
                                expected = x * y;
                            else if (!y.IsZero)
                            {
                                var q = BigInteger.DivRem(x, y, out var r);
                                if (!r.IsZero && r.Sign != y.Sign) { q--; r += y; }
                                expected = op == BinaryOp.Mod ? r : q;
                            }
                            Assert.AreEqual(T.CreateTruncating(expected), result[i]);
                        }
                        if (!left && !right) break;
                    }
                }
            }
        }
    }

    [TestMethod]
    public void DivisionCapabilityMatchesTheAvailableIntegerLoop()
    {
        bool enabled = Sse2.IsSupported;
        foreach (var op in new[] { BinaryOp.Mod, BinaryOp.FloorDivide })
        foreach (var type in new[] { NPTypeCode.Int32, NPTypeCode.UInt32 })
            Assert.AreEqual(enabled, DirectILKernelGenerator.IsVectorizedSameTypeBinary(op, type));
    }
}
