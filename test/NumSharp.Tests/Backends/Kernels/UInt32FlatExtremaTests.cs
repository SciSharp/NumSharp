using System;
using System.Runtime.Intrinsics.X86;
using NumSharp.Backends;

namespace NumSharp.Tests.Backends.Kernels;

[TestClass]
public class UInt32FlatExtremaTests
{
    // NumPy 2.5.4: a = arange(1, n+1, dtype=uint32) * uint32(0x9e3779b1).
    // Neither end of the dtype range occurs. Both functions must scan every
    // stream, even when the first and last data pages are already cached.
    [TestMethod]
    public unsafe void DenseAndOffsetInputs_AroundCutoffAndAtTenMillion()
    {
        const int cutoff = 4 * 1024 * 1024;
        const int n = 10_000_000;
        using var owner = np.empty(new Shape(n + 1), np.uint32);
        uint* p = (uint*)owner.Address;
        p[0] = 0;
        for (int i = 1; i <= n; ++i)
            p[i] = unchecked((uint)i * 0x9e3779b1u);
        using var offset = owner["1:"];
        offset.setflags(write: false);
        foreach (int count in new[] { cutoff - 1, cutoff, cutoff + 1 })
        {
            using var slice = offset[$":{count}"];
            Check(slice, 1549u, 4294967208u);
        }

        Check(offset, 1373u, 4294967208u);
        using var reverse = offset["::-1"];
        Check(reverse, 1373u, 4294967208u);
        using var matrix = offset.reshape(10_000, 1000);
        using var transpose = matrix.T;
        Assert.IsTrue(transpose.Shape.IsFContiguous);
        Check(matrix, 1373u, 4294967208u);
        Check(transpose, 1373u, 4294967208u);
        using var result = np.max(transpose, keepdims: true);
        CollectionAssert.AreEqual(new long[] { 1, 1 }, result.shape);
        Assert.AreEqual(4294967208u, (uint)result.GetAtIndex(0));
        Assert.IsFalse(offset.Shape.IsWriteable);
        GC.KeepAlive(owner);
    }

    [TestMethod]
    public void AbsorbingValues_OnlyCountInsideTheViewAndMask()
    {
        const int n = 10_000_000;
        using var owner = np.full(new Shape(n + 2), 73u);
        owner.SetAtIndex(uint.MaxValue, 0);
        owner.SetAtIndex(0u, n + 1);
        using var view = owner["1:-1"];
        view.SetAtIndex(30u, 5000);
        view.SetAtIndex(uint.MaxValue - 1, n / 2);
        using var reverse = view["::-1"];
        Check(view, 30u, uint.MaxValue - 1);
        Check(reverse, 30u, uint.MaxValue - 1);

        view.SetAtIndex(uint.MaxValue, n - 1);
        using var result = np.max(view, keepdims: true);
        CollectionAssert.AreEqual(new long[] { 1 }, result.shape);
        Assert.AreEqual(uint.MaxValue, (uint)result.GetAtIndex(0));
        using var mask = np.ones(new Shape(n), np.@bool);
        mask.SetAtIndex(false, n - 1);
        using var masked = np.max(view, where: mask, initial: 1u);
        Assert.AreEqual(uint.MaxValue - 1, (uint)masked.GetAtIndex(0));

        view.SetAtIndex(0u, 0);
        view.setflags(write: false);
        Check(view, 0u, uint.MaxValue);
        Check(reverse, 0u, uint.MaxValue);
        using var matrix = view.reshape(1000, 10_000);
        using var transpose = matrix.T;
        Check(transpose, 0u, uint.MaxValue);
    }

    [TestMethod]
    public void StridesMasksAndInitialValues_KeepTheirOwnIterationOrder()
    {
        const int n = 10_000_000;
        using var a = np.full(new Shape(n + 1), 97u);
        a.SetAtIndex(0u, 0);
        a.SetAtIndex(2u, n);
        a.SetAtIndex(0x80000000u, n / 2);
        a.SetAtIndex(uint.MaxValue, n - 1);
        using var step = a["2::2"];
        using var reverse = step["::-1"];
        Check(step, 2u, 0x80000000u);
        Check(reverse, 2u, 0x80000000u);
        using var last = a["-1:"];
        using var broadcast = np.broadcast_to(last, new Shape(n));
        Check(broadcast, 2u, 2u);
        using var dense = a["1:"];
        using var min = np.min(dense, initial: 1u);
        Assert.AreEqual(1u, (uint)min.GetAtIndex(0));
        using var mask = np.zeros(new Shape(n), np.@bool);
        mask.SetAtIndex(true, n - 1);
        using var max = np.max(dense, where: mask, initial: 0u);
        Assert.AreEqual(2u, (uint)max.GetAtIndex(0));
    }

    [TestMethod]
    public unsafe void AllStreamBoundariesAndTailLengths_StayInsideTheView()
    {
        if (!Avx2.IsSupported) return;
        // Exercise the same large-row kernel at its minimum safe size.
        // Two pages per stream plus one iteration crosses a block boundary.
        const int body = 4 * (2048 + 16);
        using var a = np.empty(new Shape(body + 63), np.uint32);
        var all = new Span<uint>(a.Address, body + 63);
        for (int tail = 0; tail < 64; tail++)
        {
            int n = body + tail;
            var view = all[^n..];
            // Every lane of both end vectors, their neighbors and the stream boundaries.
            foreach (int index in new[] { 0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 1023, 1024, 2063, 2064,
                         4127, 4128, 6191, 6192, body - 1, n - 9, n - 8, n - 7, n - 6, n - 5, n - 4, n - 3, n - 2, n - 1 })
            {
                view.Fill(97u);
                view[index] = 1u;
                view[(index + 1) % n] = uint.MaxValue - 1;
                fixed (uint* start = view)
                {
                    Assert.AreEqual(1u, NumPyMinMaxReduce.ReduceLargeUInt32<NumPyMinMaxReduce.MinLane<uint>>(start, n));
                    Assert.AreEqual(uint.MaxValue - 1, NumPyMinMaxReduce.ReduceLargeUInt32<NumPyMinMaxReduce.MaxLane<uint>>(start, n));
                    view[index] = 0;
                    view[(index + 1) % n] = uint.MaxValue;
                    Assert.AreEqual(0u, NumPyMinMaxReduce.ReduceLargeUInt32<NumPyMinMaxReduce.MinLane<uint>>(start, n));
                    Assert.AreEqual(uint.MaxValue, NumPyMinMaxReduce.ReduceLargeUInt32<NumPyMinMaxReduce.MaxLane<uint>>(start, n));
                }
            }
        }
        GC.KeepAlive(a);
    }

    private static void Check(NDArray a, uint low, uint high)
    {
        using var min = np.amin(a);
        using var max = np.amax(a);
        Assert.AreEqual(NPTypeCode.UInt32, min.typecode);
        Assert.AreEqual(NPTypeCode.UInt32, max.typecode);
        Assert.AreEqual(0, min.ndim);
        Assert.AreEqual(0, max.ndim);
        Assert.AreEqual(low, (uint)min.GetAtIndex(0));
        Assert.AreEqual(high, (uint)max.GetAtIndex(0));
    }
}
