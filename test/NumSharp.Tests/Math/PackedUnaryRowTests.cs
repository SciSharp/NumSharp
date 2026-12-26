using System;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;

namespace NumSharp.Tests.Math;

[TestClass]
public class PackedUnaryRowTests
{
    [TestMethod]
    public void ClipComplexPairsPreserveWholeNaNsAndChooseTheBoundOnATie()
    {
        // NumPy 2.5.4, np.clip(z, [0j], [complex(1,-0.)]). Both NaN
        // components come from the original element, including the payload.
        double nan = BitConverter.UInt64BitsToDouble(0x7FF8000000000042);
        Complex[] input = [new(-0.0, 0), new(-0.0, -0.0), new(0, -1), new(0, 1), new(1, 0),
            new(1, -1), new(1, 1), new(nan, .5), new(-1, nan), new(2, -2), new(-2, 3)];
        Complex hi = new(1, -0.0);
        Complex[] expected = [0, 0, 0, new(0, 1), hi, new(1, -1), hi, input[7], input[8], hi, 0];
        using var loStorage = np.array(new Complex[] { 123, 0 });
        using var hiStorage = np.array(new Complex[] { 123, hi });
        using var lower = loStorage["1:"];
        using var upper = hiStorage["1:"];
        var source = Enumerable.Repeat(input, 49).SelectMany(row => row).ToArray();
        using var owner = np.array(source);
        using var rows = owner.reshape(49, 11);
        using var reversed = rows[":,::-1"];
        using var first = rows["0:1"];
        using var broadcast = np.broadcast_to(first, new Shape(49, 11));
        foreach (var view in new[] { rows, reversed, broadcast })
        {
            using var clipped = np.clip(view, lower, upper);
            var row = ReferenceEquals(view, reversed) ? Enumerable.Reverse(expected).ToArray() : expected;
            var values = Enumerable.Repeat(row, 49).SelectMany(x => x).ToArray();
            CollectionAssert.AreEqual(MemoryMarshal.AsBytes(values.AsSpan()).ToArray(), clipped.tobytes());
        }
        CollectionAssert.AreEqual(MemoryMarshal.AsBytes(source.AsSpan()).ToArray(), owner.tobytes());
    }

    [TestMethod]
    public void SteppedFloatClipKeepsTheConstLoopZeroSignAndBoundPayload()
    {
        double nan = BitConverter.UInt64BitsToDouble(0xFFF8000000000042);
        var data = Enumerable.Range(0, 9 * 129).Select(i => i % 2 == 0 ? -0.0 : double.NaN).ToArray();
        using var storage = np.array(data);
        using var rows = storage.reshape(9, 129);
        using var step = rows[":,::2"];
        using var lo = np.array(new[] { 0.0 });
        using var hi = np.array(new[] { 1.0 });
        using var bound = np.array(new[] { nan });
        using var finite = np.clip(step, lo, hi);
        using var filled = np.clip(step, bound, hi);
        var actual = finite.ToArray<double>();
        var allNaN = filled.ToArray<double>();
        Assert.AreEqual(9 * 65, actual.Length);
        for (int i = 0; i < actual.Length; i++)
        {
            if ((i / 65) % 2 == 0)
                Assert.AreEqual(1UL << 63, BitConverter.DoubleToUInt64Bits(actual[i]));
            else Assert.IsTrue(double.IsNaN(actual[i]));
            Assert.AreEqual(0xFFF8000000000042UL, BitConverter.DoubleToUInt64Bits(allNaN[i]));
        }
    }

    [TestMethod]
    public void RintAndConjugateCastLogicalBooleanValues()
    {
        // A Boolean view of raw bytes may contain true encoded as 3 or 255.
        using var raw = np.array(Enumerable.Range(0, 8 * 129).Select(i => (byte)((i % 4) switch
            { 0 => 0, 1 => 255, 2 => 3, _ => 1 })).ToArray());
        using var flags = raw.view(np.bool_);
        using var matrix = flags.reshape(8, 129);
        using var step = matrix[":,::2"];
        using var line = matrix["0:1"];
        using var row = np.broadcast_to(line, new Shape(8, 129));
        foreach (var view in new[] { step, row })
        {
            using var rounded = np.rint(view);
            using var conjugate = np.conjugate(view);
            Assert.AreEqual(NPTypeCode.Half, rounded.typecode);
            Assert.AreEqual(NPTypeCode.SByte, conjugate.typecode);
            var expected = Enumerable.Range(0, (int)view.size).Select(i =>
                (ReferenceEquals(view, step) ? i / 65 * 129 + 2 * (i % 65) : i % 129) % 4 == 0 ? 0 : 1).ToArray();
            CollectionAssert.AreEqual(expected.Select(x => (Half)x).ToArray(), rounded.ToArray<Half>());
            CollectionAssert.AreEqual(expected.Select(x => (sbyte)x).ToArray(), conjugate.ToArray<sbyte>());
        }
    }
}
