using System;
using System.Linq;
using System.Numerics;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Utilities;

namespace NumSharp.Tests.Math;

[TestClass]
public class DenseDivisionTests
{
    [TestMethod]
    public void EverySignedAndUnsignedBytePairIncludingTheHardwareTails()
    {
        Check<byte>();
        Check<sbyte>();

        static void Check<T>() where T : unmanaged, IBinaryInteger<T>
        {
            var a = new T[65536 + 17];
            var b = new T[a.Length];
            var expected = new T[a.Length];
            var div = new T[a.Length];
            var rem = new T[a.Length];
            for (int i = 0; i < a.Length; i++)
            {
                // A coprime increment walks all 65,536 pairs. Adjacent
                // lanes have different values in both operands.
                int key = unchecked(40507 * i);
                a[i] = T.CreateTruncating(key);
                b[i] = T.CreateTruncating(key >> 8);
                int x = int.CreateChecked(a[i]), y = int.CreateChecked(b[i]);
                expected[i] = T.CreateTruncating(x * y);
                if (y == 0) continue;
                int q = (int)System.Math.Floor((double)x / y);
                div[i] = T.CreateTruncating(q);
                rem[i] = T.CreateTruncating(x - q * y);
            }
            using var first = np.array(new[] { T.Zero }.Concat(a).ToArray());
            using var x0 = first["1:"];
            using var second = np.array(b);
            using var q0 = np.floor_divide(x0, second);
            using var r0 = np.mod(x0, second);
            using var m0 = np.multiply(x0, second);
            CollectionAssert.AreEqual(div, q0.ToArray<T>());
            CollectionAssert.AreEqual(rem, r0.ToArray<T>());
            CollectionAssert.AreEqual(expected, m0.ToArray<T>());
            foreach (int scale in new[] { 0, 1, 2, 7, 127, 128, 255 })
            {
                using var scalar = NDArray.Scalar(T.CreateTruncating(scale));
                using var left = np.multiply(scalar, x0);
                using var right = np.multiply(x0, scalar);
                var answer = a.Select(x => T.CreateTruncating(int.CreateChecked(x) * scale)).ToArray();
                CollectionAssert.AreEqual(answer, left.ToArray<T>());
                CollectionAssert.AreEqual(answer, right.ToArray<T>());
            }
        }
    }

    [TestMethod]
    public void MultiplyKeepsBothCrossTermsAndWrapsAt64Bits()
    {
        Check<long>();
        Check<ulong>();

        static void Check<T>() where T : unmanaged, IBinaryInteger<T>
        {
            // Include all products of the boundaries around the low
            // word and sign bit, plus a final incomplete vector.
            ulong[] bits = [0, 1, uint.MaxValue, 1UL << 32, (1UL << 32) + 1,
                long.MaxValue, 1UL << 63, ulong.MaxValue];
            var a = Enumerable.Range(0, 259).Select(i => T.CreateTruncating(bits[i / 8 % 8])).ToArray();
            var b = Enumerable.Range(0, a.Length).Select(i => T.CreateTruncating(bits[i % 8])).ToArray();
            using var owner = np.array(new[] { T.Zero }.Concat(a).ToArray());
            using var x = owner["1:"];
            x.setflags(write: false);
            using var y = np.array(b);
            var factor = T.CreateTruncating(0x80000001ffffffffUL);
            using var scalar = NDArray.Scalar(factor);
            using var pair = np.multiply(x, y);
            using var square = np.multiply(y, y);
            using var left = np.multiply(scalar, y);
            using var right = np.multiply(x, scalar);
            CollectionAssert.AreEqual(a.Zip(b, Product).ToArray(), pair.ToArray<T>());
            CollectionAssert.AreEqual(b.Select(v => Product(v, v)).ToArray(), square.ToArray<T>());
            CollectionAssert.AreEqual(b.Select(v => Product(factor, v)).ToArray(), left.ToArray<T>());
            CollectionAssert.AreEqual(a.Select(v => Product(v, factor)).ToArray(), right.ToArray<T>());

            static T Product(T x, T y) => T.CreateTruncating(BigInteger.CreateChecked(x) * BigInteger.CreateChecked(y));
        }
    }

    [TestMethod]
    public void ComplexPairsAndScalarsPreserveRoundingThroughTheLastPartialVector()
    {
        var rng = new System.Random(71);
        Complex Value() => new(rng.NextDouble() * 4 - 2, rng.NextDouble() * 4 - 2);
        foreach (int n in new[] { 1, 15, 16, 17, 18, 19, 64, 257, 4099 })
        {
            var first = Enumerable.Range(0, n + 1).Select(_ => Value()).ToArray();
            var second = Enumerable.Range(0, n).Select(_ => Value()).ToArray();
            first[^1] = new Complex(-0.0, 0);
            if (n > 64)
            {
                first[n - 17] = new Complex(double.NaN, double.PositiveInfinity);
                second[n - 17] = new Complex(0, -1);
            }
            var factor = new Complex(2, -1);
            using var owner = np.array(first);
            using var x = owner["1:"];
            using var y = np.array(second);
            using var scalar = NDArray.Scalar(factor);
            using var sum = np.add(x, y);
            using var difference = np.subtract(scalar, y);
            using var product = np.multiply(x, y);
            using var scale = np.multiply(x, scalar);
            using var square = np.multiply(y, y);
            Check(sum, i => first[i + 1] + second[i]);
            Check(difference, i => factor - second[i]);
            Check(product, i => NDComplexMath.Multiply(first[i + 1], second[i]));
            Check(scale, i => NDComplexMath.Multiply(first[i + 1], factor));
            Check(square, i => NDComplexMath.Multiply(second[i], second[i]));
        }

        static void Check(NDArray actual, Func<int, Complex> reference)
        {
            var values = actual.ToArray<Complex>();
            for (int i = 0; i < values.Length; i++)
            {
                var z = reference(i);
                Assert.AreEqual(BitConverter.DoubleToInt64Bits(z.Real), BitConverter.DoubleToInt64Bits(values[i].Real));
                Assert.AreEqual(BitConverter.DoubleToInt64Bits(z.Imaginary), BitConverter.DoubleToInt64Bits(values[i].Imaginary));
            }
        }
    }

    [TestMethod]
    public void IntegerDivisionUsesFloorAndWrapsTheOverflowPair()
    {
        Check<sbyte>();
        Check<byte>();
        Check<short>();
        Check<ushort>();
        Check<char>();
        Check<int>();
        Check<uint>();
        Check<long>();
        Check<ulong>();

        static void Check<T>() where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
        {
            int[] small = [-127, 0, 7, -1, -2, 17, 124, 25, -11, -21, 3, 12, 0];
            foreach (int n in new[] { 1, 7, 8, 15, 16, 31, 32, 33, 129, 1027 })
            {
                var a = Enumerable.Range(0, n).Select(i => T.CreateTruncating(small[i % small.Length])).ToArray();
                var b = Enumerable.Range(0, n).Select(i => T.CreateTruncating(small[(5 * i + 2) % small.Length])).ToArray();
                if (n > 32)
                {
                    a[^1] = T.MinValue;
                    a[^2] = T.MaxValue;
                    a[^3] = T.MaxValue;
                    b[^1] = T.AllBitsSet;
                    b[^2] = T.One;
                    b[^3] = T.CreateChecked(7);
                }
                using var storage = np.array(new[] { T.One }.Concat(a).ToArray());
                using var x = storage["1:"];
                using var y = np.array(b);
                using var seven = NDArray.Scalar(T.CreateChecked(7));
                x.setflags(write: false);
                Run(x, y, a, b);
                Run(x, seven, a, [T.CreateChecked(7)]);
                Run(seven, y, [T.CreateChecked(7)], b);
            }

            static void Run(NDArray x, NDArray y, T[] a, T[] b)
            {
                using var rem = np.mod(x, y);
                using var div = np.floor_divide(x, y);
                var q = div.ToArray<T>();
                var r = rem.ToArray<T>();
                int length = System.Math.Max(a.Length, b.Length);
                Assert.AreEqual(length, r.Length);
                Assert.AreEqual(length, q.Length);
                for (int i = 0; i < length; i++)
                {
                    Int128 u = Int128.CreateChecked(a[i % a.Length]);
                    Int128 v = Int128.CreateChecked(b[i % b.Length]);
                    Int128 expected = v == 0 ? 0 : u / v;
                    if (v != 0 && u % v != 0 && (u < 0) != (v < 0)) expected--;
                    Assert.AreEqual(T.CreateTruncating(expected), q[i]);
                    Assert.AreEqual(T.CreateTruncating(v == 0 ? 0 : u - expected * v), r[i]);
                }
            }
        }
    }

    [TestMethod]
    public void RoundingToTheNextIntegerDoesNotLoseTheResidue()
    {
        Check<Half>();
        Check<float>();
        Check<double>();

        static void Check<T>() where T : unmanaged, IFloatingPointIeee754<T>
        {
            var rng = new System.Random(946);
            const int n = 8195;
            var a = new T[n];
            var b = new T[n];
            for (int i = 0; i < n; i++)
            {
                b[i] = T.CreateTruncating((rng.NextDouble() - .5) * 13);
                a[i] = T.CreateTruncating(rng.Next(-511, 512)) * b[i];
                if (i % 3 == 0) a[i] = T.BitDecrement(a[i]);
                if (i % 3 == 1) a[i] = T.BitIncrement(a[i]);
            }
            T[] cuts = [T.Zero, T.NegativeZero, T.Epsilon, -T.Epsilon, T.One, -T.One, T.NaN,
                T.PositiveInfinity, T.NegativeInfinity, T.BitDecrement(T.PositiveInfinity)];
            for (int i = 0; i < cuts.Length; i++)
            for (int j = 0; j < cuts.Length; j++)
            {
                a[i * cuts.Length + j] = cuts[i];
                b[i * cuts.Length + j] = cuts[j];
            }
            using var x = np.array(a);
            using var y = np.array(b);
            using var s = NDArray.Scalar(T.CreateTruncating(.1));
            Run(x, y, a, b);
            Run(x, s, a, [T.CreateTruncating(.1)]);
            Run(s, y, [T.CreateTruncating(.1)], b);
        }

        static void Run<T>(NDArray x, NDArray y, T[] a, T[] b) where T : unmanaged, IFloatingPointIeee754<T>
        {
            using var div = np.floor_divide(x, y);
            using var rem = np.mod(x, y);
            var q = div.ToArray<T>();
            var r = rem.ToArray<T>();
            for (int i = 0; i < q.Length; i++)
            {
                double u = double.CreateTruncating(a[i % a.Length]);
                double v = double.CreateTruncating(b[i % b.Length]);
                double expectedQ = typeof(T) == typeof(double) ? NDDivision.FloorDivDouble(u, v) :
                    NDDivision.FloorDivSingle((float)u, (float)v);
                double expectedR = typeof(T) == typeof(double) ? NDDivision.RemDouble(u, v) :
                    NDDivision.RemSingle((float)u, (float)v);
                Equal(T.CreateTruncating(expectedQ), q[i], i);
                Equal(T.CreateTruncating(expectedR), r[i], i);
            }
        }

        static void Equal<T>(T x, T y, int i) where T : IFloatingPointIeee754<T>
        {
            if (T.IsNaN(x) && T.IsNaN(y)) return;
            if (x != y || T.IsNegative(x) != T.IsNegative(y))
                Assert.Fail($"{typeof(T)} lane {i} expected {x}, got {y}");
        }
    }
}
