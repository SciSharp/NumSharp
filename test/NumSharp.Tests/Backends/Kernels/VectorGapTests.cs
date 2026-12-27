using System;
using System.Linq;
using System.Numerics;
using System.Reflection;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

namespace NumSharp.Tests.Backends.Kernels
{
    /// <summary>
    ///     What an emitted kernel calls where an operator of a vector would be slow or is missing: products of bytes and of 64-bit integers, which
    ///     x86 has no instruction for; rounding, which .NET 8's library does not have for vectors; and the float32 functions that ask first whether
    ///     a vector has ordinary values only. Each gives the bits of what it replaces.
    /// </summary>
    /// <remarks>
    ///     .NET 8 multiplies such integers one lane after the other: <c>a * b + c</c> over 16,384 int64 numbers took 45 us in an expression, and
    ///     takes 5; over bytes 18 and 1. <c>np.rint</c> over float64 took 34 us and takes 4.
    /// </remarks>
    [TestClass]
    public class VectorGapTests
    {
        /// <summary>A vector of some lanes, boxed for a call by reflection.</summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="lanes">The lanes, as many as a vector of 128, 256 or 512 bits has.</param>
        /// <returns>The vector.</returns>
        private static object Boxed<T>(T[] lanes) where T : unmanaged
            => lanes.Length == Vector128<T>.Count ? Vector128.Create(lanes) : lanes.Length == Vector256<T>.Count ? Vector256.Create(lanes) : (object)Vector512.Create(lanes);

        /// <summary>The lanes of a boxed vector.</summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="vector">The vector.</param>
        /// <returns>Its lanes.</returns>
        /// <exception cref="ArgumentException">It is no vector of that type.</exception>
        private static T[] Lanes<T>(object vector) where T : unmanaged
        {
            var lanes = new T[vector is Vector128<T> ? Vector128<T>.Count : vector is Vector256<T> ? Vector256<T>.Count : Vector512<T>.Count];
            switch (vector)
            {
                case Vector128<T> v: v.CopyTo(lanes); break;
                case Vector256<T> v: v.CopyTo(lanes); break;
                case Vector512<T> v: v.CopyTo(lanes); break;
                default: throw new ArgumentException($"{vector.GetType()} is no vector of {typeof(T)}");
            }

            return lanes;
        }

        /// <summary>An array of lanes for vectors of a width.</summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="bits">The width.</param>
        /// <param name="lane">Draws a lane.</param>
        /// <returns>The lanes.</returns>
        private static T[] Draw<T>(int bits, Func<T> lane) where T : unmanaged => Enumerable.Range(0, bits / 8 / System.Runtime.CompilerServices.Unsafe.SizeOf<T>()).Select(_ => lane()).ToArray();

        /// <summary>Both ways to ask for a product of two vectors give the scalar one, modulo the width, over limits and over random numbers.</summary>
        [TestMethod]
        public void Products_AreTheScalarOnes()
        {
            using var scope = new AssertionScope();
            foreach (int bits in new[] { 128, 256, 512 })
            {
                Of<byte>(bits);
                Of<sbyte>(bits);
                Of<short>(bits);
                Of<int>(bits);
                Of<long>(bits);
                Of<ulong>(bits);
            }

            static void Of<T>(int bits) where T : unmanaged, IBinaryInteger<T>, IMinMaxValue<T>
            {
                var rng = new System.Random(bits);
                T Lane() => rng.Next(4) != 0 ? T.CreateTruncating(rng.NextInt64(long.MinValue, long.MaxValue))
                    : new[] { T.Zero, T.One, T.AllBitsSet, T.MinValue, T.MaxValue, T.CreateTruncating(1L << 32), T.CreateTruncating((1L << 32) - 1), T.CreateTruncating(0x80) }[rng.Next(8)];
                foreach (var product in new[] { VectorMethodCache.MultiplyVectorVector(bits, typeof(T)), VectorMethodCache.Operator(bits, typeof(T), "op_Multiply") })
                    for (int rep = 0; rep < 300; rep++)
                    {
                        T[] a = Draw(bits, Lane), b = Draw(bits, Lane);
                        Lanes<T>(product.Invoke(null, new[] { Boxed(a), Boxed(b) })).Should().Equal(a.Zip(b, (x, y) => unchecked(x * y)), "{0} of {1} bits", typeof(T).Name, bits);
                    }
            }
        }

        /// <summary>Which products are not the operator's: those of bytes on every x86 host, those of 64-bit integers before .NET 9.</summary>
        /// <remarks>What the operator costs there shows in no result, so this is what keeps it out.</remarks>
        [TestMethod]
        public void TheJitsSlowProducts_AreNotCalled()
        {
            using var scope = new AssertionScope();
            foreach (var (type, own) in new[]
                     {
                         (typeof(byte), Sse2.IsSupported ? typeof(ByteMultiply) : null), (typeof(sbyte), Sse2.IsSupported ? typeof(ByteMultiply) : null), (typeof(short), null), (typeof(int), null), (typeof(double), null),
                         (typeof(long), Sse2.IsSupported && Environment.Version.Major < 9 ? typeof(Int64Multiply) : null), (typeof(ulong), Sse2.IsSupported && Environment.Version.Major < 9 ? typeof(Int64Multiply) : null),
                     })
            {
                foreach (int bits in new[] { 128, 256 })
                {
                    VectorMethodCache.Operator(bits, type, "op_Multiply").DeclaringType.Should().Be(
                        own ?? VectorMethodCache.V(bits, type), "{0} at {1} bits", type.Name, bits);
                    VectorMethodCache.MultiplyVectorVector(bits, type).DeclaringType.Should().Be(
                        own ?? VectorMethodCache.Container(bits), "{0} at {1} bits", type.Name, bits);
                }
            }
        }

        /// <summary>A host with the instruction rounds vectors under every runtime, to the bits of <see cref="Math.Round(double)"/> and
        ///     <see cref="Math.Truncate(double)"/>: halves to even, the sign of a zero, a NaN's payload.</summary>
        /// <remarks>A signalling NaN becomes a quiet one, as in NumPy's loops and in C. Those two methods keep it as it is when they are called
        ///     through a delegate, and make it quiet where the JIT puts the instruction in their place.</remarks>
        [TestMethod]
        public void Roundings_AreTheScalarOnes()
        {
            using var scope = new AssertionScope();
            var rng = new System.Random(7);
            double[] special = { 0.0, -0.0, 0.5, -0.5, 1.5, 2.5, -2.5, -0.3, 0.49999999999999994, 4503599627370497.5, 8388609.5, 1e300, -1e300, double.Epsilon, double.PositiveInfinity, double.NegativeInfinity,
                double.NaN, BitConverter.Int64BitsToDouble(0x7FF8000000000123), BitConverter.Int64BitsToDouble(unchecked((long)0xFFF0000000000001)) };
            foreach (var (bits, isThere) in new[] { (128, Sse41.IsSupported), (256, Avx.IsSupported) })
                foreach (var (name, wide, narrow) in new (string, Func<double, double>, Func<float, float>)[] { ("Round", System.Math.Round, MathF.Round), ("Truncate", System.Math.Truncate, MathF.Truncate) })
                {
                    MethodInfo ofDoubles = VectorMethodCache.ContainerUnaryOrNull(bits, name, typeof(double)), ofSingles = VectorMethodCache.ContainerUnaryOrNull(bits, name, typeof(float));
                    if (!isThere)
                        continue;   // .NET 9 and later round in software then
                    ofDoubles.Should().NotBeNull("{0} of {1} bits", name, bits);
                    ofSingles.Should().NotBeNull("{0} of {1} bits", name, bits);
                    for (int rep = 0; rep < 200; rep++)
                    {
                        var x = Draw(bits, () => rng.Next(2) == 0 ? special[rng.Next(special.Length)] : (rng.NextDouble() - 0.5) * System.Math.Pow(10, rng.Next(20)));
                        var y = x.Select(v => (float)v).Concat(x.Select(v => (float)(v * 3))).ToArray();
                        Lanes<double>(ofDoubles.Invoke(null, new[] { Boxed(x) })).Select(BitConverter.DoubleToInt64Bits).Should()
                            .Equal(x.Select(v => BitConverter.DoubleToInt64Bits(wide(v)) | (double.IsNaN(v) ? 0x0008000000000000 : 0)), "{0} of {1} bits", name, bits);
                        Lanes<float>(ofSingles.Invoke(null, new[] { Boxed(y) })).Select(BitConverter.SingleToInt32Bits).Should()
                            .Equal(y.Select(v => BitConverter.SingleToInt32Bits(narrow(v)) | (float.IsNaN(v) ? 0x00400000 : 0)), "{0} of {1} bits", name, bits);
                    }
                }
        }

        /// <summary>
        ///     The float32 functions with a shorter way for vectors of ordinary values: over any bits a float32 can have, alone in a vector and
        ///     beside ordinary ones, they give what the full functions do.
        /// </summary>
        [TestMethod]
        public void ShorterFunctions_GiveTheFullOnesBits()
        {
            if (!NDFloatMath.IsExpVectorAccelerated(256))
                Assert.Inconclusive("the emitted kernels compute these functions one element after another without FMA.");
            using var scope = new AssertionScope();
            foreach (int bits in Avx512F.IsSupported ? new[] { 256, 512 } : new[] { 256 })
                foreach (var (shorter, full) in new[] { ("ExpWide", "Exp"), ("Exp2Wide", "Exp2"), ("LogPositive", "Log"), ("SinWide", "Sin"), ("CosWide", "Cos") })
                {
                    var vector = new[] { VectorMethodCache.V(bits, typeof(float)) };
                    var one = typeof(NDFloatMath).GetMethod(shorter, BindingFlags.NonPublic | BindingFlags.Static, vector);
                    var other = typeof(NDFloatMath).GetMethod(full, BindingFlags.Public | BindingFlags.Static, vector);
                    one.Should().NotBeNull("{0} of {1} bits", shorter, bits);
                    var rng = new System.Random(bits + shorter.Length);
                    for (int rep = 0; rep < 2000; rep++)
                    {
                        // Ordinary values, one lane of any bits among them, or any bits everywhere.
                        int kind = rep % 3, odd = rng.Next(8), lane = 0;
                        var x = Draw(bits, () => kind == 2 || kind == 1 && lane++ == odd ? BitConverter.Int32BitsToSingle(rng.Next(int.MinValue, int.MaxValue)) : (float)(rng.NextDouble() * 80 * (full == "Log" ? 1 : rng.Next(2) * 2 - 1)));
                        Lanes<float>(one.Invoke(null, new[] { Boxed(x) })).Select(BitConverter.SingleToInt32Bits).Should().Equal(Lanes<float>(other.Invoke(null, new[] { Boxed(x) })).Select(BitConverter.SingleToInt32Bits), "{0} of {1} bits", shorter, bits);
                    }
                }
        }

        /// <summary>The functions whose kernels take the products: eager, reduced and in an expression, over every length around a vector.</summary>
        [NDScoped]
        [TestMethod]
        public void ArraysOfEveryLength_AreMultiplied()
        {
            using var scope = new AssertionScope();
            foreach (int n in Enumerable.Range(1, 70).Concat(new[] { 127, 128, 129, 600 }))
            {
                Of<long>(n);
                Of<ulong>(n);
                Of<sbyte>(n);
                Of<byte>(n);
            }

            static void Of<T>(int n) where T : unmanaged, IBinaryInteger<T>
            {
                var rng = new System.Random(n);
                T[] a = Enumerable.Range(0, n).Select(_ => T.CreateTruncating(rng.NextInt64(long.MinValue, long.MaxValue))).ToArray(), b = Enumerable.Reverse(a).Select(v => unchecked(v + T.One)).ToArray();
                NDArray x = np.array(a), y = np.array(b);
                T[] products = a.Zip(b, (p, q) => unchecked(p * q)).ToArray(), squares = a.Select(p => unchecked(p * p)).ToArray();
                np.multiply(x, y).ToArray<T>().Should().Equal(products, "{0} x {1}", n, typeof(T).Name);
                np.square(x).ToArray<T>().Should().Equal(squares, "{0} x {1}", n, typeof(T).Name);
                np.evaluate((NDExpr)x * y + NDExpr.Square(x)).ToArray<T>().Should().Equal(products.Zip(squares, (p, q) => unchecked(p + q)), "{0} x {1}", n, typeof(T).Name);
                np.prod(x, dtype: x.dtype).ToArray<T>().Should().Equal(new[] { a.Aggregate(T.One, (p, q) => unchecked(p * q)) }, "{0} x {1}", n, typeof(T).Name);
            }
        }
    }
}
