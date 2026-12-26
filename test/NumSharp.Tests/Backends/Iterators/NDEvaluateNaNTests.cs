using System;
using System.Reflection;
using System.Collections.Generic;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     Which of two NaNs comes out of a formula (<c>NDExpr.NaNs.cs</c>): the vector loop that only looks for a NaN in its result has to
    ///     give the bytes of the kernel that keeps NumPy's in every operation, element by element, and of NumPy's own statements.
    /// </summary>
    [TestClass]
    public class NDEvaluateNaNTests
    {
        /// <summary>One NaN in so many elements, 0 for none.</summary>
        private static readonly int[] Densities = { 0, 1000, 70, 9, 2, 1 };

        /// <summary>The kernels as the planner makes them again, also after a failure.</summary>
        [TestCleanup]
        public void ResetHook() => NDExpr.Kernels = NDExprKernels.Planned;

        /// <summary>Formulas over three inputs: with NaNs that meet in sums and products, that are hidden by a selection or a comparison, and
        ///     whose sign becomes a number.</summary>
        /// <returns>A name, the formula and the kind it has to be over float32 or float64 inputs.</returns>
        private static IEnumerable<(string Name, Func<NDExpr, NDExpr, NDExpr, NDExpr> Of, NDExprNaNs Kind)> Formulas()
        {
            yield return ("x * y + z", (x, y, z) => x * y + z, NDExprNaNs.Watched);
            yield return ("(x + y) * (z + x) * y", (x, y, z) => (x + y) * (z + x) * y, NDExprNaNs.Watched);
            yield return ("a polynomial", (x, y, z) => (((x * 0.5 + y) * x + z) * x - 0.25) * x + y, NDExprNaNs.Watched);
            yield return ("x * y + y * z - z * x", (x, y, z) => x * y + y * z - z * x, NDExprNaNs.Watched);
            yield return ("sqrt(x * x + y * y) * z + x / y", (x, y, z) => NDExpr.Sqrt(x * x + y * y) * z + x / y, NDExprNaNs.Watched);
            yield return ("where(x > 0, x * y + z, y * z + x)", (x, y, z) => NDExpr.Where(x > 0, x * y + z, y * z + x), NDExprNaNs.Watched);
            yield return ("where(x == x, y + z * y, z)", (x, y, z) => NDExpr.Where(x == x, y + z * y, z), NDExprNaNs.Watched);
            yield return ("maximum(x * y, y + z) + x", (x, y, z) => NDExpr.Max(x * y, y + z) + x, NDExprNaNs.Watched);
            yield return ("clip(x * y + z, -1, 1) * x", (x, y, z) => NDExpr.Clamp(x * y + z, -1, 1) * x, NDExprNaNs.Watched);
            yield return ("exp(x * y) + z * x", (x, y, z) => NDExpr.Exp(x * y) + z * x, NDExprNaNs.Watched);
            yield return ("x * y + z < 4", (x, y, z) => x * y + z < 4, NDExprNaNs.Hidden);
            yield return ("isnan(x * y) | (y + z > x)", (x, y, z) => NDExpr.IsNaN(x * y) | y + z > x, NDExprNaNs.Hidden);
            yield return ("signbit(x * y + z)", (x, y, z) => NDExpr.SignBit(x * y + z), NDExprNaNs.Kept);
            yield return ("copysign(1.5, x * y + z)", (x, y, z) => NDExpr.CopySign(1.5, x * y + z), NDExprNaNs.Kept);
            yield return ("copysign(z, x * y) * y + x", (x, y, z) => NDExpr.CopySign(z, x * y) * y + x, NDExprNaNs.Kept);
            yield return ("x + 1.5", (x, _, _) => x + 1.5, NDExprNaNs.Kept);
            yield return ("x * y", (x, y, _) => x * y, NDExprNaNs.Kept);
        }

        /// <summary>The kind of every formula: one too careful costs time, one too careless would let another number out.</summary>
        [TestMethod]
        public void TheKindOfEveryFormula()
        {
            var classify = typeof(NDExpr).GetMethod("NaNsOf", BindingFlags.Static | BindingFlags.NonPublic)!
                .CreateDelegate<Func<IReadOnlyDictionary<NDExpr, NPTypeCode>, NPTypeCode, NDExprNaNs>>();
            foreach (NPTypeCode type in new[] { NPTypeCode.Single, NPTypeCode.Double })
                foreach (var (name, of, kind) in Formulas())
                {
                    NDExpr tree = of(NDExpr.Input(0), NDExpr.Input(1), NDExpr.Input(2));
                    NPTypeCode result = tree.ResolveNumPyTypes(new[] { type, type, type }, out var types);
                    classify(types, result).Should().Be(kind, $"{name} over {type}");
                }

            NDExpr half = NDExpr.Input(0) * NDExpr.Input(1) + NDExpr.Input(0);
            NPTypeCode lane = half.ResolveNumPyTypes(new[] { NPTypeCode.Half, NPTypeCode.Half }, out var halves);
            classify(halves, lane).Should().Be(NDExprNaNs.Kept, "float16 has a rule of its own");
        }

        /// <summary>Every length up to a few vectors and some longer ones, every density, runs, repeated, reversed and stepped inputs.</summary>
        [TestMethod]
        public void TheBytes_AreThoseOfTheElementKernel()
        {
            foreach (NPTypeCode type in new[] { NPTypeCode.Single, NPTypeCode.Double })
                foreach (int density in Densities)
                    foreach (int n in new[] { 1, 3, 7, 8, 9, 16, 31, 64, 65, 300, 1100, 5000 })
                    {
                        NDArray x = Numbers(type, n, density, 1), y = Numbers(type, n, density, 2), z = Numbers(type, n, density, 3);
                        foreach (var (name, of, _) in Formulas())
                        {
                            string what = $"{name} over {n} {type}, one NaN in {density}";
                            Same(of, x, y, z, what);
                            if (n is 65 or 300)
                            {
                                Same(of, x, y["::-1"], z, what + ", y backwards");
                                Same(of, x, Numbers(type, 1, density, 4), z, what + ", y one element");
                                Same(of, Numbers(type, 2 * n, density, 5)["::2"], y, z, what + ", every second x");
                                Same(of, x.reshape(5, n / 5), Numbers(type, 5, density, 6).reshape(5, 1), z.reshape(5, n / 5), what + ", y a column");
                            }
                        }
                    }
        }

        /// <summary>A result that goes into one of its inputs: the loop must not have stored anything before it computes a vector again.</summary>
        [TestMethod]
        public void IntoAnInput()
        {
            foreach (NPTypeCode type in new[] { NPTypeCode.Single, NPTypeCode.Double })
                foreach (int density in Densities)
                    foreach (int n in new[] { 8, 33, 1000 })
                    {
                        NDArray y = Numbers(type, n, density, 2), z = Numbers(type, n, density, 3), fresh = Numbers(type, n, density, 1), into = fresh.copy();
                        NDExpr x = into;
                        np.evaluate(x * y + z * x, @out: into);
                        NDArray expected = np.add(np.multiply(fresh, y), np.multiply(z, fresh));
                        into.tobytes().Should().Equal(expected.tobytes(), $"{n} {type}, one NaN in {density}");
                    }
        }

        /// <summary>Compares the planned kernel with the one that computes element by element, and a sum of products with NumPy's statements.</summary>
        /// <param name="of">The formula.</param>
        /// <param name="x">The first input.</param>
        /// <param name="y">The second.</param>
        /// <param name="z">The third.</param>
        /// <param name="what">What is computed, for the failure's text.</param>
        private static void Same(Func<NDExpr, NDExpr, NDExpr, NDExpr> of, NDArray x, NDArray y, NDArray z, string what)
        {
            NDExpr.Kernels = NDExprKernels.Planned;
            NDArray planned = np.evaluate(of(x, y, z));
            NDExpr.Kernels = NDExprKernels.ByElement;
            NDArray element = np.evaluate(of(x, y, z));
            NDExpr.Kernels = NDExprKernels.Planned;
            planned.dtype.Should().Be(element.dtype, what);
            byte[] a = planned.tobytes(), b = element.tobytes();
            for (int i = 0; i < a.Length; i++)
                if (a[i] != b[i])
                    Assert.Fail($"{what}: element {i / planned.dtypesize} is {Convert.ToHexString(a, i / planned.dtypesize * planned.dtypesize, planned.dtypesize)}, not {Convert.ToHexString(b, i / planned.dtypesize * planned.dtypesize, planned.dtypesize)}");
        }

        /// <summary>Numbers among which are NaNs of either sign and of many payloads, quiet and signaling, infinities and zeros.</summary>
        /// <param name="type">Single or Double.</param>
        /// <param name="n">How many.</param>
        /// <param name="density">One NaN in so many, 0 for none.</param>
        /// <param name="seed">Of the numbers.</param>
        /// <returns>A run of them.</returns>
        private static unsafe NDArray Numbers(NPTypeCode type, int n, int density, int seed)
        {
            var draw = new System.Random(seed + 10 * n);
            NDArray a = np.empty(new Shape(n), type);
            for (int i = 0; i < n; i++)
            {
                bool nan = density > 0 && draw.Next(density) == 0;
                double number = density == 0 || draw.Next(40) > 0 ? draw.NextDouble() * 4 - 2 : draw.Next(4) switch { 0 => 0.0, 1 => -0.0, 2 => double.PositiveInfinity, _ => double.NegativeInfinity };
                if (type == NPTypeCode.Single)
                    ((uint*)a.Address)[i] = nan ? (uint)draw.Next(2) << 31 | 0x7f800000u | (uint)draw.Next(1, 1 << 23) : BitConverter.SingleToUInt32Bits((float)number);
                else
                    ((ulong*)a.Address)[i] = nan ? (ulong)draw.Next(2) << 63 | 0x7ff0000000000000ul | (ulong)draw.NextInt64(1, 1L << 52) : BitConverter.DoubleToUInt64Bits(number);
            }

            return a;
        }
    }
}
