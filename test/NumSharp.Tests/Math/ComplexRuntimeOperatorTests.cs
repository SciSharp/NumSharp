using System;
using System.Linq;
using System.Numerics;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;
using NumSharp.Utilities;

namespace NumSharp.Tests.Math
{
    /// <summary>
    ///     Complex products and quotients that NumSharp computes in C# loops do not depend on the runtime. Since .NET 11,
    ///     <see cref="Complex"/>'s <c>*</c> and <c>/</c> compute a result of two NaN parts again and answer with infinities and zeros
    ///     (C99's Annex G), where NumPy's formulas give NaN: with the operators, 2,296 of the 14,641 products of
    ///     <see cref="Specials"/> in <c>np.matmul</c> were not NumPy's on .NET 11.
    /// </summary>
    /// <remarks>
    ///     The suite runs on .NET 8 and .NET 10, where the operators are still the plain formulas. To see what these tests guard, run the
    ///     net10.0 build on .NET 11 (<c>DOTNET_ROLL_FORWARD=LatestMajor dotnet test --no-build -f net10.0</c>).
    /// </remarks>
    [TestClass]
    public class ComplexRuntimeOperatorTests : TestClass
    {
        /// <summary>Every complex number whose parts are one of eleven special values: zeros of both signs, a subnormal, a number whose square
        /// overflows, the infinities and a NaN.</summary>
        /// <returns>121 numbers.</returns>
        private static Complex[] Specials()
        {
            double[] parts = { 0.0, -0.0, 1.0, -1.0, 2.5, -3.0, 1e-320, 1e308, double.PositiveInfinity, double.NegativeInfinity, double.NaN };
            return (from re in parts from im in parts select new Complex(re, im)).ToArray();
        }

        /// <summary>Compares two numbers by the bits of their parts, with every NaN equal: which NaN a product keeps is not a contract.</summary>
        /// <param name="a">One number.</param>
        /// <param name="b">The other.</param>
        /// <returns>Whether they are the same, signs of zeros included.</returns>
        private static bool Same(Complex a, Complex b)
        {
            static bool Part(double x, double y) => double.IsNaN(x) ? double.IsNaN(y) : BitConverter.DoubleToInt64Bits(x) == BitConverter.DoubleToInt64Bits(y);
            return Part(a.Real, b.Real) && Part(a.Imaginary, b.Imaginary);
        }

        /// <summary>
        ///     A matrix product without BLAS adds textbook products to 0, for every pair of special numbers and in each of its loops: rows
        ///     beside each other, a stepped right operand, and an operand of another dtype on either side.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for the first product that differs.</exception>
        /// <remarks>NumPy 2.5.4 gives these bits for all 14,641 pairs (checked with the arrays themselves).</remarks>
        [NDScoped]
        [TestMethod]
        public void Matmul_OfSpecialParts_IsNumPysFormula()
        {
            Complex[] z = Specials();
            double[] reals = { 0.0, -0.0, 1.0, -3.0, double.PositiveInfinity, double.NaN };
            NDArray column = np.array(z).reshape(-1, 1), row = np.array(z).reshape(1, -1), numbers = np.array(reals);
            Complex[] reversed = Enumerable.Reverse(z).ToArray();

            Compare(np.matmul(column, row), z, z, "rows beside each other");
            Compare(np.matmul(column, row[":, ::-1"]), z, reversed, "a stepped right operand");
            Compare(np.matmul(column, numbers.reshape(1, -1)), z, reals.Select(r => new Complex(r, 0)).ToArray(), "complex128 @ float64");
            Compare(np.matmul(numbers.reshape(-1, 1), row), reals.Select(r => new Complex(r, 0)).ToArray(), z, "float64 @ complex128");

            // Compares an outer product with the formula in doubles; the sum starts at 0, which makes a negative zero positive.
            static void Compare(NDArray products, Complex[] left, Complex[] right, string how)
            {
                Complex[] flat = products.ToArray<Complex>();
                flat.Length.Should().Be(left.Length * right.Length, how);
                for (var i = 0; i < flat.Length; i++)
                {
                    Complex a = left[i / right.Length], b = right[i % right.Length];
                    var expected = new Complex(0.0 + (a.Real * b.Real - a.Imaginary * b.Imaginary), 0.0 + (a.Imaginary * b.Real + a.Real * b.Imaginary));
                    if (!Same(flat[i], expected))
                        Assert.Fail($"{how}: {a} times {b} is {flat[i]} instead of {expected}");
                }
            }
        }

        /// <summary>
        ///     Every function that multiplies one row by another gives NumPy's product of two numbers over infinities, whether the rows are
        ///     dense or stepped: they share a loop whose arithmetic is generic, <c>T * T</c>, which for a complex number is the operator.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for every product that differs.</exception>
        [NDScoped]
        [TestMethod]
        public void RowProducts_OverInfinities_AreNumPys()
        {
            const double inf = double.PositiveInfinity, nan = double.NaN;
            using var scope = new AssertionScope();
            // NumPy 2.5.4, each of the functions: np.dot([1j, 0, 0], [complex(inf, inf), 0, 0]) is nan+nanj, and so on.
            foreach (var (a, b, product) in new[]
                     {
                         (new Complex(0, 1), new Complex(inf, inf), new Complex(nan, nan)),
                         (new Complex(inf, 1), new Complex(0, 1), new Complex(nan, inf)),
                         (new Complex(2, 0), new Complex(inf, nan), new Complex(nan, nan)),
                     })
                foreach (bool stepped in new[] { false, true })
                {
                    // Zeros around the number: they add nothing, and a stepped row skips others that would.
                    NDArray x = stepped ? np.array(new[] { a, 7, 0, 7, 0 })["::2"] : np.array(new[] { a, 0, 0 });
                    NDArray y = stepped ? np.array(new[] { b, 7, 0, 7, 0 })["::2"] : np.array(new[] { b, 0, 0 });
                    NDArray xRow = x.reshape(1, -1), yColumn = y.reshape(-1, 1);
                    foreach (var (result, how) in new[]
                             {
                                 (np.dot(x, y), "dot"), (np.inner(x, y), "inner"), (np.matmul(x, y), "matmul"), (np.matmul(xRow, yColumn), "matmul of a row and a column"), (np.vdot(np.conjugate(x), y), "vdot"),
                                 (np.vecdot(np.conjugate(x), y), "vecdot"), (np.matvec(xRow, y), "matvec"), (np.vecmat(np.conjugate(x), yColumn), "vecmat"), (np.einsum("i,i", x, y), "einsum"),
                             })
                    {
                        Complex one = result.ToArray<Complex>().Single();
                        Same(one, product).Should().BeTrue("{0} of {1} and {2} ({3}) is {4} in NumPy, not {5}", how, a, b, stepped ? "stepped" : "dense", product, one);
                    }
                }
        }

        /// <summary>
        ///     The helpers that the loops call are what <see cref="Complex"/>'s operators are on .NET 8 to 10, bit for bit over every pair of
        ///     special numbers: moving the loops to them changed no result there. On a newer runtime the numbers of .NET 10 stand in.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for the first pair that differs.</exception>
        [TestMethod]
        public void ProductAndQuotient_AreTheOperatorsOfDotNet10()
        {
            const double inf = double.PositiveInfinity, nan = double.NaN;
            using var scope = new AssertionScope();
            if (Environment.Version.Major <= 10)
            {
                Complex[] z = Specials();
                foreach (Complex a in z)
                    foreach (Complex b in z)
                    {
                        if (!Same(NDComplexMath.TextbookMultiply(a, b), a * b))
                            Assert.Fail($"{a} * {b} is {NDComplexMath.TextbookMultiply(a, b)} instead of {a * b}");
                        if (!Same(NDComplexMath.SmithDivide(a, b), a / b))
                            Assert.Fail($"{a} / {b} is {NDComplexMath.SmithDivide(a, b)} instead of {a / b}");
                    }
            }

            foreach (var (a, b, product, quotient) in new[]
                     {
                         (new Complex(0, 1), new Complex(inf, inf), new Complex(nan, nan), new Complex(nan, nan)),
                         (new Complex(0, 0), new Complex(inf, nan), new Complex(nan, nan), new Complex(nan, nan)),
                         (new Complex(-1, -0.0), new Complex(1, 0), new Complex(-1, -0.0), new Complex(-1, 0)),
                         (new Complex(1, 2), new Complex(3, 4), new Complex(-5, 10), new Complex(0.44, 0.08)),
                         (new Complex(1, 2), new Complex(0, 0), new Complex(0, 0), new Complex(nan, nan)),
                     })
            {
                Same(NDComplexMath.TextbookMultiply(a, b), product).Should().BeTrue("{0} * {1} is {2}, not {3}", a, b, product, NDComplexMath.TextbookMultiply(a, b));
                Same(NDComplexMath.SmithDivide(a, b), quotient).Should().BeTrue("{0} / {1} is {2}, not {3}", a, b, quotient, NDComplexMath.SmithDivide(a, b));
            }
        }

        /// <summary>
        ///     The managed LU divides with Smith's formula on every runtime, so a system over infinities has NumPy's NaN, and an infinite
        ///     pivot NumPy's 0.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another solution.</exception>
        [NDScoped]
        [TestMethod]
        public void Solve_OverInfinities_IsNumPys()
        {
            const double inf = double.PositiveInfinity, nan = double.NaN;
            using var scope = new AssertionScope();
            // NumPy 2.5.4: np.linalg.solve([[a]], [b]).
            foreach (var (a, b, solution) in new[]
                     {
                         (new Complex(inf, inf), new Complex(1, 0), new Complex(nan, nan)),
                         (new Complex(inf, 0), new Complex(1, 1), new Complex(0, 0)),
                         (new Complex(nan, inf), new Complex(1, 0), new Complex(nan, nan)),
                         (new Complex(0, 1), new Complex(inf, inf), new Complex(nan, nan)),
                         (new Complex(2, 0), new Complex(inf, nan), new Complex(nan, nan)),
                     })
            {
                Complex x = np.linalg.solve(np.array(new[,] { { a } }), np.array(new[] { b })).GetComplex(0);
                Same(x, solution).Should().BeTrue("solve([[{0}]], [{1}]) is {2} in NumPy, not {3}", a, b, solution, x);
            }
        }

        /// <summary>The product kernel for iterators multiplies with NumPy's formula: <c>1j</c> times <c>inf+infj</c> is NaN in both parts.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another product.</exception>
        [NDScoped]
        [TestMethod]
        public void ComplexProdKernel_IsNumPysFormula()
        {
            NDArray z = np.array(new[] { new Complex(0, 1), new Complex(double.PositiveInfinity, double.PositiveInfinity) });
            using var iter = NDIterRef.New(z, NDIterGlobalFlags.EXTERNAL_LOOP);
            Complex product = iter.ExecuteReducing<ComplexProdKernel, Complex>(default, Complex.One);
            Same(product, new Complex(double.NaN, double.NaN)).Should().BeTrue("the product is {0}", product);
        }

        /// <summary>
        ///     <c>np.geomspace</c> along the negative real axis has NumPy's zeros as imaginary parts, whose signs come from the sign of the
        ///     start, a quotient and a product.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another sample.</exception>
        [NDScoped]
        [TestMethod]
        public void Geomspace_AlongTheNegativeAxis_HasNumPysZeros()
        {
            using var scope = new AssertionScope();
            // NumPy 2.5.4: np.geomspace(complex(-1, zero), complex(-1000, zero), 4).
            foreach (var (zero, zeros) in new[] { (0.0, new[] { 0.0, 0.0, 0.0, 0.0 }), (-0.0, new[] { 0.0, -0.0, -0.0, 0.0 }) })
            {
                Complex[] samples = np.geomspace(new Complex(-1, zero), new Complex(-1000, zero), 4).ToArray<Complex>();
                samples.Select(s => s.Real).Should().Equal(-1.0, -10.0, -100.0, -1000.0);
                samples.Should().OnlyContain(s => s.Imaginary == 0.0);
                samples.Select(s => double.IsNegative(s.Imaginary)).Should().Equal(zeros.Select(double.IsNegative), "from an imaginary part of {0}", zero);
            }
        }
    }
}
