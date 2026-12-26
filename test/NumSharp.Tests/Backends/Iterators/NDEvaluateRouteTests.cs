using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.Intrinsics.X86;
using System.Threading;
using System.Threading.Tasks;
using AwesomeAssertions.Execution;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     An expression that no vector kernel holds whole is divided by how each of its nodes is best computed
    ///     (<c>NDExpr.Routes.cs</c>): in vectors, by the loop the engine has for the function, or one element after another. It
    ///     computes what its statements compute, to the byte, whichever way it goes.
    /// </summary>
    /// <remarks>What that saves is held by <c>OpenBugs.NDExpr.ScalarTrees.cs</c> and <c>OpenBugs.NDExpr.EngineKernels.cs</c>, NumPy's
    ///     values by the <c>evaluate.jsonl</c> corpus, which the oracle replays with every expression divided
    ///     (<c>FuzzCorpusTests.EvaluateWith</c>), the staging of the engine's loops by <see cref="Kernels.StagedLoopTests"/>.</remarks>
    [TestClass]
    public class NDEvaluateRouteTests
    {
        // ---------------------------------------------------------------------
        // The functions, as nodes and as statements
        // ---------------------------------------------------------------------

        /// <summary>The functions of one operand.</summary>
        private static readonly (string Name, Func<NDArray, NDArray> Statement, Func<NDExpr, NDExpr> Node)[] OfOne =
        {
            ("sqrt", x => np.sqrt(x), NDExpr.Sqrt), ("cbrt", x => np.cbrt(x), NDExpr.Cbrt), ("exp", x => np.exp(x), NDExpr.Exp), ("exp2", x => np.exp2(x), NDExpr.Exp2), ("expm1", x => np.expm1(x), NDExpr.Expm1),
            ("log", x => np.log(x), NDExpr.Log), ("log2", x => np.log2(x), NDExpr.Log2), ("log10", x => np.log10(x), NDExpr.Log10), ("log1p", x => np.log1p(x), NDExpr.Log1p),
            ("sin", x => np.sin(x), NDExpr.Sin), ("cos", x => np.cos(x), NDExpr.Cos), ("tan", x => np.tan(x), NDExpr.Tan), ("sinh", x => np.sinh(x), NDExpr.Sinh), ("cosh", x => np.cosh(x), NDExpr.Cosh), ("tanh", x => np.tanh(x), NDExpr.Tanh),
            ("arcsin", x => np.arcsin(x), NDExpr.ASin), ("arccos", x => np.arccos(x), NDExpr.ACos), ("arctan", x => np.arctan(x), NDExpr.ATan), ("arcsinh", x => np.arcsinh(x), NDExpr.Asinh), ("arccosh", x => np.arccosh(x), NDExpr.Acosh), ("arctanh", x => np.arctanh(x), NDExpr.Atanh),
            ("deg2rad", x => np.deg2rad(x), NDExpr.Deg2Rad), ("rad2deg", x => np.rad2deg(x), NDExpr.Rad2Deg), ("floor", x => np.floor(x), NDExpr.Floor), ("ceil", x => np.ceil(x), NDExpr.Ceil), ("trunc", x => np.trunc(x), NDExpr.Truncate), ("rint", x => np.rint(x), NDExpr.Rint),
            ("round(1)", x => np.round(x, 1), x => NDExpr.Round(x, 1)), ("round(-1)", x => np.round(x, -1), x => NDExpr.Round(x, -1)), ("abs", x => np.abs(x), NDExpr.Abs), ("fabs", x => np.fabs(x), NDExpr.Fabs), ("negative", x => np.negative(x), NDExpr.Negate),
            ("positive", x => np.positive(x), NDExpr.Positive), ("square", x => np.square(x), NDExpr.Square), ("reciprocal", x => np.reciprocal(x), NDExpr.Reciprocal), ("sign", x => np.sign(x), NDExpr.Sign), ("spacing", x => np.spacing(x), NDExpr.Spacing),
            ("conjugate", x => np.conjugate(x), NDExpr.Conjugate), ("invert", x => np.invert(x), NDExpr.BitwiseNot), ("bitwise_count", x => np.bitwise_count(x), NDExpr.BitwiseCount), ("real", x => np.real(x), NDExpr.Real), ("imag", x => np.imag(x), NDExpr.Imag), ("angle", x => np.angle(x), NDExpr.Angle),
            ("isnan", x => np.isnan(x), NDExpr.IsNaN), ("isinf", x => np.isinf(x), NDExpr.IsInf), ("isfinite", x => np.isfinite(x), NDExpr.IsFinite), ("isposinf", x => np.isposinf(x), NDExpr.IsPosInf), ("isneginf", x => np.isneginf(x), NDExpr.IsNegInf),
            ("signbit", x => np.signbit(x), NDExpr.SignBit), ("logical_not", x => np.logical_not(x), NDExpr.LogicalNot),
        };

        /// <summary>The functions of two operands.</summary>
        private static readonly (string Name, Func<NDArray, NDArray, NDArray> Statement, Func<NDExpr, NDExpr, NDExpr> Node)[] OfTwo =
        {
            ("add", (x, y) => np.add(x, y), NDExpr.Add), ("subtract", (x, y) => np.subtract(x, y), NDExpr.Subtract), ("multiply", (x, y) => np.multiply(x, y), NDExpr.Multiply), ("divide", (x, y) => np.divide(x, y), NDExpr.Divide),
            ("mod", (x, y) => np.mod(x, y), NDExpr.Mod), ("floor_divide", (x, y) => np.floor_divide(x, y), NDExpr.FloorDivide), ("fmod", (x, y) => np.fmod(x, y), NDExpr.Fmod), ("power", (x, y) => np.power(x, y), NDExpr.Power),
            ("arctan2", (x, y) => np.arctan2(x, y), NDExpr.ATan2), ("hypot", (x, y) => np.hypot(x, y), NDExpr.Hypot), ("heaviside", (x, y) => np.heaviside(x, y), NDExpr.Heaviside), ("copysign", (x, y) => np.copysign(x, y), NDExpr.CopySign),
            ("nextafter", (x, y) => np.nextafter(x, y), NDExpr.NextAfter), ("logaddexp", (x, y) => np.logaddexp(x, y), NDExpr.LogAddExp), ("logaddexp2", (x, y) => np.logaddexp2(x, y), NDExpr.LogAddExp2),
            ("maximum", (x, y) => np.maximum(x, y), NDExpr.Max), ("minimum", (x, y) => np.minimum(x, y), NDExpr.Min), ("fmax", (x, y) => np.fmax(x, y), NDExpr.FMax), ("fmin", (x, y) => np.fmin(x, y), NDExpr.FMin),
            ("gcd", (x, y) => np.gcd(x, y), NDExpr.Gcd), ("lcm", (x, y) => np.lcm(x, y), NDExpr.Lcm), ("left_shift", (x, y) => np.left_shift(x, y), NDExpr.LeftShift), ("right_shift", (x, y) => np.right_shift(x, y), NDExpr.RightShift),
            ("bitwise_and", (x, y) => np.bitwise_and(x, y), NDExpr.BitwiseAnd), ("bitwise_or", (x, y) => np.bitwise_or(x, y), NDExpr.BitwiseOr), ("bitwise_xor", (x, y) => np.bitwise_xor(x, y), NDExpr.BitwiseXor),
            ("greater", (x, y) => np.greater(x, y), NDExpr.Greater), ("less_equal", (x, y) => np.less_equal(x, y), NDExpr.LessEqual), ("equal", (x, y) => np.equal(x, y), NDExpr.Equal), ("not_equal", (x, y) => np.not_equal(x, y), NDExpr.NotEqual),
            ("logical_and", (x, y) => np.logical_and(x, y), NDExpr.LogicalAnd), ("logical_or", (x, y) => np.logical_or(x, y), NDExpr.LogicalOr), ("logical_xor", (x, y) => np.logical_xor(x, y), NDExpr.LogicalXor),
        };

        /// <summary>The dtypes NumPy has.</summary>
        private static readonly NPTypeCode[] Dtypes =
        {
            NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64,
            NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Complex, NPTypeCode.Char,
        };

        /// <summary>Values that show a wrong element, a wrong lane and a lost NaN, infinity or zero sign.</summary>
        /// <param name="dtype">The dtype.</param>
        /// <param name="rng">Where they come from.</param>
        /// <param name="dims">The shape.</param>
        /// <returns>A row-major array, one element in twelve of it special.</returns>
        private static NDArray Values(NPTypeCode dtype, System.Random rng, params long[] dims) => Values(dtype, rng, 12, dims);

        /// <summary><see cref="Values(NPTypeCode, System.Random, long[])"/> with another share of special values.</summary>
        /// <param name="dtype">The dtype.</param>
        /// <param name="rng">Where they come from.</param>
        /// <param name="oneIn">One element in how many is special.</param>
        /// <param name="dims">The shape.</param>
        /// <returns>A row-major array.</returns>
        private static NDArray Values(NPTypeCode dtype, System.Random rng, int oneIn, long[] dims)
        {
            double[] special = { double.NaN, -double.NaN, double.PositiveInfinity, double.NegativeInfinity, -0.0, 0, 1, 0.5, 2.5, 1e-300, 65504, 255, 32767, -2147483648 };
            bool real = dtype is NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Complex;
            bool unsigned = dtype is NPTypeCode.Byte or NPTypeCode.UInt16 or NPTypeCode.UInt32 or NPTypeCode.UInt64 or NPTypeCode.Char;
            var v = new double[dims.Aggregate(1L, (a, b) => a * b)];
            for (int i = 0; i < v.Length; i++)
                v[i] = dtype == NPTypeCode.Boolean ? rng.Next(2) : real ? rng.Next(oneIn) == 0 ? special[rng.Next(special.Length)] : rng.NextDouble() * 6 - 2 : rng.Next(unsigned ? 0 : -6, 60);
            if (dtype != NPTypeCode.Complex)
                return np.array(v).astype(dtype).reshape(dims);
            var z = new System.Numerics.Complex[v.Length];
            for (int i = 0; i < z.Length; i++)
                z[i] = new System.Numerics.Complex(v[i], v[v.Length - 1 - i]);
            return np.array(z).reshape(dims);
        }

        /// <summary>A result as one line: dtype, shape and bytes; NaNs with other bits count as equal, for np.spacing's depend on the
        ///     length of the loop.</summary>
        /// <param name="r">The array.</param>
        /// <returns>The line.</returns>
        private static string Text(NDArray r) => NDEvaluateSharedNodeTests.Text(r, anyNaN: true);

        /// <summary>Evaluates with kernels chosen another way than the plan would (<see cref="NDExpr.Kernels"/>), a single function too,
        ///     which the plan leaves to np.*.</summary>
        /// <typeparam name="T">What is asked.</typeparam>
        /// <param name="kernels">The way.</param>
        /// <param name="call">What to do meanwhile; it builds its tree itself, for a tree keeps its program.</param>
        /// <returns>The answer.</returns>
        internal static T With<T>(NDExprKernels kernels, Func<T> call)
        {
            (NDExpr.Kernels, NDExpr.DisableDirectOp) = (kernels, kernels != NDExprKernels.Planned);
            try { return call(); }
            finally { (NDExpr.Kernels, NDExpr.DisableDirectOp) = (NDExprKernels.Planned, false); }
        }

        /// <summary>
        ///     Whether this host has the instructions that the ways in these tests were written down for: AVX2, and no AVX-512. With that more
        ///     functions have vectors, and the kernels that read or write bools have none.
        /// </summary>
        internal static bool HasTheseWays => Avx2.IsSupported && !Avx512F.IsSupported;

        /// <summary>
        ///     How an expression is computed, a letter per part in the order they run: <c>E</c> a loop of the engine, <c>V</c> a vector
        ///     kernel, <c>s</c> a kernel that computes one element after another. <c>=</c> alone is an expression that is evaluated as
        ///     statements (<c>NDExpr.Statements.cs</c>).
        /// </summary>
        /// <param name="tree">The expression, over embedded arrays.</param>
        /// <returns>The letters; one for an expression in one piece.</returns>
        internal static string WaysOf(NDExpr tree)
        {
            if (tree.GetProgram(null).Kernel is not { } kernel)
                return "=";
            return kernel.Target is NDExprBlockLoop loop ? string.Concat(loop.Steps.ToArray().Select(step => step.IsEngine ? "E" : WayOf(step.Kernel))) : WayOf(kernel);

            static string WayOf(NDInnerLoopFunc kernel) => kernel.Target is DirectILKernelGenerator.FusedLoop { IsVector: true } ? "V" : "s";
        }

        // ---------------------------------------------------------------------
        // Which way a node goes
        // ---------------------------------------------------------------------

        /// <summary>
        ///     Every function has vectors or a loop of the engine over the dtypes NumPy has it for, but for those listed here, which
        ///     the engine computes one element after another itself.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the list is another.</exception>
        /// <remarks>A new function without a way of its own shows up here: it would slow down every expression it is written into.
        ///     The way of the function itself is asked, whatever an estimate says about dividing the expression.</remarks>
        [NDScoped]
        [TestMethod]
        public void EveryFunction_HasAWayOfItsOwn()
        {
            if (!HasTheseWays || !OperatingSystem.IsWindows())
                Assert.Inconclusive("which functions have vectors depends on the instructions and on the C library: the list is that of Windows with AVX2 and no AVX-512.");
            var rng = new System.Random(3);
            var alone = new Dictionary<NPTypeCode, List<string>>();
            var better = new Dictionary<NPTypeCode, List<string>>();
            foreach (var dtype in Dtypes)
            {
                NDArray x = Values(dtype, rng, 8), y = Values(dtype, rng, 8);
                (alone[dtype], better[dtype]) = (new List<string>(), new List<string>());
                void Ask(string name, Func<NDArray> statement, Func<NDExpr> node)
                {
                    try { statement(); }
                    catch (Exception) { return; }   // NumPy has no such loop either

                    (With(NDExprKernels.Divided, () => WaysOf(node())).Contains('s') ? alone : better)[dtype].Add(name);
                }

                foreach (var (name, statement, node) in OfOne)
                    Ask(name, () => statement(x), () => node(x));
                foreach (var (name, statement, node) in OfTwo)
                    Ask(name, () => statement(x, y), () => node(x, y));
            }

            // Before .NET 9 a host without the instruction rounds no vector.
            string[] rounded = DirectILKernelGenerator.RoundingVectorSimdAvailable(UnaryOp.Round, NPTypeCode.Double) ? Array.Empty<string>() : new[] { "trunc", "rint", "round(1)", "round(-1)" };
            string byIntegers = "fmod power nextafter", ofIntegers = "logaddexp logaddexp2 gcd lcm";
            using (new AssertionScope())
            {
                foreach (var (dtypes, expected) in new (NPTypeCode[], string)[]
                         {
                             (new[] { NPTypeCode.Boolean }, $"real imag {byIntegers.Replace("nextafter", "copysign nextafter")} left_shift right_shift"),
                             (new[] { NPTypeCode.SByte, NPTypeCode.Byte }, $"{byIntegers} gcd lcm left_shift right_shift"), (new[] { NPTypeCode.Int16, NPTypeCode.UInt16 }, $"{byIntegers} {ofIntegers} left_shift right_shift"),
                             (new[] { NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.UInt64 }, $"{byIntegers} {ofIntegers}"), (new[] { NPTypeCode.Int64 }, $"{byIntegers} {ofIntegers} right_shift"),
                             (new[] { NPTypeCode.Half }, "round(1) round(-1) isposinf isneginf signbit nextafter"),
                             (new[] { NPTypeCode.Single }, "cbrt arcsin arccos fmod arctan2 nextafter logaddexp logaddexp2"),
                             (new[] { NPTypeCode.Double }, "cbrt fmod nextafter logaddexp logaddexp2"),
                         })
                    foreach (var dtype in dtypes)
                        alone[dtype].Except(rounded).Should().BeEquivalentTo(expected.Split(' ').Except(rounded), "one element after another: {0}", dtype);

                better[NPTypeCode.Double].Should().Contain("exp exp2 expm1 log log2 log10 log1p sin cos arctan arcsin arccos tan sinh cosh arcsinh arccosh arctanh".Split(' '));

                // Neither has vectors, so for these two the exceptions are the functions with a loop of the engine.
                better[NPTypeCode.Complex].Should().BeEquivalentTo("isnan isinf isfinite real imag add subtract multiply greater less_equal equal not_equal".Split(' '), "complex128");
                better[NPTypeCode.Char].Except(rounded).Should().BeEquivalentTo(("sqrt cbrt exp exp2 expm1 log log2 log10 log1p sin cos tan sinh cosh tanh arcsin arccos arctan arcsinh arccosh arctanh deg2rad rad2deg rint fabs "
                    + "reciprocal sign spacing bitwise_count angle logical_not round(-1) divide mod floor_divide arctan2 hypot heaviside copysign greater less_equal equal not_equal logical_and logical_or logical_xor").Split(' ').Except(rounded), "char");
            }
        }

        [NDScoped]
        [TestMethod]
        public void DenseMathNodes_PreserveHostBitsAcrossTheTileTail()
        {
            var rng = new System.Random(4159);
            foreach (var (name, _, node) in OfOne)
            {
                Func<double, double> scalar = name switch
                {
                    "exp2" => x => System.Math.Pow(2, x),
                    "log2" => System.Math.Log2,
                    "log10" => System.Math.Log10,
                    "log1p" => NumSharp.Utilities.NDLog1pExpm1Math.Log1p,
                    "exp" => System.Math.Exp,
                    "expm1" => NumSharp.Utilities.NDLog1pExpm1Math.Expm1,
                    "log" => System.Math.Log,
                    "sin" => System.Math.Sin,
                    "cos" => System.Math.Cos,
                    "arctan" => System.Math.Atan,
                    "arcsin" => System.Math.Asin,
                    "arccos" => System.Math.Acos,
                    "tan" => System.Math.Tan,
                    "sinh" => System.Math.Sinh,
                    "cosh" => System.Math.Cosh,
                    "arcsinh" => System.Math.Asinh,
                    "arccosh" => System.Math.Acosh,
                    "arctanh" => System.Math.Atanh,
                    _ => null
                };
                if (scalar is null) continue;
                double[] input = Enumerable.Range(0, 8193)
                    .Select(_ => name switch
                    {
                        "arccosh" => 1 + 8 * rng.NextDouble(),
                        "log" or "log10" or "log2" or "log1p" => 1 + 100 * rng.NextDouble(),
                        "tan" or "sin" or "cos" or "arctan" or "exp" or "expm1" or "exp2" => 8 * (2 * rng.NextDouble() - 1),
                        _ => 2 * rng.NextDouble() - 1
                    }).ToArray();
                input[513] = -0.0;
                input[4087] = double.PositiveInfinity;
                var expected = input.Select(scalar).Select(BitConverter.DoubleToInt64Bits).ToArray();
                using var a = np.array(input);
                using var actual = With(NDExprKernels.Divided, () => np.evaluate(node(a)));
                Assert.AreEqual(NPTypeCode.Double, actual.typecode);
                CollectionAssert.AreEqual(expected, actual.ToArray<double>().Select(BitConverter.DoubleToInt64Bits).ToArray(), name);
            }
        }

        /// <summary>
        ///     Every function over every dtype, and over two dtypes, gives its statement's bytes by the way it goes, a third of the
        ///     values being NaNs of either sign, infinities, zeros of either sign and limits.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong value or dtype.</exception>
        [NDScoped]
        [TestMethod]
        public void EveryFunction_GivesItsStatementsValues()
        {
            var rng = new System.Random(12);
            var operands = Dtypes.ToDictionary(dtype => dtype, dtype => (First: Values(dtype, rng, 3, new long[] { 203 }), Second: Values(dtype, rng, 3, new long[] { 203 })));
            int compared = 0;
            using var scope = new AssertionScope();
            void Same(string what, Func<NDArray> statement, Func<NDExpr> node)
            {
                NDArray value;
                try { value = statement(); }
                catch (Exception) { return; }   // NumPy has no such loop

                compared++;
                Text(With(NDExprKernels.Divided, () => np.evaluate(node()))).Should().Be(Text(value), "{0}", what);
            }

            foreach (var (dtype, (x, y)) in operands)
            {
                foreach (var (name, statement, node) in OfOne)
                    Same($"{name}({dtype})", () => statement(x), () => node(x));
                foreach (var (name, statement, node) in OfTwo)
                {
                    Same($"{name}({dtype}, {dtype})", () => statement(x, y), () => node(x, y));
                    var other = Dtypes[rng.Next(Dtypes.Length)];
                    Same($"{name}({dtype}, {other})", () => statement(x, operands[other].Second), () => node(x, operands[other].Second));
                }
            }

            compared.Should().BeGreaterThan(1100);
        }

        /// <summary>A complement in the caller's own code, which the JIT inlines into the kernel.</summary>
        /// <param name="v">A number.</param>
        /// <returns>Its complement.</returns>
        private static int Complement(int v) => ~v;

        /// <summary>
        ///     The complement of a comparison, as a number, decides a branch, and a comparison of the same value one inside it: the kernel that
        ///     computes element by element gives the statements' values, however the complement and the test of it are written.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another value.</exception>
        /// <remarks>
        ///     Regression pin (fixed 2026-12-24): <c>where(~sign(p), where(p, p, 1), 0)</c> over uint32 was 1 for every <c>p</c>. The JIT of .NET 7
        ///     to 11 takes the complement of <c>p &gt; 0</c> for <c>p &lt;= 0</c> when a branch asks for it, and concludes <c>p == 0</c>
        ///     inside (dotnet/runtime#133557, <c>DirectILKernelGenerator.EmitHiddenInteger</c>). A random expression among 200,000 had the pattern. 6.6 million
        ///     conditions, made of a comparison, a complement in ten spellings and a second operation, over seven dtypes and on four
        ///     runtimes, have been compared since; before, 1.7 % of those over uint32 were wrong on .NET 10.
        /// </remarks>
        [NDScoped]
        [TestMethod]
        public void ComplementsOfComparisons_DecideBranches()
        {
            using var scope = new AssertionScope();
            foreach (var dtype in new[] { NPTypeCode.UInt32, NPTypeCode.Int32, NPTypeCode.Byte, NPTypeCode.SByte, NPTypeCode.Int64 })
            {
                NDArray p = np.array(new[] { 0, 1, 2, 45, 127 }).astype(dtype);
                NDExpr P = p;
                var numbers = new (string Name, NDExpr Node, NDArray Value)[]
                {
                    ("sign(p)", NDExpr.Sign(P), np.sign(p)), ("(p > 0) as int32", NDExpr.Cast(P > 0, NPTypeCode.Int32), (p > 0).astype(np.int32)), ("(p > 0) as uint32", NDExpr.Cast(P > 0, NPTypeCode.UInt32), (p > 0).astype(np.uint32)),
                    ("(p == 0) as int32", NDExpr.Cast(NDExpr.Equal(P, 0), NPTypeCode.Int32), np.equal(p, 0).astype(np.int32)),
                };
                var conditions = new (string Name, Func<NDExpr, NDExpr> Node, Func<NDArray, NDArray> Function)[]
                {
                    ("~x", x => NDExpr.BitwiseNot(x), x => np.invert(x)), ("~(x ^ 1)", x => NDExpr.BitwiseNot(NDExpr.BitwiseXor(x, 1)), x => np.invert(np.bitwise_xor(x, 1))),
                    ("~x != 0", x => NDExpr.NotEqual(NDExpr.BitwiseNot(x), 0), x => np.not_equal(np.invert(x), 0)), ("abs(~x)", x => NDExpr.Abs(NDExpr.BitwiseNot(x)), x => np.abs(np.invert(x))), ("~x + 1", x => NDExpr.BitwiseNot(x) + 1, x => np.invert(x) + 1),
                    // Other complements: .NET 11 makes one of -x - 1.
                    ("x ^ -1", x => NDExpr.BitwiseXor(x, -1), x => np.bitwise_xor(x, -1)), ("-x - 1", x => -x - 1, x => np.subtract(np.negative(x), 1)), ("-1 - x", x => -1 - x, x => np.subtract(-1, x)),
                    ("Complement(x)", x => NDExpr.Call(Complement, x), x => np.invert(x.astype(np.int32))),
                    // Other tests for zero.
                    ("0 == ~x", x => NDExpr.Equal(0, NDExpr.BitwiseNot(x)), x => np.equal(0, np.invert(x))), ("~x > 0", x => NDExpr.BitwiseNot(x) > 0, x => np.invert(x) > 0), ("~x >= 1", x => NDExpr.BitwiseNot(x) >= 1, x => np.invert(x) >= 1), ("~x < 1", x => NDExpr.BitwiseNot(x) < 1, x => np.invert(x) < 1),
                    ("not ~x", x => NDExpr.LogicalNot(NDExpr.BitwiseNot(x)), x => np.logical_not(np.invert(x))), ("bool(~x)", x => NDExpr.Cast(NDExpr.BitwiseNot(x), NPTypeCode.Boolean), x => np.invert(x).astype(np.@bool)), ("~x and p", x => NDExpr.LogicalAnd(NDExpr.BitwiseNot(x), P), x => np.logical_and(np.invert(x), p)),
                };
                // What NumPy has no loop for: -1 beside an unsigned number.
                NDArray TryValue(Func<NDArray> value)
                {
                    try { return value(); }
                    catch (Exception e) when (e is OverflowError or TypeError) { return null; }
                }
                int compared = 0;
                foreach (var number in numbers)
                    foreach (var condition in conditions)
                    {
                        if (TryValue(() => condition.Function(number.Value)) is not { } outer)
                            continue;
                        foreach (var (inner, node, value) in new (string, NDExpr, NDArray)[] { ("p", P, p), ("p > 0", P > 0, p > 0), ("p == 0", NDExpr.Equal(P, 0), np.equal(p, 0)) })
                        {
                            compared++;
                            Text(With(NDExprKernels.ByElement, () => np.evaluate(NDExpr.Where(condition.Node(number.Node), NDExpr.Where(node, P, 1), 0)))).Should().Be(
                                Text(np.where(outer, np.where(value, p, 1), 0)), "where({0} of x = {1}, where({2}, p, 1), 0) over {3}", condition.Name, number.Name, inner, dtype);
                            Text(With(NDExprKernels.ByElement, () => np.evaluate(NDExpr.Where(node, NDExpr.Where(condition.Node(number.Node), P, 1), 0)))).Should().Be(
                                Text(np.where(value, np.where(outer, p, 1), 0)), "where({2}, where({0} of x = {1}, p, 1), 0) over {3}", condition.Name, number.Name, inner, dtype);
                        }
                    }

                compared.Should().BeGreaterThan(150, "{0}", dtype);
            }
        }

        /// <summary>
        ///     What is divided and what is not: a store and a load per value, and a conversion in a loop of its own, have to be won back.
        ///     Conditions and truth values of other widths become bools before a vector kernel reads them.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another division.</exception>
        /// <remarks>Measured over 16,384 elements: the first takes 0.25 ns an element in one kernel and 0.32 in parts, the second, an
        ///     int16 image times a factor, 0.44 and 0.21.</remarks>
        [NDScoped]
        [TestMethod]
        public void WhatPays_IsDivided()
        {
            if (!HasTheseWays)
                Assert.Inconclusive("the parts are those of a host with AVX2 and no AVX-512.");
            var rng = new System.Random(4);
            NDArray V(NPTypeCode dtype) => Values(dtype, rng, 100);
            NDArray i1 = V(NPTypeCode.SByte), u1 = V(NPTypeCode.Byte), i2 = V(NPTypeCode.Int16), i4 = V(NPTypeCode.Int32), i8 = V(NPTypeCode.Int64), f4 = V(NPTypeCode.Single), f8 = V(NPTypeCode.Double), z = V(NPTypeCode.Complex), m = V(NPTypeCode.Decimal);
            using var scope = new AssertionScope();
            foreach (var (name, tree, ways) in new (string, NDExpr, string)[]
                     {
                         ("int8 * int64 + int64", (NDExpr)i1 * i8 + i8, "s"), ("int16 * float64 + float64", (NDExpr)i2 * f8 + f8, "EV"), ("int32 * float64 + float64, which one vector kernel holds", (NDExpr)i4 * f8 + f8, "V"),
                         ("(uint8 - 127.5) / 58", ((NDExpr)u1 - 127.5) / 58.0, "EV"), ("complex128 arithmetic over one array", (NDExpr)z * z + z, "s"), ("complex128 arithmetic over three", (NDExpr)z * V(NPTypeCode.Complex) + V(NPTypeCode.Complex), "EE"), ("decimals beside a sign", (NDExpr)m + NDExpr.Sign(m), "s"),
                         ("where(int32, float64, 0)", NDExpr.Where(i4, f8, 0), "EV"), ("where(float64, float64, 0)", NDExpr.Where(f8, f8, 0), "V"), ("where(int16 and float64, float32, 0)", NDExpr.Where(NDExpr.LogicalAnd(i2, f8), f4, 0), "EVV"),
                         ("where(complex128 != 0, float64, 0)", NDExpr.Where(NDExpr.NotEqual(z, 0), f8, 0), "EV"),
                         ("where(float32 > a complex64, float32, 0)", NDExpr.Where((NDExpr)f4 > new System.Numerics.Complex(0.1, 2), f4, 0), "sV"),
                     })
                WaysOf(tree).Should().Be(ways, "{0}", name);
        }

        /// <summary>
        ///     A float32 expression that one vector kernel holds stays in it, but for the functions that the engine computes in wider
        ///     registers than the kernels have: those are parts of their own, for inner loops long enough that this pays. Of the parts and
        ///     of the kernel for shorter ones each is compiled as itself, whatever else was compiled under the same signature.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another division.</exception>
        [NDScoped]
        [TestMethod]
        public void WiderRegisters_TakeTheFunctions()
        {
            var rng = new System.Random(9);
            NDArray x = Values(NPTypeCode.Single, rng, 5000), y = Values(NPTypeCode.Single, rng, 5000), wide = Values(NPTypeCode.Double, rng, 5000);
            bool leaves = DefaultEngine.HasWiderLoop(UnaryOp.Tanh, NPTypeCode.Single), vectors = DirectILKernelGenerator.NumPyFloatKernelSimdAvailable(UnaryOp.Tanh, NPTypeCode.Single);
            leaves.Should().Be(Avx512F.IsSupported && DirectILKernelGenerator.VectorBits == 256);
            if (!vectors)
                Assert.Inconclusive("without vectors the engine computes every function");
            using var scope = new AssertionScope();
            NDExpr inner = (NDExpr)x * y + 1;
            foreach (var (name, tree, parts) in new (string, NDExpr, string)[]
                     {
                         ("tanh(x * y + 1) * y", NDExpr.Tanh(inner) * y, leaves ? "VEV" : "V"), ("tanh(x) + y", NDExpr.Tanh(x) + y, leaves ? "EV" : "V"), ("tanh(x * y + 1)", NDExpr.Tanh(inner), leaves ? "VE" : "V"),
                         ("exp(tanh(x)) * tanh(x), more than one kernel holds either way", NDExpr.Exp(NDExpr.Tanh(x)) * NDExpr.Tanh(x), leaves ? "EEV" : "VV"), ("sqrt(x * y + 1) * y, which has an instruction", NDExpr.Sqrt(inner) * y, "V"),
                         ("where(x > 0, tanh(x), y)", NDExpr.Where((NDExpr)x > 0, NDExpr.Tanh(x), y), leaves ? "EV" : "V"),
                     })
                WaysOf(tree).Should().Be(parts, "{0}", name);

            if (!leaves)
                return;
            var loop = (NDExprBlockLoop)(NDExpr.Tanh(inner) * y).GetProgram(null).Kernel.Target;
            loop.Fewest.Should().Be(DefaultEngine.DenseMinimum, "a tanh pays wherever the engine has the wide loop");
            ((NDExprBlockLoop)(NDExpr.Log(x) + y).GetProgram(null).Kernel.Target).Fewest.Should().BeInRange(1000, 2048, "a logarithm saves less");

            // The kernel for short loops under the signature of the expression, and the parts of a large one that hold a function: neither may
            // be taken for the expression itself, whichever is compiled first.
            Text(np.evaluate(NDExpr.Tanh((NDExpr)x[":40"] * y[":40"] + 1) * y[":40"])).Should().Be(Text(np.multiply(np.tanh(np.add(np.multiply(x[":40"], y[":40"]), 1)), y[":40"])));
            WaysOf(NDExpr.Tanh(inner) * y).Should().Be("VEV", "after its kernel for short loops was compiled");
            NDExpr large = x;
            for (int i = 0; i < 6; i++)
                large = NDExpr.Tanh(large * y + 1) * y + large;
            WaysOf(large).Count(way => way == 'E').Should().Be(6);
            WaysOf(large).Should().NotContain("s");

            // Everything beside such a loop gets slower, so an exponential among sixty operations stays with them, alone and in a call of
            // several expressions, where all of them count.
            NDExpr chain = x;
            for (int i = 0; i < 30; i++)
                chain = chain * y + 1;
            WaysOf(NDExpr.Exp(chain)).Should().NotContain("E").And.Contain("V");
            WaysOf(NDExpr.Exp(inner)).Should().Be("VE");
            WaysOf(new TupleNode(new[] { NDExpr.Exp(inner), chain })).Should().NotContain("E", "the chain is evaluated beside it");
            WaysOf(new TupleNode(new[] { NDExpr.Exp(inner), inner * 2 })).Should().Contain("E");
            long before = NDExprCosts.ClockLoss;
            before.Should().BeInRange(50, 200, "an operation beside a wide loop takes a quarter longer, and five times the estimate");
        }

        /// <summary>
        ///     Expressions around every function that has a wider loop, over lengths on both sides of what is worth it, dense, stepped and
        ///     reversed: the bytes do not say whether the function was computed in the kernel or by the engine.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another byte.</exception>
        [NDScoped]
        [TestMethod, DoNotParallelize]
        public void WiderRegisters_DoNotShow()
        {
            var rng = new System.Random(12);
            NDArray x = Values(NPTypeCode.Single, rng, 9000), y = Values(NPTypeCode.Single, rng, 9000);
            var functions = new (string Name, Func<NDExpr, NDExpr> Tree, Func<NDArray, NDArray> Run)[]
            {
                ("tanh", a => NDExpr.Tanh(a), a => np.tanh(a)), ("exp", a => NDExpr.Exp(a), a => np.exp(a)), ("exp2", a => NDExpr.Exp2(a), a => np.exp2(a)), ("log", a => NDExpr.Log(a), a => np.log(a)),
                ("sin", a => NDExpr.Sin(a), a => np.sin(a)), ("cos", a => NDExpr.Cos(a), a => np.cos(a)),
            };
            int loss = NDExprCosts.ClockLoss;
            using var scope = new AssertionScope();
            try
            {
                foreach (int most in new[] { 0, loss, int.MaxValue })
                {
                    NDExprCosts.ClockLoss = most;
                    NDExprProgramCache.Clear();
                    DirectILKernelGenerator._fusedLoopCache.Clear();
                    foreach (var (name, tree, run) in functions)
                        foreach (string slice in new[] { ":1", ":7", ":300", ":511", ":513", ":1500", ":4097", ":", "::2", "::-1", "5::3" })
                        {
                            NDArray a = x[slice], b = y[slice];
                            Text(np.evaluate(tree((NDExpr)a * b + 1) * b)).Should().Be(Text(np.multiply(run(np.add(np.multiply(a, b), 1)), b)), "{0} of [{1}] at a loss of {2}", name, slice, most);
                            var (first, second) = np.evaluate((tree(a) + b, (NDExpr)a * tree(a)));
                            Text(first).Should().Be(Text(np.add(run(a), b)), "{0} of [{1}] at a loss of {2}, the first of two", name, slice, most);
                            Text(second).Should().Be(Text(np.multiply(a, run(a))), "{0} of [{1}] at a loss of {2}, the second of two", name, slice, most);
                        }
                }
            }
            finally
            {
                NDExprCosts.ClockLoss = loss;
                NDExprProgramCache.Clear();
                DirectILKernelGenerator._fusedLoopCache.Clear();
            }
        }

        // ---------------------------------------------------------------------
        // Values: random expressions
        // ---------------------------------------------------------------------

        /// <summary>An array of a shape, in one of nine layouts, or one that is broadcast to it.</summary>
        /// <param name="dtype">Its dtype.</param>
        /// <param name="dims">The shape of the expression.</param>
        /// <param name="rng">Where the choice and the values come from.</param>
        /// <returns>The array and the name of its layout.</returns>
        private static (NDArray Array, string Layout) Laid(NPTypeCode dtype, long[] dims, System.Random rng)
        {
            int last = dims.Length - 1;
            long[] With(int axis, Func<long, long> length) => dims.Select((d, k) => k == axis ? length(d) : d).ToArray();
            string Along(string slice) => string.Join(",", dims.Select((_, k) => k == last ? slice : ":"));
            return rng.Next(9) switch
            {
                0 => (Values(dtype, rng, With(last, d => 2 * d))[Along("::2")], "stepped"),
                1 => (Values(dtype, rng, dims)[Along("::-1")], "reversed"),
                2 => (Values(dtype, rng, dims).copy('F'), "F"),
                3 when last > 0 => (np.broadcast_to(Values(dtype, rng, With(0, _ => 1)), new Shape(dims)), "repeated"),
                4 when last > 0 => (Values(dtype, rng, dims[1..]), "a row"),
                5 => (Values(dtype, rng, With(last, _ => 1)), "a column"),
                6 => (Values(dtype, rng, With(last, d => d + 3))[Along("1:-2")], "a window"),
                7 => (Values(dtype, rng, 1).reshape(new long[0]), "a number"),
                _ => (Values(dtype, rng, dims), "C"),
            };
        }

        /// <summary>
        ///     Random expressions over random dtypes, layouts, broadcasts, 0-d arrays and literals give their statements' bytes,
        ///     divided as the plan decides and wherever it is possible: as a new array, in <c>out=</c>, under a mask and under a
        ///     reduction.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for an expression that computes anything
        ///     else.</exception>
        /// <remarks>What a statement refuses is left out. 60,000 more of them were compared when the ways were written, with AVX2,
        ///     without it and without any vectors.</remarks>
        [NDScoped]
        [TestMethod]
        public void RandomExpressions_GiveTheirStatementsValues()
        {
            int compared = 0, divided = 0;
            using var scope = new AssertionScope();
            // Fewer trees split when vector routes are absent. Keep the original
            // seeds and exercise enough extra trees to cover the same minimum
            // number of divided evaluations on scalar-only machines.
            for (int seed = 0; seed < 400; seed++)
                foreach (var kernels in new[] { NDExprKernels.Planned, NDExprKernels.Divided })
                {
                    var rng = new System.Random(20261223 + seed);
                    long[] dims = rng.Next(5) switch
                    {
                        0 => new long[] { rng.Next(1, 12) }, 1 => new long[] { rng.Next(12, 200) }, 2 => new long[] { rng.Next(500, 5000) }, 3 => new long[] { rng.Next(1, 40), rng.Next(1, 90) },
                        _ => new long[] { 2, rng.Next(1, 6), rng.Next(1, 40) },
                    };
                    var dtypes = Enumerable.Range(0, rng.Next(1, 4)).Select(_ => Dtypes[rng.Next(Dtypes.Length)]).ToArray();
                    var leaves = new List<(NDExpr Tree, NDArray Value, string Text)>();
                    for (int k = rng.Next(1, 5); k > 0; k--)
                    {
                        var dtype = dtypes[rng.Next(dtypes.Length)];
                        var (array, layout) = Laid(dtype, dims, rng);
                        leaves.Add((array, array, $"{dtype}[{layout}]"));
                    }

                    (NDExpr Tree, NDArray Value, string Text) Grow(int depth)
                    {
                        if (depth == 0 || rng.Next(7) == 0)
                            return leaves[rng.Next(leaves.Count)];
                        var a = Grow(depth - 1);
                        switch (rng.Next(10))
                        {
                            case < 3:
                                var f = OfOne[rng.Next(OfOne.Length)];
                                return (f.Node(a.Tree), f.Statement(a.Value), $"{f.Name}({a.Text})");
                            case 3:
                                var g = OfTwo[rng.Next(OfTwo.Length)];
                                int i = rng.Next(1, 4);
                                return rng.Next(3) switch
                                {
                                    0 => (g.Node(a.Tree, i), g.Statement(a.Value, i), $"{g.Name}({a.Text}, {i})"),
                                    1 => (g.Node(a.Tree, i + 0.5), g.Statement(a.Value, i + 0.5), $"{g.Name}({a.Text}, {i}.5)"),
                                    _ => (g.Node(i, a.Tree), g.Statement(i, a.Value), $"{g.Name}({i}, {a.Text})"),
                                };
                            case < 7:
                                var h = OfTwo[rng.Next(OfTwo.Length)];
                                var b = Grow(depth - 1);
                                return (h.Node(a.Tree, b.Tree), h.Statement(a.Value, b.Value), $"{h.Name}({a.Text}, {b.Text})");
                            case 7:
                                var (x, y) = (Grow(depth - 1), Grow(depth - 1));
                                return (NDExpr.Where(a.Tree, x.Tree, y.Tree), np.where(a.Value, x.Value, y.Value), $"where({a.Text}, {x.Text}, {y.Text})");
                            case 8:
                                var bound = Grow(depth - 1);
                                return rng.Next(3) switch
                                {
                                    0 => (NDExpr.Clip(a.Tree, -300, 40), np.clip(a.Value, -300, 40), $"clip({a.Text}, -300, 40)"),
                                    1 => (NDExpr.Clip(a.Tree, bound.Tree, 40.0), np.clip(a.Value, bound.Value, 40.0), $"clip({a.Text}, {bound.Text}, 40.0)"),
                                    _ => (NDExpr.Clip(a.Tree, -300, bound.Tree), np.clip(a.Value, -300, bound.Value), $"clip({a.Text}, -300, {bound.Text})"),
                                };
                            default:
                                var to = Dtypes[rng.Next(Dtypes.Length)];
                                return (NDExpr.Cast(a.Tree, to), a.Value.astype(to), $"cast({a.Text}, {to})");
                        }
                    }

                    (NDExpr Tree, NDArray Value, string Text) node;
                    try { node = Grow(rng.Next(1, 5)); }
                    catch (Exception) { continue; }

                    string what = $"seed {seed}, {kernels}, ({string.Join(",", dims)}): {node.Text}";
                    With(kernels, () =>
                    {
                        compared++;
                        divided += WaysOf(node.Tree).Length > 1 ? 1 : 0;
                        Text(np.evaluate(node.Tree)).Should().Be(Text(node.Value), "{0}", what);
                        var shape = node.Value.shape;
                        if (shape.Length == 0)
                            return 0;
                        switch (rng.Next(5))
                        {
                            case 0:
                                var steps = np.zeros(new Shape(shape.Select((d, k) => k == shape.Length - 1 ? 2L * d : d).ToArray()), node.Value.typecode)[string.Join(",", shape.Select((_, k) => k == shape.Length - 1 ? "::2" : ":"))];
                                np.evaluate(node.Tree, @out: steps);
                                Text(steps).Should().Be(Text(node.Value), "out= with steps, {0}", what);
                                break;
                            case 1 when !node.Text.StartsWith("fm", StringComparison.Ordinal):   // which zero a masked fmax picks is its runs' affair
                                var mask = (np.arange(node.Value.size) % 3 != 0).reshape(shape);
                                var (masked, expected) = (np.zeros(new Shape(shape), node.Value.typecode), np.zeros(new Shape(shape), node.Value.typecode));
                                np.evaluate(node.Tree, @out: masked, where: mask);
                                np.copyto(expected, node.Value, where: mask);
                                Text(masked).Should().Be(Text(expected), "where=, {0}", what);
                                break;
                            case 2 when node.Value.typecode != NPTypeCode.Char:
                                Text(np.evaluate(NDExpr.Sum(node.Tree))).Should().Be(Text(np.sum(node.Value)), "their sum, {0}", what);
                                break;
                            case 3 when node.Value.typecode != NPTypeCode.Char:
                                Text(np.evaluate(NDExpr.Sum(node.Tree, axis: -1))).Should().Be(Text(np.sum(node.Value, axis: -1)), "the sums of its rows, {0}", what);
                                break;
                            case 4:
                                Text(np.evaluate(NDExpr.Max(node.Tree, axis: (NDAxis?)null))).Should().Be(Text(np.amax(node.Value)), "their maximum, {0}", what);
                                break;
                        }

                        return 0;
                    });
                }

            // The comparison means something only when enough of them were made and divided.
            compared.Should().BeGreaterThan(380);
            divided.Should().BeGreaterThan(180);
        }

        // ---------------------------------------------------------------------
        // Values: every loop, at every length that changes how it runs
        // ---------------------------------------------------------------------

        /// <summary>An expression for each kind of loop the engine lends: its name, the node and the statements, over
        ///     <paramref name="n"/> elements of a layout.</summary>
        /// <param name="n">The number of elements.</param>
        /// <param name="step">The step of the operands in memory, negative to go backwards.</param>
        /// <returns>The expressions.</returns>
        private static IEnumerable<(string Name, Func<NDExpr> Tree, Func<NDArray> Statements)> OnePerLoop(int n, int step)
        {
            var rng = new System.Random(n * 31 + step);
            NDArray V(NPTypeCode dtype)
            {
                int length = System.Math.Abs(step) * n;
                return Values(dtype, rng, length)[step > 0 ? $"::{step}" : $"::{step}"];
            }

            NDArray f8 = V(NPTypeCode.Double), g8 = V(NPTypeCode.Double), f4 = V(NPTypeCode.Single), g4 = V(NPTypeCode.Single), f2 = V(NPTypeCode.Half), g2 = V(NPTypeCode.Half);
            NDArray i4 = V(NPTypeCode.Int32), j4 = V(NPTypeCode.Int32), i2 = V(NPTypeCode.Int16), j2 = V(NPTypeCode.Int16), u1 = V(NPTypeCode.Byte), v1 = V(NPTypeCode.Byte), z = V(NPTypeCode.Complex), w = V(NPTypeCode.Complex), b = V(NPTypeCode.Boolean);
            yield return ("a sign", () => NDExpr.Sign(f4) + g4, () => np.add(np.sign(f4), g4));
            yield return ("a logarithm", () => NDExpr.Log2(f4) + g4, () => np.add(np.log2(f4), g4));
            // Functions with a vector body, which a processor's wider registers take out of the kernel (DefaultEngine.HasWiderLoop).
            yield return ("a float32 tanh", () => NDExpr.Tanh((NDExpr)f4 * g4) + g4, () => np.add(np.tanh(np.multiply(f4, g4)), g4));
            yield return ("a float32 exponential", () => 1 / (1 + NDExpr.Exp(-(NDExpr)f4)), () => np.divide(1, np.add(1, np.exp(np.negative(f4)))));
            yield return ("a float32 power of two", () => NDExpr.Exp2(f4) - g4, () => np.subtract(np.exp2(f4), g4));
            yield return ("a float32 logarithm", () => NDExpr.Log(NDExpr.Abs(f4)) * g4, () => np.multiply(np.log(np.abs(f4)), g4));
            yield return ("a float32 sine and cosine", () => NDExpr.Sin(f4) * NDExpr.Cos(g4) + NDExpr.Sin(g4), () => np.add(np.multiply(np.sin(f4), np.cos(g4)), np.sin(g4)));
            yield return ("a table of small integers", () => NDExpr.Exp(u1) + f2, () => np.add(np.exp(u1), f2));
            yield return ("a table of a range of integers", () => NDExpr.Sin(i4) + f8, () => np.add(np.sin(i4), f8));
            yield return ("a table of float16", () => NDExpr.Exp(f2) + g2, () => np.add(np.exp(f2), g2));
            yield return ("a hypotenuse", () => NDExpr.Hypot(f8, g8) + f8, () => np.add(np.hypot(f8, g8), f8));
            yield return ("an angle of integers", () => NDExpr.ATan2(i2, j2) + f4, () => np.add(np.arctan2(i2, j2), f4));
            yield return ("float16 by float32", () => NDExpr.Mod(f2, g2) + g2, () => np.add(np.mod(f2, g2), g2));
            yield return ("a float16 maximum", () => NDExpr.Max(f2, g2) - g2, () => np.subtract(np.maximum(f2, g2), g2));
            yield return ("a float16 clip", () => NDExpr.Clip(f2, -1.0, g2) + g2, () => np.add(np.clip(f2, -1.0, g2), g2));
            yield return ("a selection across widths", () => NDExpr.Where((NDExpr)i4 > 2.5, f4, 0), () => np.where(np.greater(i4, 2.5), f4, 0));
            yield return ("a selection of 2 bytes", () => NDExpr.Where((NDExpr)f2 > g2, f2, 0), () => np.where(np.greater(f2, g2), f2, 0));
            yield return ("a selection of 16 bytes", () => NDExpr.Where(b, z, w), () => np.where(b, z, w));
            yield return ("the imaginary parts of one", () => NDExpr.Imag(NDExpr.Where(b, w, z)) + f8, () => np.add(np.imag(np.where(b, w, z)), f8));
            yield return ("a conversion", () => NDExpr.Cast((NDExpr)f8 * 100, NPTypeCode.Int32) + j4, () => np.add(np.multiply(f8, 100).astype(np.int32), j4));
            yield return ("integers rounded to tens", () => NDExpr.Round(i4, -1) + j4, () => np.add(np.round(i4, -1), j4));
            yield return ("a real part", () => NDExpr.Real(z) + f8, () => np.add(np.real(z), f8));
            yield return ("bits counted", () => NDExpr.BitwiseCount(u1) + v1, () => np.add(np.bitwise_count(u1), v1));
            yield return ("a reciprocal", () => NDExpr.Reciprocal(i4) + j4, () => np.add(np.reciprocal(i4), j4));
        }

        /// <summary>
        ///     Every length from 1 to 70, and those next to where a loop looks for a table, a vector route begins or a block ends, over
        ///     contiguous, stepped and reversed operands: each loop of the engine gives the statements' bytes and leaves the elements
        ///     beside the result alone.
        /// </summary>
        /// <param name="step">The operands' step in memory.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong element or a touched
        ///     neighbour.</exception>
        [NDScoped]
        [TestMethod]
        [DataRow(1), DataRow(2), DataRow(-1)]
        public void EveryLength_AroundTheLoopsLimits(int step)
        {
            using var scope = new AssertionScope();
            foreach (int n in Enumerable.Range(1, 70).Concat(new[] { 127, 128, 129, 511, 512, 513, 1023, 1025, 2047, 2048, 2049, 4097 }))
                foreach (var (name, tree, statements) in OnePerLoop(n, step))
                {
                    var expected = statements();
                    foreach (var kernels in new[] { NDExprKernels.Planned, NDExprKernels.Divided })
                    {
                        var around = np.full(new Shape(n + 40), 77, expected.typecode);
                        With(kernels, () => np.evaluate(tree(), @out: around[$"20:{n + 20}"]));
                        Text(around[$"20:{n + 20}"]).Should().Be(Text(expected), "{0}, {1} elements, step {2}, {3}", name, n, step, kernels);
                        (np.all(around[":20"] == 77) && np.all(around[$"{n + 20}:"] == 77)).Should().BeTrue("{0}, {1} elements, step {2}, {3}: the neighbours", name, n, step, kernels);
                    }
                }
        }

        /// <summary>
        ///     Rows too short for blocks are computed one element after another, where that is faster, by a kernel compiled for them; the
        ///     long rows of the same expression by its parts.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong value, or a limit out of the range
        ///     that was measured.</exception>
        /// <remarks>Entering the blocks costs some 25 ns for two parts, which is a sign of 8 elements.</remarks>
        [NDScoped]
        [TestMethod]
        public void ShortRows_TakeTheElementKernel()
        {
            var rng = new System.Random(8);
            NDArray x = Values(NPTypeCode.Single, rng, 300, 200), y = Values(NPTypeCode.Single, rng, 300, 200);
            NDExpr Tree(NDArray a, NDArray b) => NDExpr.Sign(a) * b + NDExpr.Heaviside(a, b);
            NDArray Value(NDArray a, NDArray b) => np.add(np.multiply(np.sign(a), b), np.heaviside(a, b));
            using (new AssertionScope())
            {
                foreach (int width in new[] { 1, 2, 3, 7, 8, 9, 31, 63, 64, 65, 200 })
                    Text(np.evaluate(Tree(x[$":, :{width}"], y[$":, :{width}"]))).Should().Be(Text(Value(x[$":, :{width}"], y[$":, :{width}"])), "rows of {0}", width);
                if (HasTheseWays)
                {
                    var program = Tree(x, y).GetProgram(null).Kernel.Target;
                    program.Should().BeOfType<NDExprBlockLoop>().Which.Fewest.Should().BeInRange(8, 64);
                    var forced = With(NDExprKernels.Divided, () => Tree(x, y).GetProgram(null).Kernel.Target);
                    forced.Should().BeOfType<NDExprBlockLoop>().Which.Fewest.Should().Be(1);
                }
            }
        }

        /// <summary>
        ///     Every function of a bool, and of two, beside float16 numbers: truth values are masks of 16-bit lanes in their vector
        ///     kernel, a dtype no vector type has.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong value.</exception>
        /// <remarks>An operation between two such masks was emitted for vectors of <see cref="Half"/>, which took the process down.</remarks>
        [NDScoped]
        [TestMethod]
        public void EveryFunctionOfBools_BesideFloat16()
        {
            var rng = new System.Random(11);
            NDArray x = Values(NPTypeCode.Half, rng, 131), a = Values(NPTypeCode.Boolean, rng, 131), b = Values(NPTypeCode.Boolean, rng, 131), yes = NDArray.Scalar(true);
            using var scope = new AssertionScope();
            void Beside(string name, Func<NDArray> statement, Func<NDExpr> node)
            {
                NDArray value;
                try { value = statement(); }
                catch (Exception) { return; }   // NumPy refuses a bool there

                if (value.typecode is not (NPTypeCode.Boolean or NPTypeCode.Half))
                    return;
                foreach (var kernels in new[] { NDExprKernels.Planned, NDExprKernels.Divided })
                {
                    Text(With(kernels, () => np.evaluate(x * node() + x))).Should().Be(Text(np.add(np.multiply(x, value), x)), "x * {0} + x, {1}", name, kernels);
                    Text(With(kernels, () => np.evaluate(x - node()))).Should().Be(Text(np.subtract(x, value)), "x - {0}, {1}", name, kernels);
                }
            }

            foreach (var (name, statement, node) in OfOne)
                Beside($"{name}(bools)", () => statement(a), () => node(a));
            foreach (var (name, statement, node) in OfTwo)
            {
                Beside($"{name}(bools, bools)", () => statement(a, b), () => node(a, b));
                Beside($"{name}(bools, True)", () => statement(a, yes), () => node(a, yes));
            }

            Beside("where(bools, bools, bools)", () => np.where(a, b, a), () => NDExpr.Where(a, b, a));
            Beside("clip(bools, bools, True)", () => np.clip(a, b, yes), () => NDExpr.Clip(a, b, yes));
        }

        /// <summary>
        ///     <c>out=</c> may be an operand of the expression, or overlap one: an engine loop that writes the result reads the operand
        ///     as it was.
        /// </summary>
        /// <param name="step">The operands' step in memory.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for an element computed from another
        ///     result.</exception>
        [NDScoped]
        [TestMethod]
        [DataRow(1), DataRow(2), DataRow(-1)]
        public void AnOutputThatIsAnOperand(int step)
        {
            using var scope = new AssertionScope();
            foreach (int n in new[] { 5, 40, 600, 5000 })
                foreach (var (name, dtype, tree, statement) in new (string, NPTypeCode, Func<NDArray, NDArray, NDExpr>, Func<NDArray, NDArray, NDArray>)[]
                         {
                             ("exp of float16", NPTypeCode.Half, (x, _) => NDExpr.Exp(x), (x, _) => np.exp(x)), ("sign of float64", NPTypeCode.Double, (x, _) => NDExpr.Sign(x), (x, _) => np.sign(x)),
                             ("log2 of float32", NPTypeCode.Single, (x, _) => NDExpr.Log2(x), (x, _) => np.log2(x)), ("hypot", NPTypeCode.Double, (x, y) => NDExpr.Hypot(y, x), (x, y) => np.hypot(y, x)),
                             ("arctan2", NPTypeCode.Double, (x, y) => NDExpr.ATan2(x, y), (x, y) => np.arctan2(x, y)), ("mod of float16", NPTypeCode.Half, (x, y) => NDExpr.Mod(x, y), (x, y) => np.mod(x, y)),
                             ("where of complex128", NPTypeCode.Complex, (x, y) => NDExpr.Where(NDExpr.IsFinite(x), y, x), (x, y) => np.where(np.isfinite(x), y, x)),
                             ("clip of float16", NPTypeCode.Half, (x, y) => NDExpr.Clip(x, y, 2.0), (x, y) => np.clip(x, y, 2.0)), ("round to tens", NPTypeCode.Int32, (x, _) => NDExpr.Round(x, -1), (x, _) => np.round(x, -1)),
                             ("reciprocal of int32", NPTypeCode.Int32, (x, y) => NDExpr.Reciprocal(x) + y, (x, y) => np.add(np.reciprocal(x), y)), ("there and back", NPTypeCode.Double, (x, _) => NDExpr.Cast(NDExpr.Cast(x, np.float32), np.float64), (x, _) => x.astype(np.float32).astype(np.float64)),
                         })
                    foreach (var kernels in new[] { NDExprKernels.Planned, NDExprKernels.Divided })
                        foreach (int shift in new[] { 0, 1, -1 })
                        {
                            // One array holds the operand and, `shift` elements on, the output.
                            var rng = new System.Random(n + shift);
                            NDArray memory = Values(dtype, rng, 2 * n + 2), y = Values(dtype, rng, n);
                            string At(int first) => step == 2 ? $"{first}:{first + 2 * n}:2" : step == 1 ? $"{first}:{first + n}" : $"{first + n - 1}:{(first == 0 ? "" : first - 1)}:-1";
                            NDArray x = memory[At(1)], into = memory[At(1 + shift)];
                            var expected = statement(x.copy(), y);
                            With(kernels, () => np.evaluate(tree(x, y), @out: into));
                            Text(into).Should().Be(Text(expected), "{0}, {1} elements, step {2}, the output {3} on, {4}", name, n, step, shift, kernels);
                        }
        }

        // ---------------------------------------------------------------------
        // Numbers among a loop's operands
        // ---------------------------------------------------------------------

        /// <summary>
        ///     A loop of the engine reads a literal, a 0-d array or a formula of these like an operand that repeats, on either side,
        ///     and another number in the same place needs no other kernel.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong value or a second kernel.</exception>
        [NDScoped]
        [TestMethod]
        [DoNotParallelize] // reads the process-wide NDExpr program cache, which another test may clear when it fills
        public void NumbersAmongTheOperands()
        {
            var rng = new System.Random(9);
            NDArray f8 = Values(NPTypeCode.Double, rng, 700), f4 = Values(NPTypeCode.Single, rng, 700), f2 = Values(NPTypeCode.Half, rng, 700), i4 = Values(NPTypeCode.Int32, rng, 700), z = Values(NPTypeCode.Complex, rng, 700), b = Values(NPTypeCode.Boolean, rng, 700);
            NDArray k8 = NDArray.Scalar(1.75), k4 = NDArray.Scalar(1.75f), k2 = NDArray.Scalar((Half)1.75f), kz = NDArray.Scalar(new System.Numerics.Complex(1, -2));
            using var scope = new AssertionScope();
            foreach (var (name, tree, statements) in new (string, Func<double, NDExpr>, Func<double, NDArray>)[]
                     {
                         ("hypot(x, c)", c => NDExpr.Hypot(f8, c) + f8, c => np.add(np.hypot(f8, c), f8)), ("hypot(c, x)", c => NDExpr.Hypot(c, f8) + f8, c => np.add(np.hypot(c, f8), f8)),
                         ("heaviside(x, k)", _ => NDExpr.Heaviside(f4, k4) + f4, _ => np.add(np.heaviside(f4, k4), f4)), ("heaviside(k, x)", _ => NDExpr.Heaviside(k4, f4) + f4, _ => np.add(np.heaviside(k4, f4), f4)),
                         ("hypot(x, k * c + 1)", c => NDExpr.Hypot(f8, (NDExpr)k8 * c + 1) + f8, c => np.add(np.hypot(f8, np.add(np.multiply(k8, c), 1)), f8)), ("arctan2(x, c)", c => NDExpr.ATan2(f8, c) + f8, c => np.add(np.arctan2(f8, c), f8)),
                         ("where(h > c, k, h)", c => NDExpr.Where((NDExpr)f2 > c, k2, f2), c => np.where(np.greater(f2, c), k2, f2)), ("where(h > c, h, k)", c => NDExpr.Where((NDExpr)f2 > c, f2, k2), c => np.where(np.greater(f2, c), f2, k2)),
                         ("where(h > c, k, k + 1)", c => NDExpr.Where((NDExpr)f2 > c, k2, (NDExpr)k2 + 1), c => np.where(np.greater(f2, c), k2, np.add(k2, 1))), ("where(b, z, k)", _ => NDExpr.Where(b, z, kz), _ => np.where(b, z, kz)),
                         ("where(b, k * c, z)", c => NDExpr.Where(b, (NDExpr)kz * c, z), c => np.where(b, np.multiply(kz, c), z)), ("clip(h, c, k)", c => NDExpr.Clip(f2, -c, k2) + f2, c => np.add(np.clip(f2, -c, k2), f2)),
                         ("maximum(h, c)", c => NDExpr.Max(f2, c) + f2, c => np.add(np.maximum(f2, c), f2)), ("mod(c, h)", c => NDExpr.Mod(c, f2) + f2, c => np.add(np.mod(c, f2), f2)), ("power(h, c)", c => NDExpr.Power(f2, c) + f2, c => np.add(np.power(f2, c), f2)),
                         ("where(i > c, i, 0)", c => NDExpr.Where((NDExpr)i4 > c, i4, 0), c => np.where(np.greater(i4, c), i4, 0)), ("where(k > i, f, c)", c => NDExpr.Where((NDExpr)k8 > i4, f4, c), c => np.where(np.greater(k8, i4), f4, c)),
                         ("cast(x * c)", c => NDExpr.Cast((NDExpr)f8 * c, NPTypeCode.Int16) + i4, c => np.add(np.multiply(f8, c).astype(np.int16), i4)),
                     })
            {
                NDInnerLoopFunc first = null;
                foreach (double c in new[] { 2.5, 0.75, 3.5 })
                {
                    foreach (var kernels in new[] { NDExprKernels.Planned, NDExprKernels.Divided })
                        Text(With(kernels, () => np.evaluate(tree(c)))).Should().Be(Text(statements(c)), "{0} for c = {1}, {2}", name, c, kernels);
                    var kernel = tree(c).GetProgram(null).Kernel;
                    (first ??= kernel).Should().BeSameAs(kernel, "{0} for c = {1} is the same expression", name, c);
                }
            }
        }

        /// <summary>
        ///     One value for np.heaviside's first operand decides by its sign what every element is: 0, 1, or the second operand. A
        ///     literal, a 0-d array and a formula bring it to the engine's loop alike, 0 and 1 as constants of the formula too.
        /// </summary>
        /// <param name="value">The value.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong value.</exception>
        [NDScoped]
        [TestMethod]
        [DataRow(0.0), DataRow(-0.0), DataRow(1.0), DataRow(-1.75), DataRow(double.NaN)]
        public void OneValue_DecidesHeaviside(double value)
        {
            var rng = new System.Random(13);
            foreach (var dtype in new[] { NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Half })
            {
                NDArray x = Values(dtype, rng, 300), number = NDArray.Scalar(value).astype(dtype);
                string expected = Text(np.add(np.heaviside(value, x), x));
                foreach (var kernels in new[] { NDExprKernels.Planned, NDExprKernels.Divided })
                {
                    Text(With(kernels, () => np.evaluate(NDExpr.Heaviside(value, x) + x))).Should().Be(expected, "{0}, a literal, {1}", dtype, kernels);
                    Text(With(kernels, () => np.evaluate(NDExpr.Heaviside(number, x) + x))).Should().Be(expected, "{0}, a 0-d array, {1}", dtype, kernels);
                    Text(With(kernels, () => np.evaluate(NDExpr.Heaviside((NDExpr)number * 3, x) + x))).Should().Be(expected, "{0}, a formula, {1}", dtype, kernels);
                }
            }
        }

        /// <summary>
        ///     A bound that np.clip drops, because no value of the array's dtype lies beyond it, stays dropped when the other bound
        ///     turns the values into another dtype. Beside values converted first it would have clipped them.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another value, dtype or exception.</exception>
        /// <remarks>NumPy 2.5.4: <c>np.clip(np.int8([-128, 0, 127]), -300, 0.5)</c> is float64 [-128, 0, 0.5].</remarks>
        [NDScoped]
        [TestMethod]
        public void ABoundThatClipDrops_StaysDropped()
        {
            var x = np.tile(np.array(new sbyte[] { -128, 0, 127 }), 100);
            foreach (var kernels in new[] { NDExprKernels.Planned, NDExprKernels.Divided })
            {
                var clipped = With(kernels, () => np.evaluate(NDExpr.Clip(x, -300, 0.5)));
                clipped.typecode.Should().Be(NPTypeCode.Double);
                clipped[":3"].ToArray<double>().Should().Equal(-128, 0, 0.5);
                Text(clipped).Should().Be(Text(np.clip(x, -300, 0.5)));
            }
        }

        // ---------------------------------------------------------------------
        // What a branch computes, decimals, threads
        // ---------------------------------------------------------------------

        /// <summary>
        ///     Beside nodes that go to the engine, a delegate still runs once per element, in a branch too.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a call too many or too few, or a wrong
        ///     value.</exception>
        [NDScoped]
        [TestMethod]
        public void Delegates_BesideTheEnginesLoops()
        {
            var x = np.arange(300).astype(NPTypeCode.Double) - 100;
            int always = 0, branch = 0;
            double Always(double e) { always++; return e * 2; }
            double InBranch(double e) { branch++; return e * 3; }
            using var scope = new AssertionScope();
            foreach (var kernels in new[] { NDExprKernels.Planned, NDExprKernels.Divided })
            {
                always = branch = 0;
                var tree = NDExpr.Sign(NDExpr.Call<double, double>(Always, x)) + NDExpr.Where((NDExpr)x > 0, NDExpr.Call<double, double>(InBranch, x), NDExpr.Heaviside(x, x)) + NDExpr.Hypot(x, x);
                var got = With(kernels, () => np.evaluate(tree));
                always.Should().Be(300, "{0}: once per element", kernels);
                branch.Should().Be(300, "{0}: np.where's arguments are computed for every element", kernels);
                Text(got).Should().Be(Text(np.sign(np.multiply(x, 2)) + np.where(np.greater(x, 0), np.multiply(x, 3), np.heaviside(x, x)) + np.hypot(x, x)), "{0}", kernels);
            }
        }

        /// <summary>
        ///     Decimals, which NumPy does not have, are rounded and clipped as np.round and np.clip do it: in base ten, to the last
        ///     of 28 digits, and between two bounds with 0 for one that is no number.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another value.</exception>
        /// <remarks>The rounding went through a float64, which made 12345678901234600000 of the first number, and the clip raised an
        ///     OverflowException where its statement gives a value.</remarks>
        [NDScoped]
        [TestMethod]
        public void Decimals_AsInTheirStatements()
        {
            var x = np.array(new[] { 12345678901234567890.12m, -0.05m, 14.55m, 2.25m, -79228162514264337593543950m, 7m });
            var bounds = np.array(new[] { double.NaN, 1, 1e300, 0.1, -4, double.NegativeInfinity });
            using var scope = new AssertionScope();
            foreach (int decimals in new[] { 1, -1, 3, -12, 28, 40 })
                Text(np.evaluate(NDExpr.Round(x, decimals))).Should().Be(Text(np.round(x, decimals)), "round({0})", decimals);
            np.evaluate(NDExpr.Round(x, 1)).ToArray<decimal>()[0].Should().Be(12345678901234567890.1m);
            foreach (var bound in new[] { bounds, bounds.astype(np.float32), bounds.astype(np.float16) })
            {
                // One bound is np.minimum, which raises for a value that no decimal holds.
                var one = () => np.evaluate(NDExpr.Clip(x, null, bound));
                one.Should().Throw<OverflowException>("np.clip(x, None, {0}) does", bound.typecode);
                Text(np.evaluate(NDExpr.Clip(x, null, bound["1:2"]))).Should().Be(Text(np.clip(x, null, bound["1:2"])), "clip by {0}", bound.typecode);
                Text(np.evaluate(NDExpr.Clip(x, -300, bound))).Should().Be(Text(np.clip(x, -300, bound)), "clip from -300 by {0}", bound.typecode);
            }
        }

        /// <summary>
        ///     Many threads run one divided expression at the same moment, over rows of several lengths: every one gets its values while
        ///     the kernels are being compiled.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong value.</exception>
        /// <exception cref="AggregateException">A thread failed.</exception>
        /// <remarks>The kernel for short rows is compiled by the first thread that meets one, and the tables of the functions
        ///     by the first call that pays for them.</remarks>
        [NDScoped]
        [TestMethod]
        public void OneExpression_OnManyThreads()
        {
            var rng = new System.Random(10);
            NDArray x = Values(NPTypeCode.Half, rng, 40, 3000), i = Values(NPTypeCode.Int32, rng, 40, 3000);
            int[] widths = { 3, 40, 700, 3000 };
            for (int round = 0; round < 6; round++)
            {
                double c = 0.25 * (round + 1);
                NDExpr tree = NDExpr.Exp(NDExpr.Input(0)) + NDExpr.Where(NDExpr.Input(1) > 2.5, NDExpr.Input(0), c);
                for (int extra = 0; extra < round; extra++)
                    tree = NDExpr.Sign(tree) + tree;   // a new expression every round
                var forms = widths.Select(w => new[] { x[$":, :{w}"], i[$":, :{w}"] }).ToArray();
                var expected = forms.Select(form =>
                {
                    var value = np.add(np.exp(form[0]), np.where(np.greater(form[1], 2.5), form[0], c));
                    for (int extra = 0; extra < round; extra++)
                        value = np.add(np.sign(value), value);
                    return Text(value);
                }).ToArray();
                using var gate = new ManualResetEventSlim();
                var got = new string[16];
                var tasks = Enumerable.Range(0, got.Length).Select(t => Task.Factory.StartNew(() =>
                {
                    gate.Wait();
                    got[t] = Text(np.evaluate(tree, forms[t % 4]));
                }, TaskCreationOptions.LongRunning)).ToArray();
                gate.Set();
                Task.WaitAll(tasks);
                got.Should().Equal(Enumerable.Range(0, got.Length).Select(t => expected[t % 4]), "round {0}", round);
            }
        }
    }
}
