using System;
using System.Reflection;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Threading;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     A number written into an expression is an input of its evaluation: one kernel computes every value of it, and each value
    ///     gives what the statement gives, its dtype and its refusal included.
    /// </summary>
    /// <remarks>
    ///     The statements are NumSharp's own functions, which the oracle holds to NumPy; what only a call of NumPy shows was printed
    ///     by NumPy 2.5.4. A literal that <see cref="ConstNode.OfTheFormula"/> has marked is compiled into its kernel, as every
    ///     literal used to be: the control of <see cref="ABroughtNumber_IsTheConstantItWas"/>.
    /// </remarks>
    [TestClass]
    public class NDEvaluateLiteralTests
    {
        private static readonly NPTypeCode[] Dtypes =
        {
            NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64,
            NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex,
        };

        /// <summary>The integers at and around every limit of an integer dtype, and one far from any on each side.</summary>
        private static readonly long[] Integers =
        {
            3, 100, 126, 127, 128, 200, 255, 256, 1000, 32767, 32768, 40000, 65535, 65536, 100_000, int.MaxValue, 1L + int.MaxValue, uint.MaxValue, 1L + uint.MaxValue, 10_000_000_000, long.MaxValue - 1, long.MaxValue,
            -2, -100, -128, -129, -32768, -32769, -100_000, int.MinValue, -1L + int.MinValue, long.MinValue,
        };

        /// <summary>A literal of every kind and C# type, at the values that a dtype, a rounding or a special case can treat
        ///     differently.</summary>
        /// <returns>The literals; all but 0, 1, -1, 2, 0.5, the bools and the NaNs are brought by an evaluation.</returns>
        private static List<ConstNode> Literals()
        {
            var all = Integers.Concat(new long[] { 0, 1, -1, 2 }).Select(v => new ConstNode(v)).ToList();
            all.AddRange(new[] { new ConstNode(7UL), new ConstNode(1UL << 63), new ConstNode(ulong.MaxValue), new ConstNode((short)-300), new ConstNode((sbyte)-5), new ConstNode((byte)200), new ConstNode((ushort)50000), new ConstNode(4_000_000_000u) });
            all.AddRange(new[] { 0.0, -0.0, 0.5, 1.0, -1.0, 2.0, 3.7, -0.3, 1e-300, 1e300, 65504.0, 65520.0, 2049.5, 0.50000001, 1.99999999, 5e-324, double.PositiveInfinity, double.NegativeInfinity, double.NaN }.Select(v => new ConstNode(v)));
            all.AddRange(new[] { 0.1f, 1e10f, float.MaxValue }.Select(v => new ConstNode(v)));
            all.AddRange(new[] { new ConstNode((Half)3.7f), new ConstNode(Half.PositiveInfinity), new ConstNode(3.7m), new ConstNode(1.00m), new ConstNode('a'), new ConstNode(true), new ConstNode(false) });
            all.AddRange(new[] { new Complex(1, 2), new Complex(3.7, -1e300), new Complex(double.NaN, 1), new Complex(5.5, 0), new Complex(3.7, 0) }.Select(v => new ConstNode(v)));
            return all;
        }

        /// <summary>Formulas with one literal, each beside its statements.</summary>
        private static readonly (string Name, Func<NDExpr, NDExpr, NDExpr> Fused, Func<NDArray, NDArray, NDArray> Plain)[] Formulas =
        {
            ("x + k", (x, k) => x + k, (x, k) => np.add(x, k)), ("k - x", (x, k) => k - x, (x, k) => np.subtract(k, x)), ("x * k", (x, k) => x * k, (x, k) => np.multiply(x, k)), ("x / k", (x, k) => x / k, (x, k) => np.divide(x, k)),
            ("x % k", (x, k) => x % k, (x, k) => np.remainder(x, k)), ("k // x", (x, k) => NDExpr.FloorDivide(k, x), (x, k) => np.floor_divide(k, x)), ("fmod(x, k)", (x, k) => NDExpr.Fmod(x, k), (x, k) => np.fmod(x, k)),
            ("x ** k", (x, k) => NDExpr.Power(x, k), (x, k) => np.power(x, k)), ("k ** x", (x, k) => NDExpr.Power(k, x), (x, k) => np.power(k, x)),
            ("x & k", (x, k) => x & k, (x, k) => np.bitwise_and(x, k)), ("x << k", (x, k) => x << k, (x, k) => np.left_shift(x, k)), ("k >> x", (x, k) => NDExpr.RightShift(k, x), (x, k) => np.right_shift(k, x)),
            ("x == k", (x, k) => NDExpr.Equal(x, k), (x, k) => np.equal(x, k)), ("k < x", (x, k) => NDExpr.Less(k, x), (x, k) => np.less(k, x)), ("x >= k", (x, k) => NDExpr.GreaterEqual(x, k), (x, k) => np.greater_equal(x, k)),
            ("maximum(x, k)", (x, k) => NDExpr.Maximum(x, k), (x, k) => np.maximum(x, k)), ("minimum(k, x)", (x, k) => NDExpr.Minimum(k, x), (x, k) => np.minimum(k, x)), ("fmax(x, k)", (x, k) => NDExpr.FMax(x, k), (x, k) => np.fmax(x, k)),
            ("logical_and(x, k)", (x, k) => NDExpr.LogicalAnd(x, k), (x, k) => np.logical_and(x, k)),
            ("where(x > 1, x, k)", (x, k) => NDExpr.Where(x > 1, x, k), (x, k) => np.where(x > 1, x, k)), ("where(k, x, 5)", (x, k) => NDExpr.Where(k, x, 5), (x, k) => np.where(k, x, (NDArray)5)),
            ("clip(x, k, None)", (x, k) => NDExpr.Clip(x, k, null), (x, k) => np.clip(x, k, (NDArray)null)), ("clip(x, 1, k)", (x, k) => NDExpr.Clip(x, 1, k), (x, k) => np.clip(x, (NDArray)1, k)), ("clip(x, k, 90)", (x, k) => NDExpr.Clip(x, k, 90), (x, k) => np.clip(x, k, (NDArray)90)),
            ("select([x > 1], [x], k)", (x, k) => NDExpr.Select(new[] { x > 1 }, new[] { x }, k), (x, k) => np.select(new NDArray[] { x > 1 }, new object[] { x }, k)),
            ("select([x > 1], [k], 0)", (x, k) => NDExpr.Select(new[] { x > 1 }, new[] { k }, 0), (x, k) => np.select(new NDArray[] { x > 1 }, new object[] { k }, (NDArray)0)),
            ("x * k + k", (x, k) => x * k + k, (x, k) => np.add(np.multiply(x, k), k)), ("exp(x * k)", (x, k) => NDExpr.Exp(x * k), (x, k) => np.exp(np.multiply(x, k))), ("(x > k) & (x < 90)", (x, k) => (x > k) & (x < 90), (x, k) => np.bitwise_and(np.greater(x, k), np.less(x, 90))),
            ("-k + x", (x, k) => -k + x, (x, k) => np.add(np.negative(k), x)), ("sum(x * k)", (x, k) => NDExpr.Sum(x * k), (x, k) => np.sum(np.multiply(x, k))), ("sum(x, initial=k)", (x, k) => NDExpr.Sum(x, initial: k), (x, k) => np.sum(x, initial: k)),
            ("max(x, initial=k)", (x, k) => NDExpr.Max(x, axis: (NDAxis?)null, initial: k), (x, k) => np.max(x, initial: k)), ("mean(x + k)", (x, k) => NDExpr.Mean(x + k), (x, k) => np.mean(np.add(x, k))), ("any(x > k)", (x, k) => NDExpr.Any(x > k), (x, k) => np.any(np.greater(x, k))),
            ("argmax(x * k)", (x, k) => NDExpr.ArgMax(x * k), (x, k) => np.argmax(np.multiply(x, k), axis: (int?)null)), ("var(x * k)", (x, k) => NDExpr.Var(x * k), (x, k) => np.var(np.multiply(x, k))),
        };

        /// <summary>A call's answer as text: dtype, shape and bytes, or the error.</summary>
        /// <param name="call">The call.</param>
        /// <returns>The text.</returns>
        private static string Outcome(Func<NDArray> call)
        {
            NDArray r;
            try
            {
                r = call();
            }
            catch (Exception e)
            {
                return $"{e.GetType().Name}: {e.Message}";
            }

            return $"{r.dtype} ({string.Join(",", r.shape)}) {Convert.ToHexString(r.copy('C').tobytes())}";
        }

        /// <summary>The kernels that some calls compile.</summary>
        /// <param name="calls">The calls; their results are dropped.</param>
        /// <returns>How many there are more in the cache afterwards. Only a test that runs alone can count them.</returns>
        private static int KernelsOf(IEnumerable<Func<NDArray>> calls)
        {
            int before = GeneratedDelegates.InnerLoopCount;
            foreach (var call in calls)
                call().Dispose();
            return GeneratedDelegates.InnerLoopCount - before;
        }

        // ---------------------------------------------------------------------
        // What a literal computes
        // ---------------------------------------------------------------------

        /// <summary>
        ///     Five thousand draws of a formula, a dtype and a literal give the statement's bytes, dtype and error. They come in no
        ///     order, so nearly every one finds a program, and often a kernel, that was compiled for another value.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a value goes into a kernel, loses its
        ///     dtype's rounding on the way, or is refused with another's text.</exception>
        /// <remarks>
        ///     The arrays hold 3.7, which is another number at each float dtype: a complex literal beside a float32 array is a
        ///     complex64. Left out, for they differ whether or not the value is compiled in: a decimal beside a float that no decimal
        ///     holds (the arrays' cast makes 0 of it, an expression raises), and one beside a float32 array, whose 3.7 is 3.7 to
        ///     np.add and 3.70000004768372 to np.clip.
        /// </remarks>
        [NDScoped]
        [TestMethod]
        public void EveryValue_GivesWhatTheStatementGives()
        {
            var literals = Literals();
            var random = new System.Random(2312);
            var arrays = Dtypes.ToDictionary(t => t, t => np.array(new[] { 0, 1, 2, 3, 5, 7, 11, 60, 100, 120, 3.7, 4, 9 }).astype(t));
            using var scope = new AssertionScope();
            for (int draw = 0; draw < 5000; draw++)
            {
                var (name, fused, plain) = Formulas[random.Next(Formulas.Length)];
                var literal = literals[random.Next(literals.Count)];
                var dtype = Dtypes[random.Next(Dtypes.Length)];
                var x = arrays[dtype];
                if (dtype == NPTypeCode.Decimal && literal.Kind is not (NDExprLiteralKind.Decimal or NDExprLiteralKind.Bool or NDExprLiteralKind.Int) && !(System.Math.Abs(literal.FloatValue) < 1e27 && literal.FloatValue != 0)
                    || dtype == NPTypeCode.Single && literal.Kind == NDExprLiteralKind.Decimal)
                    continue;
                Outcome(() => np.evaluate(fused(x, literal))).Should().Be(Outcome(() => plain(x, literal.ToOperandArray())), "{0} over {1} with the {2} {3} (draw {4})", name, dtype, literal.Own, literal.ToOperandArray(), draw);
            }
        }

        /// <summary>
        ///     Random expressions of up to some hundred nodes over arrays of six memory layouts are bit for bit what they are with
        ///     every literal compiled in: in vector and element loops, in the parts of a large expression, in the formulas of numbers
        ///     that are computed before the loop, and in the streams of a reduction.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a number is not the constant it
        ///     replaces.</exception>
        /// <remarks>The numbers come from a pool of ten, so an expression holds one several times, at several dtypes.</remarks>
        [NDScoped]
        [TestMethod]
        public void ABroughtNumber_IsTheConstantItWas()
        {
            double[] pool = { 3.7, -0.3, 11, 1e6, 0.5, 1, 0, 200, 2.25, 7 };
            NDArray wide = (np.arange(6 * 40.0).reshape(6, 40) * 0.37) % 23 - 4;
            using var scope = new AssertionScope();
            foreach (var dtype in new[] { NPTypeCode.Double, NPTypeCode.Single, NPTypeCode.Int32, NPTypeCode.Byte, NPTypeCode.Half, NPTypeCode.Complex })
            {
                NDArray a = np.abs(wide).astype(dtype), other = np.abs(wide * 1.9 - 3).astype(dtype == NPTypeCode.Int32 ? NPTypeCode.Double : dtype);
                (string, NDArray, NDArray)[] layouts =
                {
                    ("contiguous", a, other), ("strided", a[":, ::2"], other[":, ::2"]), ("reversed", a[":, ::-1"], other), ("a row beside", a, other["2"]), ("column-major", np.asfortranarray(a), np.asfortranarray(other)), ("a number beside", a, NDArray.Scalar(5).astype(dtype)),
                };
                for (int tree = 0; tree < 60; tree++)
                {
                    var (layout, x, y) = layouts[tree % layouts.Length];
                    int depth = tree % 9 == 0 ? 6 : 1 + tree % 4;
                    string With(bool compiledIn)
                    {
                        var random = new System.Random(tree * 31 + (int)dtype);
                        NDExpr Number()
                        {
                            double v = pool[random.Next(pool.Length)];
                            var literal = random.Next(2) == 0 && v % 1 == 0 ? new ConstNode((long)v) : new ConstNode(v);
                            return compiledIn ? literal.OfTheFormula() : literal;
                        }

                        NDExpr Leaf() => random.Next(5) switch { 0 or 1 => x, 2 or 3 => y, _ => Number() };
                        NDExpr Grow(int left)
                        {
                            if (left == 0)
                                return Leaf();
                            NDExpr l = Grow(left - 1), r = random.Next(3) == 0 ? Grow(left - 1) : random.Next(2) == 0 ? Number() : Leaf();
                            return random.Next(14) switch
                            {
                                0 or 1 => l + r, 2 => l - r, 3 or 4 => l * r, 5 => l / r, 6 => NDExpr.Where(l > r, l, Number()), 7 => NDExpr.Maximum(l, r), 8 => NDExpr.Clip(l, Number(), null), 9 => NDExpr.Select(new[] { l < r }, new[] { l }, Number()),
                                10 => NDExpr.Square(l) + NDExpr.Sqrt(Number()) * r, 11 => l * (Number() - Number()), 12 => NDExpr.Where((l != r) & (l < Number()), Number(), r), _ => NDExpr.Exp(l * -0.03) + r,
                            };
                        }

                        var grown = Grow(depth);
                        return Outcome(() => np.evaluate((tree % 5) switch { 3 => NDExpr.Sum(grown), 4 => NDExpr.Mean(grown, 0), _ => grown }));
                    }

                    With(compiledIn: false).Should().Be(With(compiledIn: true), "tree {0} over {1} arrays, {2}", tree, dtype, layout);
                }
            }
        }

        /// <summary>
        ///     Numbers alone have the dtype of the statement: 1.5f * 1.5f and sqrt(1.5f) are float32, and leave a float32 array one, and
        ///     so does 1.5f * 2, since <c>int</c> and <c>double</c> are Python's numbers, which take the other's dtype.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a pair whose expression is another dtype, value or
        ///     refusal than its statement (<c>NumbersWithoutAnArrayTests</c> holds the statements to NumPy).</exception>
        [NDScoped]
        [TestMethod]
        public void ANumberAlone_HasTheDtypeOfItsStatement()
        {
            var numbers = new ConstNode[]
            {
                new(true), new((sbyte)3), new((byte)3), new((short)3), new((ushort)3), new('a'), new(3), new(3u), new(3L), new(3UL), new((Half)1.5f), new(1.5f), new(1.5), new(1.5m), new(new Complex(1, 2)),
            };
            using var scope = new AssertionScope();
            foreach (var a in numbers)
            {
                foreach (var (name, fused, plain) in new (string, Func<NDExpr, NDExpr>, Func<NDArray, NDArray>)[]
                         {
                             ("the number itself", v => v, v => np.positive(v)), ("negative", v => -v, v => np.negative(v)), ("sqrt", NDExpr.Sqrt, v => np.sqrt(v)), ("square", NDExpr.Square, v => np.square(v)), ("sum", v => NDExpr.Sum(v), v => np.sum(v)),
                             ("clip", v => NDExpr.Clip(v, 1, 2), v => np.clip(v, (NDArray)1, (NDArray)2)), ("round", v => NDExpr.Round(v, 1), v => np.around(v, 1)),
                         })
                    if (a.Kind != NDExprLiteralKind.Bool || name != "the number itself")   // np.positive has no bool loop
                        Outcome(() => np.evaluate(fused(a))).Should().Be(Outcome(() => plain(a.ToOperandArray())), "{0} of the {1}", name, a.Own);
                foreach (var b in numbers)
                    foreach (var (name, fused, plain) in new (string, Func<NDExpr, NDExpr, NDExpr>, Func<NDArray, NDArray, NDArray>)[]
                             {
                                 ("+", (x, y) => x + y, (x, y) => np.add(x, y)), ("/", (x, y) => x / y, (x, y) => np.divide(x, y)), ("**", NDExpr.Power, (x, y) => np.power(x, y)), ("maximum", NDExpr.Maximum, (x, y) => np.maximum(x, y)), ("==", NDExpr.Equal, (x, y) => np.equal(x, y)),
                             })
                        Outcome(() => np.evaluate(fused(a, b))).Should().Be(Outcome(() => plain(a.ToOperandArray(), b.ToOperandArray())), "{0} {1} {2}", a.Own, name, b.Own);
            }

            NDArray f4 = np.array(new[] { 0.5f, 1.5f, 2.5f });
            float k = 0.5f;
            np.evaluate(NDExpr.Sqrt(k) * f4 + (NDExpr)k * k).dtype.Should().Be(np.float32, "a formula of float numbers over a float32 array");
            np.evaluate((NDExpr)k * 2 * f4).dtype.Should().Be(np.float32, "np.float32(0.5) * 2 is a float32");
            Outcome(() => np.evaluate((NDExpr)5 + ulong.MaxValue)).Should().Be(Outcome(() => np.add(5, ulong.MaxValue)), "np.add(5, np.uint64(2**64 - 1)) is uint64, and 4");
            Outcome(() => np.evaluate((NDExpr)(sbyte)3 + 1000)).Should().Be("OverflowError: Python integer 1000 out of bounds for int8");
        }

        /// <summary>
        ///     A complex number beside a float16 or float32 array is compared as a complex64: 3.7 is then the float32 array's 3.7,
        ///     which it is not as a complex128.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the number is brought at its full
        ///     width.</exception>
        /// <remarks>NumPy 2.5.4: <c>np.array([3.7, 0.1, 5], t) == k</c>, <c>&lt; k</c> and <c>k &lt;=</c>.</remarks>
        [NDScoped]
        [TestMethod]
        public void AComplexNumber_IsComparedAtTheArraysWidth()
        {
            using var scope = new AssertionScope();
            foreach (var (dtype, k, equal, less, atMost) in new (NPTypeCode, Complex, string, string, string)[]
                     {
                         (NPTypeCode.Half, new Complex(3.7, 0.0), "000", "110", "001"), (NPTypeCode.Half, new Complex(0.1, 0.0), "000", "010", "101"), (NPTypeCode.Half, new Complex(3.7, 1.0), "000", "110", "001"),
                         (NPTypeCode.Single, new Complex(3.7, 0.0), "100", "010", "101"), (NPTypeCode.Single, new Complex(0.1, 0.0), "010", "000", "111"), (NPTypeCode.Single, new Complex(3.7, 1.0), "000", "110", "001"),
                         (NPTypeCode.Double, new Complex(3.7, 0.0), "100", "010", "101"), (NPTypeCode.Double, new Complex(0.1, 0.0), "010", "000", "111"), (NPTypeCode.Double, new Complex(3.7, 1.0), "000", "110", "001"),
                     })
            {
                NDArray x = np.array(new[] { 3.7, 0.1, 5 }).astype(dtype);
                string Bits(NDExpr tree) => string.Concat(np.evaluate(tree).ToArray<bool>().Select(b => b ? '1' : '0'));
                Bits((NDExpr)x == k).Should().Be(equal, "{0} == {1}", dtype, k);
                Bits((NDExpr)x < k).Should().Be(less, "{0} < {1}", dtype, k);
                Bits(k <= (NDExpr)x).Should().Be(atMost, "{1} <= {0}", dtype, k);
            }
        }

        /// <summary>
        ///     A refusal names the number of the call it refuses, whatever numbers the expression had before: built anew, over
        ///     positions, compiled into a handle, and in an expression too deep for the thread's stack.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a text has the number of another
        ///     call.</exception>
        /// <remarks>
        ///     NumPy 2.5.4: <c>np.int8([1, -2, 100]) + 300</c>. The bound of np.clip is dropped at a dtype's limit, so the shapes that do
        ///     not fit are two for -128 and three for -100.
        /// </remarks>
        [NDScoped]
        [TestMethod]
        public void ARefusal_NamesItsOwnNumber()
        {
            NDArray i8 = np.array(new sbyte[] { 1, -2, 100 }), four = np.array(new sbyte[] { 1, 2, 3, 4 });
            using var scope = new AssertionScope();
            foreach (int v in new[] { 100, 127, 128, 300, 301, 100_000, 100, -128, -129, -200, 302 })
            {
                string expected = v is >= -128 and <= 127 ? Outcome(() => np.add(i8, v)) : $"OverflowError: Python integer {v} out of bounds for int8";
                Outcome(() => np.evaluate((NDExpr)i8 + v)).Should().Be(expected, "built anew, {0}", v);
                Outcome(() => np.evaluate(NDExpr.Input(1) + v, new[] { four, i8 })).Should().Be(expected, "over positions, {0}", v);
                Outcome(() => (NDExpr.Input(0) + v).Compile(NPTypeCode.SByte).Evaluate(new[] { i8 })).Should().Be(expected, "compiled, {0}", v);
            }

            // Of the passes over a deep expression some have room on this thread's stack and some have not.
            foreach (int levels in new[] { 1500, 3000, 6000, 12_000, 30_000 })
                foreach (int v in new[] { 300, 301 })
                {
                    NDExpr deep = (NDExpr)i8 + v;
                    for (int i = 0; i < levels; i++)
                        deep = deep + i8;
                    Outcome(() => np.evaluate(deep)).Should().Be($"OverflowError: Python integer {v} out of bounds for int8", "{0} levels deep, {1}", levels, v);
                }

            foreach (var (low, shapes) in new[] { (-128, "(3,) (4,) "), (-100, "(3,) () (4,) "), (-101, "(3,) () (4,) "), (-1000, "(3,) (4,) ") })
                Outcome(() => np.evaluate(NDExpr.Clip(i8, low, four))).Should().Contain($"operands could not be broadcast together with shapes {shapes}", "np.clip(int8, {0}, ...)", low);
        }

        // ---------------------------------------------------------------------
        // What is compiled
        // ---------------------------------------------------------------------

        /// <summary>
        ///     A formula has one kernel for all the values of a number, however large: a counter does not compile when it passes 127.
        ///     Compiled in are the numbers that decide what is computed: 0, 1, -1, 2 and 0.5, an exponent that a float32 power
        ///     rounds to one of them, an integer that divides or shifts; and by its size an integer that is compared, clips or is an
        ///     integer power's exponent, because whether it fits the dtype decides how.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a formula compiles more kernels, or fewer:
        ///     that would mean a number is read where the kernel is made.</exception>
        /// <remarks>It counts the kernels of the process and clears their cache, so it runs alone.</remarks>
        [NDScoped]
        [TestMethod]
        [DoNotParallelize]
        public void OneKernel_ComputesEveryValue()
        {
            NDArray i = np.arange(50), i8 = np.arange(50).astype(np.int8), x = np.arange(50.0) + 0.25;
            double[] floats = { 3.7, -0.3, 1e300, 5e-324, double.PositiveInfinity, 1e-9 }, some = { 3.7, -0.3, 5e10, 1e-9 };   // (v + 9 is another number for each of these)
            GeneratedDelegates.ClearInnerLoop();
            NDExprProgramCache.Clear();
            using var scope = new AssertionScope();
            foreach (var (what, calls, kernels) in new (string, IEnumerable<Func<NDArray>>, int)[]
                     {
                         ("i + k, over int64", Integers.Select(v => (Func<NDArray>)(() => np.evaluate((NDExpr)i + v))), 1),
                         ("k - x", floats.Select(v => (Func<NDArray>)(() => np.evaluate(v - (NDExpr)x))), 1),
                         ("sqrt(k) * x + m, the root before the loop", some.Select(v => (Func<NDArray>)(() => np.evaluate(NDExpr.Sqrt(v) * x + (v + 9)))), 1),
                         ("sum(x * k)", floats.Select(v => (Func<NDArray>)(() => np.evaluate(NDExpr.Sum((NDExpr)x * v)))), 1),
                         ("where(x > k, x, m)", some.Select(v => (Func<NDArray>)(() => np.evaluate(NDExpr.Where((NDExpr)x > v, x, v + 9)))), 1),
                         ("select([x > k], [m], -m)", some.Select(v => (Func<NDArray>)(() => np.evaluate(NDExpr.Select(new[] { (NDExpr)x > v }, new NDExpr[] { v + 9 }, -v - 9)))), 1),
                         ("x ** k", new[] { 3.1, 4.2, -1.7, 1e3 }.Select(v => (Func<NDArray>)(() => np.evaluate(NDExpr.Power(x, v)))), 1),
                         ("x % k, a float divisor", floats.Select(v => (Func<NDArray>)(() => np.evaluate((NDExpr)x % v))), 1),
                         ("x * k, the numbers of formulas", new[] { 0, 1.0, -1, 2, 0.5, -0.0 }.Select(v => (Func<NDArray>)(() => np.evaluate((NDExpr)x * v))), 6),
                         ("x / k, brought and of the formula", new[] { 3.7, 4.7, 2, 5.7 }.Select(v => (Func<NDArray>)(() => np.evaluate((NDExpr)x / v))), 2),
                         ("float32 ** k, near 0.5 and 2", new[] { 0.50000001, 1.99999999, 3.1 }.Select(v => (Func<NDArray>)(() => np.evaluate(NDExpr.Power(x.astype(np.float32), v)))), 3),
                         ("i % k, an integer divisor", new[] { 3, 5, 7 }.Select(v => (Func<NDArray>)(() => np.evaluate((NDExpr)i % v))), 3), ("i << k", new[] { 3, 5, 7 }.Select(v => (Func<NDArray>)(() => np.evaluate((NDExpr)i << v))), 3),
                         ("i8 > k, inside the dtype", new[] { 3, 100, 127 }.Select(v => (Func<NDArray>)(() => np.evaluate((NDExpr)i8 > v))), 1), ("i8 > k, one inside and one past it", new[] { 90, 1000, 32767 }.Select(v => (Func<NDArray>)(() => np.evaluate((NDExpr)i8 > v))), 1),
                         ("clip(i8, k, None): kept, at the limit, past it", new[] { -100, -90, -128, -1000, -2000 }.Select(v => (Func<NDArray>)(() => np.evaluate(NDExpr.Clip(i8, v, null)))), 3),
                         ("i ** k", new[] { 3, 4, 90 }.Select(v => (Func<NDArray>)(() => np.evaluate(NDExpr.Power(i, v)))), 1),
                     })
            {
                var list = calls.ToList();
                KernelsOf(list).Should().Be(kernels, what);
                KernelsOf(Enumerable.Reverse(list)).Should().Be(0, "{0}, again", what);
            }
        }

        /// <summary>
        ///     An integer power raises for a negative exponent, in the branch of a where that no element takes too, in one kernel and in
        ///     several. So the kernels of 3 and of -3 are two.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the exponent -3 runs the kernel that was made
        ///     for 3.</exception>
        [NDScoped]
        [TestMethod]
        public void ANegativeExponent_IsNotAPositiveOne()
        {
            NDArray x = np.arange(8);
            using var scope = new AssertionScope();
            foreach (int terms in new[] { 1, 150 })
            {
                string Branch(int exponent, int limit)
                {
                    NDExpr branch = NDExpr.Power(x, exponent);
                    for (int i = 0; i < terms; i++)
                        branch = branch + NDExpr.Gcd(x, i + 5);
                    return Outcome(() => np.evaluate(NDExpr.Where((NDExpr)x > limit, branch, x)));
                }

                const string refusal = "ValueError: Integers to negative integer powers are not allowed.";
                Branch(3, 1000).Should().Be(Outcome(() => x), "3, a branch that no element takes, {0} terms", terms);
                Branch(-3, 1000).Should().Be(refusal, "-3, a branch that no element takes, {0} terms", terms);
                Branch(-3, 5).Should().Be(refusal, "-3, a branch that two elements take, {0} terms", terms);
                Branch(4, 5).Should().NotContain("Error", "4, the same branch, {0} terms", terms);
            }
        }

        /// <summary>
        ///     Which literals of an expression are equal is part of it: x * a + y * b with a == b is another expression than with two
        ///     numbers, and one that computes a part twice computes it once when the numbers in it agree.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when two numbers are taken for one, or an equal
        ///     part is computed twice.</exception>
        [NDScoped]
        [TestMethod]
        public void EqualNumbers_AreOne()
        {
            NDArray x = np.arange(9.0) + 0.5, y = np.arange(9.0) * 1.5;
            using var scope = new AssertionScope();
            foreach (var (a, b) in new[] { (3.3, 4.4), (5.5, 5.5), (6.6, 7.7), (8.8, 8.8), (3.3, 3.3), (4.4, 3.3) })
            {
                Outcome(() => np.evaluate((NDExpr)x * a + (NDExpr)y * b)).Should().Be(Outcome(() => x * a + y * b), "x * {0} + y * {1}", a, b);
                NDExpr twice = NDExpr.Exp((NDExpr)x * a) + NDExpr.Exp((NDExpr)x * b);
                Outcome(() => np.evaluate(twice)).Should().Be(Outcome(() => np.exp(x * a) + np.exp(x * b)), "exp(x * {0}) + exp(x * {1})", a, b);
                NDExprSharedNodes.OperandsFirst(twice.GetProgram(null).Bound, out _).Count(node => node is UnaryNode).Should().Be(a == b ? 1 : 2, "the exponentials with {0} and {1}", a, b);
            }

            // 3 and 3.0, or 3.0 and (float)3, are two literals of one value.
            Outcome(() => np.evaluate((NDExpr)x.astype(np.int32) * 3 + (NDExpr)x.astype(np.int32) * 3.0)).Should().Be(Outcome(() => x.astype(np.int32) * 3 + x.astype(np.int32) * 3.0), "one value, two dtypes");
        }

        /// <summary>
        ///     An expression may have any number of literals. An evaluation brings the first 256 distinct ones, and the rest are
        ///     compiled in, which changes nothing but what a new value costs.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a number past the limit is taken for
        ///     another.</exception>
        /// <remarks>It counts the kernels of the process, so it runs alone.</remarks>
        [NDScoped]
        [TestMethod]
        [DoNotParallelize]
        public void ManyNumbers_AreEachTheirOwn()
        {
            NDArray x = np.arange(20.0) * 0.01;
            NDArray Statements(double[] numbers)
            {
                NDArray t = x * numbers[0];
                foreach (double v in numbers.Skip(1))
                    t = t * x + v;
                return t;
            }

            NDExpr Horner(double[] numbers)
            {
                NDExpr t = (NDExpr)x * numbers[0];
                foreach (double v in numbers.Skip(1))
                    t = t * x + v;
                return t;
            }

            using var scope = new AssertionScope();
            int mostNumbers = (int)typeof(NDExprOperandScratch)
                .GetField("MostNumbers", BindingFlags.Static | BindingFlags.NonPublic)!.GetRawConstantValue()!;
            foreach (int count in new[] { 15, 16, 17, 18, mostNumbers, mostNumbers + 1, 300 })
            {
                var numbers = Enumerable.Range(0, count).Select(k => 3.25 + k * 0.125).ToArray();
                Outcome(() => np.evaluate(Horner(numbers))).Should().Be(Outcome(() => Statements(numbers)), "{0} numbers", count);
                foreach (int changed in new[] { 0, count - 1 })
                {
                    var others = (double[])numbers.Clone();
                    others[changed] = -7.75;
                    KernelsOf(new Func<NDArray>[] { () => np.evaluate(Horner(others)) }).Should().Match(k => changed >= mostNumbers ? k > 0 : k == 0, "number {0} of {1} is another one now", changed, count);
                    Outcome(() => np.evaluate(Horner(others))).Should().Be(Outcome(() => Statements(others)), "{0} numbers, number {1} another", count, changed);
                }

                // the last number again, wherever it was put
                var repeated = numbers.Append(numbers[^1]).Append(numbers[0]).ToArray();
                Outcome(() => np.evaluate(Horner(repeated))).Should().Be(Outcome(() => Statements(repeated)), "{0} numbers, two of them twice", count);
            }
        }

        /// <summary>
        ///     The kernels of expressions are let go of with the programs, when there are too many of them, and those of raw loops
        ///     too, which no program holds; and a handle keeps its own.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the cache has no end, or a handle
        ///     loses its kernel.</exception>
        /// <remarks>The capacity is process-wide and settable for tests, so the test runs alone and restores it.</remarks>
        [NDScoped]
        [TestMethod]
        [DoNotParallelize]
        public void Kernels_AreLetGoOf()
        {
            NDArray x = np.arange(5.0) + 0.5;
            NDExpr Sums(int terms) => Enumerable.Range(0, terms).Aggregate(NDExpr.Input(0) * NDExpr.Input(0), (t, _) => t + NDExpr.Input(0));
            int capacity = NDExprProgramCache.Capacity;
            try
            {
                NDExprProgramCache.Capacity = 8;
                var handle = (Sums(3) * 3.7).Compile(NPTypeCode.Double);
                string first = Outcome(() => handle.Evaluate(new[] { x }));
                int before = GeneratedDelegates.InnerLoopCount;
                for (int terms = 1; terms <= 60; terms++)
                    Sums(terms).CompileNumPy(new[] { NPTypeCode.Double }, out _);
                using var scope = new AssertionScope();
                (GeneratedDelegates.InnerLoopCount - before).Should().BeLessThanOrEqualTo(17, "sixty raw loops, of which twice the capacity may stay");
                GeneratedDelegates.ClearInnerLoop();
                NDExprProgramCache.Clear();
                before = GeneratedDelegates.InnerLoopCount;
                for (int terms = 1; terms <= 15; terms++)
                    np.evaluate(Sums(terms), new[] { x }).Dispose();
                NDExprProgramCache.Count.Should().Be(7, "the ninth program found eight and began anew");
                (GeneratedDelegates.InnerLoopCount - before).Should().BeLessThanOrEqualTo(7, "their kernels went with the first eight");
                Outcome(() => handle.Evaluate(new[] { x })).Should().Be(first, "the handle holds its kernel").And.Be(Outcome(() => (x * x + x + x + x) * 3.7));
            }
            finally
            {
                NDExprProgramCache.Capacity = capacity;
            }
        }

        // ---------------------------------------------------------------------
        // Whose numbers they are
        // ---------------------------------------------------------------------

        /// <summary>
        ///     Expressions of one form share a program and keep their own numbers: trees that are kept, handles, over embedded arrays
        ///     and over positions, evaluated in turns, over changing dtypes, and one inside a delegate of the other.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an evaluation finds another's
        ///     numbers.</exception>
        [NDScoped]
        [TestMethod]
        [DoNotParallelize] // reads the process-wide NDExpr program cache, which another test may clear when it fills
        public void EachExpression_KeepsItsNumbers()
        {
            NDArray x = np.arange(6.0) + 1, y = np.arange(6.0) * 2;
            var trees = new[] { 3.5, 4.5, 5.5 }.Select(k => (K: k, Tree: ((NDExpr)x - k) * (k + 10) + y)).ToArray();
            var handles = trees.Select(t => t.Tree.Compile()).ToArray();
            // Input(3) and Input(1) of four operands, and the text beside them an input of its own.
            var positional = new[] { 3.5, 4.5, 5.5 }.Select(k => (NDExpr.Input(3) - k) * (k + 10) + NDExpr.Input(1)).ToArray();
            var compiled = positional.Select(t => t.Compile(NPTypeCode.Int64, NPTypeCode.Double, NPTypeCode.Boolean, NPTypeCode.Double)).ToArray();
            NDArray[] operands = { np.arange(2), y, np.array(new[] { true }), x };
            using var scope = new AssertionScope();
            trees.Select(t => t.Tree.GetProgram(null)).Distinct().Should().HaveCount(1, "one program");
            for (int turn = 0; turn < 3; turn++)
                for (int i = 0; i < trees.Length; i++)
                {
                    double k = trees[i].K;
                    string expected = Outcome(() => (x - k) * (k + 10) + y);
                    Outcome(() => np.evaluate(trees[i].Tree)).Should().Be(expected, "a tree that is kept, {0}", k);
                    Outcome(() => handles[i].Evaluate()).Should().Be(expected, "a handle, {0}", k);
                    Outcome(() => np.evaluate(positional[i], operands)).Should().Be(expected, "positions, {0}", k);
                    Outcome(() => compiled[i].Evaluate(operands)).Should().Be(expected, "a handle over positions, {0}", k);
                    NDArray[] singles = { operands[0], y.astype(np.float32), operands[2], x.astype(np.float32) };
                    Outcome(() => np.evaluate(positional[i], singles)).Should().Be(Outcome(() => (singles[3] - k) * (k + 10) + singles[1]), "the same tree over float32, {0}", k);
                }

            // The delegate evaluates two expressions with numbers of their own between the elements of this one, whose parts read
            // theirs before each block.
            Func<double, double> nested = v => np.evaluate(((NDExpr)x - v) * 21.5 + y).GetDouble(0) + np.evaluate(NDExpr.Sum((NDExpr)x * 0.125)).GetDouble();
            NDExpr outer = NDExpr.Call(nested, x) * 3.25;
            NDArray statements = np.array(x.ToArray<double>().Select(nested).ToArray()) * 3.25;
            for (int i = 0; i < 30; i++)
            {
                outer = outer + (NDExpr)y * (0.25 + i);
                statements = statements + y * (0.25 + i);
            }

            Outcome(() => np.evaluate(outer)).Should().Be(Outcome(() => statements), "a delegate that evaluates");
            NDExprSupply.Current.Should().BeNull("nothing is left of it");
        }

        /// <summary>
        ///     Threads that evaluate one form with numbers of their own, or one tree that they share, each get their own answer.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a thread computes with another's
        ///     numbers.</exception>
        [TestMethod]
        public void Threads_KeepTheirNumbersApart()
        {
            using var x = np.arange(100.0) * 0.5;
            NDExpr shared = (NDExpr)x * 3.75 - 1.25;
            double sharedSum = x.ToArray<double>().Sum(v => v * 3.75 - 1.25);
            var wrong = new System.Collections.Concurrent.ConcurrentQueue<string>();
            var threads = Enumerable.Range(0, 8).Select(t => new Thread(() =>
            {
                for (int i = 0; i < 400; i++)
                {
                    double k = 3 + t + i * 0.001;
                    using var r = np.evaluate((NDExpr)x * k + (k + 0.5));
                    using var s = np.evaluate(shared);
                    if (r.GetDouble(7) != 3.5 * k + (k + 0.5) || r.GetDouble(99) != 49.5 * k + (k + 0.5))
                        wrong.Enqueue($"thread {t}, k = {k}: {r.GetDouble(7)}");
                    if (System.Math.Abs(s.ToArray<double>().Sum() - sharedSum) > 1e-9)
                        wrong.Enqueue($"thread {t}: the shared tree");
                }
            })).ToArray();
            foreach (var thread in threads)
                thread.Start();
            foreach (var thread in threads)
                thread.Join();
            wrong.Should().BeEmpty();
        }

        /// <summary>
        ///     The routes that take an expression apart, and run some of it as statements, compute with the numbers of the call: a
        ///     fmax, a delegate's value that is computed once, the arguments of a reduction, a weighted average, functions of text.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a route has the numbers of the call before,
        ///     or of the one that built it.</exception>
        /// <remarks>Every row runs three times, with another number each, so that the last two find what the first has
        ///     built.</remarks>
        [NDScoped]
        [TestMethod]
        public void EveryRoute_ComputesWithTheCallsNumbers()
        {
            NDArray x = np.arange(12.0).reshape(3, 4) * 0.75, w = np.arange(4.0) + 1, names = np.array(new[] { "ab", "cde", "", "x" });
            Func<double, double> f = v => v * 1.5;
            NDExpr X = x;
            using var scope = new AssertionScope();
            foreach (double k in new[] { 3.5, 4.25, 5.125 })
            {
                foreach (var (what, tree, statements) in new (string, NDExpr, Func<NDArray>)[]
                         {
                             ("fmax", NDExpr.FMax(X * k, k + 1) - k, () => np.fmax(x * k, k + 1) - k), ("a delegate beside a row", NDExpr.Call(f, (NDExpr)w * k) * X + k, () => np.array(new double[] { 1, 2, 3, 4 }) * k * 1.5 * x + k),
                             ("sum, initial=", NDExpr.Sum(X * k, initial: k + 1), () => np.sum(x * k, initial: k + 1)), ("sum over an axis, initial=, where=", NDExpr.Sum(X, 1, initial: k, where: X > k), () => np.sum(x, 1, initial: k, where: x > k)), ("max, initial=", NDExpr.Max(X, 0, initial: k), () => np.max(x, 0, initial: k)),
                             ("var, mean=", NDExpr.Var(X, axis: (NDAxis?)null, mean: k), () => np.var(x, axis: (NDAxis?)null, mean: k)), ("average", NDExpr.Average(X * k, 1, (NDExpr)w + k), () => np.average(x * k, 1, w + k)), ("mean of a column-major array", NDExpr.Mean((NDExpr)np.asfortranarray(x) * k, 0), () => np.mean(np.asfortranarray(x) * k, 0)),
                             ("argmax", NDExpr.ArgMax(NDExpr.Abs(X - k)), () => np.argmax(np.abs(x - k), axis: (int?)null)), ("a clip of a row", NDExpr.Clip(X, k, (NDExpr)w + k), () => np.clip(x, (NDArray)k, w + k)),
                             ("the length of text", NDExpr.StrLen(names) * k + w, () => np.strings.str_len(names) * k + w), ("text that is chosen", NDExpr.Where(NDExpr.Equal(names, "cde"), k, (NDExpr)w * k), () => np.where(np.equal(names, "cde"), (NDArray)k, w * k)),
                             ("a search from a position", NDExpr.Find(names, "e", (int)k - 3), () => np.strings.find(names, "e", (int)k - 3)),
                         })
                {
                    Outcome(() => np.evaluate(tree)).Should().Be(Outcome(statements), "{0}, {1}", what, k);
                    Outcome(() => tree.Compile().Evaluate()).Should().Be(Outcome(statements), "{0} as a handle, {1}", what, k);
                }

                // out=, where= and dtype= on top.
                NDArray o = np.zeros(new Shape(3, 4), np.float32), expected = np.zeros(new Shape(3, 4), np.float32);
                np.evaluate(X * k - 7, @out: o, where: x > k).Should().BeSameAs(o);
                np.copyto(expected, x * k - 7, "same_kind", x > k);
                o.tobytes().Should().Equal(expected.tobytes(), "out= and where=, {0}", k);
                Outcome(() => np.evaluate(X * k, dtype: np.float32, order: 'F')).Should().Be(Outcome(() => (x * k).astype(np.float32)), "dtype=, {0}", k);
            }
        }

        /// <summary>
        ///     The loop of an optimizer, whose bias corrections change in every iteration, gives NumPy's weights.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an iteration has another's
        ///     correction.</exception>
        /// <remarks>NumPy 2.5.4: <c>x - 0.001*(x/(1-0.9**t))/(np.sqrt(x/(1-0.999**t))+1e-8)</c> for x = [.5, 1.5, 2.5].</remarks>
        [NDScoped]
        [TestMethod]
        public void AnOptimizersLoop_IsNumPys()
        {
            NDArray x = np.array(new[] { 0.5, 1.5, 2.5 });
            foreach (var (t, expected) in new (int, double[])[]
                     {
                         (1, new[] { 0.49977639320235, 1.4996127016654792, 2.4995000000001 }), (2, new[] { 0.49983360594789955, 1.4997117970476077, 2.499627931588322 }), (10, new[] { 0.4998916789671583, 1.4998123824674778, 2.499757786806984 }),
                         (100, new[] { 0.4997818109650276, 1.4996220855050764, 2.4995121144846797 }), (1000, new[] { 0.4994377257959821, 1.499026112506227, 2.4987427166500056 }),
                     })
            {
                double b1 = 1 - System.Math.Pow(0.9, t), b2 = 1 - System.Math.Pow(0.999, t);
                np.evaluate((NDExpr)x - 0.001 * ((NDExpr)x / b1) / (NDExpr.Sqrt((NDExpr)x / b2) + 1e-8)).ToArray<double>().Should().Equal(expected, "iteration {0}", t);
            }
        }
    }
}
