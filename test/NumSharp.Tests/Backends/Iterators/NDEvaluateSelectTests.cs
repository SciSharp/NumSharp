using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     <c>NDExpr.Select</c> is <c>np.select</c> and not a chain of <c>np.where</c>: one dtype promoted over all the choices
    ///     and the default, literals cast to it instead of having to fit, conditions that must be bool, and np.select's own
    ///     refusals. Each test puts the node beside np.select or beside what NumPy 2.5.4 printed.
    /// </summary>
    /// <remarks>np.select itself was compared with NumPy over 15,890 combinations of dtypes and literals before it was used as the
    ///     reference here; block C17 of the <c>evaluate.jsonl</c> corpus holds the node to NumPy directly.</remarks>
    [TestClass]
    public class NDEvaluateSelectTests
    {
        /// <summary>A pseudo-random source with a fixed seed.</summary>
        private readonly System.Random _random = new(1717);

        /// <summary>An operand of a select as an expression.</summary>
        /// <param name="operand">An array, or a C# number or bool.</param>
        /// <returns>The leaf, or null for null (an omitted default).</returns>
        /// <exception cref="ArgumentException">Another type.</exception>
        /// <remarks>Written out because a switch expression over these types is an NDArray, which would make arrays of the
        ///     literals.</remarks>
        private static NDExpr Node(object operand)
        {
            switch (operand)
            {
                case null: return null;
                case NDExpr e: return e;
                case NDArray a: return NDExpr.Arr(a);
                case bool b: return NDExpr.Const(b);
                case int i: return NDExpr.Const(i);
                case long l: return NDExpr.Const(l);
                case ulong u: return NDExpr.Const(u);
                case double d: return NDExpr.Const(d);
                case Complex c: return NDExpr.Const(c);
                case Half h: return NDExpr.Const(h);
                default: throw new ArgumentException(operand.GetType().Name, nameof(operand));
            }
        }

        /// <summary>The select of these operands as an expression.</summary>
        /// <param name="conditions">The conditions.</param>
        /// <param name="choices">The choices.</param>
        /// <param name="default">The default, or null for np.select's own.</param>
        /// <returns>The node.</returns>
        private static NDExpr Fused(object[] conditions, object[] choices, object @default)
            => NDExpr.Select(conditions.Select(Node).ToArray(), choices.Select(Node).ToArray(), Node(@default));

        /// <summary>What a call gives, as one line.</summary>
        /// <param name="call">The call.</param>
        /// <returns>The result's dtype, shape and bytes, or the exception's type and message.</returns>
        private static string Outcome(Func<NDArray> call)
        {
            try
            {
                using var r = call();
                return r.typecode == NPTypeCode.String ? $"{r.dtype} {r.ToString(false)}" : NDEvaluateSharedNodeTests.Text(r);
            }
            catch (Exception e)
            {
                return $"{e.GetType().Name}: {e.Message}";
            }
        }

        /// <summary>Compares a fused select with np.select over the same operands, the refusals included.</summary>
        /// <param name="what">The call, for the failure message.</param>
        /// <param name="conditions">The conditions: arrays.</param>
        /// <param name="choices">The choices: arrays or literals.</param>
        /// <param name="default">The default, or null for np.select's own.</param>
        /// <returns>The common outcome.</returns>
        private static string BothWays(string what, NDArray[] conditions, object[] choices, object @default = null)
        {
            string statement = Outcome(() => np.select(conditions, choices, @default));
            Outcome(() => np.evaluate(Fused(conditions, choices, @default))).Should().Be(statement, "{0}", what);
            return statement;
        }

        /// <summary>A bool array.</summary>
        /// <param name="flags">Its elements, T or F each.</param>
        /// <returns>A new array.</returns>
        private static NDArray Bools(string flags) => np.array(flags.Select(f => f == 'T').ToArray());

        /// <summary>Values that every dtype holds in its own way: a sign, a fraction and a number past a byte.</summary>
        /// <param name="dtype">The dtype.</param>
        /// <param name="from">The first value to use.</param>
        /// <param name="count">The number of elements.</param>
        /// <returns>A new array.</returns>
        private static NDArray Values(NPTypeCode dtype, int from = 0, int count = 4)
        {
            double[] values = { -5, 2.5, 200, 7, 0, -1.25, 99 };
            bool unsigned = dtype is NPTypeCode.Byte or NPTypeCode.UInt16 or NPTypeCode.UInt32 or NPTypeCode.UInt64 or NPTypeCode.Char;
            return np.array(Enumerable.Range(0, count).Select(i => values[(from + i) % values.Length])
                .Select(v => unsigned ? System.Math.Abs(v) : dtype == NPTypeCode.SByte ? v % 100 : v).ToArray()).astype(dtype);
        }

        /// <summary>The 15 dtypes.</summary>
        private static readonly NPTypeCode[] Dtypes =
        {
            NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Int32, NPTypeCode.UInt32,
            NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex,
        };

        // ---------------------------------------------------------------------
        // The dtype
        // ---------------------------------------------------------------------

        /// <summary>
        ///     The dtype is one promotion over the choices and the default: float32 for (float16, int16, uint16), where a chain of
        ///     np.where is float64.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another dtype or value.</exception>
        [NDScoped]
        [TestMethod]
        public void Dtype_IsPromotedOnce()
        {
            NDArray first = Bools("TFF"), second = Bools("FTF");
            NDArray halves = np.array(new[] { (Half)2, (Half)2, (Half)2 }), shorts = np.array(new short[] { -5, 0, 5 }), ushorts = np.array(new ushort[] { 1, 1, 1 });
            using var scope = new AssertionScope();

            // np.select([first, second], [f2, i2], u2): array([2., 0., 1.], dtype=float32)
            var selected = np.evaluate(NDExpr.Select(new NDExpr[] { first, second }, new NDExpr[] { halves, shorts }, ushorts));
            selected.typecode.Should().Be(NPTypeCode.Single);
            selected.ToArray<float>().Should().Equal(2f, 0f, 1f);

            // np.where(first, f2, np.where(second, i2, u2)): array([2., 0., 1.]), two promotions
            var chained = np.evaluate(NDExpr.Where(first, halves, NDExpr.Where(second, shorts, ushorts)));
            chained.typecode.Should().Be(NPTypeCode.Double);
            np.evaluate(NDExpr.Switch(ushorts, (first, halves), (second, shorts))).typecode.Should().Be(NPTypeCode.Double, "Switch is the chain");
        }

        /// <summary>
        ///     Every triple of a choice, a second choice and a default over the dtypes has np.select's dtype and values, in the
        ///     order they are given.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a triple that differs.</exception>
        [NDScoped]
        [TestMethod]
        public void Dtype_OverEveryTriple()
        {
            NDArray first = Bools("TFFT"), second = Bools("FTFT");
            var values = Dtypes.Select((d, i) => Values(d, i)).ToArray();
            using var scope = new AssertionScope();
            for (int a = 0; a < values.Length; a++)
                for (int b = 0; b < values.Length; b++)
                    for (int c = (a + b) % 3; c < values.Length; c += 3)
                        BothWays($"select([..], [{Dtypes[a]}, {Dtypes[b]}], {Dtypes[c]})", new[] { first, second }, new object[] { values[a], values[b] }, values[c]);
        }

        /// <summary>
        ///     Each select of an expression has its own dtype: one that is the default or a choice of another is np.select's
        ///     result there, an array of its dtype.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the dtypes of two selects are
        ///     mixed.</exception>
        [NDScoped]
        [TestMethod]
        public void Dtype_OfASelectInsideAnother()
        {
            NDArray c = Bools("TFFT"), d = Bools("FTFT");
            NDArray i2 = np.array(new short[] { -5, 0, 5, 7 }), u2 = np.array(new ushort[] { 1, 2, 3, 4 }), f2 = np.array(new[] { (Half)0.5, (Half)1.5, (Half)2.5, (Half)3.5 });
            NDExpr Select(NDExpr condition, NDExpr choice, NDExpr other) => NDExpr.Select(new[] { condition }, new[] { choice }, other);
            using var scope = new AssertionScope();

            // np.select([c], [i2], np.select([d], [u2], f2)): array([-5. ,  2. ,  2.5,  7. ], dtype=float32)
            var inner = np.evaluate(Select(c, i2, Select(d, u2, f2)));
            inner.typecode.Should().Be(NPTypeCode.Single);
            inner.ToArray<float>().Should().Equal(-5f, 2f, 2.5f, 7f);
            // np.select([c], [f2], np.select([d], [i2], u2)): array([0.5, 0. , 3. , 3.5]), float64 for the inner one is int32
            var wider = np.evaluate(Select(c, f2, Select(d, i2, u2)));
            wider.typecode.Should().Be(NPTypeCode.Double);
            wider.ToArray<double>().Should().Equal(0.5, 0, 3, 3.5);
            // and as a choice
            NDEvaluateSharedNodeTests.Text(np.evaluate(Select(c, Select(d, i2, 300), f2)))
                .Should().Be(NDEvaluateSharedNodeTests.Text(np.select(new[] { c }, new object[] { np.select(new[] { d }, new object[] { i2 }, 300) }, f2)));
        }

        // ---------------------------------------------------------------------
        // Literals
        // ---------------------------------------------------------------------

        /// <summary>
        ///     A literal is cast to the dtype: 300 is 44 beside uint8, and an int past 2^53 is rounded once on its way to a
        ///     float32. np.where packs it, which refuses the first and rounds the second twice.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another value.</exception>
        [NDScoped]
        [TestMethod]
        public void Literal_IsCast_NotPacked()
        {
            NDArray c = Bools("TFF"), d = Bools("FTF");
            NDArray u1 = np.array(new byte[] { 1, 2, 3 }), i1 = np.array(new sbyte[] { 1, 2, 3 }), f4 = np.array(new float[] { 1, 2, 3 });
            NDArray Select(NDExpr choice, NDExpr other) => np.evaluate(NDExpr.Select(new NDExpr[] { c }, new[] { choice }, other));
            using var scope = new AssertionScope();

            Select(u1, 300).ToArray<byte>().Should().Equal(1, 44, 44);                 // np.select([c], [u1], 300)
            Select(i1, -129).ToArray<sbyte>().Should().Equal(1, 127, 127);             // np.select([c], [i1], -129)
            Select(i1, ulong.MaxValue).ToArray<sbyte>().Should().Equal(1, -1, -1);     // np.select([c], [i1], 2**64 - 1)
            np.evaluate(NDExpr.Select(new NDExpr[] { c, d }, new NDExpr[] { i1, 5 }, 300)).ToArray<sbyte>().Should().Equal(1, 5, 44);

            const long Past53Bits = 1152921573326323713;
            // np.select([c], [f4], 1152921573326323713).view('u4'): [1065353216, 1568669697, 1568669697]
            Select(f4, Past53Bits).ToArray<float>().Select(BitConverter.SingleToUInt32Bits).Should().Equal(1065353216, 1568669697, 1568669697);
            // np.where(c, f4, 1152921573326323713).view('u4'): [1065353216, 1568669696, 1568669696]
            np.evaluate(NDExpr.Where(c, f4, Past53Bits)).ToArray<float>().Select(BitConverter.SingleToUInt32Bits).Should().Equal(1065353216, 1568669696, 1568669696);

            // The neighbours keep np.where's rule: a literal that does not fit is an error.
            Action where = () => np.evaluate(NDExpr.Where(c, u1, 300));
            where.Should().Throw<OverflowError>().WithMessage("Python integer 300 out of bounds for uint8");
            Action chain = () => np.evaluate(NDExpr.Switch(300, (c, u1)));
            chain.Should().Throw<OverflowError>().WithMessage("Python integer 300 out of bounds for uint8");
        }

        /// <summary>
        ///     A literal as a choice and as the default beside each dtype, and among other literals: np.select's values, dtype and
        ///     refusals, in the vector and in the scalar kernel.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a call that differs.</exception>
        [NDScoped]
        [TestMethod]
        public void Literal_BesideEveryDtype()
        {
            object[] literals =
            {
                0, 5, 300, -1, -129, 70000, 1L << 40, 9007199254740993L, 1152921573326323713L, long.MinValue, long.MaxValue, ulong.MaxValue, 1UL << 63,
                0.1, -0.0, 1e300, double.PositiveInfinity, new Complex(1, -2), true, (Half)1.5,
            };
            NDArray c = Bools("TFFT"), d = Bools("FTFT");
            using var scope = new AssertionScope();
            foreach (var dtype in Dtypes)
            {
                var x = Values(dtype);
                for (int i = 0; i < literals.Length; i++)
                {
                    BothWays($"select([c, d], [{dtype}, {dtype}], {literals[i]})", new[] { c, d }, new object[] { x, x }, literals[i]);
                    BothWays($"select([c, d], [{literals[i]}, {dtype}], {dtype})", new[] { c, d }, new object[] { literals[i], x }, x);
                    BothWays($"select([c, d], [{dtype}, {literals[i]}], {literals[(i + 5) % literals.Length]})", new[] { c, d }, new object[] { x, literals[i] },
                        literals[(i + 5) % literals.Length]);
                }
            }

            foreach (var one in literals)
                foreach (var other in literals)
                    BothWays($"select([c, d], [{one}, {other}])", new[] { c, d }, new object[] { one, other });
        }

        /// <summary>
        ///     Python integers alone are int64, whatever their size: np.select([c, d], [5, 2**64 - 1]) is [5, -1, 0].
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for uint64.</exception>
        [NDScoped]
        [TestMethod]
        public void Literals_Alone_AreInt64()
        {
            NDArray c = Bools("TFF"), d = Bools("FTF");
            var r = np.evaluate(NDExpr.Select(new NDExpr[] { c, d }, new NDExpr[] { 5, ulong.MaxValue }));
            r.typecode.Should().Be(NPTypeCode.Int64);
            r.ToArray<long>().Should().Equal(5, -1, 0);

            // A ufunc cannot pack such an integer: np.add(5, 2**64 - 1) is an OverflowError, and np.where(c, 5, 2**64 - 1) too.
            foreach (var (what, tree) in new (string, NDExpr)[]
                     {
                         ("add", NDExpr.Where(c, (NDExpr)5 + ulong.MaxValue, 0)), ("maximum", NDExpr.Where(c, NDExpr.Max(5, ulong.MaxValue), 0)),
                         ("where", NDExpr.Where(c, 5, ulong.MaxValue)),
                     })
            {
                Action act = () => np.evaluate(tree).Dispose();
                act.Should().Throw<OverflowError>("{0}", what).WithMessage("Python int too large to convert to C long");
            }

            // A comparison does not pack: np.greater(2**64 - 1, -1) is True.
            np.evaluate(NDExpr.Where(c, NDExpr.Greater(ulong.MaxValue, -1), c)).ToArray<bool>().Should().Equal(true, false, false);
            // Nor does a function of one operand, which reads it alone: np.sqrt(2**64 - 1) is 4294967296.0.
            np.evaluate(NDExpr.Where(c, NDExpr.Sqrt(ulong.MaxValue), 0.5)).ToArray<double>().Should().Equal(4294967296.0, 0.5, 0.5);
        }

        /// <summary>
        ///     The nodes that assign convert to and from decimal as astype, np.where and np.select do: an integer wraps, a value
        ///     that a decimal cannot hold is 0, and a float32 is the double it stands for.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a value that differs, or an
        ///     OverflowException.</exception>
        /// <remarks>They converted with the C# operators, as arithmetic does: <c>Cast(300m, uint8)</c> was an OverflowException
        ///     where astype gives 44, and <c>Cast(0.1f, decimal)</c> 0.1 where astype gives 0.100000001490116, or all 27 digits of the
        ///     float since .NET 11, whose conversion of a double is exact.</remarks>
        [NDScoped]
        [TestMethod]
        public void Decimal_IsConvertedAsArraysAre()
        {
            NDArray c = Bools("TF"), one = np.array(new[] { 1m, 1m });
            using var scope = new AssertionScope();
            foreach (var dtype in Dtypes)
            {
                foreach (double v in new[] { 0.1, 1.5, -2.5, 300, -1, 123456.789, 1e15 + 0.3, 1e27, 1e29, 1e300, double.NaN, double.PositiveInfinity })
                {
                    if (dtype == NPTypeCode.Decimal)
                        continue;
                    var x = np.array(new[] { 2.5, v }).astype(dtype);
                    string what = $"{dtype} {v} to decimal";
                    Outcome(() => np.evaluate(NDExpr.Cast(x, NPTypeCode.Decimal))).Should().Be(Outcome(() => x.astype(NPTypeCode.Decimal)), "{0}", what);
                    if (dtype == NPTypeCode.Complex)
                        continue;   // a complex branch decides the dtype
                    Outcome(() => np.evaluate(NDExpr.Where(c, one, x))).Should().Be(Outcome(() => np.where(c, one, x)), "where: {0}", what);
                    BothWays($"select: {what}", new[] { c }, new object[] { one }, x);
                }

                foreach (decimal v in new[] { 0.1m, 0.5m, 1.5m, -2.5m, 300m, -1m, 123456.789m, 1e10m, 1e19m, -1e19m, decimal.MaxValue, decimal.MinValue, 3.1415926535897932384626433m })
                {
                    var m = np.array(new[] { 2.5m, v });
                    Outcome(() => np.evaluate(NDExpr.Cast(m, dtype))).Should().Be(Outcome(() => m.astype(dtype)), "decimal {0} to {1}", v, dtype);
                }
            }

            np.evaluate(NDExpr.Cast(np.array(new[] { 300m }), np.uint8)).ToArray<byte>().Should().Equal(44);
            NDArray tenth = np.array(new[] { 0.1f });
            double stands = tenth.GetSingle();   // of a constant the compiler would make the decimal, by the rules of its own runtime
            np.evaluate(NDExpr.Cast(tenth, NPTypeCode.Decimal)).ToArray<decimal>().Should().Equal((decimal)stands);
        }

        // ---------------------------------------------------------------------
        // Refusals
        // ---------------------------------------------------------------------

        /// <summary>
        ///     np.select's refusals in np.select's words: a condition that is not bool with its position, an int choice beside
        ///     unsigned integers, and the arguments' own errors before both. An empty operand changes nothing.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another error or none.</exception>
        [NDScoped]
        [TestMethod]
        public void Refusals_AreNpSelects()
        {
            NDArray c = Bools("TFF"), numbers = np.array(new long[] { 1, 0, 1 }), u1 = np.array(new byte[] { 1, 2, 3 }), one = NDArray.Scalar((byte)1);
            NDArray none = np.zeros(new Shape(0), np.bool_), noBytes = np.zeros(new Shape(0), np.uint8);
            NDExpr[] List(params NDExpr[] nodes) => nodes;
            const string Array = "Cannot cast array data from dtype('int64') to dtype('uint8') according to the rule 'same_kind'";
            const string Scalar = "Cannot cast scalar from dtype('int64') to dtype('uint8') according to the rule 'same_kind'";
            using var scope = new AssertionScope();

            foreach (var (message, tree) in new[]
                     {
                         ("invalid entry 0 in condlist: should be boolean ndarray", NDExpr.Select(List(numbers), List(c), 0)),
                         ("invalid entry 1 in condlist: should be boolean ndarray", NDExpr.Select(List(c, 1), List(c, c), 0)),
                         ("invalid entry 0 in condlist: should be boolean ndarray", NDExpr.Select(List(numbers, numbers), List(c, c), 0)),
                         ("invalid entry 1 in condlist: should be boolean ndarray", NDExpr.Select(List((NDExpr)numbers > 0, numbers), List(c, c), 0)),
                         // the choices are computed before np.select looks at a condition
                         ("numpy boolean subtract, the `-` operator, is not supported, use the bitwise_xor, the `^` operator, or the logical_xor function instead.",
                             NDExpr.Select(List(numbers), List((NDExpr)c - c), 0)),
                         // and the conditions before it copies a choice
                         ("invalid entry 0 in condlist: should be boolean ndarray", NDExpr.Select(List(numbers), List(5), u1)),
                     })
            {
                Action act = () => np.evaluate(tree).Dispose();
                act.Should().Throw<TypeError>().WithMessage(message);
            }

            foreach (var (message, tree) in new[]
                     {
                         (Array, NDExpr.Select(List(c), List(5), u1)),
                         (Array, NDExpr.Select(List(c, c), List(u1, 5), 7)),
                         (Array, NDExpr.Select(List(c, true), List(one, 5), u1)),
                         (Array, NDExpr.Select(List(none), List(5), noBytes)),
                         (Array, NDExpr.Sum(NDExpr.Select(List(none), List(5), noBytes))),
                         (Array, (NDExpr)1.5 * NDExpr.Select(List(c), List(5), u1)),
                         // no choice has an axis: np.select copies from a 0-d array
                         (Scalar, NDExpr.Select(List(c), List(5), one)),
                         (Scalar, NDExpr.Select(List(c), List(5), NDExpr.Negate(one))),
                         (Scalar, NDExpr.Select(List(NDArray.Scalar(true)), List(5), one)),
                     })
            {
                Action act = () => np.evaluate(tree).Dispose();
                act.Should().Throw<InvalidCastException>().WithMessage(message);
            }

            // What same_kind allows: a value past int64 is a uint64 array, and signed or float dtypes take any int.
            BothWays("select([c], [2**64 - 1], uint8)", new[] { c }, new object[] { ulong.MaxValue }, u1).Should().StartWith("Byte (3) FF0203");
        }

        /// <summary>
        ///     The factory checks the lists as np.select does, the lengths first, and copies them: filling the caller's lists
        ///     again does not change the expression.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another error, or when the expression
        ///     follows the lists.</exception>
        [NDScoped]
        [TestMethod]
        public void Factory_ChecksAndCopiesTheLists()
        {
            NDArray c = Bools("TFF"), x = np.array(new[] { 1, 2, 3 }), y = np.array(new[] { 10, 20, 30 });
            var empty = Array.Empty<NDExpr>();
            var one = new NDExpr[] { x };
            foreach (var (message, act) in new (string, Action)[]
                     {
                         ("list of cases must be same length as list of conditions", () => NDExpr.Select(new NDExpr[] { c }, new NDExpr[] { x, y })),
                         ("list of cases must be same length as list of conditions", () => NDExpr.Select(empty, one)),
                         ("select with an empty condition list is not possible", () => NDExpr.Select(empty, empty)),
                     })
                act.Should().Throw<ValueError>().WithMessage(message);
            foreach (Action act in new Action[]
                     {
                         () => NDExpr.Select(null, one), () => NDExpr.Select(one, null), () => NDExpr.Select(new NDExpr[] { null }, one), () => NDExpr.Select(one, new NDExpr[] { null }),
                     })
                act.Should().Throw<ArgumentNullException>();

            NDExpr[] conditions = { c }, choices = { x };
            var tree = NDExpr.Select(conditions, choices, -1);
            (conditions[0], choices[0]) = (!(NDExpr)c, y);
            np.evaluate(tree).ToArray<int>().Should().Equal(1, -1, -1);
        }

        // ---------------------------------------------------------------------
        // The kernel
        // ---------------------------------------------------------------------

        /// <summary>
        ///     Selects of one to two hundred cases over lengths on both sides of a vector, a block and a part, with overlapping
        ///     conditions and choices of several dtypes: np.select's bytes. The large ones run as several kernels, whose values
        ///     must keep the one dtype.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a select that differs.</exception>
        [NDScoped]
        [TestMethod]
        public void ManyCases()
        {
            var dtypes = new[]
            {
                new[] { NPTypeCode.Single }, new[] { NPTypeCode.Double }, new[] { NPTypeCode.Int32 }, new[] { NPTypeCode.Byte }, new[] { NPTypeCode.Boolean },
                new[] { NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Half }, new[] { NPTypeCode.Double, NPTypeCode.Int64 }, new[] { NPTypeCode.Complex, NPTypeCode.Int32 },
            };
            using var scope = new AssertionScope();
            foreach (var mix in dtypes)
                foreach (int cases in new[] { 1, 2, 5, 17, 40, 200 })
                    foreach (int count in cases <= 5 ? new[] { 1, 7, 33, 2049 } : new[] { 3, 1100 })
                    {
                        var conditions = Enumerable.Range(0, cases).Select(_ => np.array(Enumerable.Range(0, count).Select(_ => _random.Next(cases + 1) == 0).ToArray())).ToArray();
                        var choices = Enumerable.Range(0, cases).Select(k => (object)Values(mix[k % mix.Length], k, count)).ToArray();
                        BothWays($"{cases} cases of {string.Join(", ", mix)} over {count}", conditions, choices, -1);
                    }
        }

        /// <summary>
        ///     Operands of every layout and of shapes that broadcast, 0-d ones and literals as conditions included.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a call that differs.</exception>
        [NDScoped]
        [TestMethod]
        public void OperandsOfEveryShape()
        {
            using var scope = new AssertionScope();
            foreach (var dtype in new[] { NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Int16, NPTypeCode.Complex })
            {
                var x = Values(dtype, 0, 3 * 40).reshape(3, 40);
                var y = Values(dtype, 3, 2 * 80)["::2"].reshape(2, 40)["0"];
                NDArray column = Bools("TFT").reshape(3, 1), row = np.array(Enumerable.Range(0, 40).Select(i => i % 3 == 0).ToArray());
                NDArray zeroD = Values(dtype, 1, 1).reshape(new Shape()), yes = NDArray.Scalar(true), no = NDArray.Scalar(false);
                foreach (var (what, view) in new[] { ("C", x), ("F", x.copy('F')), ("reversed", x["::-1, ::-1"]), ("transposed twice", x.T.copy('C').T) })
                {
                    BothWays($"{dtype} {what}: a column and a row of conditions", new[] { column, row }, new object[] { view, y }, -1);
                    BothWays($"{dtype} {what}: 0-d operands", new[] { no, row }, new object[] { view, zeroD }, y);
                    BothWays($"{dtype} {what}: a 0-d condition decides", new[] { row, yes }, new object[] { zeroD, view }, 300);
                    BothWays($"{dtype} {what}: the default is the only array of the shape", new[] { row }, new object[] { zeroD }, view);
                }

                BothWays($"{dtype}: everything 0-d", new[] { yes }, new object[] { zeroD }, 3.5);
                BothWays($"{dtype}: empty", new[] { np.zeros(new Shape(0, 3), np.bool_) }, new object[] { np.zeros(new Shape(0, 3), (DType)dtype) }, 300);
                Outcome(() => np.evaluate(NDExpr.Select(new NDExpr[] { false, true, row }, new NDExpr[] { x, y, 1 }, 2)))
                    .Should().Be(Outcome(() => np.select(new[] { no, yes, row }, new object[] { x, y, 1 }, 2)), "literal conditions");
            }
        }

        /// <summary>
        ///     A select inside a larger expression, read twice, by a statement that runs on its own (a float fmax), as an
        ///     exponent, as a bound and by reductions: what the np.* statements give.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for an expression that differs.</exception>
        [NDScoped]
        [TestMethod]
        public void InsideALargerExpression()
        {
            NDArray x = np.linspace(-3.0, 3.0, 5000), y = np.linspace(2.0, -2.0, 5000).astype(np.float32), n = np.arange(5000) % 7;
            NDArray low = x < -1.0, high = y > 0.5;
            var chosen = NDExpr.Select(new[] { (NDExpr)x < -1.0, (NDExpr)y > 0.5 }, new NDExpr[] { y, n }, 300);
            var eager = np.select(new[] { low, high }, new object[] { y, n }, 300);
            using var scope = new AssertionScope();
            foreach (var (what, tree, statements) in new (string, NDExpr, Func<NDArray>)[]
                     {
                         ("s * s + s", chosen * chosen + chosen, () => eager * eager + eager),
                         ("fmax(s, x)", NDExpr.FMax(chosen, x), () => np.fmax(eager, x)),
                         ("fmin(fmax(s, x), s)", NDExpr.FMin(NDExpr.FMax(chosen, x), chosen), () => np.fmin(np.fmax(eager, x), eager)),
                         ("x ** select(n > 3, 2, 3)", NDExpr.Power(x, NDExpr.Select(new[] { (NDExpr)n > 3 }, new NDExpr[] { 2 }, 3)),
                             () => np.power(x, np.select(new[] { n > 3 }, new object[] { 2 }, 3))),
                         ("clip(x, None, s)", NDExpr.Clip(x, null, chosen), () => np.clip(x, null, eager)),
                         ("where(s > 0, s, -s)", NDExpr.Where(chosen > 0, chosen, -chosen), () => np.where(eager > 0, eager, -eager)),
                         ("sum(s)", NDExpr.Sum(chosen), () => np.sum(eager)),
                         ("max(s * 2)", NDExpr.Max(chosen * 2), () => np.max(eager * 2)),
                         ("var(s)", NDExpr.Var(chosen), () => np.var(eager)),
                         ("average(s, weights=n)", NDExpr.Average(chosen, weights: n), () => np.average(eager, weights: n)),
                     })
                Outcome(() => np.evaluate(tree)).Should().Be(Outcome(statements), "{0}", what);
        }

        /// <summary>
        ///     A delegate in a choice is called for every element, whatever is chosen, one that reads no array once, and one that two
        ///     choices read once per element.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another number of calls.</exception>
        [NDScoped]
        [TestMethod]
        public void DelegatesInTheChoices()
        {
            int calls = 0;
            Func<double, double> tenfold = v =>
            {
                calls++;
                return v * 10;
            };
            NDArray c = Bools("TFFT"), d = Bools("FTFT"), x = np.array(new[] { 1.5, 2.5, 3.5, 4.5 }), k = NDArray.Scalar(2.0);
            NDArray Select(NDExpr first, NDExpr second, NDExpr other) => np.evaluate(NDExpr.Select(new NDExpr[] { c, d }, new[] { first, second }, other));
            using var scope = new AssertionScope();

            Select(NDExpr.Call(tenfold, (NDExpr)x), x, 0).ToArray<double>().Should().Equal(15, 2.5, 0, 45);
            calls.Should().Be(4, "NumPy computes a choice before np.select looks at the conditions");
            calls = 0;
            Select(NDExpr.Call(tenfold, (NDExpr)k), x, 0).ToArray<double>().Should().Equal(20, 2.5, 0, 20);
            calls.Should().Be(1, "f(k) is one value");
            calls = 0;
            var shared = NDExpr.Call(tenfold, (NDExpr)x);
            Select(shared, shared + 1, 0).ToArray<double>().Should().Equal(15, 26, 0, 45);
            calls.Should().Be(4, "one call per element, whose value both choices read");
        }

        /// <summary>
        ///     Selects that differ in one operand, in the order of two, or in being a chain of wheres are different programs,
        ///     whichever ran first.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when one runs another's kernel.</exception>
        [NDScoped]
        [TestMethod]
        public void Programs_TellSelectsApart()
        {
            NDArray c = Bools("TFFT"), d = Bools("FTFT"), x = np.array(new sbyte[] { 1, 2, 3, 4 }), y = np.array(new sbyte[] { 10, 20, 30, 40 });
            using var scope = new AssertionScope();
            for (int round = 0; round < 2; round++)
            {
                BothWays("select([c, d], [x, y], 0)", new[] { c, d }, new object[] { x, y }, 0);
                BothWays("select([d, c], [x, y], 0)", new[] { d, c }, new object[] { x, y }, 0);
                BothWays("select([c, d], [y, x], 0)", new[] { c, d }, new object[] { y, x }, 0);
                BothWays("select([c, d], [x, y], 1)", new[] { c, d }, new object[] { x, y }, 1);
                BothWays("select([c, d], [x, y], 257)", new[] { c, d }, new object[] { x, y }, 257);
                BothWays("select([c, d], [x, 5], y)", new[] { c, d }, new object[] { x, 5 }, y);
                BothWays("select([c], [x], y)", new[] { c }, new object[] { x }, y);
                NDEvaluateSharedNodeTests.Text(np.evaluate(NDExpr.Where(c, x, NDExpr.Where(d, y, 1)))).Should().Be("SByte (4) 01140104");
            }
        }

        /// <summary>
        ///     The other ways to run an expression: a compiled one, over arrays and with a pinned signature, and the iterator's own
        ///     API with NumPy's typing and with one dtype for every node. An embedded array has no place in the last two.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a route that differs.</exception>
        [NDScoped]
        [TestMethod]
        public void EveryRoute()
        {
            NDArray x = np.array(new[] { -1.5f, 2.5f, -3.5f, 4.5f });
            var tree = NDExpr.Select(new[] { NDExpr.Input(0) > 0 }, new[] { NDExpr.Input(0) * 2 }, 1152921573326323713);
            string expected = NDEvaluateSharedNodeTests.Text(np.select(new[] { x > 0 }, new object[] { x * 2 }, 1152921573326323713));
            using var scope = new AssertionScope();
            NDEvaluateSharedNodeTests.Text(np.evaluate(tree, new[] { x })).Should().Be(expected, "positional");
            NDEvaluateSharedNodeTests.Text(tree.Compile(NPTypeCode.Single).Evaluate(new[] { x })).Should().Be(expected, "compiled for float32");

            tree.CompileNumPy(new[] { NPTypeCode.Single }, out var resolved);
            resolved.Should().Be(NPTypeCode.Single);
            Action refused = () => NDExpr.Select(new[] { NDExpr.Input(0) > 0 }, new NDExpr[] { 5 }, NDExpr.Input(0)).CompileNumPy(new[] { NPTypeCode.Byte }, out _);
            refused.Should().Throw<InvalidCastException>().WithMessage("Cannot cast array data from dtype('int64') to dtype('uint8') according to the rule 'same_kind'");

            // One dtype for every node: the condition computes at float32 and its truth is taken, the literal is a float32.
            var output = np.empty_like(x);
            using (var iter = NDIterRef.MultiNew(2, new[] { x, output }, NDIterGlobalFlags.EXTERNAL_LOOP, NPY_ORDER.NPY_KEEPORDER, NPY_CASTING.NPY_SAFE_CASTING,
                       new[] { NDIterPerOpFlags.READONLY, NDIterPerOpFlags.WRITEONLY }))
                iter.ExecuteExpression(NDExpr.Select(new[] { NDExpr.Input(0) > 0 }, new[] { NDExpr.Input(0) * 2 }, 7), new[] { NPTypeCode.Single }, NPTypeCode.Single);
            output.ToArray<float>().Should().Equal(7, 5, 7, 9);

            Action embedded = () => NDExpr.Select(new[] { (NDExpr)x > 0 }, new NDExpr[] { x }, 7).Compile(new[] { NPTypeCode.Single }, NPTypeCode.Single, null);
            embedded.Should().Throw<InvalidOperationException>().WithMessage("ArrayNode must be bound before compilation*");
        }

        /// <summary>
        ///     A literal of the one-dtype API that its dtype cannot hold is wrapped into it, so a comparison sees the value that is
        ///     stored.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the comparison reads bits the dtype does
        ///     not have.</exception>
        /// <remarks>The kernel's stack holds a small integer in 32 bits; the literal 300 of an int8 kernel was compared as 300 and
        ///     stored as 44.</remarks>
        [NDScoped]
        [TestMethod]
        public void OneDtypeKernel_HoldsItsLiteralsInThatDtype()
        {
            NDArray x = np.array(new sbyte[] { 44, -1, 0, 100 }), output = np.zeros(new Shape(4), np.int8);
            using (var iter = NDIterRef.MultiNew(2, new[] { x, output }, NDIterGlobalFlags.EXTERNAL_LOOP, NPY_ORDER.NPY_KEEPORDER, NPY_CASTING.NPY_SAFE_CASTING,
                       new[] { NDIterPerOpFlags.READONLY, NDIterPerOpFlags.WRITEONLY }))
                iter.ExecuteExpression(NDExpr.Where(NDExpr.Equal(NDExpr.Input(0), 300), 1, NDExpr.Where(NDExpr.Equal(NDExpr.Input(0), 255), 2, 300)),
                    new[] { NPTypeCode.SByte }, NPTypeCode.SByte);
            output.ToArray<sbyte>().Should().Equal(1, 2, 44, 44);
        }

        /// <summary>A kernel whose one dtype is bool reads what NumPy's cast to bool makes of its operand: a NaN, 0.5 and a 64-bit integer
        /// whose lower half is 0 are True.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another truth value.</exception>
        /// <remarks>Regression pin (fixed 2026-12-24): every float16 was read as False, a NaN as False and a decimal without its fraction.</remarks>
        [NDScoped]
        [TestMethod]
        public void OneDtypeKernel_OfBools_TakesTheCastToBool()
        {
            using var scope = new AssertionScope();
            foreach (var dtype in Dtypes)
            {
                double large = dtype is NPTypeCode.Int64 or NPTypeCode.UInt64 ? 1L << 32 : 256;
                NDArray x = np.array(new[] { 0, -0.0, 1, 0.5, -3, large, dtype == NPTypeCode.Decimal ? 7 : double.NaN }).astype(dtype), output = np.zeros(new Shape(7), np.@bool);
                using (var iter = NDIterRef.MultiNew(2, new[] { x, output }, NDIterGlobalFlags.EXTERNAL_LOOP, NPY_ORDER.NPY_KEEPORDER, NPY_CASTING.NPY_UNSAFE_CASTING,
                           new[] { NDIterPerOpFlags.READONLY, NDIterPerOpFlags.WRITEONLY }))
                    iter.ExecuteExpression(NDExpr.Input(0), new[] { dtype }, NPTypeCode.Boolean);
                output.ToArray<bool>().Should().Equal(x.astype(np.@bool).ToArray<bool>(), "over {0}", dtype);
            }
        }

        // ---------------------------------------------------------------------
        // Text
        // ---------------------------------------------------------------------

        /// <summary>
        ///     Text among the operands makes the call np.select's own: the widest choice's dtype, a number beside text formatted,
        ///     and its refusals of a text condition and of a Python number beside text, the default 0 included.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a call that differs.</exception>
        [NDScoped]
        [TestMethod]
        public void Text_IsNpSelects()
        {
            NDArray c = Bools("TFFT"), d = Bools("FTFT"), numbers = np.array(new[] { 1, -2, 3, -4 });
            NDArray words = np.array(new[] { "a", "bcd", "ef", "g" }), wide = np.array(new[] { "0123456789", "x", "y", "z" }), none = np.array("none");
            using var scope = new AssertionScope();
            BothWays("the widest choice", new[] { c, d }, new object[] { words, wide }, none);
            BothWays("a number beside text", new[] { c, d }, new object[] { words, numbers }, none);
            BothWays("bytes", new[] { c }, new object[] { words.astype("S3") }, words.astype("S5"));
            BothWays("StringDType", new[] { c }, new object[] { words.astype("T") }, none.astype("T"));
            BothWays("the default 0", new[] { c, d }, new object[] { words, wide }).Should().StartWith("TypeError: Choicelist and default value do not have a common dtype: ");
            BothWays("a text condition", new[] { words }, new object[] { numbers }, 0).Should().Be("TypeError: invalid entry 0 in condlist: should be boolean ndarray");

            // Text elsewhere in the expression leaves the select fused: np.select([words == 'g'], [numbers], 300)
            np.evaluate(NDExpr.Select(new[] { NDExpr.Equal(words, NDExpr.Arr(np.array("g"))) }, new NDExpr[] { numbers }, 300)).ToArray<int>().Should().Equal(300, 300, 300, -4);
        }

        // ---------------------------------------------------------------------
        // A statement's own arrays
        // ---------------------------------------------------------------------

        /// <summary>
        ///     The operands np.evaluate computes for a float fmax are recognized by what they are, not by what they hold: a
        ///     column-major one beside a row, whose buffer has another shape, and one whose elements all equal the result.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the operands are compared element by
        ///     element, which throws for the first.</exception>
        [NDScoped]
        [TestMethod]
        public void StatementOperands_AreRecognizedByReference()
        {
            NDArray f = np.asfortranarray(np.arange(51.0).reshape(3, 17)), row = np.arange(17.0) * 2.0;
            using var scope = new AssertionScope();
            foreach (var (what, tree, statements) in new (string, NDExpr, Func<NDArray>)[]
                     {
                         ("fmax(where(f > 2, f, row), row)", NDExpr.FMax(NDExpr.Where((NDExpr)f > 2, f, row), row), () => np.fmax(np.where(f > 2, f, row), row)),
                         ("fmin(f + row, f - row)", NDExpr.FMin((NDExpr)f + row, (NDExpr)f - row), () => np.fmin(f + row, f - row)),
                         ("fmax(f * 2, f)", NDExpr.FMax((NDExpr)f * 2, f), () => np.fmax(f * 2.0, f)),
                         ("fmax(row + f, row) + 1", NDExpr.FMax((NDExpr)row + f, row) + 1, () => np.fmax(row + f, row) + 1.0),
                     })
                Outcome(() => np.evaluate(tree)).Should().Be(Outcome(statements), "{0}", what);
        }
    }
}
