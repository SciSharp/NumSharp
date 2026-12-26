using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime;
using System.Threading;
using System.Threading.Tasks;
using AwesomeAssertions.Execution;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     An expression has no largest size: one of thousands of nodes computes what its statements do, at the same cost per
    ///     operation as a small one. It is divided over several kernels that run block by block (<c>NDExpr.Blocks.cs</c>), each
    ///     kernel has a loop for every memory pattern it meets (<c>DirectILKernelGenerator.FusedLoop.cs</c>), and a tree deeper
    ///     than the thread's stack is compiled on a larger one (<c>NDExpr.DeepTrees.cs</c>).
    /// </summary>
    /// <remarks>The costs (the kernels' frames) are held by <c>OpenBugs.NDExpr.KernelSize.cs</c>, NumPy's values for large trees
    ///     by block C15 of the <c>evaluate.jsonl</c> corpus.</remarks>
    [TestClass]
    public class NDEvaluateLargeTreeTests
    {
        /// <summary>A result as one line: dtype, shape and bytes (<see cref="NDEvaluateSharedNodeTests.Text"/>).</summary>
        /// <param name="r">The array.</param>
        /// <param name="anyNaN">Whether NaNs with other bits count as equal.</param>
        /// <returns>The line.</returns>
        private static string Text(NDArray r, bool anyNaN = false) => NDEvaluateSharedNodeTests.Text(r, anyNaN);

        /// <summary>Evaluates with element-by-element kernels only.</summary>
        /// <param name="tree">The expression.</param>
        /// <returns>Its value.</returns>
        private static NDArray Scalar(NDExpr tree)
        {
            NDExpr.ForceScalar = true;
            try { return np.evaluate(tree); }
            finally { NDExpr.ForceScalar = false; }
        }

        /// <summary>Values that show a wrong element, a wrong lane and a lost NaN, infinity or zero sign.</summary>
        /// <param name="count">How many.</param>
        /// <param name="dtype">Their dtype.</param>
        /// <param name="seed">Another seed gives other values.</param>
        /// <returns>A one-dimensional array.</returns>
        private static NDArray Values(int count, NPTypeCode dtype, int seed)
        {
            var rng = new System.Random(seed * 7919 + count);
            double[] special = { double.NaN, double.PositiveInfinity, double.NegativeInfinity, -0.0, 0, 1 };
            bool real = dtype is NPTypeCode.Double or NPTypeCode.Single or NPTypeCode.Half or NPTypeCode.Complex;
            bool unsigned = dtype is NPTypeCode.Byte or NPTypeCode.UInt16 or NPTypeCode.UInt32 or NPTypeCode.UInt64 or NPTypeCode.Char;
            return np.array(Enumerable.Range(0, count).Select(_ => dtype == NPTypeCode.Boolean ? rng.Next(2)
                : real && rng.Next(9) == 0 ? special[rng.Next(special.Length)]
                : rng.Next(unsigned ? 0 : -9, 10) * (real ? 0.375 : 1)).ToArray()).astype(dtype);
        }

        // ---------------------------------------------------------------------
        // Values
        // ---------------------------------------------------------------------

        /// <summary>
        ///     Random expressions of 30 to 300 nodes over uniform and mixed dtypes and four layouts: the vector kernels and the
        ///     element-by-element ones give the same bytes, and the np.* statements the same values.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for an expression that computes anything
        ///     else.</exception>
        /// <remarks>Half of the operands are among the newest values, which makes long chains; the others come from anywhere, which
        ///     makes values that several parts read.</remarks>
        [NDScoped]
        [TestMethod]
        public void RandomLargeTrees_GiveTheirStatementsValues()
        {
            var rng = new System.Random(20261223);
            var operands = new[]
            {
                new[] { NPTypeCode.Double, NPTypeCode.Double, NPTypeCode.Double }, new[] { NPTypeCode.Single, NPTypeCode.Single, NPTypeCode.Single },
                new[] { NPTypeCode.Int32, NPTypeCode.Int32, NPTypeCode.Int32 }, new[] { NPTypeCode.Int64, NPTypeCode.Double, NPTypeCode.Int64 },
                new[] { NPTypeCode.Byte, NPTypeCode.Byte, NPTypeCode.Byte }, new[] { NPTypeCode.Boolean, NPTypeCode.Double, NPTypeCode.Boolean },
                new[] { NPTypeCode.Half, NPTypeCode.Half, NPTypeCode.Half }, new[] { NPTypeCode.Complex, NPTypeCode.Double, NPTypeCode.Complex },
                new[] { NPTypeCode.Int32, NPTypeCode.Double, NPTypeCode.Single }, new[] { NPTypeCode.Int16, NPTypeCode.Int16, NPTypeCode.Int32 },
            };
            string[] all = { "add", "sub", "mul", "max", "min", "less", "ge", "and", "or", "where", "where", "neg", "abs", "not", "twice", "next", "half" };
            string[] vector = { "add", "sub", "mul", "max", "min", "where", "neg", "abs", "next" };   // keep a uniform tree uniform
            using (new AssertionScope())
                for (int round = 0; round < 8; round++)
                    foreach (var dtypes in operands)
                    {
                        var leaves = dtypes.Select((dtype, k) =>
                        {
                            var flat = Values(1300, dtype, round * 10 + k);
                            return (round % 4) switch
                            {
                                0 => flat,
                                1 => flat.reshape(13, 100).copy('F'),
                                2 => k == 1 ? flat[":650"].reshape(13, 50)[":, ::-1"] : flat.reshape(13, 100)[":, ::2"],
                                _ => k == 1 ? flat[":100"] : flat.reshape(13, 100),   // a row beside two blocks
                            };
                        }).ToArray();
                        string[] ops = round % 2 == 0 && dtypes.Distinct().Count() == 1 && dtypes[0] != NPTypeCode.Complex ? vector : all;
                        var values = new List<NDArray>(leaves);
                        var nodes = new List<NDExpr>(leaves.Select(NDExpr.Arr));
                        int size = 30 + rng.Next(270);
                        while (values.Count < size)
                        {
                            int Pick() => rng.Next(2) == 0 ? values.Count - 1 - rng.Next(3) : rng.Next(values.Count);
                            string op = ops[rng.Next(ops.Length)];
                            int a = Pick(), b = Pick(), c = Pick();
                            if (op == "where" && ops == vector)
                            {
                                // Its condition is a comparison, so that the tree keeps one lane dtype.
                                values.Add(np.where(np.less(values[a], values[b]), values[c], values[a]));
                                nodes.Add(NDExpr.Where(nodes[a] < nodes[b], nodes[c], nodes[a]));
                                continue;
                            }

                            bool boolA = values[a].typecode == NPTypeCode.Boolean, boolB = values[b].typecode == NPTypeCode.Boolean;
                            if ((op == "neg" && boolA) || (op == "sub" && boolA && boolB))
                                continue;   // NumPy refuses both
                            values.Add(NDEvaluateSharedNodeTests.Statement(op, values[a], values[b], values[c]));
                            nodes.Add(NDEvaluateSharedNodeTests.Node(op, nodes[a], nodes[b], nodes[c]));
                        }

                        string what = $"round {round}, {string.Join(",", dtypes)}, {size} values";
                        using var fused = np.evaluate(nodes[^1]);
                        Text(fused, anyNaN: true).Should().Be(Text(values[^1], anyNaN: true), "as statements, {0}", what);
                        Text(Scalar(nodes[^1])).Should().Be(Text(fused), "the scalar kernels, {0}", what);
                    }
        }

        /// <summary>
        ///     Every length from 0 to 70 and every length next to a block's end, for elements of 1, 2, 4 and 8 bytes and for a
        ///     boolean result: no element is computed twice, left out or written past the end.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong element or a touched
        ///     neighbour.</exception>
        /// <remarks>The result goes into the middle of a longer array whose other elements must keep their values. The trees have 40
        ///     operations, so several kernels run; blocks hold 1,024 float64 and 2,048 smaller elements.</remarks>
        [NDScoped]
        [TestMethod]
        public void EveryLength_AroundVectorsAndBlocks()
        {
            var lengths = Enumerable.Range(0, 71).Concat(new[] { 1023, 1024, 1025, 2047, 2048, 2049, 4096, 4099 }).ToArray();
            using (new AssertionScope())
                foreach (var dtype in new[] { NPTypeCode.Double, NPTypeCode.Single, NPTypeCode.Int16, NPTypeCode.Byte })
                {
                    using var xs = Values(4100, dtype, 1);
                    using var ys = Values(4100, dtype, 2);
                    foreach (int n in lengths)
                    {
                        NDArray x = xs[$":{n}"], y = ys[$":{n}"];
                        NDExpr t = x;
                        NDArray s = x;
                        for (int i = 0; i < 20; i++)
                        {
                            t = NDExpr.Maximum(t, y) * 1 + x;
                            s = np.add(np.multiply(np.maximum(s, y), 1), x);
                        }

                        foreach (var (tree, value) in new[] { (t, s), (t > (NDExpr)y, np.greater(s, y)) })
                        {
                            using var longer = np.full(new Shape(n + 40), 7, value.dtype);
                            using var into = longer[$"20:{n + 20}"];
                            np.evaluate(tree, @out: into);
                            Text(into, anyNaN: true).Should().Be(Text(value, anyNaN: true), "{0} x {1} into {2}", n, dtype, value.dtype);
                            np.array_equal(longer[":20"], np.full(new Shape(20), 7, value.dtype)).Should().BeTrue("{0} x {1}: nothing before the first element is written", n, dtype);
                            np.array_equal(longer[$"{n + 20}:"], np.full(new Shape(20), 7, value.dtype)).Should().BeTrue("{0} x {1}: nothing after the last element is written", n, dtype);
                        }
                    }
                }
        }

        /// <summary>
        ///     One program over every combination of four inputs that are contiguous, repeat one element, skip elements or run
        ///     backwards, each combination with a contiguous and a strided output. The kernel has a loop for each pattern and must
        ///     take the right one, whatever ran before.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a combination that computes anything but
        ///     its statements' values.</exception>
        /// <remarks>4- and 8-byte elements gather their strided operands, smaller ones go element by element. The small tree is
        ///     one kernel, the large one several.</remarks>
        [NDScoped]
        [TestMethod]
        public void EveryMemoryPattern_OfOneProgram()
        {
            const int N = 77;
            var forms = new Func<NDArray, NDArray>[]
            {
                a => a[$":{N}"], a => np.broadcast_to(a["3:4"], new Shape(N)), a => a["::2"], a => a[$"{N - 1}::-1"],
            };
            using (new AssertionScope())
                foreach (var dtype in new[] { NPTypeCode.Double, NPTypeCode.Single, NPTypeCode.Int16, NPTypeCode.Byte, NPTypeCode.Half })
                {
                    var arrays = Enumerable.Range(0, 4).Select(k => Values(2 * N, dtype, k)).ToArray();
                    NDExpr a = NDExpr.Input(0), b = NDExpr.Input(1), c = NDExpr.Input(2), d = NDExpr.Input(3);
                    NDExpr small = a * b + c - d, large = small;
                    for (int i = 0; i < 12; i++)
                        large = (dtype == NPTypeCode.Half ? large - b : NDExpr.Minimum(large, b)) * a + c - d;
                    var types = Enumerable.Repeat(dtype, 4).ToArray();
                    var programs = new[] { (small, 0, small.Compile(types)), (large, 12, large.Compile(types)) };
                    // All of them with a gather and without one; a fifth for the other element sizes.
                    for (int pattern = 0; pattern < 256; pattern += dtype is NPTypeCode.Double or NPTypeCode.Int16 ? 1 : 5)
                    {
                        var x = arrays.Select((array, k) => forms[pattern >> (2 * k) & 3](array)).ToArray();
                        foreach (var (_, rounds, program) in programs)
                        {
                            var value = np.subtract(np.add(np.multiply(x[0], x[1]), x[2]), x[3]);
                            for (int i = 0; i < rounds; i++)
                                value = np.subtract(np.add(np.multiply(dtype == NPTypeCode.Half ? np.subtract(value, x[1]) : np.minimum(value, x[1]), x[0]), x[2]), x[3]);
                            string expected = Text(value, anyNaN: true);
                            Text(program.Evaluate(x), anyNaN: true).Should().Be(expected, "{0}, pattern {1}, {2} rounds", dtype, pattern, rounds);
                            using var wide = np.zeros(new Shape(N, 2), DType.From(dtype));
                            using var column = wide[":, 1"];
                            program.Evaluate(x, column);
                            Text(column, anyNaN: true).Should().Be(expected, "{0}, pattern {1}, {2} rounds, into a column", dtype, pattern, rounds);
                        }
                    }
                }
        }

        /// <summary>
        ///     The same patterns for the inputs a vector kernel does not load as they are: a boolean one becomes a mask of wider
        ///     lanes, and in a mixed-width kernel a narrow one fills half a vector.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a combination that computes anything but
        ///     its statements' values.</exception>
        [NDScoped]
        [TestMethod]
        public void EveryMemoryPattern_OfMasksAndNarrowInputs()
        {
            const int N = 77;
            var forms = new Func<NDArray, NDArray>[]
            {
                a => a[$":{N}"], a => np.broadcast_to(a["3:4"], new Shape(N)), a => a["::2"], a => a[$"{N - 1}::-1"],
            };
            var trees = new (string Text, NPTypeCode[] Types, Func<NDExpr, NDExpr, NDExpr, NDExpr> Tree, Func<NDArray, NDArray, NDArray, NDArray> Value)[]
            {
                ("where(m, f, g) * g, float64", new[] { NPTypeCode.Boolean, NPTypeCode.Double, NPTypeCode.Double }, (m, f, g) => NDExpr.Where(m, f, g) * g, (m, f, g) => np.multiply(np.where(m, f, g), g)),
                ("where(m, f, g) * g, uint8", new[] { NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.Byte }, (m, f, g) => NDExpr.Where(m, f, g) * g, (m, f, g) => np.multiply(np.where(m, f, g), g)),
                ("m & k | l", new[] { NPTypeCode.Boolean, NPTypeCode.Boolean, NPTypeCode.Boolean }, (m, k, l) => m & k | l, (m, k, l) => np.bitwise_or(np.bitwise_and(m, k), l)),
                ("i * j + f, int32 and float64", new[] { NPTypeCode.Int32, NPTypeCode.Int32, NPTypeCode.Double }, (i, j, f) => i * j + f, (i, j, f) => np.add(np.multiply(i, j), f)),
                ("where(n > k, f, 0), int64 and float64", new[] { NPTypeCode.Int64, NPTypeCode.Int64, NPTypeCode.Double }, (n, k, f) => NDExpr.Where(n > k, f, 0), (n, k, f) => np.where(np.greater(n, k), f, 0)),
            };
            using (new AssertionScope())
                foreach (var (text, types, tree, value) in trees)
                {
                    var arrays = types.Select((dtype, k) => Values(2 * N, dtype, 50 + k)).ToArray();
                    var program = tree(NDExpr.Input(0), NDExpr.Input(1), NDExpr.Input(2)).Compile(types);
                    for (int pattern = 0; pattern < 64; pattern++)
                    {
                        var x = arrays.Select((array, k) => forms[pattern >> (2 * k) & 3](array)).ToArray();
                        Text(program.Evaluate(x), anyNaN: true).Should().Be(Text(value(x[0], x[1], x[2]), anyNaN: true), "{0}, pattern {1}", text, pattern);
                    }
                }
        }

        /// <summary>
        ///     Sums of 63 to 300 arrays, some of them a row over the others' columns: more inputs than one kernel can have
        ///     (64), each read once and added in its place.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a sum that is not its
        ///     statements'.</exception>
        /// <remarks>Alternating signs and values of very different size: an input lost, doubled or added in another order changes the
        ///     last bits.</remarks>
        [NDScoped]
        [TestMethod]
        public void MoreArraysThanAKernelTakes()
        {
            var rng = new System.Random(5);
            var arrays = Enumerable.Range(0, 300).Select(k =>
            {
                double scale = System.Math.Pow(10, k % 7 - 3);
                var a = np.array(Enumerable.Range(0, 120).Select(_ => (rng.NextDouble() - 0.5) * scale).ToArray()).reshape(6, 20);
                return k % 11 == 5 ? a["2"] : k % 13 == 7 ? a[":, 3:4"] : a;
            }).ToArray();
            using (new AssertionScope())
                foreach (int count in new[] { 63, 64, 65, 66, 129, 300 })
                {
                    NDExpr sum = arrays[0];
                    NDArray value = arrays[0];
                    for (int k = 1; k < count; k++)
                    {
                        sum = k % 2 == 0 ? sum + arrays[k] : sum - arrays[k];
                        value = k % 2 == 0 ? np.add(value, arrays[k]) : np.subtract(value, arrays[k]);
                    }

                    Text(np.evaluate(sum)).Should().Be(Text(value), "a sum of {0} arrays", count);
                    Text(np.evaluate(NDExpr.Sum(sum, 0))).Should().Be(Text(np.sum(value, 0)), "its reduction, {0} arrays", count);
                }
        }

        /// <summary>
        ///     A NaN keeps its sign and payload through arithmetic with a literal, a negation, a node read twice and an integer
        ///     operand, as it does through NumPy's statements, and comes out quiet when it was signaling. An addition of two
        ///     arrays has to choose between two NaNs, and the kernels do that as NumPy does; where only one operand can be a NaN
        ///     they need not and do not.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a NaN with other bits than the
        ///     statement's.</exception>
        /// <remarks>
        ///     <para>RyuJIT computes with numbers and changes what happens to a NaN: it makes <c>c - x</c> of <c>-x + c</c>, so the
        ///     NaN never passes the negation that flips its sign, and it drops <c>x * 1</c>, <c>x / 1</c>, <c>x - 0</c> and
        ///     <c>x + -0.0</c>, so a signaling NaN stays signaling. The one of .NET 11 makes <c>-x</c> of <c>x * -1</c>, which flips
        ///     the sign of a NaN. Which of them it does depends on the runtime and on the kernel.</para>
        ///     <para>Lengths 1 to 9 and 33, so that the vector body and the scalar tail both meet every NaN. The real formulas were
        ///     also compared with NumPy 2.5.4 itself, bit for bit, on 2026-12-22.</para>
        /// </remarks>
        [NDScoped]
        [TestMethod]
        public void NaNBits_AreTheStatements()
        {
            // Quiet and signaling NaNs of both signs beside numbers, infinities and zeros, as bits: C# itself may quiet one. No
            // formula has a NaN LITERAL: beside a NaN element NumPy keeps one or the other by the element's position in the array.
            var doubles = new[] { 0x7FF8000000000001UL, 0xFFF8000000000002UL, 0x7FF0000000ABCDEFUL, 0xFFFFFFFFFFFFFFFFUL, 0x3FF0000000000000UL, 0x8000000000000000UL, 0x7FF0000000000000UL, 0xFFF0000000000000UL, 0x4008000000000000UL };
            var singles = new[] { 0x7FC00001u, 0xFFC00002u, 0x7F80ABCDu, 0xFFFFFFFFu, 0x3F800000u, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x40400000u };
            var halves = new ushort[] { 0x7E01, 0xFE02, 0x7C55, 0xFFFF, 0x3C00, 0x8000, 0x7C00, 0xFC00, 0x4200 };
            var formulas = new (string Text, Func<NDExpr, NDExpr, NDExpr, NDExpr> Tree, Func<NDArray, NDArray, NDArray, NDArray> Value)[]
            {
                ("x + 1", (x, y, i) => x + 1, (x, y, i) => np.add(x, 1)), ("1 + x", (x, y, i) => 1 + x, (x, y, i) => np.add(1, x)),
                ("x * 2", (x, y, i) => x * 2, (x, y, i) => np.multiply(x, 2)), ("2 * x", (x, y, i) => 2 * x, (x, y, i) => np.multiply(2, x)),
                ("x - 1", (x, y, i) => x - 1, (x, y, i) => np.subtract(x, 1)), ("1 - x", (x, y, i) => 1 - x, (x, y, i) => np.subtract(1, x)),
                ("-x + 1", (x, y, i) => -x + 1, (x, y, i) => np.add(np.negative(x), 1)), ("1 + -x", (x, y, i) => 1 + -x, (x, y, i) => np.add(1, np.negative(x))),
                ("1 - -x", (x, y, i) => 1 - -x, (x, y, i) => np.subtract(1, np.negative(x))), ("-x - 1", (x, y, i) => -x - 1, (x, y, i) => np.subtract(np.negative(x), 1)),
                ("-x * 2", (x, y, i) => -x * 2, (x, y, i) => np.multiply(np.negative(x), 2)), ("-(x * 2)", (x, y, i) => -(x * 2), (x, y, i) => np.negative(np.multiply(x, 2))),
                ("x * -1", (x, y, i) => x * -1, (x, y, i) => np.multiply(x, -1)), ("-1 * x", (x, y, i) => -1 * x, (x, y, i) => np.multiply(-1, x)), ("x / -1", (x, y, i) => x / -1, (x, y, i) => np.divide(x, -1)),
                ("-x / 2", (x, y, i) => -x / 2, (x, y, i) => np.divide(np.negative(x), 2)),
                ("-(x / 2)", (x, y, i) => -(x / 2), (x, y, i) => np.negative(np.divide(x, 2))), ("2 / -x", (x, y, i) => 2 / -x, (x, y, i) => np.divide(2, np.negative(x))),
                ("-(-x)", (x, y, i) => -(-x), (x, y, i) => np.negative(np.negative(x))), ("-(-x) + 1", (x, y, i) => -(-x) + 1, (x, y, i) => np.add(np.negative(np.negative(x)), 1)),
                ("-(x - 1)", (x, y, i) => -(x - 1), (x, y, i) => np.negative(np.subtract(x, 1))), ("-(x + 1)", (x, y, i) => -(x + 1), (x, y, i) => np.negative(np.add(x, 1))),
                ("x * 1", (x, y, i) => x * 1, (x, y, i) => np.multiply(x, 1)), ("1 * x", (x, y, i) => 1 * x, (x, y, i) => np.multiply(1, x)),
                ("x / 1", (x, y, i) => x / 1, (x, y, i) => np.divide(x, 1)), ("x - 0", (x, y, i) => x - 0, (x, y, i) => np.subtract(x, 0)),
                ("x + 0", (x, y, i) => x + 0, (x, y, i) => np.add(x, 0)), ("x + -0.0", (x, y, i) => x + -0.0, (x, y, i) => np.add(x, -0.0)),
                ("x + y", (x, y, i) => x + y, (x, y, i) => np.add(x, y)), ("y * x", (x, y, i) => y * x, (x, y, i) => np.multiply(y, x)),
                ("-x + y", (x, y, i) => -x + y, (x, y, i) => np.add(np.negative(x), y)), ("x + -y", (x, y, i) => x + -y, (x, y, i) => np.add(x, np.negative(y))),
                ("x - -y", (x, y, i) => x - -y, (x, y, i) => np.subtract(x, np.negative(y))), ("-x * -y", (x, y, i) => -x * -y, (x, y, i) => np.multiply(np.negative(x), np.negative(y))),
                ("x + i", (x, y, i) => x + i, (x, y, i) => np.add(x, i)), ("i * x", (x, y, i) => i * x, (x, y, i) => np.multiply(i, x)),
                ("s = x * y; s + s", (x, y, i) => { var s = x * y; return s + s; }, (x, y, i) => { var s = np.multiply(x, y); return np.add(s, s); }),
                ("s = -x; s + s", (x, y, i) => { var s = -x; return s + s; }, (x, y, i) => { var s = np.negative(x); return np.add(s, s); }),
                ("s = -x; s * s", (x, y, i) => { var s = -x; return s * s; }, (x, y, i) => { var s = np.negative(x); return np.multiply(s, s); }),
                // From here on not for complex numbers, which have no order.
                ("(x > 1) + x", (x, y, i) => (x > 1) + x, (x, y, i) => np.add(np.greater(x, 1), x)),
                ("abs(-x)", (x, y, i) => NDExpr.Abs(-x), (x, y, i) => np.abs(np.negative(x))), ("-abs(x) + 1", (x, y, i) => -NDExpr.Abs(x) + 1, (x, y, i) => np.add(np.negative(np.abs(x)), 1)),
                ("sqrt(x) * 2 - 1", (x, y, i) => NDExpr.Sqrt(x) * 2 - 1, (x, y, i) => np.subtract(np.multiply(np.sqrt(x), 2), 1)),
                ("minimum(-x, 1) + 1", (x, y, i) => NDExpr.Minimum(-x, 1) + 1, (x, y, i) => np.add(np.minimum(np.negative(x), 1), 1)),
                ("where(x > 0, -x, x) * 2", (x, y, i) => NDExpr.Where(x > 0, -x, x) * 2, (x, y, i) => np.multiply(np.where(np.greater(x, 0), np.negative(x), x), 2)),
            };
            int ordered = Array.FindIndex(formulas, f => f.Text.StartsWith("(x > 1)", StringComparison.Ordinal));
            using (new AssertionScope())
                foreach (var dtype in new[] { NPTypeCode.Double, NPTypeCode.Single, NPTypeCode.Half, NPTypeCode.Complex })
                    foreach (int n in Enumerable.Range(1, 9).Append(33))
                    {
                        // Every value beside every other as the offsets run.
                        NDArray Of(int step)
                        {
                            var at = Enumerable.Range(0, n).Select(k => k * step % 9);
                            return dtype switch
                            {
                                NPTypeCode.Double => np.array(at.Select(k => doubles[k]).ToArray()).view(np.float64),
                                NPTypeCode.Single => np.array(at.Select(k => singles[k]).ToArray()).view(np.float32),
                                NPTypeCode.Half => np.array(at.Select(k => halves[k]).ToArray()).view(np.float16),
                                _ => np.array(at.SelectMany(k => new[] { doubles[k], doubles[(k + 4) % 9] }).ToArray()).view(np.complex128),
                            };
                        }

                        NDArray x = Of(1), y = Of(4), i = np.arange(n).astype(NPTypeCode.SByte);
                        foreach (var (text, tree, value) in dtype == NPTypeCode.Complex ? formulas[..ordered] : formulas)
                        {
                            var built = tree(x, y, i);
                            string expected = Text(value(x, y, i));
                            Text(np.evaluate(built)).Should().Be(expected, "{0} over {1} {2}", text, n, dtype);
                            Text(Scalar(built)).Should().Be(expected, "{0} over {1} {2}, element by element", text, n, dtype);
                        }
                    }
        }

        /// <summary>
        ///     A comparison's mask becomes one byte per element for every element size and length: sixteen and thirty-two lanes at a
        ///     time by packing, two to eight through a table of their sign bits.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong byte.</exception>
        /// <remarks>Random data, so that all 256 combinations of eight float32 lanes come up.</remarks>
        [NDScoped]
        [TestMethod]
        public void MasksBecomeBytes_ForEveryElementSize()
        {
            using (new AssertionScope())
                foreach (var dtype in new[] { NPTypeCode.Double, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Single, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.SByte, NPTypeCode.Byte })
                {
                    using var xs = Values(8200, dtype, 3);
                    using var ys = Values(8200, dtype, 4);
                    foreach (int n in Enumerable.Range(0, 70).Append(8200))
                    {
                        NDArray x = xs[$":{n}"], y = ys[$":{n}"];
                        Text(np.evaluate((NDExpr)x < (NDExpr)y)).Should().Be(Text(np.less(x, y)), "x < y over {0} {1}", n, dtype);
                        Text(np.evaluate(NDExpr.LogicalNot(((NDExpr)x < (NDExpr)y) & ((NDExpr)x > 1)))).Should().Be(
                            Text(np.logical_not(np.logical_and(np.less(x, y), np.greater(x, 1)))), "a compound mask over {0} {1}", n, dtype);
                    }
                }
        }

        /// <summary>
        ///     The keywords of the call and the forms of an operand do not depend on how the expression is divided: 0-d operands
        ///     whose value changes between calls, <c>out=</c> that is an input or overlaps one, <c>where=</c>, and the streamed
        ///     reductions.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a value that is not its
        ///     statements'.</exception>
        [NDScoped]
        [TestMethod]
        public void KeywordsAndReductions_OfALargeTree()
        {
            using var x = Values(3000, NPTypeCode.Double, 11);
            using var y = Values(3000, NPTypeCode.Double, 12);
            using var cell = np.array(new[] { 0.5 });
            using var k = cell.reshape(new Shape());   // 0-d and writeable
            using var shift = NDArray.Scalar(3);   // int64: strong, and float64 beside the arrays
            NDExpr Tree(NDArray a, NDArray b)
            {
                NDExpr t = a;
                for (int i = 0; i < 25; i++)
                    t = t * k + b + shift;
                return t;
            }

            NDArray Value(NDArray a, NDArray b)
            {
                var s = a;
                for (int i = 0; i < 25; i++)
                    s = np.add(np.add(np.multiply(s, k), b), shift);
                return s;
            }

            using (new AssertionScope())
            {
                var kept = Tree(x, y);
                foreach (double value in new[] { 0.5, -0.25, double.NaN })
                {
                    cell.SetAtIndex(value, 0);
                    Text(np.evaluate(kept), anyNaN: true).Should().Be(Text(Value(x, y), anyNaN: true), "k = {0}, one kept tree", value);
                }

                cell.SetAtIndex(0.5, 0);
                using var same = x.copy();
                np.evaluate(Tree(same, y), @out: same);
                Text(same, anyNaN: true).Should().Be(Text(Value(x, y), anyNaN: true), "out= is an input");

                using var overlapping = x.copy();
                var expected = Value(x["1:"], y["1:"]);
                np.evaluate(Tree(overlapping["1:"], y["1:"]), @out: overlapping[":-1"]);
                Text(overlapping[":-1"], anyNaN: true).Should().Be(Text(expected, anyNaN: true), "out= overlaps an input one element on");

                using var mask = np.greater(y, 0);
                using var masked = np.full(new Shape(3000), 9.0);
                np.evaluate(kept, @out: masked, where: mask);
                Text(masked, anyNaN: true).Should().Be(Text(np.where(mask, Value(x, y), 9.0), anyNaN: true), "where=");

                var values = Value(x, y);
                foreach (var (name, reduction, of) in new (string, NDExpr, Func<NDArray, NDArray>)[]
                         {
                             ("nansum", NDExpr.Sum(NDExpr.Where(NDExpr.IsFinite(kept), kept, 0)), v => np.sum(np.where(np.isfinite(v), v, 0))),
                             ("max", NDExpr.Max(kept), v => np.max(v)), ("any", NDExpr.Any(kept > 7), v => np.any(np.greater(v, 7))),
                             ("count", NDExpr.CountNonzero(kept > 7), v => NDArray.Scalar(np.count_nonzero(np.greater(v, 7)))),
                         })
                    Text(np.evaluate(reduction), anyNaN: true).Should().Be(Text(of(values), anyNaN: true), name);
            }
        }

        // ---------------------------------------------------------------------
        // Element by element: what a branch computes is seen
        // ---------------------------------------------------------------------

        /// <summary>
        ///     In an expression large enough to be divided, a delegate still runs once per element for each place that writes it,
        ///     the branch of a <c>Where</c> included, and without arguments once per evaluation.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a call too many or too few, or for a
        ///     wrong value.</exception>
        [NDScoped]
        [TestMethod]
        public void Delegates_InALargeTree_RunOncePerElement()
        {
            using var x = np.arange(200).astype(NPTypeCode.Double) - 100;
            int branch = 0, always = 0, bare = 0;
            double InBranch(double e) { branch++; return e * 3; }
            double Always(double e) { always++; return e + 0.5; }
            double Bare() => ++bare;

            // 200 operations, element by element because of the delegates: several parts.
            NDExpr Long(NDExpr t, int turns)
            {
                for (int i = 0; i < turns; i++)
                    t = t * 0.5 + x;
                return t;
            }

            double LongValue(double t, double e, int turns)
            {
                for (int i = 0; i < turns; i++)
                    t = t * 0.5 + e;
                return t;
            }

            var chosen = NDExpr.Where((NDExpr)x > 20, Long(NDExpr.Call<double, double>(InBranch, x), 3), x);
            var elements = Long(Long(chosen, 45) + NDExpr.Call<double, double>(Always, x), 45);
            NDExprBlocksOf(elements).Should().BeTrue("the expression has more than one part");
            var tree = elements + NDExpr.Call(Bare);
            for (int evaluation = 1; evaluation <= 2; evaluation++)
            {
                branch = always = bare = 0;
                var got = np.evaluate(tree).ToArray<double>();
                using (new AssertionScope())
                {
                    branch.Should().Be(200, "np.where's arguments are computed for every element");
                    always.Should().Be(200, "once per element");
                    bare.Should().Be(1, "it reads no element, so it is one number");
                    got.Should().Equal(Enumerable.Range(-100, 200).Select(e =>
                        LongValue(LongValue(e > 20 ? LongValue(e * 3, e, 3) : e, e, 45) + (e + 0.5), e, 45) + 1), "evaluation {0}", evaluation);
                }
            }
        }

        /// <summary>
        ///     What raises in a branch raises for the elements that take the other one too, as in np.where, wherever a large expression
        ///     is cut: an integer power with a negative exponent, a decimal division by zero. An operand that is chosen before the
        ///     operation keeps it from raising, NumPy's own way.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the element that does not take the branch
        ///     raises nothing, or a chosen operand does.</exception>
        [NDScoped]
        [TestMethod]
        public void BranchesThatRaise_InALargeTree()
        {
            using var n = np.arange(-50, 50).astype(NPTypeCode.Int64);
            using var d = np.arange(-50, 50).astype(NPTypeCode.Decimal);
            NDExpr exponents = NDExpr.Mod(n, 5) * NDExpr.Where((NDExpr)n >= 0, 1, -1);
            NDExpr Power(NDExpr exponent) => NDExpr.Where((NDExpr)n >= 0, NDExpr.Power(2, exponent), -1);
            NDExpr Quotient(NDExpr divisor) => NDExpr.Where(NDExpr.NotEqual(d, 0), NDExpr.Divide(12, divisor), 7);
            using (new AssertionScope())
            {
                foreach (var (what, raising, chosen, value, message) in new (string, NDExpr, NDExpr, NDArray, string)[]
                         {
                             ("an integer power", Power(exponents), Power(NDExpr.Where((NDExpr)n >= 0, exponents, 0)),
                                 np.array(Enumerable.Range(-50, 100).Select(e => e >= 0 ? 1L << e % 5 : -1L).ToArray()), "Integers to negative integer powers are not allowed."),
                             ("a decimal quotient", Quotient(d), Quotient(NDExpr.Where(NDExpr.NotEqual(d, 0), d, 1)),
                                 np.array(Enumerable.Range(-50, 100).Select(e => e != 0 ? 12m / e : 7m).ToArray()), "Attempted to divide by zero."),
                         })
                {
                    // Terms on both sides of it, so that it lies in the middle of the cut.
                    NDExpr Long(NDExpr term)
                    {
                        var tree = term;
                        for (int i = 0; i < 120; i++)
                            tree = i % 2 == 0 ? tree + term : term - tree;
                        return tree;
                    }

                    NDArray expected = value;
                    for (int i = 0; i < 120; i++)
                        expected = i % 2 == 0 ? expected + value : value - expected;
                    np.array_equal(np.evaluate(Long(chosen)), expected).Should().BeTrue("{0} in {1} operations", what, 240);
                    foreach (var (size, tree) in new[] { ("alone", raising), ("in 240 operations", Long(raising)) })
                        new Action(() => np.evaluate(tree)).Should().Throw<Exception>("{0} {1}", what, size).WithMessage(message);
                }

                NDExpr raises = NDExpr.Power(2, n);
                for (int i = 0; i < 100; i++)
                    raises = raises + n;
                var call = () => np.evaluate(raises);
                call.Should().Throw<Exception>("every element computes this power").Which.Message.Should().Contain("negative integer powers");
            }
        }

        /// <summary>Whether an expression over embedded arrays is divided over several kernels.</summary>
        /// <param name="tree">The expression.</param>
        /// <returns>True when its kernel is a loop over parts.</returns>
        private static bool NDExprBlocksOf(NDExpr tree) => tree.GetProgram(null).Kernel.Target is NDExprBlockLoop;

        // ---------------------------------------------------------------------
        // The division itself, compiling, depth and threads
        // ---------------------------------------------------------------------

        /// <summary>
        ///     How many kernels an expression becomes: one up to twenty operations, then one for every sixteen or fewer, one for each
        ///     function computed by a polynomial, and larger parts for an expression that computes element by element. A function that
        ///     the engine computes is a part of its own beside these, and so is the polynomial of a processor with wider registers than the
        ///     kernels have.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another division.</exception>
        /// <remarks>What the measured costs rest on: a chain in one piece takes up to eleven times as long. Kernels are counted
        ///     through the program, not the process-wide cache, which other tests fill at the same time.</remarks>
        [NDScoped]
        [TestMethod]
        public void Kernels_PerExpression()
        {
            using var x = Values(16, NPTypeCode.Double, 21);
            using var f = Values(16, NPTypeCode.Single, 22);
            using var z = Values(16, NPTypeCode.Complex, 23);
            NDExpr Chain(NDExpr t, int turns, Func<NDExpr, NDExpr> turn)
            {
                for (int k = 0; k < turns; k++)
                    t = turn(t);
                return t;
            }

            bool wider = DefaultEngine.HasWiderLoop(UnaryOp.Exp, NPTypeCode.Single);
            // After the small-expression threshold, vector blocks hold 16 operations
            // and scalar blocks hold 64. Sign participates in the same block as its input.
            bool vectors = DirectILKernelGenerator.VectorBits != 0;
            int signBlocks = vectors ? 4 : 1;
            using (new AssertionScope())
                foreach (var (what, tree, kernels) in new (string, NDExpr, int)[]
                         {
                             ("20 operations", Chain(x, 10, t => t * x + 1), 1), ("22 operations", Chain(x, 11, t => t * x + 1), vectors ? 2 : 1),
                             ("32 operations", Chain(x, 16, t => t * x + 1), vectors ? 2 : 1),
                             ("48 operations", Chain(x, 24, t => t * x + 1), vectors ? 3 : 1),
                             ("2,000 operations", Chain(x, 1000, t => t * x + 1), vectors ? 125 : 32), ("one exp", NDExpr.Exp(-(NDExpr)f) * 2, wider ? 3 : 1),
                             ("four exp in a row", Chain(f, 4, t => NDExpr.Exp(-t)), wider ? 8 : DirectILKernelGenerator.NumPyFloatKernelSimdAvailable(UnaryOp.Exp, NPTypeCode.Single) ? 4 : 1),
                             ("60 operations over complex128, which has no vectors", Chain(z, 30, t => t * z + 1), 1), ("200 of them", Chain(z, 100, t => t * z + 1), 4),
                             ("a sign and 60 operations", Chain(NDExpr.Sign(x), 30, t => t * x + 1), signBlocks),
                             ("a sign in the middle of 60", Chain(NDExpr.Sign(Chain(x, 15, t => t * x + 1)), 15, t => t * x + 1), signBlocks),
                         })
                    KernelsOf(tree).Should().Be(kernels, what);
        }

        /// <summary>The number of kernels one evaluation of an expression calls per block.</summary>
        /// <param name="tree">The expression, over embedded arrays.</param>
        /// <returns>1 for an expression in one piece.</returns>
        private static int KernelsOf(NDExpr tree) => tree.GetProgram(null).Kernel.Target is NDExprBlockLoop loop ? loop.Steps.Length : 1;

        /// <summary>
        ///     The first evaluation of a new expression compiles one method, the loop for the memory it was given, and another
        ///     memory pattern one more. A kernel used to hold all its loops in one method five times the size, which took five to
        ///     forty times as long to compile.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when more methods are compiled, or when a
        ///     pattern seen before compiles again.</exception>
        /// <remarks>Counted by the runtime for this thread (<see cref="JitInfo.GetCompiledMethodCount"/>), after expressions of the
        ///     same form have warmed up the library's own code.</remarks>
        [NDScoped]
        [TestMethod]
        public void FirstEvaluation_CompilesTheLoopItNeeds()
        {
            using var x = Values(100, NPTypeCode.Double, 31);
            using var y = Values(100, NPTypeCode.Double, 32);
            using var o = np.zeros(new Shape(100), np.float64);
            var row = np.broadcast_to(y["0:1"], new Shape(100));
            var types = new[] { NPTypeCode.Double, NPTypeCode.Double };

            // The methods compiled by one evaluation. Every measured call goes through this one method, so none counts itself.
            long Compiled(CompiledExpression expression, NDArray second)
            {
                long before = JitInfo.GetCompiledMethodCount(currentThread: true);
                expression.Evaluate(new[] { x, second }, o);
                return JitInfo.GetCompiledMethodCount(currentThread: true) - before;
            }

            // Every length is a new expression. (A new number is not: NDExpr.Literals.cs.)
            CompiledExpression New(int products)
            {
                NDExpr t = NDExpr.Input(0) + NDExpr.Input(1);
                for (int i = 0; i < products; i++)
                    t = t * NDExpr.Input(1);
                return t.Compile(types);
            }

            for (int warm = 0; warm < 3; warm++)
            {
                var e = New(5 + warm);
                foreach (var second in new[] { y, row, y, row })
                    Compiled(e, second);
            }

            var fresh = New(8);
            using (new AssertionScope())
            {
                Compiled(fresh, y).Should().Be(1, "the loop over contiguous operands");
                Compiled(fresh, y).Should().Be(0, "it is kept");
                Compiled(fresh, row).Should().Be(1, "the loop over a repeating operand");
                Compiled(fresh, row).Should().Be(0, "it is kept too");
            }
        }

        /// <summary>
        ///     An expression as deep as its loop is long: 60,000 levels evaluate, kept or built anew by every call, on a thread
        ///     with a small stack, and with their own error when they have one. The recursive passes over it would need some 15 MB
        ///     of stack; before, 6,000 levels ended the process.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong value or another error.</exception>
        [NDScoped]
        [TestMethod]
        public void DeepExpressions_Evaluate()
        {
            const int Levels = 60_000;
            using var x = np.array(new[] { 1.0, -2.5, 1e-3, 7 });
            NDExpr Deep(NDExpr t, int levels)
            {
                for (int i = 0; i < levels; i++)
                    t = t * 0.999 + x;
                return t;
            }

            double[] expected = x.ToArray<double>().Select(e =>
            {
                double t = e;
                for (int i = 0; i < Levels; i++)
                    t = t * 0.999 + e;
                return t;
            }).ToArray();
            var kept = Deep(x, Levels);
            using (new AssertionScope())
            {
                np.evaluate(kept).ToArray<double>().Should().Equal(expected, "the first evaluation");
                np.evaluate(kept).ToArray<double>().Should().Equal(expected, "the kept expression");
                np.evaluate(Deep(x, Levels)).ToArray<double>().Should().Equal(expected, "the same expression built again");
                np.evaluate(NDExpr.Sum(kept)).GetDouble().Should().Be(expected.Aggregate((a, b) => a + b), "its reduction");
                // One element of exponent, which stands still: the tree is compiled again with NumPy's other power loop.
                np.evaluate(Deep(NDExpr.Power(x, np.array(new[] { 2.0 })), Levels)).ToArray<double>().Should().Equal(
                    np.evaluate(Deep(NDExpr.Square(x), Levels)).ToArray<double>(), "a power whose loop the call decides");
                Scalar(Deep(x, 20_000) * 1).ToArray<double>().Should().Equal(np.evaluate(Deep(x, 20_000) * 1).ToArray<double>(), "element by element");
                NDExpr.ForceScalar.Should().BeFalse("the large stack's thread has its own hook");

                double[] small = null;
                var thread = new Thread(() => small = np.evaluate(Deep(x, 3000)).ToArray<double>(), 256 * 1024);
                thread.Start();
                thread.Join();
                small.Should().Equal(np.evaluate(Deep(x, 3000)).ToArray<double>(), "a thread with 256 KB of stack");

                var refused = () => np.evaluate(Deep(NDExpr.BitwiseNot(x), Levels));
                refused.Should().Throw<TypeError>("float64 has no bitwise loop, at whatever depth").WithMessage("*invert*");
            }
        }

        /// <summary>
        ///     Many threads evaluate one new expression at the same moment, each over other memory: every one gets its values while
        ///     the loops are being compiled.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong value.</exception>
        /// <exception cref="AggregateException">A thread failed.</exception>
        [NDScoped]
        [TestMethod]
        public void FirstEvaluations_OnManyThreads()
        {
            using var x = Values(400, NPTypeCode.Double, 41);
            using var y = Values(400, NPTypeCode.Double, 42);
            var forms = new[] { y[":200"], np.broadcast_to(y["5:6"], new Shape(200)), y["::2"], y["199::-1"] };
            var from = x[":200"];
            for (int round = 0; round < 12; round++)
            {
                double c = 0.8103 + round * 1e-6;   // a new expression every round
                int turns = round % 3 == 0 ? 1 : 15;
                NDExpr tree = NDExpr.Input(0);
                for (int i = 0; i < turns; i++)
                    tree = tree * c + NDExpr.Input(1);
                var expected = forms.Select(form =>
                {
                    var s = from;
                    for (int i = 0; i < turns; i++)
                        s = np.add(np.multiply(s, c), form);
                    return Text(s, anyNaN: true);
                }).ToArray();
                using var gate = new ManualResetEventSlim();
                var got = new string[16];
                var tasks = Enumerable.Range(0, got.Length).Select(t => Task.Factory.StartNew(() =>
                {
                    gate.Wait();
                    got[t] = Text(np.evaluate(tree, new[] { from, forms[t % 4] }), anyNaN: true);
                }, TaskCreationOptions.LongRunning)).ToArray();
                gate.Set();
                Task.WaitAll(tasks);
                got.Should().Equal(Enumerable.Range(0, got.Length).Select(t => expected[t % 4]), "round {0}", round);
            }
        }

        /// <summary>
        ///     The raw kernels of the custom-op API take large expressions as well: the one that computes every node at the output's
        ///     dtype, and the one typed as np.evaluate is.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong element.</exception>
        /// <remarks><c>int32 / int32</c> tells the two apart: at float64 from the start in the first, and an int32 sum before the
        ///     division in the second.</remarks>
        [NDScoped]
        [TestMethod]
        public unsafe void RawKernels_OfALargeTree()
        {
            using var a = np.arange(1, 1501).astype(NPTypeCode.Int32) * 1_000_003;
            using var b = np.arange(1501, 1, -1).astype(NPTypeCode.Int32);
            using var o = np.zeros(new Shape(1500), np.float64);
            NDExpr sum = NDExpr.Input(0);
            for (int i = 0; i < 90; i++)
                sum = sum + NDExpr.Input(i % 2);
            var tree = sum / NDExpr.Input(1);
            var types = new[] { NPTypeCode.Int32, NPTypeCode.Int32 };
            double[] Run(NDInnerLoopFunc kernel)
            {
                void** at = stackalloc void*[] { a.Address, b.Address, o.Address };
                long* steps = stackalloc long[] { 4, 4, 8 };
                kernel(at, steps, 1500, null);
                return o.ToArray<double>();
            }

            var (p, q) = (a.ToArray<int>(), b.ToArray<int>());
            using (new AssertionScope())
            {
                Run(tree.Compile(types, NPTypeCode.Double, null)).Should().Equal(p.Select((e, i) => (46.0 * e + 45.0 * q[i]) / q[i]), "every node at float64");
                Run(tree.CompileNumPy(types, out var type)).Should().Equal(p.Select((e, i) => (double)unchecked(46 * e + 45 * q[i]) / q[i]), "the sum wraps at int32");
                type.Should().Be(NPTypeCode.Double);
                var past = () => (tree + NDExpr.Input(2)).Compile(types, NPTypeCode.Double, null);
                past.Should().Throw<InvalidOperationException>().WithMessage("Input(2) out of range; compile provided 2 inputs.");
            }
        }
    }
}
