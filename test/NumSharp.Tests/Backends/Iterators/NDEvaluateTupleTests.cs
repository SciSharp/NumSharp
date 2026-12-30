using System;
using System.Collections.Generic;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     np.evaluate of several expressions (NDExpr.Tuple.cs): each result is what np.evaluate gives for its expression alone, from the
    ///     arrays as they were before the call, whichever of them run in one pass.
    /// </summary>
    /// <remarks>One expression is the reference: it has tests of its own and the oracle's <c>evaluate.jsonl</c> and
    ///     <c>evaluate_statements.jsonl</c>, whose block S4 compares several with NumPy.</remarks>
    [TestClass]
    public class NDEvaluateTupleTests
    {
        [TestMethod, NDScoped]
        public void LiteralOnlyStatements_ReserveTheUnreadProgramInput()
        {
            var twice = NDExpr.Sum(NDExpr.Const(2.0));
            var tuple = new[] { twice, twice + 3.0, NDExpr.Sum(NDExpr.Const(7.0)) };
            var values = np.evaluate(tuple);
            values.Select(value => value.GetDouble(0)).Should().Equal(2.0, 5.0, 7.0);
            values.Should().OnlyContain(value => value.ndim == 0);
        }

        /// <summary>An array as text: dtype, shape, strides and bytes.</summary>
        /// <param name="r">The array.</param>
        /// <returns>The text; of an array that was released before it was handed out, one that equals no other.</returns>
        private static string Text(NDArray r)
        {
            if (r.IsDisposed)
                return "an array that was released";
            using var dense = r.copy('C');
            return $"{r.dtype} ({string.Join(",", r.shape)}) [{string.Join(",", r.shape.Select((d, i) => d == 1 ? 0 : r.strides[i]))}] {(r.typecode == NPTypeCode.String ? r.ToString(false) : Convert.ToHexString(dense.tobytes()))}";
        }

        /// <summary>Runs a call and says what came of it: its results, or the error.</summary>
        /// <param name="call">The call.</param>
        /// <returns>The text.</returns>
        private static string Outcome(Func<NDArray[]> call)
        {
            try
            {
                return string.Join("\n", call().Select(Text));
            }
            catch (Exception e)
            {
                return $"{e.GetType().Name}: {e.Message}";
            }
        }

        /// <summary>The expressions evaluated one by one.</summary>
        /// <param name="exprs">The expressions.</param>
        /// <returns>The results.</returns>
        private static NDArray[] OneByOne(NDExpr[] exprs) => exprs.Select(expr => np.evaluate(expr)).ToArray();

        /// <summary>Random expressions that share parts.</summary>
        /// <param name="rng">The source.</param>
        /// <param name="leaves">What they read.</param>
        /// <param name="count">How many.</param>
        /// <param name="statements">Whether some have a reduction, a function over whole arrays, a scan or a shift, at the root or inside.</param>
        /// <returns>The expressions.</returns>
        private static NDExpr[] Draw(System.Random rng, NDExpr[] leaves, int count, bool statements)
        {
            var pool = new List<NDExpr>(leaves);
            NDExpr Any() => pool[rng.Next(pool.Count)];
            for (int i = 0; i < 3 + count; i++)
            {
                NDExpr a = Any(), b = Any();
                pool.Add(rng.Next(statements ? 16 : 11) switch
                {
                    0 or 1 => a + b,
                    2 or 3 => a * b,
                    4 => NDExpr.Max(a, b),
                    5 => NDExpr.Where(a > b, a, b * 2),
                    6 => a * 0.5,
                    7 => NDExpr.Sqrt(NDExpr.Abs(a)),
                    8 => a / (NDExpr.Abs(b) + 1),
                    9 => NDExpr.Cast(a, np.float32) + b,
                    10 => (a >= b) * a,
                    11 => a - NDExpr.Max(b, 0, keepdims: true),
                    12 => NDExpr.Sum(a) * b,
                    13 => NDExpr.Shift(a, 1, 0, 0) + b,
                    14 => NDExpr.Scan(NDExpr.Prev * 0.5 + a, 1, 0) * b,
                    _ => NDExpr.CumSum(a, 0) + b,
                });
            }

            var exprs = new NDExpr[count];
            for (int i = 0; i < count; i++)
                exprs[i] = pool[pool.Count - 1 - rng.Next(count + 3)];
            if (statements && rng.Next(3) == 0)
                exprs[rng.Next(count)] = rng.Next(5) switch { 0 => NDExpr.Sum(Any(), 0), 1 => NDExpr.Mean(Any()), 2 => Any() * NDExpr.Shift(Any(), 1, 0), 3 => NDExpr.Scan(NDExpr.Prev + Any() * Any(), 0), _ => NDExpr.Diff(Any(), axis: 0) };
            if (rng.Next(12) == 0)
                exprs[rng.Next(count)] = leaves[0];
            if (rng.Next(12) == 0)
                exprs[rng.Next(count)] = 7;
            return exprs;
        }

        /// <summary>
        ///     Random expressions that share parts, two to five in a call, over every dtype and operands of any layout: the results, or the
        ///     refusal, of evaluating one after the other; with the pass and without it.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void EachResult_IsItsExpressionsAlone()
        {
            var rng = new System.Random(25);
            int passes = 0, refusals = 0, calls = 0;
            using var scope = new AssertionScope();
            foreach (var type in new[]
                     {
                         NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Char, NPTypeCode.Half,
                         NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex,
                     })
                for (int round = 0; round < 40; round++)
                {
                    var c = (np.arange(24) * 7 % 11).reshape(4, 6).astype(type);
                    NDArray Leaf() => rng.Next(9) switch
                    {
                        0 or 1 or 2 => c + c,
                        3 => c.copy('F'),
                        4 => (np.arange(24) * 5 % 7).reshape(6, 4).astype(type).T,
                        5 => c["::-1, ::-1"],
                        6 => np.repeat(c, 2, 1)[":, ::2"],
                        7 => round % 4 == 0 ? c["1"] : c + 1,
                        _ => round % 5 == 0 ? c["2, 3"] : c,
                    };
                    var leaves = new NDExpr[] { Leaf(), Leaf(), Leaf(), c };
                    var exprs = Draw(rng, leaves, rng.Next(2, 6), statements: round % 3 == 0);
                    string what = $"{type}, round {round}: {string.Join(" | ", exprs.Select(e => e.ToString()))}", expected = Outcome(() => OneByOne(exprs));
                    int before = NDExpr.TuplePasses;
                    Outcome(() => np.evaluate(exprs)).Should().Be(expected, "of {0}", what);
                    passes += NDExpr.TuplePasses - before;
                    NDExpr.DisableTuplePass = true;
                    try
                    {
                        Outcome(() => np.evaluate(exprs)).Should().Be(expected, "without a pass, of {0}", what);
                    }
                    finally
                    {
                        NDExpr.DisableTuplePass = false;
                    }

                    refusals += expected.Contains("Error: ") || expected.Contains("Exception: ") ? 1 : 0;
                    calls++;
                }

            passes.Should().BeGreaterThan(300, "of {0} calls", calls);
            refusals.Should().BeLessThan(80);
        }

        /// <summary>
        ///     <c>out=</c> anywhere: an operand of its own expression or of another, a part of one, shifted, reversed, the same array twice, a
        ///     dtype to cast to, a larger array. The memory afterwards is what copying the results of the untouched arrays would leave, one
        ///     expression after the other.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void Out_ReadsTheArraysAsTheyWere()
        {
            var rng = new System.Random(251);
            int passes = 0, direct = 0;
            using var scope = new AssertionScope();
            for (int round = 0; round < 1200; round++)
            {
                var type = new[] { NPTypeCode.Double, NPTypeCode.Double, NPTypeCode.Single, NPTypeCode.Int32, NPTypeCode.Half }[rng.Next(5)];
                // One buffer holds every operand and every out=, so that anything may overlap anything.
                NDArray memory = (np.arange(120) * 7 % 23).astype(type), model = memory.copy();
                NDArray View(NDArray of, int kind, int at) => kind switch
                {
                    0 or 1 or 2 => of[$"{at * 24}:{at * 24 + 24}"].reshape(4, 6),
                    3 => of[$"{at * 24 + 5}:{at * 24 + 29}"].reshape(4, 6),
                    4 => of[$"{at * 24}:{at * 24 + 24}"].reshape(4, 6)["::-1"],
                    5 => of[$"{at * 24}:{at * 24 + 24}"].reshape(6, 4).T,
                    _ => of[$"{at * 24 % 72}:{at * 24 % 72 + 48}"].reshape(4, 12)[":, ::2"],
                };

                var places = Enumerable.Range(0, 3).Select(_ => (Kind: rng.Next(round % 2 == 0 ? 3 : 7), At: rng.Next(4))).ToArray();
                NDArray[] operands = places.Select(p => View(memory, p.Kind, p.At)).ToArray(), untouched = places.Select(p => View(model, p.Kind, p.At).copy('K')).ToArray();
                int count = rng.Next(2, 5), seed = rng.Next();
                NDExpr[] Over(NDArray[] arrays) => Draw(new System.Random(seed), arrays.Select(a => (NDExpr)a).ToArray(), count, statements: round % 5 == 0);
                var results = OneByOne(Over(untouched));

                var into = new NDArray[count];
                var modelInto = new NDArray[count];
                for (int i = 0; i < count; i++)
                {
                    if (rng.Next(4) == 0 || !results[i].shape.SequenceEqual(new long[] { 4, 6 }))
                        continue;
                    if (rng.Next(3) == 0)
                    {
                        // Another dtype, or a larger array.
                        into[i] = rng.Next(2) == 0 ? np.zeros(new Shape(4, 6), np.complex128) : np.zeros(new Shape(2, 4, 6), results[i].dtype);
                        modelInto[i] = into[i].copy();
                        continue;
                    }

                    if (results[i].typecode != type)
                        continue;
                    var (kind, at) = rng.Next(3) == 0 ? (rng.Next(7), rng.Next(4)) : places[rng.Next(3)];
                    into[i] = View(memory, kind, at);
                    modelInto[i] = View(model, kind, at);
                }

                string what = $"round {round}, {type}, operands {string.Join(" ", places)}, {string.Join(" | ", Over(untouched).Select(e => e.ToString()))}";
                int before = NDExpr.TuplePasses;
                var got = np.evaluate(Over(operands), @out: into);
                passes += NDExpr.TuplePasses - before;
                for (int i = 0; i < count; i++)
                {
                    if (into[i] is null)
                    {
                        // (the layout of a fresh result is that of its operands, whose copies lie otherwise)
                        got[i].copy('C').tobytes().Should().Equal(results[i].copy('C').tobytes(), "result {0} of {1}", i, what);
                        continue;
                    }

                    got[i].Should().BeSameAs(into[i], what);
                    np.copyto(modelInto[i], results[i]);
                    if (!ReferenceEquals(into[i].@base, null) || into[i].size == 48 || into[i].typecode != type)
                        direct++;
                }

                memory.tobytes().Should().Equal(model.tobytes(), "the memory after {0}", what);
                for (int i = 0; i < count; i++)
                    if (into[i] is not null)
                        into[i].copy('C').tobytes().Should().Equal(modelInto[i].copy('C').tobytes(), "out {0} of {1}", i, what);
            }

            passes.Should().BeGreaterThan(400);
            direct.Should().BeGreaterThan(1000);
        }

        /// <summary>
        ///     A step of AdamW over the weights of a network, which have several shapes: a pass for each weight and its moments, into new arrays
        ///     and over the old ones, whatever the sizes. Two weights of one shape have nothing to do with each other and stay apart, also
        ///     when both read the learning rate.
        /// </summary>
        /// <param name="type">The dtype of the arrays.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for another byte or another number of passes.</exception>
        [NDScoped]
        [TestMethod]
        [DataRow(NPTypeCode.Single)]
        [DataRow(NPTypeCode.Double)]
        public void AStepOfManyWeights_IsAPassForEach(NPTypeCode type)
        {
            NDArray rate = np.array(1e-3).astype(type);
            using var scope = new AssertionScope();
            foreach (int size in new[] { 3, 40 })
            {
                int seed = size;
                NDArray Some(Shape shape) => ((np.arange(shape.size) * (7 + ++seed) % 101) / 37.0 - 1).astype(type).reshape(shape);
                var shapes = new[] { new Shape(2 * size, size), new Shape(size), new Shape(2 * size, size), new Shape(size, 2, 5), new Shape(1) };
                var weights = shapes.Select(shape => (G: Some(shape), M: Some(shape), V: np.abs(Some(shape)), P: Some(shape))).ToArray();
                NDExpr[] Step((NDArray G, NDArray M, NDArray V, NDArray P)[] of) => of.SelectMany(w =>
                {
                    NDExpr m = (NDExpr)w.M * 0.9f + (NDExpr)w.G * 0.1f, v = (NDExpr)w.V * 0.999f + (NDExpr)w.G * w.G * 0.001f;
                    return new[] { (NDExpr)w.P * 0.99f - rate * m / (NDExpr.Sqrt(v) + 1e-8f), m, v };
                }).ToArray();

                var expected = OneByOne(Step(weights)).Select(Text).ToArray();
                int before = NDExpr.TuplePasses, standIns = NDExpr.TupleStandIns;
                np.evaluate(Step(weights)).Select(Text).Should().Equal(expected, "new arrays, {0}", size);
                (NDExpr.TuplePasses - before).Should().Be(shapes.Length, "a pass for each weight, {0}", size);

                before = NDExpr.TuplePasses;
                var into = weights.SelectMany(w => new[] { w.P, w.M, w.V }).ToArray();
                var results = np.evaluate(Step(weights), @out: into);
                results.Select((r, i) => ReferenceEquals(r, into[i])).Should().NotContain(false);
                into.Select(Text).Should().Equal(expected, "over the old ones, {0}", size);
                (NDExpr.TuplePasses - before).Should().Be(shapes.Length);
                (NDExpr.TupleStandIns - standIns).Should().Be(0, "nothing else reads a weight's arrays");
            }

            // The groups are made once for shapes that are alike, and again for others.
            NDArray a = np.ones(new Shape(4, 3), type), b = np.ones(new Shape(3), type);
            NDExpr[] Both(NDArray x, NDArray y) => new NDExpr[] { (NDExpr)x * 2 + 1, (NDExpr)x * 3 + 1, (NDExpr)y * 2 + 1, (NDExpr)y * 3 + 1 };
            var plan = NDExpr.TupleOf(Both(a, b)).GetProgram(null, out _, out _).Tuple;
            var groups = plan.GroupsOf(new[] { 0, 0, 1, 1 });
            groups.Of.Should().Equal(0, 0, 1, 1);
            plan.GroupsOf(new[] { 0, 0, 1, 1 }).Should().BeSameAs(groups);
            plan.GroupsOf(new[] { 0, 1, 2, 2 }).Of.Should().Equal(-1, -1, 0, 0);
            plan.GroupsOf(new[] { -1, 0, 0, 0 }).Of.Should().Equal(new[] { -1, -1, 0, 0 }, "one shape alone joins nothing");
        }

        /// <summary>
        ///     Results of several shapes over arrays that several of them read, some into those arrays: every expression reads what was there
        ///     before the call, whichever pass it is in.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another byte.</exception>
        [NDScoped]
        [TestMethod]
        public void AnArrayThatALaterPassReads_IsWrittenAfterIt()
        {
            NDArray Some(int k, params long[] shape) => ((np.arange(new Shape(shape).size) * (7 + k) % 101) / 37.0 - 1).reshape(new Shape(shape));
            using var scope = new AssertionScope();
            foreach (bool readerFirst in new[] { false, true })
                foreach (int at in Enumerable.Range(0, 4))
                {
                    // Whether the row is one of the table's, and whether a third pass, of another shape, reads it once more.
                    bool view = at % 2 == 1, again = at >= 2;
                    NDArray table = Some(1, 6, 8), other = Some(2, 6, 8), row = view ? table["2, :"] : Some(3, 8), line = Some(4, 8), column = Some(5, 3, 1);
                    // The rows' results read a row of the table, or an array of their own; one of the table's goes into the table.
                    var rows = new NDExpr[] { (NDExpr)row * 2 + line, (NDExpr)row * 3 - line };
                    var tables = new NDExpr[] { (NDExpr)table * 2 + other, (NDExpr)other * 3 + 1 };
                    var exprs = (readerFirst ? rows.Concat(tables) : tables.Concat(rows)).Concat(again ? new NDExpr[] { (NDExpr)row + column, (NDExpr)row - column } : Array.Empty<NDExpr>()).ToArray();
                    var expected = OneByOne(exprs).Select(Text).ToArray();
                    int passes = NDExpr.TuplePasses, standIns = NDExpr.TupleStandIns;
                    var into = new NDArray[exprs.Length];
                    into[readerFirst ? 2 : 0] = table;
                    np.evaluate(exprs, @out: into).Select(Text).Should().Equal(expected, "readers first: {0}, a view: {1}, again: {2}", readerFirst, view, again);
                    (NDExpr.TuplePasses - passes).Should().Be(again ? 3 : 2);
                    (NDExpr.TupleStandIns - standIns).Should().Be(view && (again || !readerFirst) ? 1 : 0, "only a table that a later pass still reads waits ({0}, {1}, {2})", readerFirst, view, again);
                }
        }

        /// <summary>
        ///     Random expressions over arrays of three shapes that broadcast, some of them refused: what each gives alone, results and errors,
        ///     with passes and without.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another outcome.</exception>
        [NDScoped]
        [TestMethod]
        public void ExpressionsOfSeveralShapes_AreTheExpressionsAlone()
        {
            var rng = new System.Random(77);
            int passes = 0, refused = 0;
            for (int round = 0; round < 250; round++)
            {
                NDArray Some(params long[] shape) => ((np.arange(new Shape(shape).size) * rng.Next(1, 90) % 101) / 37.0 - 1).astype(rng.Next(3) == 0 ? np.float32 : np.float64).reshape(new Shape(shape));
                long n = rng.Next(1, 40), m = rng.Next(1, 6);
                NDExpr a = Some(m, n), b = Some(m, n), c = Some(n), d = Some(n), e = Some(m, 1), odd = Some(n + 1);
                var exprs = Draw(rng, new[] { a, b }, 2, false).Concat(Draw(rng, new[] { c, d }, 3, false)).Concat(Draw(rng, new[] { a, c, e }, 2, round % 4 == 0)).ToList();
                if (round % 5 == 0)
                    exprs.Insert(rng.Next(exprs.Count + 1), a * odd);   // which does not broadcast, unless n is 1
                var all = exprs.OrderBy(_ => rng.Next()).ToArray();
                string expected = Outcome(() => OneByOne(all));
                int before = NDExpr.TuplePasses;
                Outcome(() => np.evaluate(all)).Should().Be(expected, "round {0}: {1}", round, string.Join(" | ", all.Select(x => x.ToString())));
                passes += NDExpr.TuplePasses - before;
                if (expected.Contains("Exception"))
                    refused++;
                NDExpr.DisableTuplePass = true;
                try
                {
                    Outcome(() => np.evaluate(all)).Should().Be(expected, "one by one, round {0}", round);
                }
                finally
                {
                    NDExpr.DisableTuplePass = false;
                }
            }

            passes.Should().BeGreaterThan(300);
            refused.Should().BeGreaterThan(20);
        }

        /// <summary>
        ///     A step of AdamW: the new moments over the old ones, the weights over themselves, from one pass. Bit for bit the three
        ///     evaluations, whose last one reads the new moments.
        /// </summary>
        /// <param name="type">The dtype of the arrays.</param>
        [NDScoped]
        [TestMethod]
        [DataRow(NPTypeCode.Single)]
        [DataRow(NPTypeCode.Double)]
        public void AnOptimizerStep_IsOnePass(NPTypeCode type)
        {
            NDArray Some(int k) => ((np.arange(5000) * (7 + k) % 101) / 37.0 - 1).astype(type);
            NDArray g = Some(0), m = Some(1), v = np.abs(Some(2)), p = Some(3), m1 = m.copy(), v1 = v.copy(), p1 = p.copy();
            const float beta1 = 0.9f, beta2 = 0.999f, rate = 1e-3f, decay = 0.01f, eps = 1e-8f;
            NDExpr[] Step(NDExpr g, NDExpr m, NDExpr v, NDExpr p)
            {
                NDExpr newM = m * beta1 + g * (1 - beta1), newV = v * beta2 + g * g * (1 - beta2);
                return new[] { newM, newV, p * (1 - rate * decay) - rate * newM / (NDExpr.Sqrt(newV) + eps) };
            }

            int before = NDExpr.TuplePasses, standIns = NDExpr.TupleStandIns;
            for (int step = 0; step < 3; step++)
            {
                var results = np.evaluate(Step(g, m, v, p), @out: new[] { m, v, p });
                results[0].Should().BeSameAs(m);
                results[2].Should().BeSameAs(p);

                np.evaluate((NDExpr)m1 * beta1 + (NDExpr)g * (1 - beta1), @out: m1);
                np.evaluate((NDExpr)v1 * beta2 + (NDExpr)g * g * (1 - beta2), @out: v1);
                np.evaluate((NDExpr)p1 * (1 - rate * decay) - rate * (NDExpr)m1 / (NDExpr.Sqrt(v1) + eps), @out: p1);
            }

            (NDExpr.TuplePasses - before).Should().Be(3);
            (NDExpr.TupleStandIns - standIns).Should().Be(0, "each is written over its own array, which nothing reads any more");
            m.tobytes().Should().Equal(m1.tobytes());
            v.tobytes().Should().Equal(v1.tobytes());
            p.tobytes().Should().Equal(p1.tobytes());

            // By position, and into fresh arrays.
            NDExpr In(int i) => NDExpr.Input(i);
            var fresh = np.evaluate(Step(In(0), In(1), In(2), In(3)), new[] { g, m, v, p });
            Text(fresh[2]).Should().Be(Text(np.evaluate(Step(g, m, v, p)[2])));
            (NDExpr.TuplePasses - before).Should().Be(4);

            // The new weights first: the moments are read behind them, from where the old ones lie.
            NDArray g2 = g.copy(), expected = np.evaluate((NDExpr)g * 2);
            np.evaluate(new[] { (NDExpr)g * 2, (NDExpr)g + m }, @out: new[] { g, null })[1].tobytes().Should().Equal(np.add(g2, m).tobytes());
            g.tobytes().Should().Equal(expected.tobytes());
            (NDExpr.TupleStandIns - standIns).Should().Be(1, "g is still read when its new values are there");
        }

        /// <summary>
        ///     np.fmax and np.fmin choose between two zeros and between two NaNs by where an element stands, and a sum of an array and a 0-d
        ///     one, or one of a single element, has its NaN from one of the two: the engine's own loops do, so such an expression is not a
        ///     part of a pass, whether the results of the call have one shape or several. Neither is one that has no other to share it with.
        /// </summary>
        /// <param name="type">The dtype.</param>
        [NDScoped]
        [TestMethod]
        [DataRow(NPTypeCode.Single)]
        [DataRow(NPTypeCode.Double)]
        public void TheEnginesOwnCalls_KeepTheirBits(NPTypeCode type)
        {
            // Zeros of both signs, and NaNs that differ in a payload bit. Large enough for the allocator's 64-byte alignment, on which the
            // positions depend.
            double nan = BitConverter.Int64BitsToDouble(0x7FF8_0000_2000_0000), other = BitConverter.Int64BitsToDouble(unchecked((long)0xFFF8_0000_6000_0000));
            NDArray a = np.array(Enumerable.Range(0, 2100).Select(i => (i % 5) switch { 0 => 0.0, 1 => -0.0, 2 => nan, 3 => other, _ => i }).ToArray()).astype(type);
            NDArray b = np.array(Enumerable.Range(0, 2100).Select(i => (i % 5) switch { 0 => -0.0, 1 => 0.0, 2 => other, 3 => nan, _ => i + 0.5 }).ToArray()).astype(type);
            NDArray k = np.array(other).astype(type), one = k.reshape(1), few = np.arange(3.0).astype(type);
            NDExpr A = a, B = b;
            using var scope = new AssertionScope();
            foreach (var (expr, function) in new (NDExpr, NDArray)[]
                     {
                         (NDExpr.FMax(A, B), np.fmax(a, b)), (NDExpr.FMin(A, B), np.fmin(a, b)), (A + k, np.add(a, k)), (k + A, np.add(k, a)), (A * k, np.multiply(a, k)),
                         (A + one, np.add(a, one)), (one * A, np.multiply(one, a)), (NDExpr.Mean(A, 0, keepdims: true) * B, np.multiply(np.mean(a, 0, keepdims: true), b))
                     })
            {
                int before = NDExpr.TuplePasses;
                var results = np.evaluate(new[] { A * 2 - B, expr, A - B * 0.5 });
                Text(results[1]).Should().Be(Text(function), "of {0}", expr);
                (NDExpr.TuplePasses - before).Should().Be(1, "the others are one pass beside {0}", expr);
                np.evaluate(new[] { expr, A * 2 - B, NDExpr.Sum(A) });
                (NDExpr.TuplePasses - before).Should().Be(1, "one expression beside {0} shares a pass with nothing", expr);
                // A result of another shape: then the others are a group of their own.
                Text(np.evaluate(new[] { A * 2 - B, expr, A - B * 0.5, (NDExpr)few * 2 })[1]).Should().Be(Text(function), "of {0} beside another shape", expr);
                (NDExpr.TuplePasses - before).Should().Be(2, "the two others are a pass beside {0} and another shape", expr);
            }
        }

        /// <summary>
        ///     The kernels of a pass: one for each expression and one for each value that several of them read. The same expressions built
        ///     anew compile nothing, and neither do others that differ in their numbers.
        /// </summary>
        [DoNotParallelize]
        [NDScoped]
        [TestMethod]
        public void Programs_AreShared()
        {
            NDArray a = np.arange(300.0), b = np.arange(300.0) + 1;
            NDExpr[] Three(double k)
            {
                var shared = NDExpr.Sqrt((NDExpr)a * b + k);
                return new[] { shared * 1.375 - a, shared / b, NDExpr.Max(shared, b) * k };
            }

            np.evaluate(Three(0.3));
            int before = GeneratedDelegates.InnerLoopCount;
            np.evaluate(Three(0.3));
            np.evaluate(Three(0.7));
            GeneratedDelegates.InnerLoopCount.Should().Be(before);

            // sqrt(a * b + k), three expressions over it, and the loop that runs the four.
            NDExprProgramCache.Clear();
            var program = new TupleNode(Three(0.3)).GetProgram(null);
            var loop = (NDExprBlockLoop)program.Kernel.Target;
            loop.Steps.Length.Should().Be(4);
            Outcome(() => np.evaluate(Three(0.7))).Should().Be(Outcome(() => OneByOne(Three(0.7))));
        }

        /// <summary>
        ///     A plan names each result after its last reader, and one that an expression or the remainder reads never: what a call gives back
        ///     by it is read by nothing.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void ReadUpTo_NamesEachResultAfterItsLastReader()
        {
            var rng = new System.Random(23);
            NDArray x = (np.arange(24.0) * 7 % 11 - 5).reshape(4, 6), y = (np.arange(24.0) * 5 % 13 - 6).reshape(4, 6);
            int given = 0;
            for (int i = 0; i < 400; i++)
            {
                var program = new TupleNode(Draw(rng, new NDExpr[] { x, y }, rng.Next(2, 9), statements: true)).GetProgram(null, out var inputs, out _);
                if (program.StatementPlan is null)
                    continue;
                foreach (var plan in new[] { program.StatementPlan, program.StatementPlanFor(inputs) })
                {
                    int count = plan.Statements.Length;
                    var stays = plan.Turns.SelectMany(turn => turn.Item.Inputs).Concat(plan.Remainder.Inputs).ToHashSet();
                    var last = Enumerable.Range(0, count).Select(k => Enumerable.Range(0, count).LastOrDefault(s => plan.Statements[s].Operands.Any(operand =>
                        operand.IsComputed ? operand.Part.Inputs.Contains(plan.InputCount + k) : operand.Input == plan.InputCount + k), -1)).ToArray();
                    for (int s = 0; s < count; s++)
                        plan.ReadUpTo[s].Should().Equal(Enumerable.Range(0, count).Where(k => last[k] == s && !stays.Contains(plan.InputCount + k)), "statement {0} of list {1}", s, i);
                    given += plan.ReadUpTo.Sum(list => list.Length);
                }
            }

            given.Should().BeGreaterThan(30, "some results are read by statements alone");
        }

        /// <summary>
        ///     Whether an expression raises or calls the caller's code is found for each of several as if it were alone, though they are asked
        ///     with one set of the nodes that are known: what one of them read on the way to such a node is not known by that.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void WhatMayStop_IsFoundForEachExpression()
        {
            NDArray n = np.arange(6), x = np.arange(6.0);
            NDExpr power = NDExpr.Power(n, n), sum = (NDExpr)x + 1, call = NDExpr.Call((Func<double, double>)System.Math.Sqrt, sum);
            var bound = new TupleNode(new[] { sum * 2, power + sum, power * 2, sum * sum, call - 1, (call - 1) * power, sum - 1 }).GetProgram(null);
            var types = bound.NodeTypes();
            var known = new HashSet<NDExpr>(ReferenceEqualityComparer.Instance);
            var stops = Enumerable.Range(0, 7).Select(i => NDExprTuplePlan.MayStop(bound.Bound.OperandAt(i), types, known)).ToArray();
            stops.Should().Equal(false, true, true, false, true, true, false);
            Enumerable.Range(0, 7).Select(i => NDExprTuplePlan.MayStop(bound.Bound.OperandAt(i), types, new HashSet<NDExpr>(ReferenceEqualityComparer.Instance))).Should().Equal(stops);
        }

        /// <summary>A formula of many values that read each other, like one with its derivatives.</summary>
        /// <param name="rng">The source.</param>
        /// <param name="leaves">What it reads, numbers of at most 2: none of its values overflows.</param>
        /// <param name="values">How many values.</param>
        /// <param name="results">How many of the last ones to give.</param>
        /// <returns>Those.</returns>
        private static NDExpr[] Formula(System.Random rng, NDExpr[] leaves, int values, int results)
        {
            var pool = new List<NDExpr>(leaves);
            for (int i = 0; i < values; i++)
            {
                // Mostly recent ones, so that the formula is deep and its values are shared.
                NDExpr a = pool[System.Math.Max(0, pool.Count - 1 - rng.Next(9))], b = pool[System.Math.Max(0, pool.Count - 1 - rng.Next(9))], leaf = leaves[rng.Next(leaves.Length)];
                pool.Add(rng.Next(12) switch
                {
                    0 or 1 => a * leaf,
                    2 => a + b,
                    3 => a - leaf * (rng.Next(1, 40) * 0.07),
                    4 => a / (NDExpr.Abs(b) + 1),
                    5 => NDExpr.Exp(-NDExpr.Abs(a)),
                    6 => NDExpr.Log(NDExpr.Abs(a) + 1),
                    7 => NDExpr.Sqrt(NDExpr.Abs(b)),
                    8 => NDExpr.Where(a > b, a, leaf * 2),
                    9 => NDExpr.Tanh(a) * b,
                    10 => NDExpr.Hypot(NDExpr.Log(NDExpr.Abs(b) + 1), rng.Next(1, 9) * 0.3),   // a number that a loop of the engine reads
                    _ => NDExpr.Square(leaf) - a,
                });
            }

            return pool.Skip(pool.Count - results).ToArray();
        }

        /// <summary>
        ///     A formula with dozens of shared values is one row of kernels, those of an expression that was divided itself among them, and
        ///     its blocks have the elements that a call of a kernel is worth. Loops inside the loop over 64 elements, which this was before,
        ///     took twice as long as the arithmetic.
        /// </summary>
        /// <param name="type">The dtype used for every leaf and result.</param>
        [NDScoped]
        [TestMethod]
        [DataRow(NPTypeCode.Single)]
        [DataRow(NPTypeCode.Double)]
        public void ALargeFormula_IsOneRowOfParts(NPTypeCode type)
        {
            NDArray Some(int k) => ((np.arange(3000) * (7 + k) % 101) / 51.0 - 1).astype(type);
            var exprs = Formula(new System.Random(5), new NDExpr[] { Some(0), Some(1), Some(2), Some(3) }, 70, 6);
            var loop = (NDExprBlockLoop)new TupleNode(exprs).GetProgram(null).Kernel.Target;
            var steps = loop.Steps.ToArray();
            using var scope = new AssertionScope();
            steps.Should().NotContain(step => step.Kernel.Target is NDExprBlockLoop, "a loop inside would lay its blocks out anew for every block");
            steps.Count(step => step.Operands[^1] >= 0).Should().Be(exprs.Length, "each expression writes one output");
            steps.Count(step => step.Operands[^1] < 0).Should().BeGreaterThan(loop.BufferBytes.Length, "the intermediates reuse scratch buffers");

            // Without dedicated math loops, several functions can stay in one element kernel.
            bool doubleLoops = type == NPTypeCode.Double && Exponentials.Supported(UnaryOp.Exp, type) && Logarithms.Supported(UnaryOp.Log, type);
            if (doubleLoops || (type == NPTypeCode.Single && DirectILKernelGenerator.CanUseSimd(type)))
                steps.Length.Should().BeGreaterThan(25);
            if (doubleLoops || NumSharp.Utilities.NDHypotMath.SimdAvailable)
                steps.Count(step => step.IsEngine).Should().BeGreaterThan(doubleLoops ? 8 : 0, "the available math loops should run as separate steps");

            np.evaluate(exprs).Select(Text).Should().Equal(OneByOne(exprs).Select(Text), "every plan must preserve the results of separate calls");
            loop.BlockElements.Should().BeInRange(256, 512, "of {0} buffers", loop.BufferBytes.Length);

            // Two expressions with little between them stay in the first-level cache, which holds more of their elements than that.
            var few = (NDExprBlockLoop)new TupleNode(new[] { (NDExpr)Some(0) + 1, (NDExpr)Some(1) * 2 }).GetProgram(null).Kernel.Target;
            few.BlockElements.Should().BeGreaterThanOrEqualTo(12288 / (4 * type.SizeOf()) / 64 * 64);
        }

        /// <summary>
        ///     Large formulas over every length around a vector, a block, and the few elements that a loop of its own is for; over dense
        ///     arrays, steps, reversed ones and repeated numbers; into fresh arrays and over what they read.
        /// </summary>
        /// <param name="type">The dtype.</param>
        [NDScoped]
        [TestMethod]
        [DataRow(NPTypeCode.Single)]
        [DataRow(NPTypeCode.Double)]
        public void LargeFormulas_AreTheirExpressionsAlone(NPTypeCode type)
        {
            var rng = new System.Random(77);
            int passes = 0, inPlace = 0;
            using var scope = new AssertionScope();
            foreach (int n in new[] { 1, 2, 3, 7, 8, 9, 15, 16, 17, 25, 26, 27, 31, 63, 64, 65, 255, 383, 384, 385, 447, 448, 449, 511, 512, 513, 895, 1000, 1024, 1537, 5000 })
                for (int round = 0; round < 6; round++)
                {
                    int seed = rng.Next(), values = rng.Next(12, 70), results = rng.Next(2, 7);
                    NDArray Leaf(int k)
                    {
                        NDArray all = ((np.arange(2 * n) * (7 + k) % 101) / 51.0 - 1).astype(type);
                        return round == 0 ? all[$":{n}"].copy() : rng.Next(6) switch
                        {
                            0 or 1 or 2 => all[$":{n}"].copy(),
                            3 => all["::2"],
                            4 => all[$":{n}"].copy()["::-1"],
                            _ => np.broadcast_to(all["1:2"], new Shape(n)),
                        };
                    }

                    NDArray[] leaves = Enumerable.Range(0, 4).Select(Leaf).ToArray();
                    if (leaves.All(leaf => !leaf.Shape.IsWriteable))
                        leaves[0] = np.array(leaves[0], copy: true);
                    NDExpr[] Over() => Formula(new System.Random(seed), leaves.Select(leaf => (NDExpr)leaf).ToArray(), values, results);
                    NDArray[] expected = OneByOne(Over());
                    string what = $"{type}, {n} elements, round {round}, {values} values, seed {seed}";
                    int before = NDExpr.TuplePasses;
                    var fresh = np.evaluate(Over());
                    passes += NDExpr.TuplePasses - before;
                    for (int i = 0; i < results; i++)
                        Text(fresh[i]).Should().Be(Text(expected[i]), "result {0} of {1}", i, what);

                    // Over the arrays it reads, each at most once.
                    NDArray[] into = leaves.Where(leaf => leaf.Shape.IsWriteable).Concat(new NDArray[results]).Take(results).ToArray();
                    int standIns = NDExpr.TupleStandIns;
                    np.evaluate(Over(), @out: into);
                    inPlace += into.Count(array => array is not null) - (NDExpr.TupleStandIns - standIns);
                    for (int i = 0; i < results; i++)
                        if (into[i] is not null)
                            into[i].copy('C').tobytes().Should().Equal(expected[i].copy('C').tobytes(), "out {0} of {1}", i, what);
                }

            passes.Should().BeGreaterThan(150);
            inPlace.Should().BeGreaterThan(50, "some results are written while the rest is still computed");
        }

        /// <summary>
        ///     The loop of each part is chosen for the strides of a call and kept for the next one. Threads that evaluate one program over
        ///     arrays of different strides at the same time each get their own.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void Threads_WithOtherStrides_ShareAProgram()
        {
            const int n = 700;
            NDExpr x = NDExpr.Input(0), y = NDExpr.Input(1), long1 = x;
            for (int i = 0; i < 40; i++)
                long1 = i % 3 == 0 ? long1 * 0.5 + y : long1 - x * y;
            var exprs = new[] { long1, long1 * 2 - y, NDExpr.Sqrt(NDExpr.Abs(long1)) };
            NDArray all = (np.arange(2 * n) * 7 % 101) / 51.0 - 1;
            var layouts = new[]
            {
                new[] { all[$":{n}"].copy(), all[$"{n}:"].copy() }, new[] { all["::2"], all["1::2"] }, new[] { all[$":{n}"]["::-1"], all[$"{n}:"].copy() },
                new[] { np.broadcast_to(all["3:4"], new Shape(n)), all[$"{n}:"].copy() },
            };
            string[] expected = layouts.Select(operands => string.Join("\n", np.evaluate(exprs, operands.Select(o => o.copy()).ToArray()).Select(r => Convert.ToHexString(r.tobytes())))).ToArray();
            var wrong = new System.Collections.Concurrent.ConcurrentQueue<string>();
            var threads = Enumerable.Range(0, 6).Select(t => new System.Threading.Thread(() =>
            {
                for (int i = 0; i < 300; i++)
                {
                    int k = (i * (t + 1) + t) % layouts.Length;
                    var results = np.evaluate(exprs, layouts[k]);
                    if (string.Join("\n", results.Select(r => Convert.ToHexString(r.tobytes()))) != expected[k])
                        wrong.Enqueue($"thread {t}, turn {i}, layout {k}");
                    foreach (var result in results)
                        result.Dispose();
                }
            })).ToArray();
            foreach (var thread in threads)
                thread.Start();
            foreach (var thread in threads)
                thread.Join();
            wrong.Should().BeEmpty();
        }

        /// <summary>
        ///     Expressions that are evaluated together again and again are one tuple, which knows its program. It is theirs in that order
        ///     alone, follows arrays that change under it, and keeps nobody's arrays alive: the first expression may outlive the others.
        /// </summary>
        [DoNotParallelize]
        [NDScoped]
        [TestMethod]
        public void TheSameExpressionsAgain_AreTheSameTuple()
        {
            NDArray a = np.arange(5.0), b = np.arange(5.0) * 2;
            NDExpr sum = (NDExpr)a + b, difference = (NDExpr)a - b, product = (NDExpr)a * b;
            var exprs = new[] { sum, difference };
            NDExpr.TupleOf(exprs);
            var tuple = NDExpr.TupleOf(exprs);
            NDExpr.TupleOf(new[] { sum, difference }).Should().BeSameAs(tuple, "the array that lists them does not matter");
            NDExpr.TupleOf(new[] { sum, product }).Should().NotBeSameAs(tuple);
            NDExpr.TupleOf(new[] { sum, difference, product }).OperandCount.Should().Be(3);
            NDExpr.TupleOf(new[] { difference, sum }).OperandAt(0).Should().BeSameAs(difference);

            // Whoever changes the list afterwards changes another call.
            exprs[1] = product;
            for (int i = 0; i < 4; i++)
            {
                np.evaluate(exprs)[1].ToArray<double>().Should().Equal(0, 2, 8, 18, 32);
                np.evaluate(new[] { sum, difference })[1].ToArray<double>().Should().Equal(0, -1, -2, -3, -4);
            }

            // The same list again and again, and then with another entry in it.
            for (int i = 0; i < 3; i++)
                np.evaluate(exprs)[1].ToArray<double>().Should().Equal(0, 2, 8, 18, 32);
            exprs[1] = difference;
            np.evaluate(exprs)[1].ToArray<double>().Should().Equal(new double[] { 0, -1, -2, -3, -4 }, "the tuple of the last call was made from this very list");

            NDArray x = np.array(new[] { 1.0, 2.0 }), scale = np.array(2.0);
            NDExpr X = x, first = X * scale, second = X + scale;
            for (int i = 0; i < 3; i++)
                np.evaluate((first, second)).First.ToArray<double>().Should().Equal(2, 4);
            x[0] = 5.0;
            np.evaluate((first, second)).Second.ToArray<double>().Should().Equal(7, 4);
            x.ReplaceData(new[] { 7, 8 });   // integers from now on
            np.evaluate((first, second)).First.ToArray<double>().Should().Equal(14, 16);

            static WeakReference Drop(NDExpr kept)
            {
                var large = np.arange(1000.0);
                var dropped = (NDExpr)large * 2;
                for (int i = 0; i < 4; i++)
                    foreach (var result in np.evaluate((kept, dropped)) is var pair ? new[] { pair.First, pair.Second } : null)
                        result.Dispose();
                return new WeakReference(large);
            }

            var gone = Drop(sum);
            for (int i = 0; i < 5 && gone.IsAlive; i++)
            {
                GC.Collect();
                GC.WaitForPendingFinalizers();
            }

            gone.IsAlive.Should().BeFalse("the first expression is still there, the array of the second is nobody's");
            GC.KeepAlive(sum);
        }

        /// <summary>
        ///     A delegate's value that two expressions read is one value: it is called once an element, though each expression is evaluated by
        ///     itself. Two delegates are called one after the other, each over all elements, as NumPy's statements would.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void Delegates_AreCalledOnce()
        {
            var x = np.arange(10.0);
            var called = new List<string>();
            double F(double v)
            {
                called.Add("f");
                return v + called.Count;
            }

            double G(double v)
            {
                called.Add("g");
                return -v;
            }

            var f = NDExpr.Call((Func<double, double>)F, x);
            var (twice, sum, itself) = np.evaluate((f * 2, NDExpr.Sum(f), f));
            called.Count.Should().Be(10);
            twice.ToArray<double>().Should().Equal(itself.ToArray<double>().Select(v => v * 2));
            sum.ToArray<double>().Should().Equal(itself.ToArray<double>().Sum());

            called.Clear();
            np.evaluate((f + 1, NDExpr.Call((Func<double, double>)G, x) * x));
            string.Concat(called).Should().Be("ffffffffffgggggggggg");

            // A sum over it with an out= that others read as well is not added again in the dtype of that: it would call once more.
            called.Clear();
            NDArray total = np.array(0.0);
            NDExpr X = x, of = NDExpr.Sum(f);
            int passes = NDExpr.TuplePasses;
            var shared = np.evaluate(new[] { of, (X - of) * 2, X * of + 1 }, @out: new[] { total, null, null });
            called.Count.Should().Be(10);
            shared[0].Should().BeSameAs(total);
            shared[1].ToArray<double>().Should().Equal(x.ToArray<double>().Select(v => (v - total.ToArray<double>()[0]) * 2));
            (NDExpr.TuplePasses - passes).Should().Be(1, "the two that read it call nothing themselves");

            // One that nobody else reads is np.sum's own call: a float64 out= of float32 numbers adds in float64.
            NDArray single = (np.arange(1000) / 7.0).astype(np.float32), wide = np.array(0.0), alone = np.array(0.0);
            var halves = NDExpr.Sum(NDExpr.Call((Func<float, float>)(v => v / 2), single));
            np.evaluate(new[] { halves, (NDExpr)single * 2 }, @out: new[] { wide, null });
            np.evaluate(halves, @out: alone);
            wide.ToArray<double>()[0].Should().Be(alone.ToArray<double>()[0]).And.NotBe((double)np.evaluate(halves).ToArray<float>()[0]);

            called.Clear();
            var words = np.array(new[] { "ab", "c", "", "def", "g", "h", "i", "jk", "l", "m" });
            var (length, product) = np.evaluate((NDExpr.StrLen(words) + f, f * 3));
            called.Count.Should().Be(10, "beside an expression over text too");
            product.ToArray<double>().Zip(length.ToArray<double>(), (p, l) => l - p / 3).Should().OnlyContain(d => System.Math.Abs(d - System.Math.Round(d)) < 1e-9);
        }

        /// <summary>
        ///     The order of NumPy's statements shows where they run the caller's code, and where more than one is refused: an expression is
        ///     computed before the first statement of the next. One that waits for the pass is refused before the ones behind it all the same.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void Order_IsThatOfTheExpressions()
        {
            NDArray x = np.arange(3.0), nothing = np.zeros(0), five = np.arange(5.0), whole = np.zeros(3, np.int32), base2 = np.array(new[] { 2, 2 }), minus = np.array(new[] { 1, -1 });
            NDExpr X = x, None = nothing, power = NDExpr.Power((NDExpr)base2, minus);
            var called = new List<string>();
            NDExpr Named(string name) => NDExpr.Call((Func<double, double>)(v =>
            {
                called.Add(name);
                return v + 1;
            }), x);
            NDExpr f = Named("f"), g = Named("g"), h = Named("h");
            using var scope = new AssertionScope();
            foreach (var (calls, exprs) in new (string, NDExpr[])[]
                     {
                         ("fffggg", new[] { f * 2, X - NDExpr.Sum(g) }), ("gggfff", new[] { X - NDExpr.Sum(g), f * 2 }), ("fffggghhh", new[] { f + 1, g * 2, g + 1, NDExpr.Max(h) }),
                         ("fffggghhh", new[] { X * 2, NDExpr.CumSum(f), X + 1, NDExpr.FMax(g, X) * g, NDExpr.Mean(h) }), ("fff", new[] { f, f, f * 2 }), ("ggghhhfff", new[] { NDExpr.Sum(g) + h, NDExpr.Sum(g), f }),
                     })
            {
                called.Clear();
                np.evaluate(exprs);
                string.Concat(called).Should().Be(calls, "of {0}", string.Join(" | ", exprs.Select(e => e.ToString())));
            }

            foreach (var (first, exprs, into) in new (int, NDExpr[], NDArray)[]
                     {
                         (0, new[] { NDExpr.ArgMax(None), NDExpr.Where(None > 1, NDExpr.Max(None), None) }, null), (0, new[] { X - NDExpr.Max(None), NDExpr.ArgMax(None) }, null),
                         (0, new[] { X * 0.5, X - NDExpr.Max(None) }, whole), (0, new[] { X * 0.5, NDExpr.Max(None), X + five }, whole), (1, new[] { X * 2, X + five, X - NDExpr.Max(None) }, null),
                         (1, new[] { X * 2, X - NDExpr.Max(None), X + five }, null), (0, new[] { power, base2 - NDExpr.Max(None) }, null), (0, new[] { base2 - NDExpr.Max(None), power }, null),
                         (1, new[] { X - NDExpr.Mean(x), power, X + five }, null), (1, new[] { X - NDExpr.Mean(x), X * five - NDExpr.Mean(x), power }, null), (2, new[] { X - NDExpr.Mean(x), X, NDExpr.Sum(X, 3) * X }, null),
                         (0, new[] { X, X - NDExpr.Mean(x), X - NDExpr.Max(None) }, np.zeros(2)),
                     })
                Outcome(() => np.evaluate(exprs, @out: into is null ? null : new[] { into }.Concat(new NDArray[exprs.Length - 1]).ToArray()))
                    .Should().Be(Outcome(() => new[] { np.evaluate(exprs[first], @out: into) }), "of {0}", string.Join(" | ", exprs.Select(e => e.ToString())));
        }

        /// <summary>
        ///     An expression that stands in the tuple twice is computed once and answers twice, each time as it would alone: beside an
        ///     <c>out=</c> of another memory order the fresh result has its own.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void TheSameExpressionTwice_HasTwoResults()
        {
            NDArray x = np.arange(12.0).reshape(3, 4), columns = np.zeros(new Shape(3, 4)).copy('F'), upsideDown = np.zeros(new Shape(3, 4));
            int calls = 0;
            NDExpr X = x, doubled = X * 2 + 1, spread = NDExpr.Std(NDExpr.Call((Func<double, double>)(v =>
            {
                calls++;
                return v;
            }), x), 0);
            string alone = Text(np.evaluate(doubled));
            var results = np.evaluate(new[] { doubled, X - 1, doubled, doubled }, @out: new[] { columns, null, null, upsideDown["::-1"] });
            results[0].Should().BeSameAs(columns);
            Text(results[2]).Should().Be(alone);
            columns.copy('C').tobytes().Should().Equal(results[2].tobytes());
            upsideDown["::-1"].copy('C').tobytes().Should().Equal(results[2].tobytes());

            var total = NDExpr.Sum(X, 1);
            foreach (var expr in new[] { spread, total, NDExpr.CumSum(X, 0), X, NDExpr.FMax(X, 3.0), X - NDExpr.Mean(X, 0) })
            {
                var (first, second) = np.evaluate((expr, expr));
                Text(first).Should().Be(Text(second)).And.Be(Text(np.evaluate(expr)));
                np.shares_memory(first, second).Should().BeFalse("of {0}", expr);
            }

            calls.Should().Be(24, "12 elements for the two and 12 for the one alone");

            // Beside an expression that reads it: the array is there, for one of the two. An array of the caller's is never a result, and
            // neither is np.diff(x, 0), which is x.
            NDArray owner = x.copy();   // (x is a view of what np.arange made)
            NDExpr own = owner, mean = NDExpr.Mean(X, 0), same = NDExpr.Diff(X, 0), ownSame = NDExpr.Diff(own, 0);
            foreach (var (one, reader) in new[] { (mean, X - mean), (total, total * 2), (same, same * 2), (ownSame, ownSame * 2), (X, X - mean), (own, own - mean), (X, X - NDExpr.Sum(X) * mean) })
            {
                var three = np.evaluate(new[] { one, one, reader });
                Text(three[0]).Should().Be(Text(three[1])).And.Be(Text(np.evaluate(one)));
                Text(three[2]).Should().Be(Text(np.evaluate(reader)));
                foreach (var (a, b) in new[] { (three[0], three[1]), (three[0], x), (three[1], x), (three[0], owner), (three[1], owner) })
                    np.shares_memory(a, b).Should().BeFalse("of {0} beside {1}", one, reader);
            }
        }

        /// <summary>
        ///     A reduction that is one of the expressions and part of another is evaluated once, and its result is the caller's array. Its
        ///     <c>out=</c> follows its function's rule: np.sum adds float32 in float64 for a float64 one.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void Reductions_AreShared()
        {
            var x = (np.arange(12.0) + 0.1).reshape(3, 4);
            int calls = 0;
            var counted = NDExpr.Call((Func<double, double>)(v =>
            {
                calls++;
                return v * 2;
            }), x);
            var total = NDExpr.Sum(counted, 1, keepdims: true);
            var (sums, share) = np.evaluate((total, x / total));
            calls.Should().Be(12);
            Text(sums).Should().Be(Text(np.sum(x * 2, 1, keepdims: true)));
            Text(share).Should().Be(Text(np.divide(x, np.sum(x * 2, 1, keepdims: true))));
            sums[0, 0] = 5.0;   // an array of the caller's own

            var single = (np.arange(1000) / 7.0).astype(np.float32);
            var s = NDExpr.Sum(single);
            NDArray wide = np.array(0.0);
            var results = np.evaluate(new[] { s, (NDExpr)single - s, NDExpr.CumSum(single) }, @out: new[] { wide, null, null });
            results[0].Should().BeSameAs(wide);
            wide.ToArray<double>()[0].Should().Be(np.sum(single, @out: np.array(0.0)).ToArray<double>()[0], "np.sum(single, out=float64) adds in float64").And.NotBe((double)np.sum(single).ToArray<float>()[0]);
            Text(results[1]).Should().Be(Text(np.subtract(single, np.sum(single))));
            Text(results[2]).Should().Be(Text(np.cumsum(single)));
        }

        /// <summary>
        ///     Pairs and triples come back as they went in; the two parts of np.divmod are the two of np.divmod.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void PairsAndTriples_AreNamed()
        {
            NDArray a = np.array(new[] { 7, -7, 9, 0 }), b = np.array(new[] { 2, 2, -4, 5 });
            var pair = np.evaluate(NDExpr.Divmod(a, b));
            pair.First.ToArray<int>().Should().Equal(np.floor_divide(a, b).ToArray<int>());
            pair.Second.ToArray<int>().Should().Equal(np.remainder(a, b).ToArray<int>());

            var (low, high) = np.evaluate((NDExpr.Min(a), NDExpr.Max(a)));
            (low.GetInt32(), high.GetInt32()).Should().Be((-7, 9));

            NDArray difference = np.zeros(4, np.int32);
            var (sum, into, product) = np.evaluate((NDExpr.Input(0) + NDExpr.Input(1), NDExpr.Input(0) - NDExpr.Input(1), NDExpr.Input(1) * 3), new[] { a, b }, new[] { null, difference, null });
            into.Should().BeSameAs(difference);
            sum.ToArray<int>().Should().Equal(9, -5, 5, 5);
            difference.ToArray<int>().Should().Equal(5, -9, 13, -5);
            product.ToArray<int>().Should().Equal(6, 6, -12, 15);

            // Two arrays swapped, which two evaluations cannot do.
            np.evaluate((b, a), @out: new[] { a, b });
            a.ToArray<int>().Should().Equal(2, 2, -4, 5);
            b.ToArray<int>().Should().Equal(7, -7, 9, 0);
        }

        /// <summary>
        ///     What a call refuses: a list of <c>out=</c> of another length, a read-only one, null, leaves of both kinds, disposed arrays. The
        ///     refusal of an expression is the one it has alone, the first expression's before the second's.
        /// </summary>
        [NDScoped]
        [TestMethod]
        public void Refusals_AreTheExpressions()
        {
            NDArray x = np.arange(6.0).reshape(2, 3), five = np.arange(5.0);
            NDExpr X = x;
            var readOnly = np.broadcast_to(np.array(0.0), new Shape(2, 3));
            using var scope = new AssertionScope();
            ((Action)(() => np.evaluate(new[] { X, X + 1 }, @out: new NDArray[1]))).Should().Throw<ValueError>().WithMessage("*2 expressions, 1 entries*");
            ((Action)(() => np.evaluate(new[] { X, X + 1 }, @out: new[] { null, readOnly }))).Should().Throw<ValueError>().WithMessage("output array is read-only");
            ((Action)(() => np.evaluate((NDExpr[])null))).Should().Throw<ArgumentNullException>();
            ((Action)(() => np.evaluate(new[] { X, null }))).Should().Throw<ArgumentNullException>();
            ((Action)(() => np.evaluate((X, NDExpr.Input(0))))).Should().Throw<ArgumentException>("the second has no operand list");
            ((Action)(() => np.evaluate((NDExpr.Input(0), NDExpr.Input(2)), new[] { x, x }))).Should().Throw<InvalidOperationException>();
            ((Action)(() => np.evaluate((X, X * 2), Array.Empty<NDArray>()))).Should().Throw<ArgumentException>();

            foreach (var (first, second, alone) in new (NDExpr, NDExpr, NDExpr)[]
                     {
                         (X + five, X * 2, X + five), (X * 2, X + five, X + five), (X * five, X + five, X * five), (X * 2, NDExpr.Sum(X, 5), NDExpr.Sum(X, 5)), (X + five, NDExpr.Sum(X, 5), X + five),
                         (X * 2, NDExpr.Sum(X, 7) + five, NDExpr.Sum(X, 7) + five), (X * 2, (X + five) * NDExpr.Sum(X, 7), X + five), (NDExpr.Mean(X, 0), (X + five) * NDExpr.Sum(X, 7), X + five), (X + five, 1 / NDExpr.Sum(X, 5), X + five), (NDExpr.CumSum(X, 4), X + five, NDExpr.CumSum(X, 4)),
                         (NDExpr.Power((NDExpr)np.array(new[] { 2, 3 }), np.array(new[] { 1, -1 })), X + five, NDExpr.Power((NDExpr)np.array(new[] { 2, 3 }), np.array(new[] { 1, -1 }))),
                     })
                Outcome(() => np.evaluate(new[] { first, second })).Should().Be(Outcome(() => new[] { np.evaluate(alone) }), "of {0} and {1}", first, second);
            Outcome(() => np.evaluate(new[] { X * 2, NDExpr.Cast(X, np.complex128) }, @out: new[] { null, np.zeros(new Shape(2, 3)) }))
                .Should().Be(Outcome(() => new[] { np.evaluate(NDExpr.Cast(X, np.complex128), @out: np.zeros(new Shape(2, 3))) }), "complex numbers do not go into float64");
            Outcome(() => np.evaluate(new[] { X * 2, X * 3 }, @out: new[] { null, np.zeros(3) })).Should().Be(Outcome(() => new[] { np.evaluate(X * 3, @out: np.zeros(3)) }));

            var gone = np.arange(3.0);
            gone.Dispose();
            ((Action)(() => np.evaluate(((NDExpr)gone, X)))).Should().Throw<ObjectDisposedException>();
            ((Action)(() => np.evaluate((X, X), @out: new[] { null, gone }))).Should().Throw<Exception>().Which.Should().Match(e => e is ObjectDisposedException || e is ValueError);
        }

        /// <summary>No expressions, one, the same twice, numbers, leaves, text and matrices.</summary>
        [NDScoped]
        [TestMethod]
        public void AnythingNpEvaluateTakes_IsAnExpression()
        {
            var x = np.arange(6.0).reshape(2, 3);
            NDExpr X = x;
            np.evaluate(Array.Empty<NDExpr>()).Should().BeEmpty();
            Text(np.evaluate(new[] { X * 2 })[0]).Should().Be(Text(x * 2));

            var same = X * 2 + 1;
            var twice = np.evaluate(new[] { same, X - 1, same, same + 1 });
            Text(twice[2]).Should().Be(Text(twice[0])).And.Be(Text(x * 2 + 1));
            twice[0][0, 0] = 99.0;
            twice[2].GetDouble(0, 0).Should().Be(1, "each result is an array of its own");
            NDArray into = np.zeros(new Shape(2, 3)), other = np.zeros(new Shape(2, 3));
            np.evaluate(new[] { same, X - 1, same }, @out: new[] { into, null, other });
            into.ToArray<double>().Should().Equal(1, 3, 5, 7, 9, 11);
            other.ToArray<double>().Should().Equal(1, 3, 5, 7, 9, 11);

            var (number, leaf) = np.evaluate((NDExpr.Sqrt(16), X));
            Text(number).Should().Be("float64 () [] " + Convert.ToHexString(np.array(4.0).tobytes()));
            leaf.Should().NotBeSameAs(x);
            Text(leaf).Should().Be(Text(x));

            var words = np.array(new[] { "ab", "c" });
            var (upper, lengths, half) = np.evaluate((NDExpr.Add(words, "!"), NDExpr.StrLen(words) * 2, (NDExpr)np.arange(2) / 2));
            upper.ToString(false).Should().Be("['ab!' 'c!']");
            lengths.ToArray<long>().Should().Equal(4, 2);
            half.ToArray<double>().Should().Equal(0, 0.5);

            var m = np.asmatrix(np.arange(4.0).reshape(2, 2));
            NDExpr M = m;
            var (product, means, plain) = np.evaluate((M * 2, M - NDExpr.Mean(M, 1), NDExpr.Where(M > 1, M, 0)));
            product.Should().BeOfType<NDMatrix>();
            Text(means).Should().Be(Text(np.subtract(m, np.mean(m, 1))));
            plain.Should().NotBeOfType<NDMatrix>();
            np.evaluate((M * 2, M + 1), @out: new NDArray[] { m, null }).Second.ToArray<double>().Should().Equal(1, 2, 3, 4);
            m.ToArray<double>().Should().Equal(0, 2, 4, 6);

            // The operands by position: a plain array and the matrix, in every form of the call, with an out= of the matrix's class.
            NDExpr first = NDExpr.Input(0) * 2, second = NDExpr.Input(1) + 1, third = NDExpr.Input(0) - NDExpr.Input(1);
            NDArray[] both = { np.arange(4.0).reshape(2, 2), m };
            var (one, two) = np.evaluate((first, second), both);
            var triple = np.evaluate((first, second, third), both);
            var list = np.evaluate(new[] { first, second, third }, both, new NDArray[] { null, null, np.asmatrix(np.zeros(new Shape(2, 2))) });
            foreach (var plainOne in new[] { one, triple.First, list[0] })
                plainOne.Should().NotBeOfType<NDMatrix>("a plain array times two");
            foreach (var matrix in new[] { two, triple.Second, triple.Third, list[1], list[2] })
                matrix.Should().BeOfType<NDMatrix>();
            Text(two).Should().Be(Text(m + 1));
            Text(list[2]).Should().Be(Text(triple.Third)).And.Be(Text(np.subtract(both[0], m)));

            // A delegate whose value two of the expressions read.
            int calls = 0;
            var counted = NDExpr.Sum(NDExpr.Call((Func<double, double>)(v =>
            {
                calls++;
                return v;
            }), M));
            var (minus, times) = np.evaluate((M - counted, M * counted));
            calls.Should().Be(4);
            minus.Should().BeOfType<NDMatrix>();
            times.ToArray<double>().Should().Equal(0, 24, 48, 72);

            var none = np.zeros(new Shape(0, 3));
            var (empty, still) = np.evaluate(((NDExpr)none + 1, (NDExpr)none * 2));
            empty.shape.Should().Equal(0, 3);
            still.shape.Should().Equal(0, 3);
        }
    }
}
