using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AwesomeAssertions.Execution;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     A compiled handle is np.evaluate with the work of the first call done: the same keywords, the same answers, the same
    ///     refusals. And <c>order=</c>, which both take: <c>'A'</c> goes by the operands of NumPy's last statement.
    /// </summary>
    /// <remarks>
    ///     np.evaluate is the reference here, because the oracle holds it to NumPy with every keyword (blocks of
    ///     <c>evaluate.jsonl</c>; C21 is <c>order=</c>). A masked result without <c>out=</c> holds whatever was in memory where the
    ///     mask is False, so only its selected elements are compared.
    /// </remarks>
    [TestClass]
    public class NDEvaluateHandleTests
    {
        /// <summary>The arrays of the tables, by position: float64, float32, int32 and bool of (3, 4), a mask and a column-major
        ///     float64.</summary>
        /// <returns>Fresh arrays, the test's own.</returns>
        private static NDArray[] Arrays() => new[]
        {
            np.arange(12.0).reshape(3, 4) / 2, np.arange(12).reshape(3, 4).astype(np.float32) - 5, np.arange(12).reshape(3, 4), np.arange(12).reshape(3, 4) % 3 == 0, np.asfortranarray(np.arange(12.0).reshape(3, 4) * 3),
        };

        /// <summary>Expressions of every kind of evaluation: one loop, several, a conversion, literals and a closure, a layout, a
        ///     view, reductions.</summary>
        private static readonly (string Name, Func<NDExpr, NDExpr, NDExpr, NDExpr, NDExpr, NDExpr> Make)[] Expressions =
        {
            ("a sum of products", (a, f, i, m, c) => a * a + 2.5), ("two dtypes", (a, f, i, m, c) => f * i - a), ("float32", (a, f, i, m, c) => f * 0.5f + f), ("int32", (a, f, i, m, c) => i * 3 + 1), ("bool", (a, f, i, m, c) => (i > 4) & m),
            ("one function", (a, f, i, m, c) => NDExpr.Sqrt(a)), ("a choice", (a, f, i, m, c) => NDExpr.Where(m, a, -a)), ("np.select", (a, f, i, m, c) => NDExpr.Select(new[] { i > 6, m }, new[] { a, c }, -1)),
            ("column-major", (a, f, i, m, c) => c * 2 + c), ("mixed layouts", (a, f, i, m, c) => a + c), ("a statement of its own", (a, f, i, m, c) => NDExpr.FMax(f, f * 2)), ("a delegate", (a, f, i, m, c) => NDExpr.Call((double v) => v * 3 + 1, a)),
            ("a leaf", (a, f, i, m, c) => c), ("sum", (a, f, i, m, c) => NDExpr.Sum(a * i, 0)), ("mean", (a, f, i, m, c) => NDExpr.Mean(f, 1, keepdims: true)), ("max of all", (a, f, i, m, c) => NDExpr.Max(i)), ("average", (a, f, i, m, c) => NDExpr.Average(a, 1, i + 1)),
        };

        /// <summary>The keyword sets every expression is evaluated with, legal and not. The output's prior content shows what a mask
        ///     leaves alone.</summary>
        private static readonly (string Name, Func<long[], NDArray> Out, bool IsMasked, NPTypeCode? Dtype, string Casting, char Order)[] Keywords =
        {
            ("nothing", null, false, null, null, 'K'), ("out", s => Filled(s, NPTypeCode.Double), false, null, null, 'K'), ("out of float32", s => Filled(s, NPTypeCode.Single), false, null, null, 'K'), ("out of int16", s => Filled(s, NPTypeCode.Int16), false, null, null, 'K'),
            ("out of int16, unsafe", s => Filled(s, NPTypeCode.Int16), false, null, "unsafe", 'K'), ("out, safe", s => Filled(s, NPTypeCode.Single), false, null, "safe", 'K'), ("out, no casting", s => Filled(s, NPTypeCode.Double), false, null, "no", 'K'),
            ("where and out", s => Filled(s, NPTypeCode.Double), true, null, null, 'K'), ("where and out of float32", s => Filled(s, NPTypeCode.Single), true, null, null, 'K'), ("where", null, true, null, null, 'K'), ("where and dtype", null, true, NPTypeCode.Single, null, 'K'),
            ("where and order", null, true, null, null, 'F'), ("dtype", null, false, NPTypeCode.Half, null, 'K'), ("dtype and order", null, false, NPTypeCode.Int64, null, 'F'), ("order C", null, false, null, null, 'C'), ("order F", null, false, null, null, 'F'),
            ("order A", null, false, null, null, 'A'), ("order k", null, false, null, null, 'k'), ("a text dtype", null, false, NPTypeCode.String, null, 'K'),
            ("dtype and out", s => Filled(s, NPTypeCode.Double), false, NPTypeCode.Single, null, 'K'), ("a casting that is none", null, false, null, "sometimes", 'K'), ("an order that is none", null, false, null, null, 'Q'), ("a small out", s => np.zeros(2), false, null, null, 'K'),
            ("a read-only out", s => np.broadcast_to(NDArray.Scalar(0.0), new Shape(s)), false, null, null, 'K'),
        };

        /// <summary>An output full of sevens.</summary>
        /// <param name="shape">Its shape.</param>
        /// <param name="dtype">Its dtype.</param>
        /// <returns>The array.</returns>
        private static NDArray Filled(long[] shape, NPTypeCode dtype) => np.full(new Shape(shape), 7).astype(dtype);

        /// <summary>An answer as text: class, dtype, shape, steps and bytes, or the error with its message.</summary>
        /// <param name="evaluate">The call.</param>
        /// <param name="mask">The mask of a fresh result, whose other elements are left out; null to take all.</param>
        /// <returns>The text.</returns>
        private static string Outcome(Func<NDArray> evaluate, NDArray mask)
        {
            NDArray r;
            try
            {
                r = evaluate();
            }
            catch (Exception e)
            {
                return $"{e.GetType().Name}: {e.Message}";
            }

            var steps = r.Shape.strides.Select((s, k) => r.shape[k] == 1 ? 0 : s);
            // A copy, always: what a function returns for an array in the right form is that array, which the caller reads again.
            using var plain = r.typecode == NPTypeCode.String ? null : r.copy('C');
            using var shown = mask is null || r.ndim == 0 || plain is null ? null : np.where(np.broadcast_to(mask, r.Shape), plain, plain.dtype.type == typeof(bool) ? false : (NDArray)0).astype(plain.typecode);
            string content = plain is null ? r.ToString(false) : Convert.ToHexString((shown ?? plain).tobytes());
            return $"{r.GetType().Name} {r.dtype} ({string.Join(",", r.shape)}) ({string.Join(",", steps)}) {content}";
        }

        /// <summary>
        ///     Both forms of a handle, over every expression with every set of keywords, answer what np.evaluate answers: values,
        ///     dtype, layout, the elements a mask leaves alone, and the refusals word for word.
        /// </summary>
        [TestMethod]
        public void EveryKeyword_AnswersAsNpEvaluate()
        {
            var arrays = Arrays();
            int answers = 0, refusals = 0;
            using var scope = new AssertionScope();
            foreach (var (name, make) in Expressions)
            {
                var embedded = make(arrays[0], arrays[1], arrays[2], arrays[3], arrays[4]);
                var positional = make(NDExpr.Input(0), NDExpr.Input(1), NDExpr.Input(2), NDExpr.Input(3), NDExpr.Input(4));
                var handles = (Embedded: embedded.Compile(), Positional: positional.Compile(arrays.Select(a => a.typecode).ToArray()));
                using var natural = np.evaluate(embedded);
                foreach (var (keywords, makeOut, isMasked, code, casting, order) in Keywords)
                {
                    DType dtype = code is null ? null : code == NPTypeCode.String ? np.dtype("U4") : (DType)code.Value;
                    var mask = isMasked ? arrays[3] : null;
                    string Run(Func<NDArray, NDArray> evaluate)
                    {
                        var into = makeOut?.Invoke(natural.shape);
                        string outcome = Outcome(() => evaluate(into), into is null ? mask : null);
                        // out= is the answer, and is as it was when the call was refused
                        return into is null ? outcome : $"{outcome} | {Outcome(() => into, null)}";
                    }

                    string expected = Run(into => np.evaluate(embedded, @out: into, where: mask, dtype: dtype, casting: casting, order: order));
                    Run(into => handles.Embedded.Evaluate(into, mask, dtype, casting, order)).Should().Be(expected, "{0} with {1}, embedded", name, keywords);
                    Run(into => handles.Positional.Evaluate(arrays, into, mask, dtype, casting, order)).Should().Be(expected, "{0} with {1}, positional", name, keywords);
                    if (expected.Contains("Error: ") || expected.Contains("Exception: ")) refusals++; else answers++;
                }
            }

            answers.Should().BeGreaterThan(200, "most sets of keywords go with most expressions");
            refusals.Should().BeGreaterThan(80, "and the refusals are compared too");
        }

        /// <summary>The keywords of both forms are np.evaluate's, by name, order, type and default: what is written for one works
        ///     with the other.</summary>
        [TestMethod]
        public void Signature_IsNpEvaluates()
        {
            static string Describe(ParameterInfo p) => $"{p.ParameterType.Name} {p.Name} = {p.DefaultValue ?? "null"}";
            var evaluate = typeof(np).GetMethods().Single(m => m.Name == "evaluate" && m.GetParameters()[0].ParameterType == typeof(NDExpr)).GetParameters().Skip(1).Select(Describe).ToArray();
            evaluate[0].Should().StartWith("NDArray[] operands");
            var handle = typeof(CompiledExpression).GetMethods().Where(m => m.Name == "Evaluate").Select(m => m.GetParameters()).ToArray();
            handle.Should().HaveCount(2);
            handle.Single(p => p[0].ParameterType == typeof(NDArray)).Select(Describe).Should().Equal(evaluate.Skip(1));
            var positional = handle.Single(p => p[0].ParameterType == typeof(NDArray[]));
            positional[0].HasDefaultValue.Should().BeFalse("a positional handle needs its operands");
            positional.Skip(1).Select(Describe).Should().Equal(evaluate.Skip(1));
        }

        /// <summary>
        ///     The hot loop the handle is for: a masked update in place, step after step. It reads what the arrays hold at each call,
        ///     leaves the other elements alone, and compiles nothing after the first step.
        /// </summary>
        [TestMethod]
        [DoNotParallelize]
        public void MaskedUpdate_InPlace_CompilesOnce()
        {
            var x = np.arange(2000.0);
            var gradient = np.ones(2000);
            var active = np.arange(2000) % 3 == 0;
            var step = ((NDExpr)x - 0.5 * (NDExpr)gradient).Compile();
            step.Evaluate(x, where: active).Should().BeSameAs(x);
            np.multiply(gradient, 1, @out: gradient);   // a kernel of its own, compiled before the count
            int kernels = GeneratedDelegates.InnerLoopCount;
            for (int i = 1; i < 10; i++)
            {
                np.multiply(gradient, 2, @out: gradient);
                step.Evaluate(x, where: active);
            }

            GeneratedDelegates.InnerLoopCount.Should().Be(kernels, "the steps differ in their numbers only");
            // Half of 1 + 2 + 4 + ... + 512 has been taken away, where the mask is True.
            x.GetDouble(0).Should().Be(-511.5);
            x.GetDouble(1).Should().Be(1, "the mask is False there");
            x.GetDouble(3).Should().Be(3 - 511.5);
        }

        /// <summary>
        ///     <c>order='A'</c> asks whether every operand of the last statement is F-contiguous, which the results of the
        ///     statements before it are when they came out column-major, and an axis of one element or a single axis always is.
        ///     Going by the arrays of the expression, a 1-D row beside a column-major array made the result row-major.
        /// </summary>
        /// <remarks>The strides NumPy 2.5.4 gives for the last statement with <c>order='A'</c>, in elements. The rows are
        ///     (2, 3, 4) but where noted; block C21 of the evaluate corpus has 210 more.</remarks>
        [TestMethod]
        public void OrderA_GoesByTheLastStatement()
        {
            NDArray c = np.arange(24.0).reshape(2, 3, 4), f = np.asfortranarray(c), gap = np.asfortranarray(np.arange(48.0).reshape(4, 3, 4))["::2"], permuted = np.arange(24.0).reshape(3, 2, 4).transpose(new[] { 1, 0, 2 });
            NDArray row = np.arange(4.0), column = np.arange(3.0).reshape(3, 1), repeated = np.broadcast_to(row, c.Shape), mask = c > 3, columnMajorMask = f > 3;
            long[] rowMajor = { 12, 4, 1 }, columnMajor = { 1, 2, 6 };
            var rows = new (string What, NDExpr Expression, NDArray Where, long[] Strides)[]
            {
                ("column-major operands", (NDExpr)f + f, null, columnMajor), ("row-major ones", (NDExpr)c + c, null, rowMajor), ("one of each", (NDExpr)f + c, null, rowMajor),
                ("a row, which is both", (NDExpr)f + row, null, columnMajor), ("a column, which is both", (NDExpr)f + column, null, columnMajor), ("a row and a column", (NDExpr)row + column + (NDExpr)f, null, rowMajor),
                ("a repeated row, which is neither", (NDExpr)f + repeated, null, rowMajor), ("a gap", (NDExpr)gap + gap, null, rowMajor), ("a gap that a statement has closed", (NDExpr)gap * 2 + f, null, columnMajor),
                ("both closed", ((NDExpr)gap * 2) * ((NDExpr)f + 1), null, columnMajor), ("a third order", (NDExpr)permuted + permuted, null, rowMajor), ("a number beside", (NDExpr)f * 2, null, columnMajor), ("a 0-d array beside", (NDExpr)f * NDArray.Scalar(2.0), null, columnMajor),
                ("one operand", -(NDExpr)gap, null, rowMajor), ("a cast", NDExpr.Cast((NDExpr)f, np.float32), null, columnMajor), ("a cast of a gap", NDExpr.Cast((NDExpr)gap, np.float32), null, rowMajor), ("an array itself", f, null, columnMajor), ("one with a gap", gap, null, rowMajor),
                ("a mask votes", (NDExpr)f + f, mask, rowMajor), ("with the others", (NDExpr)f + f, columnMajorMask, columnMajor),
                ("a mask over an array itself", f, mask, rowMajor), ("a column-major one", f, columnMajorMask, columnMajor),
                ("np.fmax, a statement of its own", NDExpr.FMax(f, gap), null, rowMajor), ("and after it", NDExpr.FMax(f, gap) + f, null, columnMajor),
            };
            using var scope = new AssertionScope();
            foreach (var (what, expression, where, strides) in rows)
            {
                np.evaluate(expression, where: where, order: 'A').Shape.strides.Should().Equal(strides, "of {0}", what);
                np.evaluate(expression, where: where, order: 'a').Shape.strides.Should().Equal(strides, "of {0}, in lower case", what);
                expression.Compile().Evaluate(where: where, order: 'A').Shape.strides.Should().Equal(strides, "of {0} through a handle", what);
            }

            // Two orders at once: np.add(row, column, order='A') of (3, 1) and (4,) is column-major, both operands being so.
            np.evaluate((NDExpr)row + column, order: 'A').Shape.strides.Should().Equal(1, 3);
            np.evaluate((NDExpr)row + column).Shape.strides.Should().Equal(4, 1);
        }

        /// <summary><c>order='A'</c> of text: by the operands of the last statement too, whether that is the text's or a numeric
        ///     one behind it.</summary>
        /// <remarks>NumPy 2.5.4's strides for <c>np.add(..., order='A')</c> and <c>np.equal(..., order='A')</c>, in
        ///     elements.</remarks>
        [TestMethod]
        public void OrderA_OfText()
        {
            using var words = np.array(new[] { "a", "bc", "d", "ef", "g", "hi", "j", "kl", "m", "no", "p", "qr" }).reshape(3, 4);
            using var columns = np.asfortranarray(words);
            using var gap = np.asfortranarray(np.concatenate(new[] { words, words }))["::2"];
            using var scope = new AssertionScope();
            np.evaluate((NDExpr)columns + "x", order: 'A').Shape.strides.Should().Equal(1, 3);
            np.evaluate((NDExpr)words + "x", order: 'A').Shape.strides.Should().Equal(4, 1);
            np.evaluate((NDExpr)gap + "x", order: 'A').Shape.strides.Should().Equal(new long[] { 4, 1 }, "an operand with a gap is not contiguous");
            np.evaluate(NDExpr.Add((NDExpr)gap + "x", "y"), order: 'A').Shape.strides.Should().Equal(new long[] { 1, 3 }, "the first statement's result is column-major");
            np.evaluate(NDExpr.Add((NDExpr)words + "x", columns), order: 'A').Shape.strides.Should().Equal(new long[] { 4, 1 }, "the first statement's result is row-major");
            np.evaluate((NDExpr)columns == "g", order: 'A').Shape.strides.Should().Equal(1, 3);
            np.evaluate((NDExpr)gap == "g", order: 'A').Shape.strides.Should().Equal(4, 1);
            np.evaluate(((NDExpr)gap == "g") & ((NDExpr)columns == "g"), order: 'A').Shape.strides.Should().Equal(new long[] { 1, 3 }, "both comparisons are column-major");
        }

        /// <summary>Over a matrix a handle gives the class np.evaluate gives, with every keyword that goes with it.</summary>
        [TestMethod]
        public void OverAMatrix_KeepsTheClass()
        {
            using var plain = np.arange(6.0).reshape(2, 3);
            using var matrix = np.asmatrix(plain);
            using var mask = plain > 2;
            var expression = (NDExpr)matrix * 2 + 1;
            var embedded = expression.Compile();
            var positional = (NDExpr.Input(0) * 2 + 1).Compile(NPTypeCode.Double);
            using var scope = new AssertionScope();
            foreach (var (name, evaluate) in new (string, Func<NDArray, NDArray, DType, string, char, NDArray>)[]
                     {
                         ("embedded", (o, w, d, c, k) => embedded.Evaluate(o, w, d, c, k)), ("positional", (o, w, d, c, k) => positional.Evaluate(new NDArray[] { matrix }, o, w, d, c, k)),
                     })
            {
                Outcome(() => evaluate(null, null, null, null, 'F'), null).Should().StartWith("NDMatrix").And.Be(Outcome(() => np.evaluate(expression, order: 'F'), null), "{0}, order", name);
                Outcome(() => evaluate(null, null, np.float32, null, 'K'), null).Should().StartWith("NDMatrix").And.Be(Outcome(() => np.evaluate(expression, dtype: np.float32), null), "{0}, dtype", name);
                Outcome(() => evaluate(Filled(plain.shape, NPTypeCode.Double), mask, null, null, 'K'), null).Should()
                    .Be(Outcome(() => np.evaluate(expression, @out: Filled(plain.shape, NPTypeCode.Double), where: mask), null), "{0}, a masked write", name);
            }
        }

        /// <summary>A disposed operand, output or mask is refused by name before anything is written, whatever other keywords the call
        ///     has.</summary>
        [TestMethod]
        public void DisposedArrays_AreRefused()
        {
            using var a = np.arange(4.0);
            using var into = np.zeros(4);
            var gone = np.arange(4) > 1;
            gone.Dispose();
            var embedded = ((NDExpr)a * 2).Compile();
            var positional = (NDExpr.Input(1) * 2).Compile(NPTypeCode.Boolean, NPTypeCode.Double);   // an operand that no leaf names stands first
            using var scope = new AssertionScope();
            foreach (var act in new Action[]
                     {
                         () => embedded.Evaluate(into, where: gone), () => positional.Evaluate(new[] { a > 1, a }, into, where: gone), () => np.evaluate((NDExpr)a * 2, @out: into, where: gone),
                     })
                act.Should().Throw<ObjectDisposedException>().WithMessage("*where= was disposed*");
            into.ToArray<double>().Should().Equal(0, 0, 0, 0);
        }

        /// <summary>An engine that computes a handle's evaluations gets the keywords with them.</summary>
        [TestMethod]
        public void DerivedEngine_GetsTheKeywords()
        {
            var engine = new CountingEngine();
            var a = np.arange(6.0);
            a.TensorEngine = engine;
            var into = np.zeros(6);
            var mask = np.arange(6) > 3;
            var handle = ((NDExpr)a * 2).Compile();
            handle.Evaluate(into, where: mask).ToArray<double>().Should().Equal(0, 0, 0, 0, 8, 10);
            handle.Evaluate(dtype: np.float32).typecode.Should().Be(NPTypeCode.Single);
            (NDExpr.Input(0) * 2).Compile(NPTypeCode.Double).Evaluate(new[] { a }, into, mask).ToArray<double>().Should().Equal(0, 0, 0, 0, 8, 10);
            engine.Evaluations.Should().Be(3);
        }

        /// <summary>The default engine, counting the handles' evaluations.</summary>
        private sealed class CountingEngine : DefaultEngine
        {
            /// <summary>How many there were.</summary>
            internal int Evaluations;

            /// <inheritdoc/>
            public override NDArray Evaluate(NDExprProgram program, NDArray[] operands, NDArray @out, in NDEvaluateOptions options = default)
            {
                Evaluations++;
                return base.Evaluate(program, operands, @out, options);
            }
        }
    }
}
