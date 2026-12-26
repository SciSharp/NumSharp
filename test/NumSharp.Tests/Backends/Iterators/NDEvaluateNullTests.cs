using System;
using System.Collections.Generic;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     null in a comparison of an expression is Python's <c>None</c>, as it is beside an array: the evaluation gives what the unfused
    ///     statement gives, <c>x == None</c> one answer per element and <c>x &lt; None</c> a TypeError for the first that is compared.
    /// </summary>
    /// <remarks>The statements themselves are held to NumPy 2.5.4 in <c>ComparisonWithNullTests</c>; the texts here were printed by it.</remarks>
    [TestClass]
    public class NDEvaluateNullTests
    {
        /// <summary>The plan's own kernels, one that computes element by element, and one kernel for each way the nodes go.</summary>
        private static readonly NDExprKernels[] EveryWay = { NDExprKernels.Planned, NDExprKernels.ByElement, NDExprKernels.Divided };

        /// <summary>The six comparisons of an expression and null, by operator and by function, with null on either side, and the statement
        ///     each stands for.</summary>
        private static readonly (string Name, Func<NDExpr, NDExpr> Built, Func<NDArray, NDArray> Statement)[] Comparisons =
        {
            ("x == None", x => x == null, a => a == null), ("None == x", x => null == x, a => null == a), ("x != None", x => x != null, a => a != null), ("None != x", x => null != x, a => null != a),
            ("x < None", x => x < null, a => a < null), ("None < x", x => null < x, a => null < a), ("x <= None", x => x <= null, a => a <= null), ("None <= x", x => null <= x, a => null <= a),
            ("x > None", x => x > null, a => a > null), ("None > x", x => null > x, a => null > a), ("x >= None", x => x >= null, a => a >= null), ("None >= x", x => null >= x, a => null >= a),
            ("equal(x, None)", x => np.equal(x, null), a => np.equal(a, None)), ("equal(None, x)", x => np.equal(None, x), a => np.equal(None, a)),
            ("not_equal(x, None)", x => np.not_equal(x, None), a => np.not_equal(a, None)), ("not_equal(None, x)", x => np.not_equal(None, x), a => np.not_equal(None, a)),
            ("less(x, None)", x => np.less(x, None), a => np.less(a, None)), ("less(None, x)", x => np.less(None, x), a => np.less(None, a)),
            ("less_equal(x, None)", x => np.less_equal(x, None), a => np.less_equal(a, None)), ("less_equal(None, x)", x => np.less_equal(None, x), a => np.less_equal(None, a)),
            ("greater(x, None)", x => np.greater(x, None), a => np.greater(a, None)), ("greater(None, x)", x => np.greater(None, x), a => np.greater(None, a)),
            ("greater_equal(x, None)", x => np.greater_equal(x, None), a => np.greater_equal(a, None)), ("greater_equal(None, x)", x => np.greater_equal(None, x), a => np.greater_equal(None, a)),
            ("NDExpr.Less(x, None)", x => NDExpr.Less(x, null), a => np.less(a, None)), ("NDExpr.NotEqual(None, x)", x => NDExpr.NotEqual(null, x), a => np.not_equal(None, a)),
        };

        /// <summary>A null variable of the array type.</summary>
        private static readonly NDArray None = null;

        /// <summary>A result as one line: class, dtype, shape, order and bytes; or the call's error.</summary>
        /// <param name="call">The call.</param>
        /// <returns>The line.</returns>
        private static string Outcome(Func<NDArray> call)
        {
            try
            {
                var r = call();
                return $"{(r is NDMatrix ? "matrix" : "ndarray")} {(r.Shape.IsContiguous ? "C" : r.Shape.IsFContiguous ? "F" : "K")} {NDEvaluateSharedNodeTests.Text(r)}";
            }
            catch (Exception e)
            {
                return $"{e.GetType().Name}: {e.Message}";
            }
        }

        /// <summary>
        ///     Every comparison over every dtype, text, a matrix, an empty, a 0-d, a repeated, a transposed and a long array, in every way an
        ///     expression is computed, is its statement: the values, the class, the memory order and the refusal.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for the comparison and the operand that differ.</exception>
        [NDScoped]
        [TestMethod]
        public void EveryComparison_IsItsStatement()
        {
            var operands = new List<NDArray>();
            foreach (var type in new[]
                     {
                         NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Half, NPTypeCode.Single,
                         NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex,
                     })
                operands.Add(np.arange(70).astype(type));
            var text = np.array(new[] { "ab", "" });
            operands.AddRange(new[]
            {
                np.array(new[] { double.NaN, 1 }), np.array(1.5), np.zeros(new Shape(0, 3)), np.arange(6).reshape(2, 3).T, np.broadcast_to(np.arange(3), new Shape(4, 3)), np.arange(5000.0), np.matrix(new[,] { { 1, 2 }, { 3, 4 } }),
                text, text.astype("S"), text.astype(np.dtypes.StringDType()), np.array(new string[0]),
            });

            using var scope = new AssertionScope();
            foreach (var a in operands)
                foreach (var (name, built, statement) in Comparisons)
                {
                    string expected = Outcome(() => statement(a));
                    // An operator follows C#'s static type, an array's here, and an expression the class of the object, as np.equal does.
                    if (a is NDMatrix)
                        expected = expected.Replace("ndarray", "matrix");
                    foreach (var kernels in EveryWay)
                        Outcome(() => NDEvaluateRouteTests.With(kernels, () => np.evaluate(built(a)))).Should().Be(expected, "{0} over {1} ({2}), {3}", name, a.dtype, string.Join(",", a.shape), kernels);
                }
        }

        /// <summary>
        ///     The operand of the comparison is a statement before it: what raises there raises although no value of it matters, and a
        ///     function of the caller runs once for each element.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for an operand that was not computed.</exception>
        [NDScoped]
        [TestMethod]
        public void TheOperand_IsComputed()
        {
            NDArray b = np.array(new[] { 2L, 3L }), e = np.array(new[] { 1L, -1L });
            int calls = 0;
            double Seen(double v)
            {
                calls++;
                return v;
            }

            using var scope = new AssertionScope();
            Outcome(() => np.evaluate(NDExpr.Power(b, e) == null)).Should().Be("ValueError: Integers to negative integer powers are not allowed.");
            np.evaluate(NDExpr.Call(Seen, np.arange(4.0)) != null).ToArray<bool>().Should().Equal(true, true, true, true);
            calls.Should().Be(4);
        }

        /// <summary>
        ///     An ordering beside null inside a formula is computed for every element NumPy's statement computes: in the branch of an np.where
        ///     that nothing takes, under an operation, in a reduction. A mask of the call that is the ordering's own keeps the elements it
        ///     leaves out from being compared; one of a later operation does not.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a refusal too many or too few.</exception>
        [NDScoped]
        [TestMethod]
        public void AnOrdering_RaisesWhereItsStatementCompares()
        {
            const string refused = "TypeError: '<' not supported between instances of 'float' and 'NoneType'";
            NDArray a = np.array(new[] { 1.0, 2.0, 3.0 }), all = np.array(new[] { true, true, true }), none = np.array(new[] { false, false, false }), empty = np.zeros(0);
            NDExpr x = a;
            using var scope = new AssertionScope();
            foreach (var kernels in EveryWay)
            {
                NDArray Run(NDExpr tree) => NDEvaluateRouteTests.With(kernels, () => np.evaluate(tree));
                foreach (var (formula, tree) in new (string, NDExpr)[]
                         {
                             ("where(T, True, x < None)", np.where(all, (NDExpr)true, x < null)), ("(x < None) & False", (x < null) & false), ("sum(x < None)", np.sum(x < null)), ("sqrt(x) < None", np.sqrt(x) < null),
                             ("select([T, F], [x, x < None])", np.select(new NDExpr[] { all, none }, new[] { x, x < null })),
                         })
                    Outcome(() => Run(tree)).Should().Be(refused, "{0}, {1}", formula, kernels);
                Run(np.where((NDExpr)empty > 0, (NDExpr)empty < null, true)).size.Should().Be(0, "an empty array has nothing to compare");
            }

            var o = np.array(new[] { true, false, true });
            np.evaluate(x < null, @out: o, where: none).ToArray<bool>().Should().Equal(new[] { true, false, true }, "np.less(a, None, out=o, where=none) compares nothing");
            Outcome(() => np.evaluate(x < null, @out: o, where: np.array(new[] { false, true, false }))).Should().Be(refused);
            Outcome(() => np.evaluate((x < null) & true, @out: o, where: none)).Should().Be(refused, "the mask is np.bitwise_and's");
            np.evaluate(x == null, @out: o, where: np.array(new[] { true, false, true })).ToArray<bool>().Should().Equal(false, false, false);
        }

        /// <summary>
        ///     Formulas that go on from an answer beside null: a choice, a mask of a reduction, a count, a combination with another comparison;
        ///     over a literal, over positional inputs, and compiled.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception.</exception>
        [NDScoped]
        [TestMethod]
        public void AnAnswer_IsAnOperandLikeAnyOther()
        {
            NDArray a = np.array(new[] { 1.0, double.NaN, 3.0 });
            NDExpr x = a, nothing = null;
            using var scope = new AssertionScope();
            np.evaluate(np.where(x == null, 0, x)).ToArray<double>().Should().Equal(1, double.NaN, 3);
            np.evaluate(np.sum(x != null)).ToArray<long>().Should().Equal(3);
            np.evaluate(np.nansum(np.where(x != null, x, 9))).ToArray<double>().Should().Equal(4);
            np.evaluate((x == null) | (x > 2)).ToArray<bool>().Should().Equal(false, false, true);
            np.evaluate(np.any(x == null)).ToArray<bool>().Should().Equal(false);
            np.evaluate((NDExpr)2.5 == null).ToArray<bool>().Should().Equal(false);
            np.evaluate(nothing != 3).ToArray<bool>().Should().Equal(true);
            Outcome(() => np.evaluate(nothing < 3)).Should().Be("TypeError: '<' not supported between instances of 'NoneType' and 'int'");
            np.evaluate(nothing == (NDExpr)null).ToArray<bool>().Should().Equal(new[] { true }, "None == None");
            np.evaluate(np.not_equal(nothing, None)).ToArray<bool>().Should().Equal(false);
            ((Action)(() => _ = nothing < (NDExpr)null)).Should().Throw<TypeError>().Which.Message.Should().Be("'<' not supported between instances of 'NoneType' and 'NoneType'");
            np.evaluate(NDExpr.Input(0) == null, new[] { a }).ToArray<bool>().Should().Equal(false, false, false);
            Outcome(() => np.evaluate(NDExpr.Input(0) > null, new[] { a.astype(np.complex128) })).Should().Be("TypeError: '>' not supported between instances of 'complex' and 'NoneType'");
            var (equal, sum) = np.evaluate(((x == null), np.nansum(x)));
            equal.ToArray<bool>().Should().Equal(false, false, false);
            sum.ToArray<double>().Should().Equal(4);
        }

        /// <summary>The printed statement can be run in Python, and tells the sides of None apart.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception.</exception>
        [NDScoped]
        [TestMethod]
        public void TheText_IsNumPys()
        {
            NDExpr x = np.arange(3.0);
            using var scope = new AssertionScope();
            (x == null).ToString().Should().Be("a0 == None");
            np.equal(x, null).ToString().Should().Be("np.equal(a0, None)");
            np.less(None, x).ToString().Should().Be("np.less(None, a0)");
            (null < x).ToString().Should().Be("a0 > None", "what Python runs for None < a0");
            (np.sqrt(x) != null & x > 1).ToString().Should().Be("(np.sqrt(a0) != None) & (a0 > 1)");
            (x + 1 < null == x).ToString().Should().Be("(a0 + 1 < None) == a0");
        }
    }
}
