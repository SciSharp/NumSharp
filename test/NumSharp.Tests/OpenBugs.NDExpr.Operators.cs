using System;
using System.Collections.Generic;
using AwesomeAssertions.Execution;
using Microsoft.CSharp.RuntimeBinder;
using NumSharp.Backends.Iteration;
using NumSharp.Generic;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 3: what a natural spelling means depends on C# overload resolution, and it goes wrong three ways.
        //
        //  Every operator between an NDExpr and 23 other operand types was compiled in both orders under C# 12 and C# 14
        //  (658 forms, the same result), and every form that compiles was run beside the plain NDArray spelling:
        //    A. Compiles, silently wrong:
        //       - `exprA == exprB` is reference equality (== is not overloaded, on purpose: `expr == null`), and its bool
        //         converts to a literal, so Where(exprA == exprB, x, y) is y everywhere. `!=` is the constant true.
        //       - Var(x, 1) and Std(x, 0) bind to the (x, int ddof = 0) overload: the FLAT variance with ddof 1. NumPy's
        //         second parameter is the axis, and Sum / Mean / Max / NanMean(x, 1) read it as the axis.
        //       - A C# number beside a bool array has another dtype than in the plain spelling: `mask * 2f` is float32 and
        //         `(NDExpr)mask * 2f` float64 (short, ushort, uint, ulong and byte differ the same way), and `expr + 'a'` binds to the
        //         int operator, a weak 97, where NDExpr.Const('a') is documented as a strong char.
        //    B. Does not compile (188 of the 658 forms):
        //       - < > <= >= between an expression and any NDArray, in both orders (CS9342: NDArray's (object, NDArray)
        //         operators compete), although NDExpr.cs says "arr < expr" binds. The arithmetic operators have exact
        //         (NDExpr, NDArray) overloads for this reason; the comparisons never got them.
        //       - Every operator beside an NDMatrix, which declares its own (object, NDMatrix) set.
        //       - + - * / beside a byte or sbyte (Half converts from both, so (NDExpr, Half) ties with (NDExpr, int)), and
        //         the comparisons beside a byte, ushort or char (no single best implicit conversion, CS0457).
        //    C. Compiles and fails with a text that names nothing: `expr == array` ("Unable to resolve asanyarray for type
        //       ArrayNode"), `expr + maskedArray` ("Specified method is not supported.").
        //
        //  A trap that is not pinned, because NumPy's names side with it: Max(x, 0) is np.max(x, 0), the reduction, while
        //  Max(x, 0.0) is np.maximum(x, 0.0); Min(x, 3) then raises an AxisError. Maximum / Minimum are the safe spelling.
        //
        //  The compile-time failures are pinned through `dynamic`: the runtime binder repeats the compiler's overload
        //  resolution and raises RuntimeBinderException where it reports CS9342 / CS0457.
        // ============================================================================

        /// <summary>
        ///     Comparing two expressions with <c>==</c> or <c>!=</c> must never be a constant: <c>np.where(a == b, a, 0)</c> is
        ///     [1, 0, 3] for [1, 2, 3] and [1, 0, 3]. Today <c>exprA == exprB</c> is C#'s reference equality, false, which
        ///     converts to a literal: the call returns [0, 0, 0], and <c>!=</c> returns <c>a</c> itself.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the comparison is the constant of a
        ///     reference comparison.</exception>
        /// <remarks>A refusal (an exception that names <c>NDExpr.Equal</c>, or an operator that no longer compiles) is an
        ///     equally good fix: only the silent constant is a bug, so a throwing call passes.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-equality-is-constant")]
        public void EqualityOfTwoExpressions_IsNotAConstant()
        {
            using var a = np.array(new double[] { 1, 2, 3 });
            using var b = np.array(new double[] { 1, 0, 3 });
            NDExpr x = a, y = b;

            double[] ValuesOrRefused(Func<NDExpr> tree, double[] numPy)
            {
                try
                {
                    using var r = np.evaluate(tree());
                    return r.ToArray<double>();
                }
                catch (Exception)
                {
                    return numPy;
                }
            }

            using (new AssertionScope())
            {
                ValuesOrRefused(() => NDExpr.Where(x == y, x, 0), new double[] { 1, 0, 3 })
                    .Should().Equal(new double[] { 1, 0, 3 }, "np.where(a == b, a, 0)");
                ValuesOrRefused(() => NDExpr.Where(x != y, x, 0), new double[] { 0, 2, 0 })
                    .Should().Equal(new double[] { 0, 2, 0 }, "np.where(a != b, a, 0)");
            }
        }

        /// <summary>
        ///     <c>NDExpr.Var(x, 1)</c> and <c>NDExpr.Std(x, 0)</c> reduce along the axis they name, as <c>np.var(x, 1)</c>,
        ///     <c>np.std(x, 0)</c> and every sibling factory (<c>Sum(x, 1)</c>, <c>Mean(x, 1)</c>, <c>NanMean(x, 1)</c>) do.
        ///     Today the number is taken for <c>ddof</c> and the whole array is reduced: 8.916666666666666 and
        ///     2.5860201081971503, with no error.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the second argument is
        ///     ddof.</exception>
        /// <remarks>NumPy 2.5.4 for [[1, -2], [3, 5]]: <c>np.var(x, 1)</c> is [2.25, 1.0], <c>np.std(x, 0)</c> [1.0, 3.5].
        ///     NumPy's positional order is <c>var(a, axis, dtype, out, ddof)</c>. The overload <c>(x, int ddof = 0)</c> wins
        ///     over <c>(x, int axis, bool keepdims = false, int ddof = 0)</c> because it needs no defaulted argument.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-var-second-argument")]
        public void VarAndStd_SecondArgument_IsTheAxis()
        {
            using var x = np.array(new double[,] { { 1, -2 }, { 3, 5 } });
            using (new AssertionScope())
            {
                using var variance = np.evaluate(NDExpr.Var(NDExpr.Arr(x), 1));
                variance.ToArray<double>().Should().Equal(new[] { 2.25, 1.0 }, "np.var(x, 1)");
                using var deviation = np.evaluate(NDExpr.Std(NDExpr.Arr(x), 0));
                deviation.ToArray<double>().Should().Equal(new[] { 1.0, 3.5 }, "np.std(x, 0)");
            }
        }

        /// <summary>
        ///     The four ordering operators take an array on either side of an expression, typed or not, as the arithmetic
        ///     operators do: <c>expr &lt; b</c> is <c>np.less(a, b)</c>. Today the C# compiler reports CS9342 (ambiguous) for
        ///     all of them, so <c>(NDExpr)a &gt; b</c> cannot be written.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the operators are
        ///     ambiguous.</exception>
        /// <remarks><c>expr + b</c> through the same binder is the control: it binds to the exact overload.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-ordering-operators-with-array")]
        public void OrderingOperators_TakeAnArrayOperand()
        {
            using var a = np.array(new double[] { 1, 2, 3 });
            using var b = np.array(new double[] { 2, 2, 2 });
            dynamic x = (NDExpr)a, array = b, typed = b.AsGeneric<double>();

            var forms = new (string Text, Func<object> Bind, bool[] NumPy)[]
            {
                ("expr < array", () => x < array, new[] { true, false, false }),
                ("expr > array", () => x > array, new[] { false, false, true }),
                ("expr <= array", () => x <= array, new[] { true, true, false }),
                ("expr >= array", () => x >= array, new[] { false, true, true }),
                ("array < expr", () => array < x, new[] { false, false, true }),
                ("array > expr", () => array > x, new[] { true, false, false }),
                ("expr < NDArray<double>", () => x < typed, new[] { true, false, false }),
                ("NDArray<double> >= expr", () => typed >= x, new[] { true, true, false }),
            };
            using (new AssertionScope())
            {
                using var control = np.evaluate((NDExpr)(x + array));
                control.ToArray<double>().Should().Equal(new double[] { 3, 4, 5 }, "the control: expr + array binds");
                foreach (var (text, bind, numPy) in forms)
                    BoundValues<bool>(text, bind).Should().Equal(numPy, "{0} for [1, 2, 3] and [2, 2, 2]", text);
            }
        }

        /// <summary>
        ///     An expression meets an <see cref="NDMatrix"/> in every operator, as it meets any array. Today none of the
        ///     twelve compiles (CS9342): the matrix declares its own <c>(object, NDMatrix)</c> operators.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the operators are
        ///     ambiguous.</exception>
        /// <remarks>Only operators whose elementwise answer is also the matrix one are asserted (<c>+</c>, <c>-</c>,
        ///     <c>/</c>, <c>&lt;</c>): what <c>expr * matrix</c> should mean, elementwise as in every NDExpr or the matrix
        ///     product, is the owner's to decide.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-operators-with-matrix")]
        public void Operators_TakeAMatrixOperand()
        {
            using var a = np.array(new double[,] { { 1, 2 }, { 3, 4 } });
            using var m = np.asmatrix(np.array(new double[,] { { 2, 2 }, { 2, 2 } }));
            dynamic x = (NDExpr)a, matrix = m;
            using (new AssertionScope())
            {
                BoundValues<double>("expr + matrix", () => x + matrix).Should().Equal(new double[] { 3, 4, 5, 6 }, "np.add(a, m)");
                BoundValues<double>("matrix - expr", () => matrix - x).Should().Equal(new double[] { 1, 0, -1, -2 }, "np.subtract(m, a)");
                BoundValues<double>("expr / matrix", () => x / matrix).Should().Equal(new[] { 0.5, 1, 1.5, 2 }, "np.divide(a, m)");
                BoundValues<bool>("expr < matrix", () => x < matrix).Should().Equal(new[] { true, false, false, false }, "np.less(a, m)");
            }
        }

        /// <summary>
        ///     Every C# integer type is a scalar operand of every operator. Today <c>expr + (byte)2</c> is ambiguous (byte
        ///     converts to <see cref="Half"/> and to int), and <c>expr &lt; (byte)2</c>, <c>(ushort)2</c> and <c>'a'</c> have
        ///     no single best conversion, while <c>short</c>, <c>int</c>, <c>uint</c> and <c>long</c> work.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while one of them does not
        ///     bind.</exception>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-small-integer-operands")]
        public void Operators_TakeEveryCSharpInteger()
        {
            using var a = np.array(new double[] { 1, 2, 3 });
            dynamic x = (NDExpr)a, u8 = (byte)2, i8 = (sbyte)2, u16 = (ushort)2, i16 = (short)2;
            using (new AssertionScope())
            {
                BoundValues<double>("expr + (short)2", () => x + i16).Should().Equal(new double[] { 3, 4, 5 }, "the control: short binds");
                BoundValues<double>("expr + (byte)2", () => x + u8).Should().Equal(new double[] { 3, 4, 5 }, "a + 2");
                BoundValues<double>("(byte)2 - expr", () => u8 - x).Should().Equal(new double[] { 1, 0, -1 }, "2 - a");
                BoundValues<double>("expr * (sbyte)2", () => x * i8).Should().Equal(new double[] { 2, 4, 6 }, "a * 2");
                BoundValues<double>("expr / (sbyte)2", () => x / i8).Should().Equal(new[] { 0.5, 1, 1.5 }, "a / 2");
                BoundValues<bool>("expr < (byte)2", () => x < u8).Should().Equal(new[] { true, false, false }, "a < 2");
                BoundValues<bool>("(ushort)2 <= expr", () => u16 <= x).Should().Equal(new[] { false, true, true }, "2 <= a");
            }
        }

        /// <summary>
        ///     One C# scalar means one dtype in both spellings: <c>np.evaluate((NDExpr)a * s)</c> has the dtype of
        ///     <c>a * s</c>. Today a bool array beside a <c>short</c>, <c>ushort</c>, <c>uint</c>, <c>ulong</c> or
        ///     <c>float</c> gives the scalar's own dtype in the plain spelling and int64 / float64 in the fused one, and a
        ///     <c>char</c> is a strong char in one and a weak 97 in the other.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the two spellings
        ///     disagree.</exception>
        /// <remarks>NumPy has no such literals, so it cannot arbitrate: the pin holds the two to one answer, whichever the
        ///     owner picks. <c>int</c>, <c>long</c> and <c>double</c> agree today and are the control.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-scalar-dtype-two-spellings")]
        public void CSharpScalar_HasOneDtypeInBothSpellings()
        {
            using var mask = np.array(new[] { true, false, true });
            using var bytes = np.array(new byte[] { 1, 2, 3 });
            NDExpr m = mask, b = bytes;
            var pairs = new (string Text, Func<NDArray> Plain, Func<NDExpr> Fused)[]
            {
                ("bool * int", () => mask * 2, () => m * 2),
                ("bool * long", () => mask * 2L, () => m * 2L),
                ("bool * double", () => mask * 2.0, () => m * 2.0),
                ("bool * short", () => mask * (short)2, () => m * (short)2),
                ("bool * ushort", () => mask * (ushort)2, () => m * (ushort)2),
                ("bool * uint", () => mask * 2u, () => m * 2u),
                ("bool * ulong", () => mask * 2UL, () => m * 2UL),
                ("bool * float", () => mask * 2f, () => m * 2f),
                ("uint8 + char", () => bytes + 'a', () => b + 'a'),
            };
            var disagree = new List<string>();
            foreach (var (text, plain, fused) in pairs)
            {
                using var eager = plain();
                using var evaluated = np.evaluate(fused());
                if (eager.typecode != evaluated.typecode)
                    disagree.Add($"{text}: {eager.dtype} against {evaluated.dtype} fused");
            }
            disagree.Should().BeEmpty("a scalar's dtype must not depend on which spelling computes it");
        }

        /// <summary>
        ///     <c>expr == array</c> compares elementwise or says what to write instead. It compiles (NDArray's
        ///     <c>(object, NDArray)</c> operator takes the expression for an object) and raises
        ///     "Unable to resolve asanyarray for type ArrayNode", which names an internal node class and no remedy.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the call neither computes nor names
        ///     <c>NDExpr.Equal</c>.</exception>
        /// <remarks>The masked-array operators have the same accident: <c>expr + ma</c> compiles through
        ///     <c>NDMaskedArray</c>'s object overload and raises "Specified method is not supported.".</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-accidental-object-operators")]
        public void OperatorsThatBindByAccident_ComputeOrNameTheRemedy()
        {
            using var a = np.array(new double[] { 1, 2, 3 });
            using var b = np.array(new double[] { 1, 0, 3 });
            using var maskValues = np.array(new[] { false, true, false });
            var masked = np.ma.array(b, mask: maskValues);
            dynamic x = (NDExpr)a, array = b, ma = masked;

            using (new AssertionScope())
            {
                foreach (var (text, bind, remedy) in new (string, Func<object>, string)[]
                         {
                             ("expr == array", () => x == array, "Equal"),
                             ("array != expr", () => array != x, "NotEqual"),
                             ("expr + maskedArray", () => x + ma, "masked"),
                         })
                {
                    Exception refused = null;
                    try
                    {
                        bind();
                    }
                    catch (Exception e)
                    {
                        refused = e;
                    }
                    if (refused is not null)
                        refused.Message.ToLowerInvariant().Should().Contain(remedy.ToLowerInvariant(),
                            "the refusal of {0} should name the remedy; it is {1}", text, refused.GetType().Name);
                }
            }
        }

        /// <summary>
        ///     np.evaluate over a matrix leaf returns what the unfused statements return: a matrix, 1 x N after an axis
        ///     reduction. Today it returns a base <see cref="NDArray"/>, where NumPy's and NumSharp's own np.multiply,
        ///     np.sqrt and np.sum follow the operand's class.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the result loses its
        ///     class.</exception>
        /// <remarks>NumPy 2.5.4: <c>type(np.multiply(m, 2))</c> is <c>matrix</c>, and <c>np.sum(np.multiply(m, 2),
        ///     axis=0)</c> is a (1, 2) matrix. The eager calls are asserted beside it: they are right today.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-matrix-leaf-result-class")]
        public void MatrixLeaf_GivesAMatrix()
        {
            using var values = np.array(new double[,] { { 1, 2 }, { 3, 4 } });
            using var m = np.asmatrix(values);
            using (new AssertionScope())
            {
                using var eager = np.multiply(m, 2);
                eager.Should().BeOfType<NDMatrix>("the control: np.multiply(matrix, 2) is a matrix");
                using var fused = np.evaluate(NDExpr.Arr(m) * 2);
                fused.Should().BeOfType<NDMatrix>("np.evaluate(m * 2) stands for np.multiply(m, 2)");
                using var sums = np.evaluate(NDExpr.Sum(NDExpr.Arr(m) * 2, 0));
                sums.shape.Should().Equal(new long[] { 1, 2 }, "np.sum of a matrix along an axis keeps two dimensions");
            }
        }

        /// <summary>
        ///     Evaluates a runtime-bound operator form and returns its elements, or reports that it does not bind.
        /// </summary>
        /// <typeparam name="T">The result's element type.</typeparam>
        /// <param name="text">The form, for the failure message.</param>
        /// <param name="bind">Applies the operator through <c>dynamic</c>; its result is an expression or an array.</param>
        /// <returns>The elements in C order; an empty array when the binder refused the form (which is itself reported as a
        ///     failure in the enclosing assertion scope).</returns>
        private static T[] BoundValues<T>(string text, Func<object> bind) where T : unmanaged
        {
            object bound;
            try
            {
                bound = bind();
            }
            catch (RuntimeBinderException e)
            {
                // The compile-time CS9342 / CS0457, seen by the runtime binder.
                e.Message.Split('\n')[0].Should().BeNull("{0} must bind to one overload", text);
                return Array.Empty<T>();
            }
            using var r = bound is NDExpr tree ? np.evaluate(tree) : (NDArray)bound;
            return r.ToArray<T>();
        }
    }
}
