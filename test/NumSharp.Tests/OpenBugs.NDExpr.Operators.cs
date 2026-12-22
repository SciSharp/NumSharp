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
        //  FINDING 3, FIXED 2026-12-22: what a natural spelling meant depended on C# overload resolution, and it went wrong three
        //  ways. Every operator between an NDExpr and 23 other operand types was compiled in both orders under C# 12 and C# 14
        //  (658 forms), and every form that compiles was run beside the plain NDArray spelling:
        //    A. Compiled, silently wrong:
        //       - `exprA == exprB` was reference equality, and its bool converted to a literal, so Where(exprA == exprB, x, y) was
        //         y everywhere; `!=` was the constant true. Both compare elements now, as NDArray's do. `expr is null` asks for
        //         null; `if (expr == null)` does not compile any more.
        //       - Var(x, 1) and Std(x, 0) bound to a (x, int ddof = 0) overload: the FLAT variance with ddof 1. Every reduction
        //         factory has its function's signature, the axis second.
        //       - A C# number beside a bool array had another dtype than in the plain spelling: `mask * 2f` was float32 and
        //         `(NDExpr)mask * 2f` float64, `expr + 'a'` a weak 97 where NDExpr.Const('a') is a strong char. A literal keeps the
        //         C# type it was written with, and a ufunc's node asks the ufuncs' own table (NDExprTypeRules.PromoteUfunc).
        //    B. Did not compile (188 of the 658 forms): < > <= >= between an expression and an array, every operator beside a
        //       matrix, + - * / beside a byte or sbyte, the comparisons beside a byte, ushort or char, and << >> at all. There is
        //       an exact overload for each now (NDExpr.Operators.cs). What is left does not compile on purpose or by C#'s rules:
        //       `*` beside a matrix (NumPy's is the matrix product), a chararray's own operators, `2 << expr`.
        //    C. Compiled and failed with a text that named nothing: `expr == array` ("Unable to resolve asanyarray for type
        //       ArrayNode"), `expr + maskedArray` ("Specified method is not supported."). The first is a node; the second is
        //       np.evaluate(expr) + maskedArray, since an expression converts by its value wherever an array is expected.
        //  Of 784 forms with today's operand types the 720 that compile agree with the plain spelling in value, dtype, class and
        //  refusal over five dtypes.
        //
        //  A trap that is not pinned, because NumPy's names side with it: Max(x, 0) is np.max(x, 0), the reduction, while
        //  Max(x, 0.0) is np.maximum(x, 0.0); Min(x, 3) then raises an AxisError. Maximum / Minimum are the safe spelling.
        //
        //  What compiles is asked through `dynamic`: the runtime binder repeats the compiler's overload resolution and raises
        //  RuntimeBinderException where it reports CS9342 / CS0457. The wider coverage is NDExprOperatorTests and
        //  NDEvaluateMatrixTests.
        // ============================================================================

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): <c>==</c> and <c>!=</c> compare the elements of two expressions:
        ///     <c>np.where(a == b, a, 0)</c> is [1, 0, 3] for [1, 2, 3] and [1, 0, 3]. They compared the two objects, and the bool
        ///     converted to a literal: the call returned [0, 0, 0], and with <c>!=</c> <c>a</c> itself.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the comparison is a constant.</exception>
        [TestMethod]
        public void EqualityOfTwoExpressions_IsNotAConstant()
        {
            using var a = np.array(new double[] { 1, 2, 3 });
            using var b = np.array(new double[] { 1, 0, 3 });
            NDExpr x = a, y = b;
            using (new AssertionScope())
            {
                using var equal = np.evaluate(NDExpr.Where(x == y, x, 0));
                equal.ToArray<double>().Should().Equal(new double[] { 1, 0, 3 }, "np.where(a == b, a, 0)");
                using var differ = np.evaluate(NDExpr.Where(x != y, x, 0));
                differ.ToArray<double>().Should().Equal(new double[] { 0, 2, 0 }, "np.where(a != b, a, 0)");
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): <c>NDExpr.Var(x, 1)</c> and <c>NDExpr.Std(x, 0)</c> reduce along the axis they
        ///     name, as <c>np.var(x, 1)</c> and <c>np.std(x, 0)</c> do. The number was taken for <c>ddof</c> and the whole array
        ///     reduced: 8.916666666666666 and 2.5860201081971503, with no error.
        /// </summary>
        /// <remarks>NumPy 2.5.4 for [[1, -2], [3, 5]]: <c>np.var(x, 1)</c> is [2.25, 1.0], <c>np.std(x, 0)</c> [1.0, 3.5]. An
        ///     overload <c>(x, int ddof = 0)</c> won over the axis one because it needed no defaulted argument; the factories'
        ///     signatures are held to np.*'s by <c>NDEvaluateReductionKeywordTests</c>.</remarks>
        [TestMethod]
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
        ///     Regression pin (fixed 2026-12-22): the four ordering operators take an array on either side of an expression, typed
        ///     or not, as the arithmetic operators do: <c>expr &lt; b</c> is <c>np.less(a, b)</c>. The C# compiler reported CS9342
        ///     (ambiguous) for all of them, so <c>(NDExpr)a &gt; b</c> could not be written.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an operator is ambiguous
        ///     again.</exception>
        /// <remarks><c>expr + b</c> through the same binder is the control.</remarks>
        [TestMethod]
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
        ///     Regression pin (fixed 2026-12-22): an expression meets an <see cref="NDMatrix"/> in the operators, as it meets any
        ///     array. None of the twelve compiled (CS9342), because the matrix declares its own <c>(object, NDMatrix)</c> ones.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an operator is ambiguous
        ///     again.</exception>
        /// <remarks><c>expr * matrix</c> still does not compile, on purpose: NumPy's is the matrix product, and <c>*</c> is
        ///     np.multiply everywhere else in an expression (<c>NDExprOperatorTests</c>).</remarks>
        [TestMethod]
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
        ///     Regression pin (fixed 2026-12-22): every C# integer type is a scalar operand of every operator. <c>expr +
        ///     (byte)2</c> was ambiguous (byte converts to <see cref="Half"/> and to int), and <c>expr &lt; (byte)2</c>,
        ///     <c>(ushort)2</c> and <c>'a'</c> had no single best conversion.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when one of them does not bind.</exception>
        [TestMethod]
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
        ///     Regression pin (fixed 2026-12-22): one C# scalar means one dtype in both spellings: <c>np.evaluate((NDExpr)a *
        ///     s)</c> has the dtype of <c>a * s</c>. A bool array beside a <c>short</c>, <c>ushort</c>, <c>uint</c>, <c>ulong</c>
        ///     or <c>float</c> gave the scalar's own dtype in the plain spelling and int64 / float64 in the fused one, and a
        ///     <c>char</c> was a strong char in one and a weak 97 in the other.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the two spellings disagree.</exception>
        /// <remarks>NumPy has no such literals, so it cannot arbitrate: the expression follows the arrays' ufuncs. <c>int</c>,
        ///     <c>long</c> and <c>double</c>, NumPy's int and float, always agreed.</remarks>
        [TestMethod]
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
        ///     Regression pin (fixed 2026-12-22): <c>expr == array</c> compares elements. It bound to NDArray's <c>(object,
        ///     NDArray)</c> operator, which raised "Unable to resolve asanyarray for type ArrayNode". A masked array's operators
        ///     take an object too, and raised "Specified method is not supported.": they compute the expression now, and
        ///     <c>expr + ma</c> is the masked <c>np.evaluate(expr) + ma</c>.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when one of them refuses, or computes
        ///     something else.</exception>
        [TestMethod]
        public void OperatorsThatBindByAccident_Compute()
        {
            using var a = np.array(new double[] { 1, 2, 3 });
            using var b = np.array(new double[] { 1, 0, 3 });
            using var maskValues = np.array(new[] { false, true, false });
            var ma = np.ma.array(b, mask: maskValues);
            NDExpr x = a;
            using (new AssertionScope())
            {
                using var equal = np.evaluate(x == b);
                equal.ToArray<bool>().Should().Equal(true, false, true);
                using var differ = np.evaluate(b != x);
                differ.ToArray<bool>().Should().Equal(false, true, false);
                (x * 2 + ma).ToString().Should().Be((np.multiply(a, 2) + ma).ToString(), "np.multiply(a, 2) + ma");
                (ma - x * 2).ToString().Should().Be((ma - np.multiply(a, 2)).ToString(), "ma - np.multiply(a, 2)");
            }
        }

        /// <summary>
        ///     Regression pin (fixed 2026-12-22): np.evaluate over a matrix leaf returns what the unfused statements return: a
        ///     matrix, 1 x N after an axis reduction. It returned a base <see cref="NDArray"/>, where NumPy's and NumSharp's own
        ///     np.multiply, np.sqrt and np.sum follow the operand's class.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the result loses its class.</exception>
        /// <remarks>NumPy 2.5.4: <c>type(np.multiply(m, 2))</c> is <c>matrix</c>, and <c>np.sum(np.multiply(m, 2),
        ///     axis=0)</c> is a (1, 2) matrix. The wider coverage is <c>NDEvaluateMatrixTests</c>.</remarks>
        [TestMethod]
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
