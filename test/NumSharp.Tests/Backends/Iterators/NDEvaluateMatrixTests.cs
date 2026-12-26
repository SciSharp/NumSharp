using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     np.evaluate over a <c>numpy.matrix</c> or a chararray gives what the unfused statements give: the class travels from one
    ///     function to the next, a reduction is the matrix's own method, which keeps two dimensions, and an operator that the class
    ///     has for itself is that operator.
    /// </summary>
    /// <remarks>The expectations are NumPy 2.5.4's, printed for m = [[1, 2, 0.5], [3, 4, 0.25]], a its plain copy and
    ///     b = m > 1.</remarks>
    [TestClass]
    public class NDEvaluateMatrixTests
    {
        /// <summary>The 2 x 3 values of the tests, a new array each time.</summary>
        /// <returns>A plain array.</returns>
        private static NDArray Values() => np.array(new[] { 1, 2, 0.5, 3, 4, 0.25 }).reshape(2, 3);

        /// <summary>A result as class, shape and dtype, or the error.</summary>
        /// <param name="call">The call.</param>
        /// <returns><c>matrix(2, 3):float64</c>; <c>()</c> alone for a 0-d result, which NumPy gives as a scalar.</returns>
        private static string Kind(Func<NDArray> call)
        {
            try
            {
                var r = call();
                string name = r is NDMatrix ? "matrix" : r is NDCharArray ? "chararray" : "ndarray";
                return $"{(r.ndim == 0 ? "" : name)}({string.Join(", ", r.shape)}):{r.dtype}";
            }
            catch (Exception e)
            {
                return $"{e.GetType().Name}: {e.Message}";
            }
        }

        /// <summary>A result as <see cref="Kind"/> with its elements in row-major order, or the error.</summary>
        /// <param name="call">The call.</param>
        /// <returns><c>matrix(1, 2):float64 [4, 16]</c>; a text in quotes, with its trailing blanks.</returns>
        private static string Answer(Func<NDArray> call)
        {
            NDArray r = null;
            string kind = Kind(() => r = call());
            if (r is null)
                return kind;
            var plain = np.asarray(r);   // an element of a chararray comes without its trailing blanks
            return $"{kind} [{string.Join(", ", Enumerable.Range(0, (int)plain.size).Select(i => plain.GetAtIndex(i) is string s ? $"'{s}'" : Convert.ToString(plain.GetAtIndex(i), CultureInfo.InvariantCulture)))}]";
        }

        /// <summary>
        ///     Every kind of elementwise node: the ufuncs, np.clip, astype and np.vectorize keep the class of a matrix among their
        ///     operands, whichever it is; np.where, np.select and np.round with decimals make a plain array, and what reads that is
        ///     plain too.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a class differs.</exception>
        [NDScoped]
        [TestMethod]
        public void TheClassTravelsAsNumPysFunctionsPassItOn()
        {
            NDArray a = Values(), m = np.asmatrix(Values()), b = Values() > 1, i = np.asmatrix(Values().astype(np.int64));
            NDExpr x = m, y = a, n = i;
            const string matrix = "matrix(2, 3):float64", plain = "ndarray(2, 3):float64";
            using var scope = new AssertionScope();
            foreach (var (what, tree, expected) in new (string, NDExpr, string)[]
                     {
                         ("m * 2", x * 2, matrix), ("a + m", y + x, matrix), ("m + a", x + y, matrix), ("sqrt(m)", NDExpr.Sqrt(x), matrix), ("-m", -x, matrix), ("+m", +x, matrix), ("~i", ~n, "matrix(2, 3):int64"), ("m ** 2", NDExpr.Power(x, 2), matrix),
                         ("m > 1", x > 1, "matrix(2, 3):bool"), ("a == m", y == x, "matrix(2, 3):bool"), ("logical_not(m)", !x, "matrix(2, 3):bool"), ("logical_and(a, m)", NDExpr.LogicalAnd(y, x), "matrix(2, 3):bool"), ("isnan(m)", NDExpr.IsNaN(x), "matrix(2, 3):bool"),
                         ("maximum(m, 2)", NDExpr.Maximum(x, 2), matrix), ("fmax(a, m)", NDExpr.FMax(y, x), matrix), ("arctan2(a, m)", NDExpr.ATan2(y, x), matrix), ("hypot(m, 2)", NDExpr.Hypot(x, 2), matrix), ("clip(m, 1, 2)", NDExpr.Clip(x, 1, 2), matrix),
                         ("clip(a, m, 2)", NDExpr.Clip(y, x, 2), matrix), ("m.astype(int32)", NDExpr.Cast(x, np.int32), "matrix(2, 3):int32"), ("vectorize(f)(m)", NDExpr.Call((double v) => v * 2, x), matrix), ("real(m)", NDExpr.Real(x), matrix),
                         ("round(m)", NDExpr.Round(x, 0), matrix), ("round(m, 1)", NDExpr.Round(x, 1), plain), ("where(b, m, 0)", NDExpr.Where(b, x, 0), plain), ("where(m > 1, a, 0)", NDExpr.Where(x > 1, y, 0), plain),
                         ("select([b], [m], 0)", NDExpr.Select(new NDExpr[] { b }, new[] { x }, 0), plain), ("where(b, m, 0) + 1", NDExpr.Where(b, x, 0) + 1, plain), ("where(b, m, 0) + m", NDExpr.Where(b, x, 0) + x, matrix), ("a * 2", y * 2, plain),
                         ("m[0] + a", NDExpr.Arr(np.asmatrix(np.array(new[] { 1.0, 2, 3 }))) + y, matrix), ("m * k", x * NDArray.Scalar(2.0), matrix), ("m", x, matrix), ("a", y, plain),
                     })
                Kind(() => np.evaluate(tree)).Should().Be(expected, "{0}", what);

            Kind(() => np.evaluate(x + np.ones(new Shape(2, 2, 3)))).Should().Be("ValueError: shape too large to be a matrix.");
            np.evaluate(x * 2 + y).ToArray<double>().Should().Equal(3, 6, 1.5, 9, 12, 0.75);
        }

        /// <summary>
        ///     A reduction of a matrix is the matrix's method: 1 x N or N x 1 along an axis, a number without one, and no keyword
        ///     the method lacks. np.ptp, np.argmax and the nan-functions have the shapes that NumPy's own code gives them.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an answer differs from NumPy's.</exception>
        /// <remarks><c>np.count_nonzero(m, 0)</c> is not here: NumPy refuses it (<c>matrix.sum() got an unexpected keyword argument
        ///     'keepdims'</c>), the library's function computes it plain (an open pin of its own).</remarks>
        [NDScoped]
        [TestMethod]
        public void AReductionIsTheMatrixMethod()
        {
            NDArray m = np.asmatrix(Values()), b = Values() > 1, a = Values();
            NDExpr x = m, computed = (NDExpr)m * 1;
            const string f = "float64", i = "int64", o = "bool";
            var reductions = new (string Name, Func<NDExpr, NDAxis?, bool, NDExpr> Of, string Dtype, string Method)[]
            {
                ("sum", (e, k, d) => NDExpr.Sum(e, k, keepdims: d), f, "sum"), ("prod", (e, k, d) => NDExpr.Prod(e, k, keepdims: d), f, "prod"), ("mean", (e, k, d) => NDExpr.Mean(e, k, keepdims: d), f, "mean"), ("var", (e, k, d) => NDExpr.Var(e, k, keepdims: d), f, "var"),
                ("std", (e, k, d) => NDExpr.Std(e, k, keepdims: d), f, "std"), ("max", (e, k, d) => NDExpr.Max(e, k, keepdims: d), f, "max"), ("min", (e, k, d) => NDExpr.Min(e, k, keepdims: d), f, "min"), ("all", (e, k, d) => NDExpr.All(e, k, keepdims: d), o, "all"),
                ("any", (e, k, d) => NDExpr.Any(e, k, keepdims: d), o, "any"), ("nansum", (e, k, d) => NDExpr.NanSum(e, k, keepdims: d), f, "sum"), ("nanprod", (e, k, d) => NDExpr.NanProd(e, k, keepdims: d), f, "prod"), ("nanmean", (e, k, d) => NDExpr.NanMean(e, k, keepdims: d), f, "sum"),
                ("nanmax", (e, k, d) => NDExpr.NanMax(e, k, keepdims: d), f, "max"), ("nanmin", (e, k, d) => NDExpr.NanMin(e, k, keepdims: d), f, "min"), ("argmax", (e, k, d) => NDExpr.ArgMax(e, k?[0], d), i, null), ("argmin", (e, k, d) => NDExpr.ArgMin(e, k?[0], d), i, null),
            };

            using var scope = new AssertionScope();
            foreach (var (name, of, dtype, method) in reductions)
                foreach (var operand in new[] { x, computed })
                {
                    Kind(() => np.evaluate(of(operand, null, false))).Should().Be($"():{dtype}", "np.{0}(m)", name);
                    Kind(() => np.evaluate(of(operand, 0, false))).Should().Be($"matrix(1, 3):{dtype}", "np.{0}(m, 0)", name);
                    Kind(() => np.evaluate(of(operand, 1, false))).Should().Be($"matrix(2, 1):{dtype}", "np.{0}(m, 1)", name);
                    Kind(() => np.evaluate(of(operand, 0, true))).Should().Be(method is null ? $"matrix(1, 3):{dtype}" : $"TypeError: matrix.{method}() got an unexpected keyword argument 'keepdims'", "np.{0}(m, axis=0, keepdims=True)", name);
                }

            foreach (var (what, tree, expected) in new (string, NDExpr, string)[]
                     {
                         ("ptp(m)", NDExpr.Ptp(x), "matrix(1, 1):float64"), ("ptp(m, 0)", NDExpr.Ptp(x, 0), "matrix(1, 3):float64"), ("ptp(m, 1)", NDExpr.Ptp(x, 1), "matrix(1, 2):float64"), ("average(m)", NDExpr.Average(x), "():float64"),
                         ("average(m, 0)", NDExpr.Average(x, 0), "matrix(1, 3):float64"), ("average(m, weights=a)", NDExpr.Average(x, weights: a), "():float64"), ("average(m, 0, [1, 2])", NDExpr.Average(x, 0, np.array(new[] { 1.0, 2 })), "matrix(1, 3):float64"),
                         ("count_nonzero(m)", NDExpr.CountNonzero(x), "():int64"), ("sum(m, (0, 1))", NDExpr.Sum(x, new[] { 0, 1 }), "matrix(1, 1):float64"), ("sum(m, initial=2)", NDExpr.Sum(x, initial: 2), "TypeError: matrix.sum() got an unexpected keyword argument 'initial'"),
                         ("sum(m, where=b)", NDExpr.Sum(x, where: b), "TypeError: matrix.sum() got an unexpected keyword argument 'where'"), ("max(m, initial=2)", NDExpr.Max(x, initial: 2), "TypeError: matrix.max() got an unexpected keyword argument 'initial'"),
                         ("sum(where(b, m, 0), 0)", NDExpr.Sum(NDExpr.Where(b, x, 0), 0), "ndarray(3):float64"), ("sum(m * 2, 0, dtype=float32)", NDExpr.Sum(x * 2, 0, np.float32), "matrix(1, 3):float32"),
                     })
                Kind(() => np.evaluate(tree)).Should().Be(expected, "np.{0}", what);

            np.evaluate(NDExpr.Sum(x * 2, 0)).ToArray<double>().Should().Equal(8, 12, 1.5);
            np.evaluate(NDExpr.Sum(x * 2, 1)).ToArray<double>().Should().Equal(7, 14.5);
            np.evaluate(NDExpr.Sum(x)).flags.writeable.Should().BeTrue("np.evaluate answers with an array of its own");
        }

        /// <summary>
        ///     The keywords beside a matrix: <c>out=</c> comes back as the object it is, a reduction's has the method's two
        ///     dimensions, and <c>dtype=</c>, <c>order=</c> and <c>where=</c> leave the class alone.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when another object, class or error comes
        ///     back.</exception>
        [NDScoped]
        [TestMethod]
        public void TheKeywords()
        {
            NDArray a = Values(), m = np.asmatrix(Values()), b = Values() > 1;
            NDExpr x = m, y = a;
            NDArray plain = np.zeros(new Shape(2, 3)), matrix = np.asmatrix(np.zeros(new Shape(2, 3))), row = np.asmatrix(np.zeros(new Shape(1, 3)));
            using var scope = new AssertionScope();
            np.evaluate(x + 1, @out: plain).Should().BeSameAs(plain, "np.add(m, 1, out=plain)");
            np.evaluate(y + 1, @out: matrix).Should().BeSameAs(matrix, "np.add(a, 1, out=matrix)");
            plain.ToArray<double>().Should().Equal(2, 3, 1.5, 4, 5, 1.25);
            np.evaluate(x + 5, @out: plain, where: b);
            plain.ToArray<double>().Should().Equal(2, 7, 1.5, 8, 9, 1.25);
            np.evaluate(NDExpr.Sum(x, 0), @out: row).Should().BeSameAs(row, "np.sum(m, 0, out=row)");
            row.ToArray<double>().Should().Equal(4, 6, 0.75);
            np.evaluate(NDExpr.Sum(x * 2, 0), @out: row, casting: "unsafe").Should().BeSameAs(row);
            row.ToArray<double>().Should().Equal(8, 12, 1.5);
            var counts = np.asmatrix(np.zeros(new Shape(1, 1), np.int64));
            np.evaluate(NDExpr.CountNonzero(x), @out: counts).Should().BeSameAs(counts);
            counts.GetInt64(0, 0).Should().Be(6);

            Kind(() => np.evaluate(NDExpr.Sum(x, 0), @out: np.zeros(new Shape(3)))).Should().Be("ValueError: output parameter for reduction operation add has the wrong number of dimensions: Found 1 but expected 2 (must match the operand's when keepdims=True)");
            Kind(() => np.evaluate(x + 1, dtype: np.float32)).Should().Be("matrix(2, 3):float32");
            var f = np.evaluate(x + 1, order: 'F');
            Kind(() => f).Should().Be("matrix(2, 3):float64");
            f.flags.f_contiguous.Should().BeTrue();
            FluentActions.Invoking(() => np.evaluate(NDExpr.Sum(x), dtype: np.float32)).Should().Throw<NotSupportedException>("dtype= is refused for a reduction, over a matrix too");
        }

        /// <summary>
        ///     Every way to evaluate: positional operands, handles of both forms, an expression kept over calls whose operands are
        ///     now matrices and now arrays, and a matrix that is only a number.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a route loses the class or keeps one of an
        ///     earlier call.</exception>
        [NDScoped]
        [TestMethod]
        public void EveryRoute()
        {
            NDArray a = Values(), m = np.asmatrix(Values());
            NDExpr sum = NDExpr.Input(0) * 2 + NDExpr.Input(1), rows = NDExpr.Sum(NDExpr.Input(0) * 2, 0);
            using var scope = new AssertionScope();
            var pair = sum.Compile(NPTypeCode.Double, NPTypeCode.Double);
            var reduce = rows.Compile(NPTypeCode.Double);
            for (int round = 0; round < 2; round++)
            {
                Kind(() => np.evaluate(sum, new[] { a, m })).Should().Be("matrix(2, 3):float64");
                Kind(() => np.evaluate(sum, new[] { a, a })).Should().Be("ndarray(2, 3):float64");
                Kind(() => np.evaluate(rows, new[] { m })).Should().Be("matrix(1, 3):float64");
                Kind(() => np.evaluate(rows, new[] { a })).Should().Be("ndarray(3):float64");
                Kind(() => pair.Evaluate(new[] { m, a })).Should().Be("matrix(2, 3):float64");
                Kind(() => pair.Evaluate(new[] { a, a })).Should().Be("ndarray(2, 3):float64");
                Kind(() => reduce.Evaluate(new[] { m })).Should().Be("matrix(1, 3):float64");
                Kind(() => reduce.Evaluate(new[] { a })).Should().Be("ndarray(3):float64");
            }

            Kind(() => ((NDExpr)m + a).Compile().Evaluate()).Should().Be("matrix(2, 3):float64");
            Kind(() => NDExpr.Max((NDExpr)m + a, 1).Compile().Evaluate()).Should().Be("matrix(2, 1):float64");
            var into = np.zeros(new Shape(2, 3));
            ((NDExpr)m + a).Compile().Evaluate(into).Should().BeSameAs(into);
            // An operand that the expression does not read has no say; a 0-d matrix is a number.
            Kind(() => np.evaluate(NDExpr.Input(0) + 1, new[] { a, m })).Should().Be("ndarray(2, 3):float64");
            NDMatrix two = 2.0;
            Kind(() => np.evaluate((NDExpr)a * (NDArray)two)).Should().Be("ndarray(2, 3):float64");
            FluentActions.Invoking(() => np.evaluate(NDExpr.Input(2) + 1, new[] { a, m })).Should().Throw<InvalidOperationException>().WithMessage("Input(2) out of range; compile provided 2 inputs.");
            FluentActions.Invoking(() => np.evaluate(NDExpr.Sum(NDExpr.Input(2)), new[] { a, m })).Should().Throw<InvalidOperationException>();
        }

        /// <summary>
        ///     Random expressions over matrices, arrays, rows and numbers have the class, shape, dtype and bytes of their
        ///     statements, alone and under a reduction along an axis.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an expression differs from its
        ///     statements.</exception>
        [NDScoped]
        [TestMethod]
        public void RandomExpressions_HaveTheirStatementsClass()
        {
            var random = new System.Random(1701);
            NDArray m = np.asmatrix(Values()), n = np.asmatrix(Values() * 3), row = np.asmatrix(np.array(new[] { 0.5, 1.5, 2.5 })), a = Values() + 1, f = np.asmatrix(np.asfortranarray(Values() * 2)), line = np.array(new[] { 2.0, 1, 4 }), k = NDArray.Scalar(1.5);
            NDArray[] leaves = { m, n, row, a, a, f, line, k };
            (NDExpr Tree, NDArray Value) Build(int depth)
            {
                if (depth == 0 || random.Next(6) == 0)
                {
                    var leaf = leaves[random.Next(leaves.Length)];
                    return (leaf, leaf);
                }

                var (x, u) = Build(depth - 1);
                switch (random.Next(10))
                {
                    case 0: return (NDExpr.Sqrt(NDExpr.Abs(x)), np.sqrt(np.abs(u)));
                    case 1: return (-x, np.negative(u));
                    case 2:
                    {
                        var (y, v) = Build(depth - 1);
                        var (z, w) = Build(depth - 1);
                        return (NDExpr.Where(x > y, z, 0.5), np.where(np.greater(u, v), w, 0.5));
                    }
                    case 3: return (NDExpr.Clip(x, 0.5, 3.0), np.clip(u, 0.5, 3.0));
                    default:
                    {
                        var (y, v) = Build(depth - 1);
                        return random.Next(4) switch
                        {
                            0 => (x + y, np.add(u, v)), 1 => (NDExpr.Multiply(x, y), np.multiply(u, v)), 2 => (x - y, np.subtract(u, v)), _ => (NDExpr.Maximum(x, y), np.maximum(u, v)),
                        };
                    }
                }
            }

            string Exactly(NDArray r) => $"{Kind(() => r)} {string.Join(",", r.Shape.strides)} {Convert.ToHexString(r.copy('C').tobytes())}";
            int matrices = 0;
            using var scope = new AssertionScope();
            for (int seed = 0; seed < 120; seed++)
            {
                var (tree, value) = Build(1 + random.Next(4));
                matrices += value is NDMatrix ? 1 : 0;
                Exactly(np.evaluate(tree)).Should().Be(Exactly(value), "expression {0}", seed);
                if (value.ndim == 2)
                {
                    int axis = random.Next(2);
                    Exactly(np.evaluate(NDExpr.Sum(tree, axis))).Should().Be(Exactly(np.sum(value, axis)), "the sum of expression {0} along {1}", seed, axis);
                    Kind(() => np.evaluate(NDExpr.Max(tree, 1 - axis))).Should().Be(Kind(() => np.max(value, 1 - axis)), "the maximum of expression {0}", seed);
                }
            }

            matrices.Should().BeInRange(40, 110, "both classes are among the results");
        }

        /// <summary>
        ///     A chararray keeps its class where NumPy wraps a TEXT result; numbers and bools computed from it are plain, and
        ///     <c>np.where</c> and <c>np.equal</c> do not strip what the class's own operators strip.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a class or a value differs from
        ///     NumPy's.</exception>
        /// <remarks>NumPy 2.5.4 for <c>np.char.array([['ab ', 'c'], ['d', 'e']])</c>.</remarks>
        [NDScoped]
        [TestMethod]
        public void ACharArray_KeepsItsClassForText()
        {
            NDArray c = np.@char.array(np.array(new[] { "ab ", "c", "d", "e" }).reshape(2, 2)), choose = np.array(new[] { true, false, false, true }).reshape(2, 2);
            NDExpr x = NDExpr.Arr(c);
            using var scope = new AssertionScope();
            Kind(() => np.evaluate(NDExpr.Add(x, "x"))).Should().Be("chararray(2, 2):<U4", "np.add(c, 'x')");
            Kind(() => np.evaluate(NDExpr.Add(x, x))).Should().Be("chararray(2, 2):<U6", "np.add(c, c)");
            Kind(() => np.evaluate(NDExpr.Where(choose, x, "x"))).Should().Be("ndarray(2, 2):<U3", "np.where(b, c, 'x')");
            Kind(() => np.evaluate(NDExpr.Equal(x, "ab"))).Should().Be("ndarray(2, 2):bool", "np.equal(c, 'ab')");
            np.evaluate(NDExpr.Equal(x, "ab")).ToArray<bool>().Should().Equal(false, false, false, false);
            Kind(() => np.evaluate(NDExpr.StrLen(x))).Should().Be("ndarray(2, 2):int64");
        }

        /// <summary>
        ///     <c>*</c> is the matrix product where the value on either side is a matrix, however it got there, and
        ///     <c>np.multiply</c> stays element by element. What surrounds the product is computed from its answer.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a class or a value differs from
        ///     NumPy's.</exception>
        /// <remarks>NumPy 2.5.4 for m = [[1, 2], [3, 4]] and r = [[1, 2, 3], [4, 5, 6]], matrices, q = [[1, 1], [0, 2]] and v = [1, 2],
        ///     arrays.</remarks>
        [NDScoped]
        [TestMethod]
        public void TheProductOfAMatrix()
        {
            NDMatrix m = np.matrix(new[,] { { 1.0, 2.0 }, { 3.0, 4.0 } }), r = np.matrix(new[,] { { 1.0, 2.0, 3.0 }, { 4.0, 5.0, 6.0 } });
            NDArray q = np.array(new[,] { { 1.0, 1.0 }, { 0.0, 2.0 } }), v = np.array(new[] { 1.0, 2.0 }), hidden = m;
            NDExpr x = m, y = q, s = x + 1;
            const string f = "matrix(2, 2):float64 ";
            using var scope = new AssertionScope();
            foreach (var (what, tree, expected) in new (string, NDExpr, string)[]
                     {
                         ("m * q", x * q, f + "[1, 5, 3, 11]"), ("m * q of two expressions", x * y, f + "[1, 5, 3, 11]"), ("q * m", y * m, f + "[4, 6, 6, 8]"), ("m * (q)", m * y, f + "[1, 5, 3, 11]"), ("m * m", x * x, f + "[7, 10, 15, 22]"),
                         ("a matrix in a variable of the type NDArray", y * hidden, f + "[4, 6, 6, 8]"), ("np.multiply(m, q)", np.multiply(x, q), f + "[1, 2, 0, 8]"), ("NDExpr.Multiply(q, m)", NDExpr.Multiply(y, x), f + "[1, 2, 0, 8]"),
                         ("v * m", (NDExpr)v * m, "matrix(1, 2):float64 [7, 10]"), ("m * v", x * v, "IncorrectShapeException: shapes (2,2) and (1,2) not aligned: 2 (dim 1) != 1 (dim 0)"), ("r * r.T", (NDExpr)r * r.T, f + "[14, 32, 32, 77]"),
                         ("m * 2", x * 2, f + "[2, 4, 6, 8]"), ("0.5 * m", 0.5 * x, f + "[0.5, 1, 1.5, 2]"),
                         // among other statements
                         ("m * q + 1", x * q + 1, f + "[2, 6, 4, 12]"), ("1 - m * q", 1 - x * q, f + "[0, -4, -2, -10]"), ("(q + 1) * m", (y + 1) * m, f + "[8, 12, 10, 14]"), ("m * 2 * q", x * 2 * q, f + "[2, 10, 6, 22]"), ("-m * q", -x * q, f + "[-1, -5, -3, -11]"),
                         ("m * q > 3", x * q > 3, "matrix(2, 2):bool [False, True, False, True]"), ("(m > 1) * q", (x > 1) * y, f + "[0, 2, 1, 3]"), ("np.multiply(m, q) * q", np.multiply(x, q) * y, f + "[1, 5, 0, 16]"),
                         ("(m + 1) * q + (m + 1)", s * q + s, f + "[4, 11, 8, 19]"), ("(m * q).astype(np.float32)", NDExpr.Cast(x * q, np.float32), "matrix(2, 2):float32 [1, 5, 3, 11]"),
                         // where the values are arrays it is theirs
                         ("q * q + m", y * q + m, f + "[2, 3, 3, 8]"), ("np.where(m > 1, m, 0) * q", np.where(x > 1, x, 0) * y, "ndarray(2, 2):float64 [0, 2, 0, 8]"), ("np.round(m, 1) * q", NDExpr.Round(x, 1) * y, "ndarray(2, 2):float64 [1, 2, 0, 8]"),
                         // beside reductions and functions of whole arrays, inside and around them
                         ("np.sum(m, 0) * q", np.sum(x, 0) * y, "matrix(1, 2):float64 [4, 16]"), ("m * np.mean(m, 1)", x * np.mean(x, 1), "matrix(2, 1):float64 [8.5, 18.5]"), ("m * np.sum(m)", x * np.sum(x), f + "[10, 20, 30, 40]"), ("np.sum(m) * m", np.sum(x) * x, f + "[10, 20, 30, 40]"),
                         ("np.sum(m * q)", np.sum(x * q), "():float64 [20]"), ("np.sum(m * q, 0)", np.sum(x * q, 0), "matrix(1, 2):float64 [4, 16]"), ("np.sum(np.where(m * q > 3, 1, 0))", np.sum(np.where(x * q > 3, 1, 0)), "():int64 [2]"),
                         ("np.cumsum(m, 0) * q", np.cumsum(x, 0) * y, f + "[1, 5, 4, 16]"),
                     })
                Answer(() => np.evaluate(tree)).Should().Be(expected, "{0}", what);
        }

        /// <summary>
        ///     The matrix product through every way to evaluate: the keywords, an operand list, handles, several expressions, and the
        ///     refusals of the call itself, which are those over plain arrays.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a route computes another product, runs a delegate
        ///     twice, or accepts a call that is refused over arrays.</exception>
        [NDScoped]
        [TestMethod]
        public void TheProductOfAMatrix_ThroughEveryRoute()
        {
            NDMatrix m = np.matrix(new[,] { { 1.0, 2.0 }, { 3.0, 4.0 } });
            NDArray q = np.array(new[,] { { 1.0, 1.0 }, { 0.0, 2.0 } }), a = np.array(new[,] { { 1.0, 2.0 }, { 3.0, 4.0 } });
            NDExpr x = m, y = q, product = x * q, both = NDExpr.Input(0) * NDExpr.Input(1);
            const string f = "matrix(2, 2):float64 ";
            using var scope = new AssertionScope();

            NDArray into = np.zeros(new Shape(2, 2));
            np.evaluate(product, @out: into).Should().BeSameAs(into);
            into.ToArray<double>().Should().Equal(1, 5, 3, 11);
            np.evaluate(product + 1, @out: into, where: q > 0).ToArray<double>().Should().Equal(2, 6, 3, 12);
            np.evaluate(product, @out: into, where: q > 1).ToArray<double>().Should().Equal(new double[] { 2, 6, 3, 11 }, "the product is computed whole, and written where the mask is True");
            Answer(() => np.evaluate(product, dtype: np.float32)).Should().Be("matrix(2, 2):float32 [1, 5, 3, 11]");
            var ordered = np.evaluate(product, order: 'F');
            (ordered.flags.f_contiguous, Answer(() => ordered)).Should().Be((true, f + "[1, 5, 3, 11]"));

            Answer(() => np.evaluate(both, new NDArray[] { m, q })).Should().Be(f + "[1, 5, 3, 11]");
            Answer(() => np.evaluate(both, new[] { q, m })).Should().Be(f + "[4, 6, 6, 8]");
            Answer(() => np.evaluate(both, new[] { a, q })).Should().Be("ndarray(2, 2):float64 [1, 2, 0, 8]", "the same expression over arrays");
            Answer(() => np.evaluate(NDExpr.Multiply(NDExpr.Input(0), NDExpr.Input(1)), new NDArray[] { m, q })).Should().Be(f + "[1, 2, 0, 8]");
            var handle = both.Compile(NPTypeCode.Double, NPTypeCode.Double);
            Answer(() => handle.Evaluate(new NDArray[] { m, q })).Should().Be(f + "[1, 5, 3, 11]");
            Answer(() => handle.Evaluate(new[] { a, q })).Should().Be("ndarray(2, 2):float64 [1, 2, 0, 8]");
            Answer(() => (product - x).Compile().Evaluate()).Should().Be(f + "[0, 3, 0, 7]");

            var (first, second) = np.evaluate((product + 1, product * m));
            Answer(() => first).Should().Be(f + "[2, 6, 4, 12]");
            Answer(() => second).Should().Be(f + "[16, 22, 36, 50]", "m * q * m");

            // A delegate runs once for each element, however many statements read its value.
            int calls = 0;
            var v = NDExpr.Call((double e) => { calls++; return e + 1; }, x);
            Answer(() => np.evaluate(v * q + v)).Should().Be(f + "[4, 11, 8, 19]");
            calls.Should().Be(4);
            Answer(() => np.evaluate(np.sum(v) + v * q)).Should().Be(f + "[16, 22, 18, 28]");
            calls.Should().Be(8);

            // Too large to be looked through at once: the operator at its end is found all the same.
            NDExpr many = product, plain = y * q;
            for (int i = 0; i < 300; i++)
                (many, plain) = (many + 1, plain + 1);
            Answer(() => np.evaluate(many)).Should().Be(f + "[301, 305, 303, 311]");
            Answer(() => np.evaluate(plain * m)).Should().Be(f + "[1204, 1806, 1212, 1816]");
            Answer(() => np.evaluate(plain + m)).Should().Be(f + "[302, 303, 303, 308]");

            var fresh = np.evaluate(product);
            fresh.flags.writeable.Should().BeTrue();
            fresh.SetDouble(-1, 0, 0);
            (m.ToArray<double>()[0], q.ToArray<double>()[0]).Should().Be((1.0, 1.0), "the answer has memory of its own");

            foreach (var refused in new Func<NDExpr, NDArray>[]
                     {
                         tree => np.evaluate(tree, new[] { a }), tree => np.evaluate(tree * NDExpr.Input(0), new[] { a }), tree => np.evaluate(tree * NDExpr.Input(0)), tree => np.evaluate(tree, casting: "bad"), tree => np.evaluate(tree, order: 'X'),
                         tree => np.evaluate(tree, @out: np.zeros(new Shape(2, 2), np.int32)), tree => np.evaluate(tree, dtype: np.float32, @out: np.zeros(new Shape(2, 2))), tree => np.evaluate(tree, where: a),
                     })
                Kind(() => refused(product)).Should().Be(Kind(() => refused(y * q))).And.Contain(": ");
            Kind(() => np.evaluate(product, @out: np.zeros(new Shape(3)))).Should().Be(Kind(() => np.evaluate(y, @out: np.zeros(new Shape(3)))), "the product is put into out= as any array is").And.Contain(": ");
            Kind(() => np.evaluate(both, new NDArray[] { m })).Should().Be("InvalidOperationException: Input(1) out of range; compile provided 1 inputs.");
            var gone = q.copy();
            var over = x * gone;
            gone.Dispose();
            FluentActions.Invoking(() => np.evaluate(over)).Should().Throw<ObjectDisposedException>().WithMessage("Cannot evaluate over a disposed NDArray: *");
        }

        /// <summary>
        ///     Random expressions with <c>*</c> over square matrices, arrays and numbers have the class, shape, dtype and values of their
        ///     statements, each of which is the matrix product where one of its two values is a matrix.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an expression differs from its
        ///     statements.</exception>
        [NDScoped]
        [TestMethod]
        public void RandomProducts_AreTheirStatements()
        {
            var random = new System.Random(1702);
            NDArray Square(params double[] values) => np.array(values).reshape(3, 3);
            NDArray m = np.asmatrix(Square(1, 2, 0, 3, 1, 1, 0, 2, 2)), n = np.asmatrix(np.asfortranarray(Square(2, 0, 1, 1, 1, 0, 3, 1, 2))), a = Square(1, 0, 2, 0, 1, 0, 1, 1, 1), b = Square(0, 1, 1, 2, 0, 1, 1, 0, 0), k = NDArray.Scalar(2.0);
            NDArray[] leaves = { m, n, a, a, b, k };
            var built = new List<(NDExpr Tree, NDArray Value)>();
            (NDExpr Tree, NDArray Value) Build(int depth)
            {
                // Now and then a value from before, which then has several readers.
                if (built.Count > 0 && random.Next(8) == 0)
                    return built[random.Next(built.Count)];
                if (depth == 0 || random.Next(7) == 0)
                {
                    var leaf = leaves[random.Next(leaves.Length)];
                    return (leaf, leaf);
                }

                var (x, u) = Build(depth - 1);
                var (y, v) = Build(depth - 1);
                var made = random.Next(9) switch
                {
                    0 => (x + y, np.add(u, v)), 1 => (x - y, np.subtract(u, v)), 2 => (NDExpr.Multiply(x, y), np.multiply(u, v)), 3 => (NDExpr.Where(x > y, x, 1.0), np.where(np.greater(u, v), u, 1.0)),
                    4 => (NDExpr.Sum(x, 0) - y, np.subtract(np.sum(u, 0), v)), _ => (x * y, u is NDMatrix left ? left * v : v is NDMatrix right ? u * right : np.multiply(u, v)),
                };
                built.Add(made);
                return made;
            }

            int matrices = 0, refused = 0;
            using var scope = new AssertionScope();
            for (int seed = 0; seed < 250; seed++)
            {
                built.Clear();
                NDExpr tree = null;
                NDArray value = null;
                try
                {
                    (tree, value) = Build(1 + random.Next(4));
                }
                catch (Exception e) when (e is ValueError or ArgumentException or IncorrectShapeException)
                {
                    refused++;   // a row times a square from the wrong side has no product
                    continue;
                }

                matrices += value is NDMatrix ? 1 : 0;
                Answer(() => np.evaluate(tree)).Should().Be(Answer(() => value), "expression {0}: {1}", seed, tree);
            }

            matrices.Should().BeGreaterThan(80);
            refused.Should().BeLessThan(60);
        }

        /// <summary>
        ///     A chararray's operators are its own: they compare without trailing blanks, repeat and format, and refuse in their own
        ///     words. Its functions, <c>np.equal</c> among them, are those of any text array.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a class, a value or a refusal differs from
        ///     NumPy's.</exception>
        /// <remarks>NumPy 2.5.4 for <c>np.char.array(['ab ', 'cd'])</c> and the text array <c>['ab', 'cd ']</c>.</remarks>
        [NDScoped]
        [TestMethod]
        public void TheOperatorsOfACharArray()
        {
            NDCharArray t = np.@char.array(new[] { "ab ", "cd" }), formats = np.@char.array(new[] { "%d ", "x%s" }), bytes = np.@char.asarray(np.array(new[] { "ab ", "cd" }).astype("S3"));
            NDArray u = np.array(new[] { "ab", "cd " }), n = np.array(new[] { 2L, 3L });
            NDExpr x = t, y = u, f = formats, s = bytes;
            const string noText = "TypeError: comparison of non-string arrays";
            using var scope = new AssertionScope();
            foreach (var (what, tree, expected) in new (string, NDExpr, string)[]
                     {
                         ("t == 'ab'", x == "ab", "ndarray(2):bool [True, False]"), ("t != 'ab'", x != "ab", "ndarray(2):bool [False, True]"), ("np.equal(t, 'ab')", np.equal(x, "ab"), "ndarray(2):bool [False, False]"),
                         ("t == u", x == u, "ndarray(2):bool [True, True]"), ("u == t", y == x, "ndarray(2):bool [True, True]"), ("t < 'b'", x < "b", "ndarray(2):bool [True, False]"), ("'b' > t", "b" > x, "ndarray(2):bool [True, False]"),
                         ("np.where(t == 'ab', 1, 2)", np.where(x == "ab", 1, 2), "ndarray(2):int64 [1, 2]"), ("np.sum(t == 'ab')", np.sum(x == "ab"), "():int64 [1]"), ("(t == 'ab') * 2", (x == "ab") * 2, "ndarray(2):int64 [2, 0]"),
                         ("np.equal(t, u) * n", np.equal(x, u) * n, "ndarray(2):int64 [0, 0]"), ("t + 'x'", x + "x", "chararray(2):<U4 ['ab x', 'cdx']"), ("'x' + t", "x" + x, "chararray(2):<U4 ['xab ', 'xcd']"),
                         ("t * 2", x * 2, "chararray(2):<U6 ['ab ab ', 'cdcd']"), ("t * n", x * n, "chararray(2):<U6 ['ab ab ', 'cdcdcd']"), ("2 * t + '!'", 2 * x + "!", "chararray(2):<U7 ['ab ab !', 'cdcd!']"), ("t * 2.5", x * 2.5, "ValueError: Can only multiply by integers"),
                         ("f % n", f % n, "chararray(2):<U2 ['2 ', 'x3']"), ("f % 7", f % 7, "chararray(2):<U2 ['7 ', 'x7']"), ("5 % t", 5 % x, "TypeError: unsupported operand type(s) for %: 'int' and 'chararray'"),
                         ("t == None", x == null, noText), ("None == t", null == x, noText), ("t < None", x < null, noText), ("np.equal(t, None)", np.equal(x, null), "ValueError: Can only create a chararray from string data."), ("t == 5", x == 5, noText), ("t < 5", x < 5, noText),
                         // Python's bytes and str do not compare: == is one False, which NumSharp has as a 0-d array.
                         ("s == 'ab'", s == "ab", "():bool [False]"), ("s < 'ab'", s < "ab", "TypeError: '<' not supported between instances of 'chararray' and 'str'"), ("s == s", s == (NDExpr)bytes, "ndarray(2):bool [True, True]"),
                     })
                Answer(() => np.evaluate(tree)).Should().Be(expected, "{0}", what);
        }
    }
}
