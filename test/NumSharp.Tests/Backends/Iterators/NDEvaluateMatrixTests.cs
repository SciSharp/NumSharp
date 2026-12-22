using System;
using System.Collections.Generic;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     np.evaluate over a <c>numpy.matrix</c> or a chararray gives what the unfused statements give: the class travels from one
    ///     function to the next, and a reduction is the matrix's own method, which keeps two dimensions.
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
    }
}
