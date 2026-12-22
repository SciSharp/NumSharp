using System;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     An expression that is kept, a hoisted tree or a compiled handle, meets its arrays again at every evaluation: a disposed
    ///     one is refused, because its memory may belong to another array by then, and one that was given other data is read as it
    ///     is now.
    /// </summary>
    /// <remarks>The disposed arrays here are views of arrays that live, so that a missing check reads and writes memory the test
    ///     owns. The five cases the 2026-12-22 review found are pinned in <c>OpenBugs.NDExpr.Lifetime.cs</c>.</remarks>
    [TestClass]
    public class NDEvaluateLifetimeTests
    {
        /// <summary>Expressions of three arrays that take every route of an evaluation: one kernel, the statements NumPy runs on
        ///     their own, streamed and statement reductions, a reduction's arguments, the two inputs of an average.</summary>
        private static readonly (string What, Func<NDExpr, NDExpr, NDExpr, NDExpr> Of)[] Expressions =
        {
            ("a * b + c", (a, b, c) => a * b + c),
            ("where(a > 0, b, c)", (a, b, c) => NDExpr.Where(a > 0, b, c)),
            ("select([a > 0], [b], c)", (a, b, c) => NDExpr.Select(new[] { a > 0 }, new[] { b }, c)),
            ("fmax(a * 2, b) + c", (a, b, c) => NDExpr.FMax(a * 2, b) + c),
            ("clip(a, b, c)", (a, b, c) => NDExpr.Clip(a, b, c)),
            ("power(a, b) * c", (a, b, c) => NDExpr.Power(a, b) * c),
            ("sum(a * b * c)", (a, b, c) => NDExpr.Sum(a * b * c)),
            ("sum(a, where: b > c)", (a, b, c) => NDExpr.Sum(a, where: b > c)),
            ("var(a * b + c, axis 0)", (a, b, c) => NDExpr.Var(a * b + c, 0)),
            ("average(a + b, weights: c)", (a, b, c) => NDExpr.Average(a + b, weights: c)),
            ("argmax(a - b + c)", (a, b, c) => NDExpr.ArgMax(a - b + c)),
        };

        /// <summary>Three views of the first three elements of new six-element arrays.</summary>
        /// <param name="owners">Receives the arrays they are views of.</param>
        /// <returns>The views.</returns>
        private static NDArray[] Views(out NDArray[] owners)
        {
            owners = new[] { np.array(new double[] { 1, 2, 3, 4, 5, 6 }), np.array(new double[] { 2, 2, 2, 5, 5, 5 }), np.array(new double[] { 3, 1, 4, 1, 5, 9 }) };
            return owners.Select(o => o["0:3"]).ToArray();
        }

        /// <summary>The text of the refusal of a disposed operand.</summary>
        /// <param name="what">What was disposed.</param>
        /// <returns>The message, with the object's name that .NET appends as a wildcard.</returns>
        private static string Refusal(string what)
            => $"Cannot evaluate over a disposed NDArray: {what} was disposed, and its buffer may already belong to another array.*";

        // ---------------------------------------------------------------------
        // Disposed arrays
        // ---------------------------------------------------------------------

        /// <summary>
        ///     Each array of a call is looked at, whatever the expression does with it and however it is evaluated: a kept tree, a
        ///     tree over positional operands, a handle of either. The refusal says which array it was.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an evaluation goes on.</exception>
        [NDScoped]
        [TestMethod]
        public void EveryOperandOfEveryRoute()
        {
            using var scope = new AssertionScope();
            foreach (var (what, of) in Expressions)
                for (int gone = 0; gone < 3; gone++)
                {
                    var arrays = Views(out _);
                    var tree = of(arrays[0], arrays[1], arrays[2]);
                    var positional = of(NDExpr.Input(0), NDExpr.Input(1), NDExpr.Input(2));
                    var handle = of(arrays[0], arrays[1], arrays[2]).Compile();
                    var positionalHandle = positional.Compile(NPTypeCode.Double, NPTypeCode.Double, NPTypeCode.Double);
                    var routes = new (string Name, Func<NDArray> Run)[]
                    {
                        ("tree", () => np.evaluate(tree)), ("handle", () => handle.Evaluate()), ("tree and operands", () => np.evaluate(positional, arrays)),
                        ("handle and operands", () => positionalHandle.Evaluate(arrays)),
                        ("a tree built now", () => np.evaluate(of(NDExpr.Arr(arrays[0]), NDExpr.Arr(arrays[1]), NDExpr.Arr(arrays[2])))),
                    };
                    foreach (var (name, run) in routes)
                        run.Should().NotThrow("{0}, {1}: the arrays live", what, name);
                    arrays[gone].Dispose();
                    foreach (var (name, run) in routes)
                        run.Should().Throw<ObjectDisposedException>("{0}, {1}: array {2} is gone", what, name, gone)
                            .WithMessage(Refusal($"operand {gone} (counted from 0, each array once)"));
                }
        }

        /// <summary>
        ///     <c>out=</c> and <c>where=</c> are looked at too, before anything is written; and a disposed operand leaves
        ///     <c>out=</c> as it was.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an evaluation goes on, or something was
        ///     written.</exception>
        [NDScoped]
        [TestMethod]
        public void OutAndWhere()
        {
            NDArray x = np.array(new double[] { 10, 20, 30 }), owner = np.array(new double[] { 1, 2, 3, 4, 5, 6 }), flags = np.array(new[] { true, false, true, true, true, true });
            NDExpr tree = (NDExpr)x * 2;
            var handle = ((NDExpr)x * 2).Compile();
            using var scope = new AssertionScope();

            NDArray gone = owner["3:6"], noMask = flags["0:3"];
            gone.Dispose();
            noMask.Dispose();
            foreach (var (what, act) in new (string, Action)[]
                     {
                         ("out=", () => np.evaluate(tree, @out: gone)), ("out=", () => handle.Evaluate(gone)), ("out=", () => np.evaluate(NDExpr.Input(0) + 1, new[] { x }, gone)),
                         ("out=", () => np.evaluate(NDExpr.FMax(x, 2), @out: gone)), ("out=", () => np.evaluate(NDExpr.Cast(x, np.float32), @out: gone)),
                         ("where=", () => np.evaluate(tree, @out: owner["0:3"], where: noMask)), ("where=", () => np.evaluate(tree, where: noMask)),
                     })
                act.Should().Throw<ObjectDisposedException>().WithMessage(Refusal(what));

            NDArray view = x["0:3"], target = owner["0:3"];
            var later = (NDExpr)view * 2;
            view.Dispose();
            Action write = () => np.evaluate(later, @out: target);
            write.Should().Throw<ObjectDisposedException>();
            owner.ToArray<double>().Should().Equal(new double[] { 1, 2, 3, 4, 5, 6 }, "nothing was written");
        }

        /// <summary>
        ///     What is not disposed stays usable: a view of a disposed array holds the memory by itself, an array disposed twice is
        ///     no different, and a tree works again with a living array in the disposed one's place.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when one of them is refused, or gives other
        ///     values.</exception>
        [NDScoped]
        [TestMethod]
        public void ViewsOfADisposedArray_StayUsable()
        {
            var owner = np.array(new double[] { 1, 2, 3, 4, 5, 6 });
            NDArray view = owner["::2"], single = np.squeeze(owner["1:2"]);
            NDExpr tree = (NDExpr)view * single + 1, overOwner = (NDExpr)owner * 2;
            np.evaluate(overOwner).Dispose();
            owner.Dispose();
            using (var other = np.full(new Shape(6), 777.0))
                np.evaluate(tree).ToArray<double>().Should().Equal(3, 7, 11);

            Action gone = () => np.evaluate(overOwner);
            gone.Should().Throw<ObjectDisposedException>();
            view.Dispose();
            view.Dispose();
            Action both = () => np.evaluate(tree);
            both.Should().Throw<ObjectDisposedException>().WithMessage(Refusal("operand 0 (counted from 0, each array once)"));
        }

        /// <summary>
        ///     An operator captures an array under the conversion's rule, in either position: a disposed one is refused at once, a
        ///     null one is an <see cref="ArgumentNullException"/>.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an operator captures one.</exception>
        [NDScoped]
        [TestMethod]
        public void MixedOperators_CheckAtOnce()
        {
            NDExpr x = np.array(new[] { 1, 2, 3 });
            var gone = np.array(new[] { 4, 5, 6 });
            gone.Dispose();
            using var scope = new AssertionScope();
            foreach (var (form, of) in new (string, Func<NDArray, NDExpr>)[]
                     {
                         ("x + a", a => x + a), ("a + x", a => a + x), ("x - a", a => x - a), ("a - x", a => a - x), ("x * a", a => x * a), ("a * x", a => a * x),
                         ("x / a", a => x / a), ("a / x", a => a / x), ("x % a", a => x % a), ("a % x", a => a % x), ("x & a", a => x & a), ("a & x", a => a & x),
                         ("x | a", a => x | a), ("a | x", a => a | x), ("x ^ a", a => x ^ a), ("a ^ x", a => a ^ x),
                     })
            {
                Action disposed = () => of(gone), none = () => of(null);
                disposed.Should().Throw<ObjectDisposedException>("{0}", form);
                none.Should().Throw<ArgumentNullException>("{0}", form);
                np.evaluate(of(np.array(new[] { 4, 5, 6 }))).size.Should().Be(3, "{0} over a living array", form);
            }
        }

        // ---------------------------------------------------------------------
        // Arrays that were given other data
        // ---------------------------------------------------------------------

        /// <summary>
        ///     A kept tree reads its arrays as they are at the evaluation, whatever was put into them since: other values, another
        ///     dtype, narrower and wider, in a streamed operand and in a 0-d one, back and forth.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a kept tree and one built now
        ///     differ.</exception>
        [NDScoped]
        [TestMethod]
        public void KeptTree_FollowsItsArrays()
        {
            using var scope = new AssertionScope();
            foreach (var (what, of) in Expressions)
            {
                NDArray a = np.array(new long[] { 1, 2, 3 }), b = np.array(new long[] { 2, 2, 2 }), c = np.array(new long[] { 3, 1, 4 });
                var kept = of(a, b, c);
                foreach (var (step, change) in new (string, Action)[]
                         {
                             ("as built", () => { }), ("a: other values", () => a.ReplaceData(new long[] { 5, 6, 7 }, typeof(long))),
                             ("a: float64", () => a.ReplaceData(new[] { 1.5, 2.5, 3.5 }, typeof(double))), ("b: float32", () => b.ReplaceData(new[] { 0.5f, 1.5f, 2.5f }, typeof(float))),
                             ("c: int16", () => c.ReplaceData(new short[] { 7, 8, 9 }, typeof(short))), ("a: int64 again", () => a.ReplaceData(new long[] { 1, 2, 3 }, typeof(long))),
                             ("b: complex", () => b.ReplaceData(new System.Numerics.Complex[] { 1, 2, 3 }, typeof(System.Numerics.Complex))),
                         })
                {
                    change();
                    // np.greater and np.clip have an answer for complex numbers, the reductions' masks and weights too: whatever a
                    // tree built now says, the kept one says.
                    Outcome(() => np.evaluate(kept)).Should().Be(Outcome(() => np.evaluate(of(a, b, c))), "{0}, {1}", what, step);
                }
            }
        }

        /// <summary>What a call gives, as one line.</summary>
        /// <param name="call">The call.</param>
        /// <returns>The result's dtype, shape and bytes, or the exception's type and message.</returns>
        private static string Outcome(Func<NDArray> call)
        {
            try
            {
                using var r = call();
                return NDEvaluateSharedNodeTests.Text(r);
            }
            catch (Exception e)
            {
                return $"{e.GetType().Name}: {e.Message}";
            }
        }

        /// <summary>
        ///     A 0-d operand is read as a parameter of the kernel. A kept tree reads it with its dtype of the moment.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for the old dtype's reading.</exception>
        [NDScoped]
        [TestMethod]
        public void KeptTree_FollowsAScalarOperand()
        {
            NDArray x = np.array(new float[] { 1, 2, 3 }), k = np.array(2L);
            var kept = (NDExpr)x * k;
            np.evaluate(kept).typecode.Should().Be(NPTypeCode.Double, "float32 with an int64 array");
            k.ReplaceData(new[] { 0.5f }, typeof(float));
            var r = np.evaluate(kept);
            r.typecode.Should().Be(NPTypeCode.Single);
            r.ToArray<float>().Should().Equal(0.5f, 1f, 1.5f);
        }

        /// <summary>
        ///     A handle is compiled for its dtypes. Over an array that has another one now it asks to be compiled again, and works
        ///     again when the dtype is back.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another message, or none.</exception>
        [NDScoped]
        [TestMethod]
        public void Handle_SaysWhichDtypesItWasCompiledFor()
        {
            NDArray a = np.array(new long[] { 1, 2, 3 }), b = np.array(new long[] { 4, 5, 6 });
            var handle = ((NDExpr)a * b).Compile();
            handle.Evaluate().ToArray<long>().Should().Equal(4, 10, 18);
            b.ReplaceData(new[] { 0.5f, 1.5f, 2.5f }, typeof(float));
            Action act = () => handle.Evaluate();
            act.Should().Throw<InvalidOperationException>().WithMessage(
                "this handle was compiled for operand dtypes (int64, int64), but its arrays are (int64, float32) now (replaced in place) — compile the expression again.");
            handle.Expression.Compile().Evaluate().typecode.Should().Be(NPTypeCode.Double);
            b.ReplaceData(new long[] { 1, 1, 2 }, typeof(long));
            handle.Evaluate().ToArray<long>().Should().Equal(1, 2, 6);
        }

        /// <summary>
        ///     A handle's result lies in memory as np.evaluate's does, which is as NumPy's would.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for other strides.</exception>
        /// <remarks>The handle's result was row-major for permuted operands, and for column-major ones beside a row.</remarks>
        [NDScoped]
        [TestMethod]
        public void Handle_LaysItsResultOutAsEvaluateDoes()
        {
            NDArray f = np.asfortranarray(np.arange(12.0).reshape(3, 4)), row = np.arange(4.0), p = np.arange(24.0).reshape(2, 3, 4).transpose(new[] { 1, 2, 0 });
            using var scope = new AssertionScope();
            foreach (var (what, tree) in new[] { ("F * 2", (NDExpr)f * 2), ("F + row", (NDExpr)f + row), ("P * 2", (NDExpr)p * 2), ("select over F", NDExpr.Select(new[] { (NDExpr)f > 2 }, new NDExpr[] { f }, 0)) })
                tree.Compile().Evaluate().strides.Should().Equal(np.evaluate(tree).strides, "{0}", what);
            var positional = NDExpr.Input(0) + NDExpr.Input(1);
            positional.Compile(NPTypeCode.Double, NPTypeCode.Double).Evaluate(new[] { f, row }).strides.Should().Equal(np.evaluate(positional, new[] { f, row }).strides);
        }
    }
}
