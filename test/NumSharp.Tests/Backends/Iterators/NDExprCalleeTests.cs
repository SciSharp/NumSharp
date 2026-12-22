using System;
using System.Linq;
using System.Linq.Expressions;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     The objects an expression calls, closures and instances, are inputs of its evaluation: every evaluation runs its own,
    ///     whatever kernel it shares, whichever way it is started, on every thread and inside another evaluation; and nothing keeps
    ///     them once the expression is gone.
    /// </summary>
    /// <remarks>The costs are pinned in <c>OpenBugs.NDExpr.Delegates.cs</c>.</remarks>
    [TestClass]
    public class NDExprCalleeTests
    {
        /// <summary>An object with a method for each way to be called.</summary>
        private class Scale
        {
            /// <summary>The factor, read at every call.</summary>
            internal double By;

            /// <summary>An ordinary method.</summary>
            /// <param name="v">The element.</param>
            /// <returns>The product.</returns>
            public double Apply(double v) => v * By;

            /// <summary>A method that the derived class overrides.</summary>
            /// <param name="v">The element.</param>
            /// <returns>The product.</returns>
            public virtual double Virtual(double v) => v * By;
        }

        /// <summary>An object whose method hides another.</summary>
        private sealed class Doubled : Scale
        {
            /// <inheritdoc/>
            public override double Virtual(double v) => v * By * 2;

            /// <summary>A delegate to the base class's implementation, which no virtual call reaches.</summary>
            /// <returns>The delegate.</returns>
            internal Func<double, double> OfTheBase() => base.Virtual;
        }

        /// <summary>A struct with a method; a delegate to it is bound to a copy in a box.</summary>
        private struct Shift
        {
            /// <summary>The summand.</summary>
            internal double By;

            /// <summary>Adds.</summary>
            /// <param name="v">The element.</param>
            /// <returns>The sum.</returns>
            public double Apply(double v) => v + By;
        }

        /// <summary>A delegate type of the test's own.</summary>
        /// <param name="v">The element.</param>
        /// <returns>Its image.</returns>
        private delegate double Own(double v);

        /// <summary>A generic method whose closure is of a generic class.</summary>
        /// <typeparam name="T">A type the closure's class depends on.</typeparam>
        /// <param name="k">The factor.</param>
        /// <returns>The closure.</returns>
        private static Func<double, double> Generic<T>(double k) => v => v * k + Unsafe.SizeOf<T>();

        /// <summary>A static method a delegate can be bound to by its first argument.</summary>
        /// <param name="box">The first argument.</param>
        /// <param name="v">The element.</param>
        /// <returns>The product.</returns>
        private static double Closed(Scale box, double v) => v * box.By;

        /// <summary>The operand of these tests.</summary>
        /// <returns>[1, 2, 3, 4].</returns>
        private static NDArray X() => np.array(new double[] { 1, 2, 3, 4 });

        // ---------------------------------------------------------------------
        // Every kind of delegate
        // ---------------------------------------------------------------------

        /// <summary>
        ///     Whatever a delegate is made of, an expression computes what invoking it does: lambdas, closures, methods of
        ///     objects and structs, overrides and the base implementation they hide, several handlers, delegates built at run
        ///     time.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when another method runs or another object is
        ///     read.</exception>
        [NDScoped]
        [TestMethod]
        public void EveryKindOfDelegate_ComputesWhatInvokingItDoes()
        {
            var x = X();
            double k = 2.5;
            Scale three = new Scale { By = 3 }, doubled = new Doubled { By = 3 };
            int seen = 0;
            Func<double, double> several = v => v + ++seen * 0;
            several += three.Apply;
            var built = new DynamicMethod("Half", typeof(double), new[] { typeof(double) });
            var il = built.GetILGenerator();
            il.Emit(OpCodes.Ldarg_0);
            il.Emit(OpCodes.Ldc_R8, 0.5);
            il.Emit(OpCodes.Mul);
            il.Emit(OpCodes.Ret);
            Expression<Func<double, double>> written = v => v * k + 1;

            using var scope = new AssertionScope();
            foreach (var (what, f) in new (string, Delegate)[]
                     {
                         ("a lambda", (Func<double, double>)(v => v * v)), ("a closure", (Func<double, double>)(v => v * k)), ("a static method", (Func<double, double>)System.Math.Sqrt), ("an instance method", (Func<double, double>)three.Apply),
                         ("a virtual method", (Func<double, double>)three.Virtual), ("an override", (Func<double, double>)doubled.Virtual), ("the implementation an override hides", ((Doubled)doubled).OfTheBase()),
                         ("a struct's method", (Func<double, double>)new Shift { By = 10 }.Apply), ("a generic closure", Generic<string>(k)), ("another instance of it", Generic<int>(k)), ("two handlers", several),
                         ("a delegate type of its own", (Own)(v => v - k)), ("a method built at run time", built.CreateDelegate(typeof(Func<double, double>))), ("a compiled expression", written.Compile()), ("an interpreted one", written.Compile(preferInterpretation: true)),
                         ("a static method bound to its first argument", Delegate.CreateDelegate(typeof(Func<double, double>), three, typeof(NDExprCalleeTests).GetMethod(nameof(Closed), System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!)),
                     })
            {
                var expected = x.ToArray<double>().Select(v => (double)f.DynamicInvoke(v)).ToArray();
                seen = 0;
                np.evaluate(NDExpr.Call(f, x)).ToArray<double>().Should().Equal(expected, "{0}", what);
                if (ReferenceEquals(f, several))
                    seen.Should().Be(4, "the first handler runs too");
                np.evaluate(NDExpr.Call(f, (NDExpr)x + 1) * 2 - x).ToArray<double>().Should().Equal(x.ToArray<double>().Select(v => (double)f.DynamicInvoke(v + 1) * 2 - v), "{0} inside a formula", what);
            }

            // a method found by reflection, on an object: a virtual one runs the override
            NDArray Reflected(string method, object target) => np.evaluate(NDExpr.Call(target.GetType().GetMethod(method), target, x));
            Reflected(nameof(Scale.Apply), three).ToArray<double>().Should().Equal(new double[] { 3, 6, 9, 12 });
            np.evaluate(NDExpr.Call(typeof(Scale).GetMethod(nameof(Scale.Virtual)), doubled, x)).ToArray<double>().Should().Equal(new double[] { 6, 12, 18, 24 }, "a MethodInfo of the base class dispatches");
            Reflected(nameof(Shift.Apply), new Shift { By = 10 }).ToArray<double>().Should().Equal(new double[] { 11, 12, 13, 14 }, "a boxed struct");
        }

        /// <summary>
        ///     One expression may call several objects, one of them several times, and each call reaches its own; an object's state is
        ///     the one it has when the element is computed.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when two objects are confused.</exception>
        [NDScoped]
        [TestMethod]
        public void SeveralObjects_InOneExpression()
        {
            var x = X();
            Func<double, double> Times(double k) => v => v * k;
            Func<double, double> two = Times(2), five = Times(5);
            np.evaluate(NDExpr.Call(two, x) + NDExpr.Call(five, x) * 100 + NDExpr.Call(two, (NDExpr)x + 1) * 10_000).ToArray<double>()
                .Should().Equal(new double[] { 40502, 61004, 81506, 102008 }, "2x + 500x + 20000(x + 1)");
            np.evaluate(NDExpr.Call(two, NDExpr.Call(five, NDExpr.Call(two, x)))).ToArray<double>().Should().Equal(new double[] { 20, 40, 60, 80 }, "one inside the other");

            // the same structure with the objects in other places is another program
            np.evaluate(NDExpr.Call(two, x) - NDExpr.Call(five, x)).ToArray<double>().Should().Equal(new double[] { -3, -6, -9, -12 });
            np.evaluate(NDExpr.Call(five, x) - NDExpr.Call(two, x)).ToArray<double>().Should().Equal(new double[] { 3, 6, 9, 12 });
            np.evaluate(NDExpr.Call(two, x) - NDExpr.Call(two, x)).ToArray<double>().Should().Equal(new double[4]);

            var scale = new Scale { By = 1 };
            var tree = NDExpr.Call(typeof(Scale).GetMethod(nameof(Scale.Apply)), scale, x);
            np.evaluate(tree).ToArray<double>().Should().Equal(new double[] { 1, 2, 3, 4 });
            scale.By = 7;
            np.evaluate(tree).ToArray<double>().Should().Equal(new double[] { 7, 14, 21, 28 }, "the object is read, not copied");
        }

        // ---------------------------------------------------------------------
        // Every way to evaluate
        // ---------------------------------------------------------------------

        /// <summary>
        ///     Two closures of one lambda keep apart in every route of an evaluation, although they share its programs and kernels:
        ///     kept trees and handles used in turn, positional trees, one kernel and several, statements, branches, reductions and
        ///     their masks, text beside numbers, the kernels of the custom-op API.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when one closure answers for the
        ///     other.</exception>
        [NDScoped]
        [TestMethod]
        public void ClosuresOfOneLambda_KeepApart_InEveryRoute()
        {
            NDArray x = X(), m = np.arange(12.0).reshape(3, 4), names = np.array(new[] { "a", "b", "a", "c" }), many = np.arange(5000.0);
            Func<double, double> Times(double k) => v => v * k;
            using var scope = new AssertionScope();
            foreach (var (what, of, expected) in new (string, Func<Func<double, double>, NDExpr>, Func<double, NDArray>)[]
                     {
                         ("alone", f => NDExpr.Call(f, x), k => x * k), ("inside", f => NDExpr.Call(f, x) + (NDExpr)x * 2, k => x * k + x * 2), ("beside a repeated row", f => (NDExpr)m + NDExpr.Call(f, x), k => m + x * k),
                         ("over a number", f => (NDExpr)x + NDExpr.Call(f, 3.0), k => x + 3 * k), ("fmax", f => NDExpr.FMax(NDExpr.Call(f, x), 4.0) - x, k => np.fmax(x * k, 4.0) - x), ("in a branch", f => NDExpr.Where((NDExpr)x > 2, NDExpr.Call(f, x), 0), k => np.where(x > 2, x * k, 0)),
                         ("sum", f => NDExpr.Sum(NDExpr.Call(f, m), 0), k => np.sum(m * k, 0)), ("mask of a mean", f => NDExpr.Mean(m, where: NDExpr.Call(f, m) > 9), k => np.mean(m, where: (m * k > 9).MakeGeneric<bool>())), ("argmax", f => NDExpr.ArgMax(NDExpr.Call(f, x)), k => np.argmax(x * k)),
                         ("average", f => NDExpr.Average(x, weights: NDExpr.Call(f, x) + 1), k => np.average(x, weights: x * k + 1)), ("beside text", f => NDExpr.Where(NDExpr.Equal(names, "a"), NDExpr.Call(f, x), 0), k => np.where(np.equal(names, "a"), x * k, 0)),
                         ("in a large tree", f => Enumerable.Range(0, 90).Aggregate(NDExpr.Call(f, many), (tree, i) => tree * 0.5 + many), k => Enumerable.Range(0, 90).Aggregate(many * k, (value, i) => value * 0.5 + many)),
                     })
            {
                // two of each, evaluated in turn
                NDExpr[] trees = { of(Times(2)), of(Times(3)) };
                var handles = trees.Select(t => t.Compile()).ToArray();
                for (int round = 0; round < 2; round++)
                    for (int i = 0; i < 2; i++)
                    {
                        var right = expected(i + 2.0).ToArray<double>();
                        np.evaluate(trees[i]).astype(np.float64).ToArray<double>().Should().Equal(right, "{0}, closure {1}", what, i);
                        handles[i].Evaluate().astype(np.float64).ToArray<double>().Should().Equal(right, "{0}, the handle of closure {1}", what, i);
                        np.evaluate(of(Times(i + 2))).astype(np.float64).ToArray<double>().Should().Equal(right, "{0}, a new closure {1}", what, i);
                    }
            }

            // positional trees and handles
            NDExpr[] positional = { NDExpr.Call(Times(2), NDExpr.Input(1)) - NDExpr.Input(0), NDExpr.Call(Times(3), NDExpr.Input(1)) - NDExpr.Input(0) };
            var pinned = positional.Select(t => t.Compile(NPTypeCode.Double, NPTypeCode.Double)).ToArray();
            for (int i = 0; i < 2; i++)
            {
                np.evaluate(positional[i], new[] { x, x }).ToArray<double>().Should().Equal(x.ToArray<double>().Select(v => v * (i + 1)), "positions, closure {0}", i);
                pinned[1 - i].Evaluate(new[] { x, x }).ToArray<double>().Should().Equal(x.ToArray<double>().Select(v => v * (2 - i)), "a pinned handle, closure {0}", 1 - i);
            }
        }

        /// <summary>
        ///     The kernels of the custom-op API bring their closure themselves, also when two trees are compiled under one key, which
        ///     gives them one kernel.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when one kernel runs the other's
        ///     closure.</exception>
        [NDScoped]
        [TestMethod]
        public unsafe void RawKernels_BringTheirClosures()
        {
            NDArray x = X(), y = np.zeros(new Shape(4));
            Func<double, double> Times(double k) => v => v * k;
            double[] Run(NDInnerLoopFunc kernel)
            {
                void** at = stackalloc void*[] { x.Address, y.Address };
                long* steps = stackalloc long[] { 8, 8 };
                kernel(at, steps, 4, null);
                return y.ToArray<double>();
            }

            var types = new[] { NPTypeCode.Double };
            NDInnerLoopFunc[] typed = { NDExpr.Call(Times(2), NDExpr.Input(0)).CompileNumPy(types, out _), NDExpr.Call(Times(3), NDExpr.Input(0)).CompileNumPy(types, out _) };
            NDInnerLoopFunc[] keyed = { NDExpr.Call(Times(4), NDExpr.Input(0)).Compile(types, NPTypeCode.Double, "callees_one_key"), NDExpr.Call(Times(5), NDExpr.Input(0)).Compile(types, NPTypeCode.Double, "callees_one_key") };
            for (int round = 0; round < 2; round++)
            {
                Run(typed[0]).Should().Equal(new double[] { 2, 4, 6, 8 });
                Run(typed[1]).Should().Equal(new double[] { 3, 6, 9, 12 });
                Run(keyed[0]).Should().Equal(new double[] { 4, 8, 12, 16 });
                Run(keyed[1]).Should().Equal(new double[] { 5, 10, 15, 20 });
            }
        }

        /// <summary>
        ///     A delegate may evaluate expressions itself, also the one it is part of, with closures of their own; when it throws,
        ///     the exception arrives, and neither the tree nor the thread is left with anything of the evaluation.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an inner evaluation disturbs the outer
        ///     one.</exception>
        /// <exception cref="InvalidOperationException">What one of the delegates throws; the test expects it from the
        ///     evaluation.</exception>
        [NDScoped]
        [TestMethod]
        public void EvaluationsInsideAnEvaluation()
        {
            var x = X();
            Func<double, double> Times(double k) => v => v * k;
            NDExpr tree = null;
            int depth = 0;
            Func<double, double> nests = v =>
            {
                // the same expression over the same arrays, two levels down, between the elements of the outer one
                if (depth == 2)
                    return v;
                depth++;
                using var inner = np.evaluate(tree);
                using var other = np.evaluate(NDExpr.Call(Times(10), x) + NDExpr.Call(Times(100), x));
                depth--;
                return v + inner.GetDouble(0) + other.GetDouble(1);
            };
            tree = NDExpr.Call(nests, x) * NDExpr.Call(Times(2), x);
            // f2(v) = v; f1(v) = v + f2(1) * 2 + 220 = v + 222; f0(v) = v + f1(1) * 2 + 220 = v + 666
            np.evaluate(tree).ToArray<double>().Should().Equal(x.ToArray<double>().Select(v => (v + 666) * 2 * v));

            bool throws = true;
            var failing = NDExpr.Call((double v) => throws && v > 2 ? throw new InvalidOperationException("at three") : v * 3, x);
            FluentActions.Invoking(() => np.evaluate(failing)).Should().ThrowExactly<InvalidOperationException>().WithMessage("at three");
            NDExprCallees.Current().Should().BeNull("the thread refers to nothing of the evaluation that failed");
            throws = false;
            np.evaluate(failing).ToArray<double>().Should().Equal(new double[] { 3, 6, 9, 12 }, "the tree still works");
            NDExprCallees.Current().Should().BeNull();
        }

        /// <summary>
        ///     Threads that evaluate closures of one lambda at the same time share its kernel and nothing else, whether each builds
        ///     its tree or all use one that is kept.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a thread gets another's
        ///     closure.</exception>
        [TestMethod]
        public void ManyThreads_ManyClosures()
        {
            using var x = X();
            var shared = NDExpr.Call((double v) => v * 1.5, NDExpr.Input(0)) + 1;
            Parallel.For(0, 200, i =>
            {
                double k = i;
                using var own = np.evaluate(NDExpr.Call((double v) => v * k, x) + NDExpr.Call((double v) => v + k, x));
                own.ToArray<double>().Should().Equal(new[] { 1.0, 2, 3, 4 }.Select(v => v * k + v + k), "closure {0}", i);
                using var y = np.array(new[] { k, k + 1 });
                using var kept = np.evaluate(shared, new[] { y });
                kept.ToArray<double>().Should().Equal(new[] { k * 1.5 + 1, (k + 1) * 1.5 + 1 }, "operands {0}", i);
            });
        }

        // ---------------------------------------------------------------------
        // Lifetime
        // ---------------------------------------------------------------------

        /// <summary>
        ///     What a closure captured can be collected as soon as the last thing the caller holds is gone, whichever way it was
        ///     evaluated; a handle or a kernel that is held keeps it.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a cache keeps a closure, or a handle loses
        ///     it.</exception>
        [TestMethod]
        public void NothingKeepsAClosure()
        {
            using var x = X();
            var gone = new[]
            {
                Evaluated(x, tree => np.evaluate(tree)), Evaluated(x, tree => tree.Compile().Evaluate()), Evaluated(x, tree => np.evaluate(NDExpr.Sum(tree))), Evaluated(x, tree => np.evaluate(NDExpr.FMax(tree, 1.0) + tree)),
                Evaluated(NDExpr.Input(0), tree => np.evaluate(tree, new[] { x })), Evaluated(NDExpr.Input(0), tree => tree.Compile(NPTypeCode.Double).Evaluate(new[] { x })),
                Evaluated(NDExpr.Input(0), tree =>
                {
                    tree.CompileNumPy(new[] { NPTypeCode.Double }, out _);
                    return np.evaluate(tree, new[] { x });
                }),
            };
            var handle = Handle(x, out var held);
            for (int i = 0; i < 3; i++)
            {
                GC.Collect();
                GC.WaitForPendingFinalizers();
            }

            using var scope = new AssertionScope();
            for (int i = 0; i < gone.Length; i++)
                gone[i].IsAlive.Should().BeFalse("route {0} is over", i);
            held.IsAlive.Should().BeTrue("the handle needs it");
            using var again = handle.Evaluate();
            again.ToArray<double>().Should().Equal(new double[] { 1.5, 2.5, 3.5, 4.5 });
            GC.KeepAlive(handle);
        }

        /// <summary>Evaluates a closure over a fresh object.</summary>
        /// <param name="leaf">Its operand.</param>
        /// <param name="evaluate">The route.</param>
        /// <returns>A weak reference to the object, the only one this method leaves behind.</returns>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static WeakReference Evaluated(NDExpr leaf, Func<NDExpr, NDArray> evaluate)
        {
            var captured = new[] { 0.5 };
            evaluate(NDExpr.Call((double v) => v + captured[0], leaf)).Dispose();
            return new WeakReference(captured);
        }

        /// <summary>Compiles a closure over a fresh object.</summary>
        /// <param name="x">Its operand.</param>
        /// <param name="captured">Receives a weak reference to the object.</param>
        /// <returns>The handle.</returns>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static CompiledExpression Handle(NDArray x, out WeakReference captured)
        {
            var box = new[] { 0.5 };
            captured = new WeakReference(box);
            return NDExpr.Call((double v) => v + box[0], x).Compile();
        }
    }
}
