using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Numerics;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Threading;
using AwesomeAssertions.Execution;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Tests.Utilities;

namespace NumSharp.Tests.Backends.Unmanaged
{
    /// <summary>
    ///     What <c>ndarray.resize</c> finds out about the arrays over its buffer: NumPy refuses while a view is in use and resizes once
    ///     it is gone. NumSharp's count knows of a view that was disposed; of one that was dropped the garbage collector does.
    /// </summary>
    /// <remarks>
    ///     <para>The expected arrays and refusals are NumPy 2.5.4's.</para>
    ///     <para><b>Frames.</b> Unoptimized code, which every test runs as, keeps what a method has loaded until the method returns. So whatever
    ///     must be gone is made and dropped in a method that has returned and was not inlined, and no test method reads
    ///     <c>a.Storage</c> itself: that alone would hold the buffer.</para>
    ///     <para>The class runs alone, because it counts collections. A refusal costs a full one, which takes long in a test host, so there
    ///     are few.</para>
    /// </remarks>
    [TestClass]
    [DoNotParallelize]
    public class ResizeReferenceTests
    {
        /// <summary>NumPy's refusal.</summary>
        private const string IsReferenced = "cannot resize an array that references or is referenced\nby another object in this way.\n" +
                                            "Use the np.resize function to get a new resized copy or\n set refcheck=False to disable this check";

        /// <summary>The counted references on an array's buffer.</summary>
        /// <param name="a">The array.</param>
        /// <returns>The count.</returns>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static long References(NDArray a) => ArcLifecycleTests.GetRefCount(a.Storage.InternalArray);

        /// <summary>Where an array's elements begin.</summary>
        /// <param name="a">The array.</param>
        /// <returns>The address, as a number.</returns>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static unsafe long AddressOf(NDArray a) => (long)a.Storage.Address;

        /// <summary>Runs what a program does with an array before it resizes it. Everything that made is dropped when this returns.</summary>
        /// <param name="a">The array.</param>
        /// <param name="use">The program.</param>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void Use(NDArray a, Action<NDArray> use) => use(a);

        /// <summary>An array's text as NumPy's <c>repr</c>, on one line.</summary>
        /// <param name="a">The array.</param>
        /// <returns>The text.</returns>
        private static string Repr(NDArray a) => a.ToString(true).Replace("\n", "");

        // ----- a view that was dropped ---------------------------------------

        /// <summary>
        ///     A program that makes views, uses them and drops them resizes its array as in NumPy: whatever kind of view it was, over
        ///     every kind of element, one or a thousand of them, and one that a collection had already found in use.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a refusal, another result, or a count that is
        ///     not one afterwards.</exception>
        [TestMethod]
        public void AfterADroppedView_ItResizes()
        {
            var vtext = new[] { "ab", "cd", "a text that is longer than fifteen" };
            using var scope = new AssertionScope();
            foreach (var (what, make, use, shape, expected) in new (string, Func<NDArray>, Action<NDArray>, long[], string)[]
                     {
                         ("the sum of a slice", () => np.arange(6.0), x => np.sum(x["1:"]), new long[] { 8 }, "array([0., 1., 2., 3., 4., 5., 0., 0.])"),
                         ("an element set through a slice", () => np.arange(6.0), x => x["1:"][0] = 9.0, new long[] { 8 }, "array([0., 9., 2., 3., 4., 5., 0., 0.])"),
                         ("a transpose", () => np.arange(6.0).reshape(2, 3).copy(), x => np.sum(x.T, axis: 0), new long[] { 3, 3 }, "array([[0., 1., 2.],       [3., 4., 5.],       [0., 0., 0.]])"),
                         ("a column-major array raveled", () => np.arange(6.0).reshape(2, 3).copy('F'), x => np.sum(x.T.ravel()), new long[] { 4, 3 }, "array([[0., 2., 0.],       [3., 5., 0.],       [1., 0., 0.],       [4., 0., 0.]])"),
                         ("a formula over two slices", () => np.arange(6.0), x => _ = x["1:"] - x[":-1"], new long[] { 8 }, "array([0., 1., 2., 3., 4., 5., 0., 0.])"),
                         ("an expression over two slices", () => np.arange(6.0), x => np.evaluate((NDExpr)x["1:"] - x[":-1"]), new long[] { 8 }, "array([0., 1., 2., 3., 4., 5., 0., 0.])"),
                         ("a loop over the rows", () => np.arange(6.0).reshape(2, 3).copy(), x => { foreach (NDArray row in x) np.sum(row); }, new long[] { 3, 3 }, "array([[0., 1., 2.],       [3., 4., 5.],       [0., 0., 0.]])"),
                         ("a view of a view, printed", () => np.arange(6.0), x => x["1:"]["::2"].ToString(), new long[] { 8 }, "array([0., 1., 2., 3., 4., 5., 0., 0.])"),
                         ("a thousand slices", () => np.arange(6.0), x => { for (int k = 0; k < 1000; k++) np.sum(x[$"{k % 5}:"]); }, new long[] { 4 }, "array([0., 1., 2., 3.])"),
                         ("the bytes as int64", () => np.arange(6.0), x => np.sum(x.view(np.int64)), new long[] { 8 }, "array([0., 1., 2., 3., 4., 5., 0., 0.])"),
                         ("the parts of complex numbers", () => np.array(new[] { new Complex(1, 2), new Complex(3, 4) }), x => _ = np.sum(x.real) + np.sum(x.imag), new long[] { 3 }, "array([1.+2.j, 3.+4.j, 0.+0.j])"),
                         ("text", () => np.array(new[] { "ab", "cd", "ef" }), x => np.strings.upper(x["1:"]), new long[] { 4 }, "array(['ab', 'cd', 'ef', ''], dtype='<U2')"),
                         ("StringDType", () => np.array(vtext).astype(np.dtypes.StringDType()), x => np.strings.upper(x["1:"]), new long[] { 4 }, "array(['ab', 'cd', 'a text that is longer than fifteen', ''],      dtype=StringDType())"),
                         ("a slice of the oldest generation", () => np.arange(6.0), x => { var old = x["1:"]; GC.Collect(); GC.Collect(); GC.KeepAlive(old); }, new long[] { 8 }, "array([0., 1., 2., 3., 4., 5., 0., 0.])"),
                     })
            {
                var a = make();
                Use(a, use);
                References(a).Should().BeGreaterThan(1, "{0}: nobody gave the view's reference back", what);
                a.Invoking(x => x.resize(new Shape(shape))).Should().NotThrow("{0} is gone", what);
                Repr(a).Should().Be(expected, "{0}", what);
                References(a).Should().Be(1, "{0}: the array has a buffer of its own", what);
                a.Dispose();
            }
        }

        /// <summary>
        ///     The buffer that the array leaves goes back once, with a finalizer like that of any dropped array, and a resize after that
        ///     has nothing to do with it.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for memory that is freed twice, not at all, or under the
        ///     array.</exception>
        [TestMethod]
        public void TheOldBuffer_IsGivenBackOnce()
        {
            var freed = new int[1];
            var a = DroppedArrayTests.OverObservedMemory(freed, 4);
            Use(a, x => np.sum(x["1:3"]));
            a.resize(new Shape(6));
            a.ToArray<double>().Should().Equal(0, 1, 2, 3, 0, 0);
            GcQuiescence.CollectFull();
            freed[0].Should().Be(1, "nothing reaches the old memory");

            Use(a, x => np.sum(x["1:3"]));
            a.resize(new Shape(2));
            a.ToArray<double>().Should().Equal(0, 1);
            a.Dispose();
            GcQuiescence.CollectFull();
            freed[0].Should().Be(1);
        }

        // ----- a view that is in use -----------------------------------------

        /// <summary>
        ///     Whoever holds a view keeps the array from being resized: a variable, a list, a closure, a typed array, the lane of a complex
        ///     array, a view of a view, an expression, another thread. The refused array is what it was: the same memory, which the view
        ///     still shares, the same count. As soon as the holder has gone it resizes.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a resize, for an array that a refusal changed, or
        ///     for a refusal afterwards.</exception>
        [TestMethod]
        public void WhileAViewIsHeld_ItRefuses_AndNothingHasChanged()
        {
            using var scope = new AssertionScope();
            foreach (var (what, make, hold) in new (string, Func<NDArray>, Func<NDArray, object>)[]
                     {
                         ("a variable", () => np.arange(6.0), x => x["1:"]),
                         ("a list", () => np.arange(6.0), x => new List<NDArray> { x["1:"] }),
                         ("a closure", () => np.arange(6.0), x => { var view = x["1:"]; return new Func<NDArray>(() => view * 2); }),
                         ("a typed array", () => np.arange(6.0), x => x.MakeGeneric<double>()),
                         ("a view of a view", () => np.arange(6.0), x => x["1:"]["::2"]),
                         ("an expression", () => np.arange(6.0), x => (NDExpr)x["1:"] * 2),
                         ("the real part", () => np.zeros(new Shape(6), np.complex128), x => x.real),
                         ("StringDType", () => np.array(new[] { "ab", "cd", "a text that is longer than fifteen" }).astype(np.dtypes.StringDType()), x => x["1:"]),
                     })
            {
                var a = make();
                Held(a, hold, what);
                a.Invoking(x => x.resize(new Shape(8))).Should().NotThrow("{0} is gone", what);
                a.size.Should().Be(8);
                a.Dispose();
            }

            [MethodImpl(MethodImplOptions.NoInlining)]
            static void Held(NDArray a, Func<NDArray, object> hold, string what)
            {
                object holder = hold(a);
                long address = AddressOf(a), references = References(a);
                string text = Repr(a);
                a.Invoking(x => x.resize(new Shape(8))).Should().Throw<IncorrectShapeException>("{0} holds a view", what).WithMessage(IsReferenced);
                AddressOf(a).Should().Be(address, "{0}: the array has its buffer back", what);
                References(a).Should().Be(references, "{0}", what);
                Repr(a).Should().Be(text, "{0}", what);
                GC.KeepAlive(holder);
            }
        }

        /// <summary>A refused array still shares its memory with the view: a write through one is read through the other.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception when they have parted.</exception>
        [TestMethod]
        public void ARefusedArray_StillSharesItsMemory()
        {
            var a = np.arange(6.0);
            var view = a["1:"];
            a.Invoking(x => x.resize(new Shape(8))).Should().Throw<IncorrectShapeException>();
            view[0] = 7.0;
            a[2] = 8.0;
            a.ToArray<double>().Should().Equal(0, 7, 8, 3, 4, 5);
            view.ToArray<double>().Should().Equal(7, 8, 3, 4, 5);

            // refcheck=False: NumPy's way out. The array leaves, the view keeps the old memory and its values.
            a.resize(new Shape(8), refcheck: false);
            a[1] = -1.0;
            a.ToArray<double>().Should().Equal(0, -1, 8, 3, 4, 5, 0, 0);
            view.ToArray<double>().Should().Equal(7, 8, 3, 4, 5);
            view.Dispose();
            a.Dispose();
        }

        /// <summary>A view on another thread's stack counts while that thread uses it, and not once it has let it go; whichever a resize meets, the
        ///     array and the view have their values.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong value.</exception>
        [TestMethod]
        public void AViewOnAnotherThread_CountsWhileItIsUsed()
        {
            var a = np.arange(6.0);
            using var ready = new ManualResetEventSlim();
            using var done = new ManualResetEventSlim();
            double sum = 0;
            var thread = new Thread(() =>
            {
                var view = a["1:"];
                ready.Set();
                done.Wait();
                sum = (double)np.sum(view);
            });
            thread.Start();
            ready.Wait();
            a.Invoking(x => x.resize(new Shape(8))).Should().Throw<IncorrectShapeException>().WithMessage(IsReferenced);
            done.Set();
            thread.Join();
            sum.Should().Be(15);
            a.resize(new Shape(8));
            a.ToArray<double>().Should().Equal(0, 1, 2, 3, 4, 5, 0, 0);

            // The other thread lets go at any moment of the look. Either answer is right, a lost value is not.
            int resized = 0;
            for (int round = 0; round < 24; round++)
            {
                var b = np.arange(6.0);
                using var start = new Barrier(2);
                double total = 0;
                var other = new Thread(spins =>
                {
                    var view = b["1:"];
                    start.SignalAndWait();
                    Thread.SpinWait((int)spins);
                    total = (double)np.sum(view);
                });
                other.Start(round * 4000);
                start.SignalAndWait();
                try
                {
                    b.resize(new Shape(8));
                    resized++;
                    b.ToArray<double>().Should().Equal(0, 1, 2, 3, 4, 5, 0, 0);
                }
                catch (IncorrectShapeException)
                {
                    b.ToArray<double>().Should().Equal(0, 1, 2, 3, 4, 5);
                }

                other.Join();
                total.Should().Be(15, "round {0}", round);
            }

            resized.Should().BeInRange(0, 24);
        }

        // ----- scopes ---------------------------------------------------------

        /// <summary>
        ///     An open scope holds every array until it closes. It does not keep a dropped view in use, in the innermost scope or in one
        ///     around it. A view that is in use stays the scope's, and the references of those that are gone are given back.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a refusal, a count that is off, or a view that its
        ///     scope forgot.</exception>
        [TestMethod]
        public void AnOpenScope_DoesNotKeepADroppedViewInUse()
        {
            var a = np.arange(6.0);
            NDArray held = null;
            using (NDScope.Open())
            {
                Use(a, x => np.sum(x["1:"]));
                using (NDScope.Open())
                {
                    Use(a, x => np.sum(x["2:"]));
                    a.resize(new Shape(8));
                    a.ToArray<double>().Should().Equal(0, 1, 2, 3, 4, 5, 0, 0);

                    held = a["6:"];
                    Use(a, x => { np.sum(x["1:"]); np.sum(x["2:"]); });
                    References(a).Should().Be(4);
                    a.Invoking(x => x.resize(new Shape(9))).Should().Throw<IncorrectShapeException>().WithMessage(IsReferenced);
                    // The scope also lists what the first resize made and disposed over the same buffer. That has none to give back.
                    References(a).Should().Be(2, "the two that were dropped are gone, and nobody else gives their references back");
                    held.IsDisposed.Should().BeFalse();
                    held.ToArray<double>().Should().Equal(0, 0);
                }

                held.IsDisposed.Should().BeTrue("it was still the scope's to dispose");
                References(a).Should().Be(1);
                a.resize(new Shape(3));
            }

            a.ToArray<double>().Should().Equal(0, 1, 2);
            a.Dispose();
        }

        // ----- when the collector is asked -------------------------------------

        /// <summary>
        ///     The count answers whenever it can: a resize runs no collection for an array nobody shared, one whose views were disposed, by
        ///     hand or by a scope, one whose size stays, and under <c>refcheck: false</c>. It runs one after a dropped view.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a collection too many, or none.</exception>
        [TestMethod]
        public void TheCount_AnswersFirst()
        {
            using var scope = new AssertionScope();
            foreach (var (what, use, shape, refcheck, collects) in new (string, Action<NDArray>, long[], bool, bool)[]
                     {
                         ("no view", _ => { }, new long[] { 8 }, true, false),
                         ("a view disposed", x => { using var part = x["1:"]; np.sum(part); }, new long[] { 8 }, true, false),
                         ("a scope that closed", x => { using (NDScope.Open()) np.sum(x["1:"]); }, new long[] { 8 }, true, false),
                         ("the same size", x => np.sum(x["1:"]), new long[] { 2, 3 }, true, false),
                         ("refcheck: false", x => np.sum(x["1:"]), new long[] { 8 }, false, false),
                         ("a dropped view", x => np.sum(x["1:"]), new long[] { 8 }, true, true),
                     })
            {
                // Another collection may come by chance, so the least of a few rounds counts.
                int least = int.MaxValue;
                for (int round = 0; round < 5 && least > 0; round++)
                {
                    var a = np.arange(6.0);
                    Use(a, use);
                    int before = GC.CollectionCount(0);
                    a.resize(new Shape(shape), refcheck);
                    least = System.Math.Min(least, GC.CollectionCount(0) - before);
                    a.Dispose();
                }

                (least > 0).Should().Be(collects, "{0}: {1} collections", what, least);
            }
        }

        // ----- the array of lists ---------------------------------------------

        /// <summary>
        ///     The array of lists that <c>np.char.split</c> gives makes the same checks before its own refusal to grow, in NumPy's order:
        ///     a view in use first, then the new elements, which would have to be the int 0.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another refusal or other lists.</exception>
        [TestMethod]
        public void AnArrayOfLists_MakesTheSameChecks()
        {
            var lists = Split();
            Sum(lists);
            lists.Invoking(x => x.resize(new Shape(5))).Should().Throw<NotSupportedException>("no view is in use");
            Refused(lists);
            lists.resize(new Shape(2));
            lists.ToString().Should().Be(np.@char.split(np.array(new[] { "a b", "c d e" })).ToString());

            [MethodImpl(MethodImplOptions.NoInlining)]
            static NDListArray Split() => np.@char.split(np.array(new[] { "a b", "c d e", "f" }));

            [MethodImpl(MethodImplOptions.NoInlining)]
            static void Sum(NDListArray lists) => _ = lists["1:"].ToString();

            [MethodImpl(MethodImplOptions.NoInlining)]
            static void Refused(NDListArray lists)
            {
                var view = lists["1:"];
                lists.Invoking(x => x.resize(new Shape(5))).Should().Throw<IncorrectShapeException>().WithMessage(IsReferenced);
                lists.Invoking(x => x.resize(new Shape(2))).Should().Throw<IncorrectShapeException>().WithMessage(IsReferenced);
                view.ToString().Should().Contain("'c', 'd', 'e'");
            }
        }

        // ----- the method that resizes is the one that dropped the view ---------

        /// <summary>
        ///     In unoptimized code, a Debug build's or a method's in its first calls, .NET keeps every temporary of a method until it returns. A
        ///     view that the method itself dropped is still there, so its array is refused, where NumPy resizes it. Disposing the view,
        ///     or <c>refcheck: false</c>, resizes.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another answer.</exception>
        [TestMethod]
        [Misaligned]
        public void InTheSameMethod_UnoptimizedCodeKeepsADroppedView()
        {
            Unoptimized().Should().Be("refused, resized after using, resized with refcheck: false");

            [MethodImpl(MethodImplOptions.NoOptimization | MethodImplOptions.NoInlining)]
            static string Unoptimized()
            {
                NDArray a = np.arange(6.0), b = np.arange(6.0), c = np.arange(6.0);
                np.sum(a["1:"]);
                string answer;
                try
                {
                    a.resize(new Shape(8));
                    answer = "resized";
                }
                catch (IncorrectShapeException)
                {
                    answer = "refused";
                }

                using (var part = b["1:"])
                    np.sum(part);
                b.resize(new Shape(8));
                np.sum(c["1:"]);
                c.resize(new Shape(8), refcheck: false);
                return $"{answer}, {(b.size == 8 ? "resized" : "")} after using, {(c.size == 8 ? "resized" : "")} with refcheck: false";
            }
        }

        /// <summary>In optimized code a temporary is gone when its statement ends, as in NumPy, and so is a variable that is not read
        ///     again.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a refusal.</exception>
        /// <remarks>A Debug build of the tests has no optimized code; there is nothing to look at in one.</remarks>
        [TestMethod]
        public void InTheSameMethod_OptimizedCodeLetsGo()
        {
            if (typeof(ResizeReferenceTests).Assembly.GetCustomAttribute<DebuggableAttribute>() is { IsJITOptimizerDisabled: true })
                return;
            Optimized().Should().Equal(0, 1, 2, 3, 4, 5, 0, 0, 0);

            [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
            static double[] Optimized()
            {
                var a = np.arange(6.0);
                np.sum(a["1:"]);
                a.resize(new Shape(7));
                np.evaluate((NDExpr)a["1:"] - a[":-1"]);
                a.resize(new Shape(8));
                var part = a["1:"];
                np.sum(part);
                a.resize(new Shape(9));
                return a.ToArray<double>();
            }
        }
    }
}
