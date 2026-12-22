using System;
using System.Collections.Generic;
using System.Linq;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests
{
    public partial class OpenBugsNDExprTests
    {
        // ============================================================================
        //  FINDING 4: an expression outlives the check on its arrays.
        //
        //  A disposed NDArray's buffer goes back to the pool and the next array of that size takes it. Every conversion out of
        //  an array refuses a disposed one since 2026-12-18 (`(NDExpr)gone` raises ObjectDisposedException), but the check
        //  runs when the leaf is captured. A hoisted tree and a Compile() handle, the two forms the docs recommend for a hot
        //  loop, live longer than that moment, and nothing looks again:
        //    var a = np.array(new double[] { 1, 2, 3 });  NDExpr t = (NDExpr)a * 2;  a.Dispose();
        //    using var other = np.full(new Shape(3), 777.0);
        //    np.evaluate(t)                      -> [1554, 1554, 1554], other's memory, no error
        //    np.evaluate(live, @out: disposed)   -> overwrites `other`, no error
        //
        //  Neighbours found while reproducing it:
        //    - It needs no explicit Dispose. A tree cached from inside a scope ([NDScoped], or NDScope.Open()) keeps leaves
        //      that the scope releases when the method returns; the second call reads whatever took their buffers. The build
        //      refuses an NDScoped method that RETURNS an NDExpr (NDW003), but says nothing about one that stores it.
        //    - The mixed operators (expr + array, array * expr, ...) capture through NDExpr.Arr, which does not check, so
        //      `x + gone` reads freed memory where NDExpr.Maximum(x, gone) and (NDExpr)gone refuse.
        //    - The per-root program slot has the same blind spot for the DTYPE. NDArray.ReplaceData(values, otherDtype)
        //      switches an array's dtype in place, and the slot re-checks only that hoisted parameters are still 0-d
        //      (NDExpr.Program.cs, GetProgram, whose comment promises "same input dtypes"): the old dtype's kernel runs over
        //      the new bytes, and past the buffer's end when the new dtype is narrower.
        //
        //  The eager functions read and write a disposed array too; whether every NumSharp entry point should check is an
        //  open decision (0.3 ns per operand), so only what an EXPRESSION adds is pinned here. The fix: check the inputs, the
        //  out= array and their dtypes once per evaluation, where the program slot is validated, or let a leaf hold a counted
        //  reference on its array's storage.
        // ============================================================================

        /// <summary>
        ///     Evaluating a tree or a handle whose array was disposed after it was built raises
        ///     <see cref="ObjectDisposedException"/>, as converting that array does. Today every route computes over memory
        ///     that may already belong to another array and returns plausible numbers.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while a route evaluates a disposed
        ///     array.</exception>
        /// <remarks>The disposed arrays are views of a live owner, so today's reads stay inside memory the test owns: the
        ///     missing check is what fails, never the process.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-disposed-leaf")]
        public void HoistedTree_RefusesAnArrayDisposedUnderIt()
        {
            using var owner = np.array(new double[] { 1, 2, 3, 4, 5, 6 });
            using var live = np.array(new double[] { 10, 20, 30 });
            var routes = new (string Route, string View, Func<NDArray, Func<NDArray>> Hoist)[]
            {
                ("np.evaluate(tree)", "0:3", a => { NDExpr t = (NDExpr)a * 2; return () => np.evaluate(t); }),
                ("handle.Evaluate()", "0:3", a => { var fn = ((NDExpr)a * 2).Compile(); return () => fn.Evaluate(); }),
                ("a streamed Sum", "0:3", a => { var t = NDExpr.Sum((NDExpr)a * 2); return () => np.evaluate(t); }),
                ("a two-pass Var", "0:3", a => { var t = NDExpr.Var(a); return () => np.evaluate(t); }),
                ("a staged FMax", "0:3", a => { var t = NDExpr.FMax(a, 2); return () => np.evaluate(t); }),
                ("a 0-d parameter", "2", a => { var t = (NDExpr)live * a; return () => np.evaluate(t); }),
            };
            using (new AssertionScope())
            {
                foreach (var (route, slice, hoist) in routes)
                {
                    var view = owner[slice];
                    var evaluate = hoist(view);
                    evaluate().Dispose();   // resolved and working while the array lives
                    view.Dispose();
                    Action again = () => evaluate().Dispose();
                    again.Should().Throw<ObjectDisposedException>("{0} would read memory its array no longer owns", route);
                }
            }
        }

        /// <summary>
        ///     A tree cached by a scoped method keeps working or says why not: its leaf is an array the scope releases when the
        ///     method returns. Today the second call reads the arrays that took its buffer, 1554 for 20.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the second call returns another
        ///     array's values.</exception>
        /// <remarks>
        ///     The method is what a consumer writes with <c>[NDScoped]</c>; the scope is opened by hand because this project is
        ///     not woven. The element count is one no other test uses: the pool's buckets are exact sizes, so the eight arrays
        ///     allocated between the calls are the ones that take the leaf's buffer, whatever runs in parallel.
        /// </remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-tree-cached-in-a-scope")]
        public void TreeCachedInAScopedMethod_DoesNotReadAnotherArraysMemory()
        {
            const int Count = 1237;
            NDExpr cached = null;
            NDArray TwiceTheTable()
            {
                using var scope = NDScope.Open();
                cached ??= NDExpr.Arr(np.full(new Shape(Count), 10.0)) * 2;
                return scope.Returns(np.evaluate(cached));
            }

            using (var first = TwiceTheTable())
                first.ToArray<double>().Distinct().Should().Equal(new[] { 20.0 }, "the first call, inside its scope");

            var others = new List<NDArray>();
            for (int i = 0; i < 8; i++)
                others.Add(np.full(new Shape(Count), 777.0));
            double[] second;
            try
            {
                using var r = TwiceTheTable();
                second = r.ToArray<double>().Distinct().ToArray();
            }
            catch (ObjectDisposedException)
            {
                second = new[] { 20.0 };   // refusing is right too: only another array's values are the bug
            }
            finally
            {
                others.ForEach(o => o.Dispose());
            }
            second.Should().Equal(new[] { 20.0 }, "twice the cached table");
        }

        /// <summary>
        ///     <c>out=</c> naming a disposed array raises before anything is written. Today np.evaluate and the handle write
        ///     through it, into whichever array owns the memory now.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the owner's elements are
        ///     overwritten.</exception>
        /// <remarks>The disposed output is a view of a live owner, so the stray write lands where the test can see it and
        ///     cannot reach another test's array.</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-disposed-out")]
        public void DisposedOut_IsRefusedBeforeItIsWritten()
        {
            using var x = np.array(new double[] { 10, 20, 30 });
            var handle = ((NDExpr)x * 2).Compile();
            using (new AssertionScope())
            {
                foreach (var (route, view, write) in new (string, Func<NDArray, NDArray>, Action<NDArray>)[]
                         {
                             ("np.evaluate(tree, @out)", owner => owner["3:6"], o => np.evaluate((NDExpr)x * 2, @out: o)),
                             ("handle.Evaluate(@out)", owner => owner["3:6"], o => handle.Evaluate(o)),
                             // np.squeeze: owner["3"] would be a read-only scalar view, refused for that reason.
                             ("a reduction's @out", owner => np.squeeze(owner["3:4"]),
                                 o => np.evaluate(NDExpr.Sum((NDExpr)x), @out: o)),
                         })
                {
                    using var owner = np.array(new double[] { 1, 2, 3, 4, 5, 6 });
                    var gone = view(owner);
                    gone.Dispose();
                    Action act = () => write(gone);
                    act.Should().Throw<ObjectDisposedException>("{0} was given a disposed array", route);
                    owner.ToArray<double>().Should().Equal(new double[] { 1, 2, 3, 4, 5, 6 },
                        "{0} must not write memory another array owns", route);
                }
            }
        }

        /// <summary>
        ///     The mixed operators capture an array under the same rule as the conversion they stand for: <c>x + gone</c>
        ///     raises <see cref="ObjectDisposedException"/>, as <c>x + (NDExpr)gone</c> does. Today only the spelled
        ///     conversion checks.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while an operator captures a disposed
        ///     array.</exception>
        /// <remarks>All sixteen <c>(NDExpr, NDArray)</c> / <c>(NDArray, NDExpr)</c> operators call <c>NDExpr.Arr</c>, the
        ///     one capture that skips the check by design (the owner's decision of 2026-12-18 covers conversions).</remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-operator-captures-disposed")]
        public void MixedOperators_RefuseADisposedArray_AsTheConversionDoes()
        {
            using var owner = np.array(new double[] { 1, 2, 3, 4, 5, 6 });
            using var live = np.array(new double[] { 10, 20, 30 });
            var gone = owner["0:3"];
            gone.Dispose();
            NDExpr x = live;
            using (new AssertionScope())
            {
                foreach (var (form, capture) in new (string, Func<NDExpr>)[]
                         {
                             ("x + (NDExpr)gone, the control", () => x + (NDExpr)gone),
                             ("x + gone", () => x + gone),
                             ("gone - x", () => gone - x),
                             ("x * gone", () => x * gone),
                             ("gone / x", () => gone / x),
                             ("x % gone", () => x % gone),
                         })
                {
                    Action act = () => capture();
                    act.Should().Throw<ObjectDisposedException>("{0} captures a disposed array", form);
                }
            }
        }

        /// <summary>
        ///     A hoisted tree follows an array whose dtype was switched in place: <c>a * 2</c> is [3, 5, 7] once <c>a</c> holds
        ///     [1.5, 2.5, 3.5]. Today the tree keeps the int64 kernel and reads the doubles' bits, 9.2E+18 and an int64
        ///     result; the handle does the same.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception while the old dtype's kernel
        ///     runs.</exception>
        /// <remarks>
        ///     A tree built after the switch is the control. A handle may refuse instead, as it does for a 0-d array that was
        ///     resized ("compile the expression again"): any exception passes. Both dtypes are 8 bytes wide on purpose, so
        ///     today's read stays inside the buffer; from int64 to float32 it runs past the end.
        /// </remarks>
        [TestMethod, OpenBugs(IssueUrl = "ndexpr-weakspots-2026-12-22-dtype-switched-in-place")]
        public void HoistedTree_FollowsAnArrayWhoseDtypeWasSwitched()
        {
            using var a = np.array(new long[] { 1, 2, 3 });
            NDExpr hoisted = (NDExpr)a * 2;
            var handle = ((NDExpr)a * 2).Compile();
            np.evaluate(hoisted).Dispose();   // resolves the int64 program into the root's slot
            a.ReplaceData(new[] { 1.5, 2.5, 3.5 }, typeof(double));

            double[] Values(Func<NDArray> run)
            {
                using var r = run();
                using var doubles = r.astype(NPTypeCode.Double);
                return doubles.ToArray<double>();
            }

            var numPy = new double[] { 3, 5, 7 };
            using (new AssertionScope())
            {
                Values(() => np.evaluate((NDExpr)a * 2)).Should().Equal(numPy, "the control: a tree built after the switch");
                Values(() => np.evaluate(hoisted)).Should().Equal(numPy, "a hoisted tree reads the array it references");
                double[] fromHandle;
                try
                {
                    fromHandle = Values(() => handle.Evaluate());
                }
                catch (Exception)
                {
                    fromHandle = numPy;
                }
                fromHandle.Should().Equal(numPy, "a handle computes the array's values or asks to be compiled again");
            }
        }
    }
}
