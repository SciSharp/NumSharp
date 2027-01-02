using System;
using System.Collections.Generic;
using System.Threading;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Interop.OpenBLAS;

namespace NumSharp.Tests.Fuzz
{
    /// <summary>
    ///     What the OpenBLAS backend makes of an operand - a copy BLAS can read, a cast to the product's dtype, a flat view - must
    ///     live until the native call has read it. BLAS gets a raw address, so nothing in the call keeps the array reachable: one
    ///     that is only a local of the entry point can be collected, and its buffer handed out again, while BLAS still reads it.
    /// </summary>
    /// <remarks>
    ///     <para>Until 2026-12-23 that was so for <c>ndarray.dot</c> and <c>np.inner</c>, the two products no <c>[NDScoped]</c>
    ///     method calls: with a collection during the call, 40 of 40 products of a reversed or an int32 matrix were silently
    ///     wrong. The entry points release what they made after the call now (<c>OpenBlasEngine.Release</c>), which keeps it
    ///     reachable until then.</para>
    ///     <para>The class runs alone: it installs the backend on the process-wide engine, and collects without pause.</para>
    /// </remarks>
    [TestClass]
    [DoNotParallelize]
    public class BackendOperandLifetimeTests
    {
        /// <summary>One product whose operands the backend cannot hand to BLAS as they are.</summary>
        /// <param name="Name">The function and the operand's kind.</param>
        /// <param name="Left">The first operand.</param>
        /// <param name="Right">The second.</param>
        /// <param name="Product">The function.</param>
        /// <param name="Expected">The product of the same values in arrays BLAS reads in place.</param>
        private sealed record Case(string Name, NDArray Left, NDArray Right, Func<NDArray, NDArray, NDArray> Product, NDArray Expected);

        /// <summary>
        ///     Every product of the backend, over a reversed first operand, a reversed second one and an int32 first one, while
        ///     another thread collects and overwrites every buffer the collections give back: the same bytes as without either.
        /// </summary>
        /// <exception cref="AssertInconclusiveException">No CBLAS library loads on this host.</exception>
        /// <exception cref="AssertFailedException">A product read an operand's copy after it was freed.</exception>
        /// <remarks>Only optimized code drops a local before its method returns, so the products run until they are compiled that
        ///     way first. The matrices make a call last longer than a collection of this small heap.</remarks>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void WhatBlasReads_IsAliveDuringTheCall()
        {
            if (!OpenBlasEngine.TryEnable(threads: 1))
                Assert.Inconclusive("no CBLAS library loads on this host");
            try
            {
                foreach (var small in Cases(24, 300))
                    WarmUp(small);
                var cases = Cases(600, 1_500_000);

                bool stop = false;
                var collector = new Thread(() =>
                {
                    while (!Volatile.Read(ref stop))
                    {
                        GC.Collect(1, GCCollectionMode.Forced, blocking: true);
                        GC.WaitForPendingFinalizers();
                        // A buffer that a finalizer gave back is taken out again and overwritten.
                        foreach (long count in new long[] { 600 * 600, 1_500_000, 600 })
                            np.full(new Shape(count), 1e300).Dispose();
                    }
                }) { IsBackground = true };
                collector.Start();
                var wrong = new List<string>();
                try
                {
                    foreach (var c in cases)
                    {
                        int differing = 0;
                        for (int i = 0; i < 12; i++)
                        {
                            using var product = c.Product(c.Left, c.Right);
                            if (!np.array_equal(product, c.Expected))
                                differing++;
                        }
                        if (differing > 0)
                            wrong.Add($"{c.Name}: {differing} of 12");
                    }
                }
                finally
                {
                    Volatile.Write(ref stop, true);
                    collector.Join();
                }
                Assert.AreEqual(0, wrong.Count, "products of freed memory:\n  " + string.Join("\n  ", wrong));
            }
            finally
            {
                OpenBlasEngine.Disable();
            }
        }

        /// <summary>Calls a product until the runtime has compiled it optimized: enough calls, a pause for the compiler, twice.</summary>
        /// <param name="c">The product, over small operands.</param>
        private static void WarmUp(Case c)
        {
            for (int round = 0; round < 2; round++)
            {
                for (int i = 0; i < 40; i++)
                    c.Product(c.Left, c.Right).Dispose();
                Thread.Sleep(5);
            }
        }

        /// <summary>The products, each over the three kinds of operands.</summary>
        /// <param name="n">The matrices' extent.</param>
        /// <param name="length">The vectors' length.</param>
        /// <returns>The cases, with what each must give.</returns>
        private static List<Case> Cases(int n, int length)
        {
            static NDArray Ramp(long count, double modulus) => (np.arange((double)count) % modulus).copy();
            static NDArray Reversed(NDArray a) => a.ndim == 1 ? a["::-1"] : a["::-1, ::-1"];
            NDArray a = Ramp((long)n * n, 97).reshape(n, n), b = Ramp((long)n * n, 89).reshape(n, n);
            NDArray v = Ramp(length, 97), w = Ramp(length, 89), row = Ramp(n, 83);

            var cases = new List<Case>();
            foreach (var (name, left, right, product) in new (string, NDArray, NDArray, Func<NDArray, NDArray, NDArray>)[]
                     {
                         ("a.dot(b)", a, b, (x, y) => x.dot(y)),
                         ("np.dot", a, b, (x, y) => np.dot(x, y)),
                         ("np.inner", a, b, (x, y) => np.inner(x, y)),
                         ("np.matmul", a, b, (x, y) => np.matmul(x, y)),
                         ("v.dot(w)", v, w, (x, y) => x.dot(y)),
                         ("np.vdot", v, w, (x, y) => np.vdot(x, y)),
                         ("np.vecdot", v, w, (x, y) => np.vecdot(x, y)),
                         ("np.matvec", a, row, (x, y) => np.matvec(x, y)),
                         ("np.vecmat", row, a, (x, y) => np.vecmat(x, y)),
                     })
            {
                NDArray leftBack = Reversed(left), rightBack = Reversed(right);
                cases.Add(new Case($"{name}, first reversed", leftBack, right, product, product(leftBack.copy(), right)));
                cases.Add(new Case($"{name}, second reversed", left, rightBack, product, product(left, rightBack.copy())));
                cases.Add(new Case($"{name}, first int32", left.astype(NPTypeCode.Int32), right, product, product(left, right)));
            }
            return cases;
        }
    }
}
