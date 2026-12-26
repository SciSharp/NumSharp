using System;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Backends.Kernels
{
    /// <summary>
    ///     <c>np.searchsorted</c> in vectors (<see cref="SortedSearch"/>) against the emitted kernel, NumPy's algorithm statement for statement: both
    ///     sides, haystacks of every length up to a few vectors, sorted and not, with NaNs, zeros of both signs and equal elements.
    /// </summary>
    [TestClass]
    public class SortedSearchTests
    {
        /// <summary>The dtypes served, and two that are not.</summary>
        private static readonly NPTypeCode[] Types = { NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Int32, NPTypeCode.Int64, NPTypeCode.UInt32, NPTypeCode.Half };

        /// <summary>Leaves the hook as other tests of this thread expect it, also after a failure.</summary>
        [TestCleanup]
        public void ResetHook() => SortedSearch.Disabled = false;

        /// <summary>Haystacks of 1 to 70 and some more elements, and 1 to 1,500 keys.</summary>
        [TestMethod]
        public void ThePlaces_AreThoseOfNumPysLoop()
        {
            int before = SortedSearch.Runs;
            foreach (NPTypeCode type in Types)
                for (int n = 1; n <= 1100; n += n < 70 ? 1 : 257)
                    foreach (int count in new[] { 1, 15, 16, 17, 23, 512, 513, 1500 })
                        for (int kind = 0; kind < 3; kind++)
                        {
                            // 0: sorted; 1: sorted, with NaNs among keys and elements; 2: not sorted, whose answers only the same pivots give.
                            NDArray a = Numbers(type, n, kind, n), keys = Numbers(type, count, kind, 7 * n + count);
                            if (kind < 2)
                                a = np.sort(a);
                            foreach (string side in new[] { "left", "right" })
                                Same(a, keys, side, $"{count} keys in {n} {type}, kind {kind}, {side}");
                        }

            if (System.Runtime.Intrinsics.X86.Avx2.IsSupported)
                (SortedSearch.Runs - before).Should().BeGreaterThan(1000, "nothing else shows that the vectors ran");
        }

        /// <summary>Keys and haystacks that are views, of several axes, and of dtypes that are converted first; and one with a sorter.</summary>
        [TestMethod]
        public void ViewsAndConversions()
        {
            NDArray a = np.sort(Numbers(NPTypeCode.Double, 500, 0, 1)), keys = Numbers(NPTypeCode.Double, 600, 0, 2);
            Same(a["::2"], keys, "left", "every second element");
            Same(a["100:"], keys["50:"], "right", "parts");
            Same(a, keys.reshape(20, 30), "left", "a matrix of keys");
            Same(a, keys.reshape(20, 30).T, "right", "a transposed matrix of keys");
            Same(a, keys.astype(NPTypeCode.Single), "left", "float32 keys in float64");
            Same(a.astype(NPTypeCode.Int32), keys, "right", "float64 keys in int32");
            NDArray mixed = Numbers(NPTypeCode.Double, 300, 0, 3), order = np.argsort(mixed);
            np.searchsorted(mixed, keys, "left", order).ToArray<long>().Should().Equal(np.searchsorted(np.sort(mixed), keys).ToArray<long>(), "a sorter keeps the emitted kernel");
        }

        /// <summary>The haystack and the keys against an inaccessible page each: nothing behind them is read.</summary>
        [TestMethod]
        public unsafe void AtTheEndOfTheirMemory()
        {
            if (!FencedMemory.IsSupported)
                Assert.Inconclusive("no inaccessible pages here.");
            using FencedMemory one = new(4), two = new(4);
            foreach (NPTypeCode type in new[] { NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Int32, NPTypeCode.Int64 })
                foreach (int n in new[] { 1, 2, 7, 64, 1000 })
                    foreach (int count in new[] { 16, 17, 31, 700 })
                    {
                        NDArray a = np.frombuffer((IntPtr)one.Place(n * type.SizeOf(), atEnd: true), n * type.SizeOf(), type), keys = np.frombuffer((IntPtr)two.Place(count * type.SizeOf(), atEnd: true), count * type.SizeOf(), type);
                        a["..."] = np.sort(Numbers(type, n, 0, n));
                        keys["..."] = Numbers(type, count, 0, count);
                        Same(a, keys, "left", $"{count} keys in {n} {type} at the end of their memory");
                    }
        }

        /// <summary>Compares the two kernels.</summary>
        /// <param name="a">The haystack.</param>
        /// <param name="keys">The keys.</param>
        /// <param name="side">The side.</param>
        /// <param name="what">What is searched, for the failure's text.</param>
        private static void Same(NDArray a, NDArray keys, string side, string what)
        {
            long[] now = np.searchsorted(a, keys, side).ToArray<long>();
            SortedSearch.Disabled = true;
            long[] before = np.searchsorted(a, keys, side).ToArray<long>();
            SortedSearch.Disabled = false;
            for (int i = 0; i < now.Length; i++)
                if (now[i] != before[i])
                    Assert.Fail($"{what}: key {i} goes to {now[i]}, not {before[i]}");
            now.Length.Should().Be(before.Length, what);
        }

        /// <summary>Numbers from a small range, so that many are equal.</summary>
        /// <param name="type">The dtype.</param>
        /// <param name="n">How many.</param>
        /// <param name="kind">1 for NaNs of either sign, infinities and zeros of either sign among them.</param>
        /// <param name="seed">Of the numbers.</param>
        /// <returns>A run of them.</returns>
        private static NDArray Numbers(NPTypeCode type, int n, int kind, int seed)
        {
            var draw = new System.Random(seed);
            bool isFloat = type is NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Half;
            double[] special = { double.NaN, -double.NaN, double.PositiveInfinity, double.NegativeInfinity, 0.0, -0.0 };
            double[] all = new double[n];
            for (int i = 0; i < n; i++)
                all[i] = isFloat && kind == 1 && draw.Next(6) == 0 ? special[draw.Next(special.Length)] : draw.Next(type == NPTypeCode.UInt32 ? 0 : -300, 300) * (isFloat ? 0.25 : 1);
            return np.array(all).astype(type);
        }
    }
}
