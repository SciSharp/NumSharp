using System;
using System.Collections.Generic;
using System.Linq;
using NumSharp.Backends;

namespace NumSharp.Tests.Math
{
    /// <summary>
    ///     <c>np.argmax</c> and <c>np.argmin</c> over many short rows and over the columns of a narrow matrix
    ///     (<c>Default.Reduction.ArgAxis.Rows.cs</c>) against a loop that keeps the first of the best, and against the loops they stand in
    ///     front of.
    /// </summary>
    [TestClass]
    public class ArgMaxOverShortRowsTests
    {
        /// <summary>The dtypes: every one the vector loops serve, and some they leave alone.</summary>
        private static readonly NPTypeCode[] Types =
        {
            NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Byte, NPTypeCode.SByte,
            NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Boolean
        };

        /// <summary>Leaves the hook as other tests of this thread expect it, also after a failure.</summary>
        [TestCleanup]
        public void ResetHook() => DefaultEngine.DisableArgRowsSideBySide = false;

        /// <summary>Rows of 2 to 130 elements with many equal values, so that the first of them has to win; of floats also NaNs, zeros of
        ///     both signs and infinities.</summary>
        [TestMethod]
        public void TheFirstOfTheBest_AlongEitherAxis()
        {
            int served = 0;
            foreach (NPTypeCode type in Types)
                foreach (int length in new[] { 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 15, 16, 17, 31, 40, 64, 65, 127, 128, 130 })
                    foreach (int rows in new[] { 1, 3, 4, 7, 8, 9, 70, 1500 })
                        for (int kind = 0; kind < (type is NPTypeCode.Single or NPTypeCode.Double ? 3 : 1); kind++)
                        {
                            NDArray a = Numbers(type, rows, length, kind, rows + 31 * length + kind);
                            string what = $"({rows}, {length}) {type}, kind {kind}";
                            served += Check(a, 1, what) + Check(a, 0, what);
                            if (rows == 70 && kind == 0)
                            {
                                Check(a.copy('F'), 1, what + " in Fortran order");
                                Check(a.T, 0, what + " transposed");
                                Check(a["::-1"], 1, what + ", the last row first");
                                Check(a["::3"], 1, what + ", every third row");
                                Check(Numbers(type, rows, length + 5, kind, 9)[$":, 2:{length + 2}"], 1, what + " with gaps");
                            }
                        }

            if (System.Runtime.Intrinsics.X86.Avx2.IsSupported)
                served.Should().BeGreaterThan(1000, "most of these are folded by the new loops");
        }

        /// <summary>One extreme per row or column, at every place in turn: also in the last elements and rows, which fill no vector and no
        ///     group.</summary>
        [TestMethod]
        public void TheOnlyExtreme_AtEveryPlace()
        {
            foreach (NPTypeCode type in new[] { NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Int32, NPTypeCode.UInt64, NPTypeCode.Byte })
            {
                foreach (int length in new[] { 2, 3, 5, 8, 11, 19 })
                    for (int at = 0; at < length; at++)
                    {
                        NDArray a = np.full(new Shape(9, length), 5, type), b = np.full(new Shape(9, length), 5, type);
                        a[$":, {at}"] = 7;
                        b[$":, {at}"] = 3;
                        np.argmax(a, 1).ToArray<long>().Should().AllBeEquivalentTo((long)at, $"{type}, the largest of {length}");
                        np.argmin(b, 1).ToArray<long>().Should().AllBeEquivalentTo((long)at, $"{type}, the smallest of {length}");
                    }

                foreach (int at in new[] { 0, 1, 255, 1023, 1024, 4000, 4994, 4998, 4999 })
                    foreach (int columns in new[] { 2, 3, 7 })
                    {
                        NDArray a = np.full(new Shape(5000, columns), 5, type), b = np.full(new Shape(5000, columns), 5, type);
                        a[$"{at}"] = 7;
                        b[$"{at}"] = 3;
                        np.argmax(a, 0).ToArray<long>().Should().AllBeEquivalentTo((long)at, $"{type}, the largest of 5000 in {columns} columns");
                        np.argmin(b, 0).ToArray<long>().Should().AllBeEquivalentTo((long)at, $"{type}, the smallest of 5000 in {columns} columns");
                    }
            }
        }

        /// <summary>Rows inside further axes, the reduced one last or in the middle.</summary>
        [TestMethod]
        public void InsideMoreAxes()
        {
            foreach (NPTypeCode type in new[] { NPTypeCode.Single, NPTypeCode.Int64 })
            {
                NDArray a = Numbers(type, 5 * 7, 11 * 3, 0, 4).reshape(5, 7, 11, 3);
                for (int axis = 0; axis < 4; axis++)
                {
                    long[] now = np.argmax(a, axis).ToArray<long>();
                    DefaultEngine.DisableArgRowsSideBySide = true;
                    now.Should().Equal(np.argmax(a, axis).ToArray<long>(), $"{type} along axis {axis}");
                    DefaultEngine.DisableArgRowsSideBySide = false;
                }
            }
        }

        /// <summary>Numbers from a small set.</summary>
        /// <param name="type">The dtype.</param>
        /// <param name="rows">The rows.</param>
        /// <param name="length">Their elements.</param>
        /// <param name="kind">For floats: 0 plain numbers, 1 some NaNs, 2 zeros of both signs and infinities.</param>
        /// <param name="seed">Of the numbers.</param>
        /// <returns>A C-ordered matrix.</returns>
        private static NDArray Numbers(NPTypeCode type, int rows, int length, int kind, int seed)
        {
            var draw = new System.Random(seed);
            bool signed = type is not (NPTypeCode.Byte or NPTypeCode.UInt16 or NPTypeCode.UInt32 or NPTypeCode.UInt64 or NPTypeCode.Boolean);
            double[] choice = kind switch
            {
                1 => new[] { 1, 2, 3, -1, -5, 4, 0, 2, 3, 1, 2, 3, double.NaN },
                2 => new[] { 0.0, -0.0, 0.0, -0.0, -1, double.NegativeInfinity, draw.Next(4) == 0 ? double.PositiveInfinity : -2 },
                _ => signed ? new double[] { -9, -3, 0, 1, 2, 3, 40, 41, 42, 100 } : new double[] { 0, 1, 2, 3, 40, 41, 42, 100 }
            };
            return np.array(Enumerable.Range(0, rows * length).Select(_ => choice[draw.Next(choice.Length)]).ToArray()).astype(type).reshape(rows, length);
        }

        /// <summary>Compares both functions with a loop over the numbers and with the older loops.</summary>
        /// <param name="a">A matrix, in any layout.</param>
        /// <param name="axis">The reduced axis.</param>
        /// <param name="what">What is reduced, for the failure's text.</param>
        /// <returns>How many of the calls the new loops served.</returns>
        private static int Check(NDArray a, int axis, string what)
        {
            int before = DefaultEngine.ArgRowsSideBySideRuns;
            long[] largest = np.argmax(a, axis).ToArray<long>(), smallest = np.argmin(a, axis).ToArray<long>();
            int served = DefaultEngine.ArgRowsSideBySideRuns - before;
            DefaultEngine.DisableArgRowsSideBySide = true;
            long[] largestBefore = np.argmax(a, axis).ToArray<long>(), smallestBefore = np.argmin(a, axis).ToArray<long>();
            DefaultEngine.DisableArgRowsSideBySide = false;

            double[] all = a.astype(np.float64).copy('C').ToArray<double>();
            int rows = (int)a.shape[0], length = (int)a.shape[1];
            for (int k = 0; k < largest.Length; k++)
            {
                IEnumerable<double> line = axis == 1 ? all.Skip(k * length).Take(length) : Enumerable.Range(0, rows).Select(r => all[r * length + k]);
                (int most, int least) = (First(line, (v, best) => v > best), First(line, (v, best) => v < best));
                if (largest[k] != most || smallest[k] != least || largestBefore[k] != most || smallestBefore[k] != least)
                    Assert.Fail($"{what}, axis {axis}, place {k}: argmax {largest[k]} (before: {largestBefore[k]}), not {most}; argmin {smallest[k]} (before: {smallestBefore[k]}), not {least}");
            }

            return served;
        }

        /// <summary>The index of the first of the best numbers, or of the first NaN: NumPy's rule, one number after the other.</summary>
        /// <param name="line">The numbers.</param>
        /// <param name="better">Whether a number is strictly better than another.</param>
        /// <returns>The index.</returns>
        private static int First(IEnumerable<double> line, Func<double, double, bool> better)
        {
            int at = 0, index = -1;
            double best = 0;
            foreach (double v in line)
            {
                if (index < 0 || !double.IsNaN(best) && (double.IsNaN(v) || better(v, best)))
                    (best, index) = (v, at);
                at++;
            }

            return index;
        }
    }
}
