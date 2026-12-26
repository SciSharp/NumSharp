using System;
using System.Collections.Generic;
using System.Linq;
using NumSharp.Backends;

namespace NumSharp.Tests.Math
{
    /// <summary>
    ///     Reductions across the rows of a narrow matrix and over several axes: the routes that keep the columns' sums in registers, take
    ///     several rows as one and reduce one axis after the other (<c>NumPySlabReduce.cs</c>, <c>Default.Reduction.Add.Stages.cs</c>,
    ///     <c>Default.Reduction.MinMax.Rows.cs</c>) against the routes they stand in front of, byte for byte.
    /// </summary>
    /// <remarks>The older routes are the ports of NumPy's loops, which the oracle compares with NumPy itself.</remarks>
    [TestClass]
    public class ReductionOverNarrowRowsTests
    {
        /// <summary>The reductions, by name. <c>average</c> and <c>std</c> are left out: they divide and take roots of what is here.</summary>
        private static readonly Dictionary<string, Func<NDArray, int[], bool, NDArray>> Reductions = new()
        {
            ["sum"] = (a, axes, keep) => axes.Length == 1 ? np.sum(a, axes[0], keepdims: keep) : np.sum(a, axes, keepdims: keep),
            ["mean"] = (a, axes, keep) => axes.Length == 1 ? np.mean(a, axes[0], keepdims: keep) : np.mean(a, axes, keepdims: keep),
            ["var"] = (a, axes, keep) => axes.Length == 1 ? np.var(a, axes[0], keepdims: keep) : np.var(a, axes, keepdims: keep),
            ["max"] = (a, axes, keep) => axes.Length == 1 ? np.max(a, axes[0], keepdims: keep) : np.max(a, axes, keepdims: keep),
            ["min"] = (a, axes, keep) => axes.Length == 1 ? np.min(a, axes[0], keepdims: keep) : np.min(a, axes, keepdims: keep),
            ["nanmax"] = (a, axes, keep) => axes.Length == 1 ? np.nanmax(a, axes[0], keepdims: keep) : np.nanmax(a, axes, keepdims: keep)
        };

        /// <summary>Every dtype the routes take or have to leave alone.</summary>
        private static readonly NPTypeCode[] Types =
        {
            NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Byte, NPTypeCode.SByte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32,
            NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Boolean, NPTypeCode.Half
        };

        /// <summary>Leaves the hook as other tests of this thread expect it, also after a failure.</summary>
        [TestCleanup]
        public void ResetHook() => NumPySlabReduce.Disabled = false;

        /// <summary>Rows of 1 to 40 elements reduced along the first axis, for every dtype, in C and Fortran order, with gaps, and with a
        ///     further kept axis around them.</summary>
        [TestMethod]
        public void NarrowRows_AlongTheFirstAxis()
        {
            int served = 0;
            foreach (NPTypeCode type in Types)
                foreach (int columns in new[] { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 17, 20, 24, 31, 33, 40 })
                    foreach (int rows in new[] { 6, 31, 700, 2100 })
                    {
                        NDArray a = Numbers(type, columns + rows, rows, columns);
                        served += Same(a, new[] { 0 }, $"({rows}, {columns}) {type}", "sum", "max", "min");
                        if (rows == 700 && type is NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Int32)
                        {
                            Same(a.copy('F'), new[] { 0 }, $"({rows}, {columns}) {type} in Fortran order", "sum", "mean", "max");
                            Same(a.T, new[] { 1 }, $"({columns}, {rows}) {type}, a transposed view", "sum", "mean", "var", "max", "nanmax");
                            Same(Numbers(type, 5, rows, columns + 3)[$":, 1:{columns + 1}"], new[] { 0 }, $"({rows}, {columns}) {type} with gaps", "sum", "max");
                            Same(a["::-1"], new[] { 0 }, $"({rows}, {columns}) {type} from the last row", "sum", "max");
                            Same(Numbers(type, 6, 3, rows, columns), new[] { 1 }, $"(3, {rows}, {columns}) {type}", "sum", "mean", "max", "min");
                        }
                    }

            if (System.Runtime.Intrinsics.X86.Avx.IsSupported)
                served.Should().BeGreaterThan(600, "most of these are reduced by the new routes");
        }

        /// <summary>Every set of two axes or more of some shapes, for every dtype, with and without the reduced axes in the result.</summary>
        [TestMethod]
        public void SeveralAxes_InStages()
        {
            var shapes = new[] { new long[] { 32, 20, 3 }, new long[] { 4, 3, 16, 2, 16, 2 }, new long[] { 7, 1, 9, 30 }, new long[] { 5, 6, 7, 8 }, new long[] { 40, 2, 40 } };
            int served = 0;
            foreach (long[] shape in shapes)
                foreach (NPTypeCode type in Types)
                {
                    NDArray c = Numbers(type, shape.Length, shape), f = c.copy('F');
                    for (int set = 1; set < (1 << shape.Length) - 1; set++)
                    {
                        int[] axes = Enumerable.Range(0, shape.Length).Where(d => (set >> d & 1) != 0).ToArray();
                        // Six dimensions have sixty sets: every one for two dtypes, some for the others.
                        if (axes.Length < 2 || shape.Length == 6 && type is not (NPTypeCode.Single or NPTypeCode.Byte) && set % 7 != 0)
                            continue;
                        string what = $"({string.Join(", ", shape)}) {type} over ({string.Join(", ", axes)})";
                        served += Same(c, axes, what, "sum", "mean", "var", "max", "min");
                        if (set % 3 == 0)
                            Same(f, axes, what + " in Fortran order", "sum", "mean", "max", "nanmax");
                    }
                }

            if (System.Runtime.Intrinsics.X86.Avx.IsSupported)
                served.Should().BeGreaterThan(300, "most of these are reduced by the new routes");
        }

        /// <summary>
        ///     Numbers whose order shows: zeros of both signs, NaNs of two kinds and signs, infinities that cancel, and sums that round. The
        ///     answers are the older routes' to the bit, a NaN's payload included.
        /// </summary>
        [TestMethod]
        public void NumbersWhoseOrderShows()
        {
            var random = new System.Random(11);
            foreach (NPTypeCode type in new[] { NPTypeCode.Single, NPTypeCode.Double })
                foreach (int columns in new[] { 2, 3, 5, 8, 11 })
                    for (int kind = 0; kind < 6; kind++)
                        foreach (long[] shape in new[] { new long[] { 900, columns }, new long[] { 30, 30, columns }, new long[] { 6, 150, columns }, new long[] { 9, columns, 100, 2 } })
                        {
                            NDArray a = Numbers(type, kind, shape);
                            int bad = kind switch { 0 => 0, 1 => 3, _ => (int)a.size / 5 };
                            if (kind is 1 or 2 or 5)
                                a = kind == 5 ? a * 0.0 : a;
                            for (int k = 0; k < bad; k++)
                                Put(a, random.Next((int)a.size), kind switch
                                {
                                    1 => new[] { 0x7fc00123u, 0xffc00456u, 0x7fc00001u }[k % 3],
                                    2 => new[] { 0x7fc00123u, 0xffc00456u, 0x3f800000u }[random.Next(3)],
                                    3 => new[] { 0x00000000u, 0x80000000u }[random.Next(2)],
                                    4 => new[] { 0x7f800000u, 0xff800000u, 0x3f800000u, 0x3f800000u }[random.Next(4)],
                                    _ => 0x80000000u
                                });
                            NDArray below = -np.abs(a);
                            foreach (NDArray one in new[] { a, below })
                            {
                                int last = shape.Length - 1;
                                Same(one, new[] { 0 }, $"({string.Join(", ", shape)}) {type}, kind {kind}", "sum", "max", "min", "nanmax");
                                if (last > 1)
                                    Same(one, new[] { 0, 1 }, $"({string.Join(", ", shape)}) {type}, kind {kind}, two axes", "sum", "max", "min", "nanmax");
                                if (last == 3)
                                    Same(one, new[] { 1, 3 }, $"({string.Join(", ", shape)}) {type}, kind {kind}, pairs", "sum", "max", "min", "nanmax");
                            }
                        }
        }

        /// <summary>The largest numbers of the integer dtypes: sums that wrap in int64, and means whose sums would leave the integers that
        ///     float64 holds.</summary>
        [TestMethod]
        public void LargeIntegers()
        {
            foreach (NPTypeCode type in new[] { NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Int32, NPTypeCode.UInt32 })
                foreach (long[] shape in new[] { new long[] { 5000, 3 }, new long[] { 50, 60, 3 }, new long[] { 20, 3, 60 } })
                {
                    NDArray a = np.random.default_rng(3).integers(0, 1000, new Shape(shape), np.int64) * 9_100_000_000_000_001L;
                    a = type is NPTypeCode.Int32 or NPTypeCode.UInt32 ? (a % 4_294_967_295L).astype(type) : a.astype(type);
                    Same(a, new[] { 0 }, $"({string.Join(", ", shape)}) {type}", "sum", "mean", "max", "min");
                    if (shape.Length == 3)
                        foreach (int[] axes in new[] { new[] { 0, 1 }, new[] { 0, 2 }, new[] { 1, 2 } })
                            Same(a, axes, $"({string.Join(", ", shape)}) {type} over ({string.Join(", ", axes)})", "sum", "mean", "max", "min");
                }
        }

        /// <summary>Parts of larger arrays, whose rows have a gap behind each, over every set of axes: NumPy adds the pairwise sums of the rows
        ///     one after the other there, and not pairwise again.</summary>
        [TestMethod]
        public void RowsWithAGap_OverEverySetOfAxes()
        {
            foreach (NPTypeCode type in new[] { NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Int32, NPTypeCode.Int64 })
                foreach (long[] shape in new[] { new long[] { 10, 8, 19 }, new long[] { 6, 57, 11 }, new long[] { 14, 8, 6, 13 }, new long[] { 3, 9, 12, 20 }, new long[] { 5, 40, 3, 2 }, new long[] { 9, 30, 1, 7 } })
                {
                    long[] larger = shape[..^1].Append(shape[^1] + 5).ToArray();
                    NDArray gaps = Numbers(type, 3, larger)[$"..., 1:{shape[^1] + 1}"], dense = Numbers(type, 4, shape);
                    for (int set = 1; set < 1 << shape.Length; set++)
                    {
                        int[] axes = Enumerable.Range(0, shape.Length).Where(d => (set >> d & 1) != 0).ToArray();
                        string what = $"({string.Join(", ", shape)}) {type} over ({string.Join(", ", axes)})";
                        Same(gaps, axes, what + ", rows with a gap", "sum", "mean", "max");
                        Same(dense, axes, what, "sum", "mean", "max");
                        Same(np.swapaxes(gaps, 0, -2), axes, what + ", two axes exchanged", "sum", "max");
                    }
                }
        }

        /// <summary>The mean of so many large 32-bit integers that their sum is beyond the integers of float64: there the order of the
        ///     additions shows, so NumPy's has to be kept.</summary>
        [TestMethod]
        public void MeansOfMillionsOfLargeIntegers()
        {
            NDArray a = (np.random.default_rng(8).integers(0, 1000, new Shape(1500, 2000, 2), np.int64) * -977L + 4_294_967_295L).astype(np.uint32);
            Same(a, new[] { 0, 1 }, "3 million large uint32", "mean", "sum");
        }

        /// <summary>An extreme that only the last rows have, which fill no group of rows, and a negative zero at every place.</summary>
        [TestMethod]
        public void TheLastRowsCount()
        {
            foreach (NPTypeCode type in new[] { NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Int64, NPTypeCode.Byte })
                foreach (int columns in new[] { 2, 3, 5 })
                    foreach (int at in new[] { 0, 1000, 4990, 4998, 4999 })
                    {
                        NDArray a = np.full(new Shape(5000, columns), 5, type);
                        a[$"{at}"] = 7;
                        np.max(a, 0).astype(np.float64).ToArray<double>().Should().AllBeEquivalentTo(7.0, $"{type} in {columns} columns, row {at}");
                        np.sum(a, 0).astype(np.float64).ToArray<double>().Should().AllBeEquivalentTo(25_002.0, $"{type} in {columns} columns, row {at}");
                        a[$"{at}"] = 3;
                        np.min(a, 0).astype(np.float64).ToArray<double>().Should().AllBeEquivalentTo(3.0, $"{type} in {columns} columns, row {at}");
                    }

            for (int n = 1; n < 70; n++)
                for (int at = -1; at < n; at++)
                {
                    float[] single = new float[n];
                    double[] twice = new double[n];
                    if (at >= 0)
                        (single[at], twice[at]) = (-0.0f, -0.0);
                    unsafe
                    {
                        fixed (float* s = single)
                        fixed (double* d = twice)
                            if (NumPyMinMaxReduce.HasNegativeZero(s, n) != at >= 0 || NumPyMinMaxReduce.HasNegativeZero(d, n) != at >= 0)
                                Assert.Fail($"a negative zero at {at} of {n}");
                    }
                }
        }

        /// <summary>Numbers of a dtype, of many magnitudes for the inexact ones, so that another order of additions shows.</summary>
        /// <param name="type">The dtype.</param>
        /// <param name="seed">Of the numbers.</param>
        /// <param name="shape">The shape.</param>
        /// <returns>A C-ordered array.</returns>
        private static NDArray Numbers(NPTypeCode type, int seed, params long[] shape)
        {
            var random = np.random.default_rng(seed);
            if (type is NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Half)
                return (random.standard_normal(new Shape(shape)) * np.exp2(random.integers(-6, 7, new Shape(shape), np.int64))).astype(type);
            int low = type is NPTypeCode.SByte or NPTypeCode.Int16 or NPTypeCode.Int32 or NPTypeCode.Int64 ? -100 : 0;
            return random.integers(low, type == NPTypeCode.Boolean ? 2 : 120, new Shape(shape), np.int64).astype(type);
        }

        /// <summary>Writes a number, given as float32 bits, into a float32 or float64 array: a NaN keeps its payload's place and sign.</summary>
        /// <param name="a">The array.</param>
        /// <param name="at">The place in C order.</param>
        /// <param name="bits">The bits.</param>
        private static unsafe void Put(NDArray a, int at, uint bits)
        {
            if (a.GetTypeCode == NPTypeCode.Single)
                ((uint*)a.Address)[at] = bits;
            else
                ((ulong*)a.Address)[at] = (bits & 0x7f800000u) == 0x7f800000u
                    ? (ulong)(bits >> 31) << 63 | 0x7ff0000000000000ul | (ulong)(bits & 0x7fffffu) << 29
                    : BitConverter.DoubleToUInt64Bits(BitConverter.UInt32BitsToSingle(bits));
        }

        /// <summary>Compares reductions with the older routes: the bytes, the dtype, the shape and the strides.</summary>
        /// <param name="a">The array.</param>
        /// <param name="axes">The reduced axes.</param>
        /// <param name="what">What is reduced, for the failure's text.</param>
        /// <param name="names">The reductions.</param>
        /// <returns>How many of them the new routes computed.</returns>
        private static int Same(NDArray a, int[] axes, string what, params string[] names)
        {
            int served = 0;
            foreach (string name in names)
                foreach (bool keep in new[] { false, true })
                {
                    NumPySlabReduce.Disabled = true;
                    NDArray expected = Reductions[name](a, axes, keep);
                    NumPySlabReduce.Disabled = false;
                    int before = NumPySlabReduce.Runs;
                    NDArray actual = Reductions[name](a, axes, keep);
                    served += NumPySlabReduce.Runs > before ? 1 : 0;
                    if (actual.dtype != expected.dtype || !actual.shape.SequenceEqual(expected.shape) || !actual.strides.SequenceEqual(expected.strides)
                        || !actual.tobytes().AsSpan().SequenceEqual(expected.tobytes()))
                        Assert.Fail($"{name} of {what}{(keep ? ", keepdims" : "")}: {actual.dtype} {actual} with strides ({string.Join(", ", actual.strides)}), "
                            + $"not {expected.dtype} {expected} with ({string.Join(", ", expected.strides)})");
                }

            return served;
        }
    }
}
