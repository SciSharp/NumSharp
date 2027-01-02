using System;
using System.Linq;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Backends.Kernels
{
    /// <summary>
    ///     The loops over short rows, a few columns, channels and selected elements read and write whole vectors where their operands are
    ///     narrower. Here every operand lies against an inaccessible page, at its end and at its beginning in turn: a byte too far ends the
    ///     test host. The values are compared with a loop over the elements.
    /// </summary>
    /// <remarks>Nothing else shows a read too far: what is read there is thrown away.</remarks>
    [TestClass]
    public unsafe class NarrowKernelFenceTests
    {
        /// <summary>The dtypes: every width, floats and integers.</summary>
        private static readonly NPTypeCode[] Types = { NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Int32, NPTypeCode.Int64 };

        /// <summary>Skips the test where there are no fences.</summary>
        /// <exception cref="AssertInconclusiveException">There are none.</exception>
        private static void NeedsFences()
        {
            if (!FencedMemory.IsSupported)
                Assert.Inconclusive("no inaccessible pages here.");
        }

        /// <summary>Sums, extremes and their places over short rows and narrow columns.</summary>
        [TestMethod]
        public void Reductions()
        {
            NeedsFences();
            using var memory = new FencedMemory(24);
            foreach (NPTypeCode type in Types)
                foreach (bool atEnd in new[] { true, false })
                    foreach (var (rows, columns) in new[] { (7, 2), (8, 3), (9, 5), (70, 2), (70, 3), (70, 7), (33, 9), (12, 17), (40, 31), (1100, 2), (700, 3), (400, 9), (8, 64), (9, 127) })
                    {
                        NDArray a = Placed(memory, type, atEnd, rows, columns);
                        double[] all = a.astype(np.float64).ToArray<double>();
                        string what = $"({rows}, {columns}) {type}, {(atEnd ? "at the end" : "at the beginning")}";
                        for (int axis = 0; axis < 2; axis++)
                        {
                            int count = axis == 0 ? columns : rows, length = axis == 0 ? rows : columns;
                            double At(int k, int i) => axis == 0 ? all[i * columns + k] : all[k * columns + i];
                            double[] sums = np.sum(a, axis).astype(np.float64).ToArray<double>(), most = np.max(a, axis).astype(np.float64).ToArray<double>();
                            long[] places = np.argmax(a, axis).ToArray<long>(), least = np.argmin(a, axis).ToArray<long>();
                            for (int k = 0; k < count; k++)
                            {
                                double[] line = Enumerable.Range(0, length).Select(i => At(k, i)).ToArray();
                                if (sums[k] != line.Sum() || most[k] != line.Max() || places[k] != Array.IndexOf(line, line.Max()) || least[k] != Array.IndexOf(line, line.Min()))
                                    Assert.Fail($"{what}, axis {axis}, place {k}: sum {sums[k]}, max {most[k]} at {places[k]}, min at {least[k]}");
                            }
                        }
                    }
        }

        /// <summary>Channels joined and parted, the source and the destination against a fence each.</summary>
        [TestMethod]
        public void Channels()
        {
            NeedsFences();
            using FencedMemory source = new(2), target = new(2);
            foreach (int size in new[] { 1, 2, 4, 8 })
                foreach (bool atEnd in new[] { true, false })
                    for (int channels = 2; channels <= 4; channels++)
                        for (int pixels = 32 / size; pixels < 32 / size + 70; pixels++)
                            foreach (bool join in new[] { true, false })
                            {
                                int bytes = channels * pixels * size;
                                byte* from = source.Place(bytes, atEnd), to = target.Place(bytes, atEnd);
                                new System.Random(bytes).NextBytes(new Span<byte>(from, bytes));
                                new Span<byte>(to, bytes).Clear();
                                // Axis 0 the channels, axis 1 the pixels; strides in elements.
                                long* planes = stackalloc long[2] { pixels, 1 }, points = stackalloc long[2] { 1, channels }, shape = stackalloc long[2] { channels, pixels };
                                bool ran = ChannelCopy.TryCopy(from, to, join ? planes : points, join ? points : planes, shape, 2, size);
                                ran.Should().Be(System.Runtime.Intrinsics.X86.Avx2.IsSupported);
                                for (int c = 0; ran && c < channels; c++)
                                    for (int p = 0; p < pixels; p++)
                                    {
                                        long plane = ((long)c * pixels + p) * size, point = ((long)p * channels + c) * size;
                                        if (!new Span<byte>(from + (join ? plane : point), size).SequenceEqual(new Span<byte>(to + (join ? point : plane), size)))
                                            Assert.Fail($"{channels} channels of {pixels} elements of {size} bytes, {(join ? "joined" : "parted")}: channel {c} of pixel {p}");
                                    }
                            }
        }

        /// <summary>One value, or as many as are selected, written through a mask: the elements, the mask and the values against a fence each.</summary>
        [TestMethod]
        public void SelectedElements_FilledAndAssigned()
        {
            NeedsFences();
            using FencedMemory elements = new(11), masks = new(1), packed = new(11), scalar = new(1);
            foreach (int size in new[] { 1, 2, 4, 8, 16 })
                foreach (int count in Enumerable.Range(0, 70).Concat(new[] { 500, 1023, 1024, 1025, 1100, 2600 }))
                    for (int kind = 0; kind < 4; kind++)
                    {
                        var draw = new System.Random(count * 4 + kind);
                        byte* mask = masks.Place(count, atEnd: true), to = elements.Place((long)count * size, atEnd: true);
                        for (int i = 0; i < count; i++)
                            mask[i] = (byte)(kind == 0 ? 1 : kind == 1 ? 0 : draw.Next(kind == 2 ? 2 : 40) == 0 ? 1 : 0);
                        byte* value = scalar.Place(size, atEnd: true);
                        new System.Random(7).NextBytes(new Span<byte>(value, size));
                        int selected = new Span<byte>(mask, count).ToArray().Count(m => m != 0);
                        byte* values = packed.Place((long)selected * size, atEnd: true);
                        new System.Random(count).NextBytes(new Span<byte>(values, selected * size));
                        string what = $"{count} elements of {size} bytes, {selected} selected";

                        new Span<byte>(to, count * size).Fill(0x5a);
                        SelectedElements.Fill(to, size, value, size, mask, count);
                        for (int i = 0; i < count; i++)
                            for (int b = 0; b < size; b++)
                                if (to[i * size + b] != (mask[i] != 0 ? value[b] : 0x5a))
                                    Assert.Fail($"{what}, filled: element {i}");

                        new Span<byte>(to, count * size).Fill(0x5a);
                        SelectedElements.Assign(to, size, values, selected, size, mask, count).Should().Be(selected, what);
                        for (int i = 0, k = 0; i < count; i++)
                        {
                            for (int b = 0; b < size; b++)
                                if (to[i * size + b] != (mask[i] != 0 ? values[k * size + b] : 0x5a))
                                    Assert.Fail($"{what}, assigned: element {i}");
                            k += mask[i] != 0 ? 1 : 0;
                        }
                    }
        }

        /// <summary>Samples and bools written up to a fence.</summary>
        [TestMethod]
        public void PredicatesAndFormulas()
        {
            NeedsFences();
            using FencedMemory numbers = new(2), bools = new(1);
            foreach (NPTypeCode type in new[] { NPTypeCode.Single, NPTypeCode.Double })
                for (int n = 1; n < 140; n++)
                {
                    NDArray x = Placed(numbers, type, true, n), into = np.frombuffer((IntPtr)bools.Place(n, atEnd: true), n, NPTypeCode.Boolean);
                    x[$"{n / 2}"] = double.NaN;
                    np.isnan(x, @out: into);
                    into.ToArray<bool>().Should().Equal(Enumerable.Range(0, n).Select(i => i == n / 2), $"isnan of {n} {type}");
                    np.evaluate((NDExpr)x * 2 < 7, @out: into);
                    double[] all = x.astype(np.float64).ToArray<double>();
                    into.ToArray<bool>().Should().Equal(all.Select(v => v * 2 < 7), $"a comparison of {n} {type}");
                    np.evaluate(NDExpr.Where((NDExpr)into, (NDExpr)x, -1)).astype(np.float64).ToArray<double>().Should().Equal(all.Select(v => v * 2 < 7 ? v : -1), $"a selection of {n} {type}");
                }
        }

        /// <summary>An array of small numbers over the memory's end or beginning.</summary>
        /// <param name="memory">The memory.</param>
        /// <param name="type">The dtype.</param>
        /// <param name="atEnd">Where the array lies.</param>
        /// <param name="shape">Its shape.</param>
        /// <returns>The array; the memory belongs to the caller.</returns>
        private static NDArray Placed(FencedMemory memory, NPTypeCode type, bool atEnd, params long[] shape)
        {
            long count = shape.Aggregate(1L, (x, y) => x * y), bytes = count * type.SizeOf();
            NDArray a = np.frombuffer((IntPtr)memory.Place(bytes, atEnd), bytes, type).reshape(shape);
            a["..."] = np.random.default_rng((int)count).integers(0, 9, new Shape(shape), np.int64).astype(type);
            return a;
        }
    }
}
