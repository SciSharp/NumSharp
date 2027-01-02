using System;
using System.Collections.Generic;
using System.Linq;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Selection
{
    /// <summary>
    ///     <c>a[mask] = value</c> and <c>a[mask] = values</c> over whole vectors: the two primitives under them
    ///     (<see cref="SelectedElements.Fill(byte*, long, byte*, int, byte*, long)"/>, <see cref="SelectedElements.Assign"/>) against a loop
    ///     with one test per element, and the setter over every dtype and layout against the same loop.
    /// </summary>
    /// <remarks>The memory around the elements holds bytes that must stay; an unselected element keeps its value, and is never written: on
    ///     Windows <c>SelectedElementsTests</c> shows that of the stores used here.</remarks>
    [TestClass]
    public unsafe class MaskAssignmentTests
    {
        /// <summary>The widths of an element.</summary>
        private static readonly int[] Sizes = { 1, 2, 4, 8, 16 };

        /// <summary>Masks of a length: none, all, sparse, dense and scattered ones, and runs. A selected element's byte is any but 0.</summary>
        /// <param name="count">The number of elements.</param>
        /// <param name="seed">Of the random ones.</param>
        /// <returns>The masks.</returns>
        private static IEnumerable<byte[]> Masks(int count, int seed)
        {
            var draw = new System.Random(seed);
            byte[] Mask(Func<int, bool> selected) => Enumerable.Range(0, count).Select(i => selected(i) ? (byte)draw.Next(1, 256) : (byte)0).ToArray();
            yield return Mask(_ => false);
            yield return Mask(_ => true);
            yield return Mask(i => i / 37 % 2 == 0);
            yield return Mask(i => i == count - 1);
            foreach (double part in new[] { 0.03, 0.5, 0.9 })
                yield return Mask(_ => draw.NextDouble() < part);
        }

        /// <summary>One value for every selected element, of each width, side by side, with gaps and backwards.</summary>
        [TestMethod]
        public void Fill_WritesTheValueIntoTheSelectedOnesOnly()
            => EveryRow((size, step, mask, memory, first) =>
            {
                byte[] value = Noise(size, size + 7), expected = (byte[])memory.Clone();
                for (int i = 0; i < mask.Length; i++)
                    if (mask[i] != 0)
                        value.CopyTo(expected, first + i * step);
                fixed (byte* to = memory, one = value, m = mask)
                    SelectedElements.Fill(to + first, step, one, size, m, mask.Length);
                return expected;
            });

        // NumPy 2.5.4: a = np.arange(68, dtype=dt), x = a[1:66], x[mask] = x[32:33].
        // The first 32 selected elements precede the source, the last selected one is the tail.
        [TestMethod]
        public void ScalarFromAnOffsetViewSurvivesWholeGroupsAndTheTail()
        {
            using var mask = np.array(Enumerable.Range(0, 65).Select(i => i < 32 || i == 33 || i >= 63).ToArray());
            using var source = np.arange(68);
            foreach (var type in new[] { NPTypeCode.SByte, NPTypeCode.Int16, NPTypeCode.Int32, NPTypeCode.Int64, NPTypeCode.Complex })
            {
                using var a = source.astype(type);
                using var x = a["1:66"];
                using var value = x["32:33"];
                x[mask] = value;
                using var expected = np.array(Enumerable.Range(0, 68)
                    .Select(i => i is >= 1 and <= 32 or 34 or 64 or 65 ? 33 : i).ToArray()).astype(type);
                CollectionAssert.AreEqual(expected.tobytes(), a.tobytes(), type.ToString());
            }
        }

        /// <summary>One value for each selected element, consumed in order, with none, a few and many values behind the row's own: the row takes
        ///     exactly its own, and says how many.</summary>
        [TestMethod]
        public void Assign_TakesOneValueForEachSelectedOne()
        {
            foreach (int behind in new[] { 0, 1, 3, 7, 8, 31, 40 })
                EveryRow((size, step, mask, memory, first) =>
                {
                    int selected = mask.Count(m => m != 0), taken = 0;
                    byte[] values = Noise((selected + behind) * size, selected + 3), expected = (byte[])memory.Clone();
                    for (int i = 0; i < mask.Length; i++)
                        if (mask[i] != 0)
                            System.Array.Copy(values, size * taken++, expected, first + i * step, size);
                    fixed (byte* to = memory, all = values, m = mask)
                    {
                        long used = SelectedElements.Assign(to + first, step, all, selected + behind, size, m, mask.Length);
                        if (used != selected)
                            Assert.Fail($"{mask.Length} elements of {size} bytes, {step} apart: {used} values used, not {selected}");
                    }

                    return expected;
                });
        }

        /// <summary>The setter, for every dtype and layout of the array and the mask: a number, and an array of as many numbers as the mask
        ///     selects.</summary>
        [TestMethod]
        public void Setter_OfEveryDtypeAndLayout()
        {
            var types = new[]
            {
                NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64,
                NPTypeCode.UInt64, NPTypeCode.Char, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex
            };
            var layouts = new Dictionary<string, Func<NDArray, NDArray>>
            {
                ["C"] = a => a.copy('C'), ["F"] = a => a.copy('F'), ["transposed"] = a => a.T.copy('C').T,
                ["every second column"] = a => { NDArray wide = np.zeros(new Shape(a.shape[0], 2 * a.shape[1]), a.dtype); wide[":, ::2"] = a; return wide[":, ::2"]; },
                ["reversed"] = a => { NDArray back = a["::-1, ::-1"].copy(); return back["::-1, ::-1"]; }
            };
            np.random.seed(3);
            NDArray source = np.random.randint(0, 2, new Shape(45, 67)), chosen = np.random.rand(45, 67) < 0.4;
            int selected = (int)np.count_nonzero(chosen);
            NDArray numbers = np.random.randint(0, 2, new Shape(selected));
            foreach (NPTypeCode type in types)
                foreach (var (left, lay) in layouts)
                    foreach (var (right, layMask) in layouts)
                    {
                        NDArray start = source.astype(type), values = numbers.astype(type), one = lay(start), many = lay(start), mask = layMask(chosen);
                        one[mask] = values["0:1"];
                        many[mask] = values;
                        int next = 0;
                        for (int r = 0; r < 45; r++)
                            for (int c = 0; c < 67; c++)
                            {
                                bool hit = (bool)chosen[r, c];
                                object single = hit ? values.GetAtIndex(0) : start.GetAtIndex(r * 67 + c), each = hit ? values.GetAtIndex(next++) : single;
                                if (!one.GetValue(r, c).Equals(single) || !many.GetValue(r, c).Equals(each))
                                    Assert.Fail($"{type}, {left} array, {right} mask: ({r}, {c}) is {one.GetValue(r, c)} and {many.GetValue(r, c)}, not {single} and {each}");
                            }
                    }
        }

        /// <summary>Values that lie in the array itself (in front of the places written, at them, behind them, backwards, two apart) or apart from it, and
        ///     of its dtype or another: all are read before the first is written. The array is a dense view that begins inside its buffer.</summary>
        [TestMethod]
        public void Setter_OfValuesFromTheArrayItself()
        {
            foreach (int count in new[] { 10, 100, 3000 })
            {
                long[] plain = Enumerable.Range(0, 3 * count).Select(i => 7L * i).ToArray();
                bool[] hit = Enumerable.Range(0, count).Select(i => i % 3 != 1).ToArray();
                int selected = hit.Count(h => h);
                foreach (var (first, step) in new[] { (count - 5, 1), (count, 1), (count + 3, 1), (count + selected - 1, -1), (0, 2), (2 * count, 1) })
                    foreach (bool converted in new[] { false, true })
                    {
                        NDArray all = np.array(plain), part = all[$"{count}:{2 * count}"], values = all[$"{first}:{first + step * selected}:{step}"];
                        part[np.array(hit)] = converted ? values.astype(np.float64) + 0.75 : values;
                        long[] expected = (long[])plain.Clone();
                        for (int i = 0, k = 0; i < count; i++)
                            if (hit[i])
                                expected[count + i] = plain[first + step * k++];
                        all.ToArray<long>().Should().Equal(expected, $"{count} elements, values from {first} by {step}, converted {converted}");
                    }
            }
        }

        /// <summary>Bytes no two neighbours of which are equal.</summary>
        /// <param name="bytes">How many.</param>
        /// <param name="seed">Which.</param>
        /// <returns>The bytes.</returns>
        private static byte[] Noise(int bytes, int seed)
        {
            var noise = new byte[bytes];
            new System.Random(seed).NextBytes(noise);
            for (int i = 1; i < bytes; i++)
                if (noise[i] == noise[i - 1])
                    noise[i]++;
            return noise;
        }

        /// <summary>Runs a check over every width, distance, length and mask, and compares all memory with what it should hold.</summary>
        /// <param name="run">Gets a width, the bytes from one element to the next, the mask, the memory and the first element's place in it;
        ///     changes the memory and returns what it should be then.</param>
        private static void EveryRow(Func<int, int, byte[], byte[], int, byte[]> run)
        {
            foreach (int size in Sizes)
                foreach (int step in new[] { size, 2 * size, 3 * size + 1, -size })
                    // Around each mask width, a block of 1,024, and longer.
                    foreach (int count in new[] { 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 1023, 1024, 1025, 1100, 2100 })
                        foreach (byte[] mask in Masks(count, count + size))
                        {
                            int span = System.Math.Abs(step) * (count - 1) + size;
                            byte[] memory = Noise(span + 128, count + step);
                            int first = 64 + (step < 0 ? span - size : 0);
                            byte[] expected = run(size, step, mask, memory, first);
                            int wrong = memory.AsSpan().CommonPrefixLength(expected);
                            if (wrong != memory.Length)
                                Assert.Fail($"{count} elements of {size} bytes, {step} apart, {mask.Count(m => m != 0)} selected: byte {wrong - first} is {memory[wrong]}, not {expected[wrong]}");
                        }
        }
    }
}
