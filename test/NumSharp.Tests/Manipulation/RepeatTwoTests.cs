using System;
using System.Linq;
using System.Runtime.InteropServices;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Manipulation
{
    [TestClass]
    public class RepeatTwoTests
    {
        [TestMethod]
        public void SixteenByteRowsRepeatAcrossBothVectorHalves()
        {
            // NumPy copies the entire trailing slab for each count. A 512-bit
            // store holds four full rows, even for one-byte input elements.
            foreach (var (type, width) in new[]
                     {
                         (NPTypeCode.Boolean, 1), (NPTypeCode.Byte, 1), (NPTypeCode.SByte, 1),
                         (NPTypeCode.Int16, 2), (NPTypeCode.UInt16, 2), (NPTypeCode.Char, 2), (NPTypeCode.Half, 2),
                         (NPTypeCode.Int32, 4), (NPTypeCode.UInt32, 4), (NPTypeCode.Single, 4),
                         (NPTypeCode.Int64, 8), (NPTypeCode.UInt64, 8), (NPTypeCode.Double, 8),
                         (NPTypeCode.Complex, 16), (NPTypeCode.Decimal, 16)
                     })
            {
                var bytes = Enumerable.Range(0, 16 * 10).Select(i => (byte)(i * 97 + i / 13 + 31)).ToArray();
                if (type == NPTypeCode.Decimal)
                {
                    var values = Enumerable.Range(0, 10).Select(i => new decimal(i + 1, i, 0, i % 2 == 0, (byte)i)).ToArray();
                    bytes = MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
                }
                using var buffer = np.frombuffer(bytes, type);
                using var owner = buffer.copy();
                using var matrix = owner.reshape(10, 16 / width);
                using var rows = matrix["1:,:"];
                foreach (int count in new[] { 3, 4, 5, 7, 8, 9, 0 })
                {
                    int[] counts = count == 0 ? new[] { 0, 3, 4, 5, 7, 8, 9, 1, 4 } : Enumerable.Repeat(count, 9).ToArray();
                    using var repeats = count == 0 ? np.array(counts) : NDArray.Scalar(count);
                    using var result = np.repeat(rows, repeats, axis: 0);
                    Assert.AreEqual(type, result.typecode);
                    CollectionAssert.AreEqual(new long[] { counts.Sum(), 16 / width }, result.shape);
                    var actual = result.tobytes();
                    int offset = 0;
                    for (int i = 0; i < counts.Length; i++)
                        for (int j = 0; j < counts[i]; j++, offset += 16)
                            Assert.IsTrue(bytes.AsSpan(16 * (i + 1), 16).SequenceEqual(actual.AsSpan(offset, 16)),
                                $"{type}, count {count}, row {i}, copy {j}");
                }
            }
        }

        [TestMethod]
        public void RawChunkWidthsAndTailsEndAtBufferBoundary()
        {
            // Each width runs across the 16-byte input threshold and every possible tail.
            using var two = NDArray.Scalar(2);
            foreach (var (type, width) in new[]
                     {
                         (NPTypeCode.Boolean, 1), (NPTypeCode.Byte, 1), (NPTypeCode.SByte, 1),
                         (NPTypeCode.Int16, 2), (NPTypeCode.UInt16, 2), (NPTypeCode.Char, 2), (NPTypeCode.Half, 2),
                         (NPTypeCode.Int32, 4), (NPTypeCode.UInt32, 4), (NPTypeCode.Single, 4),
                         (NPTypeCode.Int64, 8), (NPTypeCode.UInt64, 8), (NPTypeCode.Double, 8),
                         (NPTypeCode.Complex, 16), (NPTypeCode.Decimal, 16)
                     })
            {
                var bytes = Enumerable.Range(0, 68 * width).Select(i => unchecked((byte)(173 * i + 51))).ToArray();
                if (type == NPTypeCode.Decimal)
                {
                    var decimals = Enumerable.Range(0, 68).Select(i =>
                        new decimal(i, i * 17, 0, (i & 1) != 0, (byte)(i % 29))).ToArray();
                    bytes = MemoryMarshal.AsBytes(decimals.AsSpan()).ToArray();
                }
                using var original = np.frombuffer(bytes, type);
                using var owner = original.copy();
                for (int n = 1; n <= 67; n++)
                {
                    using var view = owner[$"-{n}:"];
                    using var result = np.repeat(view, two);
                    Assert.AreEqual(type, result.typecode);
                    Assert.AreEqual(2L * n, result.size);
                    Assert.IsTrue(result.flags.owndata && result.Shape.IsWriteable && result.Shape.IsContiguous);
                    byte[] actual = result.tobytes();
                    for (int i = 0; i < actual.Length; i++)
                    {
                        int at = (68 - n + i / (2 * width)) * width + i % width;
                        if (actual[i] != bytes[at]) Assert.Fail($"{type}, length {n}, byte {i}");
                    }
                }
            }
        }

        [TestMethod]
        public void HigherCountsAtShuffleBoundaries()
        {
            // End every source view at the guard page. Include the first count wide
            // enough to return to the broadcast kernel and all possible vector tails.
            foreach (var (type, width) in new[]
                     {
                         (NPTypeCode.Boolean, 1), (NPTypeCode.Byte, 1), (NPTypeCode.SByte, 1),
                         (NPTypeCode.Int16, 2), (NPTypeCode.UInt16, 2), (NPTypeCode.Char, 2), (NPTypeCode.Half, 2),
                         (NPTypeCode.Int32, 4), (NPTypeCode.UInt32, 4), (NPTypeCode.Single, 4),
                         (NPTypeCode.Int64, 8), (NPTypeCode.UInt64, 8), (NPTypeCode.Double, 8),
                         (NPTypeCode.Complex, 16), (NPTypeCode.Decimal, 16)
                     })
            {
                var bytes = new byte[544];
                for (int i = 0; i < bytes.Length; i++) bytes[i] = unchecked((byte)(i * 181 + i / 11));
                if (type == NPTypeCode.Decimal)
                    for (int i = 0; i < bytes.Length; i += 16)
                    {
                        bytes[i] = bytes[i + 1] = 0;
                        bytes[i + 2] %= 29;
                        bytes[i + 3] &= 128;
                    }
                using var storage = np.frombuffer(bytes, type);
                using var owner = storage.copy();
                for (int len = 512 - width; len < 528; len += width)
                {
                    using var input = owner[$"-{len / width}:"];
                    for (int n = 3; n <= System.Math.Max(5, 32 / width + 1); n++)
                    {
                        using var count = np.array(new short[] { (short)n });
                        using var result = np.repeat(input, count);
                        Assert.AreEqual(type, result.typecode);
                        Assert.IsTrue(result.flags.owndata && result.Shape.IsWriteable);
                        byte[] actual = result.tobytes();
                        Assert.AreEqual(len * n, actual.Length);
                        for (int i = 0; i < actual.Length; i++)
                            if (actual[i] != bytes[bytes.Length - len + i / (n * width) * width + i % width])
                                Assert.Fail($"{type}, count {n}, length {len}, byte {i}");
                    }
                }
            }
        }

        /// <summary>
        ///     The shuffle kernel repeats chunks of 1, 2, 4 and 8 bytes 3 to 31 times from one vector of input on: each chunk's
        ///     copies lie together, in order, and neither a byte behind the input is read nor one behind the output written.
        /// </summary>
        /// <exception cref="AssertFailedException">A wrong byte, or an input that is refused or taken against the kernel's
        ///     contract.</exception>
        /// <exception cref="AssertInconclusiveException">The host has no AVX2, or is not Windows.</exception>
        /// <remarks>Input and output end at inaccessible pages, so a violation ends the test host. Every width and count has a
        ///     shuffle pattern of its own, made once and kept.</remarks>
        [TestMethod]
        public unsafe void ShortRunsFromOneVectorOn()
        {
            if (!FencedMemory.IsSupported || !System.Runtime.Intrinsics.X86.Avx2.IsSupported)
                Assert.Inconclusive("needs AVX2 and Windows' VirtualAlloc");
            using FencedMemory input = new(1), output = new(3);
            foreach (int width in new[] { 1, 2, 4, 8 })
                for (int count = 1; count <= 33; count++)
                    foreach (int bytes in Enumerable.Range(1, 80 / width).Select(n => n * width).Append(304).Append(320))
                    {
                        if (bytes * count > output.Bytes)
                            continue;
                        byte* src = input.Place(bytes, atEnd: true), dst = output.Place(bytes * count, atEnd: true);
                        for (int i = 0; i < bytes; i++)
                            src[i] = (byte)(i * 97 + i / 13 + 31);
                        new Span<byte>(dst, bytes * count).Fill(0xEE);
                        bool taken = NumSharp.Backends.Kernels.DirectILKernelGenerator.TryRepeatShortRuns(src, dst, bytes, width, count);
                        Assert.AreEqual(bytes >= 16 && count >= 3 && count * width < 32, taken, $"{bytes} bytes, {width} each, {count} times");
                        for (int i = 0; i < bytes * count; i++)
                        {
                            int expected = taken ? src[i / (width * count) * width + i % width] : 0xEE;
                            if (dst[i] != expected)
                                Assert.Fail($"{bytes} bytes, {width} each, {count} times: byte {i}");
                        }
                    }
        }

        [TestMethod]
        public void WholeAndPartialCacheLinesAtStreamingThreshold()
        {
            // One 16 MiB output per call. Read it immediately, including the last chunk.
            foreach (int extra in new[] { 0, 1 })
            {
                var words = new ulong[(1 << 20) + extra];
                for (int i = 0; i < words.Length; i++)
                    words[i] = unchecked((ulong)i * 0x9e3779b97f4a7c15UL);
                using var src = np.array(words);
                using var doubled = np.repeat(src, 2);
                Check(doubled, words, 1);
                if (extra == 0)
                {
                    using var pairs = src.reshape(-1, 2);
                    using var rows = np.repeat(pairs, 2, axis: 0);
                    Check(rows, words, 2);
                }
            }

            static void Check(NDArray output, ulong[] words, int width)
            {
                var result = output.ToArray<ulong>();
                Assert.AreEqual(2 * words.Length, result.Length);
                for (int i = 0; i < result.Length; i++)
                    if (result[i] != words[i / (2 * width) * width + i % width])
                        Assert.Fail($"Wrong chunk of width {width} at word {i}");
            }
        }

        [TestMethod]
        public void TrailingDimensionsFormOneChunk()
        {
            using var two = NDArray.Scalar(2L);
            // Include 3-, 6- and 32-byte slabs outside the small-chunk specialization.
            foreach (int width in new[] { 1, 2, 3, 4, 6, 8, 16, 32, 257 })
            {
                var data = Enumerable.Range(0, 3 * 19 * width + 5).Select(i => (byte)(i % 251)).ToArray();
                using var owner = np.array(data);
                using var offset = owner["5:"];
                using var x = offset.reshape(3, 19, width);
                using var result = x.repeat(two, axis: -2);
                CollectionAssert.AreEqual(new long[] { 3, 38, width }, result.shape);
                var actual = result.ToArray<byte>();
                for (int i = 0; i < actual.Length; i++)
                    Assert.AreEqual(data[5 + i / (2 * width) * width + i % width], actual[i]);
            }
        }

        [TestMethod]
        public void LogicalOrderOfTransposeReversalsAndBroadcasts()
        {
            var data = Enumerable.Range(0, 6 * 17).ToArray();
            using var owner = np.array(data);
            using var matrix = owner.reshape(6, 17);
            using var transposed = matrix.T;
            using var reversed = matrix["::-1,::-2"];
            using var row = matrix["5:6,:"];
            using var broadcast = np.broadcast_to(row, new Shape(4, 17));
            using var two = np.array(new sbyte[] { 2 });
            Check(transposed, 17, 6, (r, c) => c * 17 + r);
            Check(reversed, 6, 9, (r, c) => (5 - r) * 17 + 16 - 2 * c);
            Check(broadcast, 4, 17, (r, c) => 85 + c);
            CollectionAssert.AreEqual(data, owner.ToArray<int>());
            Assert.IsFalse(broadcast.Shape.IsWriteable);

            void Check(NDArray input, int rows, int columns, Func<int, int, int> value)
            {
                using var flat = np.repeat(input, two);
                using var outer = np.repeat(input, two, axis: 0);
                using var inner = np.repeat(input, two, axis: -1);
                CollectionAssert.AreEqual(new long[] { rows * columns * 2 }, flat.shape);
                CollectionAssert.AreEqual(new long[] { rows * 2, columns }, outer.shape);
                CollectionAssert.AreEqual(new long[] { rows, columns * 2 }, inner.shape);
                var expected = Enumerable.Range(0, rows * columns * 2)
                    .Select(i => value(i / (columns * 2), i / 2 % columns)).ToArray();
                CollectionAssert.AreEqual(expected, flat.ToArray<int>());
                CollectionAssert.AreEqual(expected, inner.ToArray<int>());
                CollectionAssert.AreEqual(Enumerable.Range(0, expected.Length)
                    .Select(i => value(i / columns / 2, i % columns)).ToArray(), outer.ToArray<int>());
                flat.SetAtIndex(-1, 0);
                Assert.AreEqual(value(0, 0), flat.GetAtIndex<int>(1));
            }
        }

        [TestMethod]
        public void FixedAndVariableTextKeepTheirDescriptorAndOwnTheirData()
        {
            foreach (string dtype in new[] { "S1", "S3", "S16", "U1", "U3", "U4", "T" })
            {
                string[] text = ["Hi", "a rather long non-inline string", dtype[0] == 'S' ? "abc" : "λ😀", ""];
                string[] values = Enumerable.Range(0, 35).Select(i => text[i % text.Length]).ToArray();
                var descriptor = dtype == "T" ? np.dtypes.StringDType() : np.dtype(dtype);
                NDArray output;
                using (var source = np.array(values, descriptor))
                    output = np.repeat(source, 2);
                using (output)
                {
                    Assert.AreEqual(descriptor, output.dtype);
                    Assert.AreEqual(70L, output.size);
                    Assert.IsTrue(output.flags.owndata && output.Shape.IsWriteable);
                    var expected = values.SelectMany(v => new[] { v, v }).ToArray();
                    if (dtype == "T")
                    {
                        for (int i = 0; i < expected.Length; i++)
                            Assert.AreEqual(expected[i], (string)output.item(i));
                    }
                    else
                    {
                        using var packed = np.array(expected, descriptor);
                        CollectionAssert.AreEqual(packed.tobytes(), output.tobytes());
                    }
                }
            }
        }

        [TestMethod]
        public void ScalarEmptyAndVariableCountsKeepNumPyShapes()
        {
            using var scalar = NDArray.Scalar(4);
            using var pair = np.repeat(scalar, 2, axis: -1);
            CollectionAssert.AreEqual(new[] { 4, 4 }, pair.ToArray<int>());
            using var empty = np.empty(new Shape(2, 0, 3), NPTypeCode.Int32);
            using var result = np.repeat(empty, 2, axis: -1);
            CollectionAssert.AreEqual(new long[] { 2, 0, 6 }, result.shape);
            using var src = np.arange(6);
            using var a = src.reshape(2, 3);
            using var counts = np.array(new[] { 2, 0, 1 });
            using var varied = np.repeat(a, counts, 1);
            CollectionAssert.AreEqual(new[] { 0, 0, 2, 3, 3, 5 }, varied.ToArray<int>());
        }
    }
}
