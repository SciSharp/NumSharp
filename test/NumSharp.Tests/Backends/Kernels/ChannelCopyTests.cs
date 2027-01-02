using System;
using System.Linq;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Backends.Kernels
{
    /// <summary>
    ///     Copies between planes and pixels (<see cref="ChannelCopy"/>) against copies element by element: every width, two to four channels,
    ///     every length around the kernel's step, and arrays with further axes, gaps and reversed ones.
    /// </summary>
    [TestClass]
    public class ChannelCopyTests
    {
        /// <summary>A dtype of each width the kernel serves, and one it declines.</summary>
        private static readonly NPTypeCode[] Types = { NPTypeCode.Byte, NPTypeCode.Boolean, NPTypeCode.Int16, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Int64, NPTypeCode.Complex };

        /// <summary>Leaves the hook as other tests of this thread expect it, also after a failure.</summary>
        [TestCleanup]
        public void ResetHook() => ChannelCopy.Disabled = false;

        /// <summary>Matrices of two to five channels and 1 to 100 pixels, both ways, dense and as parts of larger ones.</summary>
        [TestMethod]
        public void Matrices_BothWays()
        {
            int before = ChannelCopy.Runs;
            foreach (NPTypeCode type in Types)
                for (int channels = 2; channels <= 5; channels++)
                    for (int pixels = 1; pixels <= 100; pixels += pixels < 40 ? 1 : 7)
                    {
                        string what = $"{channels} channels of {pixels} {type}";
                        NDArray planes = Numbers(type, channels, pixels), points = Numbers(type, pixels, channels);
                        Same(planes.T, what + ", joined");
                        Same(points.T, what + ", parted");
                        Same(Numbers(type, channels + 2, pixels + 3)[$"1:{channels + 1}, 2:{pixels + 2}"].T, what + ", joined from a part");
                        Same(Numbers(type, channels, pixels)["::-1"].T, what + ", joined, the last plane first");
                    }

            if (System.Runtime.Intrinsics.X86.Avx2.IsSupported)
                (ChannelCopy.Runs - before).Should().BeGreaterThan(1000, "nothing else shows that the kernel ran");
        }

        /// <summary>Batches of images: planes to pixels and back, also with a copy into a view with gaps.</summary>
        [TestMethod]
        public void Batches_BothWays()
        {
            foreach (NPTypeCode type in Types)
                for (int channels = 1; channels <= 4; channels++)
                {
                    NDArray planes = Numbers(type, 3, channels, 5, 17), images = Numbers(type, 3, 5, 17, channels);
                    Same(np.transpose(planes, new[] { 0, 2, 3, 1 }), $"{channels} channels of {type}, to pixels");
                    Same(np.transpose(images, new[] { 0, 3, 1, 2 }), $"{channels} channels of {type}, to planes");
                    Same(np.transpose(images, new[] { 3, 0, 1, 2 }), $"{channels} channels of {type}, all of a channel together");
                    Same(np.transpose(planes, new[] { 2, 3, 0, 1 })["::2"], $"{channels} channels of {type}, every second row, the images inside");

                    // The first channels of pixels that have one more, and the first pixels of rows that are longer.
                    Same(np.transpose(Numbers(type, 3, 5, 17, channels + 1)[$"..., :{channels}"], new[] { 0, 3, 1, 2 }), $"{channels} channels of {type}, of pixels with one more");
                    Same(np.transpose(Numbers(type, 3, channels, 5, 60)["..., :50"], new[] { 0, 2, 3, 1 }), $"{channels} channels of {type}, of longer rows");

                    // Into a part of a larger array: nothing beside the part may change.
                    foreach (NDArray from in new[] { np.transpose(planes, new[] { 0, 2, 3, 1 }), np.transpose(images, new[] { 0, 3, 1, 2 }) })
                        foreach (string part in new[] { ":, ::2", "..., :-1", "..., 1:" })
                        {
                            NDArray[] into = new NDArray[2];
                            for (int k = 0; k < 2; k++)
                            {
                                ChannelCopy.Disabled = k == 1;
                                into[k] = Numbers(type, from.shape[0], part == ":, ::2" ? 2 * from.shape[1] : from.shape[1], from.shape[2], part == ":, ::2" ? from.shape[3] : from.shape[3] + 1).copy('C');
                                into[k][part] = from;
                            }

                            ChannelCopy.Disabled = false;
                            into[0].tobytes().Should().Equal(into[1].tobytes(), $"{channels} channels of {type} into [{part}]");
                        }
                }
        }

        /// <summary>Numbers that differ from their neighbours in every byte that counts.</summary>
        /// <param name="type">The dtype.</param>
        /// <param name="shape">The shape.</param>
        /// <returns>A C-ordered array.</returns>
        private static NDArray Numbers(NPTypeCode type, params long[] shape)
        {
            var numbers = np.random.default_rng(shape.Length).integers(0, type == NPTypeCode.Boolean ? 2 : 200, new Shape(shape), np.int64);
            return (type is NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Int64 ? numbers * 1234567L : numbers).astype(type);
        }

        /// <summary>Compares a C-ordered copy of a view with the elements read one by one through its strides.</summary>
        /// <param name="view">The view.</param>
        /// <param name="what">What is copied, for the failure's text.</param>
        private static unsafe void Same(NDArray view, string what)
        {
            NDArray copy = view.copy('C');
            Shape shape = view.Shape;
            int size = view.dtypesize;
            byte* from = (byte*)view.Address + shape.offset * size, to = (byte*)copy.Address + copy.Shape.offset * size;
            long[] at = new long[view.ndim];
            for (long k = 0; k < view.size; k++)
            {
                long place = 0, rest = k;
                for (int d = view.ndim - 1; d >= 0; d--)
                {
                    at[d] = rest % shape.dimensions[d];
                    rest /= shape.dimensions[d];
                    place += at[d] * shape.strides[d];
                }

                if (!new ReadOnlySpan<byte>(from + place * size, size).SequenceEqual(new ReadOnlySpan<byte>(to + k * size, size)))
                    Assert.Fail($"{what}: element ({string.Join(", ", at)}) is another one");
            }

            GC.KeepAlive(view);
            GC.KeepAlive(copy);
        }
    }
}
