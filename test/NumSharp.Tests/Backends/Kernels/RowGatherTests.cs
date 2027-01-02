using System;
using System.Linq;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.Backends.Kernels
{
    /// <summary><c>np.take</c> of the same places from many rows (<see cref="RowGather"/>) against the kernel for every shape, whose rules it has to
    ///     have: the three modes, negative indices and the error.</summary>
    [TestClass]
    public class RowGatherTests
    {
        /// <summary>A dtype of each width.</summary>
        private static readonly NPTypeCode[] Types = { NPTypeCode.Byte, NPTypeCode.Boolean, NPTypeCode.Int16, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Int64, NPTypeCode.Double, NPTypeCode.Complex, NPTypeCode.Decimal };

        /// <summary>Leaves the hook as other tests of this thread expect it, also after a failure.</summary>
        [TestCleanup]
        public void ResetHook() => RowGather.Disabled = false;

        /// <summary>Matrices and stacks of them, along the last axis, with int64 and int32 indices far outside the rows in the modes that allow them.</summary>
        [TestMethod]
        public void TheSamePlaces_OfEveryRow()
        {
            int before = RowGather.Runs;
            foreach (NPTypeCode type in Types)
                foreach (long[] shape in new[] { new long[] { 4, 1 }, new long[] { 7, 5 }, new long[] { 40, 33 }, new long[] { 3, 6, 10 }, new long[] { 2, 3, 4, 9 } })
                    foreach (int count in new[] { 1, 2, 3, 4, 5, 9, 70 })
                        foreach (string mode in new[] { "raise", "wrap", "clip" })
                            foreach (bool is32 in new[] { false, true })
                            {
                                int length = (int)shape[^1], reach = mode == "raise" ? length : 5 * length;
                                var draw = new System.Random(count + length);
                                NDArray a = np.random.default_rng(count).integers(0, 100, new Shape(shape), np.int64).astype(type);
                                NDArray places = np.array(Enumerable.Range(0, count).Select(_ => (long)draw.Next(-reach, reach)).ToArray());
                                if (is32)
                                    places = places.astype(np.int32);
                                NDArray[] results = new NDArray[2];
                                for (int k = 0; k < 2; k++)
                                {
                                    RowGather.Disabled = k == 1;
                                    results[k] = np.take(a, places, -1, mode: mode);
                                }

                                RowGather.Disabled = false;
                                results[0].tobytes().Should().Equal(results[1].tobytes(), $"{count} places of ({string.Join(", ", shape)}) {type}, {mode}, int32 {is32}");
                            }

            (RowGather.Runs - before).Should().BeGreaterThan(1000, "nothing else shows that these loops ran");
        }

        /// <summary>As many indices as find room on the stack, one fewer, one more and many more, whose places lie in an array: the elements, and the error
        ///     when the last index is outside.</summary>
        [TestMethod]
        public void AsManyIndices_AsTheStackHasRoomFor()
        {
            NDArray a = np.arange(40 * 1000).reshape(40, 1000).astype(np.float32);
            foreach (int count in new[] { RowGather.OnStack - 1, RowGather.OnStack, RowGather.OnStack + 1, 3 * RowGather.OnStack })
            {
                long[] places = Enumerable.Range(0, count).Select(j => (long)(j * 7919 % 1000)).ToArray();
                int before = RowGather.Runs;
                np.take(a, np.array(places), 1).ToArray<float>().Should().Equal(Enumerable.Range(0, 40).SelectMany(r => places.Select(c => (float)(1000 * r + c))));
                (RowGather.Runs - before).Should().Be(1, $"{count} indices are for these loops");
                places[^1] = 1000;
                new Action(() => np.take(a, np.array(places), 1)).Should().Throw<IndexError>().WithMessage("index 1000 is out of bounds for axis 1 with size 1000");
            }
        }

        /// <summary>An index outside a row: NumPy's error with the index and the axis, and a view, an <c>out=</c> and an F-ordered array.</summary>
        [TestMethod]
        public void ErrorsAndLayouts()
        {
            NDArray a = np.arange(60).reshape(10, 6).astype(np.float32);
            new Action(() => np.take(a, np.array(new long[] { 0, 5, 6 }), 1)).Should().Throw<IndexError>().WithMessage("index 6 is out of bounds for axis 1 with size 6");
            new Action(() => np.take(a, np.array(new long[] { 0, -7 }), 1)).Should().Throw<IndexError>().WithMessage("index -7 is out of bounds for axis 1 with size 6");
            NDArray places = np.array(new long[] { 5, 0, -1, 2 });
            float[] expected = Enumerable.Range(0, 10).SelectMany(r => new[] { 5, 0, 5, 2 }.Select(c => (float)(6 * r + c))).ToArray();
            np.take(a, places, 1).ToArray<float>().Should().Equal(expected);
            np.take(a.copy('F'), places, 1).ToArray<float>().Should().Equal(expected);
            np.take(np.arange(200).reshape(10, 20).astype(np.float32)[":, 3:9"], places, 1).ToArray<float>().Should().Equal(Enumerable.Range(0, 10).SelectMany(r => new[] { 5, 0, 5, 2 }.Select(c => (float)(20 * r + 3 + c))));
            NDArray into = np.zeros(new Shape(10, 4), np.float32);
            np.take(a, places, 1, @out: into);
            into.ToArray<float>().Should().Equal(expected);
        }
    }
}
