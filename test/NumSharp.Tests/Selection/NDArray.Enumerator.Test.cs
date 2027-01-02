using System;
using System.Linq;
using NumSharp.Tests.Utilities;

namespace NumSharp.Tests.Selection
{
    [TestClass]
    public class EnumeratorTest
    {
        [TestMethod]
        public void Enumerate_1D_YieldsScalars()
        {
            // 1D arrays iterate over scalar elements
            var nd = np.arange(5);
            var values = nd.Cast<long>().ToList();
            values.Should().BeEquivalentTo(new long[] { 0, 1, 2, 3, 4 });
        }

        [TestMethod]
        public void Enumerate_2D_YieldsRows()
        {
            // 2D arrays iterate over rows (1D slices)
            var nd = np.arange(6).reshape(2, 3);
            var rows = nd.Cast<NDArray>().ToList();

            rows.Count.Should().Be(2);
            rows[0].Should().BeOfValues(0, 1, 2);
            rows[1].Should().BeOfValues(3, 4, 5);
        }

        [TestMethod]
        public void Enumerate_3D_Yields2DSlices()
        {
            // 3D arrays iterate over 2D slices
            var nd = np.arange(12).reshape(2, 3, 2);
            var slices = nd.Cast<NDArray>().ToList();

            slices.Count.Should().Be(2);
            slices[0].ndim.Should().Be(2);
            slices[0].shape.Should().BeEquivalentTo(new long[] { 3, 2 });
        }

        [TestMethod]
        public void Enumerate_EmptySecondAxis_YieldsEmptyRows()
        {
            using NDArray array = np.zeros(new Shape(3, 0), np.float32);

            AssertEmptyRows(array, 3, true, 0);
        }

        [TestMethod]
        public void Enumerate_ReverseStridedEmptyView_YieldsSlices()
        {
            using NDArray source = np.zeros(new Shape(5, 3, 2), np.int16, order: 'F');
            using NDArray view = source["::-2, :0, :"];

            AssertEmptyRows(view, 3, true, 0, 2);
        }

        [TestMethod]
        public void Enumerate_BroadcastEmptyView_PreservesReadOnlyFlag()
        {
            using NDArray source = np.zeros(new Shape(1, 0), np.int32);
            using NDArray view = np.broadcast_to(source, new Shape(3, 0));

            AssertEmptyRows(view, 3, false, 0);
        }

        [TestMethod]
        public void Enumerate_EmptyLeadingAxis_YieldsNothing()
        {
            using NDArray vector = np.zeros(new Shape(0), np.int32);
            using NDArray matrix = np.zeros(new Shape(0, 3), np.int32);

            vector.GetEnumerator().MoveNext().Should().BeFalse();
            matrix.GetEnumerator().MoveNext().Should().BeFalse();
        }

        [TestMethod]
        public void Enumerate_ZeroDimensionalArray_Throws()
        {
            using NDArray array = np.array(5);
            Action iterate = () => array.GetEnumerator();

            iterate.Should().Throw<TypeError>().WithMessage("iteration over a 0-d array");
        }

        private static void AssertEmptyRows(NDArray array, int count, bool writeable, params long[] shape)
        {
            int actual = 0;
            foreach (NDArray row in array)
            {
                using (row)
                {
                    row.shape.Should().Equal(shape);
                    row.dtype.Should().Be(array.dtype);
                    row.size.Should().Be(0);
                    row.flags.owndata.Should().BeFalse();
                    row.flags.writeable.Should().Be(writeable);
                }
                actual++;
            }
            actual.Should().Be(count);
        }

        [TestMethod]
        public void Flat_IteratesAllElements()
        {
            // .flat always iterates over all elements as scalars
            var nd = np.arange(12).reshape(2, 3, 2);
            var elements = nd.flat.Cast<long>().ToList();

            elements.Count.Should().Be(12);
            elements.Should().BeEquivalentTo(Enumerable.Range(0, 12).Select(i => (long)i));
        }
    }
}
