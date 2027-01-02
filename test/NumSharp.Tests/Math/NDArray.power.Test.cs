namespace NumSharp.Tests.Math
{
    [TestClass]
    public class PowerTest
    {
        [TestMethod]
        public void PowerWithSingleValue()
        {
            // np.arange returns int64 by default (NumPy 2.x)
            var nd = np.arange(3);

            var nd1 = np.power(nd, 2).MakeGeneric<long>();

            Assert.IsTrue((long)nd1[0] == 0);
            Assert.IsTrue((long)nd1[1] == 1);
            Assert.IsTrue((long)nd1[2] == 4);
        }

        [TestMethod]
        public void InPlacePowerWithNarrowOutputKeepsUnwrittenCells()
        {
            using NDArray target = np.array(new sbyte[] { 2, 3, 4, 5 });
            using NDArray exponents = np.array(new short[] { 3, -1, 2, 3 });

            Assert.ThrowsException<ValueError>(() => target.__ipow__(exponents));

            CollectionAssert.AreEqual(new sbyte[] { 8, 3, 4, 5 }, target.ToArray<sbyte>());
        }

        [TestMethod]
        public void PowerErrorDoesNotNarrowUnwrittenOutput()
        {
            using NDArray target = np.array(new double[] { 2.5, 3.5, 4.5 });
            using NDArray bases = np.array(new int[] { 2, 3, 4 });
            using NDArray exponents = np.array(new int[] { 3, -1, 2 });

            Assert.ThrowsException<ValueError>(() => np.power(bases, exponents, @out: target));

            CollectionAssert.AreEqual(new double[] { 8, 3.5, 4.5 }, target.ToArray<double>());
        }
    }
}
