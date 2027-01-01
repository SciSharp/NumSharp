using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Interop;
using Python.Runtime;

namespace NumSharp.Tests.Interop
{
    [TestClass]
    public sealed class CtypesLibLiveTests : InteropTestBase
    {
        [TestMethod]
        public void RealCtypesAndNumSharpExchangeNativeBuffersWithoutCopying()
        {
            using (Gil())
            {
                Scope.Exec("""
                    import ctypes as c
                    native = ((c.c_int16 * 2) * 2)((1, 2), (3, 4))
                    native_address = c.addressof(native)
                    """);
                using (PyObject address = Scope.Get("native_address"))
                using (NDArray view = np.ctypeslib.as_array((nint)address.As<long>(), np.int16, new Shape(2, 2)))
                {
                    CollectionAssert.AreEqual(new short[] { 1, 2, 3, 4 }, view.ToArray<short>());
                    view.SetAtIndex((short)59, 3);
                    Scope.Exec("assert native[1][1] == 59");
                }

                using NDArray array = np.array(new short[] { 2, 4, 6, 8 });
                using NDArray matrix = array.reshape(2, 2);
                using NDArrayCtypes lease = np.ctypeslib.as_ctypes(matrix);
                using PyInt leasedAddress = new((long)lease.data);
                Scope.Set("leased_address", leasedAddress);
                Scope.Exec("ctypes_view = ((c.c_int16 * 2) * 2).from_address(leased_address)\nctypes_view[1][0] = 71");
                Assert.AreEqual((short)71, array.GetAtIndex<short>(2));
                array.Dispose();
                matrix.Dispose();
                Scope.Exec("assert list(ctypes_view[1]) == [71, 8]\ndel ctypes_view");
            }
        }
    }
}
