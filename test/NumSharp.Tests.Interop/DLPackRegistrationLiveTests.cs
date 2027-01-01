using System;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Interop;
using Python.Runtime;

namespace NumSharp.Tests.Interop
{
    [TestClass]
    public sealed class DLPackRegistrationLiveTests : InteropTestBase
    {
        [TestMethod]
        public void ExchangesRegisteredFixedBytesWithNumPyInBothDirections()
        {
            DType dtype = np.dtype("S7");
            np.dtypes.register_dlpack_dtype((246, 56), dtype);
            using NDArray array = np.array(new[] { "first", "second", "last" }, dtype);
            using NDArray reversed = array["::-1"];
            using (Gil())
            {
                Scope.Exec("""
                    import ctypes as c
                    dt = np.dtype('S7')
                    np.dtypes.register_dlpack_dtype((246, 56), dt)
                    new_capsule = c.PYFUNCTYPE(c.py_object, c.c_void_p, c.c_char_p, c.c_void_p)(('PyCapsule_New', c.pythonapi))
                    get_pointer = c.PYFUNCTYPE(c.c_void_p, c.py_object, c.c_char_p)(('PyCapsule_GetPointer', c.pythonapi))
                    set_name = c.PYFUNCTYPE(c.c_int, c.py_object, c.c_char_p)(('PyCapsule_SetName', c.pythonapi))
                    valid = c.PYFUNCTYPE(c.c_int, c.py_object, c.c_char_p)(('PyCapsule_IsValid', c.pythonapi))
                    name = b'dltensor_versioned'
                    used = b'used_dltensor_versioned'
                    class Producer:
                        def __dlpack__(self, **kwargs):
                            return received
                        def __dlpack_device__(self):
                            return (1, 0)
                    """);

                using DLPackCapsule exported = reversed.__dlpack__(max_version: (1, 0));
                nint pointer = exported.Detach();
                try
                {
                    using PyInt pointerValue = new((long)pointer);
                    Scope.Set("pointer_value", pointerValue);
                    Scope.Exec("received = new_capsule(pointer_value, name, None)");
                    try
                    {
                        Scope.Exec("borrowed = np.from_dlpack(Producer(), copy=False)");
                    }
                    finally
                    {
                        // NumPy renames a consumed capsule and puts its deleter on the new array's base.
                        using PyObject claimed = Scope.Eval("valid(received, used)");
                        if (claimed.As<int>() != 0)
                            pointer = 0;
                    }
                    Scope.Exec("assert borrowed.dtype is dt and borrowed.strides == (-7,) and borrowed.flags.writeable\n" +
                        "borrowed[1] = b'middle'");
                    CollectionAssert.AreEqual("middle"u8.ToArray(), (byte[])array.item(1));
                    array.Dispose();
                    reversed.Dispose();
                    Scope.Exec("assert borrowed.tolist() == [b'last', b'middle', b'first']\ndel borrowed, received");
                }
                finally
                {
                    if (pointer != 0)
                        DLPackCapsule.TakeOwnership(pointer, versioned: true).Dispose();
                }

                Scope.Exec("""
                    source = np.array([b'a', b'b', b'c'], dtype=dt)[::-1]
                    sent = source.__dlpack__(max_version=(1, 0))
                    exported_pointer = get_pointer(sent, name)
                    assert set_name(sent, used) == 0
                    del sent
                    """);
                using PyObject external = Scope.Get("exported_pointer");
                using DLPackCapsule incoming = DLPackCapsule.TakeOwnership((nint)external.As<long>(), versioned: true);
                using NDArray imported = np.from_dlpack(incoming);
                Assert.AreSame(dtype, imported.dtype);
                Assert.IsTrue(imported.flags.writeable);
                CollectionAssert.AreEqual(new long[] { -7 }, imported.strides);
                CollectionAssert.AreEqual("c"u8.ToArray(), (byte[])imported.item(0));
                Scope.Exec("source[1] = b'updated'\ndel source");
                CollectionAssert.AreEqual("updated"u8.ToArray(), (byte[])imported.item(1));
                CollectionAssert.AreEqual("a"u8.ToArray(), (byte[])imported.item(2));
            }
        }
    }
}
