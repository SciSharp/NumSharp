using System;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Interop.PythonNet;
using Python.Runtime;

namespace NumSharp.Tests.Interop
{
    [TestClass]
    public sealed class ArrayStructExchangeTests : InteropTestBase
    {
        [TestMethod]
        public void UnicodeRejectsCapsuleAndUsesTheRegularNumpyBridge()
        {
            using NDArray unicode = np.array(new[] { "ab", "cd" }, np.dtype("U2"));
            using (Gil())
            {
                NotSupportedException error = Assert.ThrowsException<NotSupportedException>(() => unicode.ToNumpyArrayStruct());
                StringAssert.Contains(error.Message, "character count");
                using PyObject array = unicode.ToNumpy();
                Scope.Set("unicode_array", array);
                Scope.Exec("assert unicode_array.dtype.str == '<U2' and unicode_array.tolist() == ['ab', 'cd']");
            }
        }

        [TestMethod]
        public void CapsuleTransfersAReversedViewAndKeepsItAlive()
        {
            using NDArray source = np.array(new[] { 12, 34, 56 });
            using NDArray reverse = source["::-1"];
            using (Gil())
            {
                using (PyObject capsule = reverse.ToNumpyArrayStruct())
                    Scope.Set("capsule", capsule);
                Scope.Exec("""
                    class Source: pass
                    source = Source()
                    source.__array_struct__ = capsule
                    array = np.asarray(source)
                    del source, capsule
                    assert array.strides == (-4,)
                    array[1] = 120
                    """);
                Assert.AreEqual(120, source.GetAtIndex<int>(1));
                source.Dispose();
                reverse.Dispose();
                Scope.Exec("assert array.tolist() == [56, 120, 12]");
            }
        }

        [TestMethod]
        public void ReadOnlyAndByteStridedCapsuleTransfersTheActualLayout()
        {
            DType dtype = np.dtype([new DTypeField("tag", DType.Byte), new DTypeField("value", DType.Int32)]);
            using NDArray records = np.zeros(3, dtype);
            using NDArray field = records["value"];
            using NDArray values = np.array(new[] { 1, 5, 8 });
            np.copyto(field, values);
            field.flags.writeable = false;
            using (Gil())
            {
                using (PyObject capsule = field.ToNumpyArrayStruct())
                    Scope.Set("capsule", capsule);
                Scope.Exec("""
                    class Source: pass
                    wrapped = Source()
                    wrapped.__array_struct__ = capsule
                    array = np.asarray(wrapped)
                    assert array.tolist() == [1, 5, 8]
                    assert array.strides == (5,)
                    assert not array.flags.aligned
                    assert not array.flags.writeable
                    try:
                        array.setflags(write=True)
                    except ValueError:
                        pass
                    else:
                        raise AssertionError('writeable flag unexpectedly changed')
                    """);
            }
        }

        [TestMethod]
        public void StructuredCapsuleCarriesPaddingTitlesAndSubarrayDimensions()
        {
            DType dtype = np.dtype([new DTypeField("id", np.dtype(">i2"), 1, "identifier"),
                new DTypeField("vector", np.dtype(DType.Single, [3]), 4)], itemsize: 18);
            using NDArray records = np.zeros(2, dtype);
            using (Gil())
            {
                using (PyObject capsule = records.ToNumpyArrayStruct())
                    Scope.Set("capsule", capsule);
                Scope.Exec("""
                    import ctypes as c
                    class Layout(c.Structure):
                        _fields_ = [('two', c.c_int), ('nd', c.c_int), ('kind', c.c_char),
                                    ('itemsize', c.c_int), ('flags', c.c_int),
                                    ('shape', c.POINTER(c.c_ssize_t)), ('strides', c.POINTER(c.c_ssize_t)),
                                    ('data', c.c_void_p), ('descr', c.py_object)]
                    get_pointer = c.pythonapi.PyCapsule_GetPointer
                    get_pointer.argtypes = (c.py_object, c.c_char_p)
                    get_pointer.restype = c.c_void_p
                    layout = Layout.from_address(get_pointer(capsule, None))
                    assert (layout.two, layout.nd, layout.kind, layout.itemsize) == (2, 1, b'V', 18)
                    assert layout.shape[0] == 2 and layout.strides[0] == 18
                    assert layout.descr == [('', '|V1'), (('identifier', 'id'), '>i2'), ('', '|V1'),
                                            ('vector', '<f4', (3,)), ('', '|V2')]
                    """);
            }
        }
    }
}
