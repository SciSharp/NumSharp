using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Text;
using NumSharp.Backends;
using NumSharp.Interop;

namespace NumSharp.Tests.Creation
{
    [TestClass]
    public class Complex64DTypeTests
    {
        [TestMethod]
        public void NpComplex64_IsAClassWithAnEightByteDescriptor()
        {
            np.complex64.ToString().Should().Be("<class 'numpy.complex64'>");
            DType dtype = np.dtype(np.complex64);
            Assert.AreSame(DType.Complex64, dtype);
            Assert.AreSame(dtype, (DType)np.complex64);
            Assert.AreEqual("<c8", dtype.str);
            Assert.AreEqual(8, dtype.itemsize);
            Assert.AreEqual(4, dtype.alignment);
        }

        [TestMethod]
        public void NpCsingle_IsComplex64()
        {
            Assert.AreSame(np.csingle, np.complex64);
            Assert.AreSame(DType.Complex64, np.dtype(np.csingle));
        }

        [TestMethod]
        public void NpComplex128_Direct_Access_Works() =>
            np.complex128.Should().Be(typeof(Complex));

        [TestMethod]
        public void NpCdouble_Direct_Access_Works() =>
            // NumPy: np.cdouble is alias for complex128.
            np.cdouble.Should().Be(typeof(Complex));

        [TestMethod]
        public void NpClongdouble_Direct_Access_Works() =>
            // NumPy: np.clongdouble is long-double complex; NumSharp collapses to complex128.
            np.clongdouble.Should().Be(typeof(Complex));

        [TestMethod]
        public void NpComplex_Direct_Access_Works() =>
            np.complex_.Should().Be(typeof(Complex));

        [TestMethod]
        public void Dtype_String_complex_Works_ReturnsComplex128()
        {
            // NumPy: np.dtype("complex") returns complex128 (NumPy 2.x default complex).
            np.dtype("complex").typecode.Should().Be(NPTypeCode.Complex);
            np.dtype("complex").itemsize.Should().Be(16);
        }

        [TestMethod]
        [DataRow("complex64")]
        [DataRow("c8")]
        [DataRow("F")]
        [DataRow("csingle")]
        public void DtypeSpellingsResolveToComplex64(string spelling)
        {
            Assert.AreSame(DType.Complex64, np.dtype(spelling));
        }

        [TestMethod]
        public void ComponentViewsKeepStridesAndPinnedOwnerAfterDispose()
        {
            using NDScope scope = NDScope.Open();
            NDArray owner = np.array(new[] { new Complex64(1f, -3f), new Complex64(3f, -0f), new Complex64(5f, float.PositiveInfinity) });
            NDArray reversed = owner["::-2"];
            NDArray real = reversed.real;
            NDArray imaginary = reversed.imag;
            Assert.AreEqual(NPTypeCode.Single, real.typecode);
            CollectionAssert.AreEqual(new long[] { -16 }, real.strides);
            real.SetAtIndex(9f, 0);
            Assert.AreEqual(new Complex64(9f, float.PositiveInfinity), owner.GetAtIndex<Complex64>(2));
            reversed.Dispose();
            owner.Dispose();
            Assert.AreEqual(float.PositiveInfinity, imaginary.GetSingle(0));
            Assert.AreEqual(-3f, imaginary.GetSingle(1));
            Assert.AreEqual(9f, real.GetSingle(0));
        }

        [TestMethod]
        public void NpyAndDlpackKeepBothBinary32Components()
        {
            Complex64[] values = { new Complex64(1f, -3f), new Complex64(3f, -0f), new Complex64(float.PositiveInfinity, float.NegativeInfinity) };
            using NDArray owner = np.array(values);
            using MemoryStream file = new MemoryStream();
            np.save(file, owner);
            file.Position = 0;
            using NDArray loaded = (NDArray)np.load(file);
            Assert.AreSame(DType.Complex64, loaded.dtype);
            CollectionAssert.AreEqual(owner.tobytes(), loaded.tobytes());
            using DLPackCapsule capsule = owner.__dlpack__();
            using NDArray shared = np.from_dlpack(capsule, copy: false);
            Assert.AreSame(DType.Complex64, shared.dtype);
            Assert.IsTrue(np.shares_memory(owner, shared));
            CollectionAssert.AreEqual(values, shared.ToArray<Complex64>());
        }

        [TestMethod]
        public void TypeErasedClrArraysRoundTripThroughTheComplex64Lane()
        {
            System.Array cells = new Complex64[,] { { new Complex64(1, -2), new Complex64(3, 4) } };
            using NDArray rectangular = cells;
            Assert.AreSame(DType.Complex64, rectangular.dtype);
            Complex64[,] output = (Complex64[,])(System.Array)rectangular;
            Assert.AreEqual(new Complex64(1, -2), output[0, 0]);
            Assert.AreEqual(new Complex64(3, 4), output[0, 1]);
            System.Array rows = new[] { new[] { new Complex64(5, 6) }, new[] { new Complex64(7, -8) } };
            using NDArray jagged = rows;
            Assert.AreSame(DType.Complex64, jagged.dtype);
            Assert.AreEqual(new Complex64(7, -8), jagged.GetAtIndex<Complex64>(1));
        }

        [TestMethod]
        public void ObjectCoercionKeepsTheComplex64Lane()
        {
            Complex64 value = new(3, 4);
            using NDArray scalar = np.asanyarray((object)value);
            using NDArray boxedList = np.asanyarray(new object[] { value, true });
            using NDArray typedList = np.asanyarray((object)new List<Complex64> { value });
            using NDArray memory = np.asanyarray((object)new System.Memory<Complex64>(new[] { value }));
            using NDArray cast = np.array((System.Array)new[] { 6.25f }, DType.Complex64);
            using NDArray real = np.array((System.Array)new[] { value }, DType.Single);

            Assert.AreEqual(0, scalar.ndim);
            Assert.AreEqual(value, scalar.GetAtIndex<Complex64>(0));
            CollectionAssert.AreEqual(new[] { value, new Complex64(1, 0) }, boxedList.ToArray<Complex64>());
            Assert.AreEqual(value, typedList.GetAtIndex<Complex64>(0));
            Assert.AreEqual(value, memory.GetAtIndex<Complex64>(0));
            Assert.AreEqual(new Complex64(6.25f, 0f), cast.GetAtIndex<Complex64>(0));
            Assert.AreEqual(3f, real.GetAtIndex<float>(0));
        }

        [TestMethod]
        public void NativeNpyMapsComplex64AndFlushesComponentWrites()
        {
            string path = Path.Combine(Path.GetTempPath(), $"numsharp-c64-{System.Guid.NewGuid():N}.npy");
            try
            {
                using NDArray input = np.array(new[] { new Complex64(1f, 2f), new Complex64(3f, 4f) });
                np.save(path, input);
                using (NDMemmap mapped = (NDMemmap)np.load(path, mmap_mode: "r+"))
                {
                    using NDArray imaginary = mapped.imag;
                    imaginary.SetAtIndex(-4f, 1);
                    mapped.flush();
                }
                using NDArray loaded = (NDArray)np.load(path);
                Assert.AreEqual(new Complex64(3f, -4f), loaded.GetAtIndex<Complex64>(1));
            }
            finally
            {
                File.Delete(path);
            }
        }

        [TestMethod]
        public void CastsResolveUsingBothNumericPrecisions()
        {
            using NDArray input = np.array(new[] { 3.25d, -5d, 2147483647d });
            using NDArray halfWidth = input.astype(DType.Complex64);
            using NDArray fullWidth = halfWidth.astype(DType.Complex);
            Assert.AreEqual(24L, halfWidth.nbytes);
            CollectionAssert.AreEqual(new[] { new Complex64(3.25f, 0f), new Complex64(-5f, 0f), new Complex64(2147483648f, 0f) },
                halfWidth.ToArray<Complex64>());
            Assert.AreEqual(new Complex(2147483648d, 0d), fullWidth.GetAtIndex<Complex>(2));
            Assert.AreSame(DType.Complex64, np.promote_types(DType.Int16, DType.Complex64));
            Assert.AreSame(DType.Complex, np.promote_types(DType.Int32, DType.Complex64));
            Assert.AreSame(DType.Complex64, np.result_type(DType.Single, new Complex(1, 2)));
            Assert.AreSame(DType.Complex64, np.result_type(new Complex64(3, 4), DType.Int16));
            Assert.AreEqual(NPTypeCode.Complex64, np.common_type_code(NPTypeCode.Complex64, NPTypeCode.Single));
            Assert.AreEqual(NPTypeCode.Complex, np.common_type_code(NPTypeCode.Complex64, NPTypeCode.SByte));
        }

        [TestMethod]
        public void ZeroDimensionalArrayRejectsRealScalarCasts()
        {
            using NDArray scalar = NDArray.Scalar(new Complex64(3, 4));
            Assert.ThrowsExactly<TypeError>(() => _ = (int)scalar).Message.Should()
                .Be("int() argument must be a string, a bytes-like object or a real number, not 'complex'");
            Assert.ThrowsExactly<TypeError>(() => _ = (float)scalar).Message.Should()
                .Be("float() argument must be a string or a real number, not 'complex'");
            Assert.AreEqual(new Complex(3, 4), (Complex)scalar);
            Assert.IsTrue((bool)scalar);
        }

        [TestMethod]
        [DataRow("S")]
        [DataRow("U")]
        [DataRow("T")]
        public void TextCastsUseFloat32Formatting(string dtype)
        {
            using NDArray values = np.array(new[]
            {
                new Complex64(.1f, .2f), new Complex64(-0f, -0f),
                new Complex64(0f, float.NaN), new Complex64(1e6f, .1f),
            });
            using NDArray text = values.astype(np.dtype(dtype));
            string[] expected = { "(0.1+0.2j)", "(-0-0j)", "nanj", "(1e+06+0.1j)" };
            for (int i = 0; i < expected.Length; i++)
            {
                object value = text.GetAtIndex(i);
                Assert.AreEqual(expected[i], value is byte[] bytes ? Encoding.ASCII.GetString(bytes) : (string)value);
            }
        }

        [TestMethod]
        [DataRow("S")]
        [DataRow("U")]
        [DataRow("T")]
        public void TextCreationFormatsTypedAndBoxedComplex64(string dtype)
        {
            Complex64 scalar = new(.1f, .2f);
            using NDArray typed = np.array((System.Array)new[] { scalar }, np.dtype(dtype));
            using NDArray boxed = np.array((System.Array)new object[] { scalar }, np.dtype(dtype));
            object typedValue = typed.GetAtIndex(0);
            object boxedValue = boxed.GetAtIndex(0);
            Assert.AreEqual("(0.1+0.2j)", typedValue is byte[] typedBytes ? Encoding.ASCII.GetString(typedBytes) : (string)typedValue);
            Assert.AreEqual("(0.1+0.2j)", boxedValue is byte[] boxedBytes ? Encoding.ASCII.GetString(boxedBytes) : (string)boxedValue);
            if (dtype != "T")
            {
                DType expected = np.dtype(dtype + "64");
                Assert.AreEqual(expected, typed.dtype);
                Assert.AreEqual(expected, boxed.dtype);
            }
        }

        [TestMethod]
        public void Dtype_String_complex128_Works()
        {
            np.dtype("complex128").typecode.Should().Be(NPTypeCode.Complex);
        }

        [TestMethod]
        public void Dtype_String_D_Works()
        {
            np.dtype("D").typecode.Should().Be(NPTypeCode.Complex);
        }

        [TestMethod]
        public void Dtype_String_c16_Works()
        {
            np.dtype("c16").typecode.Should().Be(NPTypeCode.Complex);
        }

        [TestMethod]
        public void Dtype_String_complex_Works()
        {
            np.dtype("complex").typecode.Should().Be(NPTypeCode.Complex);
        }

        [TestMethod]
        public void Dtype_String_G_LongDoubleComplex_CollapsesToComplex128()
        {
            // 'G' is long-double complex in NumPy, which NumSharp collapses to Complex (128-bit).
            // NOT the same as complex64 — users explicitly asking for extended precision get the
            // best available (complex128), not 'complex64' (which is a narrower type).
            np.dtype("G").typecode.Should().Be(NPTypeCode.Complex);
        }
    }
}
