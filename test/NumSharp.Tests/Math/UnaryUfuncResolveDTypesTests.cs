using System.Text;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public sealed class UnaryUfuncResolveDTypesTests
    {
        [TestMethod]
        public void IntegerAndBooleanPromotionMatchUnaryExecution()
        {
            Assert.AreEqual((DType.Single, DType.Single), np.ufunc.sqrt.resolve_dtypes((DType.Int16, null)));
            Assert.AreEqual((DType.Half, DType.Half), np.ufunc.rint.resolve_dtypes((DType.SByte, null)));
            Assert.AreEqual((DType.SByte, DType.SByte), np.ufunc.square.resolve_dtypes((DType.Boolean, null)));
            Assert.AreEqual((DType.SByte, DType.SByte), np.ufunc.reciprocal.resolve_dtypes((DType.Boolean, null)));
            Assert.AreEqual((DType.Int16, DType.Int16), np.ufunc.floor.resolve_dtypes((DType.Int16, null)));
            using NDArray values = np.array(new short[] { 1, 4 });
            using NDArray result = np.sqrt(values);
            Assert.AreSame(np.ufunc.sqrt.resolve_dtypes((values.dtype, null)).Output.Meta, result.dtype.Meta);
        }

        [TestMethod]
        public void TemporalAndStringDescriptorsSurviveTheirExactLoops()
        {
            DType timedelta = np.dtype("m8[2D]");
            DType date = np.dtype("M8[ms]");
            DType text = np.dtypes.StringDType();
            Assert.AreEqual((timedelta, timedelta), np.ufunc.negative.resolve_dtypes((timedelta, null)));
            Assert.AreEqual((timedelta, DType.Double), np.ufunc.sign.resolve_dtypes((timedelta, null)));
            Assert.AreEqual((date, DType.Boolean), np.ufunc.isfinite.resolve_dtypes((date, null)));
            Assert.AreEqual((text, DType.Boolean), np.ufunc.isnan.resolve_dtypes((text, null)));
            Assert.ThrowsExactly<UFuncNoLoopError>(() => np.ufunc.isinf.resolve_dtypes((text, null)));
        }

        [TestMethod]
        public void WeakOperandsUseTheSelectedDTypeUnderNoCasting()
        {
            Assert.AreEqual((DType.Double, DType.Double), np.ufunc.sqrt.resolve_dtypes((NDScalarType.PyInt, null), casting: "no"));
            Assert.AreEqual((DType.Complex64, DType.Single),
                np.ufunc.absolute.resolve_dtypes((NDScalarType.PyComplex, null), Encoding.UTF8.GetBytes("F->f"), casting: "no"));
            (object, object) signature = (null, np.dtypes.Float32DType);
            Assert.AreEqual((DType.Single, DType.Single), np.ufunc.sqrt.resolve_dtypes((DType.Double, null), signature));
            UFuncInputCastingError input = Assert.ThrowsExactly<UFuncInputCastingError>(
                () => np.ufunc.sqrt.resolve_dtypes((DType.Double, null), signature, casting: "safe"));
            Assert.AreEqual(0, input.in_i);
            Assert.AreEqual("Cannot cast ufunc 'sqrt' input from dtype('float64') to dtype('float32') with casting rule 'safe'", input.Message);
        }

        [TestMethod]
        public void TwoOutputSignaturesUseIndependentOutputConstraints()
        {
            (object, object, object) partial = (null, np.dtypes.Float32DType, null);
            (object, object, object) combined = (null, np.dtypes.Float32DType, np.dtypes.Float32DType);
            Assert.ThrowsExactly<TypeError>(() => np.ufunc.modf.resolve_dtypes((DType.Double, null, null), partial));
            Assert.AreEqual((DType.Single, DType.Single, DType.Single),
                np.ufunc.modf.resolve_dtypes((DType.Double, null, null), combined));

            DType exponent = np.dtype("i");
            (DType input, DType mantissa, DType resolvedExponent) = np.ufunc.frexp.resolve_dtypes((DType.Int16, null, null), "f->fi");
            Assert.AreEqual(DType.Single, input);
            Assert.AreEqual(DType.Single, mantissa);
            Assert.AreSame(exponent.Meta, resolvedExponent.Meta);
            using NDArray values = np.array(new short[] { 2, 4 });
            (NDArray m, NDArray e) = np.frexp(values);
            using (m)
            using (e)
            {
                Assert.AreSame(mantissa.Meta, m.dtype.Meta);
                Assert.AreSame(exponent.Meta, e.dtype.Meta);
            }
        }

        [TestMethod]
        public void OutputErrorsNameTheCorrectOperandAndReductionsAreRejected()
        {
            UFuncOutputCastingError output = Assert.ThrowsExactly<UFuncOutputCastingError>(
                () => np.ufunc.modf.resolve_dtypes((DType.Single, null, DType.Int16)));
            Assert.AreEqual(2, output.out_i);
            Assert.AreEqual("Cannot cast ufunc 'modf' output 2 from dtype('float32') to dtype('int16') with casting rule 'same_kind'", output.Message);
            Assert.AreEqual("ufunc is not compatible with reduction operations.",
                Assert.ThrowsExactly<ValueError>(() => np.ufunc.frexp.resolve_dtypes((null, null, null), reduction: true)).Message);
        }
    }
}
