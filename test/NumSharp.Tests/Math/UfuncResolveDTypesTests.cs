using System;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public sealed class UfuncResolveDTypesTests
    {
        [TestMethod]
        public void NumericResolutionMatchesExecutionAndKeepsMixedIntegerComparisonPrecise()
        {
            (DType l, DType r, DType output) = np.ufunc.add.resolve_dtypes((np.dtype("i2"), np.dtype("u2"), null));
            Assert.AreEqual((np.dtype("i4"), np.dtype("i4"), np.dtype("i4")), (l, r, output));

            using NDArray left = np.array(new short[] { 2, 4 });
            using NDArray right = np.array(new ushort[] { 1, 3 });
            using NDArray result = np.add(left, right);
            Assert.AreEqual(output, result.dtype);

            Assert.AreEqual((DType.Int64, DType.UInt64, DType.Boolean),
                np.ufunc.equal.resolve_dtypes((DType.Int16, DType.UInt64, null)));
            Assert.AreEqual((DType.Single, DType.Single, DType.Single),
                np.ufunc.hypot.resolve_dtypes((DType.Int16, DType.UInt16, null)));
            Assert.AreEqual((DType.Double, DType.Double, DType.Double),
                np.ufunc.true_divide.resolve_dtypes((DType.Int16, DType.UInt16, null)));
        }

        [TestMethod]
        public void SignatureSelectsALoopBeforeValidatingCasts()
        {
            const string signature = "ff->f";
            Assert.AreEqual((DType.Single, DType.Single, DType.Single),
                np.ufunc.add.resolve_dtypes((DType.Int16, DType.Double, null), signature: signature));
            UFuncInputCastingError input = Assert.ThrowsExactly<UFuncInputCastingError>(
                () => np.ufunc.add.resolve_dtypes((DType.Int16, DType.Double, null), signature: signature, casting: "safe"));
            Assert.AreEqual(1, input.in_i);
            Assert.AreEqual("Cannot cast ufunc 'add' input 1 from dtype('float64') to dtype('float32') with casting rule 'safe'", input.Message);
            UFuncOutputCastingError output = Assert.ThrowsExactly<UFuncOutputCastingError>(
                () => np.ufunc.divmod.resolve_dtypes((DType.Single, DType.Single, null, DType.Int32)));
            Assert.AreEqual(3, output.out_i);
            Assert.AreEqual("Cannot cast ufunc 'divmod' output 3 from dtype('float32') to dtype('int32') with casting rule 'same_kind'", output.Message);
            Assert.ThrowsExactly<ValueError>(() => np.ufunc.add.resolve_dtypes((DType.Int16, DType.Double, null), signature: "f->f"));
        }

        [TestMethod]
        public void WeakScalarsAndReductionDescriptorsUseDifferentPromotionRules()
        {
            Assert.AreEqual((DType.Single, DType.Single, DType.Single),
                np.ufunc.multiply.resolve_dtypes((NDScalarType.PyInt, DType.Single, null), casting: "no"));
            Assert.AreEqual((DType.Int64, DType.Int64, DType.Int64),
                np.ufunc.multiply.resolve_dtypes((null, DType.Int16, null), reduction: true));
            Assert.AreEqual((DType.Int16, DType.Int16, DType.Int16),
                np.ufunc.multiply.resolve_dtypes((DType.Int16, DType.Int16, null), reduction: true));
            Assert.AreEqual((DType.Boolean, DType.Boolean, DType.Boolean),
                np.ufunc.logical_or.resolve_dtypes((null, DType.Int16, null), casting: "no", reduction: true));
            Assert.ThrowsExactly<ValueError>(() =>
                np.ufunc.divmod.resolve_dtypes((null, DType.Int16, null, null), reduction: true));
        }

        [TestMethod]
        public void TemporalAndFixedWidthLoopsKeepTheirDescriptors()
        {
            DType days = np.dtype("M8[D]");
            DType hours = np.dtype("m8[h]");
            DType dateHours = np.dtype("M8[h]");
            Assert.AreEqual((dateHours, hours, dateHours), np.ufunc.add.resolve_dtypes((days, hours, null)));

            DType dayDelta = np.dtype("m8[D]");
            Assert.AreEqual((hours, hours, DType.Int64, hours), np.ufunc.divmod.resolve_dtypes((dayDelta, hours, null, null)));
            DType u2 = np.dtype("U2"), u4 = np.dtype("U4"), u6 = np.dtype("U6");
            Assert.AreEqual((u2, u4, u6), np.ufunc.add.resolve_dtypes((u2, u4, u2)));
            Assert.AreEqual((u2, DType.Int64, u6), np.ufunc.multiply.resolve_dtypes((u2, DType.Int16, u6)));
            Assert.ThrowsExactly<TypeError>(() => np.ufunc.multiply.resolve_dtypes((u2, DType.Int16, null)));
        }

        [TestMethod]
        public void FloatPowerUsesTheResolvedComplexLoop()
        {
            Complex64 sample = new Complex64(1, 1);
            Assert.AreEqual((DType.Complex, DType.Complex, DType.Complex),
                np.ufunc.float_power.resolve_dtypes((DType.Complex64, DType.Single, null)));
            using NDArray values = np.array(new[] { sample });
            using NDArray exponent = np.array(new[] { 2f });
            using NDArray result = np.float_power(values, exponent);
            Assert.AreEqual(DType.Complex, result.dtype);
            System.Numerics.Complex actual = result.GetAtIndex<System.Numerics.Complex>(0);
            Assert.AreEqual(0.0, actual.Real, 1e-15);
            Assert.AreEqual(2.0, actual.Imaginary, 1e-15);
        }

        [TestMethod]
        public void ExactAliasesAndSequentialAliasesUseDifferentResolution()
        {
            DType cLong = np.dtype("l");
            DType cInt = np.dtype("i");
            DType firstMatching = cLong.itemsize == cInt.itemsize ? cInt : cLong;
            Assert.AreSame(firstMatching.Meta, np.ufunc.power.resolve_dtypes((DType.SByte, cLong, null)).Output.Meta);
            Assert.AreSame(cLong.Meta, np.ufunc.power.resolve_dtypes((cLong, cLong, null)).Output.Meta);
            DType longDouble = np.dtype("g");
            Assert.AreSame(DType.Double.Meta, np.ufunc.hypot.resolve_dtypes((DType.SByte, longDouble, null)).Output.Meta);
            Assert.AreSame(longDouble.Meta, np.ufunc.hypot.resolve_dtypes((longDouble, longDouble, null)).Output.Meta);
        }

        [TestMethod]
        public void PartialSignaturesHonorSafeUnspecifiedInputs()
        {
            (object, object, object, object) quotient = (null, null, np.dtypes.Int16DType, null);
            Assert.AreEqual((DType.Int16, DType.Int16, DType.Int16, DType.Int16),
                np.ufunc.divmod.resolve_dtypes((DType.SByte, DType.SByte, null, null), signature: quotient));

            (object, object, object) rightHalf = (null, np.dtypes.Float16DType, null);
            Assert.AreEqual((DType.Half, DType.Half, DType.Half),
                np.ufunc.add.resolve_dtypes((NDScalarType.PyFloat, DType.Single, null), signature: rightHalf));
            Assert.AreEqual((DType.Half, DType.Half, DType.Boolean),
                np.ufunc.logical_and.resolve_dtypes((NDScalarType.PyFloat, DType.Single, null), signature: rightHalf));

            (object, object, object) rightByte = (null, np.dtypes.Int8DType, null);
            Assert.ThrowsExactly<TypeError>(() =>
                np.ufunc.add.resolve_dtypes((NDScalarType.PyInt, NDScalarType.PyInt, null), signature: rightByte));
            Assert.ThrowsExactly<ValueError>(() =>
                np.ufunc.add.resolve_dtypes((DType.SByte, DType.SByte, null), signature: "xx->x"));
        }

        [TestMethod]
        public void TextReductionValidatesTheAccumulatorDescriptor()
        {
            DType text = np.dtype("U2");
            Assert.ThrowsExactly<UFuncNoLoopError>(() =>
                np.ufunc.equal.resolve_dtypes((text, DType.Boolean, null), casting: "unsafe", reduction: true));
            Assert.AreEqual((text, DType.Int64, text),
                np.ufunc.multiply.resolve_dtypes((text, np.dtype("m8[h]"), null), casting: "unsafe", reduction: true));
        }

        [TestMethod]
        public void TextWithAnExplicitNumericInputReportsSignatureSearchFailure()
        {
            DType text = np.dtype("U2");
            (object, object, object) signature = (null, np.dtypes.Float32DType, null);
            TypeError error = Assert.ThrowsExactly<TypeError>(() =>
                np.ufunc.add.resolve_dtypes((text, DType.Int16, null), signature: signature));
            Assert.AreEqual("No loop matching the specified signature and casting was found for ufunc add", error.Message);
        }
    }
}
