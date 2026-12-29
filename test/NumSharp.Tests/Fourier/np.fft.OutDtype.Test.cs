using System;
using System.Numerics;

namespace NumSharp.Tests.Fourier
{
    /// <summary>
    ///     out= dtype flexibility (NumPy ufunc same_kind casting FROM the loop output dtype).
    ///     Out accepts a same-kind cast from the actual loop dtype. The normalization and source dtype
    ///     select the loop, which may be wider than the default output. Verified against NumPy 2.5.4.
    ///     (NumSharp raises TypeError, the class of NumPy's UFuncTypeError, with its text — identical to
    ///     DefaultEngine.UfuncOut.ValidateOutCast for clip/negative/etc.)
    /// </summary>
    [TestClass]
    public class NpFftOutDtypeTest : TestClass
    {
        [TestMethod]
        [DataRow(null, "000000916CE7004000000000000000004091DFA2F049A9BF9FC1F58F759AF63FEC06D2153A3AE8BF9E246E3EFAAAD4BF")]
        [DataRow("ortho", "000000C0213DEE3F000000000000000000000040779E96BF000000009137E43F000000C070ABD5BF000000E0647CC2BF")]
        public void Rfft_WiderOutReceivesTheSelectedLoopPrecision(string norm, string expected)
        {
            using NDArray input = np.array(new float[] { .1f, .2f, -.11f, .8f, 1.123f });
            using NDArray owner = np.zeros(6, DType.Complex);
            using NDArray output = owner["5:0:-2"];
            Assert.AreSame(output, np.fft.rfft(input, norm: norm, @out: output));
            CollectionAssert.AreEqual(Convert.FromHexString(expected), output.tobytes());
            Assert.AreEqual(Complex.Zero, owner.GetAtIndex<Complex>(0));
            Assert.AreEqual(Complex.Zero, owner.GetAtIndex<Complex>(4));
        }

        [TestMethod]
        [DataRow("forward", "000000A09999B93F000000225C8FFA3F00000093999905C0000000D2A370F53F")]
        [DataRow("ortho", "000000009A99A93F000000205C8FEA3F000000809999F5BF000000E0A370E53F")]
        public void Irfft_WiderOutReceivesTheSelectedLoopPrecision(string norm, string expected)
        {
            using NDArray input = np.array(new[] { new Complex64(.1f, .2f), new Complex64(.7f, -.08f), new Complex64(-1.4f, 1.25f) });
            using NDArray output = np.zeros(4, DType.Double);
            Assert.AreSame(output, np.fft.irfft(input, n: 4, norm: norm, @out: output));
            CollectionAssert.AreEqual(Convert.FromHexString(expected), output.tobytes());
        }

        [TestMethod]
        public void Fft_OverlappingLanesAreReadBeforeTheyAreOverwritten()
        {
            using NDArray source = np.array(new Complex64[,]
            {
                { new(0, 0), new(1, 0), new(2, 0) },
                { new(3, 0), new(4, 0), new(5, 0) },
            });
            using NDArray output = source["::-1, :"];
            Assert.AreSame(output, np.fft.fft(source, @out: output));
            CollectionAssert.AreEqual(
                Convert.FromHexString("00004040000000000000C0BFD7B35D3F0000C0BFD7B35DBF00004041000000000000C0BFD7B35D3F0000C0BFD7B35DBF"),
                output.tobytes());
        }

        [TestMethod]
        public void Irfft_ComplexOut_AcceptsRealIntoComplexImagZero()
        {
            var a = np.arange(4).astype(np.float64);
            var half = np.fft.rfft(a);                 // complex half-spectrum
            var o = new NDArray(np.complex128, new Shape(4));
            var r = np.fft.irfft(half, n: 4, @out: o);
            ReferenceEquals(r, o).Should().BeTrue();    // returns the out instance
            for (int i = 0; i < 4; i++)
            {
                o.GetAtIndex<Complex>(i).Real.Should().BeApproximately(i, 1e-9);   // reconstructs [0,1,2,3]
                o.GetAtIndex<Complex>(i).Imaginary.Should().Be(0.0);              // imag exactly 0
            }
        }

        [TestMethod]
        public void Irfft_Float32Out_AcceptsNarrowed()
        {
            var a = np.arange(4).astype(np.float64);
            var half = np.fft.rfft(a);
            var o = new NDArray(np.float32, new Shape(4));
            var r = np.fft.irfft(half, n: 4, @out: o);
            ReferenceEquals(r, o).Should().BeTrue();
            o.dtype.Should().Be(typeof(float));
            for (int i = 0; i < 4; i++)
                o.GetAtIndex<float>(i).Should().BeApproximately(i, 1e-5f);
        }

        // --- fft/rfft (loop complex128) still ACCEPT a complex out (regression guard) ---
        [TestMethod]
        public void Fft_ComplexOut_Accepts()
        {
            var a = np.arange(4).astype(np.float64);
            var o = new NDArray(np.complex128, new Shape(4));
            var r = np.fft.fft(a, @out: o);
            ReferenceEquals(r, o).Should().BeTrue();
            o.GetAtIndex<Complex>(0).Real.Should().BeApproximately(6.0, 1e-9);
        }

        // --- incompatible dtypes raise NumPy's verbatim ufunc-cast message ---
        [TestMethod]
        public void Fft_Float64Out_RaisesUfuncCast()
            => new Action(() => np.fft.fft(np.arange(4).astype(np.float64), @out: new NDArray(np.float64, new Shape(4))))
                .Should().Throw<TypeError>()
                .WithMessage("Cannot cast ufunc 'fft' output from dtype('complex128') to dtype('float64') with casting rule 'same_kind'");

        [TestMethod]
        public void Rfft_Float64Out_RaisesUfuncCast_NamesEvenLoop()
            => new Action(() => np.fft.rfft(np.arange(4).astype(np.float64), @out: new NDArray(np.float64, new Shape(3))))
                .Should().Throw<TypeError>()
                .WithMessage("Cannot cast ufunc 'rfft_n_even' output*to dtype('float64')*same_kind*");

        [TestMethod]
        public void Irfft_Int64Out_RaisesUfuncCast()
        {
            var half = np.fft.rfft(np.arange(4).astype(np.float64));
            new Action(() => np.fft.irfft(half, n: 4, @out: new NDArray(np.int64, new Shape(4))))
                .Should().Throw<TypeError>()
                .WithMessage("Cannot cast ufunc 'irfft' output from dtype('float64') to dtype('int64') with casting rule 'same_kind'");
        }
    }
}
