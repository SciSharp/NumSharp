using System;

namespace NumSharp.Tests
{
    /// <summary>
    ///     Open bugs surfaced by the WS-GAPS fuzz-completeness pass (closing false-premise
    ///     exclusions and dead wiring in the differential-fuzz corpus — see
    ///     docs/stale-docs/COMPLETENESS_PLAN.md). Each is a NumPy-parity gap found while widening a
    ///     corpus tier; the offending (op, dtype/param) cell is CARVED OUT of the green corpus
    ///     (carve comment at the generator site points here) and reproduced under [OpenBugs].
    ///     NumPy 2.4.2 is the source of truth (probed 2026-07-07). Remove the generator carve
    ///     and the test together when fixed.
    /// </summary>
    [TestClass]
    public class OpenBugsFuzzGapsTests : TestClass
    {
        // NOTE: two former round_ bugs (bool -> float16 dtype at decimals==0, and the Complex
        // decimals!=0 no-op) were FIXED by the Default.Round PyArray_Round port; their positive
        // parity tests now live in Math/np.round.Test.cs, and gen_oracle's rounding tier gates them.

        // ============================================================================
        //  BUG: np.dot on two 1-D Char vectors throws instead of the uint16-modular
        //  inner product.
        //
        //  Char is bit-identical to uint16; the NumPy proxy says dot(uint16, uint16)
        //  -> 0-D uint16 (modular). NumSharp's vector-dot path reduces through
        //  DefaultEngine.sum_elementwise_il with an EXPLICIT Char result typecode,
        //  and that switch has no Char arm:
        //      NotSupportedException: Sum not supported for type Char
        //  np.matmul on the same 1-D Char vectors works (different path), as do all
        //  2-D+ Char matmul/dot/outer cases and flat np.sum(char) (which accumulates
        //  to UInt64 via GetAccumulatingType, hitting an existing arm).
        //  Carved from the char matmul weave (gen_oracle.char_tier "matmul").
        // ============================================================================
        [TestMethod, OpenBugs]
        public void Dot_Char_1D_Throws()
        {
            var a = np.array(new char[] { (char)1, (char)2, (char)3, (char)4 });
            var b = np.array(new char[] { (char)5, (char)6, (char)7, (char)8 });
            NDArray r = null;
            Action act = () => r = np.dot(a, b);
            act.Should().NotThrow("NumPy dot(uint16, uint16) is the modular uint16 inner product; " +
                                  "Char is bit-identical to uint16");
            r.typecode.Should().Be(NPTypeCode.Char);
            ((int)(char)r.GetValue(0)).Should().Be(70, "1*5 + 2*6 + 3*7 + 4*8 = 70");
        }

        // ============================================================================
        //  BUG: complex128 np.tanh with a large real part (|re| >= 22) is up to 4 ULP off
        //  NumPy in the tiny imaginary part.
        //
        //  NDComplexMath.Tanh takes msun's branch (sign(x), 4 sin(y) cos(y) exp(-|x|)^2);
        //  NumPy 2.5.4 on win-amd64 calls the UCRT ctanh, which rounds that part differently
        //  (no simple formula reproduces it: msun's matches 654 of 2,000 random inputs,
        //  2 sin(2y) exp(-2|x|) 767). The complex-unary excuse holds 3 ULP; the long-run
        //  tier (gen_oracle.py long_runs, 2026-12-17) found 4. Carved there by
        //  _long_carved_complex_tanh, exactly (only cases past 3 ULP). No SIMD path.
        // ============================================================================
        /// <summary>
        ///     tanh(48.57310867836978 + 35.456182486107004i) is NumPy's (1, 1.2581259270600893e-42) bit for bit; NumSharp's
        ///     imaginary part is 4 ULP above it.
        /// </summary>
        [TestMethod, OpenBugs]
        public void ComplexTanh_LargeRealPart_ImaginaryUlps()
        {
            var z = new System.Numerics.Complex(BitConverter.UInt64BitsToDouble(0x4048495BA00B5374),
                                                BitConverter.UInt64BitsToDouble(0x4041BA64300D6B35));
            var r = (System.Numerics.Complex)np.tanh(np.array(new[] { z }))[0];
            BitConverter.DoubleToUInt64Bits(r.Real).Should().Be(0x3FF0000000000000UL, "NumPy's real part is 1");
            BitConverter.DoubleToUInt64Bits(r.Imaginary).Should().Be(0x373C0EA11A34B597UL,
                "NumPy 2.5.4 (win-amd64, UCRT ctanh) gives 1.2581259270600893e-42");
        }

        // ============================================================================
        //  BUG (documented class F5, grown): complex128 np.power with a non-integer
        //  exponent at large magnitudes is hundreds of ULP off NumPy.
        //
        //  NumPy computes it through the host cpow (UCRT), NumSharp through Complex.Pow
        //  (exp(w log z)); the error grows with |w log z|. binary_divmod_power excuses up to
        //  512 element-magnitude ULP at its moderate operands; the long-run tier's |base| ~ 100
        //  and exponents ~ +-100 reach 519. Carved there by _long_carved_complex_power (the
        //  whole non-integer-exponent class, as power_fast leaves it out). No SIMD path.
        // ============================================================================
        /// <summary>
        ///     (131.56882311001797 - 21.0669894659609i) ** (34.707105924507204 + 286.94196203342227i) is NumPy's
        ///     (-3.2521176507964327e+93 - 8.467060001142263e+92i) bit for bit.
        /// </summary>
        [TestMethod, OpenBugs]
        public void ComplexPower_LargeMagnitude_NonIntegerExponent()
        {
            var a = new System.Numerics.Complex(BitConverter.UInt64BitsToDouble(0x40607233CC85D78F),
                                                BitConverter.UInt64BitsToDouble(0xC035112638BD7A84));
            var w = new System.Numerics.Complex(BitConverter.UInt64BitsToDouble(0x40415A82726A487C),
                                                BitConverter.UInt64BitsToDouble(0x4071EF1246C7F9F5));
            var r = (System.Numerics.Complex)np.power(np.array(new[] { a }), np.array(new[] { w }))[0];
            BitConverter.DoubleToUInt64Bits(r.Real).Should().Be(0xD358F1FAD46147DEUL,
                "NumPy 2.5.4 (win-amd64, UCRT cpow) gives -3.2521176507964327e+93");
            BitConverter.DoubleToUInt64Bits(r.Imaginary).Should().Be(0xD339FA7E85B19072UL,
                "NumPy 2.5.4 gives -8.467060001142263e+92");
        }
    }
}
