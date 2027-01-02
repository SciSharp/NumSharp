using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;

namespace NumSharp.Tests.DTypes
{
    /// <summary>
    ///     NumPy's type characters: the <see cref="NPY_TYPECHAR"/> mirror of NumPy 2.5.4's header, the two mappings
    ///     <see cref="NPTypeCodeExtensions.ToTypeCode(NPY_TYPECHAR)"/> / <see cref="NPTypeCodeExtensions.ToTYPECHAR"/> and the
    ///     single-character dtype strings of <c>np.dtype</c>. Every expectation is NumPy 2.5.4's, probed on Windows (C long is
    ///     32-bit) and Linux (64-bit): <c>np.dtype(c)</c> for every printable ASCII and control character and
    ///     <c>np.dtype(t).char</c> for every builtin dtype (NumPy 2.4.2 answers the same everywhere but <c>'a'</c>, its
    ///     deprecated alias of <c>'S'</c>). The full header comparison of the enum is
    ///     <see cref="DTypeOracleTests.CEnums_MirrorNumPysHeader"/>.
    /// </summary>
    [TestClass]
    public class NpyTypeCharTests
    {
        /// <summary>Whether C <c>long</c> is 32-bit on this host (Windows, or any 32-bit process), the switch NumPy's 'l'/'L' follow.</summary>
        private static readonly bool CLongIs32 = RuntimeInformation.IsOSPlatform(OSPlatform.Windows) || IntPtr.Size != 8;

        /// <summary>
        ///     The characters NumPy 2.5.4 resolves to a dtype NumSharp stores, with that storage code on this host: the string
        ///     classes ('S' / 'c' bytes, 'U' str, 'T' StringDType) share the String lane. Every other printable ASCII
        ///     character is refused: NumPy does not know it ("data type 'x' not understood"), or NumSharp has no such dtype
        ///     (such as 'O' for object arrays).
        /// </summary>
        private static Dictionary<char, NPTypeCode> NumPyStorageCodes() => new()
        {
            ['?'] = NPTypeCode.Boolean,
            ['b'] = NPTypeCode.SByte,
            ['B'] = NPTypeCode.Byte,
            ['h'] = NPTypeCode.Int16,
            ['H'] = NPTypeCode.UInt16,
            ['i'] = NPTypeCode.Int32,
            ['I'] = NPTypeCode.UInt32,
            ['l'] = CLongIs32 ? NPTypeCode.Int32 : NPTypeCode.Int64,
            ['L'] = CLongIs32 ? NPTypeCode.UInt32 : NPTypeCode.UInt64,
            ['q'] = NPTypeCode.Int64,
            ['Q'] = NPTypeCode.UInt64,
            ['n'] = IntPtr.Size == 8 ? NPTypeCode.Int64 : NPTypeCode.Int32,
            ['N'] = IntPtr.Size == 8 ? NPTypeCode.UInt64 : NPTypeCode.UInt32,
            ['p'] = IntPtr.Size == 8 ? NPTypeCode.Int64 : NPTypeCode.Int32,
            ['P'] = IntPtr.Size == 8 ? NPTypeCode.UInt64 : NPTypeCode.UInt32,
            ['e'] = NPTypeCode.Half,
            ['f'] = NPTypeCode.Single,
            ['d'] = NPTypeCode.Double,
            ['g'] = NPTypeCode.Double,
            ['F'] = NPTypeCode.Complex64,
            ['D'] = NPTypeCode.Complex,
            ['G'] = NPTypeCode.Complex,
            ['S'] = NPTypeCode.String,
            // 'a' is gone: NumPy 2.5 removed the deprecated alias of 'S' (TypeError: data type 'a' not understood).
            ['c'] = NPTypeCode.String,
            ['U'] = NPTypeCode.String,
            ['T'] = NPTypeCode.String,
            ['M'] = NPTypeCode.DateTime64,
            ['m'] = NPTypeCode.TimeDelta64,
            ['V'] = NPTypeCode.Void,
        };

        /// <summary>
        ///     Every printable ASCII character maps to NumPy's dtype or is refused, with no third outcome: the old switch read
        ///     'D' as float64, 'F' as float32, Windows' 'l' as int64, 'S'/'U' as char, 'c' as complex, 'V' as Empty and the
        ///     kind letter 'u' as uint64, and threw for 'G', 'n' and 'N'.
        /// </summary>
        [TestMethod]
        public void ToTypeCode_EveryPrintableAsciiCharacter_IsNumPysDtype()
        {
            var expected = NumPyStorageCodes();
            var problems = new List<string>();
            for (char c = ' '; c <= '~'; c++)
            {
                NPTypeCode? got;
                try { got = ((NPY_TYPECHAR)c).ToTypeCode(); }
                // NumPy's TypeError (a character NumPy does not know), its SyntaxError (',' is a comma string whose
                // field is no Python literal) and NumSharp's NotSupportedException (a NumPy dtype NumSharp has no lane
                // for) are all refusals here; which one is pinned elsewhere.
                catch (Exception e) when (e is TypeError || e is SyntaxError || e is NotSupportedException) { got = null; }

                if (expected.TryGetValue(c, out var want))
                {
                    if (got != want)
                        problems.Add($"'{c}': expected {want}, got {(got?.ToString() ?? "a refusal")}");
                }
                else if (got != null)
                {
                    problems.Add($"'{c}': NumPy 2.5.4 gives no NumSharp dtype, got {got}");
                }
            }

            problems.Should().BeEmpty();
        }

        /// <summary>
        ///     <see cref="NPTypeCodeExtensions.ToTypeCode(NPY_TYPECHAR)"/> is the parser's answer, character for character:
        ///     the two can no longer disagree. Checked over the whole Latin-1 range, where most characters are refusals.
        /// </summary>
        [TestMethod]
        public void ToTypeCode_IsTheParsersAnswer_ForEveryLatin1Character()
        {
            for (int code = 0; code <= 0xFF; code++)
            {
                string parsed, mapped;
                try { parsed = np.dtype(((char)code).ToString()).GetTypeCode().ToString(); }
                catch (Exception e) { parsed = e.GetType().Name; }
                try { mapped = ((NPY_TYPECHAR)code).ToTypeCode().ToString(); }
                catch (Exception e) { mapped = e.GetType().Name; }
                mapped.Should().Be(parsed, $"character U+{code:X4}");
            }
        }

        /// <summary>
        ///     Being the parser's answer, a control character below '\x18' is a TYPE NUMBER, as in NumPy 2.4.2 and 2.5.4 (probed:
        ///     np.dtype('\x00') is bool, '\x0c' float64, '\x0f' complex128, '\x17' float16, '\x18' "not understood"), so a
        ///     value that is no type character can still resolve. The platform-free numbers only: '\x07' is C long.
        /// </summary>
        [TestMethod]
        public void ToTypeCode_ControlCharacterBelow0x18_IsATypeNumber()
        {
            ((NPY_TYPECHAR)0x00).ToTypeCode().Should().Be(NPTypeCode.Boolean);
            ((NPY_TYPECHAR)0x0C).ToTypeCode().Should().Be(NPTypeCode.Double);
            ((NPY_TYPECHAR)0x0F).ToTypeCode().Should().Be(NPTypeCode.Complex);
            ((NPY_TYPECHAR)0x17).ToTypeCode().Should().Be(NPTypeCode.Half);
            Action past = () => ((NPY_TYPECHAR)0x18).ToTypeCode();
            past.Should().Throw<TypeError>().WithMessage("*not understood*");
        }

        /// <summary>
        ///     A kind letter is not a type character: 'u' is refused as NumPy refuses it, and the complex kind letter shares
        ///     the value of NumPy's one-byte string type 'c', so it is the bytes class's S1 (the String lane), never complex.
        /// </summary>
        [TestMethod]
        public void ToTypeCode_KindLetters_AreNotTypeCharacters()
        {
            Action unsigned = () => NPY_TYPECHAR.NPY_UNSIGNEDLTR.ToTypeCode();
            unsigned.Should().Throw<TypeError>().WithMessage("*'u'*");

            NPY_TYPECHAR.NPY_COMPLEXLTR.ToTypeCode().Should().Be(NPTypeCode.String, "'c' is NumPy's one-byte string type S1, never complex");

            NPY_TYPECHAR.NPY_CDOUBLELTR.ToTypeCode().Should().Be(NPTypeCode.Complex);
            NPY_TYPECHAR.NPY_GENBOOLLTR.ToTypeCode().Should().Be(NPTypeCode.SByte, "the bool kind letter 'b' is the int8 type character");
        }

        /// <summary>A value that is no UTF-16 character is refused instead of wrapping onto an unrelated character in the (char) cast.</summary>
        [TestMethod]
        public void ToTypeCode_ValueOutsideTheCharRange_Throws()
        {
            Action above = () => ((NPY_TYPECHAR)('d' + 0x10000)).ToTypeCode();
            above.Should().Throw<ArgumentOutOfRangeException>();
            Action negative = () => ((NPY_TYPECHAR)(-1)).ToTypeCode();
            negative.Should().Throw<ArgumentOutOfRangeException>();
        }

        /// <summary>
        ///     Every storage code with a NumPy dtype maps to NumPy's character for it on this host, which is its descriptor's
        ///     character: complex128 is 'D' (the old mapping gave the complex KIND letter 'c', which is NumPy's S1), and the 32-
        ///     and 64-bit integers follow C long ('l'/'q' on Windows, 'i'/'l' on Linux; the old mapping was Linux's on every
        ///     host). The String lane holds three classes ('S', 'U' and StringDType's 'T'), so it names no one character and is
        ///     refused.
        /// </summary>
        [TestMethod]
        public void ToTYPECHAR_EveryNumPyDtype_IsNumPysCharacter()
        {
            var expected = new Dictionary<NPTypeCode, char>
            {
                [NPTypeCode.Boolean] = '?',
                [NPTypeCode.SByte] = 'b',
                [NPTypeCode.Byte] = 'B',
                [NPTypeCode.Int16] = 'h',
                [NPTypeCode.UInt16] = 'H',
                [NPTypeCode.Int32] = CLongIs32 ? 'l' : 'i',
                [NPTypeCode.UInt32] = CLongIs32 ? 'L' : 'I',
                [NPTypeCode.Int64] = CLongIs32 ? 'q' : 'l',
                [NPTypeCode.UInt64] = CLongIs32 ? 'Q' : 'L',
                [NPTypeCode.Half] = 'e',
                [NPTypeCode.Single] = 'f',
                [NPTypeCode.Double] = 'd',
                [NPTypeCode.Complex] = 'D',
            };
            foreach (var (code, ch) in expected)
            {
                ((char)code.ToTYPECHAR()).Should().Be(ch, code.ToString());
                ((char)code.ToTYPECHAR()).Should().Be(DType.From(code).@char, $"{code}: the descriptor's own character");
            }
            Action lane = () => NPTypeCode.String.ToTYPECHAR();
            lane.Should().Throw<NotSupportedException>("the String lane holds 'S', 'U' and 'T' alike");
        }

        /// <summary>
        ///     NumSharp's own dtypes have no NumPy character, so the mapping refuses them: it used to hand out decimal as 'q'
        ///     (C long long, so <c>find_common_type</c> searched from int64 for it) and char as 'c' (NumPy's S1). Empty is no
        ///     dtype at all.
        /// </summary>
        [TestMethod]
        public void ToTYPECHAR_NumSharpOnlyDtypes_AndEmpty_Refuse()
        {
            Action dec = () => NPTypeCode.Decimal.ToTYPECHAR();
            dec.Should().Throw<NotSupportedException>().WithMessage("*decimal dtype has no NumPy type character*");
            Action ch = () => NPTypeCode.Char.ToTYPECHAR();
            ch.Should().Throw<NotSupportedException>().WithMessage("*char dtype has no NumPy type character*");
            Action empty = () => NPTypeCode.Empty.ToTYPECHAR();
            empty.Should().Throw<ArgumentException>();
        }

        /// <summary>
        ///     Character and storage code round-trip for every NumPy dtype <c>np.dtype</c> can parse (the String lane is excluded:
        ///     it holds 'S', 'U' and 'T', so no one character names it). The old pair lost identity silently for NumSharp's own dtypes: decimal
        ///     came back as int64 (through 'q') and char as complex (through 'c'); they now refuse instead (see
        ///     <see cref="ToTYPECHAR_NumSharpOnlyDtypes_AndEmpty_Refuse"/>).
        /// </summary>
        [TestMethod]
        public void ToTypeCode_OfToTYPECHAR_RoundTrips()
        {
            var codes = new[]
            {
                NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32,
                NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double,
                NPTypeCode.Complex,
            };
            foreach (var code in codes)
                code.ToTYPECHAR().ToTypeCode().Should().Be(code);
        }

        /// <summary>
        ///     NumPy 2's 'n'/'N' (np.intp / np.uintp) parse to the int64/uint64 descriptor on a 64-bit host, whose character is
        ///     NumPy's for int64 there ('q' on Windows, 'l' on Linux): NumPy resolves them to the same descriptor.
        /// </summary>
        [TestMethod]
        public void Parser_n_N_AreIntpAndUintp()
        {
            np.dtype("n").Should().Be(np.intp);
            np.dtype("N").Should().Be(np.uintp);
            if (IntPtr.Size == 8)
            {
                np.dtype("n").@char.Should().Be(CLongIs32 ? 'q' : 'l');
                np.dtype("N").@char.Should().Be(CLongIs32 ? 'Q' : 'L');
            }
        }

        /// <summary>'T' is NumPy 2.x's StringDType character, which NumSharp parses to a fresh <c>StringDType()</c>; a letter NumPy does not know is "not understood".</summary>
        [TestMethod]
        public void Parser_T_IsStringDType_AndAnUnknownLetterIsNotUnderstood()
        {
            np.dtype("T").Meta.Should().BeSameAs(DTypeRegistry.VString);
            Action unknown = () => np.dtype("x");
            unknown.Should().Throw<TypeError>().WithMessage("*'x' not understood*");
        }

        /// <summary>
        ///     The members NumPy 2 changed, beside the full header comparison of the oracle: NumPy 2.5.4 has
        ///     <see cref="NPY_TYPECHAR.NPY_VSTRINGLTR"/>, removed <c>NPY_INTPLTR</c>/<c>NPY_UINTPLTR</c> (2.0), and removed the
        ///     'a' alias's member <c>NPY_DEPRECATED_STRINGLTR2</c> with the alias itself (2.5; 2.0-2.4 had it).
        /// </summary>
        [TestMethod]
        public void Enum_HasNumPy2sMembers()
        {
            ((char)NPY_TYPECHAR.NPY_VSTRINGLTR).Should().Be('T');
            var names = Enum.GetNames(typeof(NPY_TYPECHAR));
            names.Should().NotContain(new[] { "NPY_INTPLTR", "NPY_UINTPLTR", "NPY_STRINGLTR2", "NPY_DEPRECATED_STRINGLTR2" });
            Enum.IsDefined(typeof(NPY_TYPECHAR), (int)'a').Should().BeFalse("'a' is no type character since NumPy 2.5");
            Enum.IsDefined(typeof(NPY_TYPECHAR), (int)'p').Should().BeFalse("'p' is a valid character with no member since NumPy 2.0");
        }

        /// <summary>
        ///     NumPy's name of the str_ dtype is "str" and of the bytes_ dtype "bytes"; NumPy has no dtype named "string". The
        ///     String lane's error-text name is "str" (the lane names no one dtype: <c>DType.From</c> refuses it).
        /// </summary>
        [TestMethod]
        public void AsNumpyDtypeName_String_IsStr()
        {
            NPTypeCode.String.AsNumpyDtypeName().Should().Be("str");
            np.dtype("U").name.Should().Be("str");
            np.dtype("S").name.Should().Be("bytes");
        }
    }
}
