using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using NumSharp.Backends.Unmanaged;

namespace NumSharp.IO
{
    /// <summary>
    ///     The NumPy <c>.npy</c> binary format (NEP-01) — reader and writer for versions 1.0, 2.0 and 3.0.
    /// </summary>
    /// <remarks>
    ///     A port of <c>numpy/lib/_format_impl.py</c> (NumPy 2.4.2), structured to mirror it function for
    ///     function so the two can be diffed. Byte-for-byte identical output is a tested contract: see
    ///     <c>test/oracle/gen_npy_oracle.py</c>, which has real NumPy write every case this class claims
    ///     to support, and <c>NpyOracleTests</c>, which replays them.
    ///
    ///     File layout:
    ///     <code>
    ///     \x93NUMPY          6 bytes   magic (\x93 is byte 147, NOT the character '?')
    ///     major, minor       2 bytes   format version
    ///     HEADER_LEN         2 bytes   uint16 little-endian  (v1.0)
    ///                        4 bytes   uint32 little-endian  (v2.0 / v3.0)
    ///     header             HEADER_LEN bytes — a Python dict literal, space-padded, '\n'-terminated,
    ///                        sized so the data starts on a 64-byte (ARRAY_ALIGN) boundary
    ///     data               shape-product * itemsize raw bytes, C- or Fortran-order
    ///     </code>
    ///
    ///     Divergences from NumPy, all forced by NumSharp's type system and each covered by a test:
    ///     <list type="bullet">
    ///       <item>Big-endian files are byte-swapped to native on read. NumPy instead keeps the raw bytes
    ///             behind a byte-swapped dtype; NumSharp has no such dtype, so it converts. Values match;
    ///             the byte-order attribute is not preserved.</item>
    ///       <item>Fixed-width strings (<c>'|S5'</c>, <c>'&lt;U3'</c>) read and write as NumSharp's string
    ///             arrays, byte for byte (a <c>'&gt;U3'</c> file is byte-swapped per code point, as every
    ///             big-endian file is). A zero-width <c>'|S0'</c> / <c>'&lt;U0'</c> file is refused: NumSharp's
    ///             string buffers hold at least one character per element.</item>
    ///       <item><c>Char</c> (2-byte UTF-16, no NumPy analog) is WRITTEN as NumPy's <c>'&lt;U1'</c> (4-byte
    ///             UCS-4); a <c>'&lt;U1'</c> file reads back as NumPy's own <c>'&lt;U1'</c> string array, not as
    ///             <c>Char</c> (the mapping it had before the string dtypes existed).</item>
    ///       <item><c>'&lt;c8'</c> (complex64) widens to <see cref="System.Numerics.Complex"/> on read;
    ///             writing always emits <c>'&lt;c16'</c>.</item>
    ///       <item><c>Decimal</c> has no NumPy dtype and cannot be written.</item>
    ///       <item>A NEP 55 <c>StringDType</c> array is written as NumPy writes it: the header says <c>'|O'</c>
    ///             and the data is NumPy's protocol-4 pickle of the array, byte for byte; such a file (and NumPy's)
    ///             loads with <c>allow_pickle=True</c> (<see cref="NpyPickle"/>).</item>
    ///       <item>Other object arrays, structured dtypes, datetime64/timedelta64 and void are parsed but rejected
    ///             with a precise message.</item>
    ///     </list>
    /// </remarks>
    public static class NpyFormat
    {
        #region Constants

        /// <summary>The magic string every .npy file starts with: <c>\x93NUMPY</c>.</summary>
        public static ReadOnlySpan<byte> MagicPrefix => new byte[] { 0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y' };

        /// <summary>Length of the magic string plus the two version bytes.</summary>
        public const int MagicLen = 8;

        /// <summary>
        ///     The header is padded so the data begins on a multiple of this. 64 bytes lets the data be
        ///     memory-mapped and read with aligned SIMD loads.
        /// </summary>
        public const int ArrayAlign = 64;

        /// <summary>Chunk size for streamed reads, matching NumPy's <c>BUFFER_SIZE</c> (256 KB).</summary>
        public const int BufferSize = 1 << 18;

        /// <summary>
        ///     Spare spaces reserved after the dict so the shape can be rewritten in place when a file is
        ///     grown along its first (C-order) or last (F-order) axis. <c>len(str(8 * 2**64 - 1))</c>.
        /// </summary>
        public const int GrowthAxisMaxDigits = 21;

        /// <summary>
        ///     Default cap on header size. Parsing an arbitrarily large header is a denial-of-service
        ///     vector, and no legitimate array needs more than this.
        /// </summary>
        public const int MaxHeaderSize = 10000;

        /// <summary>The only keys a valid header may contain.</summary>
        private static readonly string[] ExpectedKeys = { "descr", "fortran_order", "shape" };

        /// <summary>The first bytes of a ZIP archive — a .npz. <c>PK\x05\x06</c> marks an empty one.</summary>
        private static ReadOnlySpan<byte> ZipPrefix => new byte[] { 0x50, 0x4B, 0x03, 0x04 };
        private static ReadOnlySpan<byte> ZipSuffix => new byte[] { 0x50, 0x4B, 0x05, 0x06 };

        // latin1 that THROWS instead of silently substituting '?', so header encoding can detect
        // characters that need version 3.0 — mirroring Python's UnicodeEncodeError.
        private static readonly Encoding StrictLatin1 =
            Encoding.GetEncoding("ISO-8859-1", EncoderFallback.ExceptionFallback, DecoderFallback.ExceptionFallback);

        private static readonly Encoding Latin1 = Encoding.Latin1;
        private static readonly Encoding Utf8 = new UTF8Encoding(false);

        #endregion

        #region Format version

        /// <summary>A .npy format version. Only (1,0), (2,0) and (3,0) exist.</summary>
        public readonly struct FormatVersion : IEquatable<FormatVersion>
        {
            public readonly byte Major;
            public readonly byte Minor;

            public FormatVersion(byte major, byte minor)
            {
                Major = major;
                Minor = minor;
            }

            /// <summary>Version 1.0 — 2-byte header length, latin-1. The default and most portable.</summary>
            public static FormatVersion V1_0 => new FormatVersion(1, 0);

            /// <summary>Version 2.0 (NumPy 1.9) — 4-byte header length, for headers above 64 KB.</summary>
            public static FormatVersion V2_0 => new FormatVersion(2, 0);

            /// <summary>Version 3.0 (NumPy 1.17) — 4-byte header length, UTF-8, for Unicode field names.</summary>
            public static FormatVersion V3_0 => new FormatVersion(3, 0);

            /// <summary>Size of the header-length field: 2 bytes for v1.0, 4 for v2.0 and v3.0.</summary>
            public int HeaderLengthSize => Major >= 2 ? 4 : 2;

            /// <summary>The header's text encoding: UTF-8 from v3.0, latin-1 before it.</summary>
            public Encoding HeaderEncoding => Major >= 3 ? Utf8 : Latin1;

            /// <summary>The encoding used when writing, which throws rather than substituting characters.</summary>
            internal Encoding StrictHeaderEncoding => Major >= 3 ? Utf8 : StrictLatin1;

            /// <summary>Largest value the header-length field can hold.</summary>
            public uint MaxHeaderLength => Major >= 2 ? uint.MaxValue : ushort.MaxValue;

            public bool IsSupported =>
                (Major == 1 || Major == 2 || Major == 3) && Minor == 0;

            public bool Equals(FormatVersion other) => Major == other.Major && Minor == other.Minor;
            public override bool Equals(object obj) => obj is FormatVersion v && Equals(v);
            public override int GetHashCode() => (Major << 8) | Minor;

            /// <summary>Formatted as Python's tuple repr, e.g. <c>(1, 0)</c>, so it can go verbatim into messages.</summary>
            public override string ToString() => string.Create(CultureInfo.InvariantCulture, $"({Major}, {Minor})");

            public static bool operator ==(FormatVersion l, FormatVersion r) => l.Equals(r);
            public static bool operator !=(FormatVersion l, FormatVersion r) => !l.Equals(r);
            public static bool operator <=(FormatVersion l, FormatVersion r) =>
                l.Major < r.Major || (l.Major == r.Major && l.Minor <= r.Minor);
            public static bool operator >=(FormatVersion l, FormatVersion r) =>
                l.Major > r.Major || (l.Major == r.Major && l.Minor >= r.Minor);
        }

        #endregion

        #region dtype descriptors

        /// <summary>
        ///     How a file's elements must be transformed to become NumSharp elements. Everything except
        ///     <see cref="None"/> exists because NumSharp's type has a different width than NumPy's.
        /// </summary>
        internal enum ElementConversion
        {
            /// <summary>File bytes are NumSharp bytes (after any byte-swap) — every dtype but complex64, the
            ///     fixed-width strings included (a <c>U</c> element is UCS-4 code points in both).</summary>
            None,

            /// <summary>NumPy <c>'c8'</c> (two float32) → <see cref="System.Numerics.Complex"/> (two float64).</summary>
            Complex64,
        }

        /// <summary>A parsed <c>descr</c>: what the file holds, and what NumSharp will hold.</summary>
        internal readonly struct DtypeInfo
        {
            /// <summary>The dtype NumSharp materializes.</summary>
            public readonly NPTypeCode TypeCode;

            /// <summary>Bytes per element as stored in the FILE (may differ from NumSharp's item size).</summary>
            public readonly int FileItemSize;

            /// <summary>
            ///     Size of one byte-swappable unit within an element. An element is not always one unit:
            ///     complex swaps per component, so <c>'&gt;c16'</c> is 2 units of 8 bytes, not 1 of 16.
            /// </summary>
            public readonly int SwapUnit;

            /// <summary>The file's byte order. Native for <c>'|'</c> and <c>'='</c>.</summary>
            public readonly bool LittleEndian;

            public readonly ElementConversion Conversion;

            /// <summary>True for <c>'|O'</c>, whose data is a Python pickle rather than raw elements.</summary>
            public readonly bool HasObject;

            /// <summary>
            ///     The sized, native descriptor a fixed-width string file materializes as (<c>|S5</c>, <c>&lt;U3</c>);
            ///     null for every other dtype. The <see cref="TypeCode"/> lane (<see cref="NPTypeCode.String"/>) carries
            ///     no width, so allocating a string result must use this.
            /// </summary>
            public readonly DType Descr;

            /// <summary>Records one parsed descriptor.</summary>
            /// <param name="typeCode">The NumSharp storage lane.</param>
            /// <param name="fileItemSize">Bytes per element in the file.</param>
            /// <param name="swapUnit">Bytes per byte-swappable unit (1 when nothing swaps).</param>
            /// <param name="littleEndian">The file's byte order.</param>
            /// <param name="conversion">How file elements become NumSharp elements.</param>
            /// <param name="hasObject">True for an object (pickled) array.</param>
            /// <param name="descr">The string descriptor, for a fixed-width string file.</param>
            public DtypeInfo(NPTypeCode typeCode, int fileItemSize, int swapUnit, bool littleEndian,
                             ElementConversion conversion = ElementConversion.None, bool hasObject = false, DType descr = null)
            {
                TypeCode = typeCode;
                FileItemSize = fileItemSize;
                SwapUnit = swapUnit;
                LittleEndian = littleEndian;
                Conversion = conversion;
                HasObject = hasObject;
                Descr = descr;
            }

            /// <summary>
            ///     A new array of the descriptor this file materializes as, with <paramref name="shape"/>: the string
            ///     descriptor for a string file, the storage lane otherwise.
            /// </summary>
            /// <param name="shape">The dimensions.</param>
            /// <returns>The new (zero-filled) array.</returns>
            public NDArray Allocate(Shape shape)
                => Descr != null ? new NDArray(Descr, shape) : new NDArray(TypeCode, shape);

            /// <summary>True when the file's byte order differs from this machine's.</summary>
            public bool NeedsSwap => LittleEndian != BitConverter.IsLittleEndian && SwapUnit > 1;
        }

        /// <summary>
        ///     The <c>descr</c> string for a NumSharp dtype — the inverse of <see cref="DescrToDtype"/>
        ///     and the equivalent of NumPy's <c>dtype_to_descr</c> for the types NumSharp has.
        /// </summary>
        /// <remarks>
        ///     Single-byte types take the <c>'|'</c> (not-applicable) prefix, everything else <c>'&lt;'</c>:
        ///     NumSharp is native-order internally and every platform it runs on is little-endian.
        /// </remarks>
        /// <exception cref="NotSupportedException">The dtype has no NumPy equivalent.</exception>
        public static string DtypeToDescr(NPTypeCode typeCode)
        {
            switch (typeCode)
            {
                case NPTypeCode.Boolean: return "|b1";
                case NPTypeCode.SByte: return "|i1";
                case NPTypeCode.Byte: return "|u1";
                case NPTypeCode.Int16: return "<i2";
                case NPTypeCode.UInt16: return "<u2";
                case NPTypeCode.Int32: return "<i4";
                case NPTypeCode.UInt32: return "<u4";
                case NPTypeCode.Int64: return "<i8";
                case NPTypeCode.UInt64: return "<u8";
                case NPTypeCode.Half: return "<f2";
                case NPTypeCode.Single: return "<f4";
                case NPTypeCode.Double: return "<f8";
                case NPTypeCode.Complex: return "<c16";
                case NPTypeCode.Char: return "<U1"; // 2-byte UTF-16 widened to 4-byte UCS-4 on write
                case NPTypeCode.Decimal:
                    throw new NotSupportedException(
                        "Decimal has no NumPy dtype and cannot be saved to a .npy file. " +
                        "Convert first, e.g. arr.astype(np.float64) — note this loses precision.");
                // The string lane holds S and U arrays of every width: only the descriptor names one.
                case NPTypeCode.String:
                    throw new ArgumentException(
                        "NPTypeCode.String names no single dtype: a fixed-width string array's descr carries its class and width " +
                        "('|S5', '<U3'). Pass the array's descriptor to DtypeToDescr(DType).", nameof(typeCode));
                default:
                    throw new NotSupportedException($"{typeCode} cannot be saved to a .npy file.");
            }
        }

        /// <summary>
        ///     The <c>descr</c> string for a NumSharp descriptor — NumPy's <c>dtype_to_descr</c>: a fixed-width string
        ///     descriptor writes its own <c>str</c> (<c>'|S5'</c>, <c>'&lt;U3'</c>, native order as NumSharp stores it), a
        ///     NEP 55 <c>StringDType</c> descriptor <c>'|O'</c> (NumPy "lies that the dtype is object" and pickles the array,
        ///     because a new-style dtype has no array-interface descr), every other dtype the descr of its storage lane
        ///     (<see cref="DtypeToDescr(NPTypeCode)"/>).
        /// </summary>
        /// <param name="dtype">The descriptor of the array being written.</param>
        /// <returns>The header's descr.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="dtype"/> is null.</exception>
        /// <exception cref="NotSupportedException">The dtype has no NumPy equivalent (Decimal).</exception>
        /// <remarks>NumPy also warns <c>UserWarning: Custom dtypes are saved as python objects using the pickle
        ///     protocol</c> for a <c>StringDType</c>; NumSharp has no warnings channel and writes the same file silently.</remarks>
        public static string DtypeToDescr(DType dtype)
        {
            if (dtype is null)
                throw new ArgumentNullException(nameof(dtype));
            if (dtype.Meta is StringDTypeMeta or DatetimeDTypeMeta)
                return dtype.isnative ? dtype.str : dtype.newbyteorder("=").str;
            if (dtype.Meta is VStringDTypeMeta)
                return "|O";
            return DtypeToDescr(dtype.GetTypeCode());
        }

        /// <summary>
        ///     NumPy's <c>dtype_to_descr(dtype)</c> as <c>np.lib.format</c> exposes it: <c>dtype.str</c> for every legacy
        ///     descriptor, so a NON-native one keeps its byte order (<c>'&gt;f4'</c>, <c>'&gt;U3'</c>), and <c>'|O'</c> for a
        ///     NEP 55 <c>StringDType</c>. <see cref="DtypeToDescr(DType)"/> is the writer's form, which names the native
        ///     descr because NumSharp writes native bytes; for a native descriptor the two agree.
        /// </summary>
        /// <param name="dtype">The descriptor.</param>
        /// <returns>The descr string NumPy's function returns.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="dtype"/> is null.</exception>
        /// <exception cref="NotSupportedException">A dtype with no NumPy descr (decimal).</exception>
        internal static string DescrOf(DType dtype)
        {
            if (dtype is null)
                throw new ArgumentNullException(nameof(dtype));
            // A StringDType has no byte order at all ('|O' either way); every other descriptor is NumPy's `dtype.str` when
            // it is not native, and the writer's native mapping otherwise.
            if (dtype.Meta is not VStringDTypeMeta && !dtype.isnative)
                return dtype.str;
            return DtypeToDescr(dtype);
        }

        /// <summary>
        ///     Turn a header's <c>descr</c> into the dtype NumSharp will materialize — NumPy's
        ///     <c>descr_to_dtype</c>.
        /// </summary>
        /// <param name="descr">The parsed value of the header's <c>descr</c> key.</param>
        /// <exception cref="FormatException">The descriptor is not a valid NumPy dtype.</exception>
        /// <exception cref="NotSupportedException">A valid NumPy dtype NumSharp cannot represent.</exception>
        private static DtypeInfo DescrToDtype(object descr)
        {
            // A list of field tuples is a structured (record) dtype; a tuple is a subarray dtype. Both
            // are valid NumPy and both are out of scope, so report them precisely rather than as
            // "invalid descriptor".
            if (descr is List<object>)
                throw new NotSupportedException(
                    $"Structured dtypes are not supported by NumSharp: {PyLiteral.Repr(descr)}");
            if (descr is PyTuple)
                throw new NotSupportedException(
                    $"Subarray dtypes are not supported by NumSharp: {PyLiteral.Repr(descr)}");

            if (!(descr is string s) || s.Length == 0)
                throw new FormatException($"descr is not a valid dtype descriptor: {PyLiteral.Repr(descr)}");

            // <endian><kind><size>[extra]
            int i = 0;
            bool littleEndian;
            switch (s[0])
            {
                case '<': littleEndian = true; i = 1; break;
                case '>': littleEndian = false; i = 1; break;
                case '|':
                case '=': littleEndian = BitConverter.IsLittleEndian; i = 1; break;
                default: littleEndian = BitConverter.IsLittleEndian; break; // no prefix: native
            }

            if (i >= s.Length)
                throw new FormatException($"descr is not a valid dtype descriptor: {PyLiteral.Repr(descr)}");

            char kind = s[i];
            string rest = s.Substring(i + 1);

            // Object: parses fine; read_array decides based on allow_pickle.
            if (kind == 'O')
                return new DtypeInfo(NPTypeCode.Empty, 0, 1, littleEndian, ElementConversion.None, hasObject: true);

            // datetime64/timedelta64 carry a unit suffix, e.g. '<M8[ns]'.
            if (kind is 'M' or 'm')
            {
                if (rest.Length == 0 || rest[0] != '8' || (rest.Length > 1 && rest[1] != '['))
                    throw new FormatException($"descr is not a valid dtype descriptor: {PyLiteral.Repr(descr)}");
                DatetimeDTypeMeta time = kind == 'M' ? DTypeRegistry.DateTime64 : DTypeRegistry.TimeDelta64;
                DType native = time.Descr(DatetimeMetaData.Parse(rest.Substring(1)));
                return new DtypeInfo(time.TypeCode, sizeof(long), sizeof(long), littleEndian, descr: native);
            }

            // A fixed-width string: '|S5' holds 5 bytes per element, '<U3' 3 UCS-4 code points (12 bytes) whose byte
            // order the prefix states. 'a' is NumPy's legacy spelling of 'S'.
            if (kind == 'S' || kind == 'a' || kind == 'U')
            {
                if (!int.TryParse(rest, NumberStyles.None, CultureInfo.InvariantCulture, out int chars))
                    throw new FormatException($"descr is not a valid dtype descriptor: {PyLiteral.Repr(descr)}");
                // '|S0' / '<U0' are real (zero-width) NumPy dtypes, so rejecting them as malformed would be a lie —
                // they are unrepresentable here, which is a different thing.
                if (chars == 0)
                    throw new NotSupportedException(
                        $"Zero-width string dtype '{s}' is not supported: NumSharp's fixed-width string buffers hold at least " +
                        "one character per element.");
                bool unicode = kind == 'U';
                DType native = (unicode ? DTypeRegistry.Str : DTypeRegistry.Bytes).Descr(chars);
                // A U element swaps per 4-byte code point (a '>U3' file); an S element is single bytes.
                return new DtypeInfo(NPTypeCode.String, native.itemsize, unicode ? 4 : 1, littleEndian,
                                     ElementConversion.None, descr: native);
            }

            if (kind == 'V')
                throw new NotSupportedException(
                    $"Void dtypes ('{s}') are not supported by NumSharp.");

            if (!int.TryParse(rest, NumberStyles.None, CultureInfo.InvariantCulture, out int size))
                throw new FormatException($"descr is not a valid dtype descriptor: {PyLiteral.Repr(descr)}");

            switch (kind)
            {
                case 'b' when size == 1: return new DtypeInfo(NPTypeCode.Boolean, 1, 1, littleEndian);
                case 'i' when size == 1: return new DtypeInfo(NPTypeCode.SByte, 1, 1, littleEndian);
                case 'i' when size == 2: return new DtypeInfo(NPTypeCode.Int16, 2, 2, littleEndian);
                case 'i' when size == 4: return new DtypeInfo(NPTypeCode.Int32, 4, 4, littleEndian);
                case 'i' when size == 8: return new DtypeInfo(NPTypeCode.Int64, 8, 8, littleEndian);
                case 'u' when size == 1: return new DtypeInfo(NPTypeCode.Byte, 1, 1, littleEndian);
                case 'u' when size == 2: return new DtypeInfo(NPTypeCode.UInt16, 2, 2, littleEndian);
                case 'u' when size == 4: return new DtypeInfo(NPTypeCode.UInt32, 4, 4, littleEndian);
                case 'u' when size == 8: return new DtypeInfo(NPTypeCode.UInt64, 8, 8, littleEndian);
                case 'f' when size == 2: return new DtypeInfo(NPTypeCode.Half, 2, 2, littleEndian);
                case 'f' when size == 4: return new DtypeInfo(NPTypeCode.Single, 4, 4, littleEndian);
                case 'f' when size == 8: return new DtypeInfo(NPTypeCode.Double, 8, 8, littleEndian);
                case 'f' when size == 16:
                    throw new NotSupportedException(
                        "float128 ('" + s + "') is not supported — .NET has no 128-bit float. " +
                        "Convert to float64 in NumPy before saving.");
                // Complex byte-swaps per component: '>c16' is two 8-byte units, not one 16-byte unit.
                case 'c' when size == 8: return new DtypeInfo(NPTypeCode.Complex, 8, 4, littleEndian, ElementConversion.Complex64);
                case 'c' when size == 16: return new DtypeInfo(NPTypeCode.Complex, 16, 8, littleEndian);
                case 'c' when size == 32:
                    throw new NotSupportedException(
                        "complex256 ('" + s + "') is not supported — .NET has no 256-bit complex. " +
                        "Convert to complex128 in NumPy before saving.");
                default:
                    throw new FormatException($"descr is not a valid dtype descriptor: {PyLiteral.Repr(descr)}");
            }
        }

        #endregion

        #region Magic and version

        /// <summary>The 8 magic bytes for a version — NumPy's <c>magic()</c>.</summary>
        public static byte[] Magic(FormatVersion version)
        {
            var magic = new byte[MagicLen];
            MagicPrefix.CopyTo(magic);
            magic[6] = version.Major;
            magic[7] = version.Minor;
            return magic;
        }

        /// <summary>
        ///     Read and validate the magic string, returning the file's format version — NumPy's
        ///     <c>read_magic()</c>. Leaves the stream on the header-length field.
        /// </summary>
        /// <exception cref="FormatException">The magic string is wrong or the stream ends inside it.</exception>
        public static FormatVersion ReadMagic(Stream stream)
        {
            byte[] magic = ReadBytes(stream, MagicLen, "magic string");
            if (!magic.AsSpan(0, MagicPrefix.Length).SequenceEqual(MagicPrefix))
                throw new FormatException(
                    "the magic string is not correct; expected " + PyBytesRepr(MagicPrefix) +
                    ", got " + PyBytesRepr(magic.AsSpan(0, MagicPrefix.Length)));

            return new FormatVersion(magic[6], magic[7]);
        }

        /// <summary>Reject versions this implementation does not know — NumPy's <c>_check_version()</c>.</summary>
        /// <exception cref="FormatException">The version is not (1,0), (2,0) or (3,0).</exception>
        public static void CheckVersion(FormatVersion version)
        {
            if (!version.IsSupported)
                throw new FormatException(
                    $"we only support format version (1,0), (2,0), and (3,0), not {version}");
        }

        /// <summary>Render bytes the way Python renders a bytes repr, for verbatim error messages.</summary>
        private static string PyBytesRepr(ReadOnlySpan<byte> bytes)
        {
            var sb = new StringBuilder("b'");
            foreach (byte b in bytes)
            {
                if (b == (byte)'\\') sb.Append("\\\\");
                else if (b == (byte)'\'') sb.Append("\\'");
                else if (b >= 0x20 && b < 0x7F) sb.Append((char)b);
                else sb.Append("\\x").Append(b.ToString("x2", CultureInfo.InvariantCulture));
            }
            return sb.Append('\'').ToString();
        }

        #endregion

        #region Header — writing

        /// <summary>
        ///     Build the header dict for an array — NumPy's <c>header_data_from_array_1_0()</c>.
        /// </summary>
        /// <remarks>
        ///     C-contiguity is tested first because a 1-D, 0-d or empty array is BOTH C- and
        ///     F-contiguous, and those must come out as <c>fortran_order: False</c>. An array that is
        ///     neither is copied to C-order at write time, so it too reports False.
        /// </remarks>
        public static Dictionary<string, object> HeaderDataFromArray(NDArray array)
        {
            bool fortranOrder = !array.Shape.IsContiguous && array.Shape.IsFContiguous;

            return new Dictionary<string, object>(StringComparer.Ordinal)
            {
                // The descriptor, not the lane: a string array's descr carries its class and width.
                ["descr"] = DtypeToDescr(array.dtype),
                ["fortran_order"] = fortranOrder,
                ["shape"] = array.Shape.dimensions,
            };
        }

        // The dict as a Python literal, keys sorted — NumPy: "For repeatability and readability, the
        // dictionary keys are sorted in alphabetic order. A writer SHOULD implement this if possible.
        // A reader MUST NOT depend on this." (Alphabetical order happens to be descr, fortran_order,
        // shape.) Values go through repr(), which is why a 1-tuple keeps its trailing comma: (3,).
        private static string FormatHeaderDict(Dictionary<string, object> d)
        {
            var sb = new StringBuilder("{");
            foreach (string key in d.Keys.OrderBy(k => k, StringComparer.Ordinal))
            {
                sb.Append('\'').Append(key).Append("': ");
                AppendRepr(sb, d[key]);
                sb.Append(", "); // NumPy emits a trailing comma after every entry, including the last
            }
            return sb.Append('}').ToString();
        }

        private static void AppendRepr(StringBuilder sb, object value)
        {
            switch (value)
            {
                case string s:
                    sb.Append('\'').Append(s).Append('\'');
                    return;
                case bool b:
                    sb.Append(b ? "True" : "False");
                    return;
                case long[] shape:
                    AppendShapeTuple(sb, shape);
                    return;
                case int[] ishape:
                    AppendShapeTuple(sb, Array.ConvertAll(ishape, x => (long)x));
                    return;
                default:
                    sb.Append(Convert.ToString(value, CultureInfo.InvariantCulture));
                    return;
            }
        }

        private static void AppendShapeTuple(StringBuilder sb, long[] shape)
        {
            sb.Append('(');
            for (int i = 0; i < shape.Length; i++)
            {
                if (i > 0) sb.Append(", ");
                sb.Append(shape[i].ToString(CultureInfo.InvariantCulture));
            }
            if (shape.Length == 1) sb.Append(','); // Python's 1-tuple repr: (3,) — never (3)
            sb.Append(')');
        }

        // Attach magic + length field + padding — NumPy's _wrap_header().
        private static byte[] WrapHeader(string header, FormatVersion version)
        {
            byte[] headerBytes;
            try
            {
                headerBytes = version.StrictHeaderEncoding.GetBytes(header);
            }
            catch (EncoderFallbackException e)
            {
                // Not encodable in latin-1 -> the caller falls through to version 3.0 (UTF-8), the same
                // way NumPy catches UnicodeEncodeError.
                throw new UnicodeEncodeException(e);
            }

            int hlen = headerBytes.Length + 1; // + the terminating newline
            int prefixSize = MagicLen + version.HeaderLengthSize;

            // Pad so magic + length + header lands on an ARRAY_ALIGN boundary. Note this is never zero:
            // an already-aligned header gets a FULL 64 bytes. NumPy does exactly this, and matching it
            // is what makes the output byte-identical.
            int padlen = ArrayAlign - ((prefixSize + hlen) % ArrayAlign);
            long totalHeaderLen = (long)hlen + padlen;

            // NumPy's `_wrap_header` raises ValueError here (struct.pack overflowing the length field); the guess-version
            // writer catches it to try the next version.
            if (totalHeaderLen > version.MaxHeaderLength)
                throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"Header length {hlen} too big for version={version}"));

            var result = new byte[prefixSize + totalHeaderLen];
            int pos = 0;

            MagicPrefix.CopyTo(result.AsSpan(pos));
            pos += MagicPrefix.Length;
            result[pos++] = version.Major;
            result[pos++] = version.Minor;

            if (version.HeaderLengthSize == 4)
            {
                BinaryPrimitives.WriteUInt32LittleEndian(result.AsSpan(pos), (uint)totalHeaderLen);
                pos += 4;
            }
            else
            {
                BinaryPrimitives.WriteUInt16LittleEndian(result.AsSpan(pos), (ushort)totalHeaderLen);
                pos += 2;
            }

            headerBytes.CopyTo(result, pos);
            pos += headerBytes.Length;

            result.AsSpan(pos, padlen).Fill((byte)' ');
            pos += padlen;
            result[pos] = (byte)'\n';

            return result;
        }

        /// <summary>Signals a header that latin-1 cannot encode, mirroring Python's UnicodeEncodeError.</summary>
        private sealed class UnicodeEncodeException : Exception
        {
            public UnicodeEncodeException() { }
            public UnicodeEncodeException(Exception innerException) : base(null, innerException) { }
        }

        // Pick the oldest version that can hold this header — NumPy's _wrap_header_guess_version().
        private static byte[] WrapHeaderGuessVersion(string header)
        {
            try
            {
                return WrapHeader(header, FormatVersion.V1_0); // most compatible
            }
            catch (ValueError)
            {
                // Header exceeds the 2-byte length field -> needs v2.0 (NumPy's `except ValueError: pass`).
            }
            catch (UnicodeEncodeException)
            {
                // Not latin-1 encodable -> v2.0 would fail the same way; fall through to v3.0.
                return WrapHeader(header, FormatVersion.V3_0);
            }

            try
            {
                return WrapHeader(header, FormatVersion.V2_0);
            }
            catch (UnicodeEncodeException)
            {
                return WrapHeader(header, FormatVersion.V3_0); // UTF-8
            }
        }

        /// <summary>
        ///     Write an array header — NumPy's <c>_write_array_header()</c>. Leaves the stream exactly at
        ///     the (64-byte aligned) start of the data.
        /// </summary>
        /// <param name="stream">Target stream.</param>
        /// <param name="d">Header dict: <c>descr</c>, <c>fortran_order</c> and <c>shape</c>.</param>
        /// <param name="version">The version to write, or null to pick the oldest that fits.</param>
        /// <exception cref="ArgumentException"><paramref name="d"/> has no <c>shape</c>, or one that is not a
        ///     <c>long[]</c> / <c>int[]</c>.</exception>
        /// <exception cref="FormatException"><paramref name="version"/> is not (1,0), (2,0) or (3,0).</exception>
        /// <exception cref="ValueError">The header does not fit <paramref name="version"/>'s length field (NumPy's
        ///     <c>Header length N too big for version=(1, 0)</c>).</exception>
        /// <exception cref="InvalidOperationException">The header is not latin-1 encodable and
        ///     <paramref name="version"/> is below (3, 0).</exception>
        public static void WriteArrayHeader(Stream stream, Dictionary<string, object> d, FormatVersion? version = null)
        {
            string header = FormatHeaderDict(d);

            // Reserve room to rewrite the growth axis in place when the file is later extended: the
            // first axis in C-order, the last in F-order. A 0-d array has no axis to grow.
            long[] shape = ShapeOf(d);
            if (shape.Length > 0)
            {
                bool fortranOrder = d.TryGetValue("fortran_order", out object fo) && fo is bool b && b;
                long growthAxisValue = shape[fortranOrder ? shape.Length - 1 : 0];
                int padding = GrowthAxisMaxDigits - growthAxisValue.ToString(CultureInfo.InvariantCulture).Length;
                if (padding > 0)
                    header += new string(' ', padding);
            }

            byte[] wrapped;
            if (version.HasValue)
            {
                CheckVersion(version.Value);
                try
                {
                    wrapped = WrapHeader(header, version.Value);
                }
                catch (UnicodeEncodeException e)
                {
                    throw new InvalidOperationException(
                        $"Header cannot be encoded in latin-1 for version={version.Value}; use version (3, 0).", e);
                }
            }
            else
            {
                wrapped = WrapHeaderGuessVersion(header);
            }

            stream.Write(wrapped, 0, wrapped.Length);
        }

        private static long[] ShapeOf(Dictionary<string, object> d)
        {
            if (!d.TryGetValue("shape", out object s))
                throw new ArgumentException("Header dict is missing the 'shape' key.", nameof(d));
            switch (s)
            {
                case long[] l: return l;
                case int[] i: return Array.ConvertAll(i, x => (long)x);
                default: throw new ArgumentException($"Header 'shape' must be long[] or int[], got {s?.GetType().Name ?? "null"}.", nameof(d));
            }
        }

        #endregion

        #region Header — reading

        /// <summary>A validated header: everything needed to materialize the array that follows.</summary>
        internal readonly struct HeaderData
        {
            public readonly long[] Shape;
            public readonly bool FortranOrder;
            public readonly DtypeInfo Dtype;

            /// <summary>
            ///     The header's <c>descr</c> string as the file spells it (<c>'&gt;f4'</c>, <c>'&lt;c8'</c>, <c>'|O'</c>):
            ///     what NumPy's <c>read_array_header_*</c> turns into its dtype (<c>np.lib.format</c> does the same).
            ///     <see cref="Dtype"/> is the storage plan instead, which folds a byte order and complex64 into
            ///     NumSharp's lanes.
            /// </summary>
            public readonly string DescrText;

            /// <summary>Records one validated header.</summary>
            /// <param name="shape">The declared dimensions.</param>
            /// <param name="fortranOrder">The declared <c>fortran_order</c>.</param>
            /// <param name="dtype">The storage plan the descr parsed into.</param>
            /// <param name="descrText">The descr string itself.</param>
            public HeaderData(long[] shape, bool fortranOrder, DtypeInfo dtype, string descrText)
            {
                Shape = shape;
                FortranOrder = fortranOrder;
                Dtype = dtype;
                DescrText = descrText;
            }

            /// <summary>Element count. A 0-d array holds exactly one element, not zero.</summary>
            public long Count
            {
                get
                {
                    if (Shape.Length == 0) return 1;
                    long count = 1;
                    foreach (long d in Shape)
                        count = checked(count * d);
                    return count;
                }
            }
        }

        /// <summary>
        ///     Read and validate a header — NumPy's <c>_read_array_header()</c>. Leaves the stream at the
        ///     start of the data.
        /// </summary>
        /// <param name="stream">A stream positioned just past the magic and version bytes.</param>
        /// <param name="version">The version read from the magic.</param>
        /// <param name="maxHeaderSize">
        ///     Reject headers longer than this. The default guards against a header crafted to make
        ///     parsing pathologically expensive; raise it only for files you trust.
        /// </param>
        internal static HeaderData ReadArrayHeader(Stream stream, FormatVersion version, long maxHeaderSize = MaxHeaderSize)
        {
            CheckVersion(version);

            byte[] lenBytes = ReadBytes(stream, version.HeaderLengthSize, "array header length");
            uint headerLength = version.HeaderLengthSize == 2
                ? BinaryPrimitives.ReadUInt16LittleEndian(lenBytes)
                : BinaryPrimitives.ReadUInt32LittleEndian(lenBytes);

            byte[] headerBytes = ReadBytes(stream, headerLength, "array header");
            string header = version.HeaderEncoding.GetString(headerBytes);

            if (header.Length > maxHeaderSize)
                throw new FormatException(
                    string.Create(CultureInfo.InvariantCulture, $"Header info length ({header.Length}) is large and may not be safe to load securely.\n") +
                    "To allow loading, adjust `maxHeaderSize` or fully trust the `.npy` file using `allow_pickle=True`.\n" +
                    "For safety against large resource use or crashes, sandboxing may be necessary.");

            object parsed;
            try
            {
                // The Python 2 'L' integer suffix only ever appeared in v1.0/v2.0 files; NumPy's
                // _filter_header retry is likewise gated on version <= (2, 0).
                parsed = PyLiteral.Parse(header, allowLongSuffix: version <= FormatVersion.V2_0);
            }
            catch (PyLiteral.SyntaxException e)
            {
                throw new FormatException($"Cannot parse header: {PyLiteral.Repr(header)}", e);
            }

            if (!(parsed is Dictionary<string, object> d))
                throw new FormatException($"Header is not a dictionary: {PyLiteral.Repr(parsed)}");

            if (d.Count != ExpectedKeys.Length || !ExpectedKeys.All(d.ContainsKey))
            {
                string keys = PyLiteral.Repr(d.Keys.OrderBy(k => k, StringComparer.Ordinal).Cast<object>().ToList());
                throw new FormatException($"Header does not contain the correct keys: {keys}");
            }

            if (!(d["shape"] is PyTuple shapeTuple) || !shapeTuple.All(x => x is long))
                throw new FormatException($"shape is not valid: {PyLiteral.Repr(d["shape"])}");

            if (!(d["fortran_order"] is bool fortranOrder))
                throw new FormatException($"fortran_order is not a valid bool: {PyLiteral.Repr(d["fortran_order"])}");

            var shape = new long[shapeTuple.Count];
            for (int i = 0; i < shapeTuple.Count; i++)
                shape[i] = (long)shapeTuple[i];

            // DescrToDtype refuses every descr that is not a string (structured / subarray), so the cast holds once it returns.
            DtypeInfo dtypeInfo = DescrToDtype(d["descr"]);
            return new HeaderData(shape, fortranOrder, dtypeInfo, (string)d["descr"]);
        }

        #endregion

        #region Writing

        /// <summary>
        ///     Write an array with its header — NumPy's <c>write_array()</c>.
        /// </summary>
        /// <param name="stream">An open, writable stream. Written from its current position.</param>
        /// <param name="array">The array to write. Any layout; non-contiguous is materialized C-order.</param>
        /// <param name="version">The format version, or null (default) for the oldest that fits.</param>
        /// <param name="allowPickle">
        ///     Whether a pickle may be written. Only a NEP 55 <c>StringDType</c> array needs one (NumPy pickles it behind a
        ///     <c>'|O'</c> header); with <c>false</c> such an array raises NumPy's error AFTER its header is written, as
        ///     NumPy's <c>write_array</c> does. Every other dtype ignores it.
        /// </param>
        /// <exception cref="NotSupportedException">The dtype has no NumPy equivalent (Decimal), or a <c>StringDType</c>
        ///     missing-data object has no pickle form NumSharp writes (see <see cref="NpyPickle"/>).</exception>
        /// <exception cref="ValueError"><c>Object arrays cannot be saved when allow_pickle=False</c>: a <c>StringDType</c>
        ///     array with <paramref name="allowPickle"/> false (the header is already in <paramref name="stream"/>).</exception>
        /// <exception cref="ArgumentNullException"><paramref name="stream"/> or <paramref name="array"/> is null.</exception>
        /// <remarks>Scoped by <c>[NDScoped]</c>: the transpose of a Fortran-ordered array and the C-ordered copy of a strided one
        ///     are released on return, exceptions included.</remarks>
        [NDScoped]
        public static void WriteArray(Stream stream, NDArray array, FormatVersion? version = null, bool allowPickle = true)
        {
            if (stream == null) throw new ArgumentNullException(nameof(stream));
            if (array is null) throw new ArgumentNullException(nameof(array));
            if (version.HasValue) CheckVersion(version.Value);

            WriteArrayHeader(stream, HeaderDataFromArray(array), version);

            // A StringDType array is NumPy's "object" case: its cells hold allocator offsets and pointers, so NumPy writes
            // a pickle of the array instead of raw bytes, and checks allow_pickle only once the header is out.
            if (array.Storage.IsVString)
            {
                if (!allowPickle)
                    throw new ValueError("Object arrays cannot be saved when allow_pickle=False");
                NpyPickle.WriteStringDTypeArray(stream, array);
                return;
            }

            // NumPy writes an F-contiguous array as its transpose in C-order — the transpose of an
            // F-contiguous array is C-contiguous, so this streams the same bytes the file needs.
            bool fortran = !array.Shape.IsContiguous && array.Shape.IsFContiguous;
            WriteArrayData(stream, fortran ? array.T : array);
        }

        private static void WriteArrayData(Stream stream, NDArray array)
        {
            if (array.size == 0)
                return;

            if (array.typecode == NPTypeCode.Char)
            {
                WriteUcs4Data(stream, array);
                return;
            }

            // Only an offset-0 contiguous array can stream straight from its buffer; anything else
            // (strided / broadcast / sliced) is materialized C-order first, which is what NumPy's
            // nditer copy does. Matches NDArray.tofile's WriteBinary.
            NDArray src = array.Shape.IsContiguous && array.Shape.offset == 0 ? array : array.copy('C');

            unsafe
            {
                long len = checked(src.size * src.dtypesize);
                using (var ums = new UnmanagedMemoryStream((byte*)src.Storage.Address, len))
                    ums.CopyTo(stream, (int)Math.Min(len, BufferSize));
            }

            GC.KeepAlive(src);
        }

        // NumSharp's Char is one 2-byte UTF-16 code unit; NumPy's '<U1' is one 4-byte UCS-4 code point.
        // Widen element by element. A lone surrogate cannot be widened to a code point, so reject it
        // rather than write a file NumPy would read back as mojibake.
        private static unsafe void WriteUcs4Data(Stream stream, NDArray array)
        {
            NDArray src = array.Shape.IsContiguous && array.Shape.offset == 0 ? array : array.copy('C');
            long n = src.size;
            char* p = (char*)src.Storage.Address;

            var buffer = new byte[Math.Min(n, BufferSize / 4) * 4];
            int filled = 0;

            for (long i = 0; i < n; i++)
            {
                char c = p[i];
                if (char.IsSurrogate(c))
                    throw new NotSupportedException(
                        string.Create(CultureInfo.InvariantCulture, $"Char at flat index {i} is the surrogate U+{(int)c:X4}. A NumPy '<U1' element holds one ") +
                        "whole code point, so a surrogate pair cannot be represented and would corrupt the file.");

                BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(filled), c);
                filled += 4;

                if (filled == buffer.Length)
                {
                    stream.Write(buffer, 0, filled);
                    filled = 0;
                }
            }

            if (filled > 0)
                stream.Write(buffer, 0, filled);

            GC.KeepAlive(src);
        }

        #endregion

        #region Reading

        /// <summary>
        ///     Read an array — NumPy's <c>read_array()</c>.
        /// </summary>
        /// <param name="stream">A stream positioned at the magic string.</param>
        /// <param name="allowPickle">
        ///     Whether the caller trusts this file. A <c>'|O'</c> file holds a pickle: without it NumPy's error, with it
        ///     NumSharp reads NumPy's pickle of a <c>StringDType</c> array (and refuses any other pickle). Per NumPy it also
        ///     lifts <paramref name="maxHeaderSize"/>.
        /// </param>
        /// <param name="maxHeaderSize">Reject headers larger than this. Ignored when <paramref name="allowPickle"/>.</param>
        /// <returns>The array; for a pickled file the shape and layout the PICKLE states (NumPy ignores the header's for an
        ///     object array).</returns>
        /// <exception cref="FormatException">A malformed file, or <c>Object arrays cannot be loaded when
        ///     allow_pickle=False</c>.</exception>
        /// <exception cref="NotSupportedException">A dtype NumSharp cannot represent, or a pickle that is not NumPy's pickle
        ///     of a <c>StringDType</c> array.</exception>
        /// <exception cref="UnicodeError">A pickled text that is not UTF-8: NumPy's <c>Unpickling a python object failed:
        ///     UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'invalid start byte')</c> text (and its line about
        ///     <c>encoding=</c>), with the <see cref="UnicodeDecodeError"/> as the inner exception.</exception>
        [NDScoped] // releases the flat array and its reshape once the transpose of a Fortran-ordered file holds the buffer
        public static NDArray ReadArray(Stream stream, bool allowPickle = false, long maxHeaderSize = MaxHeaderSize)
        {
            if (stream == null) throw new ArgumentNullException(nameof(stream));

            // allow_pickle means the caller has declared the file trusted, so the header guard — which
            // exists only to bound the cost of parsing hostile input — is moot.
            if (allowPickle)
                maxHeaderSize = long.MaxValue;

            FormatVersion version = ReadMagic(stream);
            CheckVersion(version);

            HeaderData header = ReadArrayHeader(stream, version, maxHeaderSize);

            if (header.Dtype.HasObject)
            {
                if (!allowPickle)
                    throw new FormatException("Object arrays cannot be loaded when allow_pickle=False");
                // NumPy unpickles whatever the file holds and returns it, ignoring the header's shape and order; NumSharp
                // reads the one pickle it can represent, NumPy's pickle of a StringDType array (decision D3).
                try
                {
                    return NpyPickle.ReadStringDTypeArray(stream);
                }
                catch (UnicodeError err)
                {
                    // read_array's "friendlier error message" around the unpickler's UnicodeError (a text that is not
                    // UTF-8), raised from it as NumPy does.
                    string repr = err is UnicodeDecodeError decode
                        ? decode.PythonRepr()
                        : $"{err.GetType().Name}({NumSharp.Backends.Printing.PyRepr.Str(err.Message)})";
                    throw new UnicodeError(
                        $"Unpickling a python object failed: {repr}\nYou may need to pass the encoding= option to numpy.load", err);
                }
            }

            foreach (long dim in header.Shape)
                if (dim < 0)
                    throw new FormatException("negative dimensions are not allowed");

            long count = header.Count;
            var result = header.Dtype.Allocate(new Shape(header.Shape, copy: false));

            if (count > 0)
                ReadArrayData(stream, result, header.Dtype, count);

            // The file holds F-order data: read it flat, give it the reversed shape, then transpose —
            // NumPy's `array.reshape(shape[::-1]).transpose()`.
            if (header.FortranOrder && header.Shape.Length > 1)
            {
                var reversed = new long[header.Shape.Length];
                for (int i = 0; i < header.Shape.Length; i++)
                    reversed[i] = header.Shape[header.Shape.Length - 1 - i];
                result = result.reshape(new Shape(reversed, copy: false)).T;
            }

            return result;
        }

        private static unsafe void ReadArrayData(Stream stream, NDArray array, DtypeInfo dtype, long count)
        {
            long fileBytes = checked(count * dtype.FileItemSize);
            if (fileBytes == 0)
                return;

            // Read in BUFFER_SIZE chunks: a ZipExtFile or network stream can return short reads, and
            // NumPy notes crc32 breaks past 2**32 bytes on gzip streams. Chunking also caps peak memory.
            // The chunk is a whole number of elements so no element ever straddles two chunks.
            int chunkElements = Math.Max(1, BufferSize / dtype.FileItemSize);
            int chunkBytes = chunkElements * dtype.FileItemSize;
            var buffer = new byte[(int)Math.Min(fileBytes, chunkBytes)];

            byte* dst = (byte*)array.Storage.Address;
            long written = 0;
            long remaining = fileBytes;

            while (remaining > 0)
            {
                int toRead = (int)Math.Min(remaining, buffer.Length);
                int got = ReadInto(stream, buffer, toRead);
                if (got != toRead)
                    throw new FormatException(string.Create(CultureInfo.InvariantCulture, $"EOF: reading array data, expected {fileBytes} bytes got {fileBytes - remaining + got}"));

                if (dtype.NeedsSwap)
                    SwapBytes(buffer, got, dtype.SwapUnit);

                written += ConvertChunk(buffer, got, dst + written, dtype);
                remaining -= got;
            }

            GC.KeepAlive(array);
        }

        // Copy one chunk of file bytes into the array, converting where NumPy's element width differs
        // from NumSharp's. Returns the number of destination bytes written.
        private static unsafe long ConvertChunk(byte[] buffer, int length, byte* dst, DtypeInfo dtype)
        {
            switch (dtype.Conversion)
            {
                case ElementConversion.None:
                    Marshal.Copy(buffer, 0, (IntPtr)dst, length);
                    return length;

                case ElementConversion.Complex64:
                {
                    // Two float32 -> two float64 (System.Numerics.Complex is real-then-imaginary, the
                    // same order NumPy stores).
                    int n = length / 4; // float32 components, not elements
                    double* d = (double*)dst;
                    for (int i = 0; i < n; i++)
                        d[i] = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(buffer.AsSpan(i * 4)));
                    return (long)n * 8;
                }

                default:
                    throw new NotSupportedException($"Unknown element conversion {dtype.Conversion}.");
            }
        }

        // Reverse each `unit`-sized group in place. The unit is a component, not an element: '>c16' is
        // two 8-byte doubles, so it swaps in 8s.
        private static void SwapBytes(byte[] buffer, int length, int unit)
        {
            for (int i = 0; i + unit <= length; i += unit)
                buffer.AsSpan(i, unit).Reverse();
        }

        #endregion

        #region Memory mapping

        /// <summary>
        ///     Open a <c>.npy</c> file as a memory-mapped array — NumPy's <c>open_memmap</c>, reached via
        ///     <c>np.load(path, mmap_mode=…)</c>. The array shares the file's bytes: nothing is copied, and
        ///     for <c>r+</c> writes flush back to disk.
        /// </summary>
        /// <param name="path">Path to a <c>.npy</c> file — mmap needs a real file, not a stream.</param>
        /// <param name="mode">
        ///     A NumPy mmap mode. Through <c>np.load</c> only <c>r</c>/<c>readonly</c> (read-only),
        ///     <c>r+</c> (read-write, persists) and <c>c</c> (copy-on-write, not persisted) actually work;
        ///     <c>w+</c>/<c>write</c>/<c>copyonwrite</c>/<c>readwrite</c> validate but fail downstream in
        ///     NumPy too, and <see cref="ResolveMmapMode"/> reproduces those exact errors.
        /// </param>
        /// <param name="maxHeaderSize">Reject headers larger than this.</param>
        /// <returns>
        ///     An <see cref="NDArray"/> viewing the mapped file. It holds the mapping alive; the map, view
        ///     and file handle are released when the array (and every view of it) is disposed or collected —
        ///     the same lifecycle a normally-owned array frees on.
        /// </returns>
        /// <exception cref="NotSupportedException">
        ///     The dtype cannot be zero-copy mapped: NumSharp byte-swaps big-endian files (a <c>'&gt;U3'</c> file
        ///     included) and widens <c>&lt;c8</c> on read, none of which a shared view allows. A native fixed-width
        ///     string file maps like any other dtype.
        /// </exception>
        public static NDArray OpenMemmap(string path, string mode, long maxHeaderSize = MaxHeaderSize)
        {
            if (path == null) throw new ArgumentNullException(nameof(path));

            string fileMode = ResolveMmapMode(mode);
            (FileAccess fileAccess, MemoryMappedFileAccess mapAccess, bool writeable) = MmapAccess(fileMode);

            // Python's open() share mode (numpy.memmap opens its file object with it): another load of the file, a second
            // map or a plain reader / writer stays possible while this map lives, as in NumPy (parity QA-39).
            var fs = NDFileShare.Open(path, fileAccess);
            MemoryMappedFile mmf = null;
            MemoryMappedViewAccessor view = null;
            bool transferred = false;
            try
            {
                FormatVersion version = ReadMagic(fs);
                CheckVersion(version);
                HeaderData header = ReadArrayHeader(fs, version, maxHeaderSize);
                long dataOffset = fs.Position;

                // A memmap is a zero-copy reinterpretation of the file bytes, so anything NumSharp
                // transforms on a normal read cannot be mapped. NumPy maps these with a byte-swapped /
                // wider dtype; NumSharp has no such dtype, so it says so plainly rather than silently
                // handing back a non-shared copy.
                if (header.Dtype.HasObject)
                    throw new ValueError("Array can't be memory-mapped: Python objects in dtype.");
                if (header.Dtype.NeedsSwap)
                    throw new NotSupportedException(
                        "Big-endian .npy files cannot be memory-mapped: NumSharp byte-swaps to native on read, " +
                        "which a zero-copy view rules out. Load without mmap_mode.");
                if (header.Dtype.Conversion != ElementConversion.None)
                {
                    // complex64 is the one dtype whose file width differs from its NumSharp width.
                    throw new NotSupportedException(
                        "'<c8' (complex64) is stored at a different width than its NumSharp type and is converted on read, " +
                        "so it cannot be memory-mapped. Load without mmap_mode.");
                }
                foreach (long dim in header.Shape)
                    if (dim < 0)
                        throw new FormatException("negative dimensions are not allowed");

                long count = header.Count;
                if (count == 0)
                {
                    // No element bytes to point at — return a plain empty array and drop the handle.
                    fs.Dispose();
                    transferred = true;
                    var empty = header.Dtype.Allocate(new Shape(header.Shape, copy: false));
                    // NumPy's memmap reports owndata=False in EVERY mode (its base is the mmap object).
                    empty.Storage.ExternalBase = true;
                    empty.Storage.OnReshaped(); // drop the allocating ctor's OWNDATA bit
                    if (!writeable)
                    {
                        // NumPy refuses setflags(write=True) on an 'r' memmap even when it is empty
                        // (its mmap base has no writable buffer) — mark it so ours refuses too.
                        empty.Storage.WriteProtected = true;
                        empty.Storage.SetShapeUnsafe(empty.Shape.WithFlags(flagsToClear: ArrayFlags.WRITEABLE));
                    }
                    return empty;
                }

                // capacity 0 maps the whole file from 0 — CreateViewAccessor(0,0) then gives PointerOffset==0,
                // and we index past the 64-byte-aligned header ourselves (see MapAndWrap).
                mmf = MemoryMappedFile.CreateFromFile(fs, null, 0, mapAccess, HandleInheritability.None, leaveOpen: false);
                view = mmf.CreateViewAccessor(0, 0, mapAccess);

                NDArray nd = MapAndWrap(header, view, mmf, dataOffset, count, writeable);
                transferred = true; // the NDArray's block now owns view + mmf (+ fs, via leaveOpen:false)
                return nd;
            }
            finally
            {
                if (!transferred)
                {
                    view?.Dispose();
                    if (mmf != null) mmf.Dispose(); // disposes fs too (leaveOpen: false)
                    else fs?.Dispose();
                }
            }
        }

        // Resolve NumPy's eight mmap spellings to a numpy.memmap file mode ("r"/"r+"/"c"), reproducing the
        // errors np.load actually raises. open_memmap routes on `'w' in mode` BEFORE memmap's alias table,
        // so every alias containing the letter 'w' (write, copyonwrite, readwrite) misroutes into the
        // shape-less create branch and dies there; only the no-'w' spellings reach memmap and alias cleanly.
        // We match the errors but — unlike NumPy's 'w+', which opens 'w+b' and TRUNCATES the file before
        // failing — decline to reproduce that data loss: the exception is identical, the file is untouched.
        private static string ResolveMmapMode(string mode)
        {
            if (mode == null) throw new ArgumentNullException(nameof(mode));

            if (mode.IndexOf('w') >= 0)
            {
                if (mode == "w+")
                    throw new TypeError("object of type 'NoneType' has no len()");
                throw new ValueError($"invalid mode: '{mode}b'");
            }

            switch (mode)
            {
                case "readonly": return "r";
                case "r":
                case "c":
                case "r+": return mode;
                default:
                    throw new ValueError(
                        "mode must be one of ['r', 'c', 'r+', 'w+', 'readonly', 'copyonwrite', 'readwrite', 'write'] " +
                        $"(got '{mode}')");
            }
        }

        private static (FileAccess fileAccess, MemoryMappedFileAccess mapAccess, bool writeable) MmapAccess(string fileMode)
        {
            switch (fileMode)
            {
                case "r":  return (FileAccess.Read,      MemoryMappedFileAccess.Read,        false);
                case "r+": return (FileAccess.ReadWrite, MemoryMappedFileAccess.ReadWrite,   true);
                case "c":  return (FileAccess.Read,      MemoryMappedFileAccess.CopyOnWrite, true);
                default:   throw new InvalidOperationException($"unreachable mmap file mode '{fileMode}'");
            }
        }

        /// <summary>
        ///     Acquires the mapping's pointer, wraps it in an array whose release closes the whole mapping, and applies the
        ///     Fortran order and read-only state exactly as <see cref="ReadArray"/> does.
        /// </summary>
        /// <param name="header">The file's header.</param>
        /// <param name="view">The mapping's view, closed with the array.</param>
        /// <param name="mmf">The mapping, closed with the array (and the file with it).</param>
        /// <param name="dataOffset">The first data byte, from the view's start.</param>
        /// <param name="count">The element count.</param>
        /// <param name="writeable">False for a read-only mode.</param>
        /// <returns>The mapped array: the mapping's only holder, so disposing it closes the file, and dropping it leaves that to a
        ///     garbage collection.</returns>
        /// <exception cref="NotSupportedException">A dtype that cannot be mapped.</exception>
        /// <remarks>Scoped by <c>[NDScoped]</c>: a Fortran-ordered file is mapped flat, reshaped and transposed, and the first two
        ///     arrays are released on return; left alone they would hold the file open past the caller's
        ///     <c>Dispose</c>.</remarks>
        [NDScoped]
        private static unsafe NDArray MapAndWrap(HeaderData header, MemoryMappedViewAccessor view,
                                                 MemoryMappedFile mmf, long dataOffset, long count, bool writeable)
        {
            byte* basePtr = null;
            view.SafeMemoryMappedViewHandle.AcquirePointer(ref basePtr);
            byte* dataPtr = basePtr + view.PointerOffset + dataOffset;

            // The External-allocation block calls this back exactly once — when the last array over it is
            // disposed, or by the block's own finalizer once none is reachable — the same point a normal owned
            // block is freed. That is why the map, view and file outlive OpenMemmap and die with the array.
            MemoryMappedViewAccessor capturedView = view;
            MemoryMappedFile capturedMmf = mmf;
            Action free = () =>
            {
                capturedView.SafeMemoryMappedViewHandle.ReleasePointer();
                capturedView.Dispose();
                capturedMmf.Dispose(); // disposes the FileStream too (leaveOpen: false)
            };

            // A string file's elements are its descriptor's width: the mapped bytes become a string slice of that
            // descriptor (the lane alone cannot size them); every other dtype wraps a typed block.
            Shape mappedShape = new(header.Shape, copy: false);
            NDArray nd = header.Dtype.TypeCode == NPTypeCode.String
                ? WrapMappedStrings(header.Dtype.Descr, dataPtr, count, free, mappedShape)
                : WrapMappedBlock(header.Dtype.TypeCode, dataPtr, count, free, mappedShape);
            if (header.Dtype.Descr?.Meta is DatetimeDTypeMeta)
                nd.Storage.AdoptLaneSharingDescr(header.Dtype.Descr);

            // The mapped memory belongs to the file mapping, not the array — NumPy's memmap has the mmap
            // object as its (non-array) base and reports owndata=False in EVERY mode ('r'/'r+'/'c').
            nd.Storage.ExternalBase = true;
            nd.Storage.OnReshaped(); // drop the wrap ctor's OWNDATA bit ('r+'/'c' take no later shape swap)

            // 'r'/'readonly' → non-writeable, applied to the WRAP storage (the owner) BEFORE any view is
            // taken: the F-order reshape/transpose below then inherit read-onlyness from it, and
            // setflags(write: true) refuses both the owner (WriteProtected — NumPy's non-writable mmap
            // buffer base) and every view of it (base non-writeable). Clearing only the FINAL view's
            // shape would leave the wrap storage writeable underneath it, and the base-chain re-enable
            // rule would then let a write reach PROT_READ pages.
            if (!writeable)
            {
                nd.Storage.WriteProtected = true;
                nd.Storage.SetShapeUnsafe(nd.Shape.WithFlags(flagsToClear: ArrayFlags.WRITEABLE));
            }

            // The file holds F-order data: interpret the flat bytes with the reversed shape, then transpose
            // — NumPy's `array.reshape(shape[::-1]).transpose()`. The transpose is a zero-copy view, so the
            // result still shares the mapped memory.
            if (header.FortranOrder && header.Shape.Length > 1)
            {
                var reversed = new long[header.Shape.Length];
                for (int i = 0; i < header.Shape.Length; i++)
                    reversed[i] = header.Shape[header.Shape.Length - 1 - i];
                nd = nd.reshape(new Shape(reversed, copy: false)).T;
            }

            // Defensive: the wrap-storage clear above already propagates through reshape/transpose.
            if (!writeable && nd.Shape.IsWriteable)
                nd.Storage.SetShapeUnsafe(nd.Shape.WithFlags(flagsToClear: ArrayFlags.WRITEABLE));

            return nd;
        }

        /// <summary>
        ///     Wraps mapped file bytes as a fixed-width string array of <paramref name="descr"/> — the string twin of
        ///     <see cref="WrapMappedBlock"/>: the bytes are the elements (no copy), released through
        ///     <paramref name="free"/> with the last array over them.
        /// </summary>
        /// <param name="descr">The file's sized, native string descriptor.</param>
        /// <param name="dataPtr">The first data byte.</param>
        /// <param name="count">The element count.</param>
        /// <param name="free">Releases the mapping (called once, by the block).</param>
        /// <param name="shape">The array's dimensions.</param>
        /// <returns>The mapped string array.</returns>
        private static unsafe NDArray WrapMappedStrings(DType descr, byte* dataPtr, long count, Action free, Shape shape)
        {
            var block = new UnmanagedMemoryBlock<byte>(dataPtr, count * descr.itemsize, free);
            return new NDArray(new Backends.UnmanagedStorage(new StringArraySlice(new ArraySlice<byte>(block), descr), shape));
        }

        // Type-dispatch to a typed block over the mapped pointer. complex64 (`<c8`) never reaches here — it is
        // rejected in OpenMemmap because its file width differs from NumSharp's; strings go to WrapMappedStrings.
        private static unsafe NDArray WrapMappedBlock(NPTypeCode typeCode, void* dataPtr, long count, Action free, Shape shape)
        {
            switch (typeCode)
            {
                case NPTypeCode.Boolean: return WrapAs<bool>(dataPtr, count, free, shape);
                case NPTypeCode.SByte:   return WrapAs<sbyte>(dataPtr, count, free, shape);
                case NPTypeCode.Byte:    return WrapAs<byte>(dataPtr, count, free, shape);
                case NPTypeCode.Int16:   return WrapAs<short>(dataPtr, count, free, shape);
                case NPTypeCode.UInt16:  return WrapAs<ushort>(dataPtr, count, free, shape);
                case NPTypeCode.Int32:   return WrapAs<int>(dataPtr, count, free, shape);
                case NPTypeCode.UInt32:  return WrapAs<uint>(dataPtr, count, free, shape);
                case NPTypeCode.Int64:   return WrapAs<long>(dataPtr, count, free, shape);
                case NPTypeCode.UInt64:  return WrapAs<ulong>(dataPtr, count, free, shape);
                case NPTypeCode.Half:    return WrapAs<Half>(dataPtr, count, free, shape);
                case NPTypeCode.Single:  return WrapAs<float>(dataPtr, count, free, shape);
                case NPTypeCode.Double:  return WrapAs<double>(dataPtr, count, free, shape);
                case NPTypeCode.DateTime64: return WrapAs<DateTime64Value>(dataPtr, count, free, shape);
                case NPTypeCode.TimeDelta64: return WrapAs<TimeDelta64Value>(dataPtr, count, free, shape);
                case NPTypeCode.Complex: return WrapAs<System.Numerics.Complex>(dataPtr, count, free, shape);
                default:
                    throw new NotSupportedException($"{typeCode} cannot be memory-mapped.");
            }
        }

        private static unsafe NDArray WrapAs<T>(void* dataPtr, long count, Action free, Shape shape) where T : unmanaged
        {
            var block = new UnmanagedMemoryBlock<T>((T*)dataPtr, count, free);
            return new NDArray(new ArraySlice<T>(block), shape);
        }

        #endregion

        #region Stream helpers

        /// <summary>
        ///     Read exactly <paramref name="count"/> bytes — NumPy's <c>_read_bytes()</c>.
        /// </summary>
        /// <remarks>
        ///     <paramref name="count"/> is attacker-controlled — it is the length field straight out of
        ///     the file, so a 28-byte file can claim a 4 GB header — and is therefore never handed to the
        ///     allocator. A seekable stream states exactly how many bytes remain, which is a hard upper
        ///     bound on what any claim can deliver; otherwise the buffer starts small and doubles as the
        ///     bytes actually arrive. Python's <c>fp.read(n)</c> has the same property, which is why
        ///     NumPy rejects such a file in ~2 KB instead of reserving the claim. The message still
        ///     reports the CLAIMED size, exactly as NumPy's does.
        /// </remarks>
        /// <exception cref="FormatException">The stream ended early.</exception>
        /// <summary>
        ///     Reads exactly <paramref name="count"/> bytes, allocating no more than the stream can still deliver (a length
        ///     field is attacker-controlled: a 28-byte file can claim a 4 GB header).
        /// </summary>
        /// <param name="stream">The stream.</param>
        /// <param name="count">The byte count.</param>
        /// <param name="what">What is being read, for the EOF text.</param>
        /// <returns>The bytes.</returns>
        /// <exception cref="FormatException">The stream ends first.</exception>
        private static byte[] ReadBytes(Stream stream, long count, string what)
        {
            if (count == 0)
                return Array.Empty<byte>();

            // What could plausibly be delivered — never more than what is really left.
            long plausible = count;
            if (stream.CanSeek)
                plausible = Math.Min(plausible, Math.Max(0L, stream.Length - stream.Position));

            // A well-formed header (~118 bytes) lands here exactly sized, in one allocation.
            var buffer = new byte[Math.Clamp(plausible, 1, BufferSize)];
            long total = 0;

            while (total < count)
            {
                if (total == buffer.Length)
                {
                    // Only grow once the bytes we already hold prove the claim is being honored.
                    long next = Math.Min(count, Math.Min(buffer.Length * 2L, int.MaxValue));
                    if (next == buffer.Length)
                        break;
                    Array.Resize(ref buffer, (int)next);
                }

                int got = stream.Read(buffer, (int)total, (int)Math.Min(count - total, buffer.Length - total));
                if (got == 0)
                    break; // EOF — Stream.Read only returns 0 at the end
                total += got;
            }

            if (total != count)
                throw new FormatException(string.Create(CultureInfo.InvariantCulture, $"EOF: reading {what}, expected {count} bytes got {total}"));

            if (buffer.Length != total)
                Array.Resize(ref buffer, (int)total);
            return buffer;
        }

        // Loop until the buffer is full or the stream ends: Stream.Read may legally return fewer bytes
        // than asked for, and ZipExtFile routinely does.
        private static int ReadInto(Stream stream, byte[] buffer, int count)
        {
            int total = 0;
            while (total < count)
            {
                int read = stream.Read(buffer, total, count - total);
                if (read == 0) break; // EOF
                total += read;
            }
            return total;
        }

        /// <summary>Whether the stream begins with the .npy magic. The position is restored.</summary>
        public static bool IsNpyFile(Stream stream) => StartsWith(stream, MagicPrefix);

        /// <summary>Whether the stream begins with a ZIP signature — a .npz. The position is restored.</summary>
        public static bool IsNpzFile(Stream stream) => StartsWith(stream, ZipPrefix) || StartsWith(stream, ZipSuffix);

        private static bool StartsWith(Stream stream, ReadOnlySpan<byte> prefix)
        {
            if (stream == null) throw new ArgumentNullException(nameof(stream));
            if (!stream.CanSeek) throw new ArgumentException("Stream must be seekable to detect its type.", nameof(stream));

            long pos = stream.Position;
            try
            {
                Span<byte> head = stackalloc byte[8];
                head = head.Slice(0, prefix.Length);
                int got = 0;
                while (got < prefix.Length)
                {
                    int read = stream.Read(head.Slice(got));
                    if (read == 0) break;
                    got += read;
                }
                return got == prefix.Length && head.SequenceEqual(prefix);
            }
            finally
            {
                stream.Position = pos;
            }
        }

        #endregion
    }
}
