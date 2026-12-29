using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using NumSharp.IO;

namespace NumSharp
{
    public static partial class np
    {
        /// <summary>Reads delimited or fixed-width text, applying column converters and missing-value rules.</summary>
        /// <param name="fname">A path, open reader or stream, or a sequence of text lines.</param>
        /// <param name="dtype">The result dtype. Null infers the dtype from the text.</param>
        /// <param name="comments">The comment marker. Null disables comments.</param>
        /// <param name="delimiter">An explicit separator, one field width, or a sequence of field widths.
        /// Null splits on whitespace.</param>
        /// <param name="converters">A dictionary mapping file columns to <see cref="Func{String,Object}"/>.</param>
        /// <param name="missing_values">Additional markers for the mask, specified globally or by column.</param>
        /// <param name="filling_values">Fallback values for fields the converter cannot parse, globally or by column.</param>
        /// <param name="usecols">A column or sequence of columns to read by index or name. Negative indices count from the end.</param>
        /// <param name="names">True reads the first relevant line as the header. A string or sequence supplies field names.</param>
        /// <param name="unpack">Returns separate field arrays for structured data. Native fields can share their record buffer
        /// when the byte strides fit the field width. Other fields are copied using the native scalar byte order.</param>
        /// <param name="usemask">Return an <see cref="NDMaskedArray"/> carrying a mask for missing fields.</param>
        /// <returns>An <see cref="NDArray"/> or <see cref="NDMaskedArray"/>, or an array of fields when unpacking multiple fields.</returns>
        public static object genfromtxt(object fname,
            [Optional, DefaultParameterValue("float64")] object dtype,
            [Optional, DefaultParameterValue("#")] string comments,
            object delimiter = null, int skip_header = 0, int skip_footer = 0, object converters = null,
            object missing_values = null, object filling_values = null, object usecols = null,
            object names = null, object excludelist = null, string deletechars = null, string replace_space = "_",
            bool autostrip = false, object case_sensitive = null, string defaultfmt = "f%i",
            bool unpack = false, bool usemask = false, bool loose = true, bool invalid_raise = true,
            int? max_rows = null, string encoding = null, int ndmin = 0)
        {
            if (ndmin is < 0 or > 2)
                throw new ValueError(FormattableString.Invariant($"Illegal value of ndmin keyword: {ndmin}"));
            if (max_rows is not null && skip_footer != 0)
                throw new ValueError("The keywords 'skip_footer' and 'max_rows' can not be specified at the same time.");
            if (max_rows is < 1)
                throw new ValueError("'max_rows' must be at least 1.");
            string codec = encoding == "bytes" ? null : encoding;
            using LoadTxtLineReader source = fname switch
            {
                string path => OpenGenFromTxtPath(path, codec),
                FileInfo file => OpenGenFromTxtPath(file.FullName, codec),
                TextReader reader => new LoadTxtTextLineReader(reader),
                Stream stream => new LoadTxtByteLineReader(stream, TextIOCodec.Resolve(codec, TextIOCodec.Latin1, CodecLookupContext.Decode)),
                IEnumerable<string> lines => new LoadTxtSequenceLineReader(lines),
                _ => throw new TypeError("fname must be a string, a filehandle, a sequence of strings,\n" +
                    $"or an iterator of strings. Got <class '{Backends.Strings.NDPyObject.TypeName(fname)}'> instead.")
            };
            return GenFromTxtReader.Read(source, dtype, new GenFromTxtLineSplitter(delimiter, comments, autostrip),
                skip_header, skip_footer, converters, missing_values, filling_values, usecols,
                names, excludelist, deletechars, replace_space, case_sensitive, defaultfmt, unpack, usemask,
                loose, invalid_raise, max_rows, encoding == "bytes", ndmin);
        }

        private static LoadTxtFileLineReader OpenGenFromTxtPath(string path, string encoding)
        {
            string found = PyDataSource.FindFile(path) ?? throw new FileNotFoundError($"{path} not found.");
            Stream raw = PyDataSource.OpenRead(found);
            try
            {
                TextIOCodec codec = TextIOCodec.Resolve(encoding, TextIOCodec.Utf8, CodecLookupContext.Open);
                return new LoadTxtFileLineReader(new LoadTxtTextFile(raw, codec));
            }
            catch
            {
                raw.Dispose();
                throw;
            }
        }
    }
}
