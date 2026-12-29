namespace NumSharp
{
    public static partial class np
    {
        /// <summary>Read structured records from the matches of a regular expression.</summary>
        /// <param name="file">A path, open text reader or binary stream.</param>
        /// <param name="regexp">A pattern string, byte pattern or compiled .NET regular expression.</param>
        /// <param name="dtype">The structured dtype of the returned array.</param>
        /// <param name="encoding">The text encoding for path inputs. Open streams are interpreted as bytes.</param>
        public static NDArray fromregex(object file, object regexp, DType dtype, string encoding = null)
            => IO.FromRegexIO.Read(file, regexp, dtype, encoding);
    }
}
