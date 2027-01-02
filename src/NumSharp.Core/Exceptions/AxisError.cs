using System;
using System.Globalization;

namespace NumSharp
{
    /// <summary>
    ///     NumPy-compatible AxisError exception.
    ///     Raised when an axis argument is out of bounds for the array's dimensions.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     Mirrors <c>numpy.exceptions.AxisError</c>. Its text is NumPy's <c>AxisError.__str__</c>:
    ///     <c>"axis {axis} is out of bounds for array of dimension {ndim}"</c>, preceded by <c>"{msg_prefix}: "</c> when
    ///     the raising function names the argument (<c>np.moveaxis</c>'s <c>source</c> / <c>destination</c>,
    ///     <c>np.swapaxes</c>' <c>axis1</c> / <c>axis2</c>, <c>np.cross</c>' <c>axisa</c>, <c>np.average</c>'s
    ///     <c>axis</c>). NumPy raises it from <c>normalize_axis_index</c> (C: <c>check_and_adjust_axis_msg</c>), so every
    ///     NumSharp function that normalizes an axis raises it through
    ///     <see cref="Shape.check_and_adjust_axis(int, int, string)"/>.
    ///     </para>
    ///     <para>
    ///     It derives from <see cref="ArgumentOutOfRangeException"/>, so a handler written for
    ///     <see cref="ArgumentOutOfRangeException"/> or <see cref="ArgumentException"/> still catches it. The .NET base
    ///     appends <c>" (Parameter '…')"</c> and an <c>"Actual value was …"</c> line to <see cref="Exception.Message"/>;
    ///     NumPy's text is the part before them. The axis reaches that line as invariant TEXT
    ///     (<see cref="ArgumentOutOfRangeException.ActualValue"/> is the string <c>"-3"</c>, <see cref="Axis"/> the
    ///     number): the base formats a number with the current culture, which made the line read <c>؜-3</c> under ar-SA
    ///     and <c>−3</c> under sv-SE (parity QA-41).
    ///     </para>
    /// </remarks>
    public class AxisError : ArgumentOutOfRangeException, INumSharpException
    {
        private readonly string _messageOrPrefix;

        /// <summary>The axis as the caller gave it (negative values are not wrapped); 0 for a message-only error.</summary>
        public int Axis => axis.GetValueOrDefault();

        /// <summary>The rank the axis was checked against; 0 for a message-only error.</summary>
        public int NDim => ndim.GetValueOrDefault();

        /// <summary>The original axis, or null for a message-only error.</summary>
        public int? axis { get; set; }

        /// <summary>The rank, or null for a message-only error.</summary>
        public int? ndim { get; set; }

        /// <summary>Returns the message as NumPy formats it.</summary>
        public string __str__()
        {
            if (axis is int dimension && ndim is int rank)
                return Format(dimension, rank, _messageOrPrefix);
            if (axis is null && ndim is null)
                return _messageOrPrefix;
            return Format(axis ?? (object)"None", ndim ?? (object)"None", _messageOrPrefix);
        }

        /// <summary>
        ///     NumPy's <c>AxisError(axis, ndim)</c>: <c>"axis {axis} is out of bounds for array of dimension {ndim}"</c>.
        /// </summary>
        /// <param name="axis">The axis as the caller gave it.</param>
        /// <param name="ndim">The rank it was checked against.</param>
        public AxisError(int axis, int ndim)
            : this(axis, ndim, null)
        {
        }

        /// <summary>
        ///     NumPy's <c>AxisError(axis, ndim, msg_prefix)</c>: the out-of-bounds text preceded by
        ///     <c>"{msgPrefix}: "</c>, as NumPy raises it for a named argument.
        /// </summary>
        /// <param name="axis">The axis as the caller gave it.</param>
        /// <param name="ndim">The rank it was checked against.</param>
        /// <param name="msgPrefix">The argument name NumPy puts in front of the text (<c>"source"</c>, <c>"axis1"</c>),
        ///     or <c>null</c> for none. It is also the exception's <see cref="ArgumentException.ParamName"/>
        ///     (<c>"axis"</c> without a prefix).</param>
        /// <remarks>
        ///     An empty prefix is not the same as none: NumPy tests <c>msg_prefix is not None</c>, so <c>""</c> gives
        ///     <c>": axis 5 is …"</c>, which this constructor reproduces.
        /// </remarks>
        public AxisError(int axis, int ndim, string msgPrefix)
            : base(string.IsNullOrEmpty(msgPrefix) ? "axis" : msgPrefix, axis.ToString(CultureInfo.InvariantCulture), Format(axis, ndim, msgPrefix))
        {
            this.axis = axis;
            this.ndim = ndim;
            _messageOrPrefix = msgPrefix;
        }

        /// <summary>
        ///     NumPy's message-only <c>AxisError(msg)</c> (for example np.rollaxis' <c>"'start' arg requires … but … was
        ///     passed in"</c>): the text is <paramref name="message"/> verbatim.
        /// </summary>
        /// <param name="message">The whole text.</param>
        public AxisError(string message) : base("axis", message) => _messageOrPrefix = message;

        /// <summary>
        ///     NumPy's message-only <c>AxisError(msg)</c> with the exception that caused it (Python's <c>raise AxisError(msg)
        ///     from innerException</c>): the text is <paramref name="message"/> verbatim and <see cref="Axis"/> /
        ///     <see cref="NDim"/> are 0.
        /// </summary>
        /// <param name="message">The whole text.</param>
        /// <param name="innerException">The exception that led to this one, or null for none.</param>
        /// <remarks>Footgun: unlike <see cref="AxisError(string)"/>, <see cref="Exception.Message"/> carries no
        ///     <c>" (Parameter 'axis')"</c> suffix and <see cref="ArgumentException.ParamName"/> is null, because the
        ///     .NET base has no constructor that takes a parameter name together with an inner exception. The text is then
        ///     NumPy's alone.</remarks>
        public AxisError(string message, Exception innerException) : base(message, innerException) => _messageOrPrefix = message;

        /// <summary>
        ///     An AxisError with no text: an empty <see cref="Exception.Message"/> (the parameterless form .NET
        ///     serialization and reflection expect; Python's <c>AxisError</c> requires an axis, and its other errors'
        ///     bare form reads <c>''</c>).
        /// </summary>
        /// <remarks>Not .NET's <see cref="ArgumentOutOfRangeException"/> default, "Specified argument was out of the range
        ///     of valid values.", which no NumPy error prints.</remarks>
        public AxisError() : base(null, string.Empty) => _messageOrPrefix = string.Empty;

        /// <summary>NumPy's <c>AxisError.__str__</c> for an axis and a rank: the prefix (when given), then the bounds text.</summary>
        /// <param name="axis">The axis as the caller gave it.</param>
        /// <param name="ndim">The rank.</param>
        /// <param name="msgPrefix">The argument name, or <c>null</c>.</param>
        /// <returns>The message text.</returns>
        private static string Format<TAxis, TRank>(TAxis axis, TRank ndim, string msgPrefix)
        {
            string text = string.Create(CultureInfo.InvariantCulture, $"axis {axis} is out of bounds for array of dimension {ndim}");
            return msgPrefix is null ? text : $"{msgPrefix}: {text}";
        }
    }
}
