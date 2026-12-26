using System;
using System.Globalization;
using System.Linq;
using System.Text;
using NumSharp.Backends;
using NumSharp.Backends.Printing;

namespace NumSharp
{
    public partial class NDArray
    {
        /// <summary>
        ///     Returns the NumPy <c>str()</c> representation of this array
        ///     (equivalent to <c>np.array_str</c>), e.g. <c>[1 2 3]</c>.
        /// </summary>
        /// <remarks>
        ///     Matches NumPy 2.4.2 exactly: space separators, decimal-point alignment for floats,
        ///     summarization at <see cref="PrintOptions.threshold"/>, and line wrapping at
        ///     <see cref="PrintOptions.linewidth"/>. Use <see cref="ToString(bool)"/> with
        ///     <c>flat: true</c> for the <c>repr()</c> form (<c>array([1, 2, 3], dtype=…)</c>).
        /// </remarks>
        public override string ToString()
        {
            return ToString(flat: false);
        }

        /// <summary>
        ///     Returns the array as a string. When <paramref name="flat"/> is <c>false</c> this is the
        ///     NumPy <c>str()</c> form (<c>np.array_str</c>); when <c>true</c> it is the NumPy
        ///     <c>repr()</c> form (<c>np.array_repr</c>, i.e. <c>array([…], dtype=…)</c>).
        /// </summary>
        public string ToString(bool flat)
        {
            // NumSharp's Char dtype is used for string storage and has no NumPy equivalent; keep the
            // legacy string-oriented rendering for it so the string APIs are unaffected.
            if (typecode == NPTypeCode.Char)
                return LegacyCharToString(flat);

            var opts = PrintOptions.Current;
            return flat ? ArrayFormatter.ArrayRepr(this, opts) : ArrayFormatter.ArrayStr(this, opts);
        }

        /// <summary>
        ///     The class name NumPy's <c>repr()</c> prints before the opening parenthesis: <c>array</c> for an
        ///     <c>ndarray</c>, the subclass name for a subclass (<c>type(arr).__name__</c> in
        ///     <c>_array_repr_implementation</c>). Override it in a subclass that NumPy prints under another name;
        ///     the continuation lines and a wrapped <c>dtype=</c> suffix are aligned to this name's length, so it
        ///     changes the layout of the whole repr, not the first word alone.
        /// </summary>
        /// <returns>The name without the parenthesis. Never <c>null</c> or empty.</returns>
        /// <remarks>A subclass declared outside NumSharp.dll overrides it as <c>protected override</c>; NumPy prints a
        ///     user subclass under its own <c>__name__</c>, which is what such an override should return.</remarks>
        protected internal virtual string ReprClassName => "array";

        #region legacy char/string rendering

        private string LegacyCharToString(bool flat)
        {
            var s = new StringBuilder();
            if (this.Shape.dimensions.Length == 0)
            {
                s.Append(string.Create(CultureInfo.InvariantCulture, $"{Storage.GetAtIndex(0)}"));
            }
            else if (this.Shape.dimensions.Length == 1)
            {
                s.Append(string.Join("", GetData<char>()));
            }
            else
            {
                if (flat)
                    s.Append("array(");
                PrettyPrintChar(s, flat);
                if (flat)
                    s.Append(")");
            }

            return s.ToString();
        }

        /// <summary>
        ///     Writes a char array as nested brackets, the last axis as one quoted run of characters: the text NumSharp has
        ///     always printed for its Char dtype, which has no NumPy counterpart.
        /// </summary>
        /// <param name="s">The text built so far; the array's own is appended.</param>
        /// <param name="flat">True puts the rows on one line (the <c>repr</c> form), false starts a line per row.</param>
        /// <remarks>It calls itself once per row on a view of that row, and disposes the view.</remarks>
        private void PrettyPrintChar(StringBuilder s, bool flat = false)
        {
            if (Shape.IsScalar)
            {
                s.Append($"{Storage.GetAtIndex(0)}");
                return;
            }

            if (this.size == 0)
            {
                s.Append("[]");
                return;
            }

            if (this.Shape.dimensions.Length == 1)
            {
                s.Append("[");
                s.Append("\"");
                for (long i = 0; i < this.size; i++)
                    s.Append((char)GetAtIndex(i));
                s.Append("\"");
                s.Append("]");
                return;
            }

            var size = this.Shape.dimensions[0];
            s.Append("[");

            for (long i = 0; i < size; i++)
            {
                // One view per row, each holding a counted reference on the buffer: released before the next one.
                using var n_minus_one_dim_slice = this[i];
                n_minus_one_dim_slice.PrettyPrintChar(s, flat);
                if (i < size - 1)
                {
                    if (flat)
                        s.Append(", ");
                    else
                    {
                        s.Append(",");
                        s.AppendLine();
                    }
                }
            }

            s.Append("]");
        }

        #endregion
    }
}
