using System;
using System.Collections;
using System.Runtime.CompilerServices;

namespace NumSharp
{
    public partial class NDArray
    {
        [NDScopedCovered]
        internal static PreparedIndex PrepareUfuncAtIndex(Shape shape, object indices)
        {
            object[] entries;
            if (indices is ITuple tuple)
            {
                entries = new object[tuple.Length];
                for (int i = 0; i < entries.Length; i++)
                    entries[i] = tuple[i];
            }
            else if (indices is string notation && notation.Contains(','))
            {
                Slice[] slices = Slice.ParseSlices(notation);
                entries = new object[slices.Length];
                System.Array.Copy(slices, entries, slices.Length);
            }
            else
                entries = [indices];

            for (int i = 0; i < entries.Length; i++)
            {
                object entry = entries[i];
                if (entry is null)
                {
                    entries[i] = Slice.NewAxis;
                    continue;
                }
                if ((entry is ulong unsigned && unsigned > long.MaxValue) ||
                    (entry is nuint native && (ulong)native > long.MaxValue))
                    throw new OverflowError("int too big to convert");
                if (entry is not (IEnumerable or ITuple) || entry is string || entry is NDArray)
                    continue;
                Type type = entry.GetType();
                if (type == typeof(int[]) || type == typeof(long[]))
                    continue;
                NDArray index = asanyarray(entry, null, 'K');
                if (index.typecode != NPTypeCode.Boolean && !IsIntegerArrayType(index.typecode))
                {
                    if (index.size != 0)
                        throw new IndexError(InvalidIndexMessage);
                    index = ForOverwrite(DType.Int64, new Shape(index.Shape.dimensions, copy: false));
                }
                entries[i] = index;
            }
            try
            {
                return PrepareIndex(shape, NormalizeIndexInputs(entries), scanFancyBounds: false, allowFullBoolean: false);
            }
            catch (OverflowException)
            {
                throw new OverflowError("int too big to convert");
            }
        }
    }
}
