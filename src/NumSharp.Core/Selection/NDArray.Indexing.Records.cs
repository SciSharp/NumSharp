namespace NumSharp
{
    public partial class NDArray
    {
        [NDScopedCovered]
        internal PreparedIndex? PrepareRecordIndex(object index, out Shape selection)
            => PrepareRecordIndex(index, out selection, freeze: false, secondTarget: null, out _);

        [NDScopedCovered]
        internal PreparedIndex? PrepareRecordIndex(object index, out Shape selection, bool freeze, NDArray secondTarget,
            out bool ownerOverlapsIndex)
        {
            object[] entries = StoreIndexEntries(ItemKey(index));
            ownerOverlapsIndex = false;
            if (freeze)
            {
                object[] frozen = null;
                for (int i = 0; i < entries.Length; i++)
                {
                    if (entries[i] is not NDArray array)
                        continue;
                    bool overlapsOwner = np.may_share_memory(this, array);
                    ownerOverlapsIndex |= overlapsOwner;
                    if (overlapsOwner || secondTarget is not null && np.may_share_memory(secondTarget, array))
                    {
                        frozen ??= (object[])entries.Clone();
                        frozen[i] = array.copy('K');
                    }
                }
                entries = frozen ?? entries;
            }
            PreparedIndex prepared = PrepareIndex(Shape, entries, allowFullBoolean: false);
            selection = default;
            if ((prepared.Flags & IndexType.Fancy) == 0)
                return null;

            long[] dimensions = MapIterResultDims(Shape, prepared, out int fancyStart);
            long[] strides = new long[dimensions.Length];
            int fancyEnd = fancyStart + prepared.FancyNdim;
            bool keepFortran = Shape.IsFContiguous && !Shape.IsContiguous;
            long stride = 1;
            for (int i = 0; i < dimensions.Length; i++)
            {
                int axis = keepFortran ? i : dimensions.Length - 1 - i;
                if (axis >= fancyStart && axis < fancyEnd)
                    continue;
                strides[axis] = stride;
                stride = checked(stride * dimensions[axis]);
            }
            for (int axis = fancyEnd - 1; axis >= fancyStart; axis--)
            {
                strides[axis] = stride;
                stride = checked(stride * dimensions[axis]);
            }
            selection = new Shape(dimensions, strides, offset: 0, bufferSize: stride);
            return prepared;
        }
    }
}
