using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using NumSharp.Backends;
using NumSharp.Backends.Strings;
using NumSharp.Backends.Unmanaged;
using NumSharp.Generic;

namespace NumSharp
{
    public partial class NDArray
    {
        /// <summary>Returns a managed recipe for NumPy's legacy ndarray or scalar reconstruction.</summary>
        public NDArrayPickleReduction __reduce__()
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            DType descriptor = dtype;
            if (IsPickleScalar)
                return new NDArrayPickleReduction(this is NDRecord ? typeof(NDRecord) : descriptor.type,
                    descriptor, tobytes());
            bool fortran = Shape.IsFContiguous && !Shape.IsContiguous;
            object payload;
            if (descriptor.hasobject)
            {
                object[] items = new object[size];
                for (long index = 0; index < items.LongLength; index++)
                    items[index] = GetAtIndex(index);
                payload = items;
            }
            else
            {
                using np.MemoryView bytes = new(this, this, (int)BufferFlags.Strides, scalar: false);
                payload = bytes.tobytes(fortran ? "F" : "C");
            }
            return new NDArrayPickleReduction(PickleArrayType(), new NDArrayPickleState(
                1, shape, descriptor, fortran, payload, ownsDimensions: true));
        }

        /// <summary>
        /// Returns the legacy recipe or a disposable protocol-5 recipe holding the original bytes.
        /// </summary>
        public NDArrayPickleReduction __reduce_ex__(int protocol)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            DType descriptor = dtype;
            if (protocol < 5 || IsPickleScalar || descriptor.hasobject || descriptor.itemsize == 0 || PickleArrayType() != typeof(NDArray))
                return __reduce__();
            if (Shape.IsContiguous)
                return TryBufferReduction(this, shape, 'C', null) ?? __reduce__();
            if (Shape.IsFContiguous)
            {
                using NDArray transposed = T;
                return TryBufferReduction(transposed, shape, 'F', null) ?? __reduce__();
            }

            int[] axes = PickleAxisOrder(Shape.strides);
            using NDArray dense = transpose(axes);
            if (!dense.Shape.IsContiguous)
                return __reduce__();
            int[] inverse = new int[axes.Length];
            for (int axis = 0; axis < axes.Length; axis++)
                inverse[axes[axis]] = axis;
            return TryBufferReduction(dense, dense.shape, 'K', inverse) ?? __reduce__();
        }

        private NDArrayPickleReduction TryBufferReduction(NDArray physical, long[] dimensions, char order, int[] inverse)
        {
            np.MemoryView buffer;
            try
            {
                buffer = new np.MemoryView(physical, this, (int)BufferFlags.FullReadOnly, scalar: false);
            }
            catch (Exception error) when (error is ValueError or BufferError or NotSupportedException)
            {
                return null;
            }
            return new NDArrayPickleReduction(buffer, dtype, dimensions, order, inverse);
        }

        private static int[] PickleAxisOrder(ReadOnlySpan<long> strides)
        {
            int[] order = new int[strides.Length];
            // Stable descending absolute strides, as in PyArray_CreateSortedStridePerm.
            for (int axis = 0; axis < order.Length; axis++)
            {
                ulong stride = StrideMagnitude(strides[axis]);
                int j = axis;
                while (j > 0 && StrideMagnitude(strides[order[j - 1]]) < stride)
                {
                    order[j] = order[j - 1];
                    j--;
                }
                order[j] = axis;
            }
            return order;
        }

        private static ulong StrideMagnitude(long stride) => unchecked((ulong)(stride < 0 ? -stride : stride));

        private Type PickleArrayType()
        {
            Type type = GetType();
            return type.IsGenericType && type.GetGenericTypeDefinition() == typeof(NDArray<>) ? typeof(NDArray) : type;
        }

        internal bool IsPickleScalar => this is NDRecord || IsNumPyScalar && !Shape.IsWriteable;

        /// <summary>Accepts NumPy's no-op scalar state, or restores the typed state of an ndarray.</summary>
        public void __setstate__(object state)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            if (IsPickleScalar)
                return;
            if (state is not NDArrayPickleState arrayState)
                throw new TypeError($"__setstate__() argument 1 must be 4-item tuple, not {(state is null ? "None" : NDPyObject.TypeName(state))}");
            __setstate__(arrayState);
        }

        /// <summary>
        /// Restores a legacy ndarray state after validating and materializing its new storage.
        /// Existing views continue to own their previous data.
        /// </summary>
        /// <remarks>Zero-width fixed strings and top-level subarray descriptors require storage layouts not supported by NumSharp.</remarks>
        public unsafe void __setstate__(NDArrayPickleState state)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            if (IsPickleScalar)
                return;
            ArgumentNullException.ThrowIfNull(state);
            if (state.Version is not (0 or 1))
                throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"can't handle version {state.Version} of numpy.ndarray pickle"));

            long[] dimensions = state.Dimensions.ToArray();
            if (dimensions.Length > 64)
                throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"maximum supported dimension for an ndarray is currently 64, found {dimensions.Length}"));
            DType descriptor = state.RestoreDescriptor();
            for (Type type = GetType(); type is not null && type != typeof(NDArray); type = type.BaseType)
                if (type.IsGenericType && type.GetGenericTypeDefinition() == typeof(NDArray<>)
                    && type.GetGenericArguments()[0] != descriptor.type)
                    throw new TypeError("cannot change the storage dtype of a typed ndarray");
            long count = 1;
            long byteCount = descriptor.itemsize;
            foreach (long dimension in dimensions)
            {
                if (dimension < 0)
                    throw new TypeError("impossible dimension while unpickling array");
                if (dimension != 0 && (count > nint.MaxValue / dimension || byteCount > nint.MaxValue / dimension))
                    throw new MemoryError();
                count *= dimension;
                byteCount *= dimension;
            }

            byte[] bytes = null;
            IReadOnlyList<object> items = null;
            if (descriptor.hasobject)
            {
                items = state.Payload as IReadOnlyList<object> ?? throw new TypeError("object pickle not returning list");
                if (items.Count < count)
                    throw new ValueError("object pickle item count does not match array size");
            }
            else
            {
                bytes = PickleBytes(state.Payload);
                if (bytes.LongLength != byteCount)
                    throw new ValueError("buffer size does not match array size");
            }

            Shape layout = new(dimensions, state.FortranOrder ? 'F' : 'C', copy: false);
            bool swap = descriptor.byteorder is '<' or '>' && !descriptor.isnative;
            DType storageType = swap ? descriptor.WithByteOrder('=') : descriptor;
            using NDArray restored = descriptor.hasobject ? new NDArray(storageType, layout) : ForOverwrite(storageType, layout);
            if (items is not null)
            {
                for (long index = 0; index < count; index++)
                    restored.SetAtIndex(items[(int)index], index);
            }
            else if (bytes.Length != 0)
            {
                byte* destination = restored.Storage.DataAddress;
                fixed (byte* source = bytes)
                {
                    if (swap)
                        descriptor.Meta.copyswapn(descriptor, destination, descriptor.itemsize,
                            source, descriptor.itemsize, count, swap: true);
                    else
                        Buffer.MemoryCopy(source, destination, bytes.LongLength, bytes.LongLength);
                }
            }

            UnmanagedStorage replacement = restored.Storage;
            if (count == 0)
            {
                long[] strides = Shape.FillByteStrides(dimensions, itemSize: 1, state.FortranOrder);
                replacement.SetShapeUnsafe(new Shape(dimensions, strides, 0, 0));
            }
            replacement.Engine = TensorEngine;
            if (!replacement.BufferOwner.TryAddRef())
                throw new ObjectDisposedException(nameof(restored));
            IArraySlice previous = Storage.BufferOwner;
            Storage = replacement;
            if (this is not NDMemmap mapped || !mapped.KeepMappingAfterStateRestore(previous))
                previous?.Release();
            MarkExplicitZeroDimArray();
        }

        private static byte[] PickleBytes(object payload)
        {
            if (payload is byte[] bytes)
                return bytes;
            if (payload is not string text)
                throw new TypeError("pickle not returning string");
            foreach (char character in text)
                if (character > 255)
                    throw new ValueError("Failed to encode latin1 string when unpickling a Numpy array. pickle.load(a, encoding='latin1') is assumed.");
            return Encoding.Latin1.GetBytes(text);
        }
    }
}
