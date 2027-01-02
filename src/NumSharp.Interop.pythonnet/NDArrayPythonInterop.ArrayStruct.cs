using System;
using System.Collections.Generic;
using NumSharp.Backends.Unmanaged;
using Python.Runtime;
using PyLiteral = NumSharp.IO.PyLiteral;

namespace NumSharp.Interop.PythonNet
{
    public static partial class NDArrayPythonInterop
    {
        /// <summary>Exports NumPy's unnamed <c>__array_struct__</c> capsule over the original buffer.</summary>
        /// <remarks>
        /// The returned capsule keeps the storage alive independently of the source wrapper.
        /// Dispose the capsule under the GIL after transferring it to a Python consumer.
        /// NumPy 2.5.4's capsule consumer can lose structured field descriptors or temporal units.
        /// The NumPy .npy file format preserves those parts of the descriptor.
        /// </remarks>
        /// <exception cref="NotSupportedException">The descriptor uses an incompatible Unicode or StringDType layout.</exception>
        public static PyObject ToNumpyArrayStruct(this NDArray source, bool? requireGIL = null)
        {
            ArgumentNullException.ThrowIfNull(source);
            PythonRuntimeInterop.EnsureEngine();
            PythonRuntimeInterop.DrainPending();
            using (AcquireGil(requireGIL))
            using (NDArrayStruct layout = source.__array_struct__)
            {
                DType dtype = layout.Descriptor;
                if (dtype.Meta is VStringDTypeMeta)
                    throw new NotSupportedException("NumSharp StringDType storage cannot share a NumPy allocator. Use ToNumpyCopy for its values.");
                if (dtype.kind == 'U')
                    throw new NotSupportedException("NumPy 2.5.4 interprets the array-struct Unicode byte width as a character count. Use ToNumpy for Unicode.");

                long[] dimensions = layout.shape ?? Array.Empty<long>();
                long[] strides = layout.strides ?? Array.Empty<long>();
                using PyTuple dims = MakeTuple(dimensions);
                using PyTuple byteStrides = MakeTuple(strides);
                using PyObject format = BuildArrayStructDType(dtype);

                // Anchor the exporter at the smallest addressed byte so NumPy's bounds checks
                // also permit reversed views and strides smaller than an element's width.
                long lower = 0, upper = 0;
                if (layout.Size > 0)
                {
                    for (int axis = 0; axis < dimensions.Length; axis++)
                    {
                        long distance = checked((dimensions[axis] - 1) * strides[axis]);
                        lower = checked(lower + Math.Min(distance, 0));
                        upper = checked(upper + Math.Max(distance, 0));
                    }
                }
                long length = layout.Size == 0 ? 0 : checked(upper - lower + dtype.itemsize);
                IArraySlice owner = layout.AcquireOwner();
                ExportKeeper keeper = null;
                try
                {
                    long start = checked((long)layout.data + lower);
                    ValidateProtocolWindow(owner.MemoryBlock, start, length);
                    using PyObject buffer = AllocateProtocolBuffer(length, start);
                    using PyInt offset = new PyInt(checked(-lower));
                    using PyObject array = PythonRuntimeInterop.NpNdarray.Invoke(dims, format, buffer, offset, byteStrides);
                    if (layout.ReadOnly || !layout.Aligned)
                    {
                        PyObject write = layout.ReadOnly ? PythonRuntimeInterop.FalseLiteral : PythonRuntimeInterop.NoneLiteral;
                        PyObject align = layout.Aligned ? PythonRuntimeInterop.NoneLiteral : PythonRuntimeInterop.FalseLiteral;
                        using PyObject ignored = array.InvokeMethod("setflags", write, align);
                    }

                    keeper = new ExportKeeper(source, owner);
                    RootOnPythonObject(buffer, keeper);
                    PythonRuntimeInterop.TrackExport(keeper);
                    return array.GetAttr("__array_struct__");
                }
                catch
                {
                    if (keeper is null)
                        owner.Release();
                    else
                        keeper.Release();
                    throw;
                }
            }
        }

        /// <summary>Exports the underlying data of a masked array as an unnamed NumPy array-struct capsule.</summary>
        public static PyObject ToNumpyArrayStruct(this NDMaskedArray source, bool? requireGIL = null)
        {
            ArgumentNullException.ThrowIfNull(source);
            return source._data.ToNumpyArrayStruct(requireGIL);
        }

        private static unsafe void ValidateProtocolWindow(IMemoryBlock owner, long start, long length)
        {
            if (length == 0)
                return;
            long offset = checked(start - (long)owner.Address);
            if (offset < 0 || offset > owner.BytesLength || length > owner.BytesLength - offset)
                throw new ValueError("The array-struct byte range is outside the backing buffer.");
        }

        private static PyObject AllocateProtocolBuffer(long length, long data)
        {
            if (length != 0)
                return ctypes.c_char.mul(length).from_address(data);
            using PyInt zero = new PyInt(0);
            using PyObject type = PythonRuntimeInterop.CCharMul.Invoke(zero);
            return type.Invoke();
        }

        private static PyObject BuildArrayStructDType(DType dtype)
        {
            if (dtype.RecordLayout is null)
                return new PyString(dtype.str);
            using PyObject ast = Py.Import("ast");
            using PyString construction = new PyString(PyLiteral.Repr(ArrayStructDTypeSpec(dtype)));
            return ast.InvokeMethod("literal_eval", construction);
        }

        private static object ArrayStructDTypeSpec(DType dtype)
        {
            if (dtype.SubarrayLayout is { } subarray)
                return new NumSharp.IO.PyTuple([ArrayStructDTypeSpec(subarray.BaseType), subarray.ShapeTuple()]);
            if (dtype.RecordLayout is not { } record)
                return dtype.str;
            ReadOnlySpan<StructuredDTypeLayout.Field> fields = record.Ordered;
            List<object> names = new List<object>(fields.Length);
            List<object> formats = new List<object>(fields.Length);
            List<object> offsets = new List<object>(fields.Length);
            List<object> titles = new List<object>(fields.Length);
            foreach (StructuredDTypeLayout.Field field in fields)
            {
                names.Add(field.Name);
                formats.Add(ArrayStructDTypeSpec(field.DType));
                offsets.Add((long)field.Offset);
                titles.Add(field.Title);
            }
            return new Dictionary<string, object>
            {
                ["names"] = names,
                ["formats"] = formats,
                ["offsets"] = offsets,
                ["titles"] = titles,
                ["itemsize"] = (long)record.ItemSize,
                ["aligned"] = record.Aligned,
            };
        }
    }
}
