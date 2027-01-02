using System;
using System.Globalization;
using System.IO;
using NumSharp.Interop;
using NumSharp.Utilities;

namespace NumSharp
{
    public static partial class np
    {
        /// <summary>Native library loading and ndarray views over native buffers.</summary>
        [ModuleName("np.ctypeslib")]
        public static class ctypeslib
        {
            /// <summary>Loads a native library relative to a directory or a file in that directory.</summary>
            /// <remarks>Uses the platform library suffix when <paramref name="libname"/> has no extension.</remarks>
            public static CtypesLibrary load_library(string libname, string loader_path)
            {
                ArgumentException.ThrowIfNullOrEmpty(libname);
                ArgumentNullException.ThrowIfNull(loader_path);
                string loader = Path.GetFullPath(loader_path.Length == 0 ? "." : loader_path);
                string anchor = Directory.Exists(loader) ? loader : Path.GetDirectoryName(loader);
                ReadOnlySpan<char> fileName = Path.GetFileName(libname.AsSpan());
                int dot = fileName.LastIndexOf('.');
                bool hasSuffix = dot >= 0 && fileName[..dot].ContainsAnyExcept('.');
                string name = hasSuffix ? libname : libname + LibrarySuffix();
                string path = Path.GetFullPath(Path.Combine(anchor, name));
                if (!File.Exists(path) && !Directory.Exists(path))
                    throw new OSError("no file with expected extension");
                try
                {
                    return new CtypesLibrary(path);
                }
                catch (Exception error) when (error is DllNotFoundException or BadImageFormatException)
                {
                    throw new OSError($"could not load native library '{path}'", error);
                }
            }

            /// <summary>Views a typed managed array through a pin that lives as long as the resulting array.</summary>
            /// <remarks>A typed array already declares its own extent, so the optional shape is ignored.</remarks>
            public static NDArray as_array<T>(T[] obj, Shape? shape = null) where T : unmanaged => frombuffer<T>(obj);

            /// <summary>Views a rectangular array with its CLR dimensions and native element type.</summary>
            public static NDArray as_array(Array obj, Shape? shape = null)
            {
                ArgumentNullException.ThrowIfNull(obj);
                DType descriptor = DType.From(obj.GetType().GetElementType());
                long[] dimensions = new long[obj.Rank];
                for (int axis = 0; axis < dimensions.Length; axis++)
                    dimensions[axis] = obj.GetLongLength(axis);
                return ndarray(new Shape(dimensions, copy: false), descriptor, buffer: obj);
            }

            /// <summary>Views a typed native pointer over the supplied shape without copying.</summary>
            /// <remarks>The caller keeps the native memory alive for the lifetime of every view.</remarks>
            public static unsafe NDArray as_array<T>(T* obj, Shape? shape = null) where T : unmanaged
                => as_array((nint)obj, DType.From(InfoOf<T>.NPTypeCode), shape);

            /// <summary>Views a native address over the supplied shape and native scalar dtype.</summary>
            /// <remarks>The caller supplies a valid buffer and keeps it alive for the lifetime of every view.</remarks>
            public static NDArray as_array(nint obj, DType dtype, Shape? shape = null)
            {
                Shape dimensions = PointerShape(shape, dtype);
                return WrapPointer(obj, dtype, dimensions);
            }

            /// <summary>Views a leased native pointer and keeps the backing buffer alive independently.</summary>
            public static NDArray as_array<T>(NDArrayPointer<T> obj, Shape? shape = null) where T : unmanaged
            {
                ArgumentNullException.ThrowIfNull(obj);
                DType dtype = DType.From(InfoOf<T>.NPTypeCode);
                Shape dimensions = PointerShape(shape, dtype);
                NDArrayInterface lease = obj.RetainBuffer();
                try
                {
                    if (lease.Descriptor.hasobject)
                        throw new NotSupportedException("A reference-backed buffer cannot be imported as a native scalar array.");
                    if (dimensions.size * dtype.itemsize > lease.RemainingBytes)
                        throw new ValueError("buffer is smaller than requested size");
                    return WrapPointer(lease.data.pointer, dtype, dimensions, lease);
                }
                catch
                {
                    lease.Dispose();
                    throw;
                }
            }

            /// <summary>Leases the native buffer of a writable C-contiguous array of C scalar values.</summary>
            public static NDArrayCtypes as_ctypes(NDArray obj)
            {
                ArgumentNullException.ThrowIfNull(obj);
                ObjectDisposedException.ThrowIf(obj.IsDisposed, obj);
                if (!obj.Shape.IsContiguous)
                    throw new TypeError("strided arrays not supported");
                if (!obj.Shape.IsWriteable)
                    throw new TypeError("readonly arrays unsupported");
                if (!NDArrayCtypes.IsCScalar(obj.typecode))
                    throw new NotImplementedError($"Converting {dtype(obj.dtype.str).ToString(true)} to a ctypes type");
                return obj.ctypes;
            }

            private static string LibrarySuffix()
            {
                if (OperatingSystem.IsWindows())
                    return ".dll";
                return OperatingSystem.IsMacOS() ? ".dylib" : ".so";
            }

            private static Shape PointerShape(Shape? shape, DType dtype)
            {
                if (shape is not { IsEmpty: false } dimensions)
                    throw new TypeError("as_array() requires a shape argument when called on a pointer");
                ArgumentNullException.ThrowIfNull(dtype);
                if (!dtype.isnative || !NDArrayCtypes.IsCScalar(dtype.typecode))
                    throw new NotSupportedException("A native C scalar dtype is required to view a native pointer.");
                foreach (long length in dimensions.dimensions)
                    if (length < 0)
                        throw new ValueError(string.Create(CultureInfo.InvariantCulture, $"Array length must be >= 0, not {length}"));
                AllocationGuard.CheckDimensions(dimensions.dimensions, dtype.itemsize);
                return dimensions;
            }

            private static NDArray WrapPointer(nint address, DType dtype, Shape shape, NDArrayInterface lease = null)
            {
                if (address == 0)
                    throw new ValueError("NULL pointer access");
                long bytes = checked(shape.size * dtype.itemsize);
                if ((UInt128)(nuint)address + (ulong)bytes > nuint.MaxValue)
                    throw new ValueError("The native buffer exceeds the supported address range.");
                bool readOnly = lease?.ReadOnly == true;
                NDArray buffer = frombuffer(address, bytes, dtype, dispose: lease is null ? null : lease.Dispose);
                bool returned = false;
                try
                {
                    buffer.Storage.ExternalBase = true;
                    buffer.Storage.OnReshaped();
                    if (readOnly)
                    {
                        buffer.Storage.WriteProtected = true;
                        buffer.setflags(write: false);
                    }
                    if (shape.NDim == 1)
                    {
                        returned = true;
                        return buffer;
                    }
                    return buffer.reshape(shape, order: 'C', copy: false);
                }
                finally
                {
                    if (!returned)
                        buffer.Dispose();
                }
            }
        }
    }
}
