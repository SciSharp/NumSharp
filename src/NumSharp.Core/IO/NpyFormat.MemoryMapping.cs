using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Globalization;
using System.IO;
using System.IO.MemoryMappedFiles;
using NumSharp.Backends;
using NumSharp.Backends.Unmanaged;

namespace NumSharp.IO
{
    public static partial class NpyFormat
    {
        /// <summary>Opens the data of an existing <c>.npy</c> file as an <see cref="NDMemmap"/>.</summary>
        public static NDArray OpenMemmap(string path, string mode, long maxHeaderSize = MaxHeaderSize)
            => OpenExistingMemmap(path, mode, maxHeaderSize);

        internal static NDMemmap OpenMappedNpy(string filename, string mode, DType dtype, Shape? shape,
                                              bool fortranOrder, (int major, int minor)? version, long maxHeaderSize)
        {
            if (mode != "w+")
                return OpenExistingMemmap(filename, mode, maxHeaderSize);

            ArgumentNullException.ThrowIfNull(filename);
            if (!shape.HasValue || shape.Value.IsEmpty)
                throw new TypeError("object of type 'NoneType' has no len()");

            FormatVersion? formatVersion = null;
            if (version is { } selected)
            {
                if (selected is not ((1, 0) or (2, 0) or (3, 0)))
                    throw new ValueError(string.Create(CultureInfo.InvariantCulture,
                        $"we only support format version (1,0), (2,0), and (3,0), not ({selected.major}, {selected.minor})"));
                formatVersion = new FormatVersion((byte)selected.major, (byte)selected.minor);
            }

            DType selectedDtype = dtype ?? np.float64;
            DtypeInfo fileType = ResolveMappableDtype(selectedDtype);
            object descr = selectedDtype.RecordLayout is null ? DescrOf(selectedDtype) : FileDescr(selectedDtype);
            long[] dimensions = shape.Value.dimensions;
            AllocationGuard.CheckDimensions(dimensions, fileType.FileItemSize);

            FileStream stream = NDFileShare.Open(filename, FileAccess.ReadWrite, FileMode.Create);
            try
            {
                WriteArrayHeader(stream, new Dictionary<string, object>
                {
                    ["descr"] = descr,
                    ["fortran_order"] = fortranOrder,
                    ["shape"] = dimensions,
                }, formatVersion);
                stream.Flush();
                NDMemmap mapped = MapFile(stream, "r+", stream.Position, dimensions, fortranOrder ? 'F' : 'C', fileType);
                mapped.Storage.AdoptLaneSharingDescr(selectedDtype);
                return mapped;
            }
            catch
            {
                stream.Dispose();
                throw;
            }
        }

        private static NDMemmap OpenExistingMemmap(string filename, string mode, long maxHeaderSize)
        {
            ArgumentNullException.ThrowIfNull(filename);
            string fileMode = ResolveMmapMode(mode);
            FileAccess access = fileMode == "r+" ? FileAccess.ReadWrite : FileAccess.Read;
            FileStream stream = NDFileShare.Open(filename, access);
            try
            {
                FormatVersion version = ReadMagic(stream);
                CheckVersion(version);
                HeaderData header = ReadArrayHeader(stream, version, maxHeaderSize);
                CheckMappableDtype(header.Dtype, readingNpy: true);
                foreach (long dimension in header.Shape)
                    if (dimension < 0)
                        throw new FormatException("negative dimensions are not allowed");

                return MapFile(stream, fileMode, stream.Position, header.Shape,
                    header.FortranOrder ? 'F' : 'C', header.Dtype);
            }
            catch
            {
                stream.Dispose();
                throw;
            }
        }

        internal static NDMemmap OpenRawMemmap(string filename, DType dtype, string mode, long offset, Shape? shape, char order)
        {
            ArgumentNullException.ThrowIfNull(filename);
            string fileMode = ResolveRawMmapMode(mode);
            bool creating = fileMode == "w+";
            if (creating && (!shape.HasValue || shape.Value.IsEmpty))
                throw new ValueError("shape must be given if mode == 'w+'");

            char physical = OrderResolver.ResolveBufferOrder(order);
            DType selectedDtype = dtype ?? np.uint8;
            DtypeInfo fileType = ResolveMappableDtype(selectedDtype);
            long[] dimensions = shape is { IsEmpty: false } explicitShape ? explicitShape.dimensions : null;
            if (dimensions != null)
                AllocationGuard.CheckDimensions(dimensions, fileType.FileItemSize);
            if (creating && offset < 0)
                throw new OverflowError("memory mapped offset must be positive");

            FileAccess access = fileMode is "r+" or "w+" ? FileAccess.ReadWrite : FileAccess.Read;
            FileStream stream = NDFileShare.Open(filename, access, creating ? FileMode.Create : FileMode.Open);
            try
            {
                if (dimensions is null)
                {
                    if (fileType.FileItemSize == 0)
                        throw new ZeroDivisionError("division by zero");
                    Int128 available = (Int128)stream.Length - offset;
                    if (available % fileType.FileItemSize != 0)
                        throw new ValueError("Size of available data is not a multiple of the data-type size.");
                    if (available < 0)
                    {
                        if (stream.Length == 0 && !stream.CanWrite)
                            throw new ValueError("cannot mmap an empty file");
                        throw new ValueError("negative dimensions are not allowed");
                    }
                    if (offset < 0)
                        throw new OverflowError("memory mapped offset must be positive");
                    dimensions = new long[] { (long)(available / fileType.FileItemSize) };
                }
                if (offset < 0)
                    throw new OverflowError("memory mapped offset must be positive");

                NDMemmap mapped = MapFile(stream, fileMode, offset, dimensions, physical, fileType);
                mapped.Storage.AdoptLaneSharingDescr(selectedDtype);
                return mapped;
            }
            catch
            {
                stream.Dispose();
                throw;
            }
        }

        private static DtypeInfo ResolveMappableDtype(DType dtype)
        {
            SubarrayDTypeLayout.RequireElementDescriptor(dtype);
            if (dtype.Meta.TypeCode == NPTypeCode.Char)
                throw new NotSupportedException("The CLR Char dtype cannot be memory-mapped. Use a NumPy string dtype.");

            DtypeInfo fileType = dtype.Meta is VoidDTypeMeta ? VoidDtypeInfo(dtype) : DescrToDtype(DescrOf(dtype));
            CheckMappableDtype(fileType);
            return fileType;
        }

        private static void CheckMappableDtype(DtypeInfo dtype, bool readingNpy = false)
        {
            if (dtype.HasObject)
                throw new ValueError("Array can't be memory-mapped: Python objects in dtype.");
            if (dtype.NeedsSwap)
                throw new NotSupportedException(readingNpy
                    ? "Big-endian .npy files cannot be memory-mapped: NumSharp byte-swaps to native on read, " +
                      "which a zero-copy view rules out. Load without mmap_mode."
                    : "The requested dtype must use native byte order for memory mapping.");
        }

        // open_memmap routes on the letter 'w' before memmap resolves its mode aliases. Validate before opening
        // for a shape-less np.load(w+), so the existing file remains available on the error path.
        private static string ResolveMmapMode(string mode)
        {
            ArgumentNullException.ThrowIfNull(mode);
            if (mode.Contains('w'))
            {
                if (mode == "w+")
                    throw new TypeError("object of type 'NoneType' has no len()");
                throw new ValueError($"invalid mode: '{mode}b'");
            }
            return ResolveRawMmapMode(mode);
        }

        private static string ResolveRawMmapMode(string mode) => mode switch
        {
            "r" or "c" or "r+" or "w+" => mode,
            "readonly" => "r",
            "copyonwrite" => "c",
            "readwrite" => "r+",
            "write" => "w+",
            _ => throw new ValueError(
                "mode must be one of ['r', 'c', 'r+', 'w+', 'readonly', 'copyonwrite', 'readwrite', 'write'] " +
                $"(got '{mode}')"),
        };

        private static unsafe NDMemmap MapFile(FileStream stream, string mode, long offset,
                                               long[] dimensions, char order, DtypeInfo dtype)
        {
            AllocationGuard.CheckDimensions(dimensions, dtype.FileItemSize);
            Shape shape = new Shape(dimensions, order, copy: false);
            if (shape.size == 0)
            {
                // ndarray over a buffer uses max(extent, 1) for empty-array strides.
                long[] strides = new long[dimensions.Length];
                long stride = 1;
                for (int index = 0; index < dimensions.Length; index++)
                {
                    int axis = order == 'F' ? index : dimensions.Length - 1 - index;
                    strides[axis] = stride;
                    stride *= Math.Max(1, dimensions[axis]);
                }
                shape = new Shape(dimensions, strides, 0, 0);
            }
            long byteCount = shape.size * dtype.FileItemSize;
            bool writeThrough = mode is "r+" or "w+";
            EnsureMappedLength(stream, offset, byteCount, writeThrough);
            if (stream.Length == 0)
            {
                if (!writeThrough)
                    throw new ValueError("cannot mmap an empty file");
                EnsureMappedLength(stream, 0, 1, true);
            }

            // The accessor applies the system mapping alignment. An empty array at EOF needs a one-byte view
            // ending at its data address, since no operating system can map a zero-byte window.
            long viewOffset = byteCount == 0 && offset == stream.Length ? offset - 1 : offset;
            MemoryMappedFileAccess access = mode switch
            {
                "r" => MemoryMappedFileAccess.Read,
                "c" => MemoryMappedFileAccess.CopyOnWrite,
                _ => MemoryMappedFileAccess.ReadWrite,
            };
            MemoryMappedFile file = MemoryMappedFile.CreateFromFile(stream, null, 0, access,
                HandleInheritability.None, leaveOpen: false);
            MemoryMappedViewAccessor view = null;
            NDMemmap.Mapping mapping = null;
            try
            {
                view = file.CreateViewAccessor(viewOffset, Math.Max(1, byteCount), access);
                mapping = new NDMemmap.Mapping(stream.Name, mode, offset, file, view);
                byte* data = mapping.AcquirePointer() + (offset - viewOffset);
                bool writeable = mode != "r";
                if (!writeable)
                    shape = shape.WithFlags(flagsToClear: ArrayFlags.WRITEABLE);

                UnmanagedStorage storage = WrapStorage(dtype, data, shape, mapping.Release);
                storage.ExternalBase = true;
                storage.WriteProtected = !writeable;
                storage.OnReshaped();
                return new NDMemmap(storage, mapping);
            }
            catch
            {
                if (mapping != null)
                    mapping.Release();
                else
                {
                    view?.Dispose();
                    file.Dispose();
                }
                throw;
            }
        }

        private static void EnsureMappedLength(FileStream file, long offset, long byteCount, bool extend)
        {
            if (byteCount <= file.Length - offset)
                return;

            if (!extend)
            {
                // CPython checks the length before mmap on Unix; Windows reports this mapping error itself.
                if (OperatingSystem.IsWindows())
                {
                    const int errorNotEnoughMemory = 8;
                    throw new OSError(null, new Win32Exception(errorNotEnoughMemory).Message, null, errorNotEnoughMemory);
                }
                throw new ValueError("mmap length is greater than file size");
            }

            file.Position = checked(offset + byteCount - 1);
            file.WriteByte(0);
            file.Flush();
        }

        private static unsafe UnmanagedStorage WrapStorage(DtypeInfo dtype, byte* data, Shape shape, Action release)
        {
            if (dtype.TypeCode is NPTypeCode.String or NPTypeCode.Void)
            {
                UnmanagedMemoryBlock<byte> block = new(data, shape.size * dtype.FileItemSize, release);
                ArraySlice<byte> bytes = new(block);
                IArraySlice slice = dtype.TypeCode == NPTypeCode.Void
                    ? new VoidArraySlice(bytes, dtype.Descr, shape.size)
                    : new StringArraySlice(bytes, dtype.Descr);
                return new UnmanagedStorage(slice, shape);
            }

            UnmanagedStorage storage = dtype.TypeCode switch
            {
                NPTypeCode.Boolean => WrapAs<bool>(data, shape, release),
                NPTypeCode.SByte => WrapAs<sbyte>(data, shape, release),
                NPTypeCode.Byte => WrapAs<byte>(data, shape, release),
                NPTypeCode.Int16 => WrapAs<short>(data, shape, release),
                NPTypeCode.UInt16 => WrapAs<ushort>(data, shape, release),
                NPTypeCode.Int32 => WrapAs<int>(data, shape, release),
                NPTypeCode.UInt32 => WrapAs<uint>(data, shape, release),
                NPTypeCode.Int64 => WrapAs<long>(data, shape, release),
                NPTypeCode.UInt64 => WrapAs<ulong>(data, shape, release),
                NPTypeCode.Half => WrapAs<Half>(data, shape, release),
                NPTypeCode.Single => WrapAs<float>(data, shape, release),
                NPTypeCode.Double => WrapAs<double>(data, shape, release),
                NPTypeCode.Complex64 => WrapAs<Complex64>(data, shape, release),
                NPTypeCode.Complex => WrapAs<System.Numerics.Complex>(data, shape, release),
                NPTypeCode.DateTime64 => WrapAs<DateTime64Value>(data, shape, release),
                NPTypeCode.TimeDelta64 => WrapAs<TimeDelta64Value>(data, shape, release),
                _ => throw new NotSupportedException($"{dtype.TypeCode} cannot be memory-mapped."),
            };
            storage.AdoptLaneSharingDescr(dtype.Descr);
            return storage;
        }

        private static unsafe UnmanagedStorage WrapAs<T>(byte* data, Shape shape, Action release) where T : unmanaged
        {
            UnmanagedMemoryBlock<T> block = new UnmanagedMemoryBlock<T>((T*)data, shape.size, release);
            return new UnmanagedStorage(new ArraySlice<T>(block), shape);
        }
    }
}
