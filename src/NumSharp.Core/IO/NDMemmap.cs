using System;
using System.IO.MemoryMappedFiles;
using System.Threading;
using NumSharp.Backends;
using NumSharp.Backends.Unmanaged;

namespace NumSharp
{
    /// <summary>A NumPy memmap backed by a file rather than an allocated array buffer.</summary>
    public sealed class NDMemmap : NDArray
    {
        // The buffer's actual backing survives an explicit finalization that clears the Python-level metadata.
        private readonly Mapping _backingMapping;
        private Mapping _mapping;
        private IArraySlice _retainedBacking;

        internal NDMemmap(UnmanagedStorage storage, Mapping mapping) : this(storage, mapping, mapping)
        {
        }

        private NDMemmap(UnmanagedStorage storage, Mapping mapping, Mapping backingMapping) : base(storage)
        {
            _backingMapping = backingMapping;
            _mapping = mapping;
            MarkExplicitZeroDimArray();
        }

        /// <summary>The absolute path of the mapped file.</summary>
        public string filename => _mapping?.Filename;

        /// <summary>The normalized file mode.</summary>
        public string mode => _mapping?.Mode;

        /// <summary>The byte offset of the original array in the file.</summary>
        public long? offset => _mapping?.Offset;

        /// <summary>The root file mapping or the array whose memory this view shares.</summary>
        /// <remarks>For a root mapping, this exposes its identity token. Hold a live mapped array or view
        /// to keep the underlying mapping and buffer alive.</remarks>
        public new object @base => (object)base.@base ?? (_retainedBacking is null ? _backingMapping : null);

        internal bool HasMapping => _mapping != null;

        /// <summary>Inherits file metadata when this array may share memory with the mapped template.</summary>
        [NDAnchored]
        public override void __array_finalize__(object obj)
        {
            ThrowIfDisposed();
            _mapping = obj is NDMemmap mapped && np.may_share_memory(this, mapped) ? mapped._mapping : null;
        }

        /// <summary>Gives ordinary ndarrays priority over mapped operands in NumPy's subclass dispatch.</summary>
        public override double __array_priority__ => -100.0;

        /// <inheritdoc />
        protected internal override string ReprClassName => "memmap";

        /// <summary>Formats the mapped array's values.</summary>
        public string __str__() => ToString(flat: false);

        /// <summary>Formats the mapped array with its class, values and descriptor.</summary>
        public string __repr__() => ToString(flat: true);

        internal void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(IsDisposed, this);

        /// <summary>Flushes shared writes to the file. Read-only and copy-on-write mappings have no shared writes.</summary>
        [NDAnchored]
        public void flush()
        {
            ThrowIfDisposed();
            (_backingMapping ?? _mapping)?.Flush();
        }

        /// <summary>Indexes the array. A nonempty view keeps its association with the same file mapping.</summary>
        public override NDArray this[params object[] key]
        {
            [NDAnchored]
            get
            {
                ThrowIfDisposed();
                return base[key];
            }
            set
            {
                ThrowIfDisposed();
                base[key] = value;
            }
        }

        internal NDMemmap WrapView(UnmanagedStorage storage)
        {
            NDMemmap view = new(storage, storage.Shape.size == 0 ? null : _mapping, _backingMapping);
            IArraySlice retained = _retainedBacking;
            if (retained?.TryAddRef() == true)
                view._retainedBacking = retained;
            return view;
        }

        // __setstate__ replaces the array payload but leaves the file mapping and its metadata attached.
        internal bool KeepMappingAfterStateRestore(IArraySlice previous)
        {
            if (_backingMapping is null || _retainedBacking is not null || previous is null)
                return false;
            _retainedBacking = previous;
            return true;
        }

        internal void ReleaseRestoredMapping() => Interlocked.Exchange(ref _retainedBacking, null)?.Release();

        // Both the array and the buffer's external release callback share this state. Views and the callback
        // reference the same object, so flush and disposal need no independent reference counts.
        internal sealed class Mapping
        {
            internal string Filename { get; }
            internal string Mode { get; }
            internal long Offset { get; }

            private readonly MemoryMappedFile _file;
            private MemoryMappedViewAccessor _view;
            private bool _pointerAcquired;

            internal Mapping(string filename, string mode, long offset, MemoryMappedFile file, MemoryMappedViewAccessor view)
            {
                Filename = filename;
                Mode = mode;
                Offset = offset;
                _file = file;
                _view = view;
            }

            internal unsafe byte* AcquirePointer()
            {
                byte* pointer = null;
                _view.SafeMemoryMappedViewHandle.AcquirePointer(ref pointer);
                _pointerAcquired = true;
                return pointer + _view.PointerOffset;
            }

            internal void Flush()
            {
                if (Mode is "r+" or "w+")
                    Volatile.Read(ref _view)?.Flush();
            }

            internal void Release()
            {
                MemoryMappedViewAccessor view = Interlocked.Exchange(ref _view, null);
                if (view is null)
                    return;

                try
                {
                    if (_pointerAcquired)
                        view.SafeMemoryMappedViewHandle.ReleasePointer();
                    view.Dispose();
                }
                finally
                {
                    _file.Dispose();
                }
            }
        }
    }
}
