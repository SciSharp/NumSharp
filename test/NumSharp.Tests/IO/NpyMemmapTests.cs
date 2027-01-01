using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using NumSharp.IO;

namespace NumSharp.Tests.IO
{
    /// <summary>
    ///     <c>np.load(path, mmap_mode=…)</c> — memory-mapped <c>.npy</c> loading.
    /// </summary>
    /// <remarks>
    ///     Behavior probed against NumPy 2.4.2. Through <c>np.load</c> only <c>r</c>/<c>readonly</c>,
    ///     <c>r+</c> and <c>c</c> actually work; the other four documented spellings validate but fail
    ///     downstream in NumPy too, and are reproduced verbatim. A memmap holds the file open until the
    ///     array and every view are released. Tests with undisposed views collect before reopening or deleting the file.
    ///     That collection is a YOUNG one
    ///     (<see cref="ReleaseUndisposedViews"/>): a forced full collection costs tens of milliseconds in-suite
    ///     because it marks the whole test run's heap, and the 70 this class used to force (a collect / drain /
    ///     collect per test cleanup plus eight inline) were most of its ~3 s; a full collection is kept only as
    ///     the fallback where a test can SEE the file is still held.
    /// </remarks>
    [TestClass]
    [DoNotParallelize] // forces garbage collections, which suspend every thread: it runs with the serial set
    public class NpyMemmapTests
    {
        private string _dir;

        [TestInitialize]
        public void Init()
        {
            _dir = Path.Combine(Path.GetTempPath(), "ns_mmap_" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(_dir);
        }

        [TestCleanup]
        public void Cleanup()
        {
            // A mapped file stays open until its array + views are released. The views a test left undisposed
            // are young, so the young pass frees them; a full collection is paid only when the directory is
            // still held afterwards (a view a mid-test GC promoted to gen 2). Deletion stays best-effort: a
            // leftover temp directory must never fail a test. (The shared helper every mmap-using class uses.)
            MappedFileCleanup.DeleteDirectory(_dir);
        }

        /// <summary>
        ///     Collects the arrays and views a test did not dispose and runs their finalizers, releasing any
        ///     mapping they kept open — the C# spelling of NumPy's <c>del a; gc.collect()</c>.
        /// </summary>
        /// <remarks>
        ///     A young (gen-1) collection with a finalizer drain (<see cref="GcQuiescence.CollectYoung"/>): every
        ///     object a test allocated is young unless a collection mid-test promoted it, and a full collection
        ///     would also have to mark the rest of the test run's heap. Where the release is ASSERTED, the caller
        ///     checks the file and falls back to <see cref="GcQuiescence.CollectFull"/>, so a promoted view can
        ///     never fail a test while a genuinely leaked mapping still does.
        /// </remarks>
        private static void ReleaseUndisposedViews() => GcQuiescence.CollectYoung();

        /// <summary>
        ///     Whether <paramref name="path"/> can be opened read-write with no sharing — i.e. nothing in the
        ///     process (a mapping included) still holds it.
        /// </summary>
        /// <param name="path">The file to probe.</param>
        /// <returns>True when the exclusive open succeeded (the probe handle is closed again).</returns>
        private static bool CanOpenExclusively(string path)
        {
            try
            {
                using var probe = new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
                return true;
            }
            catch (IOException)
            {
                return false;
            }
            catch (UnauthorizedAccessException)
            {
                return false;
            }
        }

        private string Write(string name, NDArray arr)
        {
            string p = Path.Combine(_dir, name);
            np.save(p, arr);
            return p;
        }

        private static NDArray Arange(int n) => np.arange(n).astype(NPTypeCode.Int32);

        [TestMethod]
        public void PickleStateKeepsTheOriginalMappingUntilTheLastMappedViewCloses()
        {
            string path = Path.Combine(_dir, "pickle-state.bin");
            using NDMemmap mapped = np.memmap(path, DType.Int32, mode: "w+", shape: new Shape(2));
            mapped.SetAtIndex(99, 0);
            using NDArray newValues = np.arange(3, dtype: DType.Int32);
            using NDArrayPickleReduction reduction = newValues.__reduce__();
            mapped.__setstate__(reduction.State);
            Assert.AreEqual(path, mapped.filename);
            Assert.IsNull(mapped.@base);
            mapped.flush();
            CollectionAssert.AreEqual(new[] { 0, 1, 2 }, mapped.ToArray<int>());
            if (OperatingSystem.IsWindows())
                Assert.IsFalse(CanOpenExclusively(path));

            using NDMemmap child = (NDMemmap)mapped["::2"];
            mapped.Dispose();
            child.flush();
            if (OperatingSystem.IsWindows())
                Assert.IsFalse(CanOpenExclusively(path));
            child.Dispose();
            Assert.IsTrue(CanOpenExclusively(path));
            Assert.AreEqual(99, BinaryPrimitives.ReadInt32LittleEndian(File.ReadAllBytes(path)));
        }

        // ---- working modes ----------------------------------------------------------

        [TestMethod]
        public void Mmap_Read_IsReadOnly_AndMatchesNormalLoad()
        {
            string p = Write("a.npy", Arange(6).reshape(2, 3));
            var expected = np.load_npy(p);

            var m = (NDArray)np.load(p, mmap_mode: "r");
            Assert.IsFalse(m.Shape.IsWriteable, "'r' must produce a non-writeable array");
            Assert.IsTrue(np.array_equal(m, expected));
            m.Dispose();
        }

        [TestMethod]
        public void Mmap_Readonly_Alias_EqualsR()
        {
            string p = Write("a.npy", Arange(6));
            var m = (NDArray)np.load(p, mmap_mode: "readonly");
            Assert.IsFalse(m.Shape.IsWriteable);
            Assert.IsTrue(np.array_equal(m, np.load_npy(p)));
            m.Dispose();
        }

        [TestMethod]
        public void Mmap_ReadWrite_Persists()
        {
            string p = Write("a.npy", Arange(6));

            { var m = (NDArray)np.load(p, mmap_mode: "r+"); Assert.IsTrue(m.Shape.IsWriteable); m[0] = 999; m.Dispose(); }
            ReleaseUndisposedViews(); // release the mapping before reopening

            var disk = np.load_npy(p);
            Assert.AreEqual(999, disk.GetInt32(0), "r+ write must flush to disk");
            Assert.AreEqual(1, disk.GetInt32(1));
        }

        [TestMethod]
        public void Mmap_CopyOnWrite_DoesNotPersist()
        {
            string p = Write("a.npy", Arange(6));

            { var m = (NDArray)np.load(p, mmap_mode: "c"); Assert.IsTrue(m.Shape.IsWriteable); m[0] = 777; Assert.AreEqual(777, m.GetInt32(0)); m.Dispose(); }
            ReleaseUndisposedViews();

            Assert.AreEqual(0, np.load_npy(p).GetInt32(0), "copy-on-write must NOT reach disk");
        }

        [TestMethod]
        public void Mmap_ReadOnly_Write_Throws()
        {
            string p = Write("a.npy", Arange(6));
            var m = (NDArray)np.load(p, mmap_mode: "r");
            Assert.ThrowsException<ValueError>(() => m[0] = 5);
            m.Dispose();
        }

        [TestMethod]
        public void Mmap_FortranOrder_MatchesNormalLoad()
        {
            var f = np.asfortranarray(Arange(6).reshape(2, 3));
            string p = Write("f.npy", f);
            var expected = np.load_npy(p);

            var m = (NDArray)np.load(p, mmap_mode: "r");
            Assert.IsTrue(m.Shape.IsFContiguous, "a fortran-order file maps to an F-contiguous view");
            Assert.IsTrue(np.array_equal(m, expected), "F-order logical layout must match the normal read");
            m.Dispose();
        }

        /// <summary>
        ///     The mapped array and its slices share the file until the last view is disposed.
        /// </summary>
        [TestMethod]
        [DataRow(false, "i4")]
        [DataRow(true, "i4")]
        [DataRow(true, "U3")]
        public void Mmap_LastViewDispose_ReleasesFileWithoutGc(bool fortran, string dtype)
        {
            using NDArray range = np.arange(6);
            using NDArray matrix = range.reshape(2, 3);
            using NDArray stored = matrix.astype(dtype, order: fortran ? 'F' : 'C');
            string path = Write("mapped.npy", stored);
            using NDArray expected = stored[":, -1"];

            NDArray column;
            using (NDArray mapped = (NDArray)np.load(path, mmap_mode: "r"))
            {
                Assert.AreEqual(fortran, mapped.Shape.IsFContiguous);
                Assert.IsFalse(mapped.flags.owndata);
                column = mapped[":, -1"];
            }

            using (column)
            {
                Assert.IsTrue(np.array_equal(column, expected));
                Assert.IsFalse(column.flags.writeable);
                if (OperatingSystem.IsWindows())
                    Assert.IsFalse(CanOpenExclusively(path));
            }

            Assert.IsTrue(CanOpenExclusively(path));
        }

        [TestMethod]
        public void Mmap_RejectsByteSizeOverflowBeforeTakingFileOwnership()
        {
            string path = Path.Combine(_dir, "oversize.npy");
            using (FileStream file = File.Create(path))
            {
                np.lib.format.write_array_header_1_0(file, new Dictionary<string, object>
                {
                    ["descr"] = "<i8",
                    ["fortran_order"] = false,
                    ["shape"] = new long[] { 1L << 61 },
                });
            }

            ValueError error = Assert.ThrowsException<ValueError>(() => np.load(path, mmap_mode: "r"));
            Assert.AreEqual("array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum possible size.",
                error.Message);
            Assert.IsTrue(CanOpenExclusively(path));
        }

        [TestMethod]
        [DataRow("r")]
        [DataRow("c")]
        public void Mmap_ShortPayload_ReadAndCopyModesRefuse(string mode)
        {
            using NDArray source = np.array(new[] { 12, 34, 56 });
            string path = Write("short.npy", source);
            long length;
            using (FileStream file = new FileStream(path, FileMode.Open, FileAccess.Write))
            {
                length = file.Length - sizeof(int);
                file.SetLength(length);
            }

            if (OperatingSystem.IsWindows())
            {
                OSError error = Assert.ThrowsException<OSError>(() => np.load(path, mmap_mode: mode));
                Assert.AreEqual(8, error.winerror);
            }
            else
            {
                ValueError error = Assert.ThrowsException<ValueError>(() => np.load(path, mmap_mode: mode));
                Assert.AreEqual("mmap length is greater than file size", error.Message);
            }
            Assert.AreEqual(length, new FileInfo(path).Length);
            Assert.IsTrue(CanOpenExclusively(path));
        }

        [TestMethod]
        public void Mmap_ShortPayload_ReadWriteExtendsWithZeros()
        {
            using NDArray source = np.array(new[] { 12, 34, 56 });
            string path = Write("short.npy", source);
            long originalLength;
            using (FileStream file = new FileStream(path, FileMode.Open, FileAccess.Write))
            {
                originalLength = file.Length;
                file.SetLength(originalLength - sizeof(int));
            }

            using (NDArray mapped = (NDArray)np.load(path, mmap_mode: "r+"))
            {
                Assert.AreEqual(34, mapped.GetInt32(1));
                Assert.AreEqual(0, mapped.GetInt32(2));
                mapped[2] = 99;
            }

            Assert.AreEqual(originalLength, new FileInfo(path).Length);
            using NDArray saved = np.load_npy(path);
            Assert.AreEqual(99, saved.GetInt32(2));
            Assert.IsTrue(CanOpenExclusively(path));
        }

        [TestMethod]
        public void Mmap_HeaderPastMappingGranularity_UsesTheRequestedDataOffset()
        {
            const int dataOffset = 128 * 1024 + 64;
            const int versionTwoPrefixLength = 12;
            string path = Path.Combine(_dir, "large_header.npy");
            using MemoryStream original = new MemoryStream();
            np.lib.format.write_array_header_2_0(original, new Dictionary<string, object>
            {
                ["descr"] = "<i4",
                ["fortran_order"] = false,
                ["shape"] = new long[] { 2 },
            });

            byte[] header = new byte[dataOffset];
            header.AsSpan().Fill((byte)' ');
            original.GetBuffer().AsSpan(0, (int)original.Length - 1).CopyTo(header);
            BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(8), dataOffset - versionTwoPrefixLength);
            header[^1] = (byte)'\n';
            using (FileStream file = File.Create(path))
            using (BinaryWriter writer = new BinaryWriter(file))
            {
                writer.Write(header);
                writer.Write(123);
                writer.Write(456);
                writer.Write(789); // trailing data outside the array
            }

            using NDArray mapped = (NDArray)np.load(path, mmap_mode: "r", max_header_size: dataOffset);
            Assert.AreEqual(2L, mapped.size);
            Assert.AreEqual(123, mapped.GetInt32(0));
            Assert.AreEqual(456, mapped.GetInt32(1));
        }

        [TestMethod]
        public void Mmap_SliceView_OfMappedArray_Works()
        {
            string p = Write("a.npy", (np.arange(10).astype(NPTypeCode.Double)) / 2.0);
            var expected = np.load_npy(p);
            var m = (NDArray)np.load(p, mmap_mode: "r");
            Assert.IsTrue(np.array_equal(m["2:5"], expected["2:5"]));
            m.Dispose();
        }

        [TestMethod]
        public void Mmap_Lifetime_ReleasesFileHandle_OnDisposeThenGc()
        {
            string p = Write("a.npy", Arange(6));
            var m = (NDArray)np.load(p, mmap_mode: "r");
            Assert.IsTrue(np.array_equal(m, np.load_npy(p)));
            m.Dispose();
            ReleaseUndisposedViews();
            // The claim is "released once disposed and collected". The young pass normally releases every view
            // this test left; the full collection is the fallback for a view a mid-test GC promoted. A mapping
            // that truly leaked survives both, and the exclusive open below still throws.
            if (!CanOpenExclusively(p))
                GcQuiescence.CollectFull();

            // If the mapping were leaked this exclusive open would throw IOException.
            using var ex = new FileStream(p, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
            Assert.IsTrue(ex.CanWrite);
        }

        // ---- view writeability propagation (memory safety) --------------------------

        [TestMethod]
        public void Mmap_ReadOnly_Views_StayReadOnly()
        {
            // Every VIEW of a read-only memmap is read-only in NumPy. If a view leaked WRITEABLE, a write
            // through it would hit read-only mapped pages — a hard AccessViolation, not a catchable error.
            string p = Write("a.npy", Arange(12).reshape(3, 4));
            var m = (NDArray)np.load(p, mmap_mode: "r");

            Assert.IsFalse(m["1:3"].Shape.IsWriteable, "slice");
            Assert.IsFalse(m[":, 1"].Shape.IsWriteable, "column");
            Assert.IsFalse(m["::-1"].Shape.IsWriteable, "reversed");
            Assert.IsFalse(m.reshape(4, 3).Shape.IsWriteable, "reshape");
            Assert.IsFalse(m.ravel().Shape.IsWriteable, "ravel");
            Assert.IsFalse(m.T.Shape.IsWriteable, "transpose");
            Assert.IsFalse(np.swapaxes(m, 0, 1).Shape.IsWriteable, "swapaxes");
            Assert.IsFalse(np.expand_dims(m, 0).Shape.IsWriteable, "expand_dims");
            Assert.IsFalse(np.squeeze(np.expand_dims(m, 0)).Shape.IsWriteable, "squeeze");
            m.Dispose();
        }

        [TestMethod]
        public void Mmap_IntegerIndex_Views_StayReadOnly()
        {
            // Contiguous integer indexing takes the GetData fast path (NOT the slice path), which must
            // ALSO inherit read-only — else m[0] / m[0,0] on an 'r' memmap would be writeable and a
            // write would hit the read-only mapped pages (segfault). NumPy keeps both False.
            string p = Write("a.npy", Arange(12).reshape(3, 4));
            var m = (NDArray)np.load(p, mmap_mode: "r");
            var row = m["0"];      // row sub-array view (GetData, contiguous)
            Assert.IsFalse(row.Shape.IsWriteable, "m[0] row view");
            Assert.IsFalse(m["1, 2"].Shape.IsWriteable, "m[1,2] element view");
            Assert.ThrowsException<ValueError>(() => row[0] = 9);
            m.Dispose();
        }

        [TestMethod]
        public void Mmap_ReadOnly_DeepViewChains_StayReadOnly()
        {
            string p = Write("a.npy", Arange(24).reshape(4, 6));
            var m = (NDArray)np.load(p, mmap_mode: "r");
            Assert.IsFalse(m["1:3"]["0:1"].Shape.IsWriteable, "slice.slice");
            Assert.IsFalse(m["1:3"].reshape(12).Shape.IsWriteable, "slice.reshape");
            Assert.IsFalse(m.T["1:3"].Shape.IsWriteable, "T.slice");
            Assert.IsFalse(m["0"]["1:3"].Shape.IsWriteable, "index.slice");
            Assert.IsFalse(np.expand_dims(m, 0)["0:1"].Shape.IsWriteable, "expand.slice");
            // …but a copy-forcing reshape of a non-contiguous view is a fresh writeable copy, like NumPy.
            Assert.IsTrue(m.T.reshape(24).Shape.IsWriteable, "T.reshape copies -> writeable");
            m.Dispose();
        }

        [TestMethod]
        public void Mmap_ReadOnly_WriteThroughView_ThrowsNotSegfaults()
        {
            string p = Write("a.npy", Arange(6));
            var m = (NDArray)np.load(p, mmap_mode: "r");
            var view = m["1:4"];
            // Guard: assert read-only FIRST so the write below can't reach the read-only pages.
            Assert.IsFalse(view.Shape.IsWriteable, "a slice of an 'r' memmap must be read-only");
            Assert.ThrowsException<ValueError>(() => view[0] = 99);
            m.Dispose();
        }

        [TestMethod]
        public void Mmap_ReadOnly_OperationResults_AreWriteable()
        {
            // A computed result owns fresh memory, so it is writeable even though the operand is read-only
            // (NumPy: only .copy()/views inherit; arithmetic makes a new writeable array).
            string p = Write("a.npy", Arange(6));
            var m = (NDArray)np.load(p, mmap_mode: "r");

            Assert.IsTrue((m + 1).Shape.IsWriteable, "m + 1");
            Assert.IsTrue((-m).Shape.IsWriteable, "-m");
            Assert.IsTrue(np.sqrt(m).Shape.IsWriteable, "sqrt");
            Assert.IsTrue(m.copy().Shape.IsWriteable, "copy");
            Assert.IsTrue(m.astype(NPTypeCode.Double).Shape.IsWriteable, "astype");

            var r = m + 1;
            r[0] = 123; // writing a computed result is allowed
            Assert.AreEqual(123, r.GetInt32(0));
            m.Dispose();
        }

        // ---- 0-d / empty shapes -----------------------------------------------------

        [TestMethod]
        public void Mmap_ZeroD_Scalar()
        {
            string p = Write("z.npy", NDArray.Scalar(7).astype(NPTypeCode.Int32));
            var m = (NDArray)np.load(p, mmap_mode: "r");
            Assert.AreEqual(0, m.ndim);
            Assert.AreEqual(1, m.size);
            Assert.IsFalse(m.Shape.IsWriteable);
            Assert.AreEqual(7, m.GetInt32(0));
            m.Dispose();
        }

        [TestMethod]
        public void Mmap_Empty_ShapesPreserved()
        {
            foreach (var (name, shape) in new[] { ("e1", new Shape(0)), ("e03", new Shape(0, 3)), ("e30", new Shape(3, 0)) })
            {
                string p = Path.Combine(_dir, name + ".npy");
                np.save(p, np.zeros(shape, NPTypeCode.Int32));
                var m = (NDArray)np.load(p, mmap_mode: "r");
                CollectionAssert.AreEqual(shape.Dimensions, m.shape, name);
                Assert.AreEqual(0, m.size, name);
                Assert.IsFalse(m.Shape.IsWriteable, name);
                m.Dispose();
                ReleaseUndisposedViews();
            }
        }

        [TestMethod]
        public void Mmap_FancyAndMask_ReturnWriteableCopies()
        {
            // Advanced indexing always copies, so the result is writeable even off a read-only memmap.
            string p = Write("a.npy", Arange(6));
            var m = (NDArray)np.load(p, mmap_mode: "r");
            Assert.IsTrue(m[m > 2].Shape.IsWriteable, "boolean mask copies");
            Assert.IsTrue(m[np.array(new[] { 0, 2, 4 })].Shape.IsWriteable, "fancy index copies");
            m.Dispose();
        }

        [TestMethod]
        public void Mmap_CopyToReadOnly_Throws()
        {
            string p = Write("a.npy", Arange(6));
            var m = (NDArray)np.load(p, mmap_mode: "r");
            // np.copyto routes through the standard write guard (ValueError:
            // "assignment destination is read-only"), same as every other write path.
            Assert.ThrowsException<ValueError>(() => np.copyto(m, np.zeros(new Shape(6), NPTypeCode.Int32)));
            m.Dispose();
        }

        [TestMethod]
        public void Mmap_MaxHeaderSize_EnforcedOnNpyBranch()
        {
            string p = Write("a.npy", Arange(6));

            // The header guard applies to the mmap path, matching NumPy.
            Assert.ThrowsException<FormatException>(() => np.load(p, mmap_mode: "r", max_header_size: 10));
            ReleaseUndisposedViews();

            // …and allow_pickle lifts it (declares the file trusted), also matching NumPy.
            var m = (NDArray)np.load(p, mmap_mode: "r", max_header_size: 10, allow_pickle: true);
            Assert.AreEqual(0, m.GetInt32(0));
            m.Dispose();
        }

        [TestMethod]
        public void Mmap_Save_RoundTrips()
        {
            string p = Write("src.npy", Arange(6).reshape(2, 3));
            var m = (NDArray)np.load(p, mmap_mode: "r");
            string dst = Path.Combine(_dir, "dst.npy");
            np.save(dst, m); // saving a mapped (read-only) array is a plain read
            m.Dispose();
            ReleaseUndisposedViews();
            Assert.IsTrue(np.array_equal(np.load_npy(dst), Arange(6).reshape(2, 3)));
        }

        // ---- npz ignores mmap_mode (NumPy parity) -----------------------------------

        [TestMethod]
        public void Mmap_Npz_IgnoresValidMode()
        {
            string p = Path.Combine(_dir, "a.npz");
            np.savez(p, Arange(3));
            object r = np.load(p, mmap_mode: "r");
            Assert.IsInstanceOfType(r, typeof(NpzFile));
            ((NpzFile)r).Dispose();
        }

        [TestMethod]
        public void Mmap_Npz_IgnoresInvalidMode()
        {
            string p = Path.Combine(_dir, "a.npz");
            np.savez(p, Arange(3));
            // An invalid mode is NEVER validated for an npz — NumPy ignores mmap_mode entirely there.
            object r = np.load(p, mmap_mode: "garbage");
            Assert.IsInstanceOfType(r, typeof(NpzFile));
            ((NpzFile)r).Dispose();
        }

        // ---- mmap needs a path: stream/byte[] are rejected --------------------------

        [TestMethod]
        public void Mmap_Stream_Rejected()
        {
            string p = Write("a.npy", Arange(6));
            using var fs = new FileStream(p, FileMode.Open, FileAccess.Read);
            var ex = Assert.ThrowsException<ValueError>(() => np.load(fs, mmap_mode: "r"));
            StringAssert.Contains(ex.Message, "Memmap cannot use existing file handles");
        }

        [TestMethod]
        public void Mmap_Bytes_Rejected()
        {
            string p = Write("a.npy", Arange(6));
            byte[] bytes = File.ReadAllBytes(p);
            Assert.ThrowsException<ValueError>(() => np.load(bytes, mmap_mode: "r"));
        }

        // ---- the 4 spellings that validate but fail downstream in NumPy too ---------

        [TestMethod]
        public void Mmap_BrokenModes_ReproduceNumPyErrors()
        {
            string p = Write("a.npy", Arange(6));

            var wp = Assert.ThrowsException<TypeError>(() => np.load(p, mmap_mode: "w+"));
            StringAssert.Contains(wp.Message, "object of type 'NoneType' has no len()");

            foreach (string mode in new[] { "write", "copyonwrite", "readwrite" })
            {
                var e = Assert.ThrowsException<ValueError>(() => np.load(p, mmap_mode: mode));
                StringAssert.Contains(e.Message, $"invalid mode: '{mode}b'");
            }
        }

        [TestMethod]
        public void Mmap_InvalidMode_ListsAllEight()
        {
            string p = Write("a.npy", Arange(6));
            var e = Assert.ThrowsException<ValueError>(() => np.load(p, mmap_mode: "zzz"));
            StringAssert.Contains(e.Message,
                "mode must be one of ['r', 'c', 'r+', 'w+', 'readonly', 'copyonwrite', 'readwrite', 'write'] (got 'zzz')");
        }

        // ---- dtypes that cannot be zero-copy mapped ---------------------------------

        /// <summary>
        ///     Guards a fixed-width string file under mmap: a native <c>'&lt;U1'</c> file (here NumSharp's Char array,
        ///     written as NumPy's <c>'&lt;U1'</c>) maps zero-copy as NumPy's U1 string array, and <c>r+</c> writes
        ///     reach the file. (It was refused while <c>'&lt;U1'</c> read as Char, whose width differs from the file's.)
        /// </summary>
        [TestMethod]
        public void Mmap_StringFile_MapsAsAStringArray()
        {
            string p = Write("c.npy", np.array(new[] { 'A', 'B', 'C' }));
            using (var mapped = (NDArray)np.load(p, mmap_mode: "r"))
            {
                mapped.ToString(true).Should().Be("memmap(['A', 'B', 'C'], dtype='<U1')");
                mapped.flags.owndata.Should().BeFalse();
                mapped.flags.writeable.Should().BeFalse();
            }

            string q = Write("s.npy", np.array(new[] { "ab", "cde" }, dtype: "S3"));
            using (var rw = (NDArray)np.load(q, mmap_mode: "r+"))
                rw[0] = "zz";
            np.load_npy(q).ToString(true).Should().Be("array([b'zz', b'cde'], dtype='|S3')");
        }

        [TestMethod]
        public void Mmap_BigEndian_Rejected_ButNormalLoadWorks()
        {
            string p = MakeBigEndianInt32("be.npy", new[] { 1, 2, 3 });

            // NumSharp byte-swaps big-endian on a normal read, so the crafting is valid…
            var normal = np.load_npy(p);
            Assert.IsTrue(np.array_equal(normal, np.array(new[] { 1, 2, 3 }).astype(NPTypeCode.Int32)));

            // …but a zero-copy view can't swap, so mmap must reject it.
            NotSupportedException exception = Assert.ThrowsException<NotSupportedException>(() => np.load(p, mmap_mode: "r"));
            Assert.AreEqual("Big-endian .npy files cannot be memory-mapped: NumSharp byte-swaps to native on read, " +
                            "which a zero-copy view rules out. Load without mmap_mode.", exception.Message);
        }

        // NumSharp only writes native little-endian, so craft a '>i4' file by flipping the descr's endian
        // byte and byte-swapping the data of a NumSharp-written '<i4' file (header length is unchanged, so
        // the 64-byte alignment is preserved).
        private string MakeBigEndianInt32(string name, int[] values)
        {
            string p = Write(name, np.array(values).astype(NPTypeCode.Int32));
            byte[] b = File.ReadAllBytes(p);

            int headerLen = b[8] | (b[9] << 8);           // v1.0: uint16 LE
            int dataOffset = 10 + headerLen;

            for (int i = 10; i + 2 < dataOffset; i++)     // '<i4' -> '>i4'
                if (b[i] == (byte)'<' && b[i + 1] == (byte)'i' && b[i + 2] == (byte)'4') { b[i] = (byte)'>'; break; }

            for (int i = dataOffset; i + 4 <= b.Length; i += 4)
            {
                (b[i], b[i + 3]) = (b[i + 3], b[i]);
                (b[i + 1], b[i + 2]) = (b[i + 2], b[i + 1]);
            }

            File.WriteAllBytes(p, b);
            return p;
        }
    }
}
