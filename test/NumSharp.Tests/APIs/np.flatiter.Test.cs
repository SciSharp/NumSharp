using System;
using System.Collections.Generic;
using System.Linq;

namespace NumSharp.Tests.APIs
{
    /// <summary>
    /// np.FlatIterator (arr.flatiter / np.flat) parity gate. Every expectation was probed against
    /// NumPy 2.4.2's flatiter. The headline capability over NumSharp's raveled <c>arr.flat</c> is
    /// write-through in logical C-order for ANY memory layout.
    /// </summary>
    [TestClass]
    public class np_flatiter_tests
    {
        private static long S(object x) => x is NDArray nd ? Convert.ToInt64(nd.GetAtIndex(0)) : Convert.ToInt64(x);
        private static string Seq(IEnumerable<object> xs) => "[" + string.Join(",", xs.Select(Convert.ToInt64)) + "]";

        [TestMethod]
        public void WriteThrough_Transposed_HitsBase()
        {
            // The defect arr.flat cannot do: a transposed array's flat write is lost via reshape-copy.
            var a = np.arange(6).reshape(2, 3);
            var t = a.T;                       // (3,2) non-contiguous
            Assert.IsFalse(t.Shape.IsContiguous);
            t.flatiter[0] = 99;                // numpy: t.flat[0]=99 -> t[0,0]=99, shares base with a
            Assert.AreEqual(99L, S(t[0, 0]));
            Assert.AreEqual(99L, S(a[0, 0]));
        }

        [TestMethod]
        public void Iterates_COrder_RegardlessOfLayout()
        {
            var a = np.arange(6).reshape(2, 3);
            Assert.AreEqual("[0,1,2,3,4,5]", Seq(a.flatiter.Cast<object>()));
            Assert.AreEqual("[0,3,1,4,2,5]", Seq(a.T.flatiter.Cast<object>()));          // transposed, logical C-order
            Assert.AreEqual("[3,4,5,0,1,2]", Seq(a["::-1"].flatiter.Cast<object>()));    // a[::-1] flips axis0
            Assert.AreEqual("[2,1,0,5,4,3]", Seq(a[":, ::-1"].flatiter.Cast<object>())); // reverse within each row
        }

        [TestMethod]
        public void Single_Get_Negative_And_Cursor()
        {
            var a = np.arange(6).reshape(2, 3);
            var f = a.flatiter;
            Assert.AreEqual(3L, S(f[3]));
            Assert.AreEqual(5L, S(f[-1]));
            Assert.AreEqual(6L, f.size);
            Assert.AreEqual(0L, f.index);
            CollectionAssert.AreEqual(new long[] { 0, 0 }, f.coords);

            Assert.AreEqual(0L, Convert.ToInt64(f.next()));
            Assert.AreEqual(1L, f.index);
            CollectionAssert.AreEqual(new long[] { 0, 1 }, f.coords);
        }

        [TestMethod]
        public void SliceSelection_EndsAtStorageBoundaryAndSkipsUnselectedBroadcastElements()
        {
            using NDArray data = np.arange(256, dtype: np.int16);
            using NDArray tail = data["253:"];
            using NDArray selected = tail.flatiter["::2"];
            CollectionAssert.AreEqual(new short[] { 253, 255 }, selected.ToArray<short>());

            // A short slice over a large stride-zero array needs storage only for its result.
            long length = (long)int.MaxValue + 3;
            using NDArray scalar = NDArray.Scalar((short)42);
            using NDArray broadcast = np.broadcast_to(scalar, Shape.Vector(length));
            using NDArray lastTwo = broadcast.flatiter["-2:"];
            CollectionAssert.AreEqual(new short[] { 42, 42 }, lastTwo.ToArray<short>());
        }

        [TestMethod]
        public void PackedNonNativeField_PreservesGatherBytesAndSwapsScalarAndScatter()
        {
            // NumPy 2.5.4: flat[[1,0]] retains >i4, flat[np.array(1)] returns a native scalar,
            // and assigning native int32 into the field writes big-endian bytes through the original strides.
            using NDArray packed = np.ndarray(Shape.Vector(2), np.dtype("V5"),
                new byte[] { 1, 0, 0, 0, 10, 2, 0, 0, 0, 20 });
            using NDArray field = packed.getfield(np.dtype(">i4"), 1);
            using NDArray picked = field.flatiter[new[] { 1, 0 }];
            Assert.AreEqual(">i4", picked.dtype.str);
            Assert.IsTrue(picked.flags.owndata);
            Assert.AreEqual("000000140000000A", Convert.ToHexString(picked.tobytes()));

            using NDArray index = np.array(1);
            using NDArray value = field.flatiter[index];
            Assert.IsTrue(value.dtype.isnative);
            Assert.AreEqual(20, value.GetAtIndex<int>(0));

            using NDArray rhs = np.array(new[] { 257, 258 });
            field.flatiter[new[] { 1, 0 }] = rhs;
            Assert.AreEqual("01000001020200000101", Convert.ToHexString(packed.tobytes()));
        }

        [TestMethod]
        public void ScalarArrayIndex_TrimsTextAndKeepsStructuredScalarAlias()
        {
            using NDArray index = np.array(0);
            using NDArray text = np.array(new[] { "a" }, np.dtype("U2"));
            using NDArray value = text.flatiter[index];
            Assert.AreEqual("<U1", value.dtype.str);

            using NDArray booleans = np.ndarray(Shape.Vector(1), DType.Boolean, new byte[] { 2 });
            using NDArray boolean = booleans.flatiter[index];
            Assert.AreEqual("01", Convert.ToHexString(boolean.tobytes()));
            using NDArray select = np.array(true);
            using NDArray singleFalse = np.array(new[] { 0 });
            booleans.flatiter[select] = singleFalse;
            Assert.IsFalse(booleans.GetAtIndex<bool>(0));

            using NDArray records = np.rec.fromrecords(new[] { (1, 2), (3, 4) }, formats: "i4,i4", names: "x,y");
            using NDArray record = records.flatiter[index];
            Assert.IsInstanceOfType<NDRecord>(record);
            using NDArray replacement = NDArray.Scalar(9);
            record["x"] = replacement;
            using NDArray field = records["x"];
            Assert.AreEqual(9, field.GetAtIndex<int>(0));
        }

        [TestMethod]
        public void ScatterReadsAliasedMaskAndNativeIndicesAfterEachStore()
        {
            using NDArray booleans = np.array(new[] { true, false, true, true });
            using NDArray mask = booleans["::-1"];
            using NDArray clear = np.array(false);
            booleans.flatiter[mask] = clear;
            CollectionAssert.AreEqual(new[] { false, false, true, true }, booleans.ToArray<bool>());

            using NDArray numbers = np.array(new long[] { 1, 0, 2 });
            using NDArray indices = numbers[":2"];
            using NDArray values = np.array(new long[] { 2, 8 });
            numbers.flatiter[indices] = values;
            CollectionAssert.AreEqual(new long[] { 1, 2, 8 }, numbers.ToArray<long>());
        }

        [TestMethod]
        public void ArrayIndexRejectsDisposedWrappers()
        {
            using NDArray data = np.array(new[] { 3, 4 });
            using NDArray backing = np.array(0);
            NDArray retiredIndex = backing.view();
            retiredIndex.Dispose();
            Assert.ThrowsException<ObjectDisposedException>(() => data.flatiter[retiredIndex].Dispose());
            using NDArray value = np.array(5);
            Assert.ThrowsException<ObjectDisposedException>(() => data.flatiter[retiredIndex] = value);
            NDArray retiredValue = value.view();
            retiredValue.Dispose();
            Assert.ThrowsException<ObjectDisposedException>(() => data.flatiter[backing] = retiredValue);
        }

        [TestMethod]
        public void Base_Points_At_Source()
        {
            var a = np.arange(6).reshape(2, 3);
            Assert.IsTrue(ReferenceEquals(a, a.flatiter.Base));
        }

        [TestMethod]
        public void SliceSet_And_StepSet_WriteThrough()
        {
            var c = np.arange(6).reshape(2, 3);
            c.flatiter["1:4"] = np.array(new[] { 10, 20, 30 });
            CollectionAssert.AreEqual(new long[] { 0, 10, 20, 30, 4, 5 }, c.flatten().ToArray<long>());

            var d = np.arange(6).reshape(2, 3);
            d.flatiter["::2"] = np.array(new[] { -1 });   // scalar broadcast
            CollectionAssert.AreEqual(new long[] { -1, 1, -1, 3, -1, 5 }, d.flatten().ToArray<long>());
        }

        [TestMethod]
        public void FancySet_Negative_WriteThrough_And_FancyGet()
        {
            var e = np.arange(6);
            e.flatiter[new[] { -1, -2 }] = np.array(new[] { 99, 88 });
            CollectionAssert.AreEqual(new long[] { 0, 1, 2, 3, 88, 99 }, e.flatten().ToArray<long>());

            var b = np.arange(6).reshape(2, 3);
            CollectionAssert.AreEqual(new long[] { 1, 3, 5 }, b.flatiter[new[] { 1, 3, 5 }].ToArray<long>());
        }

        [TestMethod]
        public void Copy_Is_1D_COrder()
        {
            var a = np.arange(6).reshape(2, 3);
            var cp = a.flatiter.copy();
            Assert.AreEqual(1, cp.shape.Length);
            Assert.AreEqual(6, cp.shape[0]);
            CollectionAssert.AreEqual(new long[] { 0, 1, 2, 3, 4, 5 }, cp.ToArray<long>());
        }

        [TestMethod]
        public void OutOfRange_Raises_IndexError()
        {
            var a = np.arange(6).reshape(2, 3);
            var ex = Assert.ThrowsException<IndexError>(() => { var _ = a.flatiter[10]; });
            StringAssert.Contains(ex.Message, "index 10 is out of bounds for size 6");
        }

        [TestMethod]
        public void PastEnd_Coords_LeadingAxisNotWrapped()
        {
            // numpy: after exhausting a.flat, index==size and coords==(2,0) for shape (2,3) — the
            // slowest axis holds the raw remainder, it is NOT reduced mod dim[0].
            var a = np.arange(6).reshape(2, 3);
            var f = a.flatiter;
            foreach (var _ in f) { }
            Assert.AreEqual(6L, f.index);
            CollectionAssert.AreEqual(new long[] { 2, 0 }, f.coords);
        }

        [TestMethod]
        public void CrossDtype_Set_UsesNumPyCasting()
        {
            // Assigning an IN-RANGE float to an integer dtype truncates toward zero (NumPy), NOT round
            // (Convert). Casting to a float dtype is exact.
            var ai = np.zeros(new Shape(3), NPTypeCode.Int32);
            ai.flatiter[0] = 3.7;    // -> 3
            ai.flatiter[1] = -3.7;   // -> -3
            Assert.AreEqual(3L, S(ai.flatiter[0]));
            Assert.AreEqual(-3L, S(ai.flatiter[1]));

            // An OUT-OF-RANGE weak scalar (a C# primitive — NumSharp's NEP50 analog of a Python
            // int/float) into an integer dtype RAISES, matching NumPy 2.4.2's a.flat[i]=v; it does NOT
            // wrap to 44. NumPy's iter_ass_subscript replaces PyArray_Pack's OverflowError with
            // "ValueError: Error setting single item of array." for an integer index; the pack's own
            // error is kept as the inner exception.
            var u8 = np.zeros(new Shape(1), NPTypeCode.Byte);
            var ex = Assert.ThrowsException<ValueError>(() => { u8.flatiter[0] = 300; });
            Assert.AreEqual("Error setting single item of array.", ex.Message);
            Assert.IsInstanceOfType(ex.InnerException, typeof(OverflowError));
            StringAssert.Contains(ex.InnerException.Message, "Python integer 300 out of bounds for uint8");

            // A float whose TRUNCATED value is out of range also raises (128.0 -> 128, OOB for int8),
            // but an in-range boundary float truncates and stores (127.9 -> 127).
            var i1 = np.zeros(new Shape(1), NPTypeCode.SByte);
            Assert.ThrowsException<ValueError>(() => { i1.flatiter[0] = 128.0; });
            i1.flatiter[0] = 127.9;
            Assert.AreEqual(127L, S(i1.flatiter[0]));

            var ad = np.zeros(new Shape(1), NPTypeCode.Double);
            ad.flatiter[0] = 5;      // int -> double exact
            Assert.AreEqual(5.0, Convert.ToDouble(ad.flatiter[0]), 1e-12);
        }

        // One documented divergence remains (the OOB-wrap divergence was resolved — scalar assignment
        // now RAISES like NumPy, see CrossDtype_Set_UsesNumPyCasting). Pinned so it is explicit, not silent.
        [TestMethod]
        [Misaligned]
        public void KnownDivergence_SpentCoords()
        {
            // coords at the EXHAUSTED position (index==size) on a truly non-contiguous array is
            // implementation-defined; NumSharp returns the arithmetic continuation (4,0,0), NumPy an
            // internal artifact (0,0,0). Every in-range coord is bit-exact (proven elsewhere).
            var t = np.arange(24).reshape(2, 3, 4).astype(NPTypeCode.Int64).T; // (4,3,2), non-contig
            var f = t.flatiter;
            foreach (var _ in f) { }
            CollectionAssert.AreEqual(new long[] { 4, 0, 0 }, f.coords);
        }

        [TestMethod]
        public void ZeroD_Flatiter()
        {
            var z = NDArray.Scalar(5L);
            Assert.AreEqual(1L, z.flatiter.size);
            Assert.AreEqual(5L, S(z.flatiter[0]));
        }

        [TestMethod]
        public void Iteration_SharesCursor_Resumes()
        {
            // numpy's iter(f) is f: a second pass resumes where the first stopped.
            var a = np.arange(4);
            var f = a.flatiter;
            f.next(); f.next();                    // consumed 0,1
            var rest = f.Cast<object>().Select(Convert.ToInt64).ToArray();
            CollectionAssert.AreEqual(new long[] { 2, 3 }, rest);
        }
    }

    /// <summary>
    /// Typed, by-reference flat iteration — np.flat&lt;T&gt;(a) and a.flatiter.AsTyped&lt;T&gt;(). The
    /// unboxed counterpart of arr.flatiter: yields <c>ref T</c> in logical C-order (matching the boxed
    /// flatiter's order), write-through for every layout. Reuses the NDIterRef engine pinned to C-order,
    /// so the ORDER expectations mirror np_flatiter_tests exactly, just typed and by reference.
    /// </summary>
    [TestClass]
    public class np_flat_typed_tests
    {
        private static long[] RefSeq(NDArray a)
        {
            var xs = new List<long>();
            foreach (ref long x in np.flat<long>(a)) xs.Add(x);
            return xs.ToArray();
        }

        private static long[] AsTypedSeq(NDArray a)
        {
            var xs = new List<long>();
            foreach (ref long x in a.flatiter.AsTyped<long>()) xs.Add(x);
            return xs.ToArray();
        }

        [TestMethod]
        public void RefIterates_COrder_RegardlessOfLayout()
        {
            // Bit-for-bit the same C-order the boxed flatiter walks (see np_flatiter_tests).
            var a = np.arange(6).reshape(2, 3);   // int64 (arange)
            CollectionAssert.AreEqual(new long[] { 0, 1, 2, 3, 4, 5 }, RefSeq(a));
            CollectionAssert.AreEqual(new long[] { 0, 3, 1, 4, 2, 5 }, RefSeq(a.T));           // transposed
            CollectionAssert.AreEqual(new long[] { 3, 4, 5, 0, 1, 2 }, RefSeq(a["::-1"]));     // flip axis0
            CollectionAssert.AreEqual(new long[] { 2, 1, 0, 5, 4, 3 }, RefSeq(a[":, ::-1"]));  // reverse each row
            CollectionAssert.AreEqual(new long[] { 0, 2, 3, 5 }, RefSeq(a[":, ::2"]));         // stepped
        }

        [TestMethod]
        public void AsTyped_Matches_Static_And_BoxedOrder()
        {
            var a = np.arange(6).reshape(2, 3).T; // non-contiguous
            var boxed = a.flatiter.Cast<object>().Select(Convert.ToInt64).ToArray();
            CollectionAssert.AreEqual(boxed, RefSeq(a));
            CollectionAssert.AreEqual(boxed, AsTypedSeq(a));
        }

        [TestMethod]
        public void Ref_WriteThrough_COrder_Transposed()
        {
            // Writing through the ref in C-order lands on the shared buffer; the defect arr.flat can't do.
            var w = np.arange(6).reshape(2, 3).T;  // (3,2) view over buffer [0,1,2,3,4,5]
            long i = 0;
            foreach (ref long x in np.flat<long>(w, writeable: true)) x = i++;
            // C-order visited every physical element once, assigning its C-order rank -> flatiter reads 0..5.
            CollectionAssert.AreEqual(new long[] { 0, 1, 2, 3, 4, 5 },
                w.flatiter.Cast<object>().Select(Convert.ToInt64).ToArray());
        }

        [TestMethod]
        public void AsTyped_WriteThrough()
        {
            var w = np.arange(6).reshape(2, 3).T;
            foreach (ref long x in w.flatiter.AsTyped<long>(writeable: true)) x += 100;
            // every physical element +100 -> buffer [100..105], read back in C-order of the transposed view
            CollectionAssert.AreEqual(new long[] { 100, 103, 101, 104, 102, 105 },
                w.flatiter.Cast<object>().Select(Convert.ToInt64).ToArray());
        }

        [TestMethod]
        public void ZeroD_Yields_Scalar()
        {
            var z = NDArray.Scalar(5L);
            CollectionAssert.AreEqual(new long[] { 5 }, RefSeq(z));
        }

        [TestMethod]
        public void Empty_Yields_Nothing()
        {
            CollectionAssert.AreEqual(new long[] { }, RefSeq(np.arange(0)));
        }

        [TestMethod]
        public void DtypeMismatch_Throws()
        {
            // arange is int64; asking for ref double would reinterpret bytes -> refused.
            Assert.ThrowsException<ArgumentException>(() =>
            {
                foreach (ref double x in np.flat<double>(np.arange(3))) { }
            });
        }

        [TestMethod]
        public void Broadcast_Read_COrder_But_Writeable_Refused()
        {
            var bc = np.broadcast_to(np.arange(3), new Shape(2, 3)); // read-only, stride-0
            CollectionAssert.AreEqual(new long[] { 0, 1, 2, 0, 1, 2 }, RefSeq(bc));
            Assert.ThrowsException<ArgumentException>(() =>
            {
                foreach (ref long x in np.flat<long>(bc, writeable: true)) { }
            });
        }

        [TestMethod]
        public void Float_Dtype_EndToEnd()
        {
            var f = np.arange(4).astype(NPTypeCode.Double).reshape(2, 2).T; // non-contiguous double
            double s = 0;
            foreach (ref double x in np.flat<double>(f)) s += x;
            Assert.AreEqual(6.0, s, 1e-12);
        }

        [TestMethod]
        public void ReEnumeration_Restarts()
        {
            // Unlike the boxed flatiter (which shares a cursor and RESUMES), the typed value holds no
            // state — each foreach builds a fresh iterator, so a second pass restarts from the beginning.
            var a = np.arange(4);
            var it = np.flat<long>(a);
            var first = new List<long>();
            foreach (ref long x in it) first.Add(x);
            var second = new List<long>();
            foreach (ref long x in it) second.Add(x);
            CollectionAssert.AreEqual(new long[] { 0, 1, 2, 3 }, first.ToArray());
            CollectionAssert.AreEqual(new long[] { 0, 1, 2, 3 }, second.ToArray());
        }
    }
}
