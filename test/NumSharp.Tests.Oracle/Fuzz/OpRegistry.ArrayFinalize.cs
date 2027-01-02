using System;
using System.IO;
using NumSharp.Backends;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string RunArrayFinalize(string owner, string scenario, string path)
        {
            NDArray data = np.arange(6, dtype: DType.Int16);
            return owner switch
            {
                "memmap" => FinalizeMemmap(data, scenario, path),
                "ma.MaskedArray" => FinalizeMasked(data, scenario),
                "ma.mrecords.MaskedRecords" => FinalizeMaskedRecords(scenario),
                _ => FinalizeBasic(data, owner, scenario),
            };
        }

        private static string FinalizeBasic(NDArray data, string owner, string scenario)
        {
            if (owner == "ndarray")
            {
                NDArray receiver = data["::-2"];
                receiver.flags.writeable = false;
                object template = scenario == "sibling" ? np.ma.array(data) : scenario == "scalar" ? 42 : null;
                receiver.__array_finalize__(template);
                return FinalizeArrayState(receiver);
            }
            if (owner == "matrix")
            {
                Shape shape = scenario switch
                {
                    "scalar" => Shape.Scalar,
                    "row" => new Shape(6),
                    "unit-axes" => new Shape(1, 2, 3),
                    "empty" => new Shape(0, 2, 1),
                    "too-many-axes" => new Shape(2, 2, 2),
                    _ => new Shape(3),
                };
                NDArray values = scenario == "strided-row" ? data["::-2"] : np.arange(shape.size, dtype: DType.Int16).reshape(shape);
                NDArray receiver = new NDMatrix(values.Storage.Alias());
                receiver.__array_finalize__(data);
                return FinalizeArrayState(receiver);
            }
            if (owner == "char.chararray")
            {
                DType type = np.dtype(scenario);
                NDArray input = scenario == "U2" ? np.array(new[] { "ab", "cd" }, type) :
                    np.array(new[] { "ab", "cd" }, np.dtype("S2"));
                NDArray receiver = input.view(type, typeof(NDCharArray));
                receiver.__array_finalize__(data);
                return FinalizeArrayState(receiver);
            }

            DType descriptor = scenario == "fields" ? FinalizeRecordType() : np.dtype(scenario);
            NDArray records = np.zeros(new Shape(2), descriptor);
            NDRecArray recordReceiver = new(records.Storage.Alias()) { IsPlainVoidView = descriptor.Meta is VoidDTypeMeta };
            recordReceiver.__array_finalize__(obj: null);
            return $"{FinalizeArrayState(recordReceiver)}:{(descriptor.RecordLayout is not null && !recordReceiver.IsPlainVoidView ? 1 : 0)}";
        }

        private static string FinalizeMemmap(NDArray data, string scenario, string path)
        {
            byte[] bytes = data.tobytes();
            using (FileStream file = File.Create(path))
            {
                file.WriteByte(0);
                file.WriteByte(0);
                file.Write(bytes);
            }
            NDMemmap origin = np.memmap(path, DType.Int16, mode: "r+", offset: 2, shape: new Shape(6));
            NDMemmap receiver = origin;
            object template;
            switch (scenario)
            {
                case "shared":
                    receiver = (NDMemmap)origin["::-2"];
                    template = origin;
                    break;
                case "restore":
                    receiver = (NDMemmap)origin["1:"];
                    receiver.__array_finalize__(obj: null);
                    template = origin;
                    break;
                case "empty":
                    receiver = np.memmap(path, DType.Int16, mode: "r+", offset: 2, shape: new Shape(0));
                    template = origin;
                    break;
                case "independent-mapping":
                    template = np.memmap(path, DType.Int16, mode: "r+", offset: 2, shape: new Shape(6));
                    break;
                default:
                    template = scenario == "none" ? null : np.zeros(new Shape(6), DType.Int16);
                    break;
            }
            receiver.__array_finalize__(template);
            object backing = receiver.@base;
            using NDArray baseArray = backing as NDArray;
            bool hasBase = backing is not null;
            string filename = receiver.filename is null ? "-" : "mapped.bin";
            string offset = receiver.offset is { } bytesOffset ? FormattableString.Invariant($"{bytesOffset}") : "-";
            return $"{FinalizeArrayState(receiver)}:{filename}:{receiver.mode ?? "-"}:{offset}:{(hasBase ? 1 : 0)}";
        }

        private static string FinalizeMasked(NDArray data, string scenario)
        {
            object source = np.ma.array(data, mask: new[] { false, true, false, true, false, true }, fill_value: -8, hard_mask: true);
            NDArray target = data.copy();
            switch (scenario)
            {
                case "plain": source = data; break;
                case "none": source = null; break;
                case "same-address": target = data.reshape(new Shape(2, 3)); break;
                case "reverse":
                    NDArray reversed = data["::-1"];
                    source = np.ma.array(reversed, mask: new[] { true, false, true, false, false, true }, fill_value: -8, hard_mask: true);
                    target = reversed.view();
                    break;
                case "offset": target = data["1:"]; break;
                case "same-length-offset":
                    source = np.ma.array(data[":4"], mask: new[] { false, true, false, true }, fill_value: -8, hard_mask: true);
                    target = data["2:"];
                    break;
                case "f-copy":
                    NDArray rows = data.reshape(new Shape(2, 3));
                    source = np.ma.array(rows, mask: new bool[,] { { false, true, false }, { true, false, true } });
                    target = rows.copy('F');
                    break;
                case "dtype-change": target = data.astype(DType.Single); break;
                case "plain-record-source":
                    NDArray records = np.zeros(new Shape(6), FinalizeRecordType());
                    source = records;
                    target = records.copy();
                    break;
                case "plain-record-target":
                    source = data;
                    target = np.zeros(new Shape(6), FinalizeRecordType());
                    break;
                case "bool-to-record-mask": target = np.zeros(new Shape(6), FinalizeRecordType()); break;
                case "packed-subarray-fill":
                case "empty-subarray-fill":
                    short[] payload = scenario == "packed-subarray-fill" ? [11, 12] : [];
                    DType subarray = np.dtype(DType.Int16.newbyteorder(">"), new long[] { payload.LongLength });
                    DType packed = np.dtype(new[] { new DTypeField("x", subarray) });
                    source = np.ma.array(np.zeros(new Shape(6), packed), fill_value: ValueTuple.Create(payload));
                    target = data.astype(DType.Int32);
                    break;
                case "one-field-to-bool-mask":
                case "many-fields-to-bool-mask":
                    DType fields = scenario == "one-field-to-bool-mask" ? np.dtype(new[] { new DTypeField("x", DType.Int16) }) : FinalizeRecordType();
                    NDMaskedArray structured = np.ma.array(np.zeros(new Shape(6), fields), mask: true);
                    _ = structured.fill_value;
                    NDScope.Track(structured._fill_value);
                    source = structured;
                    break;
            }
            NDMaskedArray receiver = np.ma.array(target, mask: true, fill_value: 42, hard_mask: true);
            return FinalizeMaskState(receiver, source);
        }

        private static string FinalizeMaskedRecords(string scenario)
        {
            DType descriptor = np.dtype(new[] { new DTypeField("x", DType.Int64), new DTypeField("y", DType.Int64) });
            DType maskType = NDRecordMask.MaskRecordType(descriptor);
            NDArray records = np.rec.fromrecords(new[] { (1L, 3L), (2L, 4L) }, descriptor);
            NDMaskedArray receiver = new NDMaskedRecords(records, np.zeros(new Shape(2), maskType));
            object source = scenario switch
            {
                "none" => null,
                "plain" => (object)np.zeros(new Shape(2), descriptor),
                "bool-mask" => np.ma.array(np.array(new[] { 5L, 6L }), mask: new[] { true, false }, fill_value: -9, hard_mask: true),
                "nomask" => np.ma.array(np.array(new[] { 5L, 6L })),
                _ => FinalizeRecordTemplate(descriptor, maskType, scenario == "short"),
            };
            return FinalizeMaskState(receiver, source);
        }

        private static NDMaskedRecords FinalizeRecordTemplate(DType descriptor, DType maskType, bool single)
        {
            NDArray records = np.rec.fromrecords(single ? new[] { (5L, 6L) } : new[] { (5L, 7L), (6L, 8L) }, descriptor);
            NDArray flags = np.rec.fromrecords(single ? new[] { (true, false) } : new[] { (true, false), (false, false) }, maskType);
            return new NDMaskedRecords(records, flags);
        }

        private static string FinalizeMaskState(NDMaskedArray receiver, object template)
        {
            NDMaskedArray source = template as NDMaskedArray;
            try
            {
                receiver.__array_finalize__(template);
                NDArray mask = receiver._mask;
                NDArray fill = receiver._fill_value;
                string maskText = mask is null ? "-" : FinalizeArrayState(mask);
                string fillText = fill is null ? "-" : $"{fill.dtype.str}:{FinalizeHex(fill)}";
                bool shares = mask is not null && source?._mask is { } original && np.shares_memory(mask, original);
                return $"{FinalizeArrayState(receiver._data)}:{maskText}:{fillText}:" +
                    $"{(receiver.hardmask ? 1 : 0)}:{(receiver.sharedmask ? 1 : 0)}:{(shares ? 1 : 0)}";
            }
            finally
            {
                if (receiver._mask is { TrackingScope: null } mask && !ReferenceEquals(mask, source?._mask))
                    NDScope.Track(mask);
                if (receiver._fill_value is { TrackingScope: null } fill && !ReferenceEquals(fill, source?._fill_value))
                    NDScope.Track(fill);
            }
        }

        private static string FinalizeArrayState(NDArray array)
            => $"{array.dtype.str}:{PyRepr(array.shape)}:{PyRepr(array.strides)}:{FinalizeHex(array)}:{(array.flags.writeable ? 1 : 0)}";

        private static string FinalizeHex(NDArray array) => Convert.ToHexString(array.tobytes()).ToLowerInvariant();

        private static DType FinalizeRecordType()
            => np.dtype(new[] { new DTypeField("x", DType.Int16), new DTypeField("y", DType.Int16) });
    }
}
