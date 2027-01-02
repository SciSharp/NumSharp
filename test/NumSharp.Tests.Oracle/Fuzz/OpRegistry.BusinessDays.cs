using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Reflection;
using System.Text.Json;
using NumSharp.Backends;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static NDArray ApplyIsBusday(IReadOnlyDictionary<string, JsonElement> parameters, NDArray[] operands)
        {
            using NDScope scope = NDScope.Open();
            object dates;
            if (parameters.TryGetValue("literal", out JsonElement literal))
                dates = FromIterItem(literal);
            else
            {
                bool strings = parameters.ContainsKey("string_dates");
                DType dtype = np.dtype(strings ? "T" : SurfStr(parameters, "dtype"));
                NDArray view = strings ? operands[0].astype(dtype) : parameters.ContainsKey("packed_dates")
                    ? PackedBusinessDates(operands[0], dtype, parameters.ContainsKey("packed_aligned_stride")) : operands[0].view(dtype);
                if (!parameters.ContainsKey("date_scalar"))
                    view.MarkExplicitZeroDimArray();
                dates = parameters.ContainsKey("matrix") ? np.asmatrix(view) : view;
            }

            object holidays = parameters.TryGetValue("holidays", out JsonElement rawHolidays)
                ? FromIterItem(rawHolidays) : Missing.Value;
            object weekmask = parameters.TryGetValue("weekmask", out JsonElement rawWeekmask)
                ? FromIterItem(rawWeekmask) : Missing.Value;
            object calendar = parameters.ContainsKey("calendar") ? np.busdaycalendar("1111111")
                : parameters.TryGetValue("invalid_calendar", out JsonElement incompatibleCalendar) ? FromIterItem(incompatibleCalendar)
                : parameters.ContainsKey("null_calendar") ? null : Missing.Value;
            NDArray output = parameters.ContainsKey("out_array") ? operands[^1] : null;
            if (output is not null && parameters.ContainsKey("out_dtype"))
                output = output.view(np.dtype(SurfStr(parameters, "out_dtype")));
            bool rawOutput = parameters.TryGetValue("raw_output", out JsonElement rawOutputType);
            if (rawOutput)
            {
                DType dtype = np.dtype(rawOutputType.GetString());
                if (parameters.ContainsKey("opaque_overlap"))
                    output = ((NDArray)dates)["::-1"].view(dtype);
                else if (dtype.itemsize == 0 || dtype.hasobject)
                    output = np.empty(operands[0].Shape, dtype);
                else
                {
                    byte[] contents = new byte[checked(operands[0].size * dtype.itemsize)];
                    Array.Fill(contents, (byte)0xaa);
                    output = dtype.isnative ? np.ndarray(operands[0].Shape, dtype, contents)
                        : np.ndarray(operands[0].Shape, np.dtype($"V{dtype.itemsize}"), contents).getfield(dtype);
                }
            }
            object destination = output is not null ? (object)output : parameters.ContainsKey("null_out") ? null : Missing.Value;
            byte[] before = parameters.ContainsKey("preserve_out_on_error") ? output.tobytes() : null;
            NDArray result;
            try
            {
                result = np.is_busday(dates, weekmask, holidays, calendar, destination);
            }
            catch (TypeError) when (before is not null && !before.AsSpan().SequenceEqual(output.tobytes()))
            {
                throw new InvalidOperationException("is_busday modified out after refusing the input cast.");
            }
            if (output is not null && !ReferenceEquals(result, output))
                throw new InvalidOperationException("is_busday must return its supplied output array.");
            if (output is null && parameters.ContainsKey("matrix") && result is not NDMatrix)
                throw new InvalidOperationException("is_busday must allocate a matrix for a matrix input.");
            return scope.Returns(rawOutput ? np.array(result.tobytes()) : result);
        }

        private static NDArray PackedBusinessDates(NDArray values, DType dtype, bool alignedStride)
        {
            int width = alignedStride ? 9 : 10;
            int offset = alignedStride ? 0 : 1;
            long[] ticks = values.ToArray<long>();
            byte[] payload = new byte[checked(ticks.Length * width)];
            for (int i = 0; i < ticks.Length; i++)
            {
                Span<byte> field = payload.AsSpan(width * i + offset, sizeof(long));
                if (dtype.byteorder == '>')
                    BinaryPrimitives.WriteInt64BigEndian(field, ticks[i]);
                else
                    BinaryPrimitives.WriteInt64LittleEndian(field, ticks[i]);
            }
            NDArray fieldArray = np.ndarray(values.Shape, np.dtype(alignedStride ? "V9" : "V10"), payload).getfield(dtype, offset);
            return alignedStride ? fieldArray["::8"] : fieldArray;
        }
    }
}
