using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static bool TryApplyIteratorProtocol(string op, IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops,
            out string result)
        {
            int dot = op.IndexOf('.');
            string member = dot < 0 ? "" : op.Substring(dot + 1);
            if (!member.StartsWith("__", StringComparison.Ordinal) && member != "iter" && member != "debug_print")
            {
                result = null;
                return false;
            }
            string mode = p.TryGetValue("mode", out JsonElement value) ? value.GetString() : "";
            switch (op.Substring(0, dot))
            {
                case "flatiter":
                    result = ApplyFlatProtocol(member, mode, p, ops);
                    return true;
                case "ndenumerate":
                    result = ApplyEnumerateProtocol(member, ops[0]);
                    return true;
                case "ndindex":
                    result = ApplyNDIndexProtocol(member, p["shape"].Deserialize<long[]>());
                    return true;
                case "broadcast":
                    result = ApplyBroadcastProtocol(member, ops);
                    return true;
                case "nditer":
                    result = member == "debug_print" ? ApplyIteratorDebug(ops[0], mode) : ApplyNDIteratorProtocol(member, mode, ops);
                    return true;
                default:
                    result = null;
                    return false;
            }
        }

        private static string ApplyFlatProtocol(string member, string mode, IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops)
        {
            NDArray source = ops[0];
            np.FlatIterator flat = np.flat(source);
            if (flat.size != 0)
                flat.next();
            switch (member)
            {
                case "__array__":
                {
                    using NDArray result = flat.__array__(np.float64, copy: true);
                    bool shared = np.shares_memory(source, result);
                    if (result.flags.writeable && result.size != 0)
                        result.SetAtIndex(73, 0);
                    return $"{Coordinates(result.shape)}|{result.dtype.name}|{Flag(result.flags.writeable)}|"
                           + $"{Flag(result.flags.owndata)}|{Flag(shared)}|{IteratorValues(result)}|{IteratorValues(source)}|{flat.index}";
                }
                case "__len__":
                    return $"{flat.__len__()}|{flat.index}";
                case "__next__":
                    return $"{IntegerText(flat.next())}|{flat.index}|{Coordinates(flat.coords)}";
                case "__iter__":
                    return $"{IntegerText(Pull(flat.GetEnumerator()))}|{IntegerText(Pull(flat.GetEnumerator()))}|{flat.index}";
                case "__getitem__":
                    if (mode == "scalar")
                        return $"|{IntegerText(flat[p["position"].GetInt64()])}|{flat.index}";
                    using (NDArray picked = mode == "slice" ? flat["::-2"] : flat[ops[1]])
                        return $"{Coordinates(picked.shape)}|{IteratorValues(picked)}|{flat.index}";
                case "__setitem__":
                    if (mode == "scalar")
                        flat[p["position"].GetInt64()] = 90;
                    else if (mode == "overlap")
                        flat["::-1"] = source;
                    else if (mode == "slice")
                        flat["::-2"] = ops[^1];
                    else
                        flat[ops[1]] = ops[^1];
                    return $"{IteratorValues(source)}|{flat.index}";
            }

            object other = mode switch
            {
                "flat" => np.flat(ops[1]),
                "array" => ops[1],
                "scalar" => 3,
                _ => null,
            };
            using NDArray compared = member switch
            {
                "__eq__" => flat.__eq__(other),
                "__ne__" => flat.__ne__(other),
                "__lt__" => flat.__lt__(other),
                "__le__" => flat.__le__(other),
                "__gt__" => flat.__gt__(other),
                "__ge__" => flat.__ge__(other),
                _ => throw new ArgumentOutOfRangeException(nameof(member))
            };
            return $"{Coordinates(compared.shape)}|{IteratorValues(compared)}|{flat.index}";
        }

        private static string ApplyEnumerateProtocol(string member, NDArray input)
        {
            np.NDEnumerate iterator = np.ndenumerate(input);
            object fromInner = member == "iter" ? iterator.iter.next() : null;
            (long[] index, object value) = member == "__iter__" ? Pull(iterator.GetEnumerator()) : iterator.__next__();
            string position = $"{Coordinates(index)}|{IntegerText(value)}|{iterator.iter.index}";
            return member == "iter" ? $"{IntegerText(fromInner)}|{position}" : position;
        }

        private static string ApplyNDIndexProtocol(string member, long[] shape)
        {
            np.NDIndex iterator = np.ndindex(shape);
            long[] first = member == "__iter__" ? Pull(iterator.GetEnumerator()) : iterator.__next__();
            bool hasSecond = Array.Exists(shape, dimension => dimension > 1);
            return $"{Coordinates(first)}|{(hasSecond ? Coordinates(iterator.__next__()) : "end")}";
        }

        private static string ApplyBroadcastProtocol(string member, NDArray[] ops)
        {
            using np.Broadcast iterator = np.broadcast(ops);
            object[] first = member == "__iter__" ? Pull(iterator.GetEnumerator()) : iterator.__next__();
            string second = iterator.index < iterator.size ? BroadcastTuple(iterator.__next__()) : "end";
            return $"{BroadcastTuple(first)}|{second}|{iterator.index}";
        }

        private static string BroadcastTuple(object[] tuple)
            => string.Join(",", Array.ConvertAll(tuple, IntegerText));

        private static string ApplyNDIteratorProtocol(string member, string mode, NDArray[] ops)
        {
            string[] flags = mode switch
            {
                "external" => ["zerosize_ok", "external_loop"],
                "delayed" or "reset" => ["zerosize_ok", "external_loop", "buffered", "delay_bufalloc"],
                _ => ["zerosize_ok"]
            };
            string[][] operandFlags = null;
            if (mode == "write")
            {
                operandFlags = new string[ops.Length][];
                operandFlags[0] = ["readwrite"];
                for (int p = 1; p < ops.Length; p++)
                    operandFlags[p] = ["readonly"];
            }
            bool writeback = mode == "writeback";
            if (writeback)
                operandFlags = [["readwrite", "updateifcopy"]];

            using np.NDIterator iterator = np.nditer(ops, flags, operandFlags, writeback ? [np.float64] : null,
                order: 'K', casting: writeback ? "unsafe" : "safe");
            if (mode == "closed")
                iterator.close();
            if (mode == "reset")
                iterator.reset();
            if (mode == "spent")
            {
                while (iterator.MoveNext()) { }
            }

            switch (member)
            {
                case "__len__":
                    return iterator.__len__().ToString(CultureInfo.InvariantCulture);
                case "__next__":
                    return IteratorYield(iterator.__next__());
                case "__copy__":
                {
                    if (mode is "external" or "copy-cursor")
                        IteratorYield(iterator.__next__());
                    using np.NDIterator duplicate = iterator.__copy__();
                    if (duplicate.finished)
                        return "finished";
                    long start = duplicate.iterindex;
                    string current = IteratorYield(duplicate.__next__());
                    return $"{start}|{current}|{iterator.iterindex}";
                }
                case "__iter__":
                {
                    string first = IteratorYield(Pull(iterator.GetEnumerator()), singleArray: ops.Length == 1);
                    string second = IteratorYield(Pull(iterator.GetEnumerator()), singleArray: ops.Length == 1);
                    return $"{first}|{second}|{iterator.iterindex}";
                }
                case "__getitem__":
                {
                    using NDArray sample = iterator[mode == "oob" ? ops.Length : -1];
                    return $"{Coordinates(sample.shape)}:{IteratorValues(sample)}|{Flag(sample.flags.writeable)}";
                }
                case "__setitem__":
                {
                    using NDArray sample = 44;
                    iterator[0] = sample;
                    return IteratorValues(ops[0]);
                }
                case "__enter__":
                    return $"{IteratorYield(iterator.__next__())}|{iterator.iterindex}";
                case "__exit__":
                {
                    string before;
                    using (iterator)
                    {
                        using NDArray sample = 44;
                        iterator[0] = sample;
                        before = IteratorValues(ops[0]);
                    }
                    return $"{before}|{IteratorValues(ops[0])}|{iterator.__len__()}";
                }
                default:
                    throw new ArgumentOutOfRangeException(nameof(member));
            }
        }

        private static string IteratorYield(object current, bool singleArray = false)
        {
            if (current is NDArray array)
            {
                using (array)
                    return $"{Coordinates(array.shape)}:{IteratorValues(array)}";
            }

            NDArray[] operands = (NDArray[])current;
            try
            {
                if (singleArray)
                    return $"{Coordinates(operands[0].shape)}:{IteratorValues(operands[0])}";
                string[] parts = Array.ConvertAll(operands, item => $"{Coordinates(item.shape)}:{IteratorValues(item)}");
                return string.Join("/", parts);
            }
            finally
            {
                foreach (NDArray operand in operands)
                    operand.Dispose();
            }
        }

        private static T Pull<T>(IEnumerator<T> cursor)
            => cursor.MoveNext() ? cursor.Current : throw new StopIteration();

        private static int Flag(bool value) => value ? 1 : 0;

        private static string Coordinates(long[] coordinates) => string.Join(",", coordinates);

        private static string IntegerText(object value)
            => Convert.ToInt64(value, CultureInfo.InvariantCulture).ToString(CultureInfo.InvariantCulture);

        private static string IteratorValues(NDArray array)
        {
            string[] values = new string[array.size];
            for (long i = 0; i < array.size; i++)
                values[i] = IntegerText(array.GetAtIndex(i));
            return string.Join(",", values);
        }

        private static string ApplyIteratorDebug(NDArray data, string mode)
        {
            using np.NDIterator iterator = np.nditer(data, flags: mode == "advanced" ? ["ranged"] : null);
            if (mode == "closed")
                iterator.close();
            else if (mode == "advanced")
            {
                iterator.MoveNext();
                iterator.MoveNext();
            }
            using StringWriter capture = new(CultureInfo.InvariantCulture);
            TextWriter stdout = Console.Out;
            try
            {
                Console.SetOut(capture);
                iterator.debug_print();
            }
            finally
            {
                Console.SetOut(stdout);
            }
            string output = capture.ToString();
            if (mode == "closed")
                return output.Trim();
            MatchCollection fields = Regex.Matches(output, @"^\| (NDim|NOp|IterSize|IterStart|IterEnd|IterIndex): (\d+)\s*$",
                RegexOptions.Multiline);
            string[] state = new string[fields.Count];
            for (int i = 0; i < state.Length; i++)
                state[i] = $"{fields[i].Groups[1].Value}:{fields[i].Groups[2].Value}";
            return string.Join("|", state);
        }
    }
}
