using System;
using System.Collections.Generic;
using System.Globalization;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text;
using NumSharp.Backends.Strings;

namespace NumSharp
{
    internal static class NDUFuncDispatch
    {
        private static readonly string[] ReductionKeywords = ["axis", "dtype", "out", "keepdims", "initial", "where"];
        private static readonly string[] ScanKeywords = ["axis", "dtype", "out"];

        internal static object Invoke(NDUFunc ufunc, string method, object[] inputs, IReadOnlyDictionary<string, object> kwargs)
        {
            ArgumentNullException.ThrowIfNull(inputs);
            kwargs = PrepareInvocation(ufunc, method, ref inputs, kwargs ?? NDArrayProtocol.EmptyKeywords, out bool reductionTuple);
            List<object> candidates = null;
            List<Type> types = null;
            foreach (object input in inputs)
                CollectOverride(input, ref candidates, ref types);
            if (kwargs.TryGetValue("out", out object output))
            {
                if (output is object[] list)
                {
                    foreach (object item in list)
                        CollectOverride(item, ref candidates, ref types);
                }
                else if (output is ITuple tuple)
                {
                    for (int i = 0; i < tuple.Length; i++)
                        CollectOverride(tuple[i], ref candidates, ref types);
                }
                else
                    CollectOverride(output, ref candidates, ref types);
            }
            if (kwargs.TryGetValue("where", out object where))
                CollectOverride(where, ref candidates, ref types);
            if (candidates is null)
                return Execute(ufunc, method, inputs, kwargs, reductionTuple);

            // Ufunc overrides select the first remaining type with no strict subtype left to try.
            // In particular, an unrelated operand may precede a later subtype of the first operand.
            for (int attempted = 0; attempted < candidates.Count; attempted++)
            {
                for (int i = 0; i < candidates.Count; i++)
                {
                    if (candidates[i] is not INDArrayUFunc candidate || HasLaterSubtype(types, candidates, i))
                        continue;
                    candidates[i] = null;
                    object result = candidate.__array_ufunc__(ufunc, method, inputs, kwargs);
                    if (!ReferenceEquals(result, NDArrayProtocol.NotImplemented))
                        return result;
                    break;
                }
            }
            throw AllDeclined(ufunc, method, inputs, kwargs);
        }

        internal static object InvokeDefault(NDUFunc ufunc, string method, object[] inputs, IReadOnlyDictionary<string, object> kwargs)
        {
            ArgumentNullException.ThrowIfNull(ufunc);
            ArgumentNullException.ThrowIfNull(inputs);
            kwargs ??= NDArrayProtocol.EmptyKeywords;
            foreach (object input in inputs)
            {
                if (input is INDArrayUFunc)
                    return NDArrayProtocol.NotImplemented;
            }
            if (kwargs.TryGetValue("out", out object output) && HasOverride(output) ||
                kwargs.TryGetValue("where", out object where) && where is INDArrayUFunc)
                return NDArrayProtocol.NotImplemented;
            kwargs = PrepareInvocation(ufunc, method, ref inputs, kwargs, out bool reductionTuple);
            return Execute(ufunc, method, inputs, kwargs, reductionTuple);
        }

        private static bool HasOverride(object output)
        {
            if (output is object[] list)
            {
                foreach (object item in list)
                {
                    if (item is INDArrayUFunc)
                        return true;
                }
            }
            else if (output is ITuple tuple)
            {
                for (int i = 0; i < tuple.Length; i++)
                {
                    if (tuple[i] is INDArrayUFunc)
                        return true;
                }
            }
            return output is INDArrayUFunc;
        }

        private static void CollectOverride(object operand, ref List<object> candidates, ref List<Type> types)
        {
            if (operand is not INDArrayUFunc)
                return;
            candidates ??= new List<object>();
            types ??= new List<Type>();
            Type type = operand.GetType();
            if (!types.Contains(type))
            {
                types.Add(type);
                candidates.Add(operand);
            }
        }

        private static bool HasLaterSubtype(List<Type> types, List<object> candidates, int index)
        {
            for (int next = index + 1; next < types.Count; next++)
            {
                if (candidates[next] is not null && types[next].IsSubclassOf(types[index]))
                    return true;
            }
            return false;
        }

        private static IReadOnlyDictionary<string, object> NormalizePositionalOutputs(NDUFunc ufunc, ref object[] inputs,
            IReadOnlyDictionary<string, object> kwargs)
        {
            if (inputs.Length > ufunc.nargs)
                throw ArityError(ufunc, "__call__", inputs.Length);
            if (kwargs.ContainsKey("out"))
                throw new TypeError("cannot specify 'out' as both a positional and keyword argument");

            object[] output = new object[ufunc.nout];
            Array.Copy(inputs, ufunc.nin, output, 0, inputs.Length - ufunc.nin);
            inputs = inputs[..ufunc.nin];
            return new Dictionary<string, object>(kwargs) { ["out"] = output };
        }

        private static IReadOnlyDictionary<string, object> PrepareInvocation(NDUFunc ufunc, string method, ref object[] inputs,
            IReadOnlyDictionary<string, object> kwargs, out bool reductionTuple)
        {
            reductionTuple = false;
            int count = inputs.Length;
            switch (method)
            {
                case "__call__":
                    if (count < ufunc.nin || count > ufunc.nargs)
                        throw ArityError(ufunc, method, count);
                    if (count > ufunc.nin)
                        kwargs = NormalizePositionalOutputs(ufunc, ref inputs, kwargs);
                    break;
                case "outer":
                    ufunc.CheckOuter();
                    if (count != 2)
                        throw ArityError(ufunc, method, count);
                    break;
                case "reduce":
                case "accumulate":
                case "reduceat":
                    ufunc.CheckReduction(method);
                    int required = method == "reduceat" ? 2 : 1;
                    string[] keywordNames = method == "reduce" ? ReductionKeywords : ScanKeywords;
                    if (count < required || count > required + keywordNames.Length)
                        throw ArityError(ufunc, method, count);
                    if (count > required)
                    {
                        Dictionary<string, object> positionalKeywords = new(kwargs);
                        for (int index = required; index < count; index++)
                        {
                            string name = keywordNames[index - required];
                            if (!positionalKeywords.TryAdd(name, inputs[index]))
                                throw new TypeError(string.Create(CultureInfo.InvariantCulture,
                                    $"{method}() given argument for {name} by name and position (position {index})"));
                        }
                        kwargs = positionalKeywords;
                        inputs = inputs[..required];
                    }
                    break;
                case "at":
                    if (kwargs.Count != 0)
                        throw new TypeError("at() takes no keyword arguments");
                    if (count < 2 || count > 3)
                        throw ArityError(ufunc, method, count);
                    ufunc.CheckAt(count == 3);
                    break;
                default:
                    throw new AttributeError($"'numpy.ufunc' object has no attribute '{method}'");
            }
            CheckKeywords(ufunc, method, kwargs);
            if (kwargs.TryGetValue("sig", out object signature))
            {
                if (kwargs.ContainsKey("signature"))
                    throw new TypeError("cannot specify both 'sig' and 'signature'");
                Dictionary<string, object> signatureKeywords = new(kwargs) { ["signature"] = signature };
                signatureKeywords.Remove("sig");
                kwargs = signatureKeywords;
            }
            if (!kwargs.TryGetValue("out", out object output))
                return kwargs;
            if (ufunc.nout == 2 && output is not (null or object[] or ITuple))
                throw new TypeError("'out' must be a tuple of arrays");
            (object first, object second) = Outputs(output, ufunc.nout);
            reductionTuple = method is ("reduce" or "reduceat" or "accumulate") &&
                output is (object[] or ITuple) && first is not (NDArray or NDMaskedArray);
            Dictionary<string, object> normalized = new(kwargs);
            if (first is null && second is null)
                normalized.Remove("out");
            else
                normalized["out"] = ufunc.nout == 1 ? new object[] { first } : new object[] { first, second };
            return normalized;
        }

        private static TypeError AllDeclined(NDUFunc ufunc, string method, object[] inputs, IReadOnlyDictionary<string, object> kwargs)
        {
            StringBuilder args = new StringBuilder();
            List<string> types = new List<string>();
            foreach (object input in inputs)
            {
                args.Append(", ").Append(NDPyObject.Repr(input));
                types.Add($"'{ProtocolTypeName(input)}'");
            }
            foreach (KeyValuePair<string, object> argument in kwargs)
            {
                args.Append(", ").Append(argument.Key).Append('=');
                if (argument.Key == "out" && argument.Value is object[] outputs)
                {
                    args.Append('(');
                    for (int i = 0; i < outputs.Length; i++)
                    {
                        if (i != 0)
                            args.Append(", ");
                        args.Append(NDPyObject.Repr(outputs[i]));
                        types.Add($"'{ProtocolTypeName(outputs[i])}'");
                    }
                    if (outputs.Length == 1)
                        args.Append(',');
                    args.Append(')');
                }
                else
                    args.Append(NDPyObject.Repr(argument.Value));
            }
            return new TypeError($"operand type(s) all returned NotImplemented from __array_ufunc__({ufunc}, '{method}'{args}): " +
                string.Join(", ", types));
        }

        private static string ProtocolTypeName(object operand) => operand switch
        {
            INDArrayUFunc candidate => candidate.GetType().Name,
            NDArray array => array.ReprClassName == "array" ? "ndarray" : array.ReprClassName,
            NDMaskedRecords => "MaskedRecords",
            NDMaskedArray => "MaskedArray",
            _ => NDPyObject.TypeName(operand),
        };

        private static object Execute(NDUFunc ufunc, string method, object[] inputs, IReadOnlyDictionary<string, object> kwargs,
            bool reductionTuple)
        {
            if (reductionTuple)
                throw new TypeError("return arrays must be of ArrayType");
            if (method == "at" && inputs[0] is not (NDArray or NDMaskedArray))
                throw new TypeError("first operand must be array");
            if (Keyword(kwargs, "signature") is not null)
                throw new NotSupportedException("The default ufunc route supports automatic signature selection.");
            if (kwargs.TryGetValue("subok", out object subokValue) && subokValue is not bool)
                throw new TypeError("'subok' must be a boolean");
            bool subok = subokValue is not false;
            string casting = (string)Keyword(kwargs, "casting") ?? "same_kind";
            char order = ReadOrder(Keyword(kwargs, "order"));
            if ((method == "outer" || ufunc.nout == 2) && (casting != "same_kind" || order != 'K'))
                throw new NotSupportedException("The default ufunc route for outer and paired results uses same_kind casting and order K.");
            using NDScope scope = NDScope.Open();
            NDArray first = Operand(inputs[0]);
            bool hasSecond = method == "outer" || method == "__call__" && ufunc.nin == 2;
            NDArray second = hasSecond ? Operand(inputs[1]) : null;
            if (!subok && (method != "outer" || first is not NDMatrix && second is not NDMatrix))
            {
                first = first?.__array__();
                second = second?.__array__();
            }
            object output = Keyword(kwargs, "out");
            (object firstOut, object secondOut) = Outputs(output, ufunc.nout);
            NDArray where = Operand(Keyword(kwargs, "where"));
            NDArray out1 = OutputArray(firstOut);
            NDArray out2 = OutputArray(secondOut);
            DType dtype = AsDType(Keyword(kwargs, "dtype"));
            object result;
            switch (method)
            {
                case "__call__":
                    if (ufunc.__name__ == "negative" && dtype is null && first?.dtype.Meta is VoidDTypeMeta)
                        throw new UFuncNoLoopError(ufunc.__name__, 1, first.dtype.Meta, null);
                    if (ufunc.nout == 2)
                    {
                        result = ufunc.__call__(first, second, (out1, out2), where, dtype);
                        break;
                    }
                    result = ufunc.__call__(first, second, @out: out1, where: where, dtype: dtype,
                        axes: (int[][])Keyword(kwargs, "axes"), axis: (int?)Keyword(kwargs, "axis"),
                        keepdims: (bool?)Keyword(kwargs, "keepdims"), casting: casting, order: order);
                    break;
                case "reduce":
                    result = ufunc.reduce(first, Axis(kwargs), dtype, out1, Keyword(kwargs, "keepdims") is true,
                        kwargs.TryGetValue("initial", out object initial) ? initial : Missing.Value, where);
                    break;
                case "accumulate":
                    result = ufunc.accumulate(first, Axis(kwargs), dtype, out1);
                    break;
                case "reduceat":
                    result = ufunc.reduceat(first, inputs[1], Axis(kwargs), dtype, out1);
                    break;
                case "outer":
                    result = ufunc.nout == 1 ? ufunc.outer(first, second, out1, where, dtype)
                        : ufunc.outer(first, second, (out1, out2), where, dtype);
                    break;
                default:
                    ufunc.at(first, inputs[1], inputs.Length == 3 ? inputs[2] : Missing.Value);
                    return null;
            }

            NDMaskedArray masked = subok ? inputs[0] as NDMaskedArray ?? (hasSecond ? inputs[1] as NDMaskedArray : null) : null;
            NDRecArray record = subok ? inputs[0] as NDRecArray ?? (hasSecond ? inputs[1] as NDRecArray : null) : null;
            if (inputs[0] is (NDMatrix or NDCharArray) || hasSecond && inputs[1] is (NDMatrix or NDCharArray))
                record = null;  // The np route already picked the class it wraps.
            if (method == "outer" && (masked is not null || firstOut is NDMaskedArray || secondOut is NDMaskedArray))
            {
                long[] dimensions = new long[first.ndim + second.ndim];
                first.Shape.dimensions.CopyTo(dimensions, 0);
                dimensions.AsSpan(first.ndim).Fill(1);
                Shape shape = new(dimensions, copy: false);
                NDArray expanded = first.reshape(shape);
                object left = inputs[0] is NDMaskedArray source ? (object)new NDMaskedArray(expanded, source._mask?.reshape(shape)) : expanded;
                inputs = [left, inputs[1]];
                method = "__call__";
            }

            if (result is ValueTuple<NDArray, NDArray> pair)
            {
                if (masked is null && firstOut is not NDMaskedArray && secondOut is not NDMaskedArray)
                    return scope.Returns((WrapRecord(scope, record, pair.Item1, firstOut), WrapRecord(scope, record, pair.Item2, secondOut)));
                return (Wrap(scope, masked, record, pair.Item1, firstOut, ufunc, method, inputs, 0),
                        Wrap(scope, masked, record, pair.Item2, secondOut, ufunc, method, inputs, 1));
            }
            return Wrap(scope, masked, record, (NDArray)result, firstOut, ufunc, method, inputs, 0);
        }

        private static object Wrap(NDScope scope, NDMaskedArray masked, NDRecArray record, NDArray result, object output,
            NDUFunc ufunc, string method, object[] inputs, int index)
        {
            if (output is NDArray)
                return scope.Returns(result);
            if (output is NDMaskedArray maskOut)
            {
                if (method == "__call__")
                    return maskOut.__array_wrap__(maskOut, ((ufunc.__name__, ufunc.nin), inputs, index));
                return maskOut;
            }
            if (masked is null)
                return WrapRecord(scope, record, result, output);

            NDMaskedArray wrapped = method == "__call__"
                ? masked.__array_wrap__(result, ((ufunc.__name__, ufunc.nin), inputs, index))
                : masked.__array_wrap__(result);
            if (masked is NDMaskedRecords)
                wrapped = NDMaskedRecords.WrapNumericResult(wrapped);
            return MaskedArrayModule.Yield(scope, wrapped);
        }

        private static NDArray WrapRecord(NDScope scope, NDRecArray record, NDArray result, object output)
            => scope.Returns(record is not null && output is null ? NDRecArray.WrapRecordResult(result) : result);

        private static object Keyword(IReadOnlyDictionary<string, object> kwargs, string name)
            => kwargs.TryGetValue(name, out object value) ? value : null;

        private static char ReadOrder(object value)
        {
            string text = value switch
            {
                null => "K",
                char order => order.ToString(),
                string order => order,
                _ => throw new TypeError($"order must be str, not {NDPyObject.TypeName(value)}"),
            };
            char code = text.Length == 1 ? char.ToUpperInvariant(text[0]) : '\0';
            if (code is not ('C' or 'F' or 'A' or 'K'))
                throw new ValueError($"order must be one of 'C', 'F', 'A', or 'K' (got {NDPyObject.Repr(text)})");
            return code;
        }

        private static void CheckKeywords(NDUFunc ufunc, string method, IReadOnlyDictionary<string, object> kwargs)
        {
            if (kwargs.Count == 0)
                return;
            foreach (string key in kwargs.Keys)
            {
                bool supported = key is "out" or "dtype" || (method switch
                {
                    "__call__" => key is "casting" or "order" or "subok" or "sig" or "signature" ||
                        (ufunc.signature is null ? key == "where" : key is "axes" or "axis" or "keepdims"),
                    "outer" => key is "where" or "casting" or "order" or "subok" or "sig" or "signature",
                    "reduce" => key is "axis" or "keepdims" or "initial" or "where",
                    _ => key == "axis",
                });
                if (!supported)
                {
                    string name = method == "__call__" ? ufunc.__name__ : method;
                    throw new TypeError($"{name}() got an unexpected keyword argument '{key}'");
                }
            }
        }

        private static DType AsDType(object value) => value switch
        {
            null => null,
            DType dtype => dtype,
            Type type => DType.From(type),
            string text => (DType)text,
            _ => throw new TypeError($"Cannot interpret '{NDPyObject.Str(value)}' as a data type"),
        };

        private static NDAxis? Axis(IReadOnlyDictionary<string, object> kwargs)
        {
            if (!kwargs.TryGetValue("axis", out object value))
                return (NDAxis?)0;
            return value switch
            {
                null => null,
                NDAxis axis => axis,
                int axis => (NDAxis?)axis,
                int[] axes => (NDAxis?)axes,
                _ => throw new TypeError($"'{NDPyObject.TypeName(value)}' object cannot be interpreted as an integer"),
            };
        }

        private static NDArray Operand(object input) => input switch
        {
            null => null,
            NDMaskedArray masked => masked._data,
            _ => NDArray.FromPythonOperand(input),
        };

        private static NDArray OutputArray(object output) => output switch
        {
            null => null,
            NDArray a => a,
            NDMaskedArray masked => masked._data,
            _ => throw new TypeError("return arrays must be of ArrayType"),
        };

        private static (object, object) Outputs(object output, int expected)
        {
            if (output is object[] array)
            {
                if (array.Length != expected)
                    throw new ValueError("The 'out' tuple must have exactly one entry per ufunc output");
                return (array[0], expected == 2 ? array[1] : null);
            }
            if (output is ITuple tuple)
            {
                if (tuple.Length != expected)
                    throw new ValueError("The 'out' tuple must have exactly one entry per ufunc output");
                return (tuple[0], expected == 2 ? tuple[1] : null);
            }
            return (output, null);
        }

        private static TypeError ArityError(NDUFunc ufunc, string method, int supplied)
        {
            if (method == "outer")
                return new TypeError("exactly two arguments expected");
            if (method == "__call__")
                return new TypeError(string.Create(CultureInfo.InvariantCulture,
                    $"{ufunc.__name__}() takes from {ufunc.nin} to {ufunc.nargs} positional arguments but {supplied} {(supplied == 1 ? "was" : "were")} given"));
            int minimum = method is "at" or "reduceat" ? 2 : 1;
            int maximum = method switch { "at" => 3, "accumulate" => 4, "reduceat" => 5, _ => 7 };
            bool tooFew = supplied < minimum;
            return new TypeError(string.Create(CultureInfo.InvariantCulture,
                $"{method}() takes {(tooFew ? "at least" : "at most")} {(tooFew ? minimum : maximum)} arguments ({supplied} given)"));
        }
    }
}
