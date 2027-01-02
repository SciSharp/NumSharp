using System;
using System.Collections.Generic;
using System.Text.Json;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string VectorizePropertyText(string op, IReadOnlyDictionary<string, JsonElement> parameters)
        {
            using NDScope scope = NDScope.Open();
            string scenario = parameters["case"].GetString();
            return op switch
            {
                "vectorize.cache" => VectorizeCache(scenario),
                "vectorize.excluded" => VectorizeExcluded(scenario),
                "vectorize.otypes" => VectorizeOtypes(scenario),
                "vectorize.pyfunc" => VectorizePyfunc(scenario),
                _ => throw new InvalidOperationException(op),
            };
        }

        private static string VectorizeCache(string scenario)
        {
            List<long> calls = new();
            Func<long, long> callback = value =>
            {
                calls.Add(value);
                return value + calls.Count;
            };
            Vectorized vectorized = np.vectorize((Delegate)callback);
            int defaultCache = vectorized.cache ? 1 : 0;
            if (scenario == "typed")
                vectorized.otypes = [DType.Int16];
            NDArray input = np.array(new[] { 7L, 4L, 2L });
            if (scenario == "empty")
                input = input["0:0"];
            if (scenario == "strided")
                input = input["::-2"];
            bool[] settings = scenario == "toggle" ? [false, true, false] : [scenario == "strided"];
            List<string> snapshots = new();
            foreach (bool setting in settings)
            {
                calls.Clear();
                vectorized.cache = setting;
                snapshots.Add($"{(vectorized.cache ? 1 : 0)}:{VectorizedSnapshot(vectorized.Call(input))}:{PyRepr(calls)}");
            }
            return $"{defaultCache}:{string.Join("|", snapshots)}";
        }

        private static string VectorizeOtypes(string scenario)
        {
            if (scenario == "multi")
            {
                Vectorized multi = np.vectorize<long, long, long>(value => (value + 1, value * 2), [DType.Int16, DType.Double]);
                NDArray input = np.array(new[] { 1L, 3L, 5L });
                NDArray[] first = multi.CallMany(input);
                multi.otypes[0] = DType.Single;
                multi.otypes[1] = DType.Int16;
                return $"{VectorizedSnapshots(first)}:{VectorizedSnapshots(multi.CallMany(input))}";
            }
            Vectorized vectorized = np.vectorize((Delegate)(Func<long, long>)(value => value * 2), [DType.Int16]);
            NDArray data = scenario switch
            {
                "nonempty" => np.array(new[] { 1L, 3L, 5L }),
                "scalar" => np.array(3L),
                _ => np.array(Array.Empty<long>())
            };
            NDArray before = vectorized.Call(data);
            vectorized.otypes = [DType.Single];
            NDArray replaced = vectorized.Call(data);
            vectorized.otypes = null;
            return $"{VectorizedSnapshot(before)}:{VectorizedSnapshot(replaced)}:{VectorizedSnapshot(vectorized.Call(data))}";
        }

        private static string VectorizePyfunc(string scenario)
        {
            Func<long, long> first = value => value + 1;
            Func<long, long> second = value => value * 3;
            Func<long, long, long> two = (value, increment) => value - increment;
            Func<NDArray, NDArray> firstSignature = value => np.negative(value);
            Func<NDArray, NDArray> secondSignature = value => value * 3;
            bool signature = scenario == "signature";
            Delegate original = signature ? firstSignature : first;
            Vectorized vectorized = signature ? np.vectorize(firstSignature, "(n)->(n)")
                : np.vectorize(original, cache: false, otypes: scenario == "inferred" ? null : [DType.Int64]);
            NDArray input = np.array(new[] { 1L, 3L, 5L });
            NDArray before = vectorized.Call(input);
            int initiallyOriginal = ReferenceEquals(vectorized.pyfunc, original) ? 1 : 0;
            Delegate replacement = scenario == "arity" ? two : signature ? secondSignature : second;
            vectorized.pyfunc = replacement;
            int changed = ReferenceEquals(vectorized.pyfunc, replacement) ? 1 : 0;
            if (scenario == "skip-cached")
                vectorized.excluded.Add("unused");
            NDArray after = scenario == "arity" ? vectorized.Call(input, 2L) : vectorized.Call(input);
            vectorized.otypes = null;
            NDArray recovered = scenario == "arity" ? vectorized.Call(input, 2L) : vectorized.Call(input);
            return $"{initiallyOriginal}:{changed}:{VectorizedSnapshot(before)}:{VectorizedSnapshot(after)}:{VectorizedSnapshot(recovered)}";
        }

        private static string VectorizeExcluded(string scenario)
        {
            if (scenario is "all-otypes" or "zero-argument-otypes")
            {
                using NDScope scope = NDScope.Open();
                NDArray result = scenario == "all-otypes"
                    ? np.vectorize((long x, long y) => 100000L, excluded: [0, 1], otypes: [DType.Int16]).Call(np.array(3L), np.array(4L))
                    : np.vectorize((Delegate)(Func<long>)(() => 100000L), [DType.Int16]).Call();
                return result.ndim == 0 && result.dtype == DType.Int64 ? $"int:{result.GetAtIndex<long>(0)}" : VectorizedSnapshot(result);
            }
            NDArray a = np.array(new[] { 1L, 3L, 5L });
            if (scenario == "scalar-snapshot")
            {
                NDArray storage = np.array(4L);
                Func<long, long, long> mutate = (value, scalar) =>
                {
                    storage.SetAtIndex(storage.GetAtIndex<long>(0) + 1, 0);
                    return value + scalar;
                };
                Vectorized fixedScalar = np.vectorize(mutate, excluded: [1], otypes: [DType.Int64]);
                return $"{VectorizedSnapshot(fixedScalar.Call(a, storage))}:{storage.GetAtIndex<long>(0)}";
            }
            if (scenario is "array" or "named" or "signature")
            {
                List<long> calls = new();
                Func<long, NDArray, long> withArray = (value, whole) =>
                {
                    long offset = whole.GetAtIndex<long>(0);
                    calls.Add(offset);
                    return value + offset;
                };
                Func<NDArray, NDArray, NDArray> withSignature = (value, whole) =>
                {
                    long offset = whole.GetAtIndex<long>(0);
                    calls.Add(offset);
                    return value + offset;
                };
                bool signature = scenario == "signature";
                Delegate callback = signature ? withSignature : withArray;
                object key = scenario == "named" ? "whole" : 1;
                Vectorized wholeArgument = np.vectorize(callback, excluded: [key], otypes: [DType.Int64],
                    signature: signature ? "(n)->(n)" : null);
                NDArray b = np.array(new[] { 4L, 8L });
                NDArray response = scenario == "named"
                    ? wholeArgument.CallNamed([a], new Dictionary<string, NDArray> { ["whole"] = b })
                    : wholeArgument.Call(a, b);
                return $"{(wholeArgument.excluded.Contains(key) ? 1 : 0)}:{VectorizedSnapshot(response)}:{PyRepr(calls)}";
            }

            Func<long, long, long> scalar = (value, increment) => value + increment;
            Vectorized vectorized = np.vectorize((Delegate)scalar, [DType.Int64]);
            NDArray increment = np.array(4L);
            vectorized.excluded.Add(1);
            NDArray before = vectorized.Call(a, increment);
            NDArray named;
            if (scenario == "all")
            {
                vectorized.excluded = new HashSet<object> { 0, 1 };
                a = a[0];
                named = vectorized.Call(a, increment);
            }
            else
            {
                vectorized.excluded = new HashSet<object> { "increment" };
                named = vectorized.CallNamed([a], new Dictionary<string, NDArray> { ["increment"] = increment });
            }
            vectorized.excluded.Clear();
            return $"{VectorizedSnapshot(before)}:{VectorizedSnapshot(named)}:{VectorizedSnapshot(vectorized.Call(a, increment))}";
        }

        private static string VectorizedSnapshots(NDArray[] arrays) => string.Join(";", Array.ConvertAll(arrays, VectorizedSnapshot));

        private static string VectorizedSnapshot(NDArray array)
            => $"{array.dtype.str}:{PyRepr(array.shape)}:{Convert.ToHexString(array.tobytes()).ToLowerInvariant()}";
    }
}
