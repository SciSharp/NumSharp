using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using NumSharp.Backends;
using NumSharp.IO;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static readonly NDArrayFunction DispatchCopy = new NDArrayFunction("numpy.copy",
            static (args, kwargs) =>
            {
                bool subok = kwargs.TryGetValue("subok", out object value) && value is true;
                if (subok && args[0] is NDMaskedRecords records)
                    return records.copy();
                if (subok && args[0] is NDMaskedArray masked)
                    return masked.copy('K');

                NDArray data = args[0] is NDMaskedArray wrapper ? wrapper._data : (NDArray)args[0];
                if (subok)
                    return np.copy(data, subok: true);
                // np.copy uses np.array with subok=False. Compare that copy here while
                // exercising the ufunc/array-function slots independently of the copy facade.
                using NDArray plain = data.view(typeof(NDArray));
                return np.copy(plain);
            });

        private static string ArrayDispatchText(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            using NDScope scope = NDScope.Open();
            NDArray plain = np.array(new[] { 1, 2, 3 });
            string owner = SurfStr(parameters, "owner");
            string method = SurfStr(parameters, "method");
            string scenario = SurfStr(parameters, "scenario");
            string path = null;
            try
            {
                object receiver;
                if (owner == "memmap")
                {
                    path = Path.GetTempFileName();
                    File.WriteAllBytes(path, plain.tobytes());
                    receiver = np.memmap(path, plain.dtype, mode: "r", shape: plain.Shape);
                }
                else
                {
                    receiver = owner switch
                    {
                        "matrix" => (object)np.asmatrix(plain),
                        "char.chararray" => (object)np.array(new[] { "a", "b", "c" }, np.dtype("U1")).view(typeof(NDCharArray)),
                        "recarray" => (object)np.rec.fromrecords(new[] { (1, 2), (3, 4) }, formats: "i4,i4", names: "i,j"),
                        "ma.MaskedArray" => (object)np.ma.array(plain, mask: new[] { false, true, false }),
                        "ma.mrecords.MaskedRecords" => (object)np.ma.mrecords.fromrecords(
                            np.rec.fromrecords(new[] { (1, 2), (3, 4) }, formats: "i4,i4", names: "i,j")),
                        _ => (object)plain,
                    };
                }

                try
                {
                    object result = method == "__array_function__"
                        ? InvokeArrayFunctionSlot(receiver, scenario)
                        : InvokeUFuncSlot(receiver, plain, owner, scenario);
                    return DescribeDispatchResult(result);
                }
                finally
                {
                    if (path is not null)
                        ((NDArray)receiver).Dispose();
                }
            }
            finally
            {
                if (path is not null)
                    File.Delete(path);
            }
        }

        private static object InvokeArrayFunctionSlot(object receiver, string scenario)
        {
            Type[] types = scenario == "incompatible-types" ? [typeof(string), receiver.GetType()] : [receiver.GetType()];
            object[] inputs = [receiver];
            Dictionary<string, object> kwargs = new Dictionary<string, object> { ["subok"] = scenario == "subclass" };
            return receiver is NDMaskedArray masked
                ? masked.__array_function__(DispatchCopy, types, inputs, kwargs)
                : ((NDArray)receiver).__array_function__(DispatchCopy, types, inputs, kwargs);
        }

        private static object InvokeUFuncSlot(object receiver, NDArray plain, string owner, string scenario)
        {
            if (scenario == "numeric-record")
            {
                NDMaskedRecords values = (NDMaskedRecords)receiver;
                NDMaskedRecords comparison = (NDMaskedRecords)values.__eq__(values.data);
                return comparison.__array_ufunc__(np.ufunc.Get("add"), "__call__", [comparison, comparison]);
            }
            NDUFunc operation = np.ufunc.Get(scenario == "receiver-input" && owner != "char.chararray" ? "negative" : "add");
            string method = scenario == "reduction" ? "reduce" : scenario is "masked-outer" or "outer-subok-false" ? "outer" : "__call__";
            object[] inputs = scenario switch
            {
                "not-implemented" => [new DispatchDecline(), plain],
                "plain-input" => [plain, plain],
                "masked-outer" or "outer-subok-false" => [receiver, plain],
                _ => method == "reduce" || operation.nin == 1 ? [receiver] : [receiver, receiver],
            };
            Dictionary<string, object> kwargs = method == "reduce"
                ? new Dictionary<string, object> { ["axis"] = -1, ["keepdims"] = true } : null;
            if (scenario is "subok-false" or "outer-subok-false")
                kwargs = new Dictionary<string, object> { ["subok"] = false };
            return receiver is NDMaskedArray masked
                ? masked.__array_ufunc__(operation, method, inputs, kwargs)
                : ((NDArray)receiver).__array_ufunc__(operation, method, inputs, kwargs);
        }

        private sealed class DispatchDecline : INDArrayUFunc
        {
            public object __array_ufunc__(NDUFunc ufunc, string method, object[] inputs, IReadOnlyDictionary<string, object> kwargs = null)
                => NDArrayProtocol.NotImplemented;
        }

        private static string DescribeDispatchResult(object result)
        {
            if (ReferenceEquals(result, NDArrayProtocol.NotImplemented))
                return "NotImplemented";
            if (result is NDMaskedArray masked)
            {
                string mask = masked._mask is null ? "-" : Convert.ToHexString(masked._mask.tobytes());
                using NDArray data = masked.data;
                return $"{(masked is NDMaskedRecords ? "MaskedRecords" : "MaskedArray")}:{DescribeDispatchResult(data)}:{mask}";
            }
            NDArray array = (NDArray)result;
            string type = array switch
            {
                NDMatrix => "matrix",
                NDCharArray => "chararray",
                NDRecArray => "recarray",
                NDMemmap => "memmap",
                _ => "ndarray",
            };
            string descriptor = PyLiteral.Repr(np.lib.format.dtype_to_descr(array.dtype));
            return $"{type}:{descriptor}:{string.Join(",", array.shape)}:{Convert.ToHexString(array.tobytes())}";
        }
    }
}
