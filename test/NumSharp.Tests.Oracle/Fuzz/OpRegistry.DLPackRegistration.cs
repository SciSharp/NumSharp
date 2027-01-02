using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        // Hold a stable descriptor reference across multiple matrix and layering replays in this process.
        private static readonly DType DLPackBytes3 = np.dtype("S3");
        private static readonly DType DLPackBytes4 = np.dtype("S4");
        private static readonly DType DLPackDate = np.dtype("M8[D]");
        private static readonly DType DLPackDuration = np.dtype("m8[ms]");

        private static string ApplyDLPackRegistration(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            string name = SurfStr(parameters, "dtype");
            DType dtype = name switch
            {
                "S3" => DLPackBytes3,
                "S4" => DLPackBytes4,
                "M8[D]" => DLPackDate,
                "m8[ms]" => DLPackDuration,
                _ => np.dtype(name)
            };
            long code = parameters["code"].GetInt64();
            long bits = parameters["bits"].GetInt64();
            string mode = SurfStr(parameters, "mode");
            switch (mode)
            {
                case "null-key": np.dtypes.register_dlpack_dtype(null, dtype); break;
                case "short-key": np.dtypes.register_dlpack_dtype(ValueTuple.Create(code), dtype); break;
                case "float-key": np.dtypes.register_dlpack_dtype(((double)code, bits), dtype); break;
                case "numpy-scalar-key":
                case "numpy-0d-key":
                {
                    using NDArray registeredCode = mode == "numpy-scalar-key" ? NDArray.Scalar((short)code) : np.array((short)code);
                    using NDArray registeredBits = mode == "numpy-scalar-key" ? NDArray.Scalar((byte)bits) : np.array((byte)bits);
                    np.dtypes.register_dlpack_dtype((registeredCode, registeredBits), dtype);
                    break;
                }
                case "numpy-bool-key": np.dtypes.register_dlpack_dtype((NDArray.Scalar(true), bits), dtype); break;
                case "numpy-vector-key":
                {
                    using NDArray vector = np.array(new[] { (short)code });
                    np.dtypes.register_dlpack_dtype((vector, bits), dtype);
                    break;
                }
                case "str-dtype": np.dtypes.register_dlpack_dtype((code, bits), name); break;
                default: np.dtypes.register_dlpack_dtype((code, bits), dtype); break;
            }
            if (mode == "register-twice")
                np.dtypes.register_dlpack_dtype(new[] { code, bits }, dtype);
            else if (mode == "dtype-conflict")
                np.dtypes.register_dlpack_dtype((code - 1, bits), dtype);
            else if (mode == "import-conflict")
                np.dtypes.register_dlpack_dtype((code, bits), dtype.Copy());
            else if (mode is "borrow" or "copy")
            {
                using NDArray bytes = np.arange(dtype.itemsize * 3, dtype: np.uint8);
                using NDArray storage = bytes.view(dtype);
                using NDArray reversed = storage["::-1"];
                using NDArray imported = np.from_dlpack(reversed, copy: mode == "copy");
                return string.Create(CultureInfo.InvariantCulture, $"{imported.dtype.str}|{imported.strides[0]}|" +
                    $"{imported.flags.writeable}|{np.shares_memory(reversed, imported)}|{Convert.ToHexString(imported.tobytes())}");
            }
            return "None";
        }
    }
}
