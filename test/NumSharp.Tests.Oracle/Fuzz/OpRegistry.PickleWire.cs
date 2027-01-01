using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using NumSharp.Backends;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyPickleWire(IReadOnlyDictionary<string, JsonElement> parameters)
        {
            using NDScope scope = NDScope.Open();
            string owner = SurfStr(parameters, "owner");
            string mapPath = owner == "memmap" ? Path.GetTempFileName() : null;
            string path = SurfStr(parameters, "member") == "dump" ? Path.GetTempFileName() : null;
            try
            {
                object source = BufferExportSource(owner, SurfStr(parameters, "variant"), mapPath);
                using NDArray plain = source as NDArray;
                byte[] wire;
                if (path is null)
                    wire = source is NDMaskedArray masked ? masked.dumps() : plain.dumps();
                else
                {
                    if (source is NDMaskedArray masked)
                        masked.dump(path);
                    else
                        plain.dump(path);
                    wire = File.ReadAllBytes(path);
                }
                return PythonBool(wire.Length >= 3 && wire[0] == 0x80 && wire[1] == 2 && wire[^1] == (byte)'.');
            }
            finally
            {
                if (path is not null)
                    File.Delete(path);
                if (mapPath is not null)
                    File.Delete(mapPath);
            }
        }
    }
}
