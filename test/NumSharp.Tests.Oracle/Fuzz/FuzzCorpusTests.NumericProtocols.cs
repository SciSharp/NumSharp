using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void NumericProtocols() => RunCorpus("numeric_protocols.jsonl");

        [TestMethod, TestCategory("FuzzMatrix")]
        public void ArrayOperators() => RunCorpus("array_operators.jsonl");

        [TestMethod, TestCategory("FuzzMatrix")]
        public void MappedArrayOperators() => RunCorpus("mapped_array_operators.jsonl");

        [TestMethod, TestCategory("FuzzMatrix")]
        public void SubtypeArrayOperators() => RunCorpus("subtype_array_operators.jsonl");

        [TestMethod, TestCategory("FuzzMatrix")]
        public void RecordConstructors() => RunCorpus("record_constructors.jsonl", minimumSelected: 55);

        [TestMethod, TestCategory("FuzzMatrix")]
        public void RecordProtocols() => RunCorpus("record_protocols.jsonl", minimumSelected: 40);

        private sealed class NumericProtocolExpected
        {
            public string Value { get; set; }
            public FuzzCorpus.ErrorInfo Error { get; set; }
        }

        private static readonly Lazy<Dictionary<string, NumericProtocolExpected>> NumericProtocolReferences = new(() =>
        {
            string path = Path.Combine(AppContext.BaseDirectory, "Fuzz", "numeric_protocols.linux-x64.json");
            return JsonSerializer.Deserialize<Dictionary<string, NumericProtocolExpected>>(File.ReadAllText(path))
                ?? throw new InvalidOperationException("Missing Linux numeric protocol references.");
        });

        private static Dictionary<string, NumericProtocolExpected> ReadNumericProtocolReferences(string file)
        {
            if (file != "numeric_protocols.jsonl")
                return null;
            bool linuxX64 = RuntimeInformation.RuntimeIdentifier == "linux-x64";
            if (!linuxX64 && DTypeRegistry.CLongIs32Bit)
                return null;
            Dictionary<string, NumericProtocolExpected> references = NumericProtocolReferences.Value;
            if (linuxX64)
                return references;
            // Keep the shared LP64 integer diagnostics. The raw libm byte differences
            // come from the Linux x64 reference and are only applied on that runtime.
            Dictionary<string, NumericProtocolExpected> integerReferences = new(StringComparer.Ordinal);
            foreach (KeyValuePair<string, NumericProtocolExpected> entry in references)
                if (entry.Value.Error?.Type == "OverflowError")
                    integerReferences.Add(entry.Key, entry.Value);
            return integerReferences;
        }

        private static bool MatchesMacNumericProtocolReference(FuzzCorpus.Case c, string actual)
        {
            // No Apple reference build is used to generate the corpus. Require one of the
            // observed host outcomes for the few native-library cases with two pinned answers.
            return OperatingSystem.IsMacOS() && c.Id.StartsWith("surface/numeric_protocol/", StringComparison.Ordinal) &&
                NumericProtocolReferences.Value.TryGetValue(c.Id, out NumericProtocolExpected alternate) &&
                string.Equals(alternate.Value, actual, StringComparison.Ordinal);
        }

        private static bool ComplexProtocolWithinUlp(string expected, string actual)
        {
            const string header = "scalar:complex128::";
            if (!expected.StartsWith(header, StringComparison.Ordinal) || !actual.StartsWith(header, StringComparison.Ordinal))
                return false;
            byte[] expectedBytes = Convert.FromHexString(expected[header.Length..]);
            byte[] actualBytes = Convert.FromHexString(actual[header.Length..]);
            if (expectedBytes.Length != 16 || actualBytes.Length != 16)
                return false;
            for (int i = 0; i < 16; i += 8)
            {
                double first = BitConverter.ToDouble(expectedBytes, i), second = BitConverter.ToDouble(actualBytes, i);
                if (!double.IsFinite(first) || !double.IsFinite(second) ||
                    Math.Sign(first) != Math.Sign(second) || first == 0 || second == 0)
                    return false;
            }
            return BitDiff.WithinUlp(expectedBytes, actualBytes, 0, NPTypeCode.Complex, 3);
        }
    }
}
