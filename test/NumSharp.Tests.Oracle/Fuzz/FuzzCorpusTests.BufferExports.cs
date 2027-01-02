using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix")]
        public void BufferExports() => RunCorpus("buffer_exports.jsonl", test =>
            DTypeRegistry.CLongIs32Bit || !test.Params.TryGetValue("argument", out System.Text.Json.JsonElement argument)
                || argument.GetString() != "l", minimumSelected: 240);
    }
}
