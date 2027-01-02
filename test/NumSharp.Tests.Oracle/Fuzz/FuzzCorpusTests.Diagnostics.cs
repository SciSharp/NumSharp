using System;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Text.Json;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends;

namespace NumSharp.Tests.Fuzz
{
    public partial class FuzzCorpusTests
    {
        [TestMethod, TestCategory("FuzzMatrix"), DoNotParallelize]
        public void DiagnosticContracts() => RunCorpus("diagnostic_contracts.jsonl", minimumSelected: 15);

        [TestMethod, DoNotParallelize]
        public void RuntimeDiagnosticReadsRegisteredBlas()
        {
            TensorEngine engine = TensorEngine.Default;
            IBlasBackend originalBackend = engine.Blas;
            TextWriter originalOutput = Console.Out;
            using StringWriter output = new(CultureInfo.InvariantCulture);
            try
            {
                IBlasBackend backend = DispatchProxy.Create<IBlasBackend, DiagnosticBackendProxy>();
                engine.Blas = backend;
                Console.SetOut(output);
                np.show_runtime();
                using JsonDocument report = JsonDocument.Parse(output.ToString());
                JsonElement details = report.RootElement.GetProperty("blas");
                Assert.AreEqual(backend.GetType().FullName, details.GetProperty("backend").GetString());
                Assert.AreEqual("test BLAS, threads 3", details.GetProperty("library_info").GetString());
            }
            finally
            {
                Console.SetOut(originalOutput);
                engine.Blas = originalBackend;
            }
        }

        public class DiagnosticBackendProxy : DispatchProxy
        {
            protected override object Invoke(MethodInfo method, object[] args) =>
                method.Name == "get_Info" ? "test BLAS, threads 3" : throw new InvalidOperationException(method.Name);
        }
    }
}
