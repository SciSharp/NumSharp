using System;
using System.Threading.Tasks;

namespace NumSharp.Tests.Math
{
    [TestClass]
    public class ErrStateProtocolTests
    {
        [TestMethod]
        public async Task DisposingAnInheritedScopeDoesNotConsumeItInTheParent()
        {
            using IDisposable baseline = np.errstate(all: "ignore");
            using IDisposable scope = np.errstate(divide: "raise");
            await Task.Run(async () =>
            {
                Assert.AreEqual("raise", np.geterr()["divide"]);
                await Task.Yield();
                scope.Dispose();
                Assert.AreEqual("ignore", np.geterr()["divide"]);
            });
            Assert.AreEqual("raise", np.geterr()["divide"]);
            scope.Dispose();
            Assert.AreEqual("ignore", np.geterr()["divide"]);
        }

        [TestMethod]
        public async Task OnlyOneFlowCanEnterAndAnAwaitCanExit()
        {
            using IDisposable baseline = np.errstate(all: "ignore");
            using NDErrState errors = new NDErrState(divide: "raise");
            async Task<bool> Run()
            {
                try { errors.__enter__(); }
                catch (TypeError error)
                {
                    Assert.AreEqual("Cannot enter `np.errstate` twice.", error.Message);
                    Assert.AreEqual("ignore", np.geterr()["divide"]);
                    return false;
                }
                await Task.Yield();
                Assert.AreEqual("raise", np.geterr()["divide"]);
                errors.__exit__();
                Assert.AreEqual("ignore", np.geterr()["divide"]);
                return true;
            }

            bool[] entered = await Task.WhenAll(Task.Run(Run), Task.Run(Run));
            Assert.AreNotEqual(entered[0], entered[1]);
            Assert.AreEqual("ignore", np.geterr()["divide"]);
        }

        [TestMethod]
        public async Task DecoratorIsReusableWithLocalModesAndCallbackAcrossParallelInvocations()
        {
            using IDisposable baseline = np.errstate(all: "ignore");
            Action<string, int> original = static (_, _) => { };
            np.seterrcall(original);
            using NDErrState errors = new NDErrState(call: null, divide: "raise");
            Func<string, string> decorated = errors.__call__((string name) =>
            {
                Assert.AreEqual("raise", np.geterr()["divide"]);
                Assert.AreEqual("warn", np.geterr()[name]);
                Assert.IsNull(np.geterrcall());
                np.seterr(divide: "log");
                return name;
            });

            string Invoke(string kind)
            {
                np.seterr(over: kind == "over" ? "warn" : "ignore", under: kind == "under" ? "warn" : "ignore");
                string result = decorated(kind);
                Assert.AreEqual("ignore", np.geterr()["divide"]);
                Assert.AreSame(original, np.geterrcall());
                return result;
            }

            CollectionAssert.AreEqual(new[] { "over", "under" },
                await Task.WhenAll(Task.Run(() => Invoke("over")), Task.Run(() => Invoke("under"))));
            Assert.AreEqual("ignore", np.geterr()["divide"]);
            Assert.AreSame(original, np.geterrcall());
        }
    }
}
