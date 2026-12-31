using System;
using System.Collections.Generic;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Backends
{
    [TestClass]
    public class ArrayDispatchTests
    {
        [TestMethod]
        public void TypedUFuncCallUsesTheOverrideAndNormalizesKeywordOutput()
        {
            using OverrideArray input = new OverrideArray();
            using NDArray other = np.array(new[] { 1, 2 });
            using NDArray output = np.empty(2, DType.Int32);
            NDUFunc add = np.ufunc.Get("add");

            Assert.AreEqual("override", add.__call__(input, other, @out: output));
            Assert.AreEqual("override", add.Invoke("__call__", [input, other], new Dictionary<string, object> { ["out"] = output }));
            Assert.AreSame(output, input.Output);
        }

        [TestMethod]
        public void DefaultUFuncDispatchRejectsAnUnknownKeyword()
        {
            using NDArray input = np.array(new[] { 1, 2 });
            NDUFunc add = np.ufunc.Get("add");
            TypeError error = Assert.ThrowsExactly<TypeError>(() =>
                add.Invoke("__call__", [input, input], new Dictionary<string, object> { ["unknown"] = true }));
            Assert.AreEqual("add() got an unexpected keyword argument 'unknown'", error.Message);
        }

        [TestMethod]
        public void UFuncValidatesArityAndKeywordNamesBeforeCallingOverrides()
        {
            WillingOverride candidate = new WillingOverride();
            NDUFunc add = np.ufunc.Get("add");
            NDUFunc negative = np.ufunc.Get("negative");
            NDUFunc matmul = np.ufunc.Get("matmul");
            NDUFunc divmod = np.ufunc.Get("divmod");
            Assert.ThrowsExactly<TypeError>(() => add.Invoke("__call__", [candidate]));
            Assert.ThrowsExactly<TypeError>(() => add.Invoke("outer", [candidate, 1, 2]));
            Assert.ThrowsExactly<ValueError>(() => add.Invoke("at", [candidate, new[] { 0 }]));
            Assert.ThrowsExactly<ValueError>(() => negative.Invoke("at", [candidate, new[] { 0 }, 3]));
            Assert.ThrowsExactly<TypeError>(() => matmul.Invoke("at", [candidate, new[] { 0 }, 3]));
            Assert.ThrowsExactly<RuntimeError>(() => matmul.Invoke("reduce", [candidate]));
            Assert.ThrowsExactly<TypeError>(() => divmod.Invoke("__call__", [candidate, 3],
                new Dictionary<string, object> { ["out"] = candidate }));
            Assert.ThrowsExactly<TypeError>(() => add.Invoke("__call__", [candidate, 3],
                new Dictionary<string, object> { ["unknown"] = true }));
            Assert.ThrowsExactly<TypeError>(() => add.Invoke("__call__", [candidate, 3],
                new Dictionary<string, object> { ["sig"] = "ii->i", ["signature"] = "ii->i" }));
            Assert.AreEqual(0, candidate.Calls);

            Assert.AreSame(candidate, add.Invoke("__call__", [candidate, 3],
                new Dictionary<string, object> { ["order"] = "bad", ["sig"] = "ii->i" }));
            Assert.AreEqual("bad", candidate.Keywords["order"]);
            Assert.AreEqual("ii->i", candidate.Keywords["signature"]);
            Assert.IsFalse(candidate.Keywords.ContainsKey("sig"));
        }

        [TestMethod]
        public void UFuncNormalizesPositionalReductionParametersForOverrides()
        {
            WillingOverride candidate = new WillingOverride();
            NDUFunc add = np.ufunc.Get("add");
            object[] inputs = [candidate, 0, null, null, true];
            Assert.AreSame(candidate, add.Invoke("reduce", inputs));
            CollectionAssert.AreEqual(new object[] { candidate }, candidate.Inputs);
            Assert.AreEqual(0, candidate.Keywords["axis"]);
            Assert.IsNull(candidate.Keywords["dtype"]);
            Assert.AreEqual(true, candidate.Keywords["keepdims"]);
            Assert.IsFalse(candidate.Keywords.ContainsKey("out"));
        }

        [TestMethod]
        public void DefaultUFuncDispatchValidatesArrayTargetsAndOutputKinds()
        {
            using NDArray input = np.array(new[] { 1, 2 });
            NDUFunc add = np.ufunc.Get("add");
            NDUFunc divmod = np.ufunc.Get("divmod");
            TypeError at = Assert.ThrowsExactly<TypeError>(() => add.Invoke("at", [1, new[] { 0 }, 2]));
            Assert.AreEqual("first operand must be array", at.Message);
            TypeError reduce = Assert.ThrowsExactly<TypeError>(() =>
                add.Invoke("reduce", [input], new Dictionary<string, object> { ["out"] = new object[] { null } }));
            Assert.AreEqual("return arrays must be of ArrayType", reduce.Message);
            using NDArray reduced = np.empty(Shape.Scalar, DType.Int64);
            Assert.AreSame(reduced, add.Invoke("reduce", [input],
                new Dictionary<string, object> { ["out"] = new object[] { reduced } }));
            Assert.AreEqual(3L, reduced.GetAtIndex<long>(0));
            Assert.ThrowsExactly<TypeError>(() => divmod.Invoke("outer", [input, input],
                new Dictionary<string, object> { ["out"] = input }));
            Assert.ThrowsExactly<ValueError>(() => add.Invoke("__call__", [input, input],
                new Dictionary<string, object> { ["order"] = "bad" }));
        }

        [TestMethod]
        public void UFuncSubokFalseStillUpdatesAnExplicitMaskedDestination()
        {
            using NDScope scope = NDScope.Open();
            NDMaskedArray input = np.ma.array(new[] { 2, 3 }, mask: new[] { false, true });
            NDMaskedArray output = np.ma.array(new[] { 0, 0 }, mask: new[] { true, false });
            NDUFunc add = np.ufunc.Get("add");
            object result = add.Invoke("__call__", [input, 3], new Dictionary<string, object> { ["subok"] = false, ["out"] = output });

            Assert.AreSame(output, result);
            CollectionAssert.AreEqual(new[] { 5, 6 }, output._data.ToArray<int>());
            CollectionAssert.AreEqual(new[] { false, true }, output._mask.ToArray<bool>());
        }

        private sealed class WillingOverride : INDArrayUFunc
        {
            public int Calls { get; private set; }
            public object[] Inputs { get; private set; }
            public IReadOnlyDictionary<string, object> Keywords { get; private set; }

            public object __array_ufunc__(NDUFunc ufunc, string method, object[] inputs, IReadOnlyDictionary<string, object> kwargs = null)
            {
                Calls++;
                Inputs = inputs;
                Keywords = kwargs;
                return this;
            }
        }

        private sealed class OverrideArray : NDArray, INDArrayUFunc
        {
            public OverrideArray() : base(DType.Int32, Shape.Vector(2)) { }

            public object Output { get; private set; }

            public override object __array_ufunc__(NDUFunc ufunc, string method, object[] inputs,
                IReadOnlyDictionary<string, object> kwargs = null)
            {
                Output = ((object[])kwargs["out"])[0];
                return "override";
            }
        }

        [TestMethod]
        public void UFuncOrdersInputsBeforeOutputExceptForStrictSubtypes()
        {
            List<string> visited = new List<string>();
            UFuncHandler first = new UFuncHandler("input", visited);
            UnrelatedUFunc other = new UnrelatedUFunc(visited);
            DerivedUFunc output = new DerivedUFunc(visited);
            NDUFunc add = np.ufunc.Get("add");
            object answer = add.Invoke("__call__", [first, other, output]);

            Assert.AreEqual("input", answer);
            CollectionAssert.AreEqual(new[] { "unrelated", "output", "input" }, visited);
            Assert.AreSame(output, ((object[])first.Keywords["out"])[0]);
        }

        [TestMethod]
        public void ArrayFunctionDispatchesOncePerTypeAndFallsThroughInProtocolOrder()
        {
            List<string> visited = new List<string>();
            FunctionHandler parent = new FunctionHandler("parent", visited);
            FunctionHandler duplicate = new FunctionHandler("duplicate", visited);
            DerivedFunction child = new DerivedFunction(visited);
            NDArrayFunction function = new NDArrayFunction("numpy.copy", static (_, _) => "implementation");
            object answer = function.Invoke([parent, duplicate, child], [parent]);

            Assert.AreEqual("parent", answer);
            CollectionAssert.AreEqual(new[] { "child", "parent" }, visited);
            CollectionAssert.AreEqual(new[] { typeof(DerivedFunction), typeof(FunctionHandler) }, new List<Type>(parent.Types));
        }

        private class UFuncHandler : INDArrayUFunc
        {
            private readonly string _name;
            private readonly List<string> _visited;
            public IReadOnlyDictionary<string, object> Keywords { get; private set; }

            public UFuncHandler(string name, List<string> visited)
            {
                _name = name;
                _visited = visited;
            }

            public object __array_ufunc__(NDUFunc ufunc, string method, object[] inputs, IReadOnlyDictionary<string, object> kwargs = null)
            {
                Keywords = kwargs;
                _visited.Add(_name);
                return _name == "input" ? "input" : NDArrayProtocol.NotImplemented;
            }
        }

        private sealed class DerivedUFunc : UFuncHandler
        {
            public DerivedUFunc(List<string> visited) : base("output", visited) { }
        }

        private sealed class UnrelatedUFunc : INDArrayUFunc
        {
            private readonly List<string> _visited;
            public UnrelatedUFunc(List<string> visited) => _visited = visited;

            public object __array_ufunc__(NDUFunc ufunc, string method, object[] inputs, IReadOnlyDictionary<string, object> kwargs = null)
            {
                _visited.Add("unrelated");
                return NDArrayProtocol.NotImplemented;
            }
        }

        private class FunctionHandler : INDArrayFunction
        {
            private readonly string _name;
            private readonly List<string> _visited;
            public IReadOnlyList<Type> Types { get; private set; }

            public FunctionHandler(string name, List<string> visited)
            {
                _name = name;
                _visited = visited;
            }

            public object __array_function__(NDArrayFunction func, IReadOnlyList<Type> types, object[] args,
                IReadOnlyDictionary<string, object> kwargs)
            {
                Types = types;
                _visited.Add(_name);
                return _name == "parent" ? "parent" : NDArrayProtocol.NotImplemented;
            }
        }

        private sealed class DerivedFunction : FunctionHandler
        {
            public DerivedFunction(List<string> visited) : base("child", visited) { }
        }
    }
}
