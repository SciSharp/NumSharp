using System;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators;

[TestClass]
public class NDExprInheritanceTests
{
    private sealed class Wrap(NDExpr expression) : NDExpr(expression)
    {
        public NDExpr Original => Definition;
    }

    private sealed class ReverseGradient(NDExpr expression) : NDExpr(expression)
    {
        public int Calls { get; private set; }

        protected override NDExpr PropagateGradient(NDExpr upstream)
        {
            Calls++;
            return -upstream;
        }
    }

    private sealed class BlockGradient(NDExpr expression) : NDExpr(expression)
    {
        protected override NDExpr PropagateGradient(NDExpr upstream) => null;
    }

    [TestMethod]
    public void ExternalSubclassNeedsOnlyTheDefinition()
    {
        const BindingFlags instance = BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance;
        var type = typeof(NDExpr);
        Assert.IsTrue(type.GetConstructor(instance, null, new[] { type }, null)!.IsFamily);
        Assert.IsFalse(type.GetMethods(instance).Any(m => m.IsAbstract));
        var rule = type.GetMethod("PropagateGradient", instance)!;
        Assert.IsTrue(rule.IsFamily && rule.IsVirtual && !rule.IsFinal);
        Assert.ThrowsExactly<ArgumentNullException>(() => new Wrap(null));

        var body = NDExpr.Sum(NDExpr.Square(NDExpr.Input(0)));
        var wrapper = new Wrap(body);
        Assert.AreSame(body, wrapper.Original);
        Assert.IsTrue(wrapper.ContainsReduce);
        Assert.IsFalse(wrapper.IsLeaf);
        Assert.AreEqual(1, wrapper.OperandCount);
        Assert.AreSame(body, wrapper.OperandAt(0));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => wrapper.OperandAt(1));
        Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => wrapper.OperandAt(-1));
        Assert.AreEqual(body.ToString(), wrapper.ToString());
    }

    [TestMethod]
    public void NestedDefinitionsPreserveTheGraphAndItsDerivatives()
    {
        using var a = np.array(new[] { 1.0, 2.0, 3.0 });
        NDExpr x = a;
        var squared = new Wrap(NDExpr.Square(x));
        var loss = new Wrap(NDExpr.Sum(squared + squared));
        var compiled = loss.Compile();
        Assert.AreSame(loss, compiled.Expression);
        using var value = compiled.Evaluate();
        Assert.AreEqual(28.0, value.GetDouble(0));
        var derivatives = NDExpr.Gradient(loss, x, squared);
        using var dx = np.evaluate(derivatives[0]);
        using var dSquared = np.evaluate(derivatives[1]);
        using var second = NDExpr.Sum(derivatives[0]).Backward(x)[0];
        CollectionAssert.AreEqual(new[] { 4.0, 8.0, 12.0 }, dx.ToArray<double>());
        CollectionAssert.AreEqual(new[] { 2.0, 2.0, 2.0 }, dSquared.ToArray<double>());
        CollectionAssert.AreEqual(new[] { 4.0, 4.0, 4.0 }, second.ToArray<double>());
    }

    [TestMethod]
    public void GradientOverrideIsLocalToTheEdgeAndRunsOnceAfterAccumulation()
    {
        using var a = np.array(new[] { 2.0, 3.0 });
        using var seed = np.array(new[] { 3.0, 4.0 });
        NDExpr x = a;
        var reversed = new ReverseGradient(x);
        var y = reversed * reversed + x;
        using var forward = np.evaluate(y);
        CollectionAssert.AreEqual(new[] { 6.0, 12.0 }, forward.ToArray<double>());
        Assert.AreEqual(0, reversed.Calls);
        using var dx = np.evaluate(NDExpr.Vjp(y, seed, x)[0]);
        Assert.AreEqual(1, reversed.Calls);
        CollectionAssert.AreEqual(new[] { -9.0, -20.0 }, dx.ToArray<double>());
        using var stopped = (new BlockGradient(x) + x).Backward(x)[0];
        CollectionAssert.AreEqual(new[] { 1.0, 1.0 }, stopped.ToArray<double>());
    }

    [TestMethod]
    public void SharedCallRunsOnceAcrossWrappedAndUnwrappedOutputs()
    {
        using var a = np.array(new[] { 1.0, 2.0, 3.0 });
        int calls = 0;
        NDExpr called = NDExpr.Call((double v) => { Interlocked.Increment(ref calls); return v + 1; }, a);
        var wrapped = new Wrap(called);
        var pair = np.evaluate((wrapped + called, NDExpr.Sum(wrapped)));
        using var first = pair.Item1;
        using var second = pair.Item2;
        Assert.AreEqual(3, calls);
        CollectionAssert.AreEqual(new[] { 4.0, 6.0, 8.0 }, first.ToArray<double>());
        Assert.AreEqual(9.0, second.GetDouble(0));
    }

    [TestMethod]
    public void CompiledPositionalInputsAndRawLoopsUseTheDefinition()
    {
        var x = NDExpr.Input(0);
        var body = NDExpr.Square(x) + x;
        var wrapped = new Wrap(new Wrap(body));
        var expected = new StringBuilder();
        var actual = new StringBuilder();
        body.AppendSignature(expected);
        wrapped.AppendSignature(actual);
        Assert.AreEqual(expected.ToString(), actual.ToString());
        Assert.AreEqual(body.SupportsSimdAt(NPTypeCode.Double), wrapped.SupportsSimdAt(NPTypeCode.Double));
        var types = new[] { NPTypeCode.Double };
        Assert.IsNotNull(wrapped.Compile(types, types[0], null));
        Assert.IsNotNull(wrapped.CompileNumPy(types, out var resolved));
        Assert.AreEqual(NPTypeCode.Double, resolved);
        var handle = wrapped.Compile(types);
        Assert.AreSame(wrapped, handle.Expression);
        using var a = np.array(new[] { 1.0, 2.0 });
        using var b = np.array(new[] { 3.0, 4.0, 5.0 });
        using var first = handle.Evaluate(new[] { a });
        using var second = handle.Evaluate(new[] { b });
        CollectionAssert.AreEqual(new[] { 2.0, 6.0 }, first.ToArray<double>());
        CollectionAssert.AreEqual(new[] { 12.0, 20.0, 30.0 }, second.ToArray<double>());
        Assert.ThrowsExactly<InvalidOperationException>(() => wrapped.Compile());
    }

    [TestMethod]
    public void DefinitionCanReturnTextOrChangeShape()
    {
        using var words = np.array(new[] { "a", "abc" });
        using var lengths = np.evaluate(new Wrap(NDExpr.StrLen(new Wrap(words))));
        CollectionAssert.AreEqual(new long[] { 1, 3 }, lengths.ToArray<long>());
        using var a = np.array(new[] { 1.0, 2.0, 3.0, 4.0 });
        var matrix = new Wrap(NDExpr.Reshape(a, 2, 2));
        using var total = np.evaluate(new Wrap(NDExpr.Sum(matrix, axis: 1)));
        CollectionAssert.AreEqual(new[] { 3.0, 7.0 }, total.ToArray<double>());
    }

    [TestMethod]
    public void ScanPreservesReverseRulesWhenItNumbersTheStepInputs()
    {
        using var a = np.array(new[] { 1.0, 2.0, 3.0 });
        NDExpr x = a;
        var step = new ReverseGradient(NDExpr.Prev + x);
        var scan = NDExpr.Scan(step, 0.0);
        using var forward = np.evaluate(scan);
        CollectionAssert.AreEqual(new[] { 1.0, 3.0, 6.0 }, forward.ToArray<double>());
        using var dx = NDExpr.Sum(scan).Backward(x)[0];
        // The gradient coming from the next step changes sign at every edge.
        CollectionAssert.AreEqual(new[] { -1.0, 0.0, -1.0 }, dx.ToArray<double>());
        Assert.AreEqual(1, step.Calls);
    }

    private sealed class ScaleByValue(NDExpr expression) : NDExpr(expression)
    {
        protected override NDExpr PropagateGradient(NDExpr upstream) => upstream * Definition;
    }

    [TestMethod]
    public void ScanDerivativeUsesTheValueAtEachStep()
    {
        using var a = np.array(new[] { 1.0, 2.0, 3.0 });
        var step = new ScaleByValue(NDExpr.Prev + a);
        using var dx = NDExpr.Sum(NDExpr.Scan(step, 0.0)).Backward(a)[0];
        // Unrolled forward values 1, 3, 6. Reverse contributions 6, 3*(1+6), 1*(1+21).
        CollectionAssert.AreEqual(new[] { 22.0, 21.0, 6.0 }, dx.ToArray<double>());
    }

    [TestMethod]
    public void ScanDerivativeDoesNotSumTheWholeInputForEachElement()
    {
        using var a = np.array(new[] { 1.0, 2.0, 3.0 });
        NDExpr x = a;
        var step = NDExpr.Prev + new ScaleByValue(x);
        using var dx = NDExpr.Sum(NDExpr.Scan(step, 0.0)).Backward(x)[0];
        CollectionAssert.AreEqual(new[] { 3.0, 4.0, 3.0 }, dx.ToArray<double>());
    }

    [TestMethod]
    public void ScanPreservesStopGradientInADerivedDefinition()
    {
        using var a = np.array(new[] { 1.0, 2.0, 3.0 });
        NDExpr x = a;
        var step = new Wrap(NDExpr.Prev + NDExpr.StopGradient(x));
        using var dx = NDExpr.Sum(NDExpr.Scan(step, 0.0)).Backward(x)[0];
        CollectionAssert.AreEqual(new[] { 0.0, 0.0, 0.0 }, dx.ToArray<double>());
    }

    [TestMethod]
    public void ScanCustomRuleBindsItsOutputAndCapturedInputSeparately()
    {
        using var a = np.array(new[] { 1.0, 2.0, 3.0 });
        NDExpr x = a;
        int calls = 0;
        var step = NDExpr.CustomGradient(NDExpr.Prev + x,
            (x, (g, output) => { calls++; return g * output; }),
            (NDExpr.Prev, (g, _) => g * x));
        var loss = NDExpr.Sum(NDExpr.Scan(new Wrap(step), 0.0));
        using var value = loss.Compile().Evaluate();
        Assert.AreEqual(10.0, value.GetDouble(0));
        Assert.AreEqual(0, calls);

        // PyTorch reference from the same unrolled step with partials output and x.
        var derivative = NDExpr.Gradient(loss, x)[0].Compile();
        using var first = derivative.Evaluate();
        CollectionAssert.AreEqual(new[] { 9.0, 12.0, 6.0 }, first.ToArray<double>());
        a.SetAtIndex(2.0, 0);
        a.SetAtIndex(3.0, 1);
        a.SetAtIndex(1.0, 2);
        using var changed = derivative.Evaluate();
        CollectionAssert.AreEqual(new[] { 14.0, 10.0, 6.0 }, changed.ToArray<double>());
        Assert.AreEqual(1, calls);
    }

    [TestMethod]
    public void DefinitionIsTransparentToWeakLiterals()
    {
        using var a = np.array(new[] { 1f, 2f });
        var literal = new Wrap(NDExpr.Const(0.5));
        using var y = np.evaluate(new Wrap(a) + literal);
        Assert.AreEqual(NPTypeCode.Single, y.typecode);
        CollectionAssert.AreEqual(new[] { 1.5f, 2.5f }, y.ToArray<float>());
        using var b = np.array(new[] { 1.0, 2.0 });
        using var z = np.evaluate(new Wrap(b) + literal);
        Assert.AreEqual(NPTypeCode.Double, z.typecode);
        CollectionAssert.AreEqual(new[] { 1.5, 2.5 }, z.ToArray<double>());
    }

    [TestMethod]
    public void ConcurrentFirstUseKeepsInputsAndClosuresIndependent()
    {
        static NDExpr Offset(double offset) => new Wrap(NDExpr.Call((double v) => v + offset, NDExpr.Input(0)));
        var plusOne = Offset(1);
        var plusTen = Offset(10);
        Parallel.For(0, 32, i =>
        {
            using var a = np.array(new[] { (double)i });
            using var result = np.evaluate(i % 2 == 0 ? plusOne : plusTen, new[] { a });
            Assert.AreEqual((double)i + (i % 2 == 0 ? 1 : 10), result.GetDouble(0));
        });
    }

    [TestMethod]
    public void StaticExtensionBlocksWorkOnBothTypes()
    {
        using var a = np.array(new[] { 1.0, 2.0, 3.0 });
        NDExpr x = a;
        using var eager = np.squared_norm(a);
        using var lazy = np.squared_norm(x).Compile().Evaluate();
        using var dx = NDExpr.SquaredNorm(x).Backward(x)[0];
        Assert.AreEqual(14.0, eager.GetDouble(0));
        Assert.AreEqual(14.0, lazy.GetDouble(0));
        CollectionAssert.AreEqual(new[] { 2.0, 4.0, 6.0 }, dx.ToArray<double>());
    }
}

file sealed class SquaredNormExpr(NDExpr x) : NDExpr(NDExpr.Sum(NDExpr.Square(x))) { }

file static class ExpressionExtensions
{
    extension(NDExpr)
    {
        public static NDExpr SquaredNorm(NDExpr x) => new SquaredNormExpr(x);
    }

    extension(np)
    {
        public static NDExpr squared_norm(NDExpr x) => NDExpr.SquaredNorm(x);
        public static NDArray squared_norm(NDArray x) => np.evaluate(NDExpr.SquaredNorm(x));
    }
}
