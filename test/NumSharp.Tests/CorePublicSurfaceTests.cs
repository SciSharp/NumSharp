using System;
using System.Linq;
using System.Reflection;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Printing;
using NumSharp.Utilities;

namespace NumSharp.Tests;

[TestClass]
public class CorePublicSurfaceTests
{
    [TestMethod]
    public void ExternalCallersCanConstructValidatedArraysAndIterators()
    {
        // Direct calls alone would pass with InternalsVisibleTo.
        foreach (var type in new[] { typeof(OrderResolver), typeof(NPTypeHierarchy), typeof(NDSpacingMath) })
            Assert.IsTrue(type.IsVisible, type.FullName);

        Assert.AreEqual(16L, NDIterBufferManager.MinBufferSize);
        Assert.AreEqual(10_000_000L, NDIterBufferManager.MaxBufferSize);

        Type array = typeof(NDArray);
        Assert.IsNotNull(typeof(NumSharp.Generic.NDArray<int>).GetConstructor(new[] { typeof(DType), typeof(Shape), typeof(bool) }));
        foreach (var type in new[] { typeof(NDArrayFlags), typeof(NDFlatIterator), typeof(np.FlatIterator) })
            Assert.IsNotNull(type.GetConstructor(new[] { array }), type.FullName);
        foreach (var type in new[] { typeof(np.NDRefIter<int>), typeof(np.NDChunkIter<int>) })
            Assert.IsNotNull(type.GetConstructor(new[] { array, typeof(bool), typeof(char) }), type.FullName);
        foreach (var type in new[] { typeof(np.NDEnumerateRef<int>), typeof(np.FlatRefIter<int>) })
            Assert.IsNotNull(type.GetConstructor(new[] { array, typeof(bool) }), type.FullName);
        Assert.IsNotNull(typeof(np.Broadcast).GetConstructor(new[] { array, array }));
    }

    [TestMethod]
    public void ConstructorsPreserveTheFactoryChecksAndIterationOrder()
    {
        using var a = np.array(new int[] { 1, 2, 3 });
        using var reverse = a["::-1"];
        int memoryOrder = 0;
        foreach (var chunk in new np.NDChunkIter<int>(reverse))
            foreach (int item in chunk)
                memoryOrder = 10 * memoryOrder + item;
        Assert.AreEqual(123, memoryOrder);

        int logical = 0;
        foreach (int item in new np.NDRefIter<int>(reverse, order: 'C'))
            logical = 10 * logical + item;
        Assert.AreEqual(321, logical);
        Assert.ThrowsExactly<NotSupportedException>(() =>
        {
            foreach (var _ in new np.NDChunkIter<int>(reverse, order: 'C')) { }
        });

        using var broadcast = np.broadcast_to(a, new Shape(2, 3));
        CollectionAssert.AreEqual(new[] { 1, 2, 3, 1, 2, 3 }, new NDFlatIterator(broadcast).Cast<int>().ToArray());
        Assert.ThrowsExactly<ArgumentNullException>(() => new NDFlatIterator(null));
        Assert.ThrowsExactly<ArgumentException>(() => new np.FlatRefIter<double>(a));
        Assert.ThrowsExactly<ArgumentException>(() => new np.NDEnumerateRef<int>(broadcast, writeable: true));
        Assert.ThrowsExactly<ArgumentException>(() => new np.NDRefIter<int>(broadcast, writeable: true));
        Assert.ThrowsExactly<ValueError>(() => new np.NDChunkIter<int>(a, order: '?'));
        Assert.ThrowsExactly<ArgumentException>(() => new NumSharp.Generic.NDArray<int>(np.float64, a.Shape, true));
        using var typed = new NumSharp.Generic.NDArray<int>(np.int32, a.Shape, true);
        Assert.AreEqual(3L, typed.size);
    }

    [TestMethod]
    public void ShapeChecksUseLogicalCoordinatesAndRejectIncompatibleLayouts()
    {
        var shape = Shape.BroadcastShape(new Shape(2, 1), new Shape(1, 3));
        CollectionAssert.AreEqual(new long[] { 2, 3 }, shape.Dimensions);
        Assert.AreEqual(4L, shape.GetOffsetChecked(new[] { -1, -2 }));
        Assert.AreEqual(4L, shape.GetOffsetChecked(new long[] { -1, -2 }));
        Assert.AreEqual(4L, shape.TransformOffsetChecked(-2));
        Assert.ThrowsExactly<IndexError>(() => shape.TransformOffsetChecked(6));
        Assert.ThrowsExactly<IndexError>(() => shape.GetOffsetChecked(new[] { 2, 0 }));
        var expanded = Shape.BroadcastTo(new Shape(3), shape);
        CollectionAssert.AreEqual(new long[] { 0, 1 }, expanded.Strides);
        Assert.IsFalse(expanded.IsDenseInSomeAxisOrder());
        Assert.IsTrue(expanded.ForFreshAllocation().IsContiguous);
        Assert.AreEqual('F', OrderResolver.Resolve('A', new Shape(new long[] { 2, 3 }, order: 'F')));
        Assert.ThrowsExactly<ValueError>(() => OrderResolver.Convert('?'));
    }

    [TestMethod]
    public void DescriptorAndScalarQueriesAgreeWithTheirPublicCounterparts()
    {
        var scalar = NDScalarType.OfElementType(typeof(float));
        Assert.IsTrue(scalar.IsSubclassOf(np.floating));
        Assert.IsTrue(NPTypeHierarchy.IsSubType(NPTypeCode.Single, NPTypeKind.Floating));
        Assert.AreEqual(np.float32, scalar.ToDescriptor());
        Assert.AreEqual(NPTypeCode.Double, NDIterCasting.PromoteTypes(NPTypeCode.Int32, NPTypeCode.Single));
        Assert.AreEqual(np.uint16, NPTypeCode.Char.AsNumpyDescr());
        Assert.AreEqual(-2.220446049250313e-16, NDSpacingMath.Spacing(-1d));
        var copy = np.float32.Copy();
        Assert.AreNotSame(np.float32, copy);
        Assert.AreEqual(np.float32, copy);
        var options = new PrintOptions { precision = 3 };
        options.Clone().precision = 8;
        Assert.AreEqual(3, options.precision);
    }

    [TestMethod]
    public void ManagedSeedWordsAreIndependentCopiesInNumPyOrder()
    {
        var seed = new SeedSequence(7);
        var words = seed.GenerateState(4);
        CollectionAssert.AreEqual(new uint[] { 2083679832, 3939563265, 4185785210, 142198000 }, words);
        words[0] = 0;
        Assert.AreEqual(2083679832u, seed.GenerateState(1)[0]);
        CollectionAssert.AreEqual(new ulong[] { 16920295385781661272, 610735763742393210 }, seed.GenerateState64(2));
    }

    [TestMethod]
    public void CacheResetsAndBroadcastStateStayBehindTheirOwners()
    {
        var resets = typeof(GeneratedDelegates).GetMethods(BindingFlags.Static | BindingFlags.NonPublic)
            .Where(m => m.Name.StartsWith("Clear", StringComparison.Ordinal)).ToArray();
        Assert.IsTrue(resets.Length > 0);
        foreach (var method in resets)
            Assert.IsTrue(method.IsPrivate, method.Name);
        foreach (string name in new[] { nameof(np.Broadcast.shape), nameof(np.Broadcast.iters) })
            Assert.IsTrue(typeof(np.Broadcast).GetProperty(name)!.GetSetMethod(true)!.IsPrivate, name);
    }
}
