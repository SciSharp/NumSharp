using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Printing;

namespace NumSharp.Tests;

/// <summary>
///     What a program outside the library can do with its core types, and what is kept from it: a member that only doubles a public one,
///     and the decisions about memory layout. Whatever is public can't be taken back after a release.
/// </summary>
/// <remarks>
///     This project is a friend of the library, so a call that compiles here says nothing about an outside program. The calls below use
///     public members only (the file compiles in an unsigned project too), and what is internal is looked up by name.
/// </remarks>
[TestClass]
public class CorePublicSurfaceTests
{
    /// <summary>Members of a type that an outside program sees.</summary>
    private const BindingFlags Open = BindingFlags.Public | BindingFlags.Static | BindingFlags.Instance | BindingFlags.DeclaredOnly;

    /// <summary>Members of a type that it doesn't.</summary>
    private const BindingFlags Hidden = BindingFlags.NonPublic | BindingFlags.Static | BindingFlags.Instance | BindingFlags.DeclaredOnly;

    /// <summary>The constructor that takes a dtype descriptor and the one of <c>np.broadcast</c> are open, and so are the helpers and
    ///     limits that nothing public repeats.</summary>
    [TestMethod]
    public void ExternalCallersCanConstructValidatedArrays()
    {
        // Direct calls alone would pass with InternalsVisibleTo.
        Assert.IsTrue(typeof(OrderResolver).IsVisible);

        Assert.AreEqual(16L, NDIterBufferManager.MinBufferSize);
        Assert.AreEqual(10_000_000L, NDIterBufferManager.MaxBufferSize);

        Assert.IsNotNull(typeof(NumSharp.Generic.NDArray<int>).GetConstructor(new[] { typeof(DType), typeof(Shape), typeof(bool) }));
        Assert.IsNotNull(typeof(np.Broadcast).GetConstructor(new[] { typeof(NDArray[]) }));
    }

    /// <summary>The functions that hand out the typed iterators check type, order and write access before anything is read, and walk in
    ///     the order they were asked for.</summary>
    [TestMethod]
    public void TheIteratorFunctionsCheckTheirArgumentsAndKeepTheOrder()
    {
        using var a = np.array(new int[] { 1, 2, 3 });
        using var reverse = a["::-1"];
        int memoryOrder = 0;
        foreach (var chunk in np.nditer_chunks<int>(reverse))
            foreach (int item in chunk)
                memoryOrder = 10 * memoryOrder + item;
        Assert.AreEqual(123, memoryOrder);

        int logical = 0;
        foreach (int item in np.nditer<int>(reverse, order: 'C'))
            logical = 10 * logical + item;
        Assert.AreEqual(321, logical);
        Assert.ThrowsExactly<NotSupportedException>(() =>
        {
            foreach (var _ in np.nditer_chunks<int>(reverse, order: 'C')) { }
        });

        using var wide = np.zeros(new Shape(2, 3), np.int32);
        using var broadcast = np.broadcast_to(a, new Shape(2, 3));
        CollectionAssert.AreEqual(new[] { 1, 2, 3, 1, 2, 3 }, np.broadcast(a, wide).iters[0].Cast<int>().ToArray());
        CollectionAssert.AreEqual(new[] { 1, 2, 3, 1, 2, 3 }, new np.Broadcast(a, wide).iters[0].Cast<int>().ToArray());
        Assert.ThrowsExactly<ArgumentException>(() => np.flat<double>(a));
        Assert.ThrowsExactly<ArgumentException>(() => np.ndenumerate<int>(broadcast).AsRef(writeable: true));
        Assert.ThrowsExactly<ArgumentException>(() => np.nditer<int>(broadcast, writeable: true));
        Assert.ThrowsExactly<ValueError>(() => np.nditer_chunks<int>(a, order: '?'));
        Assert.ThrowsExactly<ArgumentException>(() => new NumSharp.Generic.NDArray<int>(np.float64, a.Shape, true));
        using var typed = new NumSharp.Generic.NDArray<int>(np.int32, a.Shape, true);
        Assert.AreEqual(3L, typed.size);
    }

    /// <summary>The checked offsets take coordinates as NumPy does, from the end too, and refuse one outside the array, where
    ///     <see cref="Shape.GetOffset(long[])"/> and <see cref="Shape.TransformOffset"/> answer with an address behind it.</summary>
    [TestMethod]
    public void ShapeChecksUseLogicalCoordinatesAndRejectIncompatibleLayouts()
    {
        var shape = np.broadcast_shapes(new Shape(2, 1), new Shape(1, 3));
        CollectionAssert.AreEqual(new long[] { 2, 3 }, shape.Dimensions);
        Assert.AreEqual(4L, shape.GetOffsetChecked(new[] { -1, -2 }));
        Assert.AreEqual(4L, shape.GetOffsetChecked(new long[] { -1, -2 }));
        Assert.AreEqual(4L, shape.TransformOffsetChecked(-2));
        Assert.ThrowsExactly<IndexError>(() => shape.TransformOffsetChecked(6));
        Assert.ThrowsExactly<IndexError>(() => shape.GetOffsetChecked(new[] { 2, 0 }));
        CollectionAssert.AreEqual(new long[] { 0, 1 }, np.broadcast_to(new Shape(3), shape).Strides);
        Assert.AreEqual('F', OrderResolver.Resolve('A', new Shape(new long[] { 2, 3 }, order: 'F')));
        Assert.ThrowsExactly<ValueError>(() => OrderResolver.Convert('?'));
    }

    /// <summary>What the hidden doubles answer is reachable through NumPy's names, and the copies an outside program can take are its own.</summary>
    [TestMethod]
    public void DescriptorAndScalarQueriesAnswerThroughTheirPublicNames()
    {
        NDScalarType scalar = (DType)typeof(float);
        Assert.IsTrue(np.floating.__subclasscheck__(scalar));
        Assert.IsTrue(np.issubdtype(np.float32, np.floating));
        Assert.IsTrue(np.can_cast(np.uint32, np.int16, "same_kind"));
        Assert.AreEqual(np.float32, np.dtype(scalar));
        Assert.AreEqual(np.float64, np.promote_types(np.int32, np.float32));
        Assert.AreEqual(np.uint16, NPTypeCode.Char.AsNumpyDescr());
        using var minusOne = np.array(new[] { -1d });
        using var spacing = np.spacing(minusOne);
        Assert.AreEqual(-2.220446049250313e-16, spacing.GetDouble(0));
        Assert.AreEqual(Shape.Scalar, new Shape());
        var copy = np.float32.Copy();
        Assert.AreNotSame(np.float32, copy);
        Assert.AreEqual(np.float32, copy);
        var options = new PrintOptions { precision = 3 };
        options.Clone().precision = 8;
        Assert.AreEqual(3, options.precision);
    }

    /// <summary>The C# arrays of seed words belong to the caller, and hold NumPy's words in NumPy's order.</summary>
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

    /// <summary>
    ///     A member stays internal when it only repeats a public one (the second half of each line says which), and so does what decides
    ///     how a fresh buffer is laid out: two names for one thing have to be documented and kept forever, and the layout rules change
    ///     with the allocator. The owner's decision of 2026-12-27; <c>370840455</c> had opened them.
    /// </summary>
    [TestMethod]
    public void DoublesOfPublicMembersAndLayoutDecisionsStayInternal()
    {
        var wrong = new List<string>();   // all of them at once: whoever opened one has often opened several

        foreach (string name in new[]
                 {
                     "NumSharp.NPTypeHierarchy",             // np.issubdtype, np.can_cast, np.maximum_sctype
                     "NumSharp.Utilities.NDSpacingMath"      // np.spacing
                 })
            if (typeof(NDArray).Assembly.GetType(name, throwOnError: true)!.IsVisible)
                wrong.Add(name);

        foreach (var (type, name) in new[]
                 {
                     (typeof(NDIterCasting), "PromoteTypes"),         // np.promote_types
                     (typeof(NDScalarType), "ToDescriptor"),          // np.dtype(cls)
                     (typeof(NDScalarType), "IsSubclassOf"),          // __subclasscheck__
                     (typeof(NDScalarType), "OfElementType"),         // a cast from DType
                     (typeof(Shape), "BroadcastShape"),               // np.broadcast_shapes
                     (typeof(Shape), "BroadcastTo"),                  // np.broadcast_to
                     (typeof(Shape), "NewScalar"),                    // Shape.Scalar
                     (typeof(Shape), "ForFreshAllocation"), (typeof(Shape), "KeepOrder"), (typeof(Shape), "DenseAxisOrder"),
                     (typeof(Shape), "IsDenseInSomeAxisOrder"), (typeof(Shape), "IsDensePermutation")
                 })
            if (type.GetMember(name, Open).Length != 0)
                wrong.Add($"{type.Name}.{name}");
            else if (type.GetMember(name, Hidden).Length == 0)   // a renamed member would satisfy the line above for ever
                wrong.Add($"{type.Name}.{name} is not there under that name");

        foreach (var type in new[]
                 {
                     typeof(np.FlatIterator), typeof(np.FlatRefIter<int>),        // np.flat
                     typeof(np.NDRefIter<int>), typeof(np.NDChunkIter<int>),      // np.nditer, np.nditer_chunks
                     typeof(np.NDEnumerateRef<int>),                              // np.ndenumerate<T>(a).AsRef()
                     typeof(NDArrayFlags), typeof(NDFlatIterator)                 // a.flags, np.broadcast(...).iters
                 })
            if (type.GetConstructors().Length != 0)
                wrong.Add($"new {type.Name}");
        if (typeof(np.Broadcast).GetConstructor(new[] { typeof(NDArray), typeof(NDArray) }) is not null)   // the one for any number of operands
            wrong.Add("new Broadcast(op1, op2)");

        Assert.AreEqual("", string.Join(", ", wrong), "these are to be internal");
    }

    /// <summary>What empties the caches of compiled code, and the state of a broadcast, can be changed only by the types that own them.</summary>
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
