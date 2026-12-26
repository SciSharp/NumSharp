using System;
using NumSharp.Generic;

namespace NumSharp.Tests.Casting
{
    /// <summary>
    ///     What converts an NDArray into one of its subclasses - <see cref="NDMatrix"/>, <see cref="NDCharArray"/>,
    ///     <see cref="NDArray{TDType}"/> - since no cast can (C# forbids a user-defined conversion between a class and its
    ///     derived class: CS0553 / CS0554, so <c>(NDMatrix)nd</c> is always C#'s built-in downcast). The downcast is a type
    ///     check: it refuses a plain array and gives back the class of an object that already is one (an np.* result over a
    ///     matrix is typed NDArray but IS an NDMatrix); NumPy's converters change the class, each with NumPy 2.4.2's sharing
    ///     (probed: <c>np.asmatrix</c> and <c>a.view(type)</c> view, <c>np.char.asarray</c> copies a str array - its
    ///     itemsize differs - and views a bytes one); the typed wrappers view a matching dtype and refuse or convert another.
    /// </summary>
    /// <remarks>The owner skipped the question of a build-time warning for such downcasts (2026-12-18): no new API, the
    ///     behavior pinned here, the converters documented.</remarks>
    [TestClass]
    public class SubclassConversionTests
    {
        /// <summary>
        ///     <c>(NDMatrix)nd</c>, <c>(NDCharArray)nd</c> and <c>(NDArray&lt;long&gt;)nd</c> of a plain array are C#'s
        ///     downcast, refused with the runtime's own text - no conversion runs; <c>as</c> / <c>is</c> test the class
        ///     without throwing.
        /// </summary>
        /// <exception cref="AssertFailedException">A downcast of a plain array converts or throws otherwise.</exception>
        [TestMethod]
        public void DowncastOfAPlainArray_IsCSharpsTypeCheck_AndIsRefused()
        {
            NDArray nd = np.arange(4).reshape(2, 2);
            new Action(() => _ = (NDMatrix)nd).Should().Throw<InvalidCastException>()
                .WithMessage("Unable to cast object of type 'NumSharp.NDArray' to type 'NumSharp.NDMatrix'.");
            new Action(() => _ = (NDCharArray)nd).Should().Throw<InvalidCastException>()
                .WithMessage("Unable to cast object of type 'NumSharp.NDArray' to type 'NumSharp.NDCharArray'.");
            new Action(() => _ = (NDArray<long>)nd).Should().Throw<InvalidCastException>()
                .WithMessage("Unable to cast object of type 'NumSharp.NDArray' to type 'NumSharp.Generic.NDArray`1[System.Int64]'.");
            (nd as NDMatrix).Should().BeNull();
            (nd is NDMatrix).Should().BeFalse();
        }

        /// <summary>
        ///     The downcast gives the class back wherever the object already is one: an np.* result over a matrix
        ///     (<c>np.add</c>, <c>.T</c>, an axis reduction) is typed NDArray and IS an NDMatrix, a chararray or a typed
        ///     wrapper held in an NDArray variable is still one - while <c>np.asarray(m)</c> and <c>m.A</c> are plain.
        /// </summary>
        /// <exception cref="AssertFailedException">A downcast of an object of that class fails, or a plain result is not plain.</exception>
        [TestMethod]
        public void DowncastOfAnObjectOfTheClass_GivesTheClassBack()
        {
            var m = np.asmatrix(np.arange(4).reshape(2, 2));
            ((NDMatrix)np.add(m, 1)).ToArray<long>().Should().Equal(1L, 2L, 3L, 4L);
            ((NDMatrix)m.T).shape.Should().Equal(2L, 2L);
            ((NDMatrix)np.sum(m, 0)).shape.Should().Equal(new[] { 1L, 2L }, "a matrix's reduction keeps two axes");
            np.asarray(m).Should().BeOfType<NDArray>("np.asarray drops the class");
            m.A.Should().BeOfType<NDArray>();

            NDArray chars = np.@char.array(new[] { "a " });
            ((NDCharArray)chars).Should().BeOfType<NDCharArray>();
            NDArray typed = np.arange(3).MakeGeneric<long>();
            ((NDArray<long>)typed).Should().BeOfType<NDArray<long>>();
        }

        /// <summary>
        ///     NumPy's converters change the class with NumPy 2.4.2's sharing: <c>np.asmatrix</c> views (a 1-D array as a
        ///     (1, N) row) and refuses more than two axes; <c>a.view(typeof(NDMatrix))</c> / <c>a.view(typeof(NDCharArray))</c>
        ///     view (a chararray only of text); <c>np.char.asarray</c> copies a str array and views a bytes one; and
        ///     <c>view</c> refuses the typed wrapper, which has no NumPy counterpart.
        /// </summary>
        /// <exception cref="AssertFailedException">A converter gives another class, or shares otherwise than NumPy.</exception>
        [TestMethod]
        public void NumPysConverters_ChangeTheClass_WithNumPysSharing()
        {
            var nd = np.arange(4).reshape(2, 2);
            var m = np.asmatrix(nd);
            m.Should().BeOfType<NDMatrix>();
            np.shares_memory(m, nd).Should().BeTrue();
            var row = np.asmatrix(np.arange(3));
            row.shape.Should().Equal(1L, 3L);
            new Action(() => np.asmatrix(np.zeros(new Shape(2, 2, 2)))).Should().Throw<ValueError>().WithMessage("shape too large to be a matrix.");

            var viewed = nd.view(typeof(NDMatrix));
            viewed.Should().BeOfType<NDMatrix>();
            np.shares_memory(viewed, nd).Should().BeTrue();

            var str = np.array(new[] { "ab", "c" });
            var chars = str.view(typeof(NDCharArray));
            chars.Should().BeOfType<NDCharArray>();
            np.shares_memory(chars, str).Should().BeTrue();
            new Action(() => np.arange(3).view(typeof(NDCharArray))).Should().Throw<ValueError>().WithMessage("Can only create a chararray from string data.");

            np.shares_memory(np.@char.asarray(str), str).Should().BeFalse("NumPy copies a str array: its itemsize // 4 differs");
            var bytes = np.array(new[] { "ab", "c" }, "S2");
            np.shares_memory(np.@char.asarray(bytes), bytes).Should().BeTrue("NumPy views a bytes array");

            new Action(() => nd.view(typeof(NDArray<long>))).Should().Throw<NotSupportedException>();
        }

        /// <summary>
        ///     The typed wrappers: <c>MakeGeneric&lt;T&gt;()</c> views a matching dtype (its own shape, the same memory) and
        ///     refuses another; <c>AsGeneric&lt;T&gt;()</c> wraps the SAME storage of a matching dtype and returns null for
        ///     another; <c>AsOrMakeGeneric&lt;T&gt;()</c> views a matching dtype and converts another into a fresh copy.
        /// </summary>
        /// <exception cref="AssertFailedException">A wrapper shares, refuses or converts otherwise.</exception>
        [TestMethod]
        public void TypedWrappers_ViewAMatchingDtype_RefuseOrConvertAnother()
        {
            var nd = np.arange(4).reshape(2, 2);
            var made = nd.MakeGeneric<long>();
            np.shares_memory(made, nd).Should().BeTrue();
            made.Storage.Should().NotBeSameAs(nd.Storage, "MakeGeneric is an alias with its own shape");
            new Action(() => nd.MakeGeneric<int>()).Should().Throw<ArgumentException>().WithMessage("Storage type must be the same as T. Int64 != Int32*");

            nd.AsGeneric<int>().Should().BeNull("AsGeneric is a try-cast");
            nd.AsGeneric<long>().Storage.Should().BeSameAs(nd.Storage, "AsGeneric wraps the very storage object, no alias of its own");

            var converted = nd.AsOrMakeGeneric<int>();
            converted.dtype.Should().Be(typeof(int));
            np.shares_memory(converted, nd).Should().BeFalse("another dtype is a converted copy");
            np.shares_memory(nd.AsOrMakeGeneric<long>(), nd).Should().BeTrue("a matching dtype is a view");
        }
    }
}
