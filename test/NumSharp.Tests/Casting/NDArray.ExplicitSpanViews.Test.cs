using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using static NumSharp.Tests.Casting.ExplicitManagedArrayCastSupport;

namespace NumSharp.Tests.Casting
{
    /// <summary>
    ///     Exhaustive coverage of NDArray's explicit VIEW casts - <c>Span&lt;T&gt;</c>, <c>ReadOnlySpan&lt;T&gt;</c>,
    ///     <c>Memory&lt;T&gt;</c>, <c>ReadOnlyMemory&lt;T&gt;</c> for the 15 dtypes (60 operators): each views exactly the
    ///     array's own buffer (the address <c>nd.Unsafe</c> gives, every element, writes going through), 0-d / empty /
    ///     offset-slice / null arrays, and every refusal with its exact text - another dtype or a text array (a view cannot
    ///     convert), a non-C-contiguous layout, a read-only array for the writable views, more than
    ///     <see cref="int.MaxValue"/> elements.
    /// </summary>
    /// <remarks>
    ///     The owner's condition (2026-12-16): a view only when T matches the dtype and the array fits a span, otherwise the
    ///     cast refuses. A span is a ref struct, so the operators are called through this table of typed lambdas rather than
    ///     by reflection (a ref struct cannot be boxed into an invoke result).
    /// </remarks>
    [TestClass]
    public unsafe class ExplicitSpanViewTests
    {
        /// <summary>A view's elements (boxed, in order), the address of its first element and its length.</summary>
        /// <param name="Elements">The elements.</param>
        /// <param name="Address">The address of element 0 (0 for an empty view).</param>
        /// <param name="Length">The length.</param>
        private readonly record struct Seen(object[] Elements, nint Address, int Length);

        /// <summary>Reads a view: its elements, the address of its first element and its length.</summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="view">The view (a span or a memory's span).</param>
        /// <returns>What the view shows.</returns>
        private static Seen Of<T>(ReadOnlySpan<T> view) where T : unmanaged
            => new Seen(view.ToArray().Cast<object>().ToArray(),
                view.IsEmpty ? 0 : (nint)System.Runtime.CompilerServices.Unsafe.AsPointer(ref MemoryMarshal.GetReference(view)), view.Length);

        /// <summary>
        ///     All 60 view operators, as (dtype, view kind, the cast through a typed lambda). The lambdas are the only way to
        ///     reach a ref-struct-returning operator generically.
        /// </summary>
        private static readonly (NPTypeCode Code, string Kind, Func<NDArray, Seen> View)[] Views =
        {
            (NPTypeCode.Boolean, "Span", nd => Of<bool>((Span<bool>)nd)),
            (NPTypeCode.Boolean, "ReadOnlySpan", nd => Of((ReadOnlySpan<bool>)nd)),
            (NPTypeCode.Boolean, "Memory", nd => Of<bool>(((Memory<bool>)nd).Span)),
            (NPTypeCode.Boolean, "ReadOnlyMemory", nd => Of(((ReadOnlyMemory<bool>)nd).Span)),
            (NPTypeCode.Byte, "Span", nd => Of<byte>((Span<byte>)nd)),
            (NPTypeCode.Byte, "ReadOnlySpan", nd => Of((ReadOnlySpan<byte>)nd)),
            (NPTypeCode.Byte, "Memory", nd => Of<byte>(((Memory<byte>)nd).Span)),
            (NPTypeCode.Byte, "ReadOnlyMemory", nd => Of(((ReadOnlyMemory<byte>)nd).Span)),
            (NPTypeCode.SByte, "Span", nd => Of<sbyte>((Span<sbyte>)nd)),
            (NPTypeCode.SByte, "ReadOnlySpan", nd => Of((ReadOnlySpan<sbyte>)nd)),
            (NPTypeCode.SByte, "Memory", nd => Of<sbyte>(((Memory<sbyte>)nd).Span)),
            (NPTypeCode.SByte, "ReadOnlyMemory", nd => Of(((ReadOnlyMemory<sbyte>)nd).Span)),
            (NPTypeCode.Int16, "Span", nd => Of<short>((Span<short>)nd)),
            (NPTypeCode.Int16, "ReadOnlySpan", nd => Of((ReadOnlySpan<short>)nd)),
            (NPTypeCode.Int16, "Memory", nd => Of<short>(((Memory<short>)nd).Span)),
            (NPTypeCode.Int16, "ReadOnlyMemory", nd => Of(((ReadOnlyMemory<short>)nd).Span)),
            (NPTypeCode.UInt16, "Span", nd => Of<ushort>((Span<ushort>)nd)),
            (NPTypeCode.UInt16, "ReadOnlySpan", nd => Of((ReadOnlySpan<ushort>)nd)),
            (NPTypeCode.UInt16, "Memory", nd => Of<ushort>(((Memory<ushort>)nd).Span)),
            (NPTypeCode.UInt16, "ReadOnlyMemory", nd => Of(((ReadOnlyMemory<ushort>)nd).Span)),
            (NPTypeCode.Int32, "Span", nd => Of<int>((Span<int>)nd)),
            (NPTypeCode.Int32, "ReadOnlySpan", nd => Of((ReadOnlySpan<int>)nd)),
            (NPTypeCode.Int32, "Memory", nd => Of<int>(((Memory<int>)nd).Span)),
            (NPTypeCode.Int32, "ReadOnlyMemory", nd => Of(((ReadOnlyMemory<int>)nd).Span)),
            (NPTypeCode.UInt32, "Span", nd => Of<uint>((Span<uint>)nd)),
            (NPTypeCode.UInt32, "ReadOnlySpan", nd => Of((ReadOnlySpan<uint>)nd)),
            (NPTypeCode.UInt32, "Memory", nd => Of<uint>(((Memory<uint>)nd).Span)),
            (NPTypeCode.UInt32, "ReadOnlyMemory", nd => Of(((ReadOnlyMemory<uint>)nd).Span)),
            (NPTypeCode.Int64, "Span", nd => Of<long>((Span<long>)nd)),
            (NPTypeCode.Int64, "ReadOnlySpan", nd => Of((ReadOnlySpan<long>)nd)),
            (NPTypeCode.Int64, "Memory", nd => Of<long>(((Memory<long>)nd).Span)),
            (NPTypeCode.Int64, "ReadOnlyMemory", nd => Of(((ReadOnlyMemory<long>)nd).Span)),
            (NPTypeCode.UInt64, "Span", nd => Of<ulong>((Span<ulong>)nd)),
            (NPTypeCode.UInt64, "ReadOnlySpan", nd => Of((ReadOnlySpan<ulong>)nd)),
            (NPTypeCode.UInt64, "Memory", nd => Of<ulong>(((Memory<ulong>)nd).Span)),
            (NPTypeCode.UInt64, "ReadOnlyMemory", nd => Of(((ReadOnlyMemory<ulong>)nd).Span)),
            (NPTypeCode.Char, "Span", nd => Of<char>((Span<char>)nd)),
            (NPTypeCode.Char, "ReadOnlySpan", nd => Of((ReadOnlySpan<char>)nd)),
            (NPTypeCode.Char, "Memory", nd => Of<char>(((Memory<char>)nd).Span)),
            (NPTypeCode.Char, "ReadOnlyMemory", nd => Of(((ReadOnlyMemory<char>)nd).Span)),
            (NPTypeCode.Half, "Span", nd => Of<Half>((Span<Half>)nd)),
            (NPTypeCode.Half, "ReadOnlySpan", nd => Of((ReadOnlySpan<Half>)nd)),
            (NPTypeCode.Half, "Memory", nd => Of<Half>(((Memory<Half>)nd).Span)),
            (NPTypeCode.Half, "ReadOnlyMemory", nd => Of(((ReadOnlyMemory<Half>)nd).Span)),
            (NPTypeCode.Single, "Span", nd => Of<float>((Span<float>)nd)),
            (NPTypeCode.Single, "ReadOnlySpan", nd => Of((ReadOnlySpan<float>)nd)),
            (NPTypeCode.Single, "Memory", nd => Of<float>(((Memory<float>)nd).Span)),
            (NPTypeCode.Single, "ReadOnlyMemory", nd => Of(((ReadOnlyMemory<float>)nd).Span)),
            (NPTypeCode.Double, "Span", nd => Of<double>((Span<double>)nd)),
            (NPTypeCode.Double, "ReadOnlySpan", nd => Of((ReadOnlySpan<double>)nd)),
            (NPTypeCode.Double, "Memory", nd => Of<double>(((Memory<double>)nd).Span)),
            (NPTypeCode.Double, "ReadOnlyMemory", nd => Of(((ReadOnlyMemory<double>)nd).Span)),
            (NPTypeCode.Decimal, "Span", nd => Of<decimal>((Span<decimal>)nd)),
            (NPTypeCode.Decimal, "ReadOnlySpan", nd => Of((ReadOnlySpan<decimal>)nd)),
            (NPTypeCode.Decimal, "Memory", nd => Of<decimal>(((Memory<decimal>)nd).Span)),
            (NPTypeCode.Decimal, "ReadOnlyMemory", nd => Of(((ReadOnlyMemory<decimal>)nd).Span)),
            (NPTypeCode.Complex, "Span", nd => Of<Complex>((Span<Complex>)nd)),
            (NPTypeCode.Complex, "ReadOnlySpan", nd => Of((ReadOnlySpan<Complex>)nd)),
            (NPTypeCode.Complex, "Memory", nd => Of<Complex>(((Memory<Complex>)nd).Span)),
            (NPTypeCode.Complex, "ReadOnlyMemory", nd => Of(((ReadOnlyMemory<Complex>)nd).Span)),
        };

        /// <summary>Whether a view kind can write (Span and Memory).</summary>
        /// <param name="kind">The view kind.</param>
        /// <returns>True for the writable kinds.</returns>
        private static bool Writable(string kind) => !kind.StartsWith("ReadOnly", StringComparison.Ordinal);

        /// <summary>
        ///     The address of an array's first logical byte, read through the dtype-agnostic <c>nd.Unsafe.ReadOnlyBytes()</c>
        ///     (<c>Pointer&lt;T&gt;()</c> insists on the exact dtype).
        /// </summary>
        /// <param name="nd">A non-empty C-contiguous array.</param>
        /// <returns>The address.</returns>
        private static nint BufferAddress(NDArray nd)
            => (nint)System.Runtime.CompilerServices.Unsafe.AsPointer(ref MemoryMarshal.GetReference(nd.Unsafe.ReadOnlyBytes()));

        /// <summary>
        ///     Every one of the 60 operators views a C-contiguous array of its own dtype: the 1-D and 3-D arrays' every
        ///     element in C order, the length, and the very address <c>nd.Unsafe</c> views - no copy.
        /// </summary>
        /// <exception cref="AssertFailedException">A view copies, misses an element, or has the wrong length.</exception>
        [TestMethod]
        public void EveryViewOperator_ViewsItsOwnDtype_WithoutACopy()
        {
            Views.Should().HaveCount(60);
            foreach (var (code, kind, view) in Views)
            {
                foreach (var source in new[] { np.arange(12).astype(code), np.arange(24).astype(code).reshape(2, 3, 4) })
                {
                    Seen seen = view(source);
                    seen.Length.Should().Be((int)source.size, $"{kind}<{code}>");
                    ShouldBitEqual(seen.Elements, Boxed(source), $"{kind}<{code}> of a {source.ndim}-D array");
                    seen.Address.Should().Be(BufferAddress(source), $"{kind}<{code}> views the buffer itself");
                }
            }
        }

        /// <summary>
        ///     A view aliases: a write through a <c>Span</c> or <c>Memory</c> lands in the array, and the array's own writes
        ///     show through every kind, for numbers, bool, char, decimal, Half and complex alike.
        /// </summary>
        /// <exception cref="AssertFailedException">A write does not go through.</exception>
        [TestMethod]
        public void Writes_GoThroughBothWays()
        {
            var ints = np.arange(4).astype(NPTypeCode.Int32);
            Span<int> span = (Span<int>)ints;
            span[1] = 100;
            ((int)ints[1]).Should().Be(100);
            Memory<int> memory = (Memory<int>)ints;
            memory.Span[2] = 200;
            ((int)ints[2]).Should().Be(200);
            ints[3] = 300;
            ((ReadOnlySpan<int>)ints)[3].Should().Be(300);
            ((ReadOnlyMemory<int>)ints).Span[3].Should().Be(300);

            var complex = np.zeros(new Shape(2), typeof(Complex));
            ((Span<Complex>)complex)[1] = new Complex(1, -2);
            ((Complex)complex[1]).Should().Be(new Complex(1, -2));
            var decimals = np.zeros(new Shape(2), typeof(decimal));
            ((Memory<decimal>)decimals).Span[0] = 1.25m;
            ((decimal)decimals[0]).Should().Be(1.25m);
            var halves = np.zeros(new Shape(2), typeof(Half));
            ((Span<Half>)halves)[0] = (Half)1.5;
            ((Half)halves[0]).Should().Be((Half)1.5);
            var flags = np.zeros(new Shape(2), typeof(bool));
            ((Span<bool>)flags)[1] = true;
            ((bool)flags[1]).Should().BeTrue();
            var chars = np.array(new[] { 'a', 'b' });
            ((Span<char>)chars)[0] = 'z';
            ((char)chars[0]).Should().Be('z');
            GC.KeepAlive(ints);
        }

        /// <summary>
        ///     The shapes a view takes: an offset slice (C-contiguous from its own start) views exactly its elements from
        ///     their address in the parent's buffer; a 0-d array is a one-element view; an empty array an empty one; a null
        ///     array the empty view for all 60 operators; and each view is the one <c>nd.Unsafe</c> gives.
        /// </summary>
        /// <exception cref="AssertFailedException">A shape is viewed differently.</exception>
        [TestMethod]
        public void OffsetSlices_ZeroD_Empty_AndNull()
        {
            var parent = np.arange(10).astype(NPTypeCode.Int64);
            var slice = parent["2:5"];
            ReadOnlySpan<long> sliced = (ReadOnlySpan<long>)slice;
            sliced.ToArray().Should().Equal(2L, 3L, 4L);
            ((nint)System.Runtime.CompilerServices.Unsafe.AsPointer(ref MemoryMarshal.GetReference(sliced)))
                .Should().Be((nint)parent.Unsafe.Pointer<long>() + 2 * sizeof(long));
            ((Span<long>)slice)[0] = -1;
            ((long)parent[2]).Should().Be(-1L);

            var zeroD = np.array(5.0);
            zeroD.ndim.Should().Be(0);
            Span<double> one = (Span<double>)zeroD;
            one.Length.Should().Be(1);
            one[0].Should().Be(5.0);
            // An element read by an integer index is a read-only scalar, as NDArray.Scalar is: only the read-only views take it.
            var element = np.arange(3).astype(NPTypeCode.Double)["1"];
            element.flags.writeable.Should().BeFalse();
            new Action(() => _ = ((Span<double>)element).Length).Should().Throw<InvalidCastException>().WithMessage("Cannot view a read-only array*");
            ((ReadOnlySpan<double>)element)[0].Should().Be(1.0);
            ((ReadOnlySpan<double>)NDArray.Scalar(2.5))[0].Should().Be(2.5, "a read-only scalar still has a read-only view");
            ((Span<double>)np.zeros(new Shape(0), typeof(double))).IsEmpty.Should().BeTrue();
            ((Memory<double>)np.zeros(new Shape(3, 0), typeof(double))).IsEmpty.Should().BeTrue();

            foreach (var (code, kind, view) in Views)
            {
                Seen seen = view(null);
                seen.Length.Should().Be(0, $"{kind}<{code}> of null is the empty view");
            }

            var values = np.arange(6).astype(NPTypeCode.Int32);
            Span<int> mine = (Span<int>)values;
            Span<int> its = values.Unsafe.Span<int>();
            mine.Length.Should().Be(its.Length);
            System.Runtime.CompilerServices.Unsafe.AreSame(ref MemoryMarshal.GetReference(mine), ref MemoryMarshal.GetReference(its))
                .Should().BeTrue("the cast is nd.Unsafe's view");
        }

        /// <summary>
        ///     A view never converts: every operator refuses an array of each of the other 14 dtypes and every text array
        ///     (str, bytes, StringDType) with the exact text that names the dtype, the view and the copying cast that does
        ///     convert.
        /// </summary>
        /// <exception cref="AssertFailedException">A view of another dtype is allowed, or the text differs.</exception>
        [TestMethod]
        public void EveryViewOperator_RefusesEveryOtherDtype()
        {
            var sources = Dtypes.Select(d => np.arange(4).astype(d))
                .Append(np.array(new[] { "ab" })).Append(np.array(new[] { "ab" }, "S2"))
                .Append(np.array(new object[] { "ab" }, np.dtypes.StringDType())).ToArray();
            foreach (var (code, kind, view) in Views)
            {
                string element = Keyword(ElementType(code));
                foreach (var source in sources.Where(s => s.typecode != code))
                {
                    new Action(() => view(source)).Should().Throw<InvalidCastException>($"{kind}<{element}> of {source.dtype}")
                        .WithMessage($"Cannot view an array of dtype {source.dtype} as {kind}<{element}>: a view reads the buffer as it is and cannot convert; cast to {element}[] for a converted copy, or view a.astype(typeof({element})).");
                }
            }
        }

        /// <summary>
        ///     A view is one C-order run of the buffer: every operator refuses a transposed, F-ordered, stepped, reversed,
        ///     column or broadcast array with the exact text naming its shape, before any element is touched.
        /// </summary>
        /// <exception cref="AssertFailedException">A non-contiguous array is viewed, or the text differs.</exception>
        [TestMethod]
        public void EveryViewOperator_RefusesEveryNonContiguousLayout()
        {
            foreach (var (code, kind, view) in Views)
            {
                string element = Keyword(ElementType(code));
                var m = np.arange(12).astype(code).reshape(3, 4);
                var layouts = new (string Name, NDArray Array)[]
                {
                    ("transposed", m.T), ("F order", np.asfortranarray(m)), ("stepped", m[":, ::2"]), ("reversed", m["::-1"]),
                    ("column", m[":, 1"]), ("broadcast", np.broadcast_to(m["0"], new Shape(2, 4))),
                };
                foreach (var (name, array) in layouts)
                {
                    new Action(() => view(array)).Should().Throw<InvalidCastException>($"{kind}<{element}> of a {name} array")
                        .WithMessage($"Cannot view a non-C-contiguous array of shape {Tuple(array.Shape.dimensions)} as {kind}<{element}>: a view covers one C-order run of the buffer, and this array's elements are not one; cast to {element}[] for a copy, or view np.ascontiguousarray(a).");
                }
            }
        }

        /// <summary>
        ///     A read-only array (<c>flags.writeable = false</c>, a scalar from <c>NDArray.Scalar</c>) is refused by the
        ///     writable views, as NumPy refuses a writable buffer of one, with the text that names the read-only view - which
        ///     takes it, for all 15 dtypes.
        /// </summary>
        /// <exception cref="AssertFailedException">A writable view of a read-only array is allowed, or a read-only view is
        ///     refused.</exception>
        [TestMethod]
        public void ReadOnlyArrays_TakeOnlyTheReadOnlyViews()
        {
            foreach (var (code, kind, view) in Views)
            {
                string element = Keyword(ElementType(code));
                var frozen = np.arange(3).astype(code);
                frozen.flags.writeable = false;
                if (Writable(kind))
                    new Action(() => view(frozen)).Should().Throw<InvalidCastException>($"{kind}<{element}> of a read-only array")
                        .WithMessage($"Cannot view a read-only array as {kind}<{element}>: writes through it would bypass the read-only flag; cast to ReadOnly{kind}<{element}> instead.");
                else
                    view(frozen).Length.Should().Be(3, $"{kind}<{element}> reads a read-only array");
            }
        }

        /// <summary>
        ///     More elements than a span can count (<see cref="int.MaxValue"/>) is refused for every view kind with the text
        ///     that names the long-indexable alternative. Needs a real 2 GiB C-contiguous array, so it runs only where high
        ///     memory tests run.
        /// </summary>
        /// <exception cref="AssertFailedException">The view is allowed, or the text differs.</exception>
        [TestMethod]
        [HighMemory]
        public void MoreThanIntMaxValueElements_IsRefused()
        {
            var huge = np.empty(new Shape((1L << 31) + 1), typeof(bool));
            foreach (var (code, kind, view) in Views.Where(v => v.Code == NPTypeCode.Boolean))
                new Action(() => view(huge)).Should().Throw<InvalidOperationException>()
                    .WithMessage($"Cannot view 2147483649 elements as {kind}<bool>: its length is an int, at most int.MaxValue (2147483647); use nd.Unsafe.AsSpan<bool>(), a long-indexable UnmanagedSpan, instead.");
            GC.KeepAlive(huge);
        }
    }
}
