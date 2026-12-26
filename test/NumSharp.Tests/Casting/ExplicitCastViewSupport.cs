using System;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;

namespace NumSharp.Tests.Casting
{
    /// <summary>
    ///     The view casts' shared table: all 60 <c>Span</c> / <c>ReadOnlySpan</c> / <c>Memory</c> / <c>ReadOnlyMemory</c>
    ///     operators behind typed lambdas (a ref struct cannot come back through reflection), the reader that turns a view
    ///     into its elements, address and length, and the dtype-agnostic address of an array's buffer - used by the view
    ///     tests and by the state matrix, which runs every view against every array state.
    /// </summary>
    internal static unsafe class ExplicitCastViewSupport
    {
        /// <summary>A view's elements (boxed, in order), the address of its first element and its length.</summary>
        /// <param name="Elements">The elements.</param>
        /// <param name="Address">The address of element 0 (0 for an empty view).</param>
        /// <param name="Length">The length.</param>
        internal readonly record struct ViewSeen(object[] Elements, nint Address, int Length);

        /// <summary>Reads a view: its elements, the address of its first element and its length.</summary>
        /// <typeparam name="T">The element type.</typeparam>
        /// <param name="view">The view (a span or a memory's span).</param>
        /// <returns>What the view shows.</returns>
        internal static ViewSeen ViewOf<T>(ReadOnlySpan<T> view) where T : unmanaged
            => new ViewSeen(view.ToArray().Cast<object>().ToArray(),
                view.IsEmpty ? 0 : (nint)System.Runtime.CompilerServices.Unsafe.AsPointer(ref MemoryMarshal.GetReference(view)), view.Length);

        /// <summary>
        ///     All 60 view operators, as (dtype, view kind, the cast through a typed lambda). The lambdas are the only way to
        ///     reach a ref-struct-returning operator generically.
        /// </summary>
        internal static readonly (NPTypeCode Code, string Kind, Func<NDArray, ViewSeen> View)[] ViewCasts =
        {
            (NPTypeCode.Boolean, "Span", nd => ViewOf<bool>((Span<bool>)nd)),
            (NPTypeCode.Boolean, "ReadOnlySpan", nd => ViewOf((ReadOnlySpan<bool>)nd)),
            (NPTypeCode.Boolean, "Memory", nd => ViewOf<bool>(((Memory<bool>)nd).Span)),
            (NPTypeCode.Boolean, "ReadOnlyMemory", nd => ViewOf(((ReadOnlyMemory<bool>)nd).Span)),
            (NPTypeCode.Byte, "Span", nd => ViewOf<byte>((Span<byte>)nd)),
            (NPTypeCode.Byte, "ReadOnlySpan", nd => ViewOf((ReadOnlySpan<byte>)nd)),
            (NPTypeCode.Byte, "Memory", nd => ViewOf<byte>(((Memory<byte>)nd).Span)),
            (NPTypeCode.Byte, "ReadOnlyMemory", nd => ViewOf(((ReadOnlyMemory<byte>)nd).Span)),
            (NPTypeCode.SByte, "Span", nd => ViewOf<sbyte>((Span<sbyte>)nd)),
            (NPTypeCode.SByte, "ReadOnlySpan", nd => ViewOf((ReadOnlySpan<sbyte>)nd)),
            (NPTypeCode.SByte, "Memory", nd => ViewOf<sbyte>(((Memory<sbyte>)nd).Span)),
            (NPTypeCode.SByte, "ReadOnlyMemory", nd => ViewOf(((ReadOnlyMemory<sbyte>)nd).Span)),
            (NPTypeCode.Int16, "Span", nd => ViewOf<short>((Span<short>)nd)),
            (NPTypeCode.Int16, "ReadOnlySpan", nd => ViewOf((ReadOnlySpan<short>)nd)),
            (NPTypeCode.Int16, "Memory", nd => ViewOf<short>(((Memory<short>)nd).Span)),
            (NPTypeCode.Int16, "ReadOnlyMemory", nd => ViewOf(((ReadOnlyMemory<short>)nd).Span)),
            (NPTypeCode.UInt16, "Span", nd => ViewOf<ushort>((Span<ushort>)nd)),
            (NPTypeCode.UInt16, "ReadOnlySpan", nd => ViewOf((ReadOnlySpan<ushort>)nd)),
            (NPTypeCode.UInt16, "Memory", nd => ViewOf<ushort>(((Memory<ushort>)nd).Span)),
            (NPTypeCode.UInt16, "ReadOnlyMemory", nd => ViewOf(((ReadOnlyMemory<ushort>)nd).Span)),
            (NPTypeCode.Int32, "Span", nd => ViewOf<int>((Span<int>)nd)),
            (NPTypeCode.Int32, "ReadOnlySpan", nd => ViewOf((ReadOnlySpan<int>)nd)),
            (NPTypeCode.Int32, "Memory", nd => ViewOf<int>(((Memory<int>)nd).Span)),
            (NPTypeCode.Int32, "ReadOnlyMemory", nd => ViewOf(((ReadOnlyMemory<int>)nd).Span)),
            (NPTypeCode.UInt32, "Span", nd => ViewOf<uint>((Span<uint>)nd)),
            (NPTypeCode.UInt32, "ReadOnlySpan", nd => ViewOf((ReadOnlySpan<uint>)nd)),
            (NPTypeCode.UInt32, "Memory", nd => ViewOf<uint>(((Memory<uint>)nd).Span)),
            (NPTypeCode.UInt32, "ReadOnlyMemory", nd => ViewOf(((ReadOnlyMemory<uint>)nd).Span)),
            (NPTypeCode.Int64, "Span", nd => ViewOf<long>((Span<long>)nd)),
            (NPTypeCode.Int64, "ReadOnlySpan", nd => ViewOf((ReadOnlySpan<long>)nd)),
            (NPTypeCode.Int64, "Memory", nd => ViewOf<long>(((Memory<long>)nd).Span)),
            (NPTypeCode.Int64, "ReadOnlyMemory", nd => ViewOf(((ReadOnlyMemory<long>)nd).Span)),
            (NPTypeCode.UInt64, "Span", nd => ViewOf<ulong>((Span<ulong>)nd)),
            (NPTypeCode.UInt64, "ReadOnlySpan", nd => ViewOf((ReadOnlySpan<ulong>)nd)),
            (NPTypeCode.UInt64, "Memory", nd => ViewOf<ulong>(((Memory<ulong>)nd).Span)),
            (NPTypeCode.UInt64, "ReadOnlyMemory", nd => ViewOf(((ReadOnlyMemory<ulong>)nd).Span)),
            (NPTypeCode.Char, "Span", nd => ViewOf<char>((Span<char>)nd)),
            (NPTypeCode.Char, "ReadOnlySpan", nd => ViewOf((ReadOnlySpan<char>)nd)),
            (NPTypeCode.Char, "Memory", nd => ViewOf<char>(((Memory<char>)nd).Span)),
            (NPTypeCode.Char, "ReadOnlyMemory", nd => ViewOf(((ReadOnlyMemory<char>)nd).Span)),
            (NPTypeCode.Half, "Span", nd => ViewOf<Half>((Span<Half>)nd)),
            (NPTypeCode.Half, "ReadOnlySpan", nd => ViewOf((ReadOnlySpan<Half>)nd)),
            (NPTypeCode.Half, "Memory", nd => ViewOf<Half>(((Memory<Half>)nd).Span)),
            (NPTypeCode.Half, "ReadOnlyMemory", nd => ViewOf(((ReadOnlyMemory<Half>)nd).Span)),
            (NPTypeCode.Single, "Span", nd => ViewOf<float>((Span<float>)nd)),
            (NPTypeCode.Single, "ReadOnlySpan", nd => ViewOf((ReadOnlySpan<float>)nd)),
            (NPTypeCode.Single, "Memory", nd => ViewOf<float>(((Memory<float>)nd).Span)),
            (NPTypeCode.Single, "ReadOnlyMemory", nd => ViewOf(((ReadOnlyMemory<float>)nd).Span)),
            (NPTypeCode.Double, "Span", nd => ViewOf<double>((Span<double>)nd)),
            (NPTypeCode.Double, "ReadOnlySpan", nd => ViewOf((ReadOnlySpan<double>)nd)),
            (NPTypeCode.Double, "Memory", nd => ViewOf<double>(((Memory<double>)nd).Span)),
            (NPTypeCode.Double, "ReadOnlyMemory", nd => ViewOf(((ReadOnlyMemory<double>)nd).Span)),
            (NPTypeCode.Decimal, "Span", nd => ViewOf<decimal>((Span<decimal>)nd)),
            (NPTypeCode.Decimal, "ReadOnlySpan", nd => ViewOf((ReadOnlySpan<decimal>)nd)),
            (NPTypeCode.Decimal, "Memory", nd => ViewOf<decimal>(((Memory<decimal>)nd).Span)),
            (NPTypeCode.Decimal, "ReadOnlyMemory", nd => ViewOf(((ReadOnlyMemory<decimal>)nd).Span)),
            (NPTypeCode.Complex, "Span", nd => ViewOf<Complex>((Span<Complex>)nd)),
            (NPTypeCode.Complex, "ReadOnlySpan", nd => ViewOf((ReadOnlySpan<Complex>)nd)),
            (NPTypeCode.Complex, "Memory", nd => ViewOf<Complex>(((Memory<Complex>)nd).Span)),
            (NPTypeCode.Complex, "ReadOnlyMemory", nd => ViewOf(((ReadOnlyMemory<Complex>)nd).Span)),
        };

        /// <summary>
        ///     The address of an array's first logical byte, read through the dtype-agnostic <c>nd.Unsafe.ReadOnlyBytes()</c>
        ///     (<c>Pointer&lt;T&gt;()</c> insists on the exact dtype).
        /// </summary>
        /// <param name="nd">A non-empty C-contiguous array.</param>
        /// <returns>The address.</returns>
        internal static nint BufferAddress(NDArray nd)
            => (nint)System.Runtime.CompilerServices.Unsafe.AsPointer(ref MemoryMarshal.GetReference(nd.Unsafe.ReadOnlyBytes()));
    }
}
