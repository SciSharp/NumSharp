using System;
using System.Numerics;
using System.Reflection;
using System.Runtime.CompilerServices;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests;

/// <summary>Test probes for private operations that have no public equivalent.</summary>
internal static class CoreTestAccess
{
    // Read the calling thread's chain on every access, including after a foreign Dispose.
    public static NDScope CurrentScope => GetCurrent(null);

    [UnsafeAccessor(UnsafeAccessorKind.StaticMethod, Name = "get_Current")]
    private static extern NDScope GetCurrent(NDScope owner);

    [UnsafeAccessor(UnsafeAccessorKind.Method, Name = "SetState")]
    public static extern void SetState(MT19937 generator, uint[] key, int position);

    public static string FormatSize(BigInteger bytes) => SizeToString(null, bytes);

    [UnsafeAccessor(UnsafeAccessorKind.StaticMethod, Name = "SizeToString")]
    private static extern string SizeToString(ArrayMemoryError owner, BigInteger bytes);

    // Static classes cannot be the first parameter of an UnsafeAccessor.
    public static readonly Action ClearInnerLoop =
        typeof(GeneratedDelegates).GetMethod(nameof(ClearInnerLoop), BindingFlags.Static | BindingFlags.NonPublic)!
            .CreateDelegate<Action>();
}
