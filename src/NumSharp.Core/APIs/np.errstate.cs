using System;
using System.Collections.Generic;
using NumSharp.Backends;

namespace NumSharp
{
    public static partial class np
    {
        /// <summary>Gets the floating-point modes for divide by zero, overflow, underflow and invalid values.</summary>
        public static Dictionary<string, string> geterr() => FloatingPointErrors.GetModes();

        /// <summary>Sets floating-point error modes for the current execution context and returns the previous modes.</summary>
        /// <remarks>Each mode accepts <c>ignore</c>, <c>warn</c>, <c>raise</c>, <c>call</c>, <c>print</c> or <c>log</c>.
        /// A category-specific value takes precedence over <paramref name="all"/>. Configured modes apply to the
        /// supported real ufunc loops. Input and output dtype conversions do not report flags.</remarks>
        public static Dictionary<string, string> seterr(string all = null, string divide = null, string over = null,
            string under = null, string invalid = null)
            => FloatingPointErrors.SetModes(all, divide, over, under, invalid);

        /// <summary>Gets the delegate or writer used by the <c>call</c> and <c>log</c> modes.</summary>
        public static object geterrcall() => FloatingPointErrors.Callback;

        /// <summary>Sets a callback for the <c>call</c> mode and returns the previous handler.</summary>
        /// <remarks>The callback receives NumPy's error kind and the bitmask of all flags set by the operation.</remarks>
        public static object seterrcall(Action<string, int> func) => FloatingPointErrors.SetCallback(func);

        /// <summary>Sets a callback, a <see cref="System.IO.TextWriter"/> for the <c>log</c> mode, or null.</summary>
        public static object seterrcall(object func) => FloatingPointErrors.SetCallback(func);

        /// <summary>Applies error modes until the returned scope is disposed. Use a <c>using</c> statement.</summary>
        /// <remarks>Like <see cref="seterr"/>, this scope reports status from supported real ufunc loops.</remarks>
        public static IDisposable errstate(string all = null, string divide = null, string over = null,
            string under = null, string invalid = null)
            => FloatingPointErrors.Push(all, divide, over, under, invalid, replaceCallback: false, callback: null);

        /// <summary>Applies error modes and a <c>call</c> delegate until the returned scope is disposed.</summary>
        public static IDisposable errstate(Action<string, int> call, string all = null, string divide = null, string over = null,
            string under = null, string invalid = null)
            => FloatingPointErrors.Push(all, divide, over, under, invalid, replaceCallback: true, callback: call);

        /// <summary>Applies error modes and a callback or log writer until the returned scope is disposed.</summary>
        public static IDisposable errstate(object call, string all = null, string divide = null, string over = null,
            string under = null, string invalid = null)
            => FloatingPointErrors.Push(all, divide, over, under, invalid, replaceCallback: true, callback: call);
    }
}
