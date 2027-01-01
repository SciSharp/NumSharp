using System;
using System.Threading;
using NumSharp.Backends;

namespace NumSharp
{
    /// <summary>Configures temporary floating-point error modes. Construction leaves the current modes unchanged.</summary>
    /// <remarks>
    /// Enter a context once, then exit in the same flow, after any inner scopes have exited. A using statement can
    /// dispose an entered context. A decorated synchronous delegate may be invoked repeatedly and in parallel.
    /// </remarks>
    public sealed class NDErrState : IDisposable
    {
        private readonly string _all;
        private readonly string _divide;
        private readonly string _over;
        private readonly string _under;
        private readonly string _invalid;
        private readonly bool _replaceCallback;
        private readonly object _callback;
        private int _entryState;

        /// <summary>Creates a context that inherits the current error handler.</summary>
        public NDErrState(string all = null, string divide = null, string over = null, string under = null, string invalid = null)
            : this(false, null, all, divide, over, under, invalid) { }

        /// <summary>Creates a context with a callback, log writer or an explicit null handler.</summary>
        public NDErrState(object call, string all = null, string divide = null, string over = null, string under = null, string invalid = null)
            : this(true, call, all, divide, over, under, invalid) { }

        /// <summary>Creates a context with a callback for the <c>call</c> mode.</summary>
        public NDErrState(Action<string, int> call, string all = null, string divide = null, string over = null, string under = null, string invalid = null)
            : this(true, call, all, divide, over, under, invalid) { }

        private NDErrState(bool replaceCallback, object callback, string all, string divide, string over, string under, string invalid)
        {
            _replaceCallback = replaceCallback;
            _callback = callback;
            _all = all;
            _divide = divide;
            _over = over;
            _under = under;
            _invalid = invalid;
        }

        /// <summary>Activates this context once and returns NumPy's <c>None</c> as null.</summary>
        public object __enter__()
        {
            if (Interlocked.CompareExchange(ref _entryState, 1, 0) != 0)
                throw new TypeError("Cannot enter `np.errstate` twice.");
            try
            {
                Activate(this);
                Volatile.Write(ref _entryState, 2);
            }
            catch
            {
                Volatile.Write(ref _entryState, 0);
                throw;
            }
            return null;
        }

        /// <summary>Restores the previous settings. The exception arguments are accepted for protocol compatibility.</summary>
        public object __exit__(object exc_type = null, object exc_value = null, object traceback = null)
        {
            if (Volatile.Read(ref _entryState) != 2)
                throw new TypeError("expected an instance of Token, got None");
            if (!FloatingPointErrors.TryExit(this))
                throw new RuntimeError("The errstate token has already been used or is inactive in this execution context.");
            return null;
        }

        /// <summary>Restores an active context when leaving a C# using scope.</summary>
        public void Dispose() => FloatingPointErrors.TryExit(this);

        /// <summary>Wraps a synchronous function with these settings for the duration of each invocation.</summary>
        public Func<TResult> __call__<TResult>(Func<TResult> func)
        {
            ArgumentNullException.ThrowIfNull(func);
            return () =>
            {
                using IDisposable scope = Activate();
                return func();
            };
        }

        /// <summary>Wraps a synchronous function with these settings, forwarding its argument.</summary>
        public Func<T, TResult> __call__<T, TResult>(Func<T, TResult> func)
        {
            ArgumentNullException.ThrowIfNull(func);
            return arg =>
            {
                using IDisposable scope = Activate();
                return func(arg);
            };
        }

        /// <summary>Wraps a synchronous function with these settings, forwarding both arguments.</summary>
        public Func<T1, T2, TResult> __call__<T1, T2, TResult>(Func<T1, T2, TResult> func)
        {
            ArgumentNullException.ThrowIfNull(func);
            return (first, second) =>
            {
                using IDisposable scope = Activate();
                return func(first, second);
            };
        }

        /// <summary>Wraps a synchronous action with these settings for the duration of each invocation.</summary>
        public Action __call__(Action action)
        {
            ArgumentNullException.ThrowIfNull(action);
            return () =>
            {
                using IDisposable scope = Activate();
                action();
            };
        }

        private IDisposable Activate(NDErrState owner = null)
            => FloatingPointErrors.Push(_all, _divide, _over, _under, _invalid, _replaceCallback, _callback, owner);
    }
}
