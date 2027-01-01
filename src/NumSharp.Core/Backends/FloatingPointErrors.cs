using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using NumSharp.Backends.Iteration;
using NumSharp.Utilities;

namespace NumSharp.Backends
{
    [Flags]
    internal enum FloatingPointStatus : byte
    {
        None = 0,
        Divide = 1,
        Overflow = 2,
        Underflow = 4,
        Invalid = 8,
        All = Divide | Overflow | Underflow | Invalid
    }

    internal static partial class FloatingPointErrors
    {
        internal enum Mode : byte { Ignore, Warn, Raise, Call, Print, Log }

        private static readonly State Default = new State(Mode.Warn, Mode.Warn, Mode.Ignore, Mode.Warn, null);
        private static readonly NDContextVar<State> Current = new NDContextVar<State>();
        internal static State Active => Current.TryGet(out State state) ? state : null;
        private static State Effective => Active ?? Default;
        internal static object Callback => Effective.Callback;

        [ThreadStatic] private static string _scalarOperation;

        // NumPy's numerical scalar slots label errors differently from the array ufunc.
        // Only a synchronous scalar call with an active policy installs this label.
        internal readonly struct ScalarOperationLabel : IDisposable
        {
            private readonly string _previous;
            private readonly bool _installed;

            internal ScalarOperationLabel(bool scalar, string operation)
            {
                _installed = scalar && Active is { Needed: not FloatingPointStatus.None };
                _previous = _scalarOperation;
                if (_installed)
                    _scalarOperation = operation;
            }

            public void Dispose()
            {
                if (_installed)
                    _scalarOperation = _previous;
            }
        }

        internal sealed class State
        {
            internal readonly Mode Divide;
            internal readonly Mode Overflow;
            internal readonly Mode Underflow;
            internal readonly Mode Invalid;
            internal readonly object Callback;
            internal readonly FloatingPointStatus Needed;
            internal readonly Scope Scope;

            internal State(Mode divide, Mode over, Mode under, Mode invalid, object callback, Scope scope = null)
            {
                Divide = divide;
                Overflow = over;
                Underflow = under;
                Invalid = invalid;
                Callback = callback;
                Scope = scope;
                // A call handler receives the complete status word, even for ignored categories.
                if (divide == Mode.Call || over == Mode.Call || under == Mode.Call || invalid == Mode.Call)
                    Needed = FloatingPointStatus.All;
                else
                    Needed = (divide == Mode.Ignore ? FloatingPointStatus.None : FloatingPointStatus.Divide)
                        | (over == Mode.Ignore ? FloatingPointStatus.None : FloatingPointStatus.Overflow)
                        | (under == Mode.Ignore ? FloatingPointStatus.None : FloatingPointStatus.Underflow)
                        | (invalid == Mode.Ignore ? FloatingPointStatus.None : FloatingPointStatus.Invalid);
            }

            internal void Report(string ufunc, FloatingPointStatus status)
            {
                if (_scalarOperation != ufunc)
                {
                    ReportCore(ufunc, status);
                    return;
                }
                string previous = _scalarOperation;
                _scalarOperation = null;
                try
                {
                    ReportCore("scalar " + ufunc, status);
                }
                finally
                {
                    _scalarOperation = previous;
                }
            }

            private void ReportCore(string ufunc, FloatingPointStatus status)
            {
                if ((status & FloatingPointStatus.Divide) != 0)
                    ReportOne(Divide, "divide by zero", ufunc, status);
                if ((status & FloatingPointStatus.Overflow) != 0)
                    ReportOne(Overflow, "overflow", ufunc, status);
                if ((status & FloatingPointStatus.Underflow) != 0)
                    ReportOne(Underflow, "underflow", ufunc, status);
                if ((status & FloatingPointStatus.Invalid) != 0)
                    ReportOne(Invalid, "invalid value", ufunc, status);
            }

            private void ReportOne(Mode mode, string kind, string ufunc, FloatingPointStatus status)
            {
                if (mode == Mode.Ignore)
                    return;
                string message = $"{kind} encountered in {ufunc}";
                switch (mode)
                {
                    case Mode.Warn: Trace.TraceWarning(message); break;
                    case Mode.Raise: throw new FloatingPointError(message);
                    case Mode.Print: Console.Error.WriteLine("Warning: " + message); break;
                    case Mode.Call:
                        if (Callback is null)
                            throw new NameError($"python callback specified for {kind} (in  {ufunc}) but no function found.");
                        if (Callback is not Action<string, int> callback)
                            throw new TypeError("the floating-point error handler must be callable in 'call' mode");
                        callback(kind, (int)status);
                        break;
                    case Mode.Log:
                        if (Callback is null)
                            throw new NameError($"log specified for {kind} (in {ufunc}) but no object with write method found.");
                        if (Callback is not TextWriter writer)
                            throw new AttributeError("the floating-point error handler has no write method");
                        writer.Write($"Warning: {message}\n");
                        break;
                }
            }
        }

        internal static Dictionary<string, string> GetModes() => GetModes(Effective);

        private static Dictionary<string, string> GetModes(State state) => new Dictionary<string, string>(4)
        {
            ["divide"] = ModeName(state.Divide),
            ["over"] = ModeName(state.Overflow),
            ["under"] = ModeName(state.Underflow),
            ["invalid"] = ModeName(state.Invalid)
        };

        internal static Dictionary<string, string> SetModes(string all, string divide, string over, string under, string invalid)
        {
            State previous = Effective;
            Current.Set(WithModes(previous, all, divide, over, under, invalid, previous.Callback, previous.Scope));
            return GetModes(previous);
        }

        internal static object SetCallback(object callback)
        {
            ValidateCallback(callback);
            State previous = Effective;
            Current.Set(new State(previous.Divide, previous.Overflow, previous.Underflow, previous.Invalid, callback, previous.Scope));
            return previous.Callback;
        }

        internal static NDArray ReportResult(State state, string name, FloatingPointStatus status, NDArray result, NDArray output)
        {
            try
            {
                state.Report(name, status);
                return result;
            }
            catch
            {
                if (!ReferenceEquals(result, output))
                    result.Dispose();
                throw;
            }
        }

        internal static IDisposable IgnoreDomainErrors(bool all = false)
        {
            State state = Active;
            if (state is null)
                return null;
            Scope scope = new Scope(state, null);
            Current.Set(new State(Mode.Ignore, all ? Mode.Ignore : state.Overflow,
                all ? Mode.Ignore : state.Underflow, Mode.Ignore, state.Callback, scope));
            return scope;
        }

        internal static IDisposable Push(string all, string divide, string over, string under, string invalid,
            bool replaceCallback, object callback, NDErrState owner = null)
        {
            if (replaceCallback)
                ValidateCallback(callback);
            State previous = Active;
            State state = previous ?? Default;
            Scope scope = new Scope(previous, owner);
            Current.Set(WithModes(state, all, divide, over, under, invalid, replaceCallback ? callback : state.Callback, scope));
            return scope;
        }

        internal static bool TryExit(NDErrState owner)
        {
            Scope scope = Active?.Scope;
            return scope is not null && ReferenceEquals(scope.Owner, owner) && scope.TryDispose();
        }

        private static State WithModes(State previous, string all, string divide, string over, string under, string invalid,
            object callback, Scope scope)
        {
            Mode? common = ParseMode(all);
            return new State(ParseMode(divide) ?? common ?? previous.Divide, ParseMode(over) ?? common ?? previous.Overflow,
                ParseMode(under) ?? common ?? previous.Underflow, ParseMode(invalid) ?? common ?? previous.Invalid, callback, scope);
        }

        private static void ValidateCallback(object callback)
        {
            if (callback is not (null or Action<string, int> or TextWriter))
                throw new TypeError("python object must be callable or have a callable write method");
        }

        private static Mode? ParseMode(string name) => name switch
        {
            null => null,
            "ignore" => Mode.Ignore,
            "warn" => Mode.Warn,
            "raise" => Mode.Raise,
            "call" => Mode.Call,
            "print" => Mode.Print,
            "log" => Mode.Log,
            _ => throw new ValueError($"invalid error mode '{name}'")
        };

        private static string ModeName(Mode mode) => mode switch
        {
            Mode.Ignore => "ignore",
            Mode.Warn => "warn",
            Mode.Raise => "raise",
            Mode.Call => "call",
            Mode.Print => "print",
            Mode.Log => "log",
            _ => throw new ArgumentOutOfRangeException(nameof(mode))
        };

        internal sealed class Scope : IDisposable
        {
            private readonly State _previous;
            private readonly long _bufferSize = NDIterBufferManager.CurrentBufferSize;
            internal readonly NDErrState Owner;

            internal Scope(State previous, NDErrState owner)
            {
                _previous = previous;
                Owner = owner;
            }

            // A captured ExecutionContext has its own copy of Current. Restoring it there cannot consume
            // the parent's scope, even though both flows hold a reference to the same scope object.
            internal bool TryDispose()
            {
                if (!ReferenceEquals(Active?.Scope, this))
                    return false;
                if (_previous is null)
                    Current.Reset();
                else
                    Current.Set(_previous);
                if (NDIterBufferManager.CurrentBufferSize != _bufferSize)
                    NDIterBufferManager.CurrentBufferSize = _bufferSize;
                return true;
            }

            public void Dispose() => TryDispose();
        }
    }
}
