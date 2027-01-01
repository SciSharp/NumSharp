using System;
using System.Collections.Generic;
using System.Text.Json;

namespace NumSharp.Tests.Fuzz
{
    public static partial class OpRegistry
    {
        private static string ApplyFloatingErrorProtocol(IReadOnlyDictionary<string, JsonElement> p)
        {
            using IDisposable restore = np.errstate(all: "ignore");
            string scenario = p["scenario"].GetString();
            string mode = p.TryGetValue("mode", out JsonElement value) ? value.GetString() : "raise";
            using NDErrState context = new NDErrState(divide: mode);
            switch (scenario)
            {
                case "enter":
                {
                    string before = FloatingErrorModes();
                    object entered = context.__enter__();
                    return before + "|" + (entered is null ? "None" : entered.ToString()) + "|" + FloatingErrorModes();
                }
                case "double_enter":
                    context.__enter__();
                    context.__enter__();
                    return FloatingErrorModes();
                case "reenter":
                    context.__enter__();
                    context.__exit__();
                    context.__enter__();
                    return FloatingErrorModes();
                case "invalid_enter":
                    context.__enter__();
                    return FloatingErrorModes();
                case "exit":
                {
                    context.__enter__();
                    np.seterr(all: "warn");
                    object exited = context.__exit__(typeof(TypeError), new TypeError("failure"), null);
                    return (exited is null ? "None" : exited.ToString()) + "|" + FloatingErrorModes();
                }
                case "exit_without_enter":
                    context.__exit__();
                    return FloatingErrorModes();
                case "double_exit":
                    context.__enter__();
                    context.__exit__();
                    try { context.__exit__(); }
                    catch (RuntimeError error) { return error.GetType().Name + "|" + FloatingErrorModes(); }
                    return FloatingErrorModes();
                case "call":
                {
                    Func<string, string, string> decorated = context.__call__((string first, string second) =>
                        first + second + ":" + FloatingErrorModes());
                    np.seterr(over: "warn");
                    string result = decorated("a", "b");
                    np.seterr(over: "call");
                    return result + "|" + decorated("c", "d") + "|" + FloatingErrorModes();
                }
                case "call_inside":
                {
                    Func<string> decorated = context.__call__(FloatingErrorModes);
                    context.__enter__();
                    return decorated() + "|" + FloatingErrorModes();
                }
                case "call_error":
                {
                    Action decorated = context.__call__(static () => throw new TypeError("failure"));
                    try { decorated(); }
                    catch (TypeError error) { return error.Message + "|" + FloatingErrorModes(); }
                    return FloatingErrorModes();
                }
                case "call_invalid":
                    return context.__call__(FloatingErrorModes)();
                default:
                    throw new NotSupportedException($"Unknown floating error context scenario {scenario}.");
            }
        }

        private static string FloatingErrorModes() => string.Join(",", np.geterr().Values);
    }
}
