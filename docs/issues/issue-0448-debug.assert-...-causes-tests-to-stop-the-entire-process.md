# #448: Debug.Assert(...) causes tests to stop the entire process

- **URL:** https://github.com/SciSharp/NumSharp/issues/448
- **State:** OPEN
- **Author:** @Nucs
- **Created:** 2021-04-23T12:03:33Z
- **Updated:** 2026-09-07T20:53:22Z
- **Labels:** bug, infrastructure
- **Assignees:** @Nucs

## Description



## Comments

### [Comment 1](https://github.com/SciSharp/NumSharp/issues/448#issuecomment-1446969549) by @bojake (2023-02-27T19:47:40Z)

The problem with this test is that the values array is not being broadcast/broadened properly. The assert expects the values array to match the size of the indices array. In this test case, though, the selector ("np < 3") is choosing 2 elements out of the 6 and the result is applying "-2" (which is another bug, btw). Changing the result value to "-2.0" gets past another bug but then you see where the actual bug in the SetIndiceND method resides. Before SetIndicesND can be called the "values" must be made to match the expected buffer size through implicit broadening.

If you give "-2" as the value then the framework thinks you are setting the "size" of the NDArray for values instead of setting an actual value array of INTs. Oops.

### [Comment 2](https://github.com/SciSharp/NumSharp/issues/448#issuecomment-3898150086) by @Nucs (2026-02-13T16:37:54Z)

**Related NEPs:** See #555 for [NEP32 NEP34] API Cleanup - includes dead code audit and behavior fixes that address assertion issues.

### [Comment 3](https://github.com/SciSharp/NumSharp/issues/448#issuecomment-5575540634) by @Nucs (2026-09-07T20:53:22Z)

Reproduced on .NET 10 - this is still live, so leaving it open. A failing `Debug.Assert` `Environment.FailFast`s the whole process, so in a test run it takes down the entire host, not just the asserting test:

```csharp
Console.WriteLine("before");
Debug.Assert(false, "boom");   // -> "Process terminated." ; the line below never runs
Console.WriteLine("after");
```

Root cause, and why the easy fix does not apply:
- `Debug.Assert` routes to the default `DebugProvider`, whose `Fail` calls `Environment.FailFast`.
- The clean fix - install a `DebugProvider` whose `Fail` throws, via `Debug.SetProvider` - is blocked at compile time: `System.Diagnostics.DebugProvider` / `Debug.SetProvider` are runtime-public but **not in the compile-time reference contract** (`CS0246`), so they cannot be referenced from source. Replacing `Trace.Listeners` does not help either - .NET Core's `Debug.Assert` goes through the provider, not the trace listeners.
- **CI is unaffected**: it runs the suite in Release, where `Debug.Assert` (`[Conditional("DEBUG")]`) is compiled out entirely. The impact is local Debug test runs.

Candidate fixes for whoever picks this up: (a) a `Reflection.Emit` throwing `DebugProvider` subclass installed in the test assembly's `[ModuleInitializer]`, or (b) replace Core's ~111 `Debug.Assert` invariants with a throwing guard helper that stays active in Release. Keeping open for one of those.
