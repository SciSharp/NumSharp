# Core visibility review

The December 2026 review follows the [November assembly map](README.md) and the graph API changes in `a2e5f120`.
It covers the 1,561 C# source files in `src/NumSharp.Core` at `5702ebff`. The two Release targets together contained
6,491 distinct source symbols declared `internal`. Partial declarations count once. A property setter with its own
access modifier counts separately. The November map measures effective access in a compiled assembly, so its counts
include public members of internal types and use a different denominator.

| Result | Symbols | Examples |
|---|---:|---|
| Public | 55 | Three helper classes, checked shape operations, typed constructors, descriptor queries, iterator limits and memory diagnostics |
| Private | 992 | Reduction and sorting helpers, kernel emitters, cache resets, scalar conversions, state and setters |
| File-local | 23 | Reduction rules, polynomial helpers and comparers used within a single source file |
| Internal | 5,421 | Shared implementation contracts, override families, generated code, typed diagnostic controls and members already enclosed by private types |

## Public API

* `OrderResolver`, `NPTypeHierarchy` and `NDSpacingMath` expose the same layout, dtype and spacing routines used by Core.
* `Shape` exposes checked offsets, broadcasting, axis normalization and dense layout queries. The raw constructor that accepts cached flags, size and hash stays internal. Use `GetHashCode()` for the cached hash.
* `NDArray<T>(DType, Shape, bool)` validates the descriptor before allocating. Typed iterator constructors retain the factory checks for type, order and write access. Chunk iteration still requires a unit-stride inner loop.
* `NDScalarType` exposes subclass and descriptor queries. `DTypeRegistry.NumericStorage` exposes its read-only collection. The mutable registry snapshot stays internal.
* `SeedSequence.GenerateState` and `GenerateState64` return independent managed arrays. `PrintOptions.Clone` returns an editable copy.
* `NDIterBufferManager` exposes the minimum and maximum beside the default. `np.setbufsize` continues to validate changes. Buffer-pool clients can read `OutstandingForeignBytes` alongside the existing counters.

## How access was checked

Roslyn resolved references across partial types on both .NET 8 and .NET 10. A second pass compiled the callers,
including test and interop assemblies, and checked benchmark references. For example, the fusion probe calls
`DefaultEngine.AreAllInputsStrictFContig` and the subclass weaver binds helpers outside the C# call graph.
Both need assembly access. A private type can also have members shared with its enclosing type.

[Consumer tests](../../../test/NumSharp.Tests/CorePublicSurfaceTests.cs) check public metadata and behavior.
The same tests run in an unsigned assembly without friend access. [Test probes](../../../test/NumSharp.Tests/Utilities/CoreTestAccess.cs)
reach private operations such as cache reset and current-scope lookup. Tests use the public hash and constructor
contracts directly where those are sufficient.

On both targets the assembly comparison preserved all 13,885 existing public and protected entries and added 79
including accessors and the methods of newly visible types. Comparing compiled method bodies after normalizing
file-local and compiler-generated names found one change. The newly public `NDFlatIterator` constructor rejects a
null view immediately, matching the surrounding constructors.
