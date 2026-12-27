---
paths:
  - "src/NumSharp.Core/Backends/Kernels/**"
---

# IL kernel generators

Kernels are emitted at run time through `System.Reflection.Emit.DynamicMethod`, by two classes split by who drives the
loop.

## `DirectILKernelGenerator`: whole-array kernels

`src/NumSharp.Core/Backends/Kernels/Direct/DirectILKernelGenerator.*.cs`, one partial per kernel family (binary,
mixed-type, shift, unary, comparison, flat and axis reductions, scans, masking, casts and copies, selection, matmul,
clip, the polynomial families, …). One call processes the whole array: the kernel walks dimensions and strides itself,
and an iterator, if any, only sets it up. A typical signature:

```csharp
delegate void DirectKernel(void* input, void* output, long* strides, long* shape, int ndim, long iterSize);
```

Execution paths:
1. SimdFull: both operands contiguous, a SIMD-capable dtype → a vector loop plus a scalar tail.
2. ScalarFull: both contiguous, a non-SIMD dtype (Decimal) → a scalar loop.
3. General: strided or broadcast → coordinate-based iteration.

`GenerateDenseIntegerKernel` emits the same-dtype loop for contiguous pairs and either scalar position. It snapshots
the scalar once and handles the tail with the scalar emitter. `DenseIntegerPlan.InputBits` counts the input bits in
a complete arithmetic group. The group can differ from the runtime's preferred vector width.
- On .NET 8 x86 without AVX-512DQ.VL, the 64-bit product uses packed partial products on SSE2 or AVX2. A factor of
  two selects addition before entering the loop. The shared operator cache also serves reversed and fused kernels.
- For 32-bit floor division and remainder, AVX-512F widens eight inputs to doubles directly. AVX2 with FMA processes
  two groups of four. Int32 converts directly. UInt32 unpacks into biased doubles and shuffles out their low words
  after division. Both keep the wider arithmetic when the runtime prefers narrower vectors. The four-input fallback
  uses AVX or two SSE2 pairs. Without SSE4.1, signed division corrects truncation using the remainder.
  Arm64 and disabled intrinsics keep scalar division. See `DenseIntegerKernelTests` for overflow, zeros and bounds.

## `ILKernelGenerator`: NDIter-driven per-chunk kernels

`src/NumSharp.Core/Backends/Kernels/ILKernelGenerator*.cs` (the folder root, not `Direct/`): `np.where`, the flat and
pairwise reductions (float16 runs included), scans and the polynomial evaluation kernels. A kernel processes one
inner-loop chunk per call while `NDIterRef` drives the loop and advances the pointers between calls (NumPy's
`PyUFuncGenericFunction` model), through `NDIterRef.Execute(kernelKey)` / `ForEach`:

```csharp
unsafe delegate void NDInnerLoopFunc(
    void** dataptrs,   // [nop] current operand pointers
    long*  strides,    // [nop] per-operand byte stride of the inner loop
    long   count,      // elements in this chunk
    void*  auxdata);   // op-specific extras (e.g. an axis index)
```

## Shared infrastructure (`Backends/Kernels/`)

- A C# LOOP OVER DATA CARRIES `[MethodImpl(MethodImplOptions.AggressiveOptimization)]`. Without it .NET compiles it unoptimized first and
  replaces it only after 30 calls and 100 ms without new compilations, so a short program sees a loop that is three to ten times slower
  (`np.max(x, 0)` 1.9 ms and not 0.2, `np.fft.rfft` 1.7 and not 0.6). Not for a method that is to be inlined (the attribute forbids it),
  and not for drivers and emitters: their first call would only take longer. To find what is missing, run a workload with
  `DOTNET_TC_CallCounting=0 DOTNET_TC_OnStackReplacement=0` (nothing is ever optimized later) under a sampling profiler and compare
  with the list that `DOTNET_JitDisasmSummary=1` gives. Emitted kernels are always optimized.
- WHAT THE ATTRIBUTE COSTS once a program is warm: such a method never gets a profile. So the JIT inlines its helpers only when they carry
  `AggressiveInlining`, and it lays the code out as it is written. For a method that is called once a row this shows (maxima over 3,000 rows
  of 33 integers took 1.7 times as long): a vector that goes into a call or comes out of one goes through memory, and an accumulator that
  receives it stays there for the whole loop. Give the helpers `AggressiveInlining`, and take a rare path out of the hot loop (`SkipPairs` in
  `Default.Reduction.ArgAxis.Fast.cs`). A loop with a virtual call or small helpers per element is worse off with the attribute at the start,
  too: take the elements in blocks first. Compare with and without it: several rounds, and pauses of more than 100 ms before the clock runs.
- `VectorMethodCache.cs`, `ScalarMethodCache.cs`: reflection caches (Vector128/256/512, Math/MathF). Where an operator of a vector is slow or
  missing the cache binds something else with the same bits, for every kernel at once: products of bytes (`ByteMultiply.Low`) and, before
  .NET 9, of 64-bit integers (`Int64Multiply.Low`), which the JIT computes lane by lane there; rounding on .NET 8 (`Avx.RoundToNearestInteger`,
  the library has none for vectors); the float32 functions with a shorter way for vectors of ordinary values (`ExpWide`, `LogPositive`,
  `SinWide`: `CachedMethods.SingleVector`). Gate: `Backends/Kernels/VectorGapTests.cs`. So a new vector function goes in there, and look at both
  runtimes: a 7-fold loss on .NET 8 shows in no test.
- `KernelOp.cs`: the `BinaryOp`, `UnaryOp`, `ReductionOp`, `ComparisonOp` and `ExecutionPath` enums.
- `BinaryKernel.cs`, `CopyKernel.cs`, `ReductionKernel.cs`, `ScalarKernel.cs`: kernel key structs and delegate types.
- `StrideDetector.cs`: layout classification (Contiguous / Strided / Broadcast).
- `SimdMatMul.*.cs`: the managed float32 and float64 products. `SimdMatMul.Panels.cs` computes nearly all of them: panels of two registers
  of columns, tiles of six or eight rows whose sums stay in registers over the depth, one emitted kernel for each register width, number of
  registers and rows (`Direct/DirectILKernelGenerator.MatMul.Panel.cs`), and a copy of an operand only where that pays.
  - The bits: an element adds its products one after the other in increasing depth, so blocks and register widths change none. Whether a
    product is rounded before it is added does, and there the panels follow the older routes of the class column by column (`fusedCols`):
    whole groups of 256 bits are fused, the columns left over are rounded, and so is every column of a small product whose right operand
    has no adjacent rows (float32: all three lengths up to 128; float64: fewer than 4,096 multiplications).
  - The older routes stay for small products with adjacent rows, which they start sooner (`PanelsServe`), and for results that are not
    finite, where the order of an instruction's operands decides which NaN survives.
  - Gate: `LinearAlgebra/ManagedProductPanelTests.cs` compares with the older routes at both register widths; run it with
    `DOTNET_EnableAVX512F=0` too, where tiles have six rows. A copy of the LEFT operand in C order never paid, also not for (960, 960).

## Coverage

| Category | Operations |
|----------|------------|
| Binary | Add, Sub, Mul, Div, Power, FloorDivide, BitwiseAnd/Or/Xor |
| Shift | LeftShift, RightShift (SIMD against a scalar, a scalar loop against an array) |
| Unary | Negate, Abs, Sign, Sqrt, Cbrt, Square, Reciprocal, Floor, Ceil, Truncate, trig, Exp, Log, BitwiseNot |
| Reduction | Sum, Prod, Min, Max, Mean, ArgMax, ArgMin, All, Any (flat and per axis) |
| Scan | CumSum, CumProd (elementwise SIMD, axis support) |
| Comparison | Equal, NotEqual, Less, Greater, LessEqual, GreaterEqual |
| Clip / Modf | Clip, Modf (SIMD helpers) |
| Cast (SIMD, contiguous and strided) | see below |

Casts:
- float→int32 (cvtt); float/complex128→uint32 and →uint64 (an AVX2 mod-2³² reduce and hi/lo split, NumPy's modular
  wrap); float→{int8, uint8, int16, uint16, char} (cvtt + narrow); int→a narrower int (narrow); int→float
  (`.Cast.IntToFloat`: {int8, uint8, int16, uint16, char, int32, uint32} → {float32, float64}; int64/uint64 → float64 by
  the exponent-bias splice, one round-to-nearest-even rounding).
- float16 through Giesen's bit tricks: f16→f32 keeps NaN payloads, f16→f64 keeps a signalling NaN signalling, X→f16
  keeps sNaN; int64/uint64→f16 clamps |v| ≥ 65520 to a ±70000 sentinel, packs the low 32 bits, converts, then narrows.
- Boolean→float16 in `.Cast.FromBool` normalizes every nonzero storage byte to one before widening. A runtime-width
  `Vector<ushort>` multiply by `0x3c00` produces the two possible binary16 encodings. The strided driver shares the
  vector body and scalar conversion. `Casting/BooleanToHalfCastTests.cs` checks raw bytes and buffer boundaries.
- complex128→{int, bool} through a real-part deinterleave; *→bool is `!= 0`, float16 truthiness is
  `(bits & 0x7fff) != 0` (±0 → False, NaN/inf → True).
- Strided rows gather (4- and 8-byte elements) or stage gather → buffer → convert. 1- and 2-byte strided and reversed
  views use SIMD lane shuffles (`.Cast.SubwordCopy`, `.Cast.SubwordNarrow`, `.Cast.SubwordWiden`, and float16→bool in
  `.Cast.ToBool`); 4- and 8-byte same-type strided copies are `.Cast.WordCopy` (reverse, deinterleave, gather).
- NaN, ±inf and out-of-range float→unsigned inputs are a C-undefined conversion: NumSharp reproduces the MSVC NumPy
  answer (glibc/gcc's differs, and so do one build's vectorized and scalar loops), so those cells are regression pins,
  not portable parity (`test/NumSharp.Tests.Oracle/Fuzz/README.md` → "Host-dependent values").

## Rules

- The direct binary route writes its result in C-coordinate order over the coalesced dims (`ExecuteKernelCoalesced`
  passes no result strides), so an F-allocated result is correct there only when every dim coalesces into one run.
  `HasNonScalarBroadcastOperand` keeps that route from allocating F for a broadcast set, and the small-broadcast
  shortcut sends all-F sets to `NDIter`, which allocates F. A broadcast all-F set on that route (float16 add, subtract,
  multiply, divide) is walked with its axes reversed: C order over the reversed dims is the F memory order. Gates: the
  binary tiers' `pp_fbcast_*` layouts, `Backends/Kernels/FOrderBroadcastBinaryTests.cs`.
- A strided copy or cast never reads outside its view. The two-load deinterleave of the 1- and 2-byte strided kernels
  (`a[::2]`) starts its second load one element early and shifts the wanted half down instead of masking, so the load
  ends on the group's last element; the 4- and 8-byte kernels bound their loop. Gate:
  `Backends/Kernels/StridedCastFenceTests.cs` (every source a view over `FencedMemory`, all 15 × 15 dtype pairs, 1-D and
  2-D layouts, lengths around each kernel's vector group, and `np.zeros(new Shape(40 * 4096), NPTypeCode.Byte)["1::2"].copy()`).
- A kernel with branches tests an INTEGER against a number the JIT does not know: `WhereNode.EmitTruth` for its truth, `EmitHiddenInteger` for
  a compiled-in literal. The JIT of .NET 7 to 11 (not of .NET 6) takes a bitwise complement in front of `!= 0` for a logical one
  ([dotnet/runtime#133557](https://github.com/dotnet/runtime/issues/133557), fixed in .NET 12 only, no backport on 2026-12-24): in
  `where(~sign(p), where(p, p, 1), 0)` it concludes from the first condition, which always holds, that `p > 0` does not, and drops the
  tests of `p` inside. In C#: `int positive = p > 0 ? 1 : 0; return ~positive != 0 ? p != 0 ? p : 1 : 0;` is 1 for 45. Hiding the
  complement instead does not work: it is also `x ^ -1`, a user's own function that is inlined, and since .NET 11 `-x - 1`. Gate:
  `NDEvaluateRouteTests.ComplementsOfComparisons_DecideBranches`; a kernel with branches needs random trees in the hundred thousands
  besides, for one in 200,000 had it.
- Run the suite on the newest .NET as well, though NumSharp targets 8 and 10: its applications run there, on the net10.0 build
  (`DOTNET_ROLL_FORWARD=LatestMajor dotnet test --no-build -f net10.0`). .NET 11's JIT makes `-x` of `x * -1`, exchanges operands that
  .NET 10's left alone, its `(decimal)` of a double is exact, and `Complex`'s `*` and `/` answer NaN parts with infinities
  (`float-math.md`).
- Emit a per-element copy as a typed `Ldind`/`Stind` move for the dtype width, not `cpblk` of a runtime-tiny size
  (a memcpy call where a `mov` belongs is about 2× slower).
- No call of a base-library method from a loop with 256-bit instructions, for .NET 8 to 10's sake: they precompile the library in the
  old SSE encoding, and the JIT clears the registers' upper halves before native code only (`Math.Exp`; on .NET 8 not even there,
  85 ns a call), so the processor changes its state twice per call. It lasts until the runtime has promoted the method, 100 to 400 ms
  into its use, or for good with `DOTNET_TieredCompilation=0`: `Unsafe.CopyBlock` of 256 bytes takes 110 ns instead of 4 (.NET 9 and
  10), `Complex.Pow` 1,000 instead of 55 (.NET 8 to 10). .NET 11 precompiles for AVX2, except on macOS, and has no such cost. Copy
  small blocks with vectors, and time a kernel that calls such a method after a pause.
- Every CPU path gives the same bits: a vector route and its fallback (a narrower width, no FMA, `VectorBits == 0`) agree with the
  one reference corpus. So a gate that answers "SIMD" must be able to emit at the process's width (`CanUseUnarySimd` and the shift
  route check `VectorBits`, the pairwise kernel emits its scalar loop at width 0), and a scalar fallback keeps the fused rounding
  (`Math.FusedMultiplyAdd`) and the NaN of the vector route (`NDComplexMath.Square` without FMA). Which of two NaNs a commutative
  operation keeps is RyuJIT's operand order, and that differs between VEX and legacy SSE encodings: choose it explicitly. Gate: the
  oracle's CPU profiles (`oracle.md`), which replay the corpus at every x86-64 level and without SIMD.

## float16

`DirectILKernelGenerator.Comparison.Half.cs` also supplies `CloseScan` and `EqualityScan`.
For two binary16 operands, cast each tolerance to Half first. If `atol` becomes zero and `rtol ≤ 2^-12`,
the rounded relative tolerance cannot reach a distinct half. Use IEEE equality with the requested
paired-NaN rule. The next larger half already accepts a neighbor at `b = 2^-13`. For other tolerances,
round each of the product, sum and difference separately. A float32-only predicate changes answers.
The proof and controls are in [default-engine-performance.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/default-engine-performance.md) under Float16 close comparisons.

The BCL has no vector float16 arithmetic and no F16C (`Vector<Half>` throws). Three techniques, chosen by whether the
operation needs real float math, all bit-exact with NumPy:
- Bit-level operations on raw words. Dense sign and real angle use the selected SIMD width. The AVX2 paths cover
  negative / absolute, min / max / ptp / nanmin / nanmax (flat and per axis,
  every layout: NumPy's sequential HALF loops, the first NaN and the first ±0 in NumPy's visiting order),
  maximum / minimum / fmax / fmin, the six comparisons, clip, and floor / ceil / trunc / rint. They compare through the
  sign-magnitude order map `key = bits ^ (0x8000 | asr(bits, 15))`, whose NaN keys lie outside the finite band.
- SIMD widen-compute-narrow for add / subtract / multiply / divide: Giesen f16→f32, one float32 vector operation, a
  round-to-nearest-even narrow, on every layout (row and column broadcasts, strided and reversed views gathered in
  256-element blocks, broadcast F sets walked in F order, `out=`).
- Scalar widen-unary for 16 transcendentals (`EmitUnaryHalfViaFloat`: `(Half)MathF.X((float)h)`, NumPy's npy_half
  model).

For fresh, unmasked dense results, `HalfUnaryLookup.For` selects float16 → float16 tables
independently of the other dtypes handled by `DenseUnaryLookup.For`. The float16 set includes
the exponential and logarithm families, trig, hyperbolic and their inverses, angles, square,
square root and cube root. The aliases use their underlying operation's table. Absolute value
clears the sign bit (four AVX2 vectors at a time), and real float16 conjugation copies the bytes.
Strided views, supplied outputs and masks keep their ordinary routes.

For float16, `HalfUnaryLookup` runs the direct IL kernel in place on all 65,536 input encodings once,
then indexes the 128 KiB result by all 16 bits, including the zero sign and NaN payload. AVX2
reads two indices per 32-bit lane. It gathers the even result in the low word, the odd result
in the high word from a base shifted back one entry, and blends them in input order. Keep a
padding word at each end for indices 0x0000 and 0xffff. Other CPUs and tails use scalar loads. A first
call of 262,144 elements builds the table. Repeated calls of 512 elements or more count up to
65,536 elements apiece toward a cumulative 131,072 threshold per operation. A positive
`NS_HALF_LOOKUP_MIN` sets a single construction threshold instead. Once built, every dense
float16 length can reuse the table. The table is published once through `Lazy<T>`.
See `HalfArgMathTests`, `UnaryTableTests` and `UnaryTableOracleTests`.

For `exp`, `sin`, `cos`, `log`, `exp2`, `cosh`, `sinh`, `log10`, `tan` and `arctan`, promoting
integer loops use `DenseUnaryLookup` from 512 elements. Boolean and byte inputs share a float16
table per operation. Int16 and UInt16 (also Char) use the compact float32 table on [−128, 127]
until an input of at least 262,144 elements builds the full signed or unsigned table. Test this
threshold against the original length. Preserve the promoting scalar loop even when the float32
array kernel uses SIMD. Int32 through UInt64 build float64 tables on [−1024, 1023] from 4,096
inputs. These ten tables use the same scalar Math calls as the generated double kernel and
defer generating IL for the wide integer input until a miss. Outside the interval `exp` already
rounds to zero or infinity. The others resume the ordinary loop at the first miss.
See `IntegerUnaryLookupTests` and [the cross-host measurements](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/cross-host-kernels.md).

For `arctan2` the ordinary binary loop resolves the dtype. Equal integer dtypes, two dense inputs,
a fresh result in their natural promotion tier and at least 512 elements permit `IntegerAtan2`.
It checks both coordinates in their original width before indexing a 16 by 16 table. A miss
resumes the dense mixed kernel at that element. A signed inner stride uses the chunk loop.
See `StridedFloatTierTests`.

For dense `arctan2(double, double) -> double`, `GenerateSimdFullKernel` selects `DoubleAtan2`
on win-x64 and linux-x64 with AVX2 and FMA. The vector path requires at least 128 values
and output disjoint from both inputs. It stores a tentative block and rereads the original
pairs on uncertain lanes. A block with more than 24 uncertain results out of 32 switches
to exact axis handling followed by scalar `Math.Atan2`. Preserve the overlap test, signed
zeros and NaN fallback. See `DenseAtan2Tests` and the [two-host study](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/dense-atan2.md).

For the eight unary operations above other than `cos` and `log`, Single, Double, Decimal and
Complex use a 4,096 element minimum. They compare equal raw runs of at least 16 values, use the ordinary
kernel once per run, then resume the ordinary loop on an irregular suffix. The bit comparison keeps
both zero signs and every NaN payload distinct. See `DenseArgMathTests` and `DenseArgMathOracleTests`.

`arcsin`, `arccos` and `expm1` also use this dispatcher. The warm minimum is 512. The float32
table covers [−128, 127] because the promoting loop gives constant results outside that interval
on each side. The float64 table builds from 4,096 elements. Clamp wide indices in their original
signed or unsigned type before the AVX2 gather. Repeated-value detection also covers Decimal and
complex `sign`. Keep the scalar, strided, `out=` and `where=` fallbacks.

`arcsinh`, `arccosh`, `arctanh` (including `asinh`, `acosh`, `atanh`), `tanh`, `log1p` and `log2`
also use `DenseUnaryLookup` starting at 512 elements. Half inputs retain `HalfUnaryLookup`.
For integer `tanh` and `arctanh`, both tails are constant on each side of the compact range.
Only those two new kernels can clamp. For those kernels AVX2 clamps eight Int16 lanes
before gathering. Branching on the two tails slowed full-range signed data. The scalar
tail complements negative values so both signs share a single upper bound of 127.
The other four try the compact float32 table on
Int16, UInt16 and Char. Unsigned inputs must fit [0, 127]. A miss resumes the ordinary loop
at the first out-of-range word, or uses the complete 65,536-entry table if warm or at least
262,144 elements long. Wide integers use [−1024, 1023] with a 4,096-element cold threshold.
Identical raw runs on float32, float64, Decimal and complex128 reuse the original kernel.
Irregular dense float64 `tanh` has an AVX2/FMA loop. See `SixMathTests`, `SixMathOracleTests`
and [the six-function report](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/six-math.md).

`DirectILKernelGenerator.VectorLane` describes a register at the selected width. The generated unary loop
advances in input elements. A widening real `angle` stores the lower and upper output registers in that
order. The scalar loop and tail handle the same raw signed lanes. Negative zero maps to pi, and signaling
NaNs become quiet while retaining sign and payload. The complex path calls `Math.Atan2` on interleaved lanes.
`DirectILKernelGenerator.Unary.SignAngle` also emits integer and floating-point `sign`. Both zero signs return
positive zero and NaN bits pass through. Half uses raw words in the dense loop. Ordinary integer and float
lanes also use reversed, iterator and fused vector bodies. SSE2 uses shifts for 64-bit integer sign.
For stepped integer sign, skip scratch tiles. Use NDIter's hardware gather when available, otherwise
assemble 32- and 64-bit lanes from strided loads. See `SignAngleKernelTests`.
Scale degrees in the resolved result dtype. See `FiveMathTests`, `FiveMathOracleTests` and
[the five-operation report](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/five-math.md).

`np.power` on float16 is NumPy's HALF_power: an exact widen (a signalling NaN stays signalling), the CRT `powf`,
`npy_float_to_half`, and no scalar-exponent fast path (`HalfPower` runs a vector widen and narrow around one `MathF.Pow`
loop per 256-element block).

Traps: portable `Vector256<ushort>` operations do not lower to AVX2 (30× slower); RyuJIT swaps the operands of
commutative intrinsics, so NaN priority needs an explicit blend (for scalars `Sse2.AddScalar(first, second)`, whose upper half
comes from its first operand and which is therefore not commutative, costs nothing); AVX2 has no 16-bit variable shifts.

## NaN operand order of float add and multiply (a win-amd64 pin)

When both operands of a float32/float64 add or multiply are NaN, the result is one operand's NaN, and the compiled loop
decides which (x86 `addpd`/`mulpd` return their first source operand quieted; the operations are commutative, so the
compiler picks the order). numpy 2.5.4 win-amd64 (MSVC 19.44, as 2.4.2):
- add and multiply keep the SECOND operand's NaN on contiguous, strided, reversed, `out=`, `where=` and transposed
  operands, buffered 2-D broadcasts, and 0-d × 0-d;
- except the AVX2 scalar-broadcast SIMD loop (one input of stride 0, the other input and the out contiguous, longer
  than 2 vectors): its blocks of 2 vectors (8 float64 / 16 float32 lanes) keep the BROADCAST operand's NaN and its
  scalar tail the ARRAY operand's. The split restarts per inner-loop call: per `where=` run, and per `np.getbufsize()`
  chunk when an operand is cast (a cast 0-d or ≤ bufsize 1-D input is copied whole: one call);
- subtract and divide keep the FIRST operand's NaN; float16 the second everywhere; scalar math (`np.float64`) the first;
- reductions and scans run their own compiled orders. `sum` is pairwise: MSVC's loops keep the running sum's NaN beside an
  element and the second operand's between two sums, and NumSharp's folds follow (`ILKernelGenerator.AddElement` /
  `AddPartialSums`, `reductions.md`); `cumsum`/`cumprod` keep the NEW
  element’s NaN at each step. NumSharp's float16 scans match this explicitly (`ILKernelGenerator.Scan.Half.cs`).
  The float32 and float64 scans still keep the accumulator's (`DirectILKernelGenerator.Scan.cs`).

NumSharp encodes the order explicitly (`DirectILKernelGenerator.NaNOperandOrder.cs`), because RyuJIT may swap a
commutative operation's operands, so the IL operand order proves nothing:
- vector: `(va & (vb == vb)) op vb` (a NaN in `vb` zeroes `va`, so the hardware can only return `vb`);
- scalar: `r = a op b; if (r != r && b != b) r = b + b`;
- broadcast: a cold region path (`EmitBroadcastNaNRegion`), taken only when the broadcast value is NaN; the hot loops
  keep the plain instruction. The NDIter, `out=` and `where=` routes pass the rule (`BroadcastNaNRule`: the split per
  call, the buffer chunk) as kernel auxdata, computed by `DefaultEngine.NumPyBroadcastNaNRule`.

It is wired into the MixedType kernels (SimdFull / ScalarFull / SimdScalarLeft / SimdScalarRight / SimdChunk /
General), the Tier-3B inner-loop shell and its strided broadcast dispatch, the 0-d × 0-d scalar delegate and NDExpr's
`BinaryNode`; a single `np.evaluate` node with a 0-d operand delegates to the direct kernel. It costs two µops per add or
multiply vector.

Linux NumPy (the GCC build) orders the operands differently on the same CPU: its contiguous SIMD body keeps the first
operand's NaN and its tail the second's, its broadcast loop the broadcast operand's everywhere, its strided / `out=` /
`where=` paths the first. The order is a compiler artifact, pinned to win-amd64 like the float16 and complex NaN-sign
contracts.

Gates: the oracle tier `nan_order.jsonl` (NaN payloads compared raw through `params.nan_bits` on x86 hosts with
X86_V3) and `Math/NaNOperandOrderTests.cs`. Open, pinned with NumPy's raw bits in
`test/NumSharp.Tests/OpenBugs.NaNOperandOrder.cs` (one test per class):
- `cumsum`/`cumprod` of float32, float64 and complex128 (complex128 per part);
- complex128 add (array layouts), multiply and divide: MSVC's complex loops choose the NaN per part and, for add, per
  unrolled vector pair; NumSharp's complex `cumprod` also multiplies element 0 by the identity instead of copying it;
- N-D broadcasts NumPy runs one row per call: an outer product with two rows such as `(2,1)+(1,64)`, and `(m,n)+(m,1)`
  with n > 4096;
- a 0-d operand against an N-D view NumPy buffers (a row slice `x[:, :k]`, reversed rows or columns, a 3-D slice);
- a reversed cast operand of 9 or more elements;
- `where=` together with a cast;
- `np.evaluate` trees deeper than one node with a NaN 0-d or size-1 broadcast input.

## Repeated unary inputs

For an unmasked call with a fresh result, `DefaultEngine.CanReuseBroadcastUnary` admits `exp`, `log`, `sin` and
`cos` on unchanged float16/32/64 inputs, float16 `sqrt` and complex128 → float64 `abs`. Broadcast operands bypass
`HalfUnaryLookup` even when its table is warm. `NDIterRef.TryExecuteBroadcastUnary` uses the ordinary unary inner
loop after layout resolution. A zero input stride between dense output rows lets `ForEachRows` evaluate one row
per block and copy its bytes. A zero inner input stride lets `ForEach` evaluate one value and fill its run from
64 repeats (`NS_BROADCAST_UNARY_MIN_RUN`). Supplied outputs, masks and buffered casts use their original routes.
See `BroadcastUnaryTests`, `BroadcastUnaryOracleTests` and [default-engine-performance.md](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/default-engine-performance.md).

## Narrow rows: the 2-D block kernel

`ND2DElementwiseKernel` (`DirectILKernelGenerator.InnerLoop2D.cs`) loops the outer axis itself with per-operand outer
byte strides and is called once per 2-D block, instead of once per row under EXTERNAL_LOOP (the per-row odometer
advance and the per-chunk kernel's SIMD-viability prologue dominate narrow rows). It reuses the per-chunk kernel's
scalar and vector emit bodies, so results are byte-identical.
- Dispatch: `NDIterRef.{Is2DElementwiseShape,TryExecute2DElementwise}`, wired into the three packed-key
  `ExecuteElementWise*` entry points (`out=` and allocating unary/binary routes). It requires: unbuffered, no `where=`
  mask, EXTERNAL_LOOP, NDim ≥ 2, the output's inner axis element-contiguous, every input's inner axis contiguous or
  broadcast (stride 1 or 0), or reversed (−1) when the kernel's reversed-run variant serves it (next section but one).
- The contract carries `innerByteStrides` and dispatches once per call on the inner-mode pattern (unary {C, S}, binary
  {CC, SC, CS}); each pattern is a full 2-D loop with the S operand loaded and broadcast once per row.
- 32- and 64-bit lanes on a 256-bit AVX2 host finish each row's `innerCount % lanes` remainder, or the whole row when
  `innerCount < lanes`, with one `MaskLoad`→body→`MaskStore` (the mask hoisted per call; integer masked-off lanes filled
  with 1 so a software vector divide cannot throw). Other hosts and 1- and 2-byte lanes keep the scalar tail.
- A once-per-call row-shape dispatch picks generic rows, one-vector rows (`innerCount == lanes`: one full vector per row,
  no inner loop) or masked rows. A null vector body or a non-SIMD dtype set gets a scalar-only 2-D block (constant-stride
  addressing when every inner stride is its own element size, runtime strides otherwise).
- Leading axes that do not fold into the block (`x[::2, :, :w]`) are walked by a per-block odometer in the dispatcher.
- `positive` has an identity vector body, so a contiguous `positive` is a SIMD copy.
- NDIter merges adjacent axes every operand walks contiguously in iteration order
  (`NDIterCoalescing.CoalesceAxesIterationOrder`: `stride[d] == stride[d+1]*shape[d+1]`, or a size-1 stride-0 axis) on
  the non-all-contiguous branch, as NumPy's `npyiter_coalesce_axes` does unconditionally. So `a[:, ::2]` is one strided
  chunk, as NumPy hands it out, and a 3-D `x[:, :, :w]` reaches the kernel as `(rows, w)`.
- `where=`: `DirectILKernelGenerator.InnerLoop2D.Masked.cs` (`NDIterRef.Is2DMaskedElementwiseShape` /
  `TryExecute2DMasked`, wired into both `ExecuteElementWise` overloads, the packed-key one included). The mask rides as
  the trailing operand: a byte-per-element mask becomes each vector group's lane mask (pmovzx + compare) feeding the
  tails' masked load/body/store, a `(rows, 1)` mask gates whole rows, and ops without a vector body get a masked scalar
  block. The tail word is assembled from exactly `tail` bytes, so the mask array is never over-read.
- Not covered: copy-class ops at w = 2/3 have no half-vector store; buffered cast routes run per chunk; a strided inner
  row that does not coalesce stays on the per-chunk gather path.
- A kernel without a loop over rows of its own (a fused expression, `np.where`) takes short rows as long runs instead:
  `NDIterRef.ForEachRun` (`evaluate.md`).
- Stationary-out variant (`DirectILKernelGenerator.InnerLoop2D.Stationary.cs`, `Compile2DStationaryOutKernel`, cached in
  `_innerLoop2DStationaryCache`): a reduction's rows `{o, x, o}` (operand 0 IS the output, both contiguous along the row
  at outer stride 0; operand 1 a contiguous, broadcast or reversed row) hold the out row in registers across the rows:
  strips of 8, 4 and 1 vectors, then the leftover columns as one masked vector (AVX2, 32/64-bit lanes) or scalar strips
  of 4 and 1 columns, all over blocks of rows (at least 32 rows, about 16 KB of x; a strip pass over the whole operand
  re-reads lines the hardware prefetcher already fetched and lost). On x86 every pass of a compact block (32 KB at most)
  prefetches (T0) its columns of the next full block: without it the passes after a block's first left the memory idle
  and the mode lost to the plain block's one sequential walk on short rows streamed from memory (0.84-0.91x on
  10,000-100,000 rows of 50-200 float64 / float32); a block of long rows leaves the prefetch to the hardware (one stream
  per row: prefetching a 2.5 MB block ahead measured 0.75x). Each lane is its rows in order through the op's bodies,
  with the plain block's vector / masked / scalar choice per element: the plain block's bytes. No element-wise route
  produces such a call (a ufunc's out is never broadcast), so the plain kernel keeps its IL and a reduction asks for the
  variant (which carries the reversed-run stages too). Gate: `Backends/Kernels/StationaryOutKernelTests.cs` against the
  plain kernel, byte for byte.

## Contiguous NDExpr arithmetic on AVX without AVX2

When the general vector width is 128 bits, an AVX-only processor can still use 256-bit floating-point arithmetic.
`NDExpr.AvxArithmetic.cs` selects this path for contiguous, single-dtype float32 or float64 trees of addition,
subtraction, multiplication and division that check for NaNs. On x64, chains of 8 to 20 arithmetic nodes with at
most three inputs can run four independent vectors together. A Horner chain keeps the original rounding at each
multiply and add. Other eligible trees run one wide vector at a time.

`DirectILKernelGenerator.FusedLoop.cs` checks the whole batch for NaNs before storing any vector. The existing
128-bit loop can then recompute a batch with the original operands, including in-place results, and handles
short tails. Preserve the existing handling of reversed and broadcast strides and the separate AVX2 requirement
for 256-bit integer operations. See `NDEvaluateArithmeticBatchTests`.

## Three or more inputs with a broadcast input: pattern stages

The 1-D shell, the 2-D block kernel and the `where=` 2-D block kernel dispatch on the inputs' C/S pattern once per call
(`DirectILKernelGenerator.InnerLoop.BroadcastPatterns.cs`; up to 4 inputs, 15 patterns). The all-C loop stays inline;
every other pattern is a STAGE: a DynamicMethod with the kernel's own signature, reached by one direct call and compiled
by the JIT on its first call (a DynamicMethod that another one calls compiles when the call first executes). 2^N copies
of a 4×-unrolled SIMD loop in one method would exhaust the JIT's inline budget.
- The gather route does the same for two or more inputs: a stride-0 input next to strided ones is read once and
  broadcast instead of gathered (`np.clip(x[::2], lo, hi)`, `np.add(x[::2], 5.0, out=o)`); the caller's vector body is
  unchanged, so the add/multiply NaN operand order holds.
- Users: np.clip's iterator route, the binary ufuncs' gather route (two inputs), and a caller's own 3- or 4-input kernel
  through `NDIterRef.ExecuteElementWise` / `ExecuteElementWiseTernary`. Not an expression (`np.evaluate`,
  `ExecuteExpression`), whose kernels have loops of their own, one method per pattern
  (`DirectILKernelGenerator.FusedLoop.cs`, `evaluate.md`).
- Gates: `Backends/Kernels/BroadcastPatternStageTests.cs` (every pattern × 1-D / 2-D / `where=` / gather against the
  materialized all-C route) and the `clip_ufunc` tier.
- Diagnosing a slow stage: `DOTNET_JitDisasm="<method name>*"` + `DOTNET_JitStdOutFile`, then count `call`
  instructions. A method whose inline budget is spent inlines nothing more, `AggressiveInlining` included, so split it.

## Reversed runs: one load and a lane reversal

An operand at inner byte stride −elemSize (`a[::-1]`, `np.flip(a)`, `m[:, ::-1]`) loads the V elements of a vector
group with one contiguous load that ends at the group's first element, then reverses the lanes. A reversed
output reverses and stores the same way (`DirectILKernelGenerator.InnerLoop.Reversed.cs`). The operation's
vector body keeps the same element pairs and NaN operand order. `ResolveReversal` gates the stage and
selects the permutation at IL generation time. Hoist any control vector outside the loop.

- At 128 bits use SSE2 shuffles, SSSE3 byte shuffle for small lanes when available, or an Arm64 table lookup.
- At 256 bits use AVX2. Reverse 8-byte lanes with an immediate permutation, 4-byte lanes with a descending
  index vector, and 1- or 2-byte lanes with a byte shuffle followed by a swap of the two 128-bit halves.
- At 512 bits use AVX-512F for 4- and 8-byte lanes and AVX-512BW for words and bytes. Reverse bytes inside
  each 128-bit group and then reverse the four groups. This works without VBMI.
- Each operand is C (+e), R (−e) or S (0, inputs only). A pattern with an R runs its own DynamicMethod
  on same-dtype SIMD kernels with one or two inputs. Unsupported widths and larger input counts keep
  the gather or scalar route.
- The 1-D shell takes them before the gather (a reversed output too); the 2-D block kernel admits a reversed input row
  (`Is2DElementwiseShape` reports it, `DirectILKernelGenerator.ServesReversedRows` confirms the kernel serves it), whose
  masked tail loads with the reversed lane mask (the top `tail` lanes) and ORs the integer fill in after the reversal.
- Variant kernels: the dispatch and its stage calls live in a reversed-run VARIANT of each kernel (the same generators
  with `withReversedRuns`, cached in `_innerLoopReversedKeyCache` / `_innerLoop2DReversedCache`), which the three
  packed-key `ExecuteElementWise*` routes run only for an unbuffered iteration with an operand at inner element stride
  −1. Trap: stage calls inside the plain kernel change the JIT's register allocation across the whole method (the binary
  2-D kernel became a non-leaf method with callee-saved registers, a frame and a spill in its contiguous loops), so the
  plain kernels keep their IL.
- A 1-D unary op over a reversed input does not reach the iterator: `DefaultEngine.TryReversedSimdUnaryOp` runs
  `DirectILKernelGenerator.GetReversedUnaryKernel` (the same load and reversal, 4× unrolled) for a same-width op with a
  vector body, ahead of the strided kernel's scalar gathers (floats) and the buffered tile gather (integers); its last
  `n mod V` elements take the scalar body, as they did on both routes.
- Not covered: the string-key `ExecuteElementWise`, buffered iterations, and promoting unary ops (`np.sqrt` of an
  integer array keeps the buffered gather).
- Gates: `Backends/Kernels/ReversedRunStageTests.cs` (every 1-D pattern × SIMD dtype × length around the vector groups,
  reversed `out=`, NaN pairs, every 2-D row pattern and width, unary rows, leading axes, buffers fenced on both sides,
  and the variants engaged) against the materialized call, byte for byte.
