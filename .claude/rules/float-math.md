---
paths:
  - "src/NumSharp.Core/Utilities/{NDFloatMath,NDComplexMath}*.cs"
  - "src/NumSharp.Core/Math/NDArray.{Correlate,Convolve}*.cs"
  - "src/NumSharp.Core/Backends/Default/Math/{Sliding/SlidingDot,Default.Correlate,Default.Convolve,Default.Sinc,Default.Interp}*.cs"
  - "src/NumSharp.Core/Math/np.{correlate,convolve,sinc,interp,arcsinh,arccosh,arctanh,exp,exp2,expm1,log,log1p,sin,cos,tanh}*.cs"
  - "src/NumSharp.Core/Backends/ISlidingDotBackend.cs"
  - "test/NumSharp.Tests/Math/**"
---

# Float math: sliding dot products, NumPy's float kernels, complex NaN signs

## Floating-point error modes

`np.errstate(...)` installs modes and an optional handler in the current .NET execution context. Use a `using` statement
to restore the previous modes, handler and ufunc buffer size. Construct `NDErrState` for a lazy, single-entry context
or to wrap a synchronous delegate with a fresh scope per invocation. `geterr` and `seterr` read and set the modes,
and `geterrcall` and `seterrcall` address the handler. `warn` reports through .NET Trace, `print` uses standard error,
and `log` writes to a `TextWriter`. `call` receives the error kind and NumPy's combined status bits.

The real `add`, `subtract`, `multiply`, `divide`, `sqrt`, `exp`, `log`, `log2`, `log10`, `log1p`, `arcsin`,
`arccos`, `arccosh`, `arctanh`, `reciprocal` and `square` loops observe an explicitly configured state.
They inspect the loop operands under the broadcast `where` mask and report after output is stored. The scan distinguishes
exact subnormal products and quotients from underflow. Input and output dtype transfers do not contribute status yet.
The existing kernel path remains uninstrumented until a caller configures the state. `numpy.ma` suppresses divide and
invalid status during its wrapper calls.

## `np.correlate` / `np.convolve`

NumPy's `_pyarray_correlate` + `small_correlate` (`Backends/Default/Math/Sliding/SlidingDot.cs`).
`np.correlate(a, v, mode='valid')` is `c_k = Σ_n a_{n+k}·conj(v_n)`; `np.convolve(a, v, mode='full')` is
`correlate(a, v[::-1])` (no conjugation).
- Layers: NumPy's C functions `multiarray.correlate` / `correlate2` (`PyArray_Correlate` / `PyArray_Correlate2` with
  `_pyarray_correlate`'s checks) are the engine members `TensorEngine.Correlate` / `Correlate2`
  (`Backends/Default/Math/Default.Correlate.cs`); np.convolve's Python statements (`ndmin=1`, its own `a cannot be empty`
  / `v cannot be empty`, the swap by length, `v[::-1]`) are `TensorEngine.Convolve` (`Default.Convolve.cs`); the four
  facades are one call each, `NDArray.convolve` / `correlate` keeping `[NDScoped]` so the weaver roots their operands at
  the public entry (`OperandRootsTests`).
- One 3-region engine for both: the left ramp (scalar), the middle (vectorized over OUTPUT positions, `Vector<T>`
  separate multiply-add for the 10 SIMD dtypes; char through ushort), the right ramp, plus a length-gated `DotSimd` inner
  reduction (length ≥ 32) for the ramps and few-output tails of large kernels. correlate is non-commutative: when
  `len(a) < len(v)` the operands swap and the output is time-reversed (`_pyarray_revert`, in the result's own buffer as
  NumPy does: `SlidingDot.RevertInPlace`), and a complex `v` is conjugated.
- The mode is NumPy's `PyArray_CorrelatemodeConverter` (`SlidingDot.ParseSlidingMode`): case-SENSITIVE; a text whose
  first letter names a mode but is not its exact name is `ValueError("Use one of 'valid', 'same', or 'full' for
  convolve/correlate mode")`, any other text `ValueError("mode must be one of 'valid', 'same', or 'full' (got 'x')")`
  with the argument in Python's repr; a null mode is NumPy's `None`, `TypeError("convolve/correlate mode not
  understood")`; a lone surrogate is CPython's `UnicodeEncodeError`. np.convolve checks emptiness before the mode;
  np.correlate parses the mode before its operands. NumPy's integer modes (0 / 1 / 2) have no counterpart.
- `MaterializeForSliding` copies a one-dimensional view of the compute dtype (np.convolve's reversed kernel, a stepped,
  offset or broadcast operand) with ONE call of the strided move kernel (`CopyOneDimensional`).
- Bit parity without a backend: vectorizing over outputs keeps each output's `Σ_t a[i+t]·k[t]` in t order, so it is
  byte-identical to the sequential sum, hence to NumPy, for the small-kernel regime. Integer, bool, decimal and Half are
  exact at every size (integer SIMD wrap and the reordered reduction are modular-exact). Long float32/float64 kernels,
  and complex128 at any length, are bounded-ULP, because NumPy reduces those positions through cblas `?dot` (`?dotu`).
- NumPy's dotfunc per dtype in its scalar regime (scipy-openblas' `?dot` is a plain scalar sum below its vector block),
  reproduced exactly, so every position shorter than the block is byte-exact without the backend:
  - ddot: a sequential double sum below 16 terms (`DotSimd`);
  - sdot: float32 products rounded, then summed in a DOUBLE below 32 terms (`SdotManaged`);
  - zdotu: four separate double sums `Σar·br − Σai·bi`, `Σar·bi + Σai·br` below 8 terms (`ZdotuManaged`), then its
    RESULT built with C99 complex arithmetic: scipy-openblas' `openblas_make_complex_double(re, im)` is
    `re + im*_Complex_I`, whose real part is `re + im*0`, so an infinite or NaN imaginary part makes the real part NaN
    (`ZdotuResult`, also on the blocked kernel's stores: `np.convolve([1+0j], [inf+0j])` is `nan+nanj`). Only when both
    operands reach CDOUBLE_dot with a positive stride: `PyArray_Correlate` passes a one-element operand through with its
    own stride, and np.convolve's kernel is `v[::-1]`, so a fresh one-element kernel arrives with stride -16, which
    `blas_stride` refuses; CDOUBLE_dot's plain loop runs (`CdoubleDotPlain`). The caller decides with
    `DotOperandBlasable` (np.convolve reverses its kernel's stride, np.correlate's `conj(v)` is always fresh, a cast is
    always fresh). The backend is skipped there too, as NumPy skips cblas.
- Long products without the backend (`Backends/Default/Math/Sliding/SlidingDot.Long.cs`): blocked kernels over the positions at or past
  the vector block. B consecutive outputs share one loop over the kernel (a broadcast, one load per vector, FMAs into
  eight chains); the head/tail steps read tiny zero-padded edge windows, which requires a FINITE kernel (inf/NaN declines
  to the per-position kernels). float16 (HALF_dot: a sequential float32 sum at every length) has an exact blocked kernel,
  byte-exact at every position. complex128 is one 256-bit FMA per complex MAC on both sides, so only NumPy's per-position
  overhead is left to win.
- `SlidingCorrelateInto` is the pointer-level core, which the numpy.polynomial series arena calls for its `np.convolve`
  statements.
- Byte parity with `NumSharp.Interop.OpenBLAS`: NumPy reduces every ramp position, and the middle whenever
  `small_correlate` declines (a real kernel longer than 11, or any complex kernel), with its per-dtype `dotfunc` (chunked
  cblas `?dot`/`?dotu` accumulated in double). When `TensorEngine.Blas` also implements `ISlidingDotBackend`
  (`Backends/ISlidingDotBackend.cs`), `SlidingCorrelate` routes exactly those positions through the scipy-openblas
  `sdot`/`ddot`/`zdotu` NumPy calls (`OpenBlasEngine.SlidingDot`, reusing the product family's `@name@_dot`), so
  `np.correlate`/`np.convolve` are byte-identical to NumPy for float32/float64/complex128 under the products' three
  parity conditions (build, thread count, DYNAMIC_ARCH kernel). The `small_correlate` regime (real float, n2 ≤ 11) stays
  managed (already byte-exact), so no call mixes managed and native positions; a backend that declines the dtype (a
  real-only CBLAS handed complex) leaves the managed kernel in place. It is per position (one backend `?dot` per output,
  as NumPy calls `dotfunc`). Gate: `SlidingDotLiveParityTests` (live NumPy); the managed path is the `groupa` tier's
  default.

## `np.interp`: the fill values are Python objects

`np.interp(x, xp, fp, NDArray left = null, NDArray right = null, double? period = null)` is one signature
(`Math/np.interp.cs`; the loops in `Backends/Default/Math/Default.Interp.cs`). fp's dtype alone picks the float64 or the
complex128 loop; a period sets both fills to None before anything converts them. Each loop converts `left`, then `right`,
only AFTER its operand and length checks, as NumPy's `arr_interp` / `arr_interp_complex` do:
- the real loop is CPython's `PyFloat_AsDouble` (`InterpFillAsDouble`): a C# literal is its Python object (a number
  converts; a Complex is `must be real number, not complex`, a string `must be real number, not str`); any other 0-d
  array that is not explicit (`IsNumPyScalar`: an element `a[i]`, `np.float32(2.5)`, a Half / char / decimal) is a NumPy
  scalar (an `np.complex128` gives its REAL part; `np.str_` / `np.bytes_` are refused); an explicit array is ndarray's
  `float()` (the `(double)` operator: one or more dimensions `only 0-dimensional arrays can be converted to Python
  scalars`, a 0-d complex `float() argument must be a string or a real number, not 'complex'`, 0-d text PARSED).
- the complex loop is CPython 3.12's `PyComplex_RealAsDouble` / `ImagAsDouble` (`InterpFillAsComplex`): a Python
  complex or an `np.complex128` scalar keeps both parts; anything else is the real loop's value with a zero imaginary
  part, so a 0-d complex ARRAY is refused here too (3.13 would ask its `__complex__`).
- Open (`OpenBugs.ApiParity.cs`): `np.array("5")` is unmarked (a NumPy scalar to NumSharp), so it is refused as an
  `np.str_` where NumPy parses it.

## Inverse hyperbolic: `arcsinh` / `arccosh` / `arctanh`

(+ the Array-API aliases `asinh`/`acosh`/`atanh`, the same ufuncs.) They follow the `arcsin`/`sinh` seam (`ASinh`/
`ACosh`/`ATanh` → `ExecuteUnaryOp` → `UnaryOp.{Asinh,Acosh,Atanh}`) with the `f(x, out=, where=, dtype=)` surface plus
positional-dtype convenience overloads.
- Real float32/float64 are byte-identical to NumPy 2.5.4: `Math.Asinh/Acosh/Atanh` and the `MathF` twins call the same
  MSVC `ucrtbase` CRT as `npy_asinh/acosh/atanh` (specials, ±inf, NaN, subnormals and ±0 included).
- `DoubleInverseHyperbolic` checks the host's scalar bits before using a dense kernel. On win-x64 the four-lane path
  uses the CRT's compensated `log1p` form and retains `Math.Log` for its rounding. Linux x64 without FMA uses the
  unfused AVX reduction and the two-part centers derived from `LogReductionData`. The existing Linux AVX-512 path
  has its own host check. An unrecognized library or unsupported CPU uses the scalar kernel.
- `DoubleHyperbolic` handles `sinh` and `cosh` on the unit interval. Windows evaluates positive magnitudes through
  the CRT and restores the odd sign for `sinh`. Linux x64 distinguishes fused and unfused arithmetic. The latter
  uses the shared exponential table without AVX2 gathers. Preserve the grouping and probe cutoffs on both hosts.
  Only use these kernels for independent output. Finish a short final tile in place after gathering a strided
  row. See `Math/DenseInverseHyperbolicTests.cs`, `Math/DenseHyperbolicTests.cs` and the dense hyperbolic plan.
- Integer/bool tier to float per `ResolveUnaryFloatReturnType` (bool/i8/u8 → f16, i16/u16/char → f32, i32+ → f64).
  float16 is byte-exact through `Half.Asinh/Acosh/Atanh` (they compute in float32, NumPy's `astype 'e'->'f'`). Decimal
  goes through the decimal→double bridge (15 significant digits in the valid domain; out-of-domain NaN/inf throws
  `OverflowException` on `(decimal)NaN`, like every decimal transcendental: `arcsin(2m)`, `sqrt(-1m)`, `log(0m)`).
- complex128 derives from the byte-exact `Asin`/`Acos`/`Atan` (= `Catanh`) ports through NumPy's msun involution
  `I·conj(·)`, a pure component swap: `asinh(z) = swap(asin(swap z))`, `atanh(z) = catanh(z)`, `acosh(z) =
  cacosh_formula(acos(z))`, within the complex-unary family's ≤ 3 ULP envelope. `arccosh` inherits `arccos`'s
  sub-DBL_MIN-imaginary edge (`MisalignedRegistry` branch (7), the complex-unary cases beyond 3 ULP).
- Gates: `Math/InverseHyperbolicTests.cs`, `NpApiOverloadTests_UnaryMath`, the `unary_extra`/`specials` tiers.

## `np.sinc`

The normalized sinc `sin(pi*x)/(pi*x)`, a port of NumPy 2.5.4's `numpy/lib/_function_base_impl.py::sinc`; a plain
function with no `out=`/`where=`/`dtype=`: the facade `Math/np.sinc.cs` calls `TensorEngine.Sinc` (DefaultEngine's fused
pass in `Backends/Default/Math/Default.Sinc.cs`). NumPy's composition is `y = pi*x; eps = finfo(y.dtype).eps if y.dtype.kind
== 'f' else 1e-20; y = where(y != 0, y, eps); sin(y)/y`.
- The dtype follows `pi*x` (a NEP 50 weak float): bool, every integer width and Char → float64 (not np.sin's i8 → f16
  tiers); float16/float32/float64 kept; complex → complex128. The zero test is on `pi*x`, not `x`, so sub-underflow
  denormals behave as in NumPy.
- One fused `np.evaluate` pass: the pi multiply, the zero → eps select, `sin` and the divide fold into one inner-loop
  kernel over the shared `t = pi*x` subtree.
- Bit-exact for every real dtype (float64 arithmetic is IEEE-exact; float32 `sin` is NumPy's kernel, float64 `sin` the
  shared `ucrtbase` `Math.Sin`). complex128's per-component bits are not reproducible (NumSharp's complex sin differs
  from NumPy's UCRT `csin` within the ≤ 3-ULP envelope), so complex is excluded from the byte corpus and pinned by an
  allclose unit test; the value is accurate to about 2.5 ULP relative. Decimal rides the same expression through the
  decimal→double bridge.
- The float64 cells are host-libm-sensitive near the zero crossings (`sin(pi*k) ≈ 0`), so the `sinc` tier is host-pinned
  to win-amd64 (`RunHostLibmCorpus`, Inconclusive elsewhere). Gate: `Math/np.sinc.Test.cs`.

## float32 kernels ported from NumPy

`exp`, `log`, `sin`, `cos` and `tanh` at float32 are bit-exact with NumPy, because `Utilities/NDFloatMath.cs` ports the
kernels NumPy 2.5.4 runs instead of calling the platform libm: `simd_exp_FLOAT` and `simd_log_FLOAT`
(`loops_exponent_log.dispatch.c.src`, the `SIMD_AVX2_FMA3` instantiation; on Windows the AVX-512 variant is
`!defined(_MSC_VER)`-gated and never compiled) and `simd_sincos_f32` (`loops_trigonometric.dispatch.cpp`,
`NPY_SIMD_FMA3`). `rad2deg`/`deg2rad` form their constant at the operand's precision, as NumPy's `RAD2DEG`/`DEG2RAD`
macros do. None of these kernels is correctly rounded (NumPy documents 2.52 ULP for exp, 3.83 for log, 0.647 for the
sine polynomial), so `MathF.Exp`/`Log`/`Sin`/`Cos` differ from NumPy on many inputs.
- Each is verified over all 2³² float32 bit patterns through both the SIMD kernel and the scalar entry point. The tier
  `numpy_f32_kernels.jsonl` pins the discriminating inputs, and `MisalignedRegistry`'s unary-ULP branch excludes these
  ops at a float32 result (`NumPyPortedFloat32Kernels`), so a 1-ULP regression fails.
- `tanh` is also a float64 port: NumPy ships its own table-driven kernel at both widths (`simd_tanh_f32`/`simd_tanh_f64`
  in `loops_hyperbolic.dispatch.cpp.src`, from Intel SVML), where exp/log/sin/cos fall through to the platform's scalar
  `npy_*` at float64 and already agree. tanh is odd, so the kernel works on `|x|` and ORs the sign back:
  `[0, SATURATION_THRESHOLD)` splits into 32 subintervals at float32 / 16 at float64; the exponent field of `|x|` indexes
  a table of per-subinterval minimax coefficients plus a recentring offset `b`; the answer is a degree-6 / 16 Horner
  evaluation of `P(|x| - b)`. The top subintervals hold `1 + 0·y + …`, so the saturated range returns exactly ±1 through
  the same arithmetic. The FMA is not a host pin here: NumPy spells its Horner steps as `hn::MulAdd`, an explicit fused
  multiply-add. Verified over all 2³² float32 inputs and, at float64, every sign × exponent × 2²⁰ mantissa prefix plus
  random full-width patterns. Gates: `numpy_f32_kernels.jsonl`, `numpy_f64_kernels.jsonl`, with tanh carved out of the
  unary-ULP excuse at both widths (`NumPyPortedFloat64Kernels`).
- Without hardware FMA, scalar tanh uses `NDFloatMath.TanhSoftware.cs`. A float32 product is exact in float64.
  If the sum lands on a float32 midpoint or in the subnormal range, the BCL resolves the rounding. For float64,
  ordinary Horner steps are accepted only when an error bound proves the same rounded result as the fused steps.
  An ambiguous step replays a suffix with the original fused arithmetic. Keep the per-interval bounds in sync with the
  table centers and polynomial if they change. `TanhSoftwareTests` exercises both paths on the same CPU, including
  one-ULP discriminators and midpoint cases. Worker1's AVX-only Linux NumPy wheel can dispatch tanh to a different
  scalar algorithm, so check the pinned oracle data and the fused transcription for exactness on this machine.
- The tanh coefficient fetch is a transpose on AVX2, not a gather: a subinterval's 8 float32 coefficients are 8 consecutive
  floats (one `Vector256`), so the whole table read is 8 contiguous row loads and an 8×8 transpose, where a gather per
  coefficient issues 8 `vgatherdps`. With AVX-512 it is NumPy's permute over the table by COLUMNS (`TanhColumnsF32`, on a cache
  line): `Vector512` picks a coefficient of all 32 subintervals at once, `Vector256` with two permutes and a blend, never with one
  of 512 bits, which lowers the clock of everything around it. The scalar finds its subinterval with one compare and keeps the
  sign in the vector register, for its latency: a recurrence waits for every tanh. All forms were compared over all 2³² operands.
  Dense fresh float64 results of at least 512 elements can take `NDFloatMath.TanhDense` on AVX2/FMA.
  It transposes four rows of 18 doubles in groups of four, using two adjacent values per row for the
  offset and constant coefficient. This preserves the scalar Horner order without 18 gathers. A block
  containing an exceptional exponent and the final one to three lanes use the scalar port. Keep
  `SixMathOracleTests.DoubleTanhEveryIntervalIndexAndMixedMantissas` byte-exact.
- Specials (mostly consequences of NumPy blanking NaN lanes before its range compares): any NaN (quiet, signalling,
  either sign, any payload) returns `0x7fc00000` (.NET's `float.NaN` is `0xffc00000`); `exp` saturates at
  `x ≥ 88.72283935546875` → `+inf` and `x ≤ -103.97208404541015625` → `+0`, the band between giving subnormals through
  `fma_scalef_ps`'s exponent split; `log` returns `-inf` at ±0 and a NEGATIVE NaN for a negative argument (a positive one
  for a NaN argument); `sin`/`cos` hand arguments past their Cody-Waite limits (117435.992 and 71476.0625) to the
  platform libm, as NumPy does, so those inputs are libm-dependent by construction. NumPy also raises FP status flags
  (`RuntimeWarning`), which NumSharp does not model.
- Host pin: each kernel's quadrant uses a FUSED multiply-add, because MSVC 19.44 (the numpy==2.5.4 win-amd64 wheel's
  compiler, as 2.4.2's) contracts NumPy's separate multiply and add. At `x = 0xc26d0e6c`, `x·log2 e` lands on the exact
  tie `-85.5`, and the two spellings round `k` to -85 and -86.
- `Utilities/NDFloatMath.Simd.cs` carries `Vector{128,256,512}<float>` overloads (each algorithm is elementwise, so lane
  `i` is bit-identical to the scalar call), gated by `DirectILKernelGenerator.NumPyFloatKernelSimdAvailable` on hardware
  FMA as NumPy gates its own; without FMA the scalar entry point runs, same bits. The rarely taken subnormal branches stay
  branches (folding them into branchless selects costs a fifth of each kernel), and the vector overloads carry
  `AggressiveOptimization` (without it tier-0 JIT runs the first calls far slower than steady state).

## float32 `exp2`

The numpy 2.5.4 win-amd64 wheel has no vector exp2 (its SVML `simd_exp2` is gated on `NPY_HAVE_AVX512_SKX &&
NPY_CAN_LINK_SVML`), so Windows runs the scalar MSVC CRT `exp2f`, and no reproducible NumPy kernel exists to match; a
pure-float polynomial cannot reach the CRT's near-correctly-rounded result. `NDFloatMath.Exp2` computes
`2^x = 2^n · 2^r` (`n = rint(x)`, `r ∈ [-0.5, 0.5]`) with `2^r` evaluated in DOUBLE (a degree-8 minimax, 2^-37.7
relative error), narrowed once to float, then scaled by `2^n` in the exponent field (exact for every normal result).
Result: within 1 ULP of NumPy on every input; the differing inputs all give subnormal outputs (the narrow plus the
denormal split round twice). The 2^n scale stays in float integer operations because `Vector256.ConvertToInt64` is
AVX2-emulated and slower than NumPy. Vectorized in `NDFloatMath.Simd.cs` (floats widen to two `Vector<double>` halves
with `WidenLower`/`WidenUpper`, the polynomial runs per half, `Narrow` packs `2^r` back), gated by
`NumPyFloatKernelSimdAvailable`, lane-identical to the scalar entry point. It stays under the ≤ 2-ULP unary excuse, not in
the bit-exact `NumPyPortedFloat32Kernels` list. Specials: NaN → `0x7fc00000`, `x ≥ 128` → `+inf`, `x ≤ -150` → `+0`,
`±0` → `1`, integer `x` exact (`exp2(10) = 1024`). Other dtypes use `Math.Pow` (double/int/Half) or
`NDComplexMath.Exp2`. Gates: the `unary_extra`/`specials` tiers, `Math/Exp2KernelTests.cs`.

## `expm1` / `log1p` / `logaddexp`: models of the UCRT routines

NumPy's float32 / float64 `log1p` / `expm1` call the UCRT (`npy_log1p` / `npy_expm1`; the AVX-512 SVML loops are not in
the win-amd64 wheel). `Utilities/NDLog1pExpm1Math.cs` models them, emitted by the scalar unary path (`CachedMethods`
`DoubleLog1p` / `SingleLog1p` / `DoubleExpm1` / `SingleExpm1`), so the array kernels, strided views, 0-d operands and
np.evaluate's nodes all take them (a win-amd64 pin, like hypot: glibc rounds differently).
- `log1p` / `log1pf` are BIT-EXACT: the UCRT computes Goldberg's correction over its own `log` / `logf`,
  `u = 1 + x; log(u) - ((u - 1) - x) / u` for every `u` (also above 2; the random samplers' `Generator.Log1p` skips it
  there and differs on ~2% of [1, 10]), in float32 throughout for `log1pf`. `Math.Log` / `MathF.Log` are the UCRT's.
  Specials by hand: a NaN passes through untouched (a signalling NaN stays signalling), `-1` → `-inf`, `+inf` → `+inf`,
  `x < -1` and `-inf` → the POSITIVE quiet NaN. Probed on 320,000 inputs per dtype (tiny, subnormal, (-1, 1), near -1,
  [1, 10], up to the largest finite value) and 100,000-element grid digests.
- On Windows x64, `expm1` and `expm1f` use separate rational approximations inside the open interval
  `(-ln 2, ln 1.5)`. Do not contract the multiply/add operations or reorder the final division and multiplication.
  The last bit of the real loop can be amplified by cancellation in complex `expm1`. At and beyond those bounds
  the UCRT returns `exp(x) - 1` at the loop precision. The portable Sun algorithm remains in use by random sampling.
- `NDLogAddExpMath` follows NumPy's `npy_logaddexp` and `npy_logaddexp2`. On glibc x64, the nonnegative
  log1p term uses the double fdlibm port, rounded once for float32 before the final addition. The Windows x64
  UCRT model stays separate. Differences in the host exp2 can still propagate through a cancellation.
- `ComplexCancellationOracleTests` checks the Windows band at both precisions and the complex cancellation
  cases. On Linux x64, regenerate the host-specific sqrt and logaddexp bytes with
  `python test/oracle/gen_libm_linux.py` after regenerating the source corpus.
- Gates: `Math/Log1pExpm1NumPyLoops.Test.cs` (the finding's values, the specials, NaN pass-through, SHA-256 digests of
  100,000-element grids, the cancellation pairs), the `unary_extra` / `specials` / `precision` tiers (log1p carved out
  of the unary blanket at both widths, `UcrtModelExactKernels`).

## float16 `arctan2` / `log1p` / `expm1`, float32 `arctan2` (a win-amd64 pin)

NumPy runs these float16 ufuncs through their float32 loops: the half widened bit for bit, the UCRT's `atan2f` /
`log1pf` / `expm1f`, then `npy_float_to_half`. `DirectILKernelGenerator.HalfLibm.cs` reproduces it (`ATan2HalfNumPy`,
`Log1pHalfNumPy`, `Expm1HalfNumPy`, wired into the unary and binary emitters, the 0-d × 0-d arctan2 shortcut and
np.evaluate's nodes), all 65,536 float16 patterns bit for bit. Two shortcuts would round twice: computing in float64 and
narrowing once (13 float16 arctan2, 2 log1p and 2 expm1 results one ULP off), and .NET's `(Half)MathF.X` (whose narrow
quiets a signalling NaN).
- `atan2f` is `MathF.Atan2` (the same UCRT entry point), which is also float32 `np.arctan2` (`EmitATan2Operation`:
  NumPy's FLOAT_arctan2; float64 work narrowed would differ on 116 of 2M pairs).
- `log1pf` / `expm1f` pass a NaN through untouched, a signalling NaN of either sign included; `log1p(x < -1)` and
  `log1p(-inf)` are the POSITIVE quiet NaN `0x7E00`; `log1p(-1)` is `-inf`; `-0.0` keeps its sign.
- The UCRT's `expm1f` below `|x| < 1` is an undocumented polynomial (2 – 4 ULP off at float32), so `Expm1HalfNumPy` is
  `exp(x) - 1` in double rounded once, plus the two float16 inputs where expm1f's float32 result lands across a float16
  midpoint (`0x2864` → `0x2878`, `0xB94E` → `0xB7C2`): exact over the float16 domain, a win-amd64 pin.
- Gate: `Math/HalfLibmNumPyLoops.Test.cs` (the finding's values, the NaN rules, the scalar and evaluate routes, SHA-256
  digests of every float16 pattern and of 1,048,576 float32 arctan2 pairs).

## `np.hypot` and the complex modulus: the UCRT's hypot

float64 `np.hypot` and the complex functions that take a modulus (`NDComplexMath.Hypot`: `sqrt`, `log` and so `log2` /
`log10`, `log1p`; `NDComplexMath.Sign`, which divides each part by it; complex `abs` has its own fused `cabs`, whose last bit
differs for a quarter of all numbers) run the win-amd64 UCRT's `hypot` (`Utilities/NDHypotMath.cs`): `sqrt(x*x + y*y)` with the operands
scaled by a power of two outside `[2^-500, 2^500]`, which makes it faithfully rounded and bit-identical to NumPy. Special
values: an infinity beats a NaN (`+inf`), else the FIRST NaN operand is returned verbatim (payload and sign). The
`Vector256` body (`NDHypotMath.Simd.cs`) computes the same `sqrt(hi*hi + lo*lo)` per lane; it takes a repeated number as the second
operand, so a NaN repeated on the FIRST side has a loop of its own (`HypotXScalarF64` / `F32`). Complex `log`/`log2`/`log10`
near 1 keep a ≤ 2-ULP real-part difference: they run a managed log1p where the UCRT runs its own. Gates:
`Math/HypotTests.cs` (the 8-element SIMD body and a broadcast included), the elementwise tiers (hypot left the libm
excuse).

## complex128 unary ufuncs: NaN signs

The complex128 unary ufuncs in `Utilities/NDComplexMath.cs` (sqrt, log, log2, log10, log1p, exp, exp2, expm1, square,
reciprocal, sin, cos, tan, sinh, cosh, tanh, arcsin, arccos, arctan, arcsinh, arccosh, arctanh, conjugate, negative,
positive) are checked against NumPy 2.5.4 including NaN signs. The [gap replay](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-gap-closure/README.md)
lists remaining numerical differences. win-amd64 NumPy runs MSVC UCRT's complex functions, whose
"produce a NaN" slots emit the positive `NPY_NAN` (`0x7ff8…`), while .NET's `double.NaN` is `0xfff8…`. Per path:
- a positive-NaN constant where NumPy canonicalises;
- `hypot`/`cexp`/`ctanh` propagate the input NaN's sign;
- `csinh`/`ccosh` canonicalise, so `csin`/`ccos` follow the transform negate;
- `square` is a true `vfmaddsub` with `re*im` in the addend slot;
- `reciprocal` is `CDOUBLE_reciprocal`'s `-1/d` division, not a `-scl` negate.

The oracle compares these ops' complex NaNs raw-byte (`ComplexNanContractOps` + `BitDiff.Compare(nanBitExact)` + a
`DiffHasSignFlip` hard failure) over the ±0/±inf/±NaN grid with both NaN signs. Complex and float16 `sign`/`maximum` keep
the input NaN bits, as NumPy does. complex128 runs scalar, about 2× slower than NumPy.

On Linux x64 `tan(complex128)` follows the host `ctan` formula. The order of `sin(x)*cos(x)/cos²(x)` is
observable even at imaginary zero. For finite imaginary parts up to magnitude 354, `TanFinite` is also used
by the repeated-coordinate cache in `DenseUnaryLookup`. On Windows the cache uses the Kahan factors
from `TanhFinite`. Keep `GlibcTan` separate so the Windows loop can inline. Keep the NaN signs, zero components and large
imaginary fallback covered. The Linux reference bytes for the four portable oracle tiers come from
`test/oracle/gen_ctan_linux.py`. See [Project D](https://github.com/SciSharp/NumSharp/blob/71cba496a9da318aff591c036a54d500ea765ddc/docs/plans/journey5-project-d/README.md).

## complex128 products and quotients: never `Complex`'s `*` and `/`

Since .NET 11 `System.Numerics.Complex`'s `*` and `/` compute a result of two NaN parts again and answer with infinities and
zeros (C99's Annex G): `1j * (inf + infj)` is `-inf + infj` there and `nan + nanj` in NumPy and on .NET 8 to 10. Its product
and quotient with a `double` differ in the sign of a zero part too. A loop that uses them depends on the runtime, so each one
names NumPy's formula: `NDComplexMath.Multiply` (np.multiply's fused kernel), `NDComplexMath.TextbookMultiply` (a loop without
the vector kernel: a matmul without BLAS), `ComplexDivideNumPy` (np.divide), `ComplexDivideByCountLikeNumPy` (a mean),
`NDComplexMath.SmithDivide` (the managed LU). `+`, `-` and `==` are the same on every runtime. Generic arithmetic is the
operator too: `T * T` under `INumberBase<T>` with `T = Complex` needs a branch of its own (`DefaultEngine.DotValues`,
`CrossProduct.Product`), and no search for `Complex` finds it. Gate: `Math/ComplexRuntimeOperatorTests.cs`, whose failures only
the net10.0 build on .NET 11 can show.
