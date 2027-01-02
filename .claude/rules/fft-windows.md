---
paths:
  - "src/NumSharp.Core/Fourier/**"
  - "src/NumSharp.Core/Backends/FftEngine.cs"
  - "src/NumSharp.Core/Backends/Default/Fourier/**"
  - "src/NumSharp.Core/Math/np.{windows,i0}.cs"
  - "src/NumSharp.Core/Backends/Default/Math/Default.I0.cs"
  - "src/NumSharp.Core/Math/np.{conjugate,real,imag,angle}.cs"
  - "test/NumSharp.Tests/Fourier/**"
---

# FFT and window functions

## Window functions

`bartlett`, `blackman`, `hamming`, `hanning`, `kaiser` (`numpy/lib/_function_base_impl.py`). The statements are
`TensorEngine.Bartlett` / `Blackman` / `Hamming` / `Hanning` / `Kaiser` (`Backends/TensorEngine.FunctionBase.cs`, run by
`Backends/Default/Math/Default.Windows.cs`); the facades `Math/np.windows.cs` call the default engine's member (a window
has no operand to choose another) and keep the cephes `BesselI0` port behind kaiser and `np.i0`. Each takes a point count
`M` (kaiser also `beta`) and returns a 1-D float64 taper (NumPy forces at least float64 through `np.array([0.0, M])`).
- `M` is `double`, NumPy's own stub type `_FloatLike_co`: an int caller binds through the implicit conversion, and a
  non-integer `M` behaves as NumPy's float M (the length is `len(arange(1-M, M, 2))`, so `np.hanning(5.7)` has 6 samples,
  and kaiser can carry a trailing NaN once `|(n-α)/α| > 1`).
- The cosine windows (bartlett/blackman/hamming/hanning): `M < 1` → empty `(0,)`, `M == 1` → `ones(1,)`. kaiser has no
  `M < 1` guard: `arange(0, M)` is empty for `M ≤ 0` but a single element for `0 < M < 1` (`np.kaiser(0.5, 5)` =
  `[0.0367…]`), and `M == 1` is special-cased only to avoid `alpha == 0`.
- Formulae, verbatim from NumPy, with `n = arange(1-M, M, 2)` (kaiser `arange(0, M)`): bartlett
  `where(n ≤ 0, 1+n/(M-1), 1-n/(M-1))`; hanning `0.5+0.5·cos(πn/(M-1))`; hamming `0.54+0.46·cos(πn/(M-1))`; blackman
  `0.42+0.5·cos(πn/(M-1))+0.08·cos(2πn/(M-1))`; kaiser `i0(β·√(1-((n-α)/α)²))/i0(β)` with `α = (M-1)/2` and `i0` the cephes
  Chebyshev routine (`_i0_1`/`_i0_2`/`_chbevl`, the internal `np.BesselI0` scalar helper), which the public `np.i0` runs
  too (`TensorEngine.I0`, `Backends/Default/Math/Default.I0.cs`, one cephes kernel per float width; facade
  `Math/np.i0.cs`). kaiser's member applies np.i0's float64 kernel delegate (`np._i0Double`) per element in its fused pass
  and takes `i0(beta)` from the engine's own `I0` (NumPy's statement `i0(float(beta))`).
- Bit-identical to NumPy 2.5.4: the transform is one `np.evaluate` fused expression in NumPy's exact operation order (so
  `(π·n)/(M-1)` rounds the same two steps), float64 add/sub/mul/div are IEEE-exact, and float64 `cos` is the `ucrtbase`
  `Math.Cos` NumPy also calls (`i0` rides `Math.Exp`/`Math.Sqrt`). Because those are host libm, the `windows` tier is
  host-pinned (`RunHostLibmCorpus`: strict on win-amd64, Inconclusive elsewhere); bartlett is pure arithmetic and
  portable. Gates: `Math/np.windows.Test.cs`, the `windows` tier (float M included).

## Fourier transforms (`np.fft.*`)

`fft`, `ifft`, `fft2`, `ifft2`, `fftn`, `ifftn`, `rfft`, `irfft`, `rfft2`, `irfft2`, `rfftn`, `irfftn`, `hfft`, `ihfft`,
`fftfreq`, `rfftfreq`, `fftshift`, `ifftshift`, plus the complex accessors `conjugate`/`conj`, `real`, `imag`, `angle`
(np.real / np.imag's statements are `NDArray.real_` / `imag_` in `Backends/NDArray.TypeCheck.cs`).
- A pure-managed C# port of pocketfft, NumPy's own FFT engine (`src/NumSharp.Core/Fourier/`, no native dependency). The
  double/complex128 path is bit-for-bit identical to NumPy 2.5.4: the port is a faithful scalar transcription, NumPy's
  win-amd64 wheel is itself scalar (`POCKETFFT_NO_VECTORS` under MSVC), and the twiddles come from the same CRT
  (`Math.Cos`/`Sin` = MSVC `ucrtbase`). No explicit FMA is needed, which is why `fft.jsonl` is a portable tier.
- arm64 NumPy differs, not NumSharp: NumPy's arm64 wheels compile pocketfft with the default FP contraction on an FMA
  baseline, so its `a*b + c*d` twiddle products (`sincos_2pibyn::operator[]`) and butterfly multiply-adds (`MULPM`,
  `radf5`) round once (clang fuses the LEFT product: `fmuladd(a, b, c*d)`), and live arm64 NumPy's `rfft` is an ULP or so
  off NumSharp's in most float64 lanes. A C# replica of `rfftp` fed macOS's libm twiddles reproduces both macOS results
  (NumSharp's when evaluated literally, NumPy's when fused; hashes in `InteropTestBase.PocketFftFusedArithmetic`). The
  live interop gate keeps these cells strict on x64 and reports them Inconclusive, with the measurement, on arm64
  (`InteropTestBase.AssertExactUnlessNumPyFuses`, `SpectrumLiveParityTests`, the Gist FFT/HPS cells).
- Twiddle trap: twiddles come from the PLATFORM libm on both sides (`Math.Cos`/`Math.Sin` ↔ `std::cos`/`std::sin`), and
  libms disagree in the last bit (at n = 1024 Apple's `sin(72·π/4096)` and `sin(216·π/4096)` are 1 ULP above correctly
  rounded, and ucrtbase misses correct rounding on some candidate angles). So NumSharp's own FFT bits are not
  host-independent for large n; the offline `fft.jsonl` tier (win-amd64 bytes) is portable because ucrtbase, glibc and
  Apple agree on its sizes' twiddles. A larger corpus size can turn host-pinned. The ANGLE differs too: `sincos_2pibyn`
  computes `0.25L*pi/n` in `long double`, which is double under MSVC (the port's model, `SinCos2PiByN`) but x87 80-bit
  under GCC, so Linux x64 NumPy rounds the angle once from extended precision and lands 1 ULP away for some n (of the
  fft benchmark's lengths only 100,000, the 1-D 100K cell; not 31, 316, 1,000 or 1,000,000, the 1K / 100K / 10M n-D
  sides and the 1-D 10M cell - the harness maps fft's 10M label to 1M physical elements). Measured 2026-12-14: NumSharp equals Windows
  NumPy 2.4.2 byte for byte on 48 structured cases (ones / impulse / ramp at n = 62 … 527, signed zeros included),
  while WSL NumPy 2.5.4 differs at n = 62 and 527 (glibc vs ucrtbase sin/cos, same angle), and worker1's Linux audit
  found the 1-D 100,000-point transforms close, not exact, in both trees.
- The facade is the `np.random` house shape: a lowercase property `np.fft` returning `FourierModule`, so `np.fft.fft(x)`
  ports verbatim. Each `FourierModule` function but the two shifts is one call into the `TensorEngine.Fft` sub-engine
  (`Backends/FftEngine.cs`; the default `DefaultFftEngine` in `Backends/Default/Fourier/DefaultFftEngine*.cs` holds
  NumPy's statements and calls members, never an np.* facade: its own `Irfft` / `Rfft` / `Rfftn` / `Irfftn`, the
  operand engine's `Conjugate`, the array object's arange and concatenate; hfft's facade hands it a plain view;
  `openblas.md` for the seam). Three 1-D kernels do the work: `DefaultFftEngine`'s `protected virtual` `C2CKernel` /
  `R2CKernel` / `C2RKernel`, each a call into `PocketFFTDriver.Execute` (`c2c`/`r2c`/`c2r`); every N-D/2-D form
  composes 1-D transforms over `_raw_fftnd`, and `hfft`/`ihfft` compose `irfft`/`rfft` with the conjugate ufunc and the
  norm swap. The strided all-but-axis driver (`PocketFFTDriver.cs`, a port of `_pocketfft_umath.cpp`) does `copy_input`
  (gather `min(nin, n)` strided elements, zero-pad) → `plan.Exec(buf, fct, dir)` → `copy_output` per lane, reading each
  operand's strides/offset (every layout works), with the FFTPACK half-complex packing (`R0,R1,I1,…`, I0 = 0, the even-n
  Nyquist term) where NumPy's `rfft_impl`/`irfft_loop` apply it. Engine files: `PocketFFT.Twiddle.cs`
  (`sincos_2pibyn`, `cmplx`, prime/cost/good_size), `.Complex.cs` (`cfftp` mixed radix, codelets 2/3/4/5/7/8/11 +
  generic), `.Real.cs` (`rfftp` radf/radb 2/3/4/5 + generic), `.Bluestein.cs` (`fftblue` for large-prime lengths),
  `.Plan.cs` (mixed radix when `largest_prime_factor(n)² ≤ n`, else a cost comparison with Bluestein, and a bounded
  64-entry plan cache that is bit-neutral: NumPy's build has `POCKETFFT_CACHE_SIZE == 0`, so caching only saves twiddle
  setup).
- Batched path: Linux/macOS NumPy runs any call covering ≥ VLEN lines through `pocketfft::c2c/r2c/c2r` (`general_nd` /
  `general_r2c` / `general_c2r`, VLEN lines per vector), which is why its n-D transforms were ~3× NumSharp's per-line
  port. NumSharp batches independent transforms of ≥ 2 lines on a host that accelerates `Vector<T>` (batch buffer ≤
  `MaxBatchBytes`, 64 MiB). It runs `Vector<T>.Count` lines at a time (4 doubles / 8 floats on AVX2) through `FftBatch<TS>`
  (`PocketFFT.Batch.{Lanes,Complex,Real,Bluestein,Plan}.cs`), the scalar engine's passes with each value a lane
  register. Bit-identical per line to the scalar engine: the same expressions, grouping and constants (`K(literal)` =
  the float engine's `(float)literal`), .NET never contracts to FMA, and every lane negation is `FftLanes.Neg` (a sign
  XOR, since `Vector<T>`'s `0 - x` loses -0.0). `BatchRange` checks the converted components and scale first.
  Exceptional and extreme values use scalar lines to preserve NaN payloads and signs, even though BitDiff tokenizes
  NaNs for fft ops. A supplied output must be dense and disjoint or an exact in-place complex transform. The
  single-signal broadcast path can still compute one transform and replicate it. A wrapper struct around
  `Vector<T>` defeated struct promotion and spent
  the JIT inline budget (3× slower than scalar). The codelets address rows through pointers set once per k block and
  broadcast each twiddle once, since RyuJIT otherwise recomputes `i + ido*(k + l1*m)` at every access (lea/imul/shl per
  load and store). The complex passes take the direction as a type (`PassN<D>`, `D` = `FftForward` / `FftBackward`
  through `IFftDirection`): RyuJIT never unswitches loops, so a `bool fwd` left a test-and-branch per rotation and
  twiddle product in every iteration (13 in radix 8) and spills at the joins; each pocketfft `PM` reads its two operands
  once (`PM(out, out, a, b)`; written inline the JIT loaded each row twice). The generic passes (`Passg`, and
  `RealGenericSums` shared by `Radfg` / `Radbg`) run the element loop OUTSIDE the term loop, two elements at a time:
  each element's sums stay in registers and each twiddle broadcast serves both (pocketfft's order loads and stores the
  sums per term group - the 316 = 4 × 79 pass has 4 elements per row, so that traffic was most of its time); each
  element still adds pocketfft's terms in pocketfft's groups and order, so the bits do not move. A generic pass reads
  its twiddle walk from `FftTermIndex` (one table per radix ≤ 256, built once; walked inline the wrap was a serial chain,
  or with a branch a mispredict, per term) and keeps its scalar tables on the stack. Every hard-coded codelet (complex
  and real) has an `ido == 1` loop that walks one input and one output pointer: with one element per block (every
  complex transform's last pass, every real forward transform's first) its rows sit at fixed offsets, where the general
  loop rebuilt 2N row pointers from `ido` per element (real radix 5 there: 1.85× faster). Against pocketfft compiled by
  g++ at the same two lanes: complex generic passes within ~1.1×, real ones ~1.2–1.35×, the hard-coded passes
  1.1–1.45×. Plans share their constants through `ICfftpData` / `IRfftpData` / `IFftblueData` and run batches
  through `IBatchedComplexPlan` / `IBatchedRealPlan`. Driver (`PocketFFTDriver.Batched*.cs`): gather → `ExecBatch` →
  scatter per collection; side-by-side lines (a C-ordered column pass) move in sweeps of up to 16 groups (≤ 256 KiB, a quarter of the Xeons' 1 MB L2) so
  each row read is one contiguous run (a column pass over an array larger than the caches is otherwise latency-bound);
  rows contiguous along the axis move by AVX 4×4 transposes (four lanes) or SSE2 / AdvSimd 2×2 transposes (two
  lanes: x64 without AVX2, every ARM64 host, whose 128-bit interleaved loads / stores the sweeps use too); anything
  else lane by lane, element-major; a lone group's
  odd-pass result may stay in the scratch (skips pass_all's copy back, the same bits). Thread-static test hooks:
  `DisableBatchedRun`, `DisableSweeps`, `DisableRowMovers`; counters `BatchedRuns`, `SideBySideSweeps`. Gate:
  `Fourier/np.fft.Batched.Test.cs` (engine and driver A/B, every layout choice).
- In-place N-D passes: without a caller `out`, a complex pass after the first writes into the previous pass's own result
  when its length keeps the shape (`DefaultFftEngine.InPlaceTarget`): NumPy's bytes and layout (its fresh output is
  `empty_like` of that intermediate), one array instead of one per pass, the caller's operand never written. Only when
  the engine's `C2CKernel` is the default: a provider that overrides it keeps receiving `out = null`
  (`FftSubEngineTests`).
- Layer-3 semantics (`DefaultFftEngine.RawFft.cs`, a port of `_pocketfft.py`): the norm factor `fct` (forward
  `None/backward → 1`, `ortho → 1/√n`, `forward → 1/n`; the inverse swaps direction FIRST, so `ifft` divides by n); `n <
  1` → `ValueError("Invalid number of FFT data points ({n}) specified.")`; `n` truncates/zero-pads; `rfft` output
  `n//2+1`; `irfft`/`hfft` default `n = 2*(m-1)`; the N-D `s`/`axes` cook (`s` without `axes` → the last `len(s)` axes,
  the `s[i] == -1` sentinel, `len(s) != len(axes)` → `ValueError("Shape and axes have different lengths.")`).
- Result layout (parity QA-48): `_raw_fft` allocates each 1-D pass's output with `empty_like(a, shape=..., dtype=...)`,
  order 'K', and `PocketFFTDriver.Execute` lays it out with `Shape.NewLikeLayout(a.Shape, 'K', outDims)` (NumPy's
  `PyArray_NewLikeArrayWithShape`): an F input gives an F spectrum (`fft(F (4,6), axis=1)` strides (16, 64)), a permuted
  input a spectrum permuted alike, a broadcast input an F one (its stride-0 axis ranks innermost), a C input C, and the
  N-D forms keep the order through every pass. The driver writes through each lane's output strides and the float32
  rounding pass walks any layout, so the layout costs no copy; the values do not depend on it. Gate:
  `Fourier/np.fft.ResultLayout.Test.cs`.
- Errors in NumPy's line order: the bad-`norm` message has no space after the first comma on a FORWARD transform but a
  space on the inverse/`hfft`/`ihfft` (`_swap_direction`'s KeyError path); an out-of-range axis is `IndexError("tuple
  index out of range")` when `n` is omitted (the `a.shape[axis]` subscript fires first) but `AxisError` when `n` is
  given; `rfft`/`ihfft` of a COMPLEX input is `TypeError("ufunc 'rfft_n_even'/'rfft_n_odd' not supported …")` (the ufunc
  chosen by input parity, raised only after n/norm/axis/out validate); a bad `out` is `ValueError("output array has wrong
  shape.")`. `out=` accepts a same_kind cast from the loop dtype (a refused one is `TypeError` with NumPy's
  `Cannot cast ufunc 'fft' output from …` text); the N-D forms thread `out` as NumPy 2.5 does (every pass of
  fft2/ifft2/fftn/ifftn/rfftn writes into it, irfftn only its last pass).
- Helpers: `fftfreq`/`rfftfreq` are float64 generators with NumPy's check order (divide by zero first, then `device`,
  then `fftfreq`'s negative length) and ONE integer signature, `long n` (NumPy's runtime `ValueError("n should be an
  integer")` for a float n is C#'s compile-time refusal: no overload takes one). `fftshift`/`ifftshift` take NumPy's
  int-or-tuple `axes` (`NDAxis?`, with the kept `int` / `int[]` forwards) and run NumPy's statements: the shift read from
  `x.shape[ax] // 2` per listed axis (`±`; Python's `IndexError "tuple index out of range"` for an axis past the rank,
  before anything rolls), then ONE `np.roll(x, shift, axes)` (repeats accumulate; `()` is a copy; a 0-d input is roll's
  `ValueError "not enough values to unpack (expected 2, got 0)"`, NumPy's own; a subclass operand gives a plain array:
  NumPy's `asarray`).
- `[Misaligned]` F1, dtype only: NumSharp has one complex type (complex128) and no complex64, so a float32/float16 input
  returns complex128/float64 where NumPy returns complex64/float32/float16. The VALUES are bit-identical, because
  NumSharp reproduces NumPy's per-loop precision: NumPy's fft ufuncs have a single (`Ff->F`/`ff->F`) and a double
  (`Dd->D`/`dd->D`) loop chosen by operand shape. A real float32/float16 input to fft/ifft/irfft promotes real →
  complex128 → the double loop, then rounds to the complex64/float32/float16 output (`PocketFFTDriver.RoundInPlace`);
  rfft of a float32 real input and fft/ifft/irfft of a complex64-precision N-D intermediate hit the SINGLE loop, but only
  when the norm factor is a float (ortho/forward: backward/None's int `fct = 1` resolves to the double loop). A
  single-precision pocketfft engine (`Fourier/PocketFFT.{Complex,Real,Bluestein,Plan}.Single.cs`, `CmplxF`,
  `TwiddleF.At`) serves those, gated in `PocketFFTDriver.Execute` on `floatPrec && !effNormUnity && (complex operand ||
  rfft-float32)`; the norm factor is computed in the input's real dtype (`FftFct`, `DefaultFftEngine.RawFft.cs`). The
  harness value-verifies these cells (it up-casts NumPy's complex64/float32/float16 and bit-compares:
  `FuzzCorpusTests.Kinds.FftFloatValuesMatch`).
- Gates: `Fuzz/corpus/fft.jsonl` (the n sweep includes the perfect squares 9/25/49/64/121/169, which reach every
  mixed-radix codelet's ido > 1 branch: pass3/5/7/8/11/passg), `OpRegistry`'s 16 transforms and 4 helpers,
  `gen_oracle.gen_fft`, `MisalignedRegistry` F1, and the `Fourier`-namespace unit tests (`FftSubEngineTests` for the
  sub-engine). Sources: `Fourier/np.fft.{cs,Standard,Real,Hermitian,Helper}.cs` (the facades),
  `Backends/Default/Fourier/DefaultFftEngine{,.Standard,.Real,.Hermitian,.Helper,.RawFft,.Kernels}.cs`,
  `Backends/FftEngine.cs`, `Fourier/PocketFFT*.cs`.
