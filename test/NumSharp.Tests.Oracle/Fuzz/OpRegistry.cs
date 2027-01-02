using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using NumSharp;

namespace NumSharp.Tests.Fuzz
{
    /// <summary>
    ///     Maps a corpus op-name to the NumSharp call that produces the operand result.
    ///     The matching NumPy call lives in test/oracle/gen_oracle.py; this is the C# side of that pair.
    ///     New op tiers (binary arith, comparison, unary, reductions, where/place) extend this switch.
    /// </summary>
    public static partial class OpRegistry
    {
        /// <summary>
        ///     Runs the NumSharp side of one corpus case: the call the op key names (the twin of gen_oracle.py's NumPy
        ///     call), with the case's params and operands. Namespaced keys go to their surfaces' dispatchers; a key this
        ///     switch does not know falls through to <c>ApplyExtended</c>.
        /// </summary>
        /// <param name="op">The corpus op key (<c>add</c>, <c>round_</c>, <c>ndarray.sum</c>, ...).</param>
        /// <param name="p">The case's params, as the generator wrote them.</param>
        /// <param name="ops">The case's operands, rebuilt from their descriptors (layouts included).</param>
        /// <returns>The single-array result the corpus compares against NumPy's.</returns>
        /// <exception cref="NotSupportedException">The op key (or one of its params, such as an rnd distribution) is not
        ///     wired in the registry.</exception>
        public static NDArray Apply(string op, IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops)
        {
            // Namespaced surfaces route to their own dispatchers (OpRegistry.Instance.cs): the
            // ndarray.* keys call INSTANCE methods on ops[0] (coverage plan §D — different code
            // paths from the np.* twins), the emath.* keys the np.emath scimath module (§A2/E5).
            if (op.StartsWith("ndarray.", StringComparison.Ordinal))
                return ApplyInstance(op.Substring("ndarray.".Length), p, ops);
            if (op.StartsWith("emath.", StringComparison.Ordinal))
                return ApplyEmath(op.Substring("emath.".Length), p, ops);
            // Every axis-taking function under one key, params.fn naming the NumPy spelling (OpRegistry.AxisArgs.cs).
            if (op == "axis_arg")
                return AxisArgFromCorpus(p, ops);
            // numpy.polynomial's series classes (OpRegistry.PolyClass.cs): "<module>.<Class>[.<member>]" keys, before the
            // module functions, whose keys share the module prefix.
            if (IsPolyClassOp(op))
                return PolyClassArray(op, p, ops);
            // numpy.polynomial submodules (OpRegistry.Polynomial.cs): module-qualified keys, plan D5.
            if (IsPolynomialOp(op))
                return ApplyPolynomial(op, p, ops);
            // numpy.matrix (OpRegistry.Matrix.cs): the constructor key "matrix" and the member keys "matrix.<name>".
            if (IsMatrixOp(op))
                return ApplyMatrix(op, p, ops);
            // A numpy.matrix operand of an ordinary key (the matrix-operand tiers): the keys whose entry below is
            // a C# operator go through the np.* function, which is what follows the run-time class.
            if (HasMatrixOperand(ops) && TryApplyFunctionForm(op, p, ops, out NDArray viaFunction))
                return viaFunction;

            switch (op)
            {
                case "astype":
                    return ops[0].astype(FuzzCorpus.DtypeToTC(p["dtype"].GetString()));

                // np.evaluate over the prefix-grammar tree in params.expr (OpRegistry.Evaluate.cs);
                // NumPy's unfused node-by-node chain is the oracle.
                case "evaluate":
                    return EvaluateFromCorpus(p, ops);

                // The array-OBJECT oracle (gen_viewflags_oracle.py, OpRegistry.ViewFlags.cs): the API params.fn names,
                // its result returned untouched so its memory facet (flags, strides, view / copy / identity) is NumSharp's.
                case "viewflags":
                    return ApplyViewFlags(p, ops);
                case "shapearg":
                    return ApplyShapeArg(p, ops);

                // Binary arithmetic (NEP50 promotion). NumPy is the oracle for the result dtype.
                // add / multiply also honour params.dtype, NumPy's dtype= keyword: it selects the LOOP,
                // so both inputs are cast into it. The nan_order tier uses it to gate which NaN that
                // cast loop returns (the two ops whose NaN choice depends on the loop); without the
                // key the operator path runs, unchanged.
                case "add":
                    return p.TryGetValue("dtype", out var addLoop)
                        ? np.add(ops[0], ops[1], dtype: FuzzCorpus.DtypeToTC(addLoop.GetString()))
                        : ops[0] + ops[1];
                case "subtract": return ops[0] - ops[1];
                case "multiply":
                    return p.TryGetValue("dtype", out var multiplyLoop)
                        ? np.multiply(ops[0], ops[1], dtype: FuzzCorpus.DtypeToTC(multiplyLoop.GetString()))
                        : ops[0] * ops[1];
                case "divide": return ops[0] / ops[1];
                case "floor_divide": return np.floor_divide(ops[0], ops[1]);
                case "mod": return np.mod(ops[0], ops[1]);
                case "fmod": return np.fmod(ops[0], ops[1]);
                case "gcd": return np.gcd(ops[0], ops[1]);
                case "lcm": return np.lcm(ops[0], ops[1]);
                case "power": return np.power(ops[0], ops[1]);
                case "float_power": return np.float_power(ops[0], ops[1]);

                // Unary.
                case "negative": return np.negative(ops[0]);
                case "abs": return np.abs(ops[0]);
                case "fabs": return np.fabs(ops[0]);
                case "sign": return np.sign(ops[0]);
                case "sqrt": return np.sqrt(ops[0]);
                case "cbrt": return np.cbrt(ops[0]);
                case "square": return np.square(ops[0]);
                case "reciprocal": return np.reciprocal(ops[0]);
                case "floor": return np.floor(ops[0]);
                case "ceil": return np.ceil(ops[0]);
                case "trunc": return np.trunc(ops[0]);
                case "rint": return np.rint(ops[0]);
                case "sin": return np.sin(ops[0]);
                case "cos": return np.cos(ops[0]);
                case "tan": return np.tan(ops[0]);
                case "exp": return np.exp(ops[0]);
                case "log": return np.log(ops[0]);

                // Unary stragglers (W3): transcendental / hyperbolic / inverse-trig / angle conv.
                case "exp2": return np.exp2(ops[0]);
                case "expm1": return np.expm1(ops[0]);
                case "log2": return np.log2(ops[0]);
                case "log10": return np.log10(ops[0]);
                case "log1p": return np.log1p(ops[0]);
                case "sinh": return np.sinh(ops[0]);
                case "cosh": return np.cosh(ops[0]);
                case "tanh": return np.tanh(ops[0]);
                case "arcsin": return np.arcsin(ops[0]);
                case "arccos": return np.arccos(ops[0]);
                case "arctan": return np.arctan(ops[0]);
                case "arcsinh": return np.arcsinh(ops[0]);
                case "asinh": return np.asinh(ops[0]);
                case "arccosh": return np.arccosh(ops[0]);
                case "acosh": return np.acosh(ops[0]);
                case "arctanh": return np.arctanh(ops[0]);
                case "atanh": return np.atanh(ops[0]);
                case "deg2rad": return np.deg2rad(ops[0]);
                case "rad2deg": return np.rad2deg(ops[0]);
                case "positive": return np.positive(ops[0]);
                case "spacing": return np.spacing(ops[0]);

                // sinc — sin(pi*x)/(pi*x); its own tier (real dtypes only, complex excluded). NumPy is the oracle.
                case "sinc": return np.sinc(ops[0]);
                case "i0": return np.i0(ops[0]);

                // Bitwise & shift (T9). Integer + bool dtypes; NumPy is the oracle.
                case "bitwise_and": return ops[0] & ops[1];
                case "bitwise_or": return ops[0] | ops[1];
                case "bitwise_xor": return ops[0] ^ ops[1];
                case "invert": return np.invert(ops[0]);
                case "bitwise_count": return np.bitwise_count(ops[0]);
                case "left_shift": return np.left_shift(ops[0], ops[1]);
                case "right_shift": return np.right_shift(ops[0], ops[1]);

                // Comparison -> bool result.
                case "equal": return ops[0] == ops[1];
                case "not_equal": return ops[0] != ops[1];
                case "less": return ops[0] < ops[1];
                case "greater": return ops[0] > ops[1];
                case "less_equal": return ops[0] <= ops[1];
                case "greater_equal": return ops[0] >= ops[1];

                // Shape manipulation (T7).
                case "ravel": return np.ravel(ops[0]);
                case "copy": return np.copy(ops[0]);
                case "resize": return np.resize(ops[0], new Shape(ParseLongArray(p["shape"])));
                case "transpose": return np.transpose(ops[0]);
                case "expand_dims": return np.expand_dims(ops[0], p["axis"].GetInt32());
                case "squeeze": return np.squeeze(ops[0]);
                case "roll": return np.roll(ops[0], p["shift"].GetInt32());
                case "repeat": return np.repeat(ops[0], p["repeats"].GetInt32());
                case "tile": return np.tile(ops[0], p["reps"].GetInt32());
                case "reshape": return np.reshape(ops[0], ParseIntArray(p["shape"]));
                case "swapaxes": return np.swapaxes(ops[0], p["a1"].GetInt32(), p["a2"].GetInt32());
                case "moveaxis": return np.moveaxis(ops[0], p["src"].GetInt32(), p["dst"].GetInt32());
                case "rot90": return np.rot90(ops[0], p["k"].GetInt32(),
                    p.ContainsKey("axes") ? ParseIntArray(p["axes"]) : null);
                // flip family + transpose aliases + trim_zeros. "axes" -> int[] overload, "axis" -> int overload.
                case "flip":
                    if (p.ContainsKey("axes")) return np.flip(ops[0], ParseIntArray(p["axes"]));
                    return p.ContainsKey("axis") ? np.flip(ops[0], p["axis"].GetInt32()) : np.flip(ops[0]);
                case "fliplr": return np.fliplr(ops[0]);
                case "flipud": return np.flipud(ops[0]);
                // ndarray.byteswap (no np.byteswap) — not-inplace returns a fresh byte-swapped copy.
                case "byteswap": return ops[0].byteswap();
                case "permute_dims": return np.permute_dims(ops[0],
                    p.ContainsKey("axes") ? ParseIntArray(p["axes"]) : null);
                case "matrix_transpose": return np.matrix_transpose(ops[0]);
                case "trim_zeros":
                    if (p.ContainsKey("axes")) return np.trim_zeros(ops[0], p["trim"].GetString(), ParseIntArray(p["axes"]));
                    return p.ContainsKey("axis")
                        ? np.trim_zeros(ops[0], p["trim"].GetString(), p["axis"].GetInt32())
                        : np.trim_zeros(ops[0], p["trim"].GetString());
                // packbits/unpackbits: dtype-agnostic bit transforms -> uint8. "axis" absent => axis=None
                // (flatten). unpackbits "count" is a nullable long. Bitorder defaults to "big".
                case "packbits":
                    return np.packbits(ops[0], ParseAxis(p),
                        p.ContainsKey("bitorder") ? p["bitorder"].GetString() : "big");
                case "unpackbits":
                    return np.unpackbits(ops[0], ParseAxis(p),
                        p.ContainsKey("count") ? p["count"].GetInt64() : (long?)null,
                        p.ContainsKey("bitorder") ? p["bitorder"].GetString() : "big");
                case "delete": return np.delete(ops[0], p["obj"].GetInt32(), p["axis"].GetInt32());
                case "atleast_1d": return np.atleast_1d(ops[0]);
                case "atleast_2d": return np.atleast_2d(ops[0]);
                case "atleast_3d": return np.atleast_3d(ops[0]);
                case "concatenate": return np.concatenate((ops[0], ops[1]), p["axis"].GetInt32());
                case "stack": return np.stack(new[] { ops[0], ops[1] }, p["axis"].GetInt32());
                case "hstack": return np.hstack(ops[0], ops[1]);
                case "vstack": return np.vstack(ops[0], ops[1]);
                case "dstack": return np.dstack(ops[0], ops[1]);
                case "pad": return np.pad(ops[0], p["pad_width"].GetInt32(), p["mode"].GetString());

                // Multi-output (T15): modf split into its two outputs (fractional / integral).
                // modf returns BOTH outputs; each corpus op tests one. Dispose the other so the
                // un-tested half isn't counted as an escape (it's the harness's choice, not a leak).
                case "modf_frac": { var (frac, whole) = np.modf(ops[0]); whole.Dispose(); return frac; }
                case "modf_int": { var (frac, whole) = np.modf(ops[0]); frac.Dispose(); return whole; }
                case "conjugate": return np.conjugate(ops[0]);
                case "conj": return np.conj(ops[0]);
                case "real": return np.real(ops[0]);
                case "imag": return np.imag(ops[0]);
                case "angle": return np.angle(ops[0]);
                case "angle_deg": return np.angle(ops[0], deg: true);
                // real_if_close: collapse a near-real complex array to its float64 real lane (or the
                // array unchanged). tol is the ONLY parameter; the collapse decision is whole-array.
                case "real_if_close": return np.real_if_close(ops[0], p["tol"].GetDouble());

                // Cumulative scans + finite differences (T11). An optional "dtype" param is the loop dtype (gen_scan_dtype:
                // NumPy casts the input to it and accumulates there).
                case "cumsum":
                    return np.cumsum(ops[0], ParseAxis(p),
                        p.TryGetValue("dtype", out var cumsumLoop) ? (DType)FuzzCorpus.DtypeToTC(cumsumLoop.GetString()) : null);
                case "cumprod":
                    return np.cumprod(ops[0], ParseAxis(p),
                        p.TryGetValue("dtype", out var cumprodLoop) ? (DType)FuzzCorpus.DtypeToTC(cumprodLoop.GetString()) : null);
                // NaN-aware cumulative scans (T11b, nanscan.jsonl): NaN treated as 0 (sum) / 1 (prod).
                case "nancumsum": return np.nancumsum(ops[0], ParseAxis(p));
                case "nancumprod": return np.nancumprod(ops[0], ParseAxis(p));
                case "diff": return np.diff(ops[0], p["n"].GetInt32(), p["axis"].GetInt32());
                // np.unwrap: period_is_int selects the integer-preserving overload (long period);
                // otherwise the float-period overload (with or without an explicit period). discont
                // is optional (null => period/2). axis is always present.
                case "unwrap":
                {
                    double? unwDiscont = p.TryGetValue("discont", out var pud) && pud.ValueKind != JsonValueKind.Null
                        ? pud.GetDouble() : (double?)null;
                    int unwAxis = p.TryGetValue("axis", out var pua) ? pua.GetInt32() : -1;
                    bool unwPeriodIsInt = p.TryGetValue("period_is_int", out var pupi) && pupi.GetBoolean();
                    if (unwPeriodIsInt)
                        return np.unwrap(ops[0], unwDiscont, unwAxis, period: p["period"].GetInt64());
                    if (p.TryGetValue("period", out var pup))
                        return np.unwrap(ops[0], unwDiscont, unwAxis, pup.GetDouble());
                    return np.unwrap(ops[0], unwDiscont, unwAxis);
                }
                // Composite trapezoidal integration (array/scalar result). A second operand is the
                // coordinate x (1-D or N-D, any layout); without one, dx/axis vary. A 1-D product
                // reduces to a 0-d scalar.
                case "trapezoid":
                    return np.trapezoid(ops[0], ops.Length > 1 ? ops[1] : null,
                                        p.ContainsKey("dx") ? p["dx"].GetDouble() : 1.0,
                                        p.ContainsKey("axis") ? p["axis"].GetInt32() : -1);

                // In-place out= aliasing (W11): the output buffer IS an input operand.
                case "maximum_out": np.maximum(ops[0], ops[1], ops[0]); return ops[0];
                case "minimum_out": np.minimum(ops[0], ops[1], ops[0]); return ops[0];
                case "clip_out": np.clip(ops[0], ops[1], ops[2], ops[0]); return ops[0];

                // np.put whose values (put_selfvals) or indices (put_selfidx) are a VIEW of the target: NumPy copies the
                // target first when either may share memory with it, so every value and index is the original's. Two
                // corpus operands cannot share a base, so the view is rebuilt here over the target's flat C view.
                case "put_selfvals": return PutIntoSelf(ops[0], p["vslice"].GetString(), p["mode"].GetString(),
                                                        (t, view, mode) => np.put(t, ops[1], view, mode));
                case "put_selfidx": return PutIntoSelf(ops[0], p["islice"].GetString(), p["mode"].GetString(),
                                                       (t, view, mode) => np.put(t, view, ops[1], mode));

                // Parameter sweep (W12): ddof=1 std/var, order='F' ravel.
                case "std_ddof": { var ax = ParseAxis(p); int dd = p["ddof"].GetInt32();
                    return ax.HasValue ? np.std(ops[0], ax.Value, keepdims: false, ddof: dd) : np.std(ops[0], keepdims: false, ddof: dd); }
                case "var_ddof": { var ax = ParseAxis(p); int dd = p["ddof"].GetInt32();
                    return ax.HasValue ? np.var(ops[0], ax.Value, keepdims: false, ddof: dd) : np.var(ops[0], keepdims: false, ddof: dd); }
                case "ravel_f": return np.ravel(ops[0], 'F');

                // Statistics (T12).
                // median/average/nanmedian carry a scalar "axis" OR — the multi-axis §C1 cells —
                // an "axes" int[] that binds NumSharp's tuple-axis (int[]) overloads.
                case "median":
                    return p.ContainsKey("axes")
                        ? np.median(ops[0], ParseIntArray(p["axes"]), keepdims: ParseKeepdims(p))
                        : np.median(ops[0], ParseAxis(p), keepdims: ParseKeepdims(p));
                case "average":
                    return p.ContainsKey("axes")
                        ? (NDArray)np.average(ops[0], ParseIntArray(p["axes"]), null, keepdims: ParseKeepdims(p))
                        : (NDArray)np.average(ops[0], ParseAxis(p), null, keepdims: ParseKeepdims(p));
                case "ptp": return np.ptp(ops[0], ParseAxis(p), null, ParseKeepdims(p));
                case "count_nonzero": return np.count_nonzero(ops[0], ParseAxis(p).Value, ParseKeepdims(p));
                case "percentile": return np.percentile(ops[0], p["q"].GetDouble(), ParseAxis(p),
                    keepdims: ParseKeepdims(p));
                case "quantile": return np.quantile(ops[0], p["q"].GetDouble(), ParseAxis(p),
                    keepdims: ParseKeepdims(p));
                case "clip": return np.clip(ops[0], ops[1], ops[2]);
                // np.clip with Python-int bounds (gen_oracle.py gen_clip_pyint): _methods._clip's drop rule and
                // NEP 50 packing. The bounds ride as PARAMS and are passed as C# integer literals (PyIntLiteral),
                // which is how a caller writes np.clip(a, -1, 256). An optional 2nd operand is the out= buffer,
                // returned as-is like NumPy's out.
                case "clip_pyint":
                    return np.clip(ops[0], PyIntLiteral(p["lo"]), PyIntLiteral(p["hi"]),
                                   ops.Length > 1 ? ops[1] : null,
                                   p.TryGetValue("dtype", out var cpd) ? (DType)FuzzCorpus.DtypeToTC(cpd.GetString()) : null);
                case "interp":
                {
                    // The fills are Python floats in the corpus: a C# double converts to NumPy's Python-float operand.
                    NDArray left = p.TryGetValue("left", out var pil) ? pil.GetDouble() : null;
                    NDArray right = p.TryGetValue("right", out var pir) ? pir.GetDouble() : null;
                    double? period = p.TryGetValue("period", out var pip2) ? pip2.GetDouble() : (double?)null;
                    return np.interp(ops[0], ops[1], ops[2], left, right, period);
                }

                // Logic & element-wise extrema (T13).
                case "isnan": return np.isnan(ops[0]);
                case "isinf": return np.isinf(ops[0]);
                case "isfinite": return np.isfinite(ops[0]);
                case "signbit": return np.signbit(ops[0]);
                case "maximum": return np.maximum(ops[0], ops[1]);
                case "minimum": return np.minimum(ops[0], ops[1]);
                case "fmax": return np.fmax(ops[0], ops[1]);
                case "fmin": return np.fmin(ops[0], ops[1]);
                case "isclose":
                case "allclose":
                {
                    double rtol = p.TryGetValue("rtol", out var rt) ? rt.GetDouble() : 1e-5;
                    double atol = p.TryGetValue("atol", out var at) ? at.GetDouble() : 1e-8;
                    bool equalNan = p.TryGetValue("equal_nan", out var nan) && nan.GetBoolean();
                    if (op == "isclose") return np.isclose(ops[0], ops[1], rtol, atol, equalNan);
                    return NDArray.Scalar(np.allclose(ops[0], ops[1], rtol, atol, equalNan));
                }

                // Group A Batch 1: boolean logic + binary arctan2.
                case "logical_and": return np.logical_and(ops[0], ops[1]);
                case "logical_or": return np.logical_or(ops[0], ops[1]);
                case "logical_xor": return np.logical_xor(ops[0], ops[1]);
                case "logical_not": return np.logical_not(ops[0]);
                case "arctan2": return np.arctan2(ops[0], ops[1]);
                case "logaddexp": return np.logaddexp(ops[0], ops[1]);
                case "logaddexp2": return np.logaddexp2(ops[0], ops[1]);
                case "nextafter": return np.nextafter(ops[0], ops[1]);
                case "copysign": return np.copysign(ops[0], ops[1]);
                case "hypot": return np.hypot(ops[0], ops[1]);
                case "heaviside": return np.heaviside(ops[0], ops[1]);
                // np.ldexp(x1, x2) = x1 * 2^x2 (single-array, 2-operand; result is x1's float tier).
                case "ldexp": return np.ldexp(ops[0], ops[1]);

                // Group A Batch 3: predicates + whole-array bool reductions (wrapped to 0-D bool).
                case "iscomplex": return np.iscomplex(ops[0]);
                case "isreal": return np.isreal(ops[0]);
                case "array_equal": return NDArray.Scalar(np.array_equal(ops[0], ops[1],
                    p.TryGetValue("equal_nan", out var equalNaN) && equalNaN.GetBoolean()));

                // Selection.
                case "where": return np.where(ops[0], ops[1], ops[2]);
                case "place": np.place(ops[0], ops[1], ops[2]); return ops[0]; // mutates arr; result IS arr
                case "putmask": np.putmask(ops[0], ops[1], ops[2]); return ops[0]; // mutates arr; result IS arr

                // select — operands are [cond0..cond_{nc-1}, choice0..choice_{nc-1}, default];
                // params "nc" gives the condition count. Choices are strong NDArrays here
                // (weak-scalar dtype resolution is covered by unit tests, not the corpus).
                case "select":
                {
                    int nc = p["nc"].GetInt32();
                    var conds = new NDArray[nc];
                    var choices = new object[nc];
                    for (int i = 0; i < nc; i++) { conds[i] = ops[i]; choices[i] = ops[nc + i]; }
                    return np.select(conds, choices, ops[2 * nc]);
                }

                // piecewise — operands are [x, cond0..cond_{nc-1}]; "nc" gives the condition count and
                // "funcs" the SCALAR funclist (length nc or nc+1). Only constant (scalar) funcs ride the
                // corpus (callables & weak-scalar edges are unit-tested); the ints stay in [0,255] so
                // they are in-range for every dtype, cast into x's dtype by piecewise.
                case "piecewise":
                {
                    int nc = p["nc"].GetInt32();
                    var conds = new NDArray[nc];
                    for (int i = 0; i < nc; i++) conds[i] = ops[1 + i];
                    var fjson = p["funcs"];
                    var funcs = new object[fjson.GetArrayLength()];
                    int fi = 0;
                    foreach (var fv in fjson.EnumerateArray()) funcs[fi++] = fv.GetInt32();
                    return np.piecewise(ops[0], conds, funcs);
                }

                // choose — operands are [index, choice0..choice_{nc-1}]; params "nc" gives the choice
                // count and "mode" the clip mode (default raise). Choices are strong NDArrays here
                // (weak-scalar dtype resolution is covered by unit tests, not the corpus).
                case "choose":
                {
                    int nc = p["nc"].GetInt32();
                    var choices = new NDArray[nc];
                    for (int i = 0; i < nc; i++) choices[i] = ops[1 + i];
                    string mode = p.TryGetValue("mode", out var cm) ? cm.GetString() : "raise";
                    return np.choose(ops[0], choices, null, mode);
                }

                // W15 copyto: cross-dtype / strided-dst / scalar-broadcast-src. dst (ops[0]) is mutated
                // in place and IS the result; casting rule comes from params (default same_kind).
                case "copyto":
                    np.copyto(ops[0], ops[1], p.TryGetValue("casting", out var cast) ? cast.GetString() : "same_kind");
                    return ops[0];

                // W15 copyto OVERLAP: dst and src are two views of ONE buffer (operand 0). Rebuild both
                // from params so they genuinely alias, exercising NumPy's COPY_IF_OVERLAP path.
                case "copyto_overlap":
                {
                    var storage = ops[0].Storage;
                    long bufSize = ops[0].size;
                    var dst = new NDArray(storage, ShapeFrom(p["dst"], bufSize));
                    using var src = new NDArray(storage, ShapeFrom(p["src"], bufSize));
                    np.copyto(dst, src);
                    return dst;
                }

                // np.copyto as NumPy's array_copyto (copyto_full.jsonl): where= masks, layouts, overlap, C# literal
                // sources and errors; the result is the destination's whole buffer (OpRegistry.Copyto.cs).
                case "copyto_full":
                    return ApplyCopytoFull(p, ops);

                // NEP 50 weak Python scalars (weak_scalar.jsonl): comparisons and binary ufuncs with one operand given as
                // the C# literal NumPy's Python scalar maps to, and empty-operand broadcasts (OpRegistry.WeakScalar.cs).
                case "weak_scalar":
                    return ApplyWeakScalar(p, ops);

                // np.power / np.float_power and NumPy's zero-exponent-step fast path (power_fast.jsonl): exponent kinds,
                // out= / where= / dtype=, buffer sizes; an out case returns the out's whole buffer (OpRegistry.PowerFast.cs).
                case "power_fast":
                    return ApplyPowerFast(p, ops);

                // Sorting / searching (T14). NumPy 2.5's keyword-only stable= / descending= (gen_sort_descending's cases)
                // take the keyword entry points, an axis of JSON null the flattening; every other case keeps its call.
                case "argsort":
                    return p.ContainsKey("descending") || p.ContainsKey("stable")
                        ? np.argsort(ops[0], ParseAxis(p), stable: VfOptBool(p, "stable"), descending: VfOptBool(p, "descending"))
                        : ApplyArgsort(ops[0], p["axis"].GetInt32());
                case "sort":                                                        // Group A B2: value sort
                    return p.ContainsKey("descending") || p.ContainsKey("stable")
                        ? np.sort(ops[0], ParseAxis(p), stable: VfOptBool(p, "stable"), descending: VfOptBool(p, "descending"))
                        : np.sort(ops[0], p["axis"].GetInt32());
                case "searchsorted": return np.searchsorted(ops[0], ops[1], p["side"].GetString(),
                                                             ops.Length >= 3 ? ops[2] : null);   // ops[2] = optional sorter
                case "digitize": return np.digitize(ops[0], ops[1], p["right"].GetBoolean()); // searchsorted + monotonicity
                case "nonzero": return np.nonzero(ops[0])[0]; // 1-D: single int64 index array
                case "bincount": // count (1 operand) or weighted sum (2 operands); minlength always recorded
                    return ops.Length >= 2
                        ? np.bincount(ops[0], ops[1], p["minlength"].GetInt32())
                        : np.bincount(ops[0], null, p["minlength"].GetInt32());
                case "flatnonzero": return np.flatnonzero(ops[0]);                  // Group A B3
                case "argwhere": return np.argwhere(ops[0]);                        // Group A B3
                case "unique": return np.unique(ops[0]);                            // Group A B3
                case "unique_values": return np.unique_values(ops[0]);

                // G12 (issue #623): partition/argpartition ride the DERIVED kth-values compare —
                // the corpus stores take(partition(a, ks), ks) because the arrangement between kth
                // anchors is introselect-implementation-specific on BOTH sides (only the kth values
                // and the two-sided invariant are contractual; the invariant is unit-test-pinned).
                case "partition":
                {
                    // Multi-step DERIVATION of the tested value: partition, then gather the kth
                    // positions. `part` and the kth index array are the harness's own
                    // intermediates (not np.partition's) — dispose them so the scope audit
                    // measures the LIBRARY op's cleanliness, not this composition's litter.
                    var ks = ParseIntArray(p["kth"]);
                    int? ax = ParseAxis(p);
                    using var part = np.partition(ops[0], ks, ax);
                    using var ksArr = np.array(ks);
                    if (ax is null)
                        return np.take(part, ksArr);
                    int axv = ax.Value < 0 ? ax.Value + part.ndim : ax.Value;
                    return np.take(part, ksArr, axv);
                }
                case "argpartition":
                {
                    var ks = ParseIntArray(p["kth"]);
                    int? ax = ParseAxis(p);
                    using var ksArr = np.array(ks);
                    if (ax is null)
                    {
                        using var g0 = np.argpartition(ops[0], ks, null);
                        using var flat = ops[0].ravel();
                        using var picked = np.take(flat, g0);
                        return np.take(picked, ksArr);
                    }
                    using var g = np.argpartition(ops[0], ks, ax.Value);
                    using var vals = np.take_along_axis(ops[0], g, ax.Value);
                    int axv = ax.Value < 0 ? ax.Value + vals.ndim : ax.Value;
                    return np.take(vals, ksArr, axv);
                }
                case "lexsort": return np.lexsort(ops, p["axis"].GetInt32());       // all operands are keys
                case "sort_complex": return np.sort_complex(ops[0]);

                // Group A Batches 4-6: shape / selection / convolve / split.
                case "flatten": return ops[0].flatten();
                case "rollaxis": return np.rollaxis(ops[0], p["axis"].GetInt32(), p["start"].GetInt32());
                case "take": return np.take(ops[0], ops[1], p["axis"].GetInt32(),
                    mode: p.TryGetValue("mode", out var takeMode) ? takeMode.GetString() : "raise");
                case "take_along_axis":
                {
                    var axEl = p["axis"];
                    int? tlaAx = axEl.ValueKind == JsonValueKind.Null ? (int?)null : axEl.GetInt32();
                    return np.take_along_axis(ops[0], ops[1], tlaAx);
                }
                case "put_along_axis":
                {
                    var axEl = p["axis"];
                    int? plaAx = axEl.ValueKind == JsonValueKind.Null ? (int?)null : axEl.GetInt32();
                    np.put_along_axis(ops[0], ops[1], ops[2], plaAx);
                    return ops[0]; // mutates ops[0] (arr) in place, IS the result
                }
                case "compress": return np.compress(ops[0], ops[1], p["axis"].GetInt32());
                case "extract": return np.extract(ops[0], ops[1]);
                case "convolve": return np.convolve(ops[0], ops[1], p["mode"].GetString());
                case "correlate": return np.correlate(ops[0], ops[1], p["mode"].GetString());
                case "append": return p.ContainsKey("axis")
                    ? np.append(ops[0], ops[1], p["axis"].GetInt32())
                    : np.append(ops[0], ops[1]);
                case "insert": return np.insert(ops[0], p["obj"].GetInt32(), ops[1], p["axis"].GetInt32());
                case "column_stack": return np.column_stack(ops);
                case "block":
                case "block_2x2": return np.block(new object[]
                {
                    new object[] { ops[0], ops[1] },
                    new object[] { ops[2], ops[3] },
                });
                case "broadcast_to": return np.broadcast_to(ops[0], new Shape(ParseLongArray(p["shape"])));
                case "split": return PickAndDisposeRest(np.split(ops[0], p["sections"].GetInt32(), p["axis"].GetInt32()), p["piece"].GetInt32());
                case "hsplit": return PickAndDisposeRest(np.hsplit(ops[0], p["sections"].GetInt32()), p["piece"].GetInt32());
                case "vsplit": return PickAndDisposeRest(np.vsplit(ops[0], p["sections"].GetInt32()), p["piece"].GetInt32());
                case "dsplit": return PickAndDisposeRest(np.dsplit(ops[0], p["sections"].GetInt32()), p["piece"].GetInt32());
                case "put": np.put(ops[0], ops[1], ops[2],
                    mode: p.TryGetValue("mode", out var putMode) ? putMode.GetString() : "raise");
                    return ops[0]; // mutates ops[0], IS the result
                case "ravel_multi_index":
                    return np.ravel_multi_index(new[] { ops[0], ops[1] }, ParseIntArray(p["dims"]),
                        p.TryGetValue("mode", out var rmiMode) ? rmiMode.GetString() : "raise",
                        p.TryGetValue("order", out var rmiOrder) ? rmiOrder.GetString()[0] : 'C');
                case "unravel_index":
                    return PickAndDisposeRest(np.unravel_index(ops[0], ParseIntArray(p["shape"]),
                        p.TryGetValue("order", out var uriOrder) ? uriOrder.GetString()[0] : 'C'), p["piece"].GetInt32());

                // ---- isin / set operations (arraysetops). ops[0]=element/ar1, ops[1]=test/ar2.
                // Value-dependent membership: fixtures overlap so each op bites. intersect1d's
                // return_indices (a tuple) is unit-tested, not corpus-gated (single-array here).
                case "isin": return np.isin(ops[0], ops[1],
                    assume_unique: p.ContainsKey("assume_unique") && p["assume_unique"].GetBoolean(),
                    invert: p.ContainsKey("invert") && p["invert"].GetBoolean(),
                    kind: p.TryGetValue("kind", out var isinKind) ? isinKind.GetString() : null);
                case "union1d": return np.union1d(ops[0], ops[1]);
                case "intersect1d": return (NDArray)np.intersect1d(ops[0], ops[1],
                    p.ContainsKey("assume_unique") && p["assume_unique"].GetBoolean());
                case "setxor1d": return np.setxor1d(ops[0], ops[1],
                    p.ContainsKey("assume_unique") && p["assume_unique"].GetBoolean());
                case "setdiff1d": return np.setdiff1d(ops[0], ops[1],
                    p.ContainsKey("assume_unique") && p["assume_unique"].GetBoolean());

                // Linear algebra (T8). NumPy is the oracle for value, result dtype, and broadcast shape.
                case "matmul": return np.matmul(ops[0], ops[1]);
                case "dot": return np.dot(ops[0], ops[1]);
                case "outer": return np.outer(ops[0], ops[1]);
                case "kron": return np.kron(ops[0], ops[1]);

                // CBLAS product family (products tier): first VALUE gate for these — previously
                // only their error contracts were tested. vecdot's axis/keepdims params select
                // the overload; tensordot's "axes" (int) vs "axesA"/"axesB" (lists) mirror
                // NumPy's two call forms; multi_dot consumes ALL operands as the chain.
                case "inner": return np.inner(ops[0], ops[1]);
                case "vdot": return np.vdot(ops[0], ops[1]);
                // vecdot MUST pass axis BY NAME: np.vecdot is the ufunc kwargs form (out, axes,
                // axis?, keepdims) — a positional int would implicitly convert to NDArray and
                // bind `out` (the tier caught exactly that). The int-axis positional form is
                // np.linalg.vecdot (Array-API), not this one.
                case "vecdot":
                    return p.ContainsKey("keepdims")
                        ? np.vecdot(ops[0], ops[1], keepdims: p["keepdims"].GetBoolean())
                        : np.vecdot(ops[0], ops[1], axis: p.TryGetValue("axis", out var vdax) ? vdax.GetInt32() : -1);
                case "matvec": return np.matvec(ops[0], ops[1]);
                case "vecmat": return np.vecmat(ops[0], ops[1]);
                case "tensordot":
                    return p.ContainsKey("axesA")
                        ? np.tensordot(ops[0], ops[1], (ParseIntArray(p["axesA"]), ParseIntArray(p["axesB"])))
                        : np.tensordot(ops[0], ops[1], p["axes"].GetInt32());
                case "multi_dot": return np.linalg.multi_dot(ops);
                case "matrix_power": return np.linalg.matrix_power(ops[0], p["n"].GetInt32());
                case "vector_norm":
                    return p["axis"].ValueKind == JsonValueKind.Null
                        ? np.linalg.vector_norm(ops[0], axis: null, keepdims: p["keepdims"].GetBoolean())
                        : np.linalg.vector_norm(ops[0], p["axis"].GetInt32(), p["keepdims"].GetBoolean());
                case "matrix_norm":
                    return np.linalg.matrix_norm(ops[0], p["keepdims"].GetBoolean(), ParseOrd(p["ord"]));

                // A matrix times its OWN transpose — the syrk shortcut both of NumPy's matrix
                // -product dispatchers take when the two operands share a data pointer. The
                // corpus gives every operand its own buffer, so the self-product cannot be
                // expressed as two operands: the op name carries the transpose and the product
                // is formed here from the single stored operand (matmul_parity tier).
                case "dot_aat": { using var own = ops[0].T; return np.dot(ops[0], own); }
                case "dot_ata": { using var own = ops[0].T; return np.dot(own, ops[0]); }
                case "matmul_aat": { using var own = ops[0].T; return np.matmul(ops[0], own); }
                case "matmul_ata": { using var own = ops[0].T; return np.matmul(own, ops[0]); }
                case "trace": return np.trace(ops[0]);                              // Group A
                case "diagonal": return np.diagonal(ops[0]);                        // Group A

                // ---- LAPACK factorisation family (linalg_parity tier; ARRAY results) ----
                // Computable ONLY through NumSharp.Interop.OpenBLAS — the host-pinned gate
                // enables that backend before replay, then Disable()s. Tuple results
                // (svd/eig/eigh/qr) live in OpRegistry.Kinds.cs::ApplyTuple. Every param
                // here pairs 1:1 with gen_oracle.py::gen_linalg_parity.
                case "cholesky":
                    return np.linalg.cholesky(ops[0], p.TryGetValue("upper", out var chu) && chu.GetBoolean());
                case "eigvals": return np.linalg.eigvals(ops[0]);
                case "eigvalsh": return np.linalg.eigvalsh(ops[0], ParseUplo(p));
                case "svdvals": return np.linalg.svdvals(ops[0]);
                case "pinv":
                    return p.ContainsKey("rcond")
                        ? np.linalg.pinv(ops[0], rcond: p["rcond"].GetDouble())
                        : np.linalg.pinv(ops[0]);
                case "matrix_rank":
                    if (p.ContainsKey("tol")) return np.linalg.matrix_rank(ops[0], tol: p["tol"].GetDouble());
                    if (p.ContainsKey("rtol")) return np.linalg.matrix_rank(ops[0], rtol: p["rtol"].GetDouble());
                    return np.linalg.matrix_rank(ops[0]);
                case "cond":                                                        // None / an int order / 'fro'
                    return p.ContainsKey("p") ? np.linalg.cond(ops[0], ParseOrd(p["p"])) : np.linalg.cond(ops[0]);
                case "norm":                                                        // matrix orders 2/-2/'nuc'
                    return p.ContainsKey("axis")
                        ? np.linalg.norm(ops[0], ParseOrd(p["ord"]), ParseIntArray(p["axis"]),
                                         p.TryGetValue("keepdims", out var nkd) && nkd.GetBoolean())
                        : np.linalg.norm(ops[0], ParseOrd(p["ord"]));
                // svd(compute_uv=false) -> just S; the (U,S,Vh) tuple form is in ApplyTuple.
                case "svd": return np.linalg.svd(ops[0], full_matrices: p["full_matrices"].GetBoolean(), compute_uv: false).S;
                // qr(mode='r') -> just R, and the deprecated mode='economic' -> the packed matrix alone (NumPy returns
                // one array; NumSharp's tuple carries it in the Q slot); reduced/complete/raw tuples are in ApplyTuple.
                case "qr":
                    return p.TryGetValue("mode", out var qrm) && qrm.GetString() == "economic"
                        ? np.linalg.qr(ops[0], "economic").Q
                        : np.linalg.qr(ops[0], "r").R;

                // ---- LU-factorisation family (linalg_parity tier; ARRAY results) --------
                // solve/inv/det/tensorinv/tensorsolve reach getrf/gesv (deterministic partial
                // pivoting -> byte-reproducible, no eigenvector-phase ambiguity). slogdet's
                // (sign, logabsdet) TUPLE is in OpRegistry.Kinds.cs::ApplyTuple. `det` of a
                // single matrix is a 0-D scalar; a stack is 1-D. Params pair 1:1 with
                // gen_oracle.py::gen_linalg_parity's LU-factorisation block.
                case "inv": return np.linalg.inv(ops[0]);
                case "det": return np.linalg.det(ops[0]);
                case "solve": return np.linalg.solve(ops[0], ops[1]);
                case "tensorinv":
                    return np.linalg.tensorinv(ops[0], p.TryGetValue("ind", out var tiv) ? tiv.GetInt32() : 2);
                case "tensorsolve":
                    return p.ContainsKey("axes")
                        ? np.linalg.tensorsolve(ops[0], ops[1], ParseIntArray(p["axes"]))
                        : np.linalg.tensorsolve(ops[0], ops[1]);

                // ---- cross / cov / corrcoef (products tier: dot-based value gate) ----------
                // cross is multiply-subtract (no reduction) -> portable. cov/corrcoef are
                // normalized dot products -> byte-exact for the small operands here. A SECOND
                // operand is cov/corrcoef's `y` variable (keyed off the operand count).
                case "cross":
                    return p.ContainsKey("axisa")
                        ? np.cross(ops[0], ops[1], axisa: p["axisa"].GetInt32(),
                                   axisb: p["axisb"].GetInt32(), axisc: p["axisc"].GetInt32())
                        : np.cross(ops[0], ops[1]);
                case "cov":
                    return np.cov(ops[0], ops.Length > 1 ? ops[1] : null,
                                  rowvar: !p.TryGetValue("rowvar", out var cvr) || cvr.GetBoolean(),
                                  bias: p.TryGetValue("bias", out var cvb) && cvb.GetBoolean(),
                                  ddof: p.TryGetValue("ddof", out var cvd) ? cvd.GetInt32() : (int?)null);
                case "corrcoef":
                    return np.corrcoef(ops[0], ops.Length > 1 ? ops[1] : null,
                                       rowvar: !p.TryGetValue("rowvar", out var ccr) || ccr.GetBoolean());

                // ---- einsum (portable small-exact; float/int contractions + the view path) --
                case "einsum": return np.einsum(p["subscripts"].GetString(), ops);

                // ---- polynomial family --------------------------------------------------
                // Pure/portable (poly.jsonl): polyval/vander/polyder/polyint/polyadd/polysub/
                // polymul/poly1d, and poly of a 1-D root sequence. Backend (linalg_parity):
                // roots (eigvals), polyfit (lstsq), poly of a 2-D matrix (eigvals) — `poly`
                // dispatches on the operand rank inside np.poly, so ONE case serves both.
                case "poly": return np.poly(ops[0]);
                case "roots": return np.roots(ops[0]);
                case "polyfit": return np.polyfit(ops[0], ops[1], p["deg"].GetInt32()).coeffs;
                case "polyval": return np.polyval(ops[0], ops[1]);
                case "vander":
                    return np.vander(ops[0],
                                     p.TryGetValue("N", out var vN) ? vN.GetInt32() : (int?)null,
                                     p.TryGetValue("increasing", out var vI) && vI.GetBoolean());
                case "polyder": return np.polyder(ops[0], p.TryGetValue("m", out var pdm) ? pdm.GetInt32() : 1);
                case "polyint":
                    return p.ContainsKey("k")
                        ? np.polyint(ops[0], p.TryGetValue("m", out var pim) ? pim.GetInt32() : 1, p["k"].GetDouble())
                        : np.polyint(ops[0], p.TryGetValue("m", out var pim2) ? pim2.GetInt32() : 1);
                case "polyadd": return np.polyadd(ops[0], ops[1]);
                case "polysub": return np.polysub(ops[0], ops[1]);
                case "polymul": return np.polymul(ops[0], ops[1]);
                case "poly1d_coeffs": return new poly1d(ops[0]).coeffs;
                case "poly1d_fromroots": return new poly1d(ops[0], r: true).coeffs;

                // ---- deterministic creation --------------------------------------------
                case "arange": return np.arange(p["start"].GetDouble(), p["stop"].GetDouble(),
                    p["step"].GetDouble(), FuzzCorpus.DtypeToTC(p["dtype"].GetString()));
                // np.arange as NumPy's PyArray_ArangeObj (arange_full.jsonl): float / int ramps, the length's edges, errors.
                case "arange_full": return ApplyArangeFull(p);
                case "linspace": return np.linspace(p["start"].GetDouble(), p["stop"].GetDouble(),
                    p["num"].GetInt32(), p["endpoint"].GetBoolean(),
                    FuzzCorpus.DtypeToTC(p["dtype"].GetString()));
                // np.linspace over array_like ends (each end an operand, 0-d for a NumPy scalar: strong).
                case "linspace_arrays":
                    return np.linspace(ops[0], ops[1], p["num"].GetInt64(), p["endpoint"].GetBoolean(),
                        LinspaceDtype(p), p["axis"].GetInt32());
                // A weak Python-float start against an array stop: the harness holds the C# number's 0-d array (the
                // implicit conversion NumPy's Python float stands for) so the leak gate sees only the library's arrays.
                case "linspace_weak":
                {
                    using NDArray start = p["start"].GetDouble();
                    return np.linspace(start, ops[0], p["num"].GetInt64(), p["endpoint"].GetBoolean(),
                        LinspaceDtype(p), p["axis"].GetInt32());
                }
                case "logspace": return np.logspace(p["start"].GetDouble(), p["stop"].GetDouble(),
                    p["num"].GetInt32(), p["endpoint"].GetBoolean(), p["base"].GetDouble(),
                    FuzzCorpus.DtypeToTC(p["dtype"].GetString()));
                case "geomspace": return np.geomspace(p["start"].GetDouble(), p["stop"].GetDouble(),
                    p["num"].GetInt32(), p["endpoint"].GetBoolean(),
                    FuzzCorpus.DtypeToTC(p["dtype"].GetString()));
                case "zeros": return np.zeros(new Shape(ParseLongArray(p["shape"])),
                    FuzzCorpus.DtypeToTC(p["dtype"].GetString()));
                case "ones": return np.ones(new Shape(ParseLongArray(p["shape"])),
                    FuzzCorpus.DtypeToTC(p["dtype"].GetString()));
                case "full": return np.full(new Shape(ParseLongArray(p["shape"])), p["fill"].GetInt32(),
                    FuzzCorpus.DtypeToTC(p["dtype"].GetString()));
                case "empty":
                {
                    var result = np.empty(new Shape(ParseLongArray(p["shape"])),
                                          FuzzCorpus.DtypeToTC(p["dtype"].GetString()));
                    result.fill(0);
                    return result;
                }
                case "eye": return np.eye(p["n"].GetInt32(), p["m"].GetInt32(), p["k"].GetInt32(),
                    FuzzCorpus.DtypeToTC(p["dtype"].GetString()).AsType(), p["order"].GetString()[0]);
                case "identity": return np.identity(p["n"].GetInt32(),
                    FuzzCorpus.DtypeToTC(p["dtype"].GetString()).AsType());
                case "zeros_like": return np.zeros_like(ops[0]);
                case "ones_like": return np.ones_like(ops[0]);
                case "full_like": return np.full_like(ops[0], p["fill"].GetInt32());
                case "empty_like":
                {
                    var result = np.empty_like(ops[0]);
                    result.fill(0);
                    return result;
                }
                case "indices": return (NDArray)np.indices(ParseIntArray(p["dimensions"]),
                    FuzzCorpus.DtypeToTC(p["dtype"].GetString()));
                // np.ndarray(shape, dtype, buffer, offset, strides, order): OpRegistry.Ndarray.cs.
                case "ndarray": return NdarrayCtor(p, ops);

                // ---- array conversion -------------------------------------------------
                case "array": return np.array(ops[0]);
                case "asarray": return np.asarray(ops[0]);
                case "asanyarray": return np.asanyarray(ops[0]);
                case "ascontiguousarray": return np.ascontiguousarray(ops[0]);
                case "asfortranarray": return np.asfortranarray(ops[0]);
                case "asarray_chkfinite": return np.asarray_chkfinite(ops[0]);
                // np.asmatrix(data, dtype): an operand, or (matrix tier) a literal in params.text.
                case "asmatrix":
                {
                    DType asDtype = p.TryGetValue("dtype", out var asDt) ? FuzzCorpus.DtypeToTC(asDt.GetString()) : null;
                    return p.TryGetValue("text", out var asText)
                        ? np.asmatrix(asText.GetString(), asDtype)
                        : np.asmatrix(ops[0], asDtype);
                }
                case "require": return np.require(ops[0], requirements:
                    p["requirements"].EnumerateArray().Select(x => x.GetString()).ToArray());
                case "frombuffer": return np.frombuffer(FuzzCorpus.ResultBytes(ops[0]),
                    FuzzCorpus.DtypeToTC(p["dtype"].GetString()), p["count"].GetInt64(),
                    p["offset"].GetInt64());
                case "fromstring": return np.fromstring(p["text"].GetString(),
                    FuzzCorpus.DtypeToTC(p["dtype"].GetString()), p["count"].GetInt32(),
                    p["sep"].GetString());
                case "fromfile":
                {
                    using var stream = new MemoryStream(FuzzCorpus.ResultBytes(ops[0]), writable: false);
                    return np.fromfile(stream, FuzzCorpus.DtypeToTC(p["dtype"].GetString()),
                                       p["count"].GetInt32(), p["sep"].GetString(),
                                       p["offset"].GetInt64());
                }
                case "loadtxt":
                {
                    using var reader = new StringReader(p["text"].GetString());
                    return np.loadtxt(reader, FuzzCorpus.DtypeToTC(p["dtype"].GetString()),
                                      delimiter: p["delimiter"].GetString());
                }

                // ---- diag / tri family ----------------------------------------------------
                // `tri` is a pure generator: ops[0] is a 1-element carrier whose dtype selects
                // tri's dtype (the corpus loops dtype through it), N/M/k come from params.
                case "tri":
                    return np.tri(p["N"].GetInt32(),
                                  p["M"].ValueKind == JsonValueKind.Null ? (int?)null : p["M"].GetInt32(),
                                  p["k"].GetInt32(), ops[0].typecode);
                case "diag": return np.diag(ops[0], ParseK(p));
                case "diagflat": return np.diagflat(ops[0], ParseK(p));
                case "tril": return np.tril(ops[0], ParseK(p));
                case "triu": return np.triu(ops[0], ParseK(p));

                // ---- window functions -----------------------------------------------------
                // Pure generators (always float64): ops[0] is an ignored carrier; M (and beta
                // for kaiser) come from params, like the tri generator above. M is read as a
                // DOUBLE (NumPy's `_FloatLike_co`): integer cases carry an int JSON value that
                // GetDouble reads losslessly, and the float-M cases carry a fractional value.
                case "bartlett": return np.bartlett(p["M"].GetDouble());
                case "blackman": return np.blackman(p["M"].GetDouble());
                case "hamming": return np.hamming(p["M"].GetDouble());
                case "hanning": return np.hanning(p["M"].GetDouble());
                case "kaiser": return np.kaiser(p["M"].GetDouble(), p["beta"].GetDouble());

                // Mutating: fill_diagonal writes into ops[0] and the mutated operand IS the result.
                // The value is handed over as a RAW long[] rather than an NDArray on purpose —
                // `val` is object-typed and NumPy accepts any array_like, so this keeps the
                // asanyarray/tiling path (not just the NDArray one) under the differential gate.
                case "fill_diagonal":
                    np.fill_diagonal(ops[0], ParseLongArray(p["val"]), p["wrap"].GetBoolean());
                    return ops[0];

                // Index-tuple generators — `which` selects the recorded tuple element (as nonzero does).
                case "diag_indices":
                    return np.diag_indices(p["n"].GetInt32(), p["ndim"].GetInt32())[p["which"].GetInt32()];
                case "tril_indices":
                    return PickAndDisposeRest(np.tril_indices(p["n"].GetInt32(), p["k"].GetInt32(), ParseNullableInt(p, "m")), p["which"].GetInt32());
                case "triu_indices":
                    return PickAndDisposeRest(np.triu_indices(p["n"].GetInt32(), p["k"].GetInt32(), ParseNullableInt(p, "m")), p["which"].GetInt32());
                case "diag_indices_from":
                    return np.diag_indices_from(ops[0])[p["which"].GetInt32()];
                case "tril_indices_from":
                    return PickAndDisposeRest(np.tril_indices_from(ops[0], p["k"].GetInt32()), p["which"].GetInt32());
                case "triu_indices_from":
                    return PickAndDisposeRest(np.triu_indices_from(ops[0], p["k"].GetInt32()), p["which"].GetInt32());
                case "mask_indices":
                {
                    // The corpus serialises the mask FUNCTION by name; re-bind it here.
                    var fname = p["func"].GetString();
                    Func<NDArray, int, NDArray> mask = fname switch
                    {
                        "triu" => (a, kk) => np.triu(a, kk),
                        "tril" => (a, kk) => np.tril(a, kk),
                        "diag" => (a, kk) => np.diag(a, kk),
                        _ => throw new NotSupportedException($"mask_indices func '{fname}'")
                    };
                    return PickAndDisposeRest(np.mask_indices(p["n"].GetInt32(), mask, p["k"].GetInt32()), p["which"].GetInt32());
                }

                // ---- index-expression DSL (r_ / c_ / ix_) ---------------------------------
                // The non-array parts of the index expression ride in params; the array parts
                // are ordinary operands. Rebuild NumPy's key in order:
                //   [directive?] + slice expressions + operands + weak scalars
                // The scalars are boxed as long/double/bool ON PURPOSE — that is what makes
                // them NEP50-weak on the NumSharp side, so the promotion matrix is gated here
                // rather than only in the hand-written tests.
                case "r_":
                case "c_":
                {
                    var key = new List<object>();
                    if (p["directive"].ValueKind != JsonValueKind.Null)
                        key.Add(p["directive"].GetString());
                    foreach (var e in p["exprs"].EnumerateArray())
                        key.Add(e.GetString());
                    key.AddRange(ops);
                    foreach (var s in p["scalars"].EnumerateArray())
                    {
                        var kind = s[0].GetString();
                        key.Add(kind switch
                        {
                            "i" => s[1].GetInt64(),
                            // "u" is the only way to carry a literal past long.MaxValue; boxing it
                            // as ulong is what lifts the weak-integer default to uint64.
                            "u" => s[1].GetUInt64(),
                            "f" => s[1].GetDouble(),
                            "b" => (object)s[1].GetBoolean(),
                            _ => throw new NotSupportedException($"scalar kind '{kind}'")
                        });
                    }

                    var arr = key.ToArray();
                    return p["kind"].GetString() == "r" ? np.r_[arr] : np.c_[arr];
                }

                // ix_ returns one array per sequence; `which` selects the recorded slot.
                case "ix_":
                {
                    var seqs = new object[ops.Length];
                    for (int i = 0; i < ops.Length; i++)
                        seqs[i] = ops[i];
                    return PickAndDisposeRest(np.ix_(seqs), p["which"].GetInt32());
                }

                // Group A: rounding + flattened diff + nan order-statistics.
                case "round_": return np.round(ops[0], p["decimals"].GetInt32());
                case "ediff1d": return np.ediff1d(ops[0]);
                case "nanpercentile": return np.nanpercentile(ops[0], p["q"].GetDouble(), ParseAxis(p), keepdims: ParseKeepdims(p));
                case "nanquantile": return np.nanquantile(ops[0], p["q"].GetDouble(), ParseAxis(p), keepdims: ParseKeepdims(p));

                // ---- np.fft.* (Fourier transforms + helpers) -----------------------------
                // Pairs 1:1 with gen_oracle.gen_fft. The transforms take (a, n|s, axis|axes, norm);
                // float32/float16 inputs return complex128/float64 where NumPy returns complex64/
                // float32 (NumSharp has no complex64) — the dtype-only divergence excused in
                // MisalignedRegistry. fftfreq/rfftfreq are operand-less pure generators.
                case "fft": return np.fft.fft(ops[0], ParseNullableInt(p, "n"), p["axis"].GetInt32(), ParseNorm(p));
                case "ifft": return np.fft.ifft(ops[0], ParseNullableInt(p, "n"), p["axis"].GetInt32(), ParseNorm(p));
                case "rfft": return np.fft.rfft(ops[0], ParseNullableInt(p, "n"), p["axis"].GetInt32(), ParseNorm(p));
                case "irfft": return np.fft.irfft(ops[0], ParseNullableInt(p, "n"), p["axis"].GetInt32(), ParseNorm(p));
                case "hfft": return np.fft.hfft(ops[0], ParseNullableInt(p, "n"), p["axis"].GetInt32(), ParseNorm(p));
                case "ihfft": return np.fft.ihfft(ops[0], ParseNullableInt(p, "n"), p["axis"].GetInt32(), ParseNorm(p));
                case "fft2": return np.fft.fft2(ops[0], ParseNullableIntArray(p, "s"), ParseNullableIntArray(p, "axes"), ParseNorm(p));
                case "ifft2": return np.fft.ifft2(ops[0], ParseNullableIntArray(p, "s"), ParseNullableIntArray(p, "axes"), ParseNorm(p));
                case "fftn": return np.fft.fftn(ops[0], ParseNullableIntArray(p, "s"), ParseNullableIntArray(p, "axes"), ParseNorm(p));
                case "ifftn": return np.fft.ifftn(ops[0], ParseNullableIntArray(p, "s"), ParseNullableIntArray(p, "axes"), ParseNorm(p));
                case "rfft2": return np.fft.rfft2(ops[0], ParseNullableIntArray(p, "s"), ParseNullableIntArray(p, "axes"), ParseNorm(p));
                case "irfft2": return np.fft.irfft2(ops[0], ParseNullableIntArray(p, "s"), ParseNullableIntArray(p, "axes"), ParseNorm(p));
                case "rfftn": return np.fft.rfftn(ops[0], ParseNullableIntArray(p, "s"), ParseNullableIntArray(p, "axes"), ParseNorm(p));
                case "irfftn": return np.fft.irfftn(ops[0], ParseNullableIntArray(p, "s"), ParseNullableIntArray(p, "axes"), ParseNorm(p));
                case "fftfreq": return np.fft.fftfreq(p["n"].GetInt32(), p["d"].GetDouble());
                case "rfftfreq": return np.fft.rfftfreq(p["n"].GetInt32(), p["d"].GetDouble());
                case "fftshift":
                    return p.ContainsKey("axis")
                        ? np.fft.fftshift(ops[0], p["axis"].GetInt32())
                        : np.fft.fftshift(ops[0], ParseNullableIntArray(p, "axes"));
                case "ifftshift":
                    return p.ContainsKey("axis")
                        ? np.fft.ifftshift(ops[0], p["axis"].GetInt32())
                        : np.fft.ifftshift(ops[0], ParseNullableIntArray(p, "axes"));

                // Reductions (axis/keepdims params).
                case "sum": case "prod": case "min": case "max": case "mean":
                case "std": case "var": case "argmax": case "argmin": case "all": case "any":
                // NaN-aware reductions (T10; nanargmax/nanargmin are G12 / issue #623).
                case "nansum": case "nanprod": case "nanmax": case "nanmin": case "nanmean":
                case "nanstd": case "nanvar": case "nanmedian":
                case "nanargmax": case "nanargmin":
                    // The §C1 multi-axis cells ("axes" int[]) exist only for the reductions with a
                    // tuple-axis overload — today nanmedian (median/average are handled above);
                    // the rest of the family has no int[] overload and never receives "axes".
                    if (op == "nanmedian" && p.ContainsKey("axes"))
                        return np.nanmedian(ops[0], ParseIntArray(p["axes"]), keepdims: ParseKeepdims(p));
                    // sum_identity.jsonl section "s": NumPy computed the case under np.setbufsize(bufsize), which
                    // decides the flat add.reduce's buffer fills — run it under the same size, then restore the
                    // thread's previous one (np.setbufsize is thread-local, so no other test sees it).
                    if (p.TryGetValue("bufsize", out var bufsizeEl))
                    {
                        long previousBufsize = np.setbufsize(bufsizeEl.GetInt64());
                        try
                        {
                            return SumIdentityReduce(op, p, ops[0]);
                        }
                        finally
                        {
                            np.setbufsize(previousBufsize);
                        }
                    }
                    return SumIdentityReduce(op, p, ops[0]);

                // np.random byte-parity (random_parity tiers): seed -> draw -> compare the raw
                // stream bytes against NumPy's recorded sequence. "draws" > 1 pins stream
                // ADVANCEMENT (the recorded block is the LAST of N identical draws). Use a fresh
                // RandomState per case so replaying the oracle never mutates the global np.random
                // stream used by other tests.
                case "rnd":
                {
                    var random = np.random.RandomState();
                    random.seed(p["seed"].GetUInt32());
                    int draws = p.TryGetValue("draws", out var dr) ? dr.GetInt32() : 1;
                    NDArray r = null;
                    for (int k = 0; k < draws; k++)
                    {
                        // draws>1 pins stream ADVANCEMENT: only the LAST draw is the recorded value.
                        // Dispose each superseded draw so the harness's own multi-draw scaffolding is
                        // not counted as a library escape (the modf/partition dispose-intermediate pattern).
                        r?.Dispose();
                        // Array-valued parameters (params["bargs"]) call the NDArray overloads with the operands.
                        r = p.ContainsKey("bargs") ? LegacyBroadcastDraw(random, p, ops) : RndDraw(random, p);
                    }
                    return r;
                }
                case "seed":
                {
                    var random = np.random.RandomState();
                    random.seed(p["seed"].GetUInt32());
                    return random.random_sample(ParseLongArray(p["size"]));
                }
                case "set_state":
                {
                    var state = new NativeRandomState(
                        ops[0].ToArray<uint>(), p["pos"].GetInt32(), p["has_gauss"].GetInt32(),
                        p["cached_gaussian"].GetDouble());
                    var random = np.random.RandomState(state);
                    return random.random_sample(ParseLongArray(p["size"]));
                }

                // Array/scalar-result ops added with the result-kind upgrade (iterator traces,
                // scalar-returning predicates) live in OpRegistry.Kinds.cs.
                default:
                    return ApplyExtended(op, p, ops);
            }
        }

        /// <summary>The argsort op over every numeric dtype and char (np.argsort, NumPy's one signature): an unlisted dtype
        ///     is refused, so a new dtype has to be wired here on purpose.</summary>
        /// <param name="a">The operand.</param>
        /// <param name="axis">The axis.</param>
        /// <returns>The int64 indices.</returns>
        /// <exception cref="NotSupportedException">A dtype the switch does not list.</exception>
        private static NDArray ApplyArgsort(NDArray a, int axis) => a.typecode switch
        {
            NPTypeCode.Byte => np.argsort(a, axis),
            NPTypeCode.SByte => np.argsort(a, axis),
            NPTypeCode.Int16 => np.argsort(a, axis),
            NPTypeCode.UInt16 => np.argsort(a, axis),
            NPTypeCode.Int32 => np.argsort(a, axis),
            NPTypeCode.UInt32 => np.argsort(a, axis),
            NPTypeCode.Int64 => np.argsort(a, axis),
            NPTypeCode.UInt64 => np.argsort(a, axis),
            NPTypeCode.Char => np.argsort(a, axis),
            NPTypeCode.Single => np.argsort(a, axis),
            NPTypeCode.Double => np.argsort(a, axis),
            NPTypeCode.Half => np.argsort(a, axis),
            NPTypeCode.Boolean => np.argsort(a, axis),
            NPTypeCode.Decimal => np.argsort(a, axis),
            NPTypeCode.Complex => np.argsort(a, axis),
            _ => throw new NotSupportedException($"argsort<{a.typecode}> not wired in OpRegistry")
        };

        // Index-tuple generators return N fresh coordinate arrays; each corpus op tests ONE via
        // [which]. Dispose the DISTINCT un-picked arrays so the harness's selection isn't counted
        // as a leak (the un-tested arrays are the harness's choice, not a library escape). Aliased
        // tuples (diag_indices returns one instance in every slot) dispose nothing — the kept one
        // is the only distinct instance — and view tuples (ix_, the splits) give back the reference each
        // counts on the operand. Mirrors the modf_frac/int and partition dispose-the-intermediate pattern.
        /// <summary>Hands out one array of a tuple and disposes the others.</summary>
        /// <param name="tuple">What the function returned.</param>
        /// <param name="which">The index of the array the case tests.</param>
        /// <returns>That array.</returns>
        private static NDArray PickAndDisposeRest(NDArray[] tuple, int which)
        {
            var keep = tuple[which];
            var seen = new HashSet<object>(ReferenceEqualityComparer.Instance) { keep };
            foreach (var x in tuple)
                if (x is not null && seen.Add(x))
                    x.Dispose();
            return keep;
        }

        /// <summary>
        ///     Disposes the arguments a vehicle made for one call (a view of an operand, a C# literal's 0-d array): the reference
        ///     such a view counts on the operand is the harness's, and the ownership gate would charge it to the function.
        /// </summary>
        /// <param name="ops">The case's operands, never disposed here.</param>
        /// <param name="returned">What the function returned, which can be one of the arguments (its <c>out=</c>): the case's
        ///     result, disposed with it.</param>
        /// <param name="arguments">The arguments the call was made with (nulls allowed).</param>
        private static void DisposeMade(NDArray[] ops, NDArray returned, params NDArray[] arguments)
        {
            foreach (var argument in arguments)
                // By reference: NDArray.Equals compares contents, and a view of a whole operand equals it.
                if (argument is not null && !ReferenceEquals(argument, returned) && !Array.Exists(ops, op => ReferenceEquals(op, argument)))
                    argument.Dispose();
        }

        /// <summary>
        ///     Runs an <c>np.put</c> whose values or indices are a view of the target itself — the aliasing tier's
        ///     <c>put_selfvals</c> / <c>put_selfidx</c> — over a fresh copy of the reconstructed target, and returns that
        ///     copy (the result the case compares).
        /// </summary>
        /// <param name="target">The reconstructed target operand; read only, never written.</param>
        /// <param name="slice">The NumSharp slice string (Python's slice syntax) that selects the view of the target's
        ///     flat C view: the values for put_selfvals, the indices for put_selfidx.</param>
        /// <param name="mode">NumPy's clip mode, passed through.</param>
        /// <param name="put">The put call; receives the target copy, the view of it and the mode.</param>
        /// <returns>The target copy after the put, owned by the caller (the harness disposes the result).</returns>
        /// <exception cref="Exception">Whatever <paramref name="put"/> raises; the copy is disposed first.</exception>
        /// <remarks>
        ///     A COPY is the target because the leak gates replay every case twice over the same operands: a second put
        ///     into the first one's result reads other values, and for put_selfidx other indices — out of bounds under
        ///     <c>raise</c> (the values 100..105 the first run wrote become indices). The copy is C-contiguous and owns
        ///     its data, so <c>reshape(-1)</c> is a view of it and the view really shares the target's memory: the case
        ///     still runs NumPy's overlap route. The flat and slice views are disposed before returning; the copy is
        ///     disposed when the put throws, since no caller receives it then.
        /// </remarks>
        private static NDArray PutIntoSelf(NDArray target, string slice, string mode, Action<NDArray, NDArray, string> put)
        {
            var copy = target.copy();
            try
            {
                using var flat = copy.reshape(-1);
                using var view = flat[slice];
                put(copy, view, mode);
                return copy;
            }
            catch
            {
                copy.Dispose();
                throw;
            }
        }

        /// <summary>
        ///     The <c>dtype</c> of a linspace row (gen_oracle.py's <c>gen_creation</c> array-end block): JSON <c>null</c> is
        ///     NumPy's <c>dtype=None</c> (the computation dtype), a name is that dtype.
        /// </summary>
        /// <param name="p">The row's params.</param>
        /// <returns>The requested dtype, or null for none.</returns>
        internal static DType LinspaceDtype(IReadOnlyDictionary<string, JsonElement> p)
            => p["dtype"].ValueKind == JsonValueKind.Null ? null : FuzzCorpus.DtypeToTC(p["dtype"].GetString());

        private static int[] ParseIntArray(JsonElement arr)
        {
            var list = new List<int>();
            foreach (var e in arr.EnumerateArray())
                list.Add(e.GetInt32());
            return list.ToArray();
        }

        /// <summary>
        ///     A Python-int param as the C# integer literal of that value: int when it fits, then uint, long and
        ///     ulong — the type C# gives an unsuffixed literal. np.clip then sees the 0-d array that literal converts
        ///     to, exactly as a caller's <c>np.clip(a, -1, 256)</c> does, so the corpus exercises every 0-d integer
        ///     width NumSharp reads as NumPy's Python int.
        /// </summary>
        /// <param name="e">A JSON integer (any size Python wrote, up to 2^64-1) or null.</param>
        /// <returns>The 0-d bound, or null for a JSON null (NumPy's None).</returns>
        /// <exception cref="OverflowException">The value is outside [-2^63, 2^64-1], which no C# literal holds
        ///     (the generator never emits one).</exception>
        private static NDArray PyIntLiteral(JsonElement e)
        {
            if (e.ValueKind == JsonValueKind.Null)
                return null;
            var v = Int128.Parse(e.GetRawText(), System.Globalization.CultureInfo.InvariantCulture);
            if (v >= int.MinValue && v <= int.MaxValue) return (int)v;
            if (v >= 0 && v <= uint.MaxValue) return (uint)v;
            if (v >= long.MinValue && v <= long.MaxValue) return (long)v;
            return checked((ulong)v);
        }

        /// <summary>UPLO for the symmetric/Hermitian eigensolvers — 'L' (default) or 'U'.</summary>
        private static char ParseUplo(IReadOnlyDictionary<string, JsonElement> p)
            => p.TryGetValue("UPLO", out var u) ? u.GetString()[0] : 'L';

        /// <summary>norm/cond order: a string ('nuc'/'fro') or a boxed int (2/-2/…), as np.linalg expects.</summary>
        private static object ParseOrd(JsonElement e)
            => e.ValueKind == JsonValueKind.String ? (object)e.GetString() : e.GetInt32();

        private static double[] ParseDoubleArray(JsonElement arr)
        {
            var list = new List<double>();
            foreach (var e in arr.EnumerateArray())
                list.Add(e.GetDouble());
            return list.ToArray();
        }

        /// <summary>One distribution draw for the "rnd" op — dist name + positional args in
        /// params (arrays like pvals/alpha/cov ride named keys). Pairs 1:1 with
        /// gen_oracle.gen_random_parity's `run` dispatcher.</summary>
        private static NDArray RndDraw(NumPyRandom random, IReadOnlyDictionary<string, JsonElement> p)
        {
            string dist = p["dist"].GetString();
            double A(int i) => p["args"][i].GetDouble();
            Shape S() => new Shape(ParseIntArray(p["size"]));
            long[] SL()
            {
                var ints = ParseIntArray(p["size"]);
                var longs = new long[ints.Length];
                for (int i = 0; i < ints.Length; i++) longs[i] = ints[i];
                return longs;
            }
            switch (dist)
            {
                // ---- portable: pure MT19937 bits + exactly-rounded arithmetic ----
                case "uniform": return random.uniform(A(0), A(1), S());
                // NumPy's rand(*dims) is random_sample(dims): the same stream; rand itself takes loose dimensions only.
                case "rand": return random.random_sample(S());
                case "random_sample": return random.random_sample(SL());
                case "randint": return random.randint((long)A(0), (long)A(1), S());
                case "permutation": return random.permutation((int)A(0));
                case "shuffle":
                {
                    var arr = np.arange((int)A(0));
                    random.shuffle(arr);
                    return arr;
                }
                case "choice":
                {
                    // choice takes p as an NDArray: build it here and dispose it after the draw (choice reads it,
                    // never retains it) — passing the double[] directly would let the implicit conversion's array
                    // escape to the finalizer, which the leak gates attribute to this op.
                    NDArray pv = p.TryGetValue("p", out var pw) ? np.array(ParseDoubleArray(pw)) : null;
                    var result = random.choice((int)A(0), S(), true, pv);
                    pv?.Dispose();
                    return result;
                }

                // ---- host-libm: transform / rejection samplers ----
                case "normal": return random.normal(A(0), A(1), S());
                case "randn": return random.randn(SL());
                case "standard_normal": return random.standard_normal(S());
                case "standard_exponential": return random.standard_exponential(S());
                case "standard_cauchy": return random.standard_cauchy(S());
                case "standard_t": return random.standard_t(A(0), S());
                case "standard_gamma": return random.standard_gamma(A(0), S());
                case "lognormal": return random.lognormal(A(0), A(1), S());
                case "exponential": return random.exponential(A(0), S());
                case "gamma": return random.gamma(A(0), A(1), S());
                case "beta": return random.beta(A(0), A(1), S());
                case "chisquare": return random.chisquare(A(0), S());
                case "f": return random.f(A(0), A(1), S());
                case "gumbel": return random.gumbel(A(0), A(1), S());
                case "laplace": return random.laplace(A(0), A(1), S());
                case "logistic": return random.logistic(A(0), A(1), S());
                case "pareto": return random.pareto(A(0), S());
                case "power": return random.power(A(0), S());
                case "rayleigh": return random.rayleigh(A(0), S());
                case "triangular": return random.triangular(A(0), A(1), A(2), S());
                case "vonmises": return random.vonmises(A(0), A(1), S());
                case "wald": return random.wald(A(0), A(1), S());
                case "weibull": return random.weibull(A(0), S());
                case "poisson": return random.poisson(A(0), S());
                case "binomial": return random.binomial((int)A(0), A(1), S());
                case "negative_binomial": return random.negative_binomial(A(0), A(1), S());
                case "geometric": return random.geometric(A(0), S());
                case "zipf": return random.zipf(A(0), S());
                case "logseries": return random.logseries(A(0), S());
                case "noncentral_chisquare": return random.noncentral_chisquare(A(0), A(1), S());
                case "noncentral_f": return random.noncentral_f(A(0), A(1), A(2), S());
                case "hypergeometric": return random.hypergeometric((long)A(0), (long)A(1), (long)A(2), S());
                case "multinomial": return random.multinomial((int)A(0), ParseDoubleArray(p["pvals"]), S());
                case "dirichlet": return random.dirichlet(ParseDoubleArray(p["alpha"]), S());
                case "multivariate_normal":
                {
                    var mean = ParseDoubleArray(p["mean"]);
                    var flat = ParseDoubleArray(p["cov"]);
                    int d = mean.Length;
                    var cov = new double[d, d];
                    for (int i = 0; i < d; i++)
                        for (int j = 0; j < d; j++)
                            cov[i, j] = flat[i * d + j];
                    return random.multivariate_normal(mean, cov, ParseIntArray(p["size"]));
                }
                default:
                    throw new NotSupportedException($"rnd dist '{dist}' not wired in OpRegistry");
            }
        }

        private static long[] ParseLongArray(JsonElement arr)
        {
            var list = new List<long>();
            foreach (var e in arr.EnumerateArray())
                list.Add(e.GetInt64());
            return list.ToArray();
        }

        // Rebuild an aliasing view (shape, element-strides, element-offset) over a shared buffer —
        // the overlap-case counterpart to FuzzCorpus.Reconstruct (which owns its buffer).
        private static Shape ShapeFrom(JsonElement v, long bufferSize)
            => new Shape(ParseLongArray(v.GetProperty("shape")), ParseLongArray(v.GetProperty("strides")),
                         v.GetProperty("offset").GetInt64(), bufferSize);

        /// <summary>Diagonal offset; absent means the default 0.</summary>
        private static int ParseK(IReadOnlyDictionary<string, JsonElement> p)
            => p.TryGetValue("k", out var k) ? k.GetInt32() : 0;

        /// <summary>A param that is either an int or JSON null (NumPy's `M=None` / `m=None`).</summary>
        private static int? ParseNullableInt(IReadOnlyDictionary<string, JsonElement> p, string name)
            => p.TryGetValue(name, out var v) && v.ValueKind != JsonValueKind.Null ? v.GetInt32() : (int?)null;

        private static int? ParseAxis(IReadOnlyDictionary<string, JsonElement> p)
            => p.TryGetValue("axis", out var ax) && ax.ValueKind != JsonValueKind.Null ? ax.GetInt32() : (int?)null;

        /// <summary>np.fft `norm` — the string or null (backward). Absent/JSON-null both mean null.</summary>
        private static string ParseNorm(IReadOnlyDictionary<string, JsonElement> p)
            => p.TryGetValue("norm", out var nrm) && nrm.ValueKind != JsonValueKind.Null ? nrm.GetString() : null;

        /// <summary>An int[] param that may be JSON null (np.fft `s` / `axes` = None).</summary>
        private static int[] ParseNullableIntArray(IReadOnlyDictionary<string, JsonElement> p, string key)
            => p.TryGetValue(key, out var v) && v.ValueKind != JsonValueKind.Null ? ParseIntArray(v) : null;

        private static bool ParseKeepdims(IReadOnlyDictionary<string, JsonElement> p)
            => p.TryGetValue("keepdims", out var kd) && kd.GetBoolean();

        /// <summary>
        ///     The reduce family's call for one case: <see cref="ApplyReduce"/>, except np.sum's <c>dtype=</c> loop
        ///     (sum_identity.jsonl) — the one reduction here whose cases carry a loop dtype, where the input is cast to
        ///     the named dtype and reduced in it.
        /// </summary>
        /// <param name="op">The reduce op key.</param>
        /// <param name="p">The case params (<c>axis</c>, <c>keepdims</c>, optional <c>dtype</c>; for var / std and
        /// nanvar / nanstd also <c>ddof</c>).</param>
        /// <param name="a">The operand.</param>
        /// <returns>NumSharp's result.</returns>
        private static NDArray SumIdentityReduce(string op, IReadOnlyDictionary<string, JsonElement> p, NDArray a)
        {
            // varstd.jsonl: np.var / np.std with ddof= and dtype= (a NumPy dtype name or null).
            if ((op == "var" || op == "std") && (p.ContainsKey("ddof") || p.ContainsKey("dtype")))
            {
                int ddof = p.TryGetValue("ddof", out var dd) ? dd.GetInt32() : 0;
                DType loop = p.TryGetValue("dtype", out var vd) && vd.ValueKind != JsonValueKind.Null
                    ? (DType)FuzzCorpus.DtypeToTC(vd.GetString())
                    : null;
                int? axis = ParseAxis(p);
                bool keepdims = ParseKeepdims(p);
                if (op == "var")
                    return axis.HasValue ? np.var(a, axis.Value, keepdims: keepdims, ddof: ddof, dtype: loop) : np.var(a, keepdims: keepdims, ddof: ddof, dtype: loop);
                return axis.HasValue ? np.std(a, axis.Value, keepdims: keepdims, ddof: ddof, dtype: loop) : np.std(a, keepdims: keepdims, ddof: ddof, dtype: loop);
            }
            // nanvarstd.jsonl: np.nanvar / np.nanstd with ddof= and dtype= (a NumPy dtype name or null).
            if ((op == "nanvar" || op == "nanstd") && (p.ContainsKey("ddof") || p.ContainsKey("dtype")))
            {
                int ddof = p.TryGetValue("ddof", out var dd) ? dd.GetInt32() : 0;
                DType loop = p.TryGetValue("dtype", out var vd) && vd.ValueKind != JsonValueKind.Null
                    ? (DType)FuzzCorpus.DtypeToTC(vd.GetString())
                    : null;
                return op == "nanvar"
                    ? np.nanvar(a, ParseAxis(p), keepdims: ParseKeepdims(p), ddof: ddof, dtype: loop)
                    : np.nanstd(a, ParseAxis(p), keepdims: ParseKeepdims(p), ddof: ddof, dtype: loop);
            }
            // mean_loops.jsonl: np.mean with dtype= (a NumPy dtype name or null) — NumPy's _mean (plan
            // api-parameter-parity X9). No np.mean overload carries dtype= without an axis yet (plan item B3), so the flat
            // form calls the engine's np.mean (TensorEngine.Mean), which every np.mean overload reaches.
            if (op == "mean" && p.ContainsKey("dtype"))
            {
                DType loop = p["dtype"].ValueKind != JsonValueKind.Null
                    ? (DType)FuzzCorpus.DtypeToTC(p["dtype"].GetString())
                    : null;
                int? axis = ParseAxis(p);
                bool keepdims = ParseKeepdims(p);
                return axis.HasValue ? np.mean(a, axis.Value, loop, keepdims: keepdims) : a.TensorEngine.Mean(a, null, loop, keepdims);
            }
            // nanmean.jsonl: np.nanmean with dtype= (a NumPy dtype name or null) — NumPy's nanmean (plan
            // api-parameter-parity A7).
            if (op == "nanmean" && p.ContainsKey("dtype"))
            {
                DType loop = p["dtype"].ValueKind != JsonValueKind.Null
                    ? (DType)FuzzCorpus.DtypeToTC(p["dtype"].GetString())
                    : null;
                return np.nanmean(a, ParseAxis(p), keepdims: ParseKeepdims(p), dtype: loop);
            }
            // sum_identity.jsonl section "r": np.nansum with dtype=, np.sum of the NaN-replaced copy in that loop.
            if (op == "nansum" && p.TryGetValue("dtype", out var nansumDtype))
                return np.nansum(a, ParseAxis(p), keepdims: ParseKeepdims(p), dtype: (DType)FuzzCorpus.DtypeToTC(nansumDtype.GetString()));
            if (op == "sum" && p.TryGetValue("dtype", out var sumDtype))
                return np.sum(a, ParseAxis(p), keepdims: ParseKeepdims(p), dtype: (DType)FuzzCorpus.DtypeToTC(sumDtype.GetString()));
            return ApplyReduce(op, ParseAxis(p), ParseKeepdims(p), a);
        }

        /// <summary>The reductions without their own keyword route, by the corpus op name: one np.* call each with the case's
        ///     axis and keepdims (named, so NumPy's positional order - dtype / out before keepdims - cannot rebind it).</summary>
        /// <param name="op">The corpus op name (sum, prod, min, max, mean, std, var, argmax, argmin, all, any, the nan family).</param>
        /// <param name="axis">The case's axis, or null for every axis.</param>
        /// <param name="keepdims">The case's keepdims.</param>
        /// <param name="a">The operand.</param>
        /// <returns>The reduction.</returns>
        /// <exception cref="NotSupportedException">An op name the switch does not list.</exception>
        private static NDArray ApplyReduce(string op, int? axis, bool keepdims, NDArray a)
        {
            switch (op)
            {
                case "sum": return np.sum(a, axis, keepdims: keepdims);
                case "prod": return np.prod(a, axis, (Type)null, keepdims: keepdims);
                case "min": return np.min(a, axis, keepdims: keepdims);
                case "max": return np.max(a, axis, keepdims: keepdims);
                case "mean": return axis.HasValue ? np.mean(a, axis.Value, keepdims: keepdims) : np.mean(a, keepdims: keepdims);
                case "std": return axis.HasValue ? np.std(a, axis.Value, keepdims: keepdims) : np.std(a, keepdims: keepdims);
                case "var": return axis.HasValue ? np.var(a, axis.Value, keepdims: keepdims) : np.var(a, keepdims: keepdims);
                // axis=None (keepdims=False only — the flat long form has no keepdims): wraps the
                // scalar back to the 0-d int64 NumPy returns. G13: this is the path whose Decimal
                // IL compare was silently wrong and whose Char case threw — now oracle-gated.
                case "argmax": return axis.HasValue ? np.argmax(a, axis.Value, keepdims: keepdims) : NDArray.Scalar(np.argmax(a));
                case "argmin": return axis.HasValue ? np.argmin(a, axis.Value, keepdims: keepdims) : NDArray.Scalar(np.argmin(a));
                case "all": return np.all(a, axis, null, keepdims);
                case "any": return np.any(a, axis, null, keepdims);
                case "nansum": return np.nansum(a, axis, keepdims: keepdims);
                case "nanprod": return np.nanprod(a, axis, keepdims: keepdims);
                case "nanmax": return np.nanmax(a, axis, keepdims: keepdims);
                case "nanmin": return np.nanmin(a, axis, keepdims: keepdims);
                // keepdims by NAME: positional slot 3 is now `out=` (an implicit bool->NDArray
                // conversion exists, so a positional bool would silently bind the out parameter).
                case "nanargmax": return np.nanargmax(a, axis, keepdims: keepdims);
                case "nanargmin": return np.nanargmin(a, axis, keepdims: keepdims);
                case "nanmean": return np.nanmean(a, axis, keepdims: keepdims);
                case "nanstd": return np.nanstd(a, axis, keepdims: keepdims);
                case "nanvar": return np.nanvar(a, axis, keepdims: keepdims);
                case "nanmedian": return np.nanmedian(a, axis, keepdims: keepdims);
                default: throw new NotSupportedException(op);
            }
        }
    }
}
