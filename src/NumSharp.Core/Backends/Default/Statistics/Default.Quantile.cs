using System;
using System.Buffers;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Statistics;

// =============================================================================
// Default.Quantile.cs - DefaultEngine's quantile family core (numpy/lib/_function_base_impl.py: _quantile_unchecked,
// _quantile_ureduce_func, _quantile, _lerp, _compute_virtual_index; numpy/lib/_nanfunctions_impl.py: the nan forms)
// =============================================================================
//
// The core behind np.median, np.percentile, np.quantile and their nan forms (TensorEngine.Median, Percentile, Quantile,
// NanMedian, NanPercentile, NanQuantile; Default.Quantile.Functions.cs and Default.Quantile.Median.cs hold the entries).
// Responsibilities split:
//   * this file: input validation, axis normalization, the dtype-promotion rule, the output-shape computation, the
//     keepdims / out plumbing, scratch rental (QuantileCompute and its helpers);
//   * DirectILKernelGenerator.Quantile: the per-dtype IL-emitted kernel that owns the outer row loop and dispatches into
//     a JIT-specialized generic row processor. No per-dtype switch executes per call after the first cache miss.
//
// History: the np-layer dtype plan's P0 / P1a moved the family's bodies into the internal operation class QuantileEngine;
// its phase PE (E1) made that class these DefaultEngine partials. Two members were renamed in the merge, because
// DefaultEngine is one namespace of member names: Compute is QuantileCompute (the name alone said nothing beside the
// engine's other members), and BooleanSubtractError is QuantileBooleanSubtractError (np.var's statements have a helper
// of that name and signature). The plan's phase P6 made every np.* call of these statements the member its facade
// dispatches to (the operand's engine, the array object's statements, the dtype layer), and the files moved from
// beside the facades to Backends/Default/Statistics/. The family's types (QuantileMethod, QuantileArgument, UReduced)
// stay in NumSharp.Statistics: QuantileMethod is public there.
// =============================================================================

namespace NumSharp.Statistics
{
    /// <summary>
    ///     13 NumPy quantile estimation methods (Hyndman &amp; Fan 1996 + NumPy-only variations).
    ///     Mirrors numpy.lib._function_base_impl._QuantileMethods.
    /// </summary>
    public enum QuantileMethod
    {
        Linear,                       // R-7, NumPy default — (n-1)*q
        Lower,                        // floor((n-1)*q), discrete
        Higher,                       // ceil((n-1)*q), discrete
        Nearest,                      // round((n-1)*q), discrete
        Midpoint,                     // 0.5*(floor+ceil), gamma=0 at integer indices
        InvertedCdf,                  // H&F R-1, discrete
        AveragedInvertedCdf,          // H&F R-2
        ClosestObservation,           // H&F R-3, discrete
        InterpolatedInvertedCdf,      // H&F R-4, α=0, β=1
        Hazen,                        // H&F R-5, α=β=0.5
        Weibull,                      // H&F R-6, α=β=0
        MedianUnbiased,               // H&F R-8, α=β=1/3
        NormalUnbiased,               // H&F R-9, α=β=3/8
    }
}

namespace NumSharp.Backends
{
    public partial class DefaultEngine
    {
        internal static bool IsDiscrete(QuantileMethod m) =>
            m == QuantileMethod.Lower ||
            m == QuantileMethod.Higher ||
            m == QuantileMethod.Nearest ||
            m == QuantileMethod.InvertedCdf ||
            m == QuantileMethod.ClosestObservation;

        /// <summary>
        ///     NumPy's <c>_QuantileMethods[method]</c> lookup: the method named by one of NumPy's thirteen names.
        /// </summary>
        /// <param name="method">The method name (case-sensitive, NumPy's spelling).</param>
        /// <returns>The method.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="method"/> is null.</exception>
        /// <exception cref="ValueError">An unknown name: NumPy's text, <c>'x' is not a valid method. Use one of:
        ///     dict_keys([...])</c>.</exception>
        internal static QuantileMethod ParseMethod(string method)
        {
            if (method == null) throw new ArgumentNullException(nameof(method));
            if (TryParseMethod(method, out var parsed))
                return parsed;
            // _quantile's `raise ValueError(f"{method!r} is not a valid method. Use one of: "
            // f"{_QuantileMethods.keys()}")`, verbatim: the name's Python repr, then the dict's key view in its
            // insertion order (ValueError is an ArgumentException, so existing catches still see it).
            throw new ValueError(
                $"{Backends.Printing.PyRepr.Str(method)} is not a valid method. Use one of: dict_keys(['inverted_cdf', " +
                "'averaged_inverted_cdf', 'closest_observation', 'interpolated_inverted_cdf', 'hazen', 'weibull', " +
                "'linear', 'median_unbiased', 'normal_unbiased', 'lower', 'higher', 'midpoint', 'nearest'])");
        }

        /// <summary>
        ///     <see cref="ParseMethod"/> without the error: whether <paramref name="method"/> is one of NumPy's thirteen
        ///     names. <see cref="QuantileCompute"/> uses it to raise the unknown-name error where NumPy's <c>_quantile</c> does.
        /// </summary>
        /// <param name="method">The method name (case-sensitive; null is not a name).</param>
        /// <param name="parsed">The method, or <see cref="QuantileMethod.Linear"/> when the name is unknown.</param>
        /// <returns>True for a known name.</returns>
        internal static bool TryParseMethod(string method, out QuantileMethod parsed)
        {
            switch (method)
            {
                case "linear":                    parsed = QuantileMethod.Linear; return true;
                case "lower":                     parsed = QuantileMethod.Lower; return true;
                case "higher":                    parsed = QuantileMethod.Higher; return true;
                case "nearest":                   parsed = QuantileMethod.Nearest; return true;
                case "midpoint":                  parsed = QuantileMethod.Midpoint; return true;
                case "inverted_cdf":              parsed = QuantileMethod.InvertedCdf; return true;
                case "averaged_inverted_cdf":     parsed = QuantileMethod.AveragedInvertedCdf; return true;
                case "closest_observation":      parsed = QuantileMethod.ClosestObservation; return true;
                case "interpolated_inverted_cdf": parsed = QuantileMethod.InterpolatedInvertedCdf; return true;
                case "hazen":                     parsed = QuantileMethod.Hazen; return true;
                case "weibull":                   parsed = QuantileMethod.Weibull; return true;
                case "median_unbiased":           parsed = QuantileMethod.MedianUnbiased; return true;
                case "normal_unbiased":           parsed = QuantileMethod.NormalUnbiased; return true;
                default:                          parsed = QuantileMethod.Linear; return false;
            }
        }

        /// <summary>
        ///     The numeric quantile engine behind <c>np.median</c> / <c>np.percentile</c> / <c>np.quantile</c> and their NaN
        ///     forms: stages each reduced line, partitions it at the indexes the method needs and selects or interpolates.
        /// </summary>
        /// <param name="a">The numeric data.</param>
        /// <param name="q">The quantiles in [0, 1], in C order (values of q's dtype, see <paramref name="qType"/>).</param>
        /// <param name="axisArr">The reduced axes, or null for the flattened data.</param>
        /// <param name="out">An optional output array, written and returned itself: NumPy's two routes (see the
        ///     remarks).</param>
        /// <param name="overwrite_input">Whether the data may be partitioned in place (a copy is staged anyway).</param>
        /// <param name="method">The estimation method (ignored when <paramref name="methodName"/> is given).</param>
        /// <param name="keepdims">Whether the reduced axes are kept with length one.</param>
        /// <param name="qIsScalar">Whether q is a scalar: the result then has no leading q axis.</param>
        /// <param name="emptyReturnsNaN">np.median's rule: an empty reduced line yields NaN instead of raising.</param>
        /// <param name="ignoreNaN">The np.nan* forms: NaN elements are skipped.</param>
        /// <param name="allowBooleanContinuous">np.median's rule: bool data interpolates (through its mean) instead of
        ///     raising NumPy's boolean-subtract TypeError.</param>
        /// <param name="medianMean">
        ///     When true, the even-size slice is reduced with NumPy's <c>np.median</c> rule —
        ///     the <b>mean</b> of the two central order statistics, <c>(a+b)/2</c> — instead of
        ///     the quantile <c>_lerp</c> at q=0.5. The two disagree by up to 1 ULP on ~10 % of
        ///     inputs (NumPy computes <c>np.median</c> via <c>mean(part[middle])</c>, a different
        ///     code path from <c>np.quantile(a, 0.5)</c>), so <c>np.median</c>/<c>np.nanmedian</c>
        ///     MUST set this to stay bit-exact. Only meaningful with <paramref name="method"/> =
        ///     <see cref="QuantileMethod.Linear"/> and q = 0.5 (the sole caller shape); ignored by
        ///     the complex path, whose <c>(1-γ)·a + γ·b</c> form already equals the mean at γ=0.5.
        /// </param>
        /// <param name="weakQ">NumPy 2.4's <c>weak_q = type(q) in (int, float)</c>: true when q was a Python int or float
        ///     (a C# number), whose interpolation weight is a WEAK float that keeps float16 / float32 data's dtype; false for
        ///     a q ARRAY, 0-d included, whose weight promotes the result to <c>result_type(data, q)</c>
        ///     (<c>np.quantile(f32, np.array(0.5))</c> is float64). Null (the default) reads <paramref name="qIsScalar"/>,
        ///     the rule of the callers that pass a C# number for a scalar q.</param>
        /// <param name="qShape">The dims of a q ARRAY of rank 1 or more (its values are <paramref name="q"/>, in C order):
        ///     the result's leading axes. NumPy keeps a 2-d q's two axes (<c>np.quantile(a, q.reshape(2, 2))</c> is
        ///     <c>(2, 2)</c>) and refuses rank 3 and above (<c>_quantile_ureduce_func</c>: <c>q must be a scalar or 1d</c>),
        ///     after the axis checks. Null: one leading axis of <c>q.Length</c> unless <paramref name="qIsScalar"/>.</param>
        /// <param name="methodName">The method as the caller named it, checked where NumPy's <c>_quantile</c> reads
        ///     <c>_QuantileMethods[method]</c>: after the axis and rank checks, before the boolean subtract, and never by the
        ///     nan forms when every slice is all NaN (their answer is then NaN in the data's dtype, whatever the name). Null:
        ///     <paramref name="method"/> was parsed by the caller (np.median's fixed 'linear').</param>
        /// <param name="integerQ">Whether q is an integer (or bool) array: 'linear''s virtual index <c>(n - 1) * q</c> is
        ///     then an integer, which NumPy's <c>_quantile</c> takes instead of interpolating (its "supports_integers"
        ///     path) — the 'lower' selection, in the data's dtype. For an integer q ARRAY the virtual index of weibull,
        ///     averaged_inverted_cdf and interpolated_inverted_cdf is an integer too, so their lerp runs with an int64
        ///     weight: an int64 result over integer data (not uint64).</param>
        /// <param name="qType">q's dtype for a q ARRAY: <see cref="NPTypeCode.Half"/> or <see cref="NPTypeCode.Single"/>
        ///     makes NumPy compute the virtual index, the neighbours, the weight and <c>1 - t</c> in float16 / float32, and
        ///     the lerp in <c>result_type(data, q)</c>; an integer dtype (Int64 for a bool q) computes them in that integer
        ///     dtype, wrapping (see <see cref="QuantileIndexes"/>). Every other value (the default, a weak q) computes in
        ///     float64.</param>
        /// <returns>The quantiles; <paramref name="out"/> itself when one is given; a read-only 0-d result for a scalar q
        ///     over every axis (NumPy's scalar).</returns>
        /// <exception cref="ValueError">A q of rank above 2 (<paramref name="qShape"/>), except for the nan forms over data
        ///     that is NaN everywhere, where every slice returns <c>np.full(q.shape, nan)</c> before NumPy reaches the
        ///     check.</exception>
        /// <exception cref="ValueError">The partition refuses an index (NumPy's <c>kth(=k) out of bounds (n)</c>): a float16
        ///     q over a line of about 2051 elements or more (or a float32 q past 2^24) rounds an index to n, or makes it
        ///     NaN or infinite (INT64_MIN as intp), and an unsigned integer q's 0 makes inverted_cdf / closest_observation
        ///     take its dtype's maximum (<c>kth(=255) out of bounds (8)</c>) — for the nan forms per slice, at the first
        ///     slice in C order.</exception>
        /// <exception cref="OverflowError">An integer q array: <c>n</c> or <c>n - 1</c> outside its dtype (<c>Python
        ///     integer 200 out of bounds for int8</c>), or an unsigned q under weibull / averaged_inverted_cdf /
        ///     interpolated_inverted_cdf (<c>Python integer -1 out of bounds for uint8</c>) — before every other check of
        ///     the computation.</exception>
        /// <exception cref="TypeError">'linear' with a uint64 q array: <c>Partition index must be integer</c> (its kth list is
        ///     uint64, or float64 with the -1 NumPy appends over float data).</exception>
        /// <remarks>
        ///     <para><b>The nan forms' all-NaN slices.</b> NumPy's <c>_nanquantile_1d</c> returns
        ///     <c>np.full(q.shape, np.nan, dtype=arr1d.dtype)</c> for a slice holding nothing but NaN — the DATA's dtype even
        ///     when a strong q array makes every other slice float64 — and <c>np.apply_along_axis</c> allocates its result
        ///     from the FIRST slice's answer. So float16 / float32 data with a q array gives a result of the data's dtype
        ///     exactly when the first slice (the only one for a flat reduction) is all NaN, the other slices' float64
        ///     answers rounded into it (probed 2.4.2: <c>np.nanquantile([[nan, nan], [1, 2]] as float32, np.array(0.5),
        ///     axis=1)</c> is float32 <c>[nan, 1.5]</c>; with the rows swapped it is float64).</para>
        ///     <para><b>A NaN in a 0-d answer.</b> NumPy writes the NaN of a slice into its result, except into a scalar, which it
        ///     replaces: <c>if result.ndim == 0 and out is None: result = arr[-1]</c>. So where a strong 0-d q makes float64 of
        ///     float32 data (float32 or float64 of float16 data), one NaN among the data makes the answer the data's dtype:
        ///     <c>np.quantile(f32, np.array(0.5))</c> is a float64 number or a float32 NaN (probed 2.4.2 and 2.5.4). A NaN
        ///     that the interpolation makes, <c>inf - inf</c>, keeps the result's dtype.</para>
        ///     <para><b>out=.</b> <c>_ureduce</c> first indexes out with <c>(Ellipsis,) + index_out</c> under keepdims. A
        ///     selection method then runs <c>take(arr, indexes, axis=0, out=out)</c>: out must have the result's shape, cast
        ///     SAFELY to the data's dtype and be writeable, and receives the values through an unsafe cast; a slice holding
        ///     NaN is then copied in with <c>np.copyto</c> (same_kind from the data). An interpolating method runs
        ///     <c>_lerp(..., out=out)</c>: <c>add</c> casts its output into out (same_kind) and broadcasts it (out may be
        ///     larger), and <c>subtract(..., dtype=type(out.dtype))</c> computes the t &gt;= 0.5 branch in out's dtype. The
        ///     nan forms assign their result (<c>out[...] = result</c>: broadcast, unsafe), np.nanmedian included. np.median
        ///     writes through <c>np.mean(part[indexer], out=out)</c>: mean's add.reduce prologue checks the out against the
        ///     partition's middle slice before anything is computed (<see cref="MedianOutChecks"/>, NumPy's texts), and the
        ///     result is then copied into that out unsafely, as mean's stores are (an integer out truncates). The NumSharp-only decimal
        ///     and complex data and a decimal out keep the result-then-copy rule for every other function (parity
        ///     QA-31).</para>
        /// </remarks>
        /// <exception cref="ArgumentNullException"><paramref name="a"/> or <paramref name="q"/> is null.</exception>
        /// <exception cref="AxisError">An axis is out of range.</exception>
        /// <exception cref="ValueError">An axis repeats.</exception>
        /// <exception cref="IndexError">keepdims with an out of too few dimensions (NumPy's <c>too many indices for
        ///     array</c>), or with a reduced axis of length 0 (<c>index 0 is out of bounds for axis 0 with size 0</c>) —
        ///     np.median's and np.nanmedian's out included (<see cref="UReduce"/> indexes it).</exception>
        /// <exception cref="TypeError">Bool data with an interpolating method (NumPy's boolean-subtract text, after the
        ///     partition's validation and the neighbour lookup), unless <paramref name="allowBooleanContinuous"/>.</exception>
        /// <exception cref="IndexOutOfRangeException">An array with no element whose lookup fails (NumPy's IndexError
        ///     texts): float data with an empty reduced line (<c>index -1 is out of bounds for axis 0 with size 0</c>); a
        ///     selection method over integer data with an empty line and a non-empty result (<c>cannot do a non-empty take
        ///     from an empty axes.</c>) or an index out of range (<c>index k is out of bounds for axis 0 with size n</c>);
        ///     an interpolating method whose neighbour is out of range — unless
        ///     <paramref name="emptyReturnsNaN"/>.</exception>
        /// <exception cref="ValueError">A selection method's out of another shape (<c>output array does not match result of
        ///     ndarray.take</c>) or read-only (<c>WRITEBACKIFCOPY base is read-only</c>); an interpolating method's out that
        ///     is read-only (<c>output array is read-only</c>) or does not broadcast (<c>operands could not be broadcast
        ///     together with shapes ...</c>, <c>non-broadcastable output operand with shape ... doesn't match the broadcast
        ///     shape ...</c>); the nan forms' assignment, np.nanmedian's too (<c>could not broadcast input array from shape
        ///     ... into shape ...</c>, <c>assignment destination is read-only</c>); np.median's out, which mean's add.reduce
        ///     prologue refuses before anything is computed (<c>output array is read-only</c>, <c>output parameter for
        ///     reduction operation add has the wrong number of dimensions: Found 2 but expected 1</c>, a length-1 axis where
        ///     the result is longer); an empty input's out under the nan forms (np.nanmean's same prologue, against the
        ///     input).</exception>
        /// <exception cref="IncorrectShapeException">np.median's out, or an empty input's under the nan forms, whose axes do
        ///     not broadcast with the result's: add.reduce's iterator text (<c>operands could not be broadcast together with
        ///     remapped shapes [original-&gt;remapped]: (3,)-&gt;(3) (1,4) </c>; parity QA-31).</exception>
        /// <exception cref="TypeError">A selection method's out whose dtype does not cast safely to the data's
        ///     (<c>Cannot cast array data from dtype('float64') to dtype('float32') according to the rule 'safe'</c>; "scalar"
        ///     for a 0-d out), or a slice holding NaN copied into an out the data does not cast to under same_kind (NumPy's
        ///     <c>np.copyto</c> text).</exception>
        /// <exception cref="TypeError">An interpolating method's out that the lerp's dtype does not cast to under
        ///     same_kind: NumPy's UFuncTypeError <c>Cannot cast ufunc 'add' output from dtype('float64') to dtype('int64')
        ///     with casting rule 'same_kind'</c> (the type every ufunc out= route raises). The legacy routes (decimal or
        ///     complex data, a decimal out; never np.median / np.nanmedian): an <paramref name="out"/> of another shape than
        ///     the result.</exception>
        [NDScoped]
        private NDArray QuantileCompute(
            NDArray a, double[] q, int[] axisArr, NDArray @out,
            bool overwrite_input, QuantileMethod method, bool keepdims, bool qIsScalar,
            bool emptyReturnsNaN = false, bool ignoreNaN = false, bool allowBooleanContinuous = false,
            bool medianMean = false, bool? weakQ = null, long[] qShape = null, string methodName = null,
            bool integerQ = false, NPTypeCode qType = NPTypeCode.Double)
        {
            if (a is null) throw new ArgumentNullException(nameof(a));
            if (q is null) throw new ArgumentNullException(nameof(q));

            // Boundary scope: the staging views/copies, the raw result behind the keepdims view,
            // and every helper temp are reclaimed at exit; the yielded result (or the caller's
            // untracked @out) is the only survivor.

            // np.nan* short-circuit a totally-empty input (some dimension is 0) to
            // np.nanmean(a, axis, keepdims) BEFORE any method/q dispatch. NumPy does this
            // in _nanquantile_unchecked / nanmedian, so the q dimension is dropped and the
            // dtype follows nanmean (float widths preserved, everything else -> float64).
            // This runs before the boolean-continuous guard so that, like NumPy, an empty
            // boolean nanquantile returns nan instead of raising.
            if (ignoreNaN && a.size == 0)
                return BuildEmptyNanResult(a, axisArr, keepdims, @out);

            // _ureduce runs BEFORE the reduction function, in NumPy's order (UReduce, the family's one prologue): the axes
            // normalized (an out-of-range or repeated axis is reported before the boolean subtract below:
            // np.quantile(bool, 0.5, axis=5) is NumPy's AxisError), keepdims' view of out, then the merge of several reduced
            // axes into one of their product's length — so np.quantile(zeros((0, 3, 4)), 0.5, axis=(1, 2)) merges to (0, 12)
            // and gives an empty result (NumPy 2.5.4; NumPy 2.4's -1 raised a reshape ValueError there).
            UReduced prologue = UReduce(a, axisArr, @out, keepdims);

            // The out NumPy's reduction writes into: keepdims' `out[(Ellipsis,) + index_out]` from the prologue (each reduced
            // axis taken at 0). The NumSharp-only decimal / complex data and a decimal out keep the legacy result-then-copy rule
            // instead (see the remarks): the prologue still indexed the view, so an out NumPy cannot index is NumPy's
            // IndexError, but the result is copied into the caller's out. legacyOut also keeps np.median / np.nanmedian off
            // the nan forms' apply_along_axis layout below; their OUT goes its own way (medianRoute).
            bool legacyOut = medianMean || a.typecode == NPTypeCode.Decimal || a.typecode == NPTypeCode.Complex
                             || (@out is not null && @out.typecode == NPTypeCode.Decimal);
            // np.median writes through `mean(part[indexer], axis, out=out)` (route 5: mean's add.reduce prologue checks the
            // out against the partition's middle slice, MedianOutChecks, before anything is computed), np.nanmedian through
            // `out[...] = result` (route 3, the nan forms' assignment: broadcast, unsafe cast, np.copyto's texts) — each into
            // the out _ureduce handed it, for every dtype (parity QA-31; both used to compare the result's shape with the
            // caller's whole out, with np.quantile's weighted-path text).
            int medianRoute = !medianMean ? 0 : ignoreNaN ? 3 : 5;
            NDArray target = legacyOut && medianRoute == 0 ? @out : prologue.Target;
            if (medianRoute == 5 && @out is not null)
                MedianOutChecks(prologue);

            // `_quantile_ureduce_func`'s first statement refuses a q of rank above 2, after the axis checks (and, for the
            // nan forms, after the empty-input return above). The nan forms reach it per slice and only for a slice that
            // still holds a value once its NaNs are removed, so over data that is NaN everywhere every slice answers
            // `np.full(q.shape, nan)` in the data's dtype instead (probed 2.4.2: (2, 2, 2) NaNs, float32 for float32 data).
            if (qShape is { Length: > 2 })
            {
                if (!(ignoreNaN && IsFloatTc(a.typecode) && AllNaN(a)))
                    throw new ValueError("q must be a scalar or 1d");
                return AllNaNSlicesResult(a, axisArr, keepdims, qShape, @out, target, legacyOut, prologue.NumPyAxis);
            }

            // The method name, where NumPy's `_quantile` looks it up: after the axis and rank checks, before the boolean
            // subtract. The nan forms reach `_quantile` only through a slice that still holds a value once its NaNs are
            // removed, so over data that is NaN everywhere an unknown name raises nothing and every slice answers NaN.
            if (methodName != null && !TryParseMethod(methodName, out method))
            {
                if (ignoreNaN && IsFloatTc(a.typecode) && AllNaN(a))
                    return AllNaNSlicesResult(a, axisArr, keepdims,
                        qIsScalar ? Array.Empty<long>() : qShape ?? new long[] { q.Length }, @out, target, legacyOut,
                        prologue.NumPyAxis);
                ParseMethod(methodName);   // throws NumPy's ValueError (or ArgumentNullException for a null name)
            }
            // An integer (or bool) q: 'linear''s virtual index is an integer, which `_quantile` takes ("supports_integers")
            // instead of interpolating: the 'lower' selection.
            bool linearTake = integerQ && method == QuantileMethod.Linear;
            if (linearTake)
                method = QuantileMethod.Lower;

            bool weak = weakQ ?? qIsScalar;
            // q's precision: a float16 / float32 q ARRAY computes its indexes and weights in its own dtype, an integer q
            // array in its integer dtype (wrapping; NumPy's NEP 50 arithmetic with the Python numbers of the method); a
            // Python q became a float64 / int64 array, exact in double.
            NPTypeCode precision = !weak && qType is NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.SByte or NPTypeCode.Byte
                or NPTypeCode.Int16 or NPTypeCode.UInt16 or NPTypeCode.Int32 or NPTypeCode.UInt32 or NPTypeCode.Int64
                or NPTypeCode.UInt64
                ? qType
                : NPTypeCode.Double;
            // An integer q ARRAY makes weibull / averaged_inverted_cdf / interpolated_inverted_cdf's virtual index an
            // integer: their lerp then runs with an integer weight of q's dtype (a weak Python int's `float(gamma)` does
            // not).
            bool integerWeight = integerQ && !weak && method is QuantileMethod.AveragedInvertedCdf or QuantileMethod.Weibull
                or QuantileMethod.InterpolatedInvertedCdf;
            bool discrete = IsDiscrete(method);
            // `np.issubdtype(arr.dtype, np.inexact)`: a float array may hold NaN (the take path appends -1 to its kth list,
            // `_get_indexes` maps a NaN virtual index to the last element, and an empty line fails at `arr[-1, ...]`).
            bool inexact = IsFloatTc(a.typecode);
            // NumPy raises TypeError for boolean input with a continuous (interpolating)
            // method: the underlying lerp performs `b - a` and boolean subtraction is
            // unsupported. Discrete methods only index (never subtract), so they are fine;
            // np.median / np.nanmedian coerce through mean() and pass
            // allowBooleanContinuous: true to keep computing a float64 result. NumPy reaches `b - a` after the partition and
            // the neighbour lookup, so the check runs after their errors below.
            bool booleanSubtract = !discrete && !allowBooleanContinuous && a.typecode == NPTypeCode.Boolean;

            NPTypeCode outTypeCode = ResolveOutputDtype(a.typecode, method, weak, precision, integerWeight);

            // NaN-ignoring (np.nan*) is only meaningful for dtypes that can hold a NaN.
            // Integer / bool / char rows never contain NaN, so the regular kernel (with
            // its precomputed partition indices) is both correct and faster there.
            bool nanAware = ignoreNaN && inexact;

            // ── Stage the data so the reduction axis is innermost (stride-1 rows). ──
            // The IL kernel below walks rows by adding (n * sizeof(T)) per iteration.
            NDArray staged;
            int n;
            long outerSize;

            // Only a null axis reduces every axis. An EMPTY tuple reduces none: NumPy's _ureduce keeps every axis and
            // reshapes to `a.shape[:nkeep] + (-1,)`, a new trailing axis of length 1 (the product of no axes), so each
            // element is its own slice — the prologue's merge (UReduce) does exactly that for zero axes, and the branch
            // below stages its data.
            if (axisArr == null)
            {
                if (a.ndim == 1 && a.Shape.IsContiguous)        staged = a;
                else if (a.Shape.IsContiguous)                  staged = a.reshape((long)a.size);
                else                                            staged = a.flatten();
                n = (int)staged.size;
                outerSize = 1;
            }
            else
            {
                // One reduced axis, or several merged by the prologue into one LAST axis of its data (the kept axes first,
                // the merged elements in the order of their original axes): that axis moved innermost, the data copied when
                // it is not a contiguous run already (the kernel only reads it, row by row into its scratch).
                NDArray data = prologue.Data;
                int axis = prologue.Axis.Value;
                int nd = data.ndim;
                if (nd == 1 || axis == nd - 1)
                    staged = data.Shape.IsContiguous ? data : data.copy();
                else
                    staged = data.TensorEngine.MoveAxis(data, new[] { axis }, new[] { nd - 1 }).copy();
                n = (int)staged.Shape.dimensions[staged.ndim - 1];
                outerSize = 1;
                for (int i = 0; i < staged.ndim - 1; i++) outerSize *= staged.Shape.dimensions[i];
            }

            // ── Output shape: q's shape (if non-scalar) prepended to the reduced shape. ──
            // A 2-d q keeps both axes: the kernel writes q index j's row block at j * outerSize, which in a C-contiguous
            // (q0, q1, outer...) buffer is exactly element (j / q1, j % q1) — the same bytes as a (q0 * q1, outer...) one.
            int qLen = q.Length;
            long[] qDims = qIsScalar ? Array.Empty<long>() : qShape ?? new long[] { qLen };
            int outerDims = staged.ndim - 1;
            long[] outShape;
            if (axisArr == null)
            {
                outShape = (long[])qDims.Clone();
            }
            else
            {
                outShape = new long[qDims.Length + outerDims];
                for (int i = 0; i < qDims.Length; i++) outShape[i] = qDims[i];
                for (int i = 0; i < outerDims; i++) outShape[qDims.Length + i] = staged.Shape.dimensions[i];
            }
            int qNdim = qDims.Length;
            Shape resultShape = outShape.Length == 0 ? new Shape() : new Shape(outShape, copy: false);

            // ── np.median's empty reduction axis: NaN (its mean of nothing). ──
            if (n == 0 && emptyReturnsNaN)
            {
                NDArray nanResult = NewArray(outTypeCode, resultShape, true);
                FillWithNaN(nanResult, outTypeCode);
                // An out receives it where np.median's mean writes (route 5: the out the prologue checked).
                if (@out is not null && medianRoute != 0)
                    return FinishResult(nanResult, a, axisArr, keepdims, qNdim, @out, target, medianRoute, staged: null, outerDims);
                return FinalizeResult(nanResult, a, axisArr, keepdims, qNdim, @out);
            }

            // ── The index plan: NumPy's virtual indexes, neighbours and weights in q's precision, for a line of n. ──
            // The nan forms plan each slice again in the kernel (their slices lose their NaNs), but an empty array and the
            // plain path read this one.
            var raw = new long[2 * qLen];
            var weight = new double[2 * qLen];
            unsafe
            {
                fixed (double* qPtr = q)
                fixed (long* rawPtr = raw)
                fixed (double* weightPtr = weight)
                    DirectILKernelGenerator.QuantilePlan(precision, method, n, qPtr, qLen, inexact, rawPtr, weightPtr);
            }

            // 'linear' with a uint64 q takes `(n - 1) * q`, a uint64 array, and partitions at it (with -1 appended over
            // float data): neither uint64 nor its promotion with -1 (float64) casts safely to intp, so
            // partition_prep_kth_array refuses it — whatever the array's size, before the take or `arr[-1, ...]`; the nan
            // forms reach it at their first slice that holds a value.
            if (linearTake && precision == NPTypeCode.UInt64 && !(nanAware && AllNaN(a)))
                throw new TypeError("Partition index must be integer");

            // How NumPy writes the result into out (see the remarks): 0 none, 1 take, 2 lerp, 3 the nan forms' assignment,
            // 4 the legacy copy, 5 np.median's mean.
            int outRoute = @out is null ? 0 : medianRoute != 0 ? medianRoute : legacyOut ? 4 : ignoreNaN ? 3 : discrete ? 1 : 2;

            // ── An array with no element (an empty line, or no line at all). ──
            // NumPy's partition validates nothing then (partition_prep_kth_array skips an array of size 0); the take or the
            // neighbour lookup reports what it reads, in _quantile's order.
            if (n == 0 || outerSize == 0)
            {
                if (n == 0 && inexact)
                    // `slices_having_nans = np.isnan(arr[-1, ...])`, before the take and the neighbour lookup alike.
                    throw new IndexOutOfRangeException("index -1 is out of bounds for axis 0 with size 0");
                long resultSize = 1;
                foreach (long d in outShape) resultSize *= d;
                if (discrete)
                {
                    // take(arr, virtual_indexes, axis=0, out=out): out's checks, then the empty axis, then every index.
                    if (outRoute == 1)
                        TakeOutChecks(target, outShape, a);
                    if (n == 0 && resultSize != 0)
                        throw new IndexOutOfRangeException("cannot do a non-empty take from an empty axes.");
                    CheckLookups(raw, qLen, 0, n);
                }
                else
                {
                    // `previous = arr[previous_indexes]`, then `next = arr[next_indexes]`, then _lerp.
                    CheckLookups(raw, qLen, 0, n);
                    CheckLookups(raw, qLen, 1, n);
                    if (booleanSubtract)
                        throw QuantileBooleanSubtractError();
                    if (outRoute == 2)
                        LerpOutChecks(target, outTypeCode, outShape);
                }
                NDArray emptyResult = NewArray(outTypeCode, resultShape, true);
                return FinishResult(emptyResult, a, axisArr, keepdims, qNdim, @out, target, outRoute, staged: null, outerDims);
            }

            // ── partition_prep_kth_array (the plain path's one partition; the nan forms validate each slice). ──
            if (!nanAware)
            {
                unsafe
                {
                    fixed (long* rawPtr = raw)
                    {
                        if (discrete)
                            QuantileIndexes.CheckTakeKth(rawPtr, qLen, 2, n);
                        else
                            QuantileIndexes.CheckInterpolationKth(rawPtr, 2 * qLen, n);
                    }
                }
            }
            if (booleanSubtract)
                throw QuantileBooleanSubtractError();

            // out's checks before anything is written: the take's (shape, safe cast, writeable), or the lerp's add (writeable,
            // same_kind cast, broadcast). A float / complex out other than the lerp's dtype receives the lerp itself: its
            // t >= 0.5 branch is computed in out's dtype (NumPy's `subtract(..., dtype=type(out.dtype))`).
            NPTypeCode bufferType = outTypeCode;
            if (outRoute == 1)
                TakeOutChecks(target, outShape, a);
            else if (outRoute == 2)
            {
                LerpOutChecks(target, outTypeCode, outShape);
                if (LerpsIntoOut(outTypeCode, target.typecode, integerWeight))
                    bufferType = target.typecode;
            }

            NDArray resultRaw = NewArray(bufferType, resultShape, true);
            // `result = arr[-1]` (the remarks, A NaN in a 0-d answer): np.median's mean and the nan forms have their own rules.
            bool isNaNOfTheData = inexact && !nanAware && !medianMean && @out is null && resultShape.NDim == 0 && bufferType != a.typecode;

            // The plain path's partition indexes: every plan index made partition-ready (NumPy's -1 is the last element),
            // kept per quantile for the cells and sorted + deduplicated for the partition. Deduplicating shrinks the
            // number of QuickSelect passes when q values share indices (e.g. q=[25,50,75] often share neighbouring
            // picks on small n).
            var cellIndex = new int[2 * qLen];
            for (int i = 0; i < cellIndex.Length; i++)
            {
                long k = raw[i];
                cellIndex[i] = (int)(k < 0 ? k + n : k);
            }
            // Two partition lists. kSorted is the needed neighbours alone: the kernel's tie-blind select places them for a
            // row whose result bits cannot show the arrangement (QuickSelect.PartitionAtManyTieBlind). kExact is NumPy's
            // own list for float data (the 0 and -1 it adds, the median's own positions): a row holding both zero signs,
            // or NaNs of different bits, is partitioned there with NumPy's statements, whose swaps decide which zero of a
            // ±0 tie a neighbour reads and which NaN a NaN slice answers (QB43). Integer data never shows it.
            int[] kSortedManaged = nanAware || n <= 1 ? Array.Empty<int>() : SortedDistinct(cellIndex);
            int[] kExactManaged = Array.Empty<int>();
            if (!nanAware && n > 1 && inexact)
            {
                var list = new int[raw.Length + 3];
                int count;
                unsafe
                {
                    fixed (long* rawPtr = raw)
                    fixed (int* listPtr = list)
                        count = QuantileIndexes.FloatPartitionKth(rawPtr, raw.Length, n, discrete, medianMean, listPtr);
                }
                Array.Resize(ref list, count);
                kExactManaged = list;
            }

            int srcSize = TypeSize(a.typecode);
            byte[] scratchBytes = ArrayPool<byte>.Shared.Rent(checked(srcSize * n));
            double[] qCopy = q;   // q is already a flat array we own; no need to copy
            // Per-row plan scratch for the NaN path (2 entries per q, reused across rows so the per-row plan allocates
            // nothing); the partition list holds up to 3 more (NumPy's 0 and -1, or the median's own positions).
            int rowScratch = Math.Max(1, 2 * qCopy.Length);
            int[] rowKManaged = nanAware ? ArrayPool<int>.Shared.Rent(rowScratch + 3) : null;
            long[] rowRawManaged = nanAware ? ArrayPool<long>.Shared.Rent(rowScratch) : null;
            double[] rowWeightManaged = nanAware ? ArrayPool<double>.Shared.Rent(rowScratch) : null;

            try
            {
                unsafe
                {
                    fixed (byte* scratchPtr = scratchBytes)
                    fixed (int* kPtr = kSortedManaged)
                    fixed (int* kExactPtr = kExactManaged)
                    fixed (int* cellIndexPtr = cellIndex)
                    fixed (double* cellWeightPtr = weight)
                    fixed (double* qPtr = qCopy)
                    fixed (int* rowKPtr = rowKManaged)
                    fixed (long* rowRawPtr = rowRawManaged)
                    fixed (double* rowWeightPtr = rowWeightManaged)
                    {
                        long dstOuterStride = qIsScalar ? 0L : outerSize;
                        // Logical element 0 of the staged operand. Most staging paths copy/flatten
                        // (offset 0), but the 1-D-contiguous and last-axis-contiguous fast paths
                        // keep `staged = a` with its original Shape.offset — so the base MUST fold in
                        // `offset * itemsize`, exactly as np.average/np.cov do. Omitting it read from
                        // the buffer start and ignored the slice (e.g. a `simple_slice_offset` view).
                        byte* stagedBase = (byte*)staged.Address + staged.Shape.offset * srcSize;
                        // Complex has no IL quantile kernel — values have no natural
                        // total order and the IL pipeline is float/int-only.  Route
                        // through a managed lexicographic-sort + interpolate path that
                        // matches NumPy's complex quantile semantics (lexicographic
                        // by real first, imag as tie-break; q-interpolation operates
                        // on Complex × double which is well-defined).
                        if (a.typecode == NPTypeCode.Complex)
                        {
                            // np.median (not the NaN-ignoring median) runs NumPy's _median_nancheck per row.
                            ComputeComplexQuantile(
                                srcBase: (System.Numerics.Complex*)stagedBase,
                                outer: outerSize, n: n,
                                method: method,
                                q: qPtr, nQs: qCopy.Length,
                                dstBase: (System.Numerics.Complex*)resultRaw.Address,
                                dstOuterStride: dstOuterStride,
                                medianNaNCheck: medianMean && !ignoreNaN,
                                medianMean: medianMean);
                        }
                        else
                        {
                            while (true)
                            {
                                DirectILKernelGenerator.Quantile(
                                    srcType: a.typecode,
                                    outType: bufferType,
                                    lerpType: outTypeCode,
                                    qType: precision,
                                    method: method,
                                    srcBase: stagedBase,
                                    scratchBase: scratchPtr,
                                    outer: outerSize,
                                    n: n,
                                    kSorted: kPtr,
                                    nKs: kSortedManaged.Length,
                                    cellIndex: cellIndexPtr,
                                    cellWeight: cellWeightPtr,
                                    q: qPtr,
                                    nQs: qCopy.Length,
                                    dstBase: resultRaw.Address,
                                    dstOuterStride: dstOuterStride,
                                    ignoreNaN: nanAware,
                                    rowKScratch: rowKPtr,
                                    rowRaw: rowRawPtr,
                                    rowWeight: rowWeightPtr,
                                    medianMean: medianMean,
                                    kExact: kExactPtr,
                                    nKExact: kExactManaged.Length);
                                if (!isNaNOfTheData || !double.IsNaN(Utilities.Converts.ToDouble(resultRaw.GetAtIndex(0))) || !AnyNaN(staged))
                                    break;

                                // Once more into the data's dtype, not a cast of what is here: the answer is an element, whose bits
                                // a cast may change (a signalling NaN's), and the partition decides which of several.
                                isNaNOfTheData = false;
                                bufferType = a.typecode;
                                resultRaw = NewArray(bufferType, resultShape, true);
                            }
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(scratchBytes);
                if (rowKManaged != null) ArrayPool<int>.Shared.Return(rowKManaged);
                if (rowRawManaged != null) ArrayPool<long>.Shared.Return(rowRawManaged);
                if (rowWeightManaged != null) ArrayPool<double>.Shared.Return(rowWeightManaged);
            }

            // The nan forms' all-NaN FIRST slice (see the remarks): np.apply_along_axis allocates its result from the
            // first slice's answer, `np.full(q.shape, nan, dtype=arr1d.dtype)` when that slice holds only NaN, so a strong
            // q over float16 / float32 data (the only case where the computed dtype differs from the data's) gives the
            // data's dtype, every other slice's float64 answer rounded into it. Staged row 0 is NumPy's first slice: the
            // reduced axes are innermost and the kept ones in C order, as np.ndindex walks them.
            bool firstSliceAllNaN = nanAware && FirstRowAllNaN(staged, outerSize, n);
            if (firstSliceAllNaN && outTypeCode != a.typecode)
                resultRaw = resultRaw.astype(a.typecode);
            // The flattened data (or merged axes that keep no axis, or 1-D data) is ONE slice: when it holds only NaN,
            // NumPy's answer is `_nanquantile_1d`'s `np.full(q.shape, np.nan, dtype=arr1d.dtype)[()]` itself, which for a q
            // array is a VIEW of that array (`[()]` indexes an array of one or more dimensions as a view): it does not own
            // its data. (A scalar q's `[()]` is a NumPy scalar, the read-only 0-d result the finish gives.)
            if (firstSliceAllNaN && outerDims == 0 && qNdim > 0 && outRoute == 0)
                resultRaw = resultRaw.view();

            // The nan forms along an axis return np.apply_along_axis's layout, moved as _nanquantile_ureduce_func moves it (an
            // out receives the values instead). For merged axes with a q of two or more dimensions that move also changes
            // the SHAPE (AlongAxisLayout's remarks), so the out's store `out[...] = result` takes the moved result too.
            bool movesQAxes = prologue.NumPyAxis == -1 && qNdim >= 2;
            if (ignoreNaN && !legacyOut && axisArr != null && outerDims > 0 && (outRoute == 0 || (outRoute == 3 && movesQAxes)))
                resultRaw = AlongAxisLayout(resultRaw, qNdim, prologue.NumPyAxis.Value);

            // np.median along ONE axis returns np.mean(part[indexer], axis=axis) of `part = partition(a, kth, axis)`, whose
            // copy is order='K', so the mean allocates in that copy's axis order (see MedianMeanLayout). A keepdims result
            // is NumPy's newaxis view of this one (ApplyKeepdims); an out= has its own layout.
            if (medianMean && !ignoreNaN && @out is null && qNdim == 0 && axisArr is { Length: 1 }
                && resultRaw.ndim >= 2 && prologue.NumPyAxis is int medianAxis)
                resultRaw = MedianMeanLayout(resultRaw, a, medianAxis);

            return FinishResult(resultRaw, a, axisArr, keepdims, qNdim, @out, target, outRoute, staged, outerDims);
        }

        /// <summary>
        ///     The layout of np.median's result along one axis: NumPy's <c>_median</c> partitions an <c>order='K'</c> copy
        ///     of the data (<c>partition</c>'s <c>a.copy(order="K")</c>, <see cref="Shape.NewLikeLayout"/>) and returns the
        ///     mean of its middle slice along the axis, a reduction that allocates its result in the copy's axis order
        ///     (<see cref="Shape.ReductionOutputShape(long[], Shape, int)"/>). So an F input's median is F, a transposed
        ///     input's keeps its memory order, and a broadcast input's follows its K copy (probed 2.4.2:
        ///     <c>np.median(np.broadcast_to(row, (2, 3, 4)), axis=1)</c> is F-contiguous).
        /// </summary>
        /// <param name="result">The computed medians: the kept axes in C order (the kernel writes one row per kept index).
        ///     Consumed: returned, or left to the scope after its values are copied.</param>
        /// <param name="a">The data.</param>
        /// <param name="axis">The normalized reduced axis.</param>
        /// <returns><paramref name="result"/> itself when NumPy's layout is C, else its values in a fresh array of that
        ///     layout (one pass over the result, which is the axis length times smaller than the data).</returns>
        private NDArray MedianMeanLayout(NDArray result, NDArray a, int axis)
        {
            var part = Shape.NewLikeLayout(a.Shape, 'K', (long[])a.Shape.dimensions.Clone());
            var layout = Shape.ReductionOutputShape((long[])result.Shape.dimensions.Clone(), part, axis);
            if (layout.IsContiguous)
                return result;
            var moved = NewArray(result.typecode, layout, false);
            UnmanagedStorage.Copyto(moved, result, NPY_CASTING.NPY_NO_CASTING);
            result.Dispose();
            return moved;
        }

        /// <summary>
        ///     Whether every element of a float array is NaN, the nan forms' all-NaN slice test. The first element settles
        ///     the common case without a pass; only an array that starts with a NaN pays the vectorized <c>isnan</c> +
        ///     <c>all</c> reduction (its temporary released here).
        /// </summary>
        /// <param name="x">A non-empty float16 / float32 / float64 array (any layout).</param>
        /// <returns>True when no element is a number.</returns>
        private static bool AllNaN(NDArray x)
        {
            if (!double.IsNaN(Utilities.Converts.ToDouble(x.GetAtIndex(0))))
                return false;
            using var nan = x.TensorEngine.IsNan(x, null, null, null);
            return nan.TensorEngine.All(nan);
        }

        /// <summary>Whether a float array holds a NaN: a pass over it, for the rare answer that depends on it.</summary>
        /// <param name="x">A float16 / float32 / float64 array (any layout).</param>
        /// <returns>True when an element is NaN.</returns>
        private static bool AnyNaN(NDArray x)
        {
            using var nan = x.TensorEngine.IsNan(x, null, null, null);
            return nan.TensorEngine.Any(nan);
        }

        /// <summary>
        ///     Whether the first reduced line of the staged data (row 0 of its <c>(outer, n)</c> view: NumPy's first slice)
        ///     holds nothing but NaN.
        /// </summary>
        /// <param name="staged">The staged data: the reduced axis innermost and contiguous.</param>
        /// <param name="outerSize">The number of lines.</param>
        /// <param name="n">The length of each line (at least 1).</param>
        /// <returns>True when line 0 is all NaN.</returns>
        private static bool FirstRowAllNaN(NDArray staged, long outerSize, int n)
        {
            if (outerSize == 1)
                return AllNaN(staged);
            using var lines = staged.reshape(new Shape(new[] { outerSize, (long)n }, copy: false));
            using var first = lines[0];
            return AllNaN(first);
        }

        /// <summary>
        ///     The nan forms' answer over data that is NaN everywhere when NumPy never reaches a check that would refuse (a q
        ///     of rank above 2, an unknown method): every slice is <c>np.full(q.shape, np.nan, dtype=arr1d.dtype)[()]</c>
        ///     (NumPy's positive NaN, <see cref="FillWithNumPyNaN"/>), stacked as <c>np.apply_along_axis</c> stacks them and
        ///     moved as <c>_nanquantile_ureduce_func</c> moves them (<see cref="AlongAxisLayout"/>: q's axes first for one
        ///     reduced axis, NumPy's other order for merged axes with a q of two or more dimensions); the flattened data (or
        ///     merged axes that keep no axis) is that one array's view.
        /// </summary>
        /// <param name="a">The data (float, all NaN, non-empty).</param>
        /// <param name="axisArr">The reduced axes (already validated), or null for the flattened data.</param>
        /// <param name="keepdims">Whether the reduced axes are kept with length one.</param>
        /// <param name="qShape">q's dims (empty for a scalar q).</param>
        /// <param name="out">The caller's output array, or null: returned itself once the answer is stored.</param>
        /// <param name="target">Where the answer is stored when <paramref name="out"/> is given: the prologue's
        ///     <see cref="UReduced.Target"/> (keepdims' <c>out[(Ellipsis,) + index_out]</c>), or <paramref name="out"/> itself
        ///     on the legacy route.</param>
        /// <param name="legacyOut">Whether <paramref name="out"/> takes the legacy result-then-copy rule (a decimal out: no
        ///     NumPy analog) instead of the nan forms' <c>out[...] = result</c>.</param>
        /// <param name="numpyAxis">The axis NumPy's <c>_ureduce</c> handed the function (<see cref="UReduced.NumPyAxis"/>),
        ///     or null for the flattened data.</param>
        /// <returns>The NaN result in the data's dtype — a view that does not own its data, as NumPy's; a read-only 0-d result
        ///     for a scalar q over the flattened data (NumPy's scalar); <paramref name="out"/> itself when one is
        ///     given.</returns>
        /// <exception cref="ValueError">The store into <paramref name="target"/> fails as NumPy's <c>out[...] = result</c>
        ///     does: the answer does not broadcast (<c>could not broadcast input array from shape (2,2,3) into shape
        ///     (3,2,2)</c> — a q-first out along merged axes), or the out is read-only (<c>assignment destination is
        ///     read-only</c>).</exception>
        /// <exception cref="ArgumentException">The legacy route only: <paramref name="out"/> does not have the result's
        ///     shape.</exception>
        /// <remarks>
        ///     Until the fix after the np-layer dtype plan's P1a, this filled .NET's NEGATIVE NaN (<c>double.NaN</c> is
        ///     <c>0xfff8...</c>, Python's <c>np.nan</c> <c>0x7ff8...</c>) into an owning q-first buffer: other bits, other
        ///     flags, and for merged axes with a q of two or more dimensions another shape (probed 2.4.2: a (2, 1, 3) q over
        ///     <c>axis=(1, 2)</c> of a (2, 3, 4) array is (3, 2, 2, 1)). It also required an out of exactly the result's
        ///     shape (an ArgumentException otherwise), where NumPy's store broadcasts: a larger out takes the answer in
        ///     every row, and a q-first out is NumPy's ValueError.
        /// </remarks>
        private NDArray AllNaNSlicesResult(NDArray a, int[] axisArr, bool keepdims, long[] qShape, NDArray @out,
            NDArray target, bool legacyOut, int? numpyAxis)
        {
            var dims = new List<long>(qShape);
            if (axisArr != null)
            {
                var reduced = new HashSet<int>(NormalizeAxes(axisArr, a.ndim));
                for (int i = 0; i < a.ndim; i++)
                    if (!reduced.Contains(i))
                        dims.Add(a.Shape.dimensions[i]);
            }
            var result = NewArray(a.typecode, new Shape(dims.ToArray(), copy: false), true);
            FillWithNumPyNaN(result, a.typecode);
            if (numpyAxis is int axis && dims.Count > qShape.Length)
                // Along an axis (a kept axis exists): np.apply_along_axis's buffer and nanquantile's moveaxis.
                result = AlongAxisLayout(result, qShape.Length, axis);
            else if (qShape.Length > 0)
                // The flattened data: `_nanquantile_1d`'s `np.full(...)[()]`, a view of the array it made.
                result = result.view();
            // An out receives the answer the way the kernel route's does (FinishResult's route 3): NumPy's
            // `out[...] = result` into the prologue's view of it, which broadcasts — a larger out takes the answer in every
            // row, a q-first out along merged axes is the broadcast ValueError — and a 0-d answer (a scalar q over the
            // flattened data) is a NumPy scalar, stored by out's setitem. A decimal out keeps the legacy copy (route 4).
            int outRoute = @out is null ? 0 : legacyOut ? 4 : 3;
            return FinishResult(result, a, axisArr, keepdims, qShape.Length, @out, target, outRoute, staged: null,
                keptDims: dims.Count - qShape.Length);
        }

        /// <summary>
        ///     Fills <paramref name="result"/> with NumPy's <c>np.nan</c> converted to the dtype, as
        ///     <c>np.full(shape, np.nan, dtype=...)</c> does: the POSITIVE quiet NaN (float64 <c>0x7ff8000000000000</c>,
        ///     float32 <c>0x7fc00000</c>, float16 <c>0x7e00</c>). Not <see cref="FillWithNaN"/>: .NET's <c>double.NaN</c> is
        ///     the negative one, which is right only where NumPy's NaN comes from an x86 division (<c>0 / 0</c>, np.median's
        ///     empty slice).
        /// </summary>
        /// <param name="result">A float16 / float32 / float64 array (the nan forms' all-NaN answers are float only).</param>
        /// <param name="tc">Its type code.</param>
        /// <exception cref="NotSupportedException">Another type code (a caller bug: the nan forms reach here only for float
        ///     data).</exception>
        private static void FillWithNumPyNaN(NDArray result, NPTypeCode tc)
        {
            if (result.size == 0) return;
            double numpyNaN = BitConverter.Int64BitsToDouble(0x7FF8000000000000L);
            // The conversions keep the NaN's sign (and its quiet bit): (float) gives 0x7fc00000, (Half) 0x7e00.
            object nan = tc switch
            {
                NPTypeCode.Double => numpyNaN,
                NPTypeCode.Single => (float)numpyNaN,
                NPTypeCode.Half => (Half)numpyNaN,
                _ => throw new NotSupportedException($"np.nan has no {tc} value."),
            };
            result.Storage.InternalArray.Fill(nan);
        }

        /// <summary>keepdims / out= plumbing shared by the normal and empty-axis paths.</summary>
        /// <param name="resultRaw">The computed result: q's axes, then the kept axes.</param>
        /// <param name="a">The data.</param>
        /// <param name="axisArr">The reduced axes, or null.</param>
        /// <param name="keepdims">Whether the reduced axes are kept with length one.</param>
        /// <param name="qNdim">How many leading axes are q's (0 for a scalar q).</param>
        /// <param name="out">An optional output array.</param>
        /// <returns>The result, or <paramref name="out"/> itself.</returns>
        /// <exception cref="ArgumentException"><paramref name="out"/> does not have the result's shape.</exception>
        private static NDArray FinalizeResult(
            NDArray resultRaw, NDArray a, int[] axisArr, bool keepdims, int qNdim, NDArray @out)
        {
            NDArray result = ApplyKeepdims(resultRaw, a, axisArr, keepdims, qNdim);

            if (@out is not null)
            {
                if (!result.Shape.dimensions.SequenceEqual(@out.Shape.dimensions))
                    throw new ArgumentException(
                        $"Wrong shape of argument 'out', shape={string.Join(",", Array.ConvertAll(result.Shape.dimensions, d => d.ToString(CultureInfo.InvariantCulture)))} is required; " +
                        $"got shape={string.Join(",", Array.ConvertAll(@out.Shape.dimensions, d => d.ToString(CultureInfo.InvariantCulture)))}.");
                UnmanagedStorage.Copyto(@out, result, NPY_CASTING.NPY_SAME_KIND_CASTING, null);
                return @out;
            }
            // _ureduce indexes with (Ellipsis, *newaxes) for keepdims. Even when
            // there are no axes to insert, r[...] is a writable array view.
            return keepdims ? result.MarkExplicitZeroDimArray() : result.PyArray_Return();
        }

        /// <summary>
        ///     np.median's out checks, NumPy's statements: <c>_median</c> ends with <c>mean(part[indexer], axis=axis,
        ///     out=out)</c>, so the out <c>_ureduce</c> handed it (<see cref="UReduced.Target"/>: the caller's out, or keepdims'
        ///     <c>out[(Ellipsis,) + index_out]</c>) meets np.mean's add.reduce prologue over the MIDDLE SLICE of the partition —
        ///     the data with its reduced axis cut to the one or two central elements — before anything is computed: a
        ///     read-only out, then its rank and the reduction iterator's shapes, with NumPy's texts naming ufunc 'add'
        ///     (<c>operands could not be broadcast together with remapped shapes [original-&gt;remapped]: (3,)-&gt;(3) (1,4) </c>).
        /// </summary>
        /// <param name="prologue">The <c>_ureduce</c> prologue of the call (its data, the axis it reduces, its out view; the
        ///     out is not null).</param>
        /// <exception cref="ValueError">A read-only out (<c>output array is read-only</c>), an out of the wrong rank, or one with
        ///     a length-1 axis where the result is longer (mean's prologue texts).</exception>
        /// <exception cref="IncorrectShapeException">An out whose axes do not broadcast with the result's (NumPy's
        ///     remapped-shapes ValueError, the house type of a broadcast failure).</exception>
        /// <exception cref="TypeError">An out that is a C# scalar turned into a 0-d array (<c>return arrays must be of
        ///     ArrayType</c>).</exception>
        /// <remarks>
        ///     NumPy never builds the slice's shape from the reduced axis alone: <c>part.shape[axis] // 2</c> picks the middle,
        ///     an odd length keeps <c>slice(index, index + 1)</c> (one element) and an even one <c>slice(index - 1, index +
        ///     1)</c> (two; NONE for an empty axis, whose slice is <c>[-1:1]</c>). <c>axis=None</c> partitions the flattened data
        ///     and reduces its axis 0. The checks read shapes only, so the slice is never materialized
        ///     (<see cref="ReductionArguments.ValidateOperands(long[], bool[], bool, NDArray, NDArray, string)"/>).
        /// </remarks>
        private static void MedianOutChecks(UReduced prologue)
        {
            NDArray data = prologue.Data;
            long[] partDims;
            bool[] flags;
            if (prologue.Axis is null)
            {
                // `part = partition(a, kth, axis=None)` flattens; `axis = 0`.
                partDims = new[] { MedianMiddleExtent(data.size) };
                flags = new[] { true };
            }
            else
            {
                int axis = prologue.Axis.Value;
                partDims = (long[])data.Shape.dimensions.Clone();
                partDims[axis] = MedianMiddleExtent(partDims[axis]);
                flags = new bool[partDims.Length];
                flags[axis] = true;
            }

            // _mean's umr_sum(arr, axis, dtype, out, keepdims=False): the argument converters, then the wrapper's rank check
            // and the iterator's shapes.
            ReductionArguments.ValidateParsedArguments(prologue.Target, null);
            ReductionArguments.ValidateOperands(partDims, flags, keepdims: false, prologue.Target, null, "add");
        }

        /// <summary>
        ///     The length of np.median's middle slice along its reduced axis: <c>part[indexer]</c> with <c>index = n // 2</c>.
        /// </summary>
        /// <param name="n">The reduced axis's length.</param>
        /// <returns>1 for an odd length, 2 for an even one, 0 for an empty axis (<c>slice(-1, 1)</c> of nothing).</returns>
        private static long MedianMiddleExtent(long n) => n == 0 ? 0 : n % 2 == 1 ? 1 : 2;

        /// <summary>
        ///     Fills <paramref name="result"/> with the dtype's NaN — used for the empty-axis
        ///     median path (NumPy returns nan for the median of an empty slice). Decimal has
        ///     no NaN and no NumPy analogue here, so it falls back to 0.
        /// </summary>
        private static void FillWithNaN(NDArray result, NPTypeCode tc)
        {
            if (result.size == 0) return;
            object nan = tc switch
            {
                NPTypeCode.Double  => double.NaN,
                NPTypeCode.Single  => float.NaN,
                NPTypeCode.Half    => Half.NaN,
                NPTypeCode.Complex => new System.Numerics.Complex(double.NaN, double.NaN),
                NPTypeCode.Decimal => (object)0m,
                _                  => double.NaN,
            };
            result.Storage.InternalArray.Fill(nan);
        }

        /// <summary>
        ///     Result for np.nan* on a totally-empty input: the reduced shape (axes removed,
        ///     or set to 1 under keepdims), filled with NaN, dtype following nanmean (float
        ///     widths preserved, everything else → float64). The q dimension is dropped to
        ///     match NumPy's <c>return np.nanmean(a, axis, out, keepdims)</c> short-circuit.
        /// </summary>
        /// <param name="a">The empty data (some dimension is 0).</param>
        /// <param name="axisArr">The reduced axes, or null for every axis (an empty tuple reduces none).</param>
        /// <param name="keepdims">Whether the reduced axes stay with length one.</param>
        /// <param name="out">The caller's out (np.nanmean's: never a <c>_ureduce</c> view), or null.</param>
        /// <returns>The NaN result (a read-only 0-d scalar when every axis is reduced), or <paramref name="out"/> after the
        ///     store.</returns>
        /// <exception cref="AxisError">An axis is out of range.</exception>
        /// <exception cref="ValueError">An axis repeats; a read-only out; an out of the wrong rank or with a length-1 axis
        ///     where the result is longer (np.nanmean's add.reduce prologue texts, parity QA-31).</exception>
        /// <exception cref="IncorrectShapeException">An out whose axes do not broadcast with the result's (add.reduce's
        ///     remapped-shapes text).</exception>
        /// <exception cref="TypeError">An out that is a C# scalar turned into a 0-d array (<c>return arrays must be of
        ///     ArrayType</c>).</exception>
        /// <exception cref="ArgumentException">A backstop the prologue makes unreachable: the out's dimensions are not the
        ///     result's.</exception>
        /// <exception cref="InvalidCastException">The NaN does not cast to the out's dtype under np.copyto's same_kind rule (an
        ///     integer out).</exception>
        private NDArray BuildEmptyNanResult(NDArray a, int[] axisArr, bool keepdims, NDArray @out)
        {
            NPTypeCode tc =
                IsFloatTc(a.typecode)            ? a.typecode :
                a.typecode == NPTypeCode.Complex ? NPTypeCode.Complex :
                a.typecode == NPTypeCode.Decimal ? NPTypeCode.Decimal :
                                                   NPTypeCode.Double;

            int nd = a.ndim;
            // A null axis reduces every axis; an empty tuple reduces none (NumPy's normalize_axis_tuple of () is ()).
            bool reduceAll = axisArr == null;
            HashSet<int> axes = reduceAll ? null : new HashSet<int>(NormalizeAxes(axisArr, nd));

            long[] shapeArr;
            if (keepdims)
            {
                shapeArr = new long[nd];
                for (int i = 0; i < nd; i++)
                    shapeArr[i] = (reduceAll || axes.Contains(i)) ? 1L : a.Shape.dimensions[i];
            }
            else
            {
                var dims = new List<long>();
                if (!reduceAll)
                    for (int i = 0; i < nd; i++)
                        if (!axes.Contains(i)) dims.Add(a.Shape.dimensions[i]);
                shapeArr = dims.ToArray();   // length 0 → 0-D scalar
            }

            NDArray result = shapeArr.Length == 0
                ? NewArray(tc, new Shape(), true)
                : NewArray(tc, new Shape(shapeArr, copy: false), true);
            FillWithNaN(result, tc);

            if (@out is not null)
            {
                // NumPy answers an empty input with np.nanmean(a, axis, out=out, keepdims=keepdims), whose np.sum / np.mean
                // checks the CALLER's out in add.reduce's prologue against the input itself (no _ureduce view): read-only,
                // then the out's rank and the iterator's shapes, with NumPy's texts (parity QA-31; this used to compare the
                // result's shape with np.quantile's weighted-path text). The axes were normalized above.
                var reducedFlags = new bool[nd];
                for (int i = 0; i < nd; i++)
                    reducedFlags[i] = reduceAll || axes.Contains(i);
                ReductionArguments.ValidateParsedArguments(@out, null);
                ReductionArguments.ValidateOperands(a.Shape.dimensions, reducedFlags, keepdims, @out, null, "add");
                // Backstop: after the prologue the out has the result's dimensions exactly.
                if (!result.Shape.dimensions.SequenceEqual(@out.Shape.dimensions))
                    throw new ArgumentException(
                        $"Wrong shape of argument 'out', shape={string.Join(",", Array.ConvertAll(result.Shape.dimensions, d => d.ToString(CultureInfo.InvariantCulture)))} is required; " +
                        $"got shape={string.Join(",", Array.ConvertAll(@out.Shape.dimensions, d => d.ToString(CultureInfo.InvariantCulture)))}.");
                UnmanagedStorage.Copyto(@out, result, NPY_CASTING.NPY_SAME_KIND_CASTING, null);
                return @out;
            }
            // A fresh 0-d result (scalar q, axis=None — the np.median/percentile/quantile flat
            // forms) is a numpy SCALAR at the boundary: read-only (PyArray_Return semantics).
            return result.PyArray_Return();
        }

        // ── helpers ─────────────────────────────────────────────────────────────────

        /// <summary>True for the three dtypes that can carry a NaN (drives the np.nan* row path).</summary>
        internal static bool IsFloatTc(NPTypeCode tc) =>
            tc == NPTypeCode.Double || tc == NPTypeCode.Single || tc == NPTypeCode.Half;

        /// <summary>
        ///     Output-dtype rule, matching NumPy 2.x exactly (verified against 2.4.2):
        ///     <list type="bullet">
        ///       <item>Discrete methods index via <c>take</c> → preserve the input dtype
        ///             (bool→bool, int→int, float32→float32).</item>
        ///       <item>Continuous methods interpolate via <c>_lerp</c>, whose <c>diff_b_a * t</c> and <c>a + ...</c> promote
        ///             the data's dtype with t's:
        ///         <list type="bullet">
        ///           <item>an integer q ARRAY with an integer virtual index (weibull, averaged_inverted_cdf,
        ///                 interpolated_inverted_cdf: <paramref name="integerWeight"/>) → <c>result_type(data, q)</c>: int32
        ///                 for int32 data with an int8 q, int16 for uint8 data with an int16 q, int64 for a bool q (its
        ///                 arithmetic is int64), float64 for uint64 data, float16 for float16 data with an int8 q.</item>
        ///           <item>a float16 / float32 q ARRAY (<paramref name="qType"/>) → <c>result_type(data, q)</c>: float16 for
        ///                 bool / int8 / uint8 data with a float16 q, float32 for int16 / uint16 / char (or any of those with
        ///                 a float32 q) and float32 data, the data's own dtype for float16 / float32 data, float64 for
        ///                 int32 and wider.</item>
        ///           <item>integer / bool / char → float64.</item>
        ///           <item>float64 → float64.</item>
        ///           <item>float16 / float32 → float64 when <paramref name="weakQ"/> is
        ///                 false (a float64 q array, 0-d included, makes gamma a strong float64 that
        ///                 upcasts), but the input width is preserved for NumPy 2.4's
        ///                 <c>weak_q</c> (a Python int or float q: NEP50 weak promotion). This is
        ///                 also why np.median(float32)→float32.</item>
        ///         </list>
        ///       </item>
        ///     </list>
        ///     Decimal and Complex are NumSharp-only and always preserved.
        /// </summary>
        /// <param name="inTc">The data's dtype.</param>
        /// <param name="method">The estimation method.</param>
        /// <param name="weakQ">Whether q is a weak Python number (NumPy's <c>weak_q</c>).</param>
        /// <param name="qType">q's precision: Half or Single for a float16 / float32 q array, an integer q's dtype (Int64 for a
        ///     bool q), Double otherwise; ignored under a weak q.</param>
        /// <param name="integerWeight">Whether the lerp's weight is an integer array of <paramref name="qType"/> (see the
        ///     summary).</param>
        /// <returns>The result's dtype (the lerp's dtype for an interpolating method).</returns>
        /// <exception cref="NotSupportedException">A dtype the engine has no rule for.</exception>
        private static NPTypeCode ResolveOutputDtype(NPTypeCode inTc, QuantileMethod method, bool weakQ,
            NPTypeCode qType = NPTypeCode.Double, bool integerWeight = false)
        {
            if (IsDiscrete(method))
                return inTc;   // take() preserves the input dtype for every dtype

            // The int64 weight and a float16 / float32 q array: NumPy's own promotion of the data's dtype with t's (the
            // NumSharp-only decimal and complex keep their dtype, as the rules below do).
            if (inTc != NPTypeCode.Decimal && inTc != NPTypeCode.Complex)
            {
                if (integerWeight)
                    return DTypePromotion.PromoteTypes(inTc, qType);
                if (!weakQ && qType is NPTypeCode.Half or NPTypeCode.Single)
                    return DTypePromotion.PromoteTypes(inTc, qType);
            }

            // Continuous (interpolating) methods.
            switch (inTc)
            {
                case NPTypeCode.Boolean:
                case NPTypeCode.Byte:
                case NPTypeCode.SByte:
                case NPTypeCode.Int16:
                case NPTypeCode.UInt16:
                case NPTypeCode.Int32:
                case NPTypeCode.UInt32:
                case NPTypeCode.Int64:
                case NPTypeCode.UInt64:
                case NPTypeCode.Char:
                    return NPTypeCode.Double;
                case NPTypeCode.Half:
                case NPTypeCode.Single:
                    return weakQ ? inTc : NPTypeCode.Double;
                case NPTypeCode.Double:
                    return NPTypeCode.Double;
                case NPTypeCode.Decimal:
                    return NPTypeCode.Decimal;
                case NPTypeCode.Complex:
                    return NPTypeCode.Complex;
                default:
                    throw new NotSupportedException(inTc.ToString());
            }
        }

        /// <summary>
        ///     Managed quantile path for <see cref="System.Numerics.Complex"/> inputs.
        ///     Sorts each outer row lexicographically (Real first, Imaginary as
        ///     tie-break — matches NumPy's complex ordering for finite values) then computes each
        ///     <paramref name="q"/> via the requested <paramref name="method"/>.
        ///     Continuous methods interpolate between two adjacent sorted values
        ///     via <c>(1-γ)·a + γ·b</c>, which is well-defined for Complex.
        ///
        ///     Used because Complex has no total order and the IL quantile kernel
        ///     is integer/float only. Throughput is dominated by Array.Sort —
        ///     adequate for typical quantile workloads (np.median, np.percentile)
        ///     which are not in the hot path for most callers.
        /// </summary>
        /// <param name="srcBase">The staged rows, <paramref name="n"/> contiguous elements each.</param>
        /// <param name="outer">The row count.</param>
        /// <param name="n">The elements per row.</param>
        /// <param name="method">The quantile method.</param>
        /// <param name="q">The quantiles (fractions).</param>
        /// <param name="nQs">The quantile count.</param>
        /// <param name="dstBase">The result: quantile <c>qi</c> of row <c>r</c> at <c>qi * dstOuterStride + r</c>.</param>
        /// <param name="dstOuterStride">The distance between two quantiles' results (0 for a scalar q).</param>
        /// <param name="medianNaNCheck">True for <c>np.median</c> (not the NaN-ignoring median): NumPy's
        ///     <c>_median_nancheck</c> - a row holding a NaN in either part gives the element NumPy's complex order puts last
        ///     (see <see cref="LastNaNInNumPyOrder"/>) instead of the mean of the middle values.</param>
        /// <param name="medianMean">True for <c>np.median</c> / <c>np.nanmedian</c>: the result is NumPy's <c>np.mean</c> of
        ///     the central value(s) (<see cref="ComplexMedianMean"/>), not the quantile lerp at 0.5.</param>
        /// <remarks>
        ///     NumPy's <c>_median</c> partitions with <c>kth</c> including -1 when the dtype supports NaN, so the largest element
        ///     of its complex order (<c>CDOUBLE_LT</c>: <c>[R + Rj, R + nanj, nan + Rj, nan + nanj]</c>, NaNs last) sits last, and
        ///     <c>_median_nancheck</c> returns it when it is NaN. .NET's <see cref="double.CompareTo(double)"/> sorts a NaN FIRST,
        ///     so the sorted row's ends cannot answer it; the NaN element is found by its own scan (a NaN-free row is ordered the
        ///     same both ways, so its median is unchanged).
        /// </remarks>
        private static unsafe void ComputeComplexQuantile(
            System.Numerics.Complex* srcBase, long outer, int n,
            QuantileMethod method, double* q, int nQs,
            System.Numerics.Complex* dstBase, long dstOuterStride, bool medianNaNCheck = false, bool medianMean = false)
        {
            var scratch = new System.Numerics.Complex[n];
            for (long row = 0; row < outer; row++)
            {
                System.Numerics.Complex* srcRow = srcBase + row * n;
                // _median_nancheck: a NaN anywhere in the row makes the median the element NumPy's order puts last.
                if (medianNaNCheck && n > 0)
                {
                    int last = LastNaNInNumPyOrder(srcRow, n);
                    if (last >= 0)
                    {
                        for (int qi = 0; qi < nQs; qi++)
                            dstBase[qi * dstOuterStride + row] = srcRow[last];
                        continue;
                    }
                }
                for (int i = 0; i < n; i++) scratch[i] = srcRow[i];
                Array.Sort(scratch, ComplexLexicographicComparer.Instance);

                for (int qi = 0; qi < nQs; qi++)
                {
                    double qv = q[qi];
                    // np.median's `mean(part[indexer])`: the central element of an odd row, the central pair of an even one.
                    System.Numerics.Complex result = medianMean && n > 0
                        ? (n % 2 == 1 ? ComplexMedianMean(scratch[n / 2], default, 1)
                                      : ComplexMedianMean(scratch[n / 2 - 1], scratch[n / 2], 2))
                        : ComplexQuantileAtMethod(scratch, n, qv, method);
                    dstBase[qi * dstOuterStride + row] = result;
                }
            }
        }

        /// <summary>
        ///     NumPy's <c>np.mean</c> of a complex128 median's central value(s), statement for statement: <c>add.reduce</c>
        ///     starts its accumulator at the identity <c>0+0j</c> and adds the pairwise sum (<c>-0.0 + a [+ b]</c> per part),
        ///     then <c>true_divide</c> by the count as the complex <c>count+0j</c> (Smith's branch: <c>rat = 0 / count</c>,
        ///     <c>scl = 1 / (count + 0 * rat)</c>, <c>((s.re + s.im * rat) * scl, (s.im - s.re * rat) * scl)</c>).
        /// </summary>
        /// <param name="a">The first central value.</param>
        /// <param name="b">The second central value (ignored when <paramref name="count"/> is 1).</param>
        /// <param name="count">1 for an odd row, 2 for an even one.</param>
        /// <returns>The mean as NumPy computes it: a zero part comes out +0.0 (the identity), and an infinite part turns
        ///     the other into NaN through <c>inf * rat</c> (as NumPy's).</returns>
        private static System.Numerics.Complex ComplexMedianMean(System.Numerics.Complex a, System.Numerics.Complex b, int count)
        {
            // The identity first: `0.0 + (pairwise sum)`; the pairwise sum's own -0.0 start is exact (-0.0 + x == x).
            double sr = count == 2 ? 0.0 + (a.Real + b.Real) : 0.0 + a.Real;
            double si = count == 2 ? 0.0 + (a.Imaginary + b.Imaginary) : 0.0 + a.Imaginary;
            double divisorReal = count, divisorImag = 0.0;
            double rat = divisorImag / divisorReal;
            double scl = 1.0 / (divisorReal + divisorImag * rat);
            return new System.Numerics.Complex((sr + si * rat) * scl, (si - sr * rat) * scl);
        }

        /// <summary>
        ///     The position of the element NumPy's complex order puts LAST among a row's NaN-carrying elements (NumPy's
        ///     <c>CDOUBLE_LT</c>: <c>R + nanj</c> &lt; <c>nan + Rj</c> &lt; <c>nan + nanj</c>, all after every NaN-free value; within
        ///     <c>R + nanj</c> by the real part, within <c>nan + Rj</c> by the imaginary part), or -1 when the row holds no NaN.
        /// </summary>
        /// <param name="row">The row's first element.</param>
        /// <param name="n">The row's length (at least 1).</param>
        /// <returns>The index of the NaN element <c>_median_nancheck</c> returns, or -1.</returns>
        /// <remarks>
        ///     Probed against NumPy 2.4.2: <c>median([1+nanj, nan+1j, 2+3j])</c> is <c>nan+1j</c>, <c>median([nan+5j, nan+1j, 2])</c>
        ///     <c>nan+5j</c>, <c>median([1+nanj, 3+nanj, 2])</c> <c>3+nanj</c>, <c>median([nan+nanj, nan+1j, 2])</c> <c>nan+nanj</c>.
        ///     Between equal keys (the same class and the same non-NaN part, NaN payloads aside) NumPy's partition picks one
        ///     by its own swaps; this takes the last such element in memory order.
        /// </remarks>
        private static unsafe int LastNaNInNumPyOrder(System.Numerics.Complex* row, int n)
        {
            int best = -1, bestClass = 0;
            double bestKey = double.NegativeInfinity;
            for (int i = 0; i < n; i++)
            {
                bool realNaN = double.IsNaN(row[i].Real), imagNaN = double.IsNaN(row[i].Imaginary);
                if (!realNaN && !imagNaN)
                    continue;
                // 1: R + nanj (keyed by the real part), 2: nan + Rj (by the imaginary part), 3: nan + nanj (all equal).
                int cls = realNaN ? (imagNaN ? 3 : 2) : 1;
                double key = cls == 1 ? row[i].Real : cls == 2 ? row[i].Imaginary : 0.0;
                if (cls > bestClass || (cls == bestClass && key >= bestKey))
                {
                    best = i;
                    bestClass = cls;
                    bestKey = key;
                }
            }
            return best;
        }

        private static System.Numerics.Complex ComplexQuantileAtMethod(
            System.Numerics.Complex[] sorted, int n, double q, QuantileMethod method)
        {
            // Continuous (Linear / R-7) is the default; other methods adjust α, β.
            // For Complex we support every method by computing the fractional index
            // via the same rule used in the IL kernel and interpolating with the
            // Complex+double mixed operators.
            (double alpha, double beta, bool discrete) = MethodParameters(method);

            double virtualIndex;
            if (discrete)
            {
                virtualIndex = DiscreteIndex(n, q, method);
                int idx = (int)Math.Round(virtualIndex);
                if (idx < 0) idx = 0;
                if (idx >= n) idx = n - 1;
                return sorted[idx];
            }

            virtualIndex = ContinuousVirtualIndex(n, q, alpha, beta);
            int lo = (int)Math.Floor(virtualIndex);
            int hi = (int)Math.Ceiling(virtualIndex);
            if (lo < 0) lo = 0;
            if (hi >= n) hi = n - 1;
            double gamma = virtualIndex - lo;
            if (lo == hi) return sorted[lo];
            // Linear interpolation: (1-γ)·a + γ·b — both weights are complex numbers without an imaginary part, as NumPy's are.
            return NumSharp.Utilities.NDComplexMath.TextbookMultiply(new System.Numerics.Complex(1.0 - gamma, 0), sorted[lo])
                   + NumSharp.Utilities.NDComplexMath.TextbookMultiply(new System.Numerics.Complex(gamma, 0), sorted[hi]);
        }

        private static (double alpha, double beta, bool discrete) MethodParameters(QuantileMethod m)
        {
            switch (m)
            {
                case QuantileMethod.Linear:                  return (1.0, 1.0, false); // R-7
                case QuantileMethod.Lower:                   return (0, 0, true);
                case QuantileMethod.Higher:                  return (0, 0, true);
                case QuantileMethod.Nearest:                 return (0, 0, true);
                case QuantileMethod.Midpoint:                return (0.5, 0.5, false);
                case QuantileMethod.InvertedCdf:             return (0, 0, true);
                case QuantileMethod.AveragedInvertedCdf:     return (0, 1, false);
                case QuantileMethod.ClosestObservation:      return (0, 0, true);
                case QuantileMethod.InterpolatedInvertedCdf: return (0, 1, false);
                case QuantileMethod.Hazen:                   return (0.5, 0.5, false);
                case QuantileMethod.Weibull:                 return (0, 0, false);
                case QuantileMethod.MedianUnbiased:          return (1.0/3, 1.0/3, false);
                case QuantileMethod.NormalUnbiased:          return (3.0/8, 3.0/8, false);
                default: return (1.0, 1.0, false);
            }
        }

        private static double ContinuousVirtualIndex(int n, double q, double alpha, double beta)
        {
            // NumPy R-α,β rule: virtual_index = q*(n - α - β + 1) + α - 1
            return q * (n - alpha - beta + 1) + alpha - 1;
        }

        private static double DiscreteIndex(int n, double q, QuantileMethod method)
        {
            switch (method)
            {
                case QuantileMethod.Lower:   return Math.Floor(q * (n - 1));
                case QuantileMethod.Higher:  return Math.Ceiling(q * (n - 1));
                case QuantileMethod.Nearest: return Math.Round(q * (n - 1), MidpointRounding.ToEven);
                case QuantileMethod.InvertedCdf:        return Math.Max(0, Math.Ceiling(q * n) - 1);
                case QuantileMethod.ClosestObservation: return Math.Max(0, Math.Round(q * n - 0.5, MidpointRounding.ToEven) - 1);
                default: return q * (n - 1);
            }
        }

        private sealed class ComplexLexicographicComparer : System.Collections.Generic.IComparer<System.Numerics.Complex>
        {
            public static readonly ComplexLexicographicComparer Instance = new();
            public int Compare(System.Numerics.Complex x, System.Numerics.Complex y)
            {
                int r = x.Real.CompareTo(y.Real);
                if (r != 0) return r;
                return x.Imaginary.CompareTo(y.Imaginary);
            }
        }

        /// <summary>
        ///     <c>_ureduce</c>'s <c>axis = _nx.normalize_axis_tuple(axis, nd)</c> (median / percentile / quantile and their
        ///     nan twins): every axis range-checked first, then NumPy's plain "repeated axis".
        /// </summary>
        /// <param name="axes">The axes as given.</param>
        /// <param name="ndim">The input's rank.</param>
        /// <returns>The normalized axes in input order (empty for an empty tuple).</returns>
        /// <exception cref="AxisError">An axis is out of range.</exception>
        /// <exception cref="ValueError">An axis appears twice ("repeated axis" — NumPy passes no argname here).</exception>
        private static int[] NormalizeAxes(int[] axes, int ndim)
        {
            if (axes.Length == 0) return Array.Empty<int>();
            return Shape.normalize_axis_tuple(axes, ndim);
        }

        /// <summary>
        ///     <c>_ureduce</c>'s keepdims: the result viewed so every reduced axis of the data is back with length one,
        ///     after q's leading axes — NumPy's <c>r[(Ellipsis,) + index_r]</c> with <c>np.newaxis</c> at each reduced axis.
        /// </summary>
        /// <param name="result">The result: q's axes, then the kept axes.</param>
        /// <param name="source">The data.</param>
        /// <param name="axisArr">The reduced axes, or null for all of them.</param>
        /// <param name="keepdims">Whether to keep the reduced axes (false returns <paramref name="result"/>).</param>
        /// <param name="qNdim">How many leading axes of <paramref name="result"/> are q's.</param>
        /// <returns>A view of <paramref name="result"/> (its new axes of stride 0, NumPy's newaxis; owndata False), or
        ///     <paramref name="result"/> itself.</returns>
        private static NDArray ApplyKeepdims(NDArray result, NDArray source, int[] axisArr, bool keepdims, int qNdim)
        {
            if (!keepdims) return result;

            int qDim = qNdim;
            int srcNd = source.ndim;

            long[] outShape;
            // keepdims sets the REDUCED axes to 1: every axis for a null axis, none for an empty tuple (the branch below
            // keeps each of the result's dimensions then).
            if (axisArr == null)
            {
                outShape = new long[qDim + srcNd];
                for (int i = 0; i < qDim; i++) outShape[i] = result.Shape.dimensions[i];
                for (int i = 0; i < srcNd; i++) outShape[qDim + i] = 1;
            }
            else
            {
                int[] norm = NormalizeAxes(axisArr, srcNd);
                var axisSet = new HashSet<int>(norm);
                outShape = new long[qDim + srcNd];
                for (int i = 0; i < qDim; i++) outShape[i] = result.Shape.dimensions[i];

                int srcIdx = qDim;
                for (int i = 0; i < srcNd; i++)
                {
                    if (axisSet.Contains(i)) outShape[qDim + i] = 1;
                    else outShape[qDim + i] = result.Shape.dimensions[srcIdx++];
                }
            }

            // NumPy's `r[(Ellipsis,) + index_r]` with np.newaxis at every reduced axis: a VIEW of the result whose new axes
            // have stride 0 and whose other axes keep the result's own strides (probed 2.4.2:
            // np.median(F (2,3,4), axis=1, keepdims=True) has strides (8, 0, 16), owndata False; axis=None gives (0, 0, 0)).
            // A reshape here gave the new axes C-style strides and, over a non-contiguous result, could copy.
            var rs = result.Shape;
            int[] reducedAxes = axisArr == null ? null : NormalizeAxes(axisArr, srcNd);
            var strides = new long[outShape.Length];
            int fromResult = 0;
            for (int i = 0; i < outShape.Length; i++)
            {
                bool newAxis = i >= qDim && (reducedAxes == null || Array.IndexOf(reducedAxes, i - qDim) >= 0);
                strides[i] = newAxis ? 0 : rs.strides[fromResult++];
            }
            var view = new Shape(outShape, strides, rs.offset, rs.bufferSize > 0 ? rs.bufferSize : rs.size);
            return new NDArray(result.Storage.Alias(ref view)) { TensorEngine = result.TensorEngine };
        }

        /// <summary>
        ///     <c>_ureduce</c>'s keepdims out: <c>out[(Ellipsis,) + index_out]</c>, every reduced axis taken at 0 (every axis
        ///     for a flattened reduction) — the view the reduction writes into.
        /// </summary>
        /// <param name="out">The caller's out.</param>
        /// <param name="nd">The data's rank.</param>
        /// <param name="reduced">The normalized reduced axes, or null for every axis.</param>
        /// <returns>The view of <paramref name="out"/>.</returns>
        /// <exception cref="IndexError">An out of fewer dimensions than the data (NumPy's <c>too many indices for array:
        ///     array is 1-dimensional, but 2 were indexed</c>), or an empty axis where a reduced axis is taken at 0.</exception>
        private static NDArray KeepdimsOutTarget(NDArray @out, int nd, int[] reduced)
        {
            var index = new Slice[1 + nd];
            index[0] = Slice.Ellipsis;
            for (int d = 0; d < nd; d++)
                index[1 + d] = reduced is null || Array.IndexOf(reduced, d) >= 0 ? Slice.Index(0) : Slice.All;
            return @out[index];
        }

        /// <summary>
        ///     <c>PyArray_TakeFrom</c>'s checks of out (NumPy 2.5), shared with <c>np.take</c>
        ///     (<see cref="UnmanagedStorage.ValidateTakeOut"/>): the result's exact shape, the FORCECAST copy's cast of a text
        ///     out's contents into the data's dtype, and writeability (its WRITEBACKIFCOPY base). An out of any other dtype
        ///     is accepted and receives the result through an unsafe cast (NumPy 2.4's SAFE check of out's dtype to the
        ///     data's is gone; NumPy 2.5 only warns when the data's dtype does not reach out's under same_kind).
        /// </summary>
        /// <param name="target">The out the take writes (keepdims' view of the caller's).</param>
        /// <param name="resultShape">The result's shape.</param>
        /// <param name="data">The data (its dtype).</param>
        /// <exception cref="ValueError">Another shape (<c>output array does not match result of ndarray.take</c>), a text out
        ///     whose contents do not parse as the data's numbers (<c>invalid literal for int() with base 10:
        ///     np.str_('')</c>), or a read-only out (<c>WRITEBACKIFCOPY base is read-only</c>).</exception>
        /// <exception cref="UnicodeEncodeError">A text out holding non-ASCII text over fixed-width bytes data.</exception>
        private static void TakeOutChecks(NDArray target, long[] resultShape, NDArray data)
            => UnmanagedStorage.ValidateTakeOut(data, target, resultShape);

        /// <summary>
        ///     The checks of <c>_lerp</c>'s <c>add(a, diff_b_a * t, out=out)</c> before it writes, in the ufunc's order: out's
        ///     writeability, the same_kind cast of the lerp's dtype into out's, then the broadcast of the two inputs (the
        ///     result's shape each) with out — which may be larger than the result, but never stretched.
        /// </summary>
        /// <param name="target">The out the lerp writes.</param>
        /// <param name="lerpType">The lerp's dtype (the add's output).</param>
        /// <param name="resultShape">The result's shape.</param>
        /// <exception cref="NumSharpException">A read-only out: the <see cref="ValueError"/> <c>output array is read-only</c>
        ///     that <see cref="NumSharpException.ThrowIfNotWriteable"/> raises, checked first.</exception>
        /// <exception cref="ValueError">Shapes that do not broadcast (<c>operands could not be broadcast together with shapes
        ///     (2,) (2,) (3,) </c>) or would stretch out (<c>non-broadcastable output operand with shape (2,1) doesn't match
        ///     the broadcast shape (2,2)</c>).</exception>
        /// <exception cref="TypeError">A dtype the lerp's does not cast to under same_kind: NumPy's UFuncTypeError
        ///     <c>Cannot cast ufunc 'add' output from dtype('float64') to dtype('int64') with casting rule 'same_kind'</c>
        ///     (the type every ufunc out= route raises).</exception>
        private static void LerpOutChecks(NDArray target, NPTypeCode lerpType, long[] resultShape)
        {
            NumSharpException.ThrowIfNotWriteable(target.Shape, "output array");
            DType lerp = DType.From(lerpType);
            if (lerpType != target.typecode
                && !DTypeCasting.CanCastTypeTo(lerp, target.dtype, NPY_CASTING.NPY_SAME_KIND_CASTING))
                throw new UFuncOutputCastingError("add", 1, "same_kind", lerp, target.dtype, 2);

            // NpyIter's broadcast of (a, diff_b_a * t, out): right-aligned, a dimension of 1 stretches; out may not stretch.
            long[] outDims = target.Shape.dimensions;
            int nd = Math.Max(resultShape.Length, outDims.Length);
            var broadcast = new long[nd];
            bool compatible = true;
            for (int i = 0; i < nd; i++)
            {
                long r = i < nd - resultShape.Length ? 1 : resultShape[i - (nd - resultShape.Length)];
                long o = i < nd - outDims.Length ? 1 : outDims[i - (nd - outDims.Length)];
                if (r != o && r != 1 && o != 1)
                {
                    compatible = false;
                    break;
                }
                broadcast[i] = r == 1 ? o : r;
            }
            string result = PyTuple(resultShape), outShape = PyTuple(outDims);
            if (!compatible)
                throw new ValueError($"operands could not be broadcast together with shapes {result} {result} {outShape} ");
            if (!broadcast.AsSpan().SequenceEqual(outDims))
                throw new ValueError($"non-broadcastable output operand with shape {outShape} doesn't match the broadcast " +
                                     $"shape {PyTuple(broadcast)}");
        }

        /// <summary>
        ///     Whether out receives the lerp itself (the kernel writes out's dtype): a float or complex out other than the
        ///     lerp's dtype, whose t &gt;= 0.5 branch NumPy computes in out's dtype. An integer lerp (an integer q's weight
        ///     over integer data) takes one element, so its value cast afterwards is the same and it keeps its own buffer.
        /// </summary>
        /// <param name="lerpType">The lerp's dtype.</param>
        /// <param name="outType">out's dtype.</param>
        /// <param name="integerWeight">Whether the lerp runs with an integer weight (its float lerp, over float data, still
        ///     computes the out's branch in out's dtype).</param>
        /// <returns>True when the kernel must write out's dtype.</returns>
        private static bool LerpsIntoOut(NPTypeCode lerpType, NPTypeCode outType, bool integerWeight)
            => lerpType != outType
               && outType is NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double or NPTypeCode.Complex
               && lerpType is NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Double;

        /// <summary>
        ///     The result written where NumPy writes it: returned (keepdims applied; a 0-d result marked as NumPy's scalar),
        ///     or into out by its route — the take's unsafe cast and its NaN-slice <c>np.copyto</c> check, the lerp's
        ///     (broadcast) write, the nan forms' <c>out[...] = result</c>, or the legacy copy.
        /// </summary>
        /// <param name="resultRaw">The computed result: q's axes, then the kept axes.</param>
        /// <param name="a">The data.</param>
        /// <param name="axisArr">The reduced axes, or null.</param>
        /// <param name="keepdims">Whether the reduced axes are kept with length one.</param>
        /// <param name="qNdim">How many leading axes of the result are q's.</param>
        /// <param name="out">The caller's out, or null.</param>
        /// <param name="target">The view of out the reduction writes (keepdims), or out itself.</param>
        /// <param name="outRoute">0 none, 1 take, 2 lerp, 3 the nan forms (np.nanmedian too), 4 legacy, 5 np.median's mean
        ///     (its shapes already checked by <see cref="MedianOutChecks"/>).</param>
        /// <param name="staged">The staged data (the NaN-slice check of the take route), or null for an empty array.</param>
        /// <param name="keptDims">How many kept axes the data has (0: NumPy's <c>arr[-1, ...]</c> is a scalar).</param>
        /// <returns>The result, or <paramref name="out"/> itself.</returns>
        /// <exception cref="ArgumentException">The legacy route: out of another shape.</exception>
        /// <exception cref="InvalidCastException">The legacy route: the result's dtype does not cast to the out's under
        ///     np.copyto's same_kind rule (np.copyto's text). np.median's route stores unsafely and refuses no numeric
        ///     out.</exception>
        /// <exception cref="ValueError">The nan forms' assignment does not broadcast, or out is read-only.</exception>
        /// <exception cref="TypeError">The take route: a slice holding NaN is copied into an out the data's dtype does not
        ///     cast to under same_kind (NumPy's <c>np.copyto(result, arr[-1, ...], where=slices_having_nans)</c>: <c>Cannot
        ///     cast scalar from dtype('float64') to dtype('int64') according to the rule 'same_kind'</c>, "array data" with
        ///     kept axes) — after the take wrote out, as NumPy's does.</exception>
        private NDArray FinishResult(NDArray resultRaw, NDArray a, int[] axisArr, bool keepdims, int qNdim, NDArray @out,
            NDArray target, int outRoute, NDArray staged, int keptDims)
        {
            switch (outRoute)
            {
                case 0:
                    return FinalizeResult(resultRaw, a, axisArr, keepdims, qNdim, null);
                case 1:
                    // take(..., out=out): the values through an unsafe cast; then `np.copyto(result, arr[-1, ...],
                    // where=slices_having_nans)` (same_kind from the data's dtype) wherever a slice holds NaN.
                    UnmanagedStorage.Copyto(target, resultRaw, NPY_CASTING.NPY_UNSAFE_CASTING, null);
                    if (staged is not null && IsFloatTc(a.typecode)
                        && !DTypeCasting.CanCastTypeTo(a.dtype, target.dtype, NPY_CASTING.NPY_SAME_KIND_CASTING)
                        && HasNaN(staged))
                        throw new TypeError($"Cannot cast {(keptDims == 0 ? "scalar" : "array data")} from " +
                                            $"{a.dtype.ToString(true)} to {target.dtype.ToString(true)} according to the rule 'same_kind'");
                    return @out;
                case 2:
                    // _lerp's add / subtract wrote out (broadcast; the buffer already has out's dtype when the lerp computed
                    // in it). The NaN slices' np.copyto reaches every float / complex out under same_kind.
                    UnmanagedStorage.Copyto(target, resultRaw, NPY_CASTING.NPY_UNSAFE_CASTING, null);
                    // A TEXT out: the add (a number casts into text under same_kind) wrote it, and the subtract that follows
                    // has no loop for the text class its dtype= names (LerpTextOutError).
                    if (Backends.Strings.NDStringUfuncs.IsText(target))
                        throw LerpTextOutError(a, resultRaw.typecode, target);
                    return @out;
                case 3:
                    // the nan forms: `out[...] = result` — an array broadcast through the unsafe cast, but a 0-d result
                    // (a 0-d q over a flat line) is a NumPy SCALAR, stored by out's setitem.
                    if (resultRaw.ndim == 0)
                        StoreNumPyScalar(target, resultRaw);
                    else
                        UnmanagedStorage.Copyto(target, resultRaw, NPY_CASTING.NPY_UNSAFE_CASTING, null);
                    return @out;
                case 5:
                    // np.median: `mean(part[indexer], axis, out=out)` wrote the out _ureduce handed it (out itself, or keepdims'
                    // view). MedianOutChecks ran mean's prologue over it before the computation, so it has the result's
                    // dimensions exactly. The value goes in UNSAFELY, as mean's add.reduce store and its
                    // `true_divide(ret, rcount, out=ret, casting='unsafe')` put it (parity QA-55): an integer out takes the
                    // truncated median. Casting the finished median once is the same value as NumPy's two steps (the sum of
                    // the middles truncated, then divided by their count and truncated): trunc(trunc(s) / n) == trunc(s / n).
                    UnmanagedStorage.Copyto(target, resultRaw, NPY_CASTING.NPY_UNSAFE_CASTING, null);
                    return @out;
                default:
                    return FinalizeResult(resultRaw, a, axisArr, keepdims, qNdim, @out);
            }
        }

        /// <summary>
        ///     The layout of the nan forms' result along an axis: <c>_nanquantile_ureduce_func</c> calls
        ///     <c>np.apply_along_axis</c>, which fills a C-contiguous buffer of the kept axes followed by q's axes and returns
        ///     it transposed (q's axes where the reduced axis was), and then moves q's axes first with
        ///     <c>np.moveaxis(result, [axis + i for i in range(q.ndim)], range(q.ndim))</c> — a view that does not own its
        ///     data and whose q axes are the innermost in memory (F-ordered for one kept axis and a 1-d q). A scalar q leaves
        ///     the buffer's C order, still as a view.
        /// </summary>
        /// <param name="result">The computed result: q's axes, then the kept axes (C-contiguous).</param>
        /// <param name="qNdim">How many leading axes are q's.</param>
        /// <param name="numpyAxis">The axis NumPy's <c>_ureduce</c> handed the function (<see cref="UReduced.NumPyAxis"/>):
        ///     the reduced axis, or <c>-1</c> for merged axes.</param>
        /// <returns>The same values in NumPy's layout and, for merged axes with a q of two or more dimensions, NumPy's axis
        ///     order (see the remarks).</returns>
        /// <remarks>
        ///     NumPy computes <c>from_ax</c> from the axis it was handed. For one reduced axis that is the axis itself, so q's
        ///     axes come first. For merged axes it is <c>_ureduce</c>'s UNnormalized <c>-1</c>: <c>from_ax</c> is <c>[-1, 0,
        ///     ..., q.ndim - 2]</c>, which for a q of two or more dimensions moves q's LAST axis and the first kept axes to the
        ///     front instead (<c>np.nanquantile(arange(24.).reshape(2, 3, 4), q of shape (3, 2), axis=(1, 2))</c> is
        ///     <c>(2, 2, 3)</c> where <c>np.quantile</c> gives <c>(3, 2, 2)</c>; probed 2.4.2). The statements below are NumPy's,
        ///     so that order is reproduced; a 1-d q is not affected (its one axis is the last).
        /// </remarks>
        private static NDArray AlongAxisLayout(NDArray result, int qNdim, int numpyAxis)
        {
            if (qNdim == 0)
                return result.view();
            int nd = result.ndim;
            // The data apply_along_axis walks: the kept axes and the one reduced axis (merged axes are one); its
            // normalize_axis_index of the axis it was handed.
            int dataNdim = nd - qNdim + 1;
            int axis = numpyAxis < 0 ? numpyAxis + dataNdim : numpyAxis;
            var front = new int[qNdim];
            var back = new int[qNdim];
            var atAxis = new int[qNdim];
            var from = new int[qNdim];
            for (int i = 0; i < qNdim; i++)
            {
                front[i] = i;
                back[i] = nd - qNdim + i;
                atAxis[i] = axis + i;
                // `from_ax = [axis + i for i in range(q.ndim)]` with the axis AS HANDED (np.moveaxis normalizes it against the
                // result's rank): -1 for merged axes.
                from[i] = numpyAxis + i;
            }
            // apply_along_axis's buffer: the kept axes, then q's, in C order; it returns the buffer transposed with q's axes
            // where the reduced axis was (`buff.transpose(buff_permute)`), and nanquantile's moveaxis then views it.
            NDArray buffer = result.TensorEngine.MoveAxis(result, front, back).copy();
            NDArray applied = buffer.TensorEngine.MoveAxis(buffer, back, atAxis);
            return applied.TensorEngine.MoveAxis(applied, from, front);
        }

        /// <summary>
        ///     NumPy's <c>out[...] = result</c> when the result is a NumPy SCALAR (the nan forms' answer for a 0-d q over a flat
        ///     line): <c>PyArray_Pack</c> of the scalar into out's dtype (<see cref="ReductionInitial.PackNumPyScalar"/>). Only a
        ///     SIGNED integer out treats a NumPy scalar of another type as its own (<c>signed_integers_is_known_scalar_types</c>)
        ///     and stores it with its setitem: Python's <c>int()</c> (NaN and infinity raise), the C long conversion, then
        ///     <c>@TYPE@_safe_pyint_setitem</c>'s range check (an int8 / int16 / int32 out refuses a value outside its range).
        ///     Every other out (unsigned, bool, float, complex) knows only Python's own scalar types, so it CASTS the NumPy
        ///     scalar (<c>npy_cast_raw_scalar_item</c>): an unsigned out wraps a negative value and takes the cast's value for
        ///     NaN and infinity (0 into uint8, 2^63 into uint64), a bool out takes its truth. A text out or a text answer
        ///     (the weighted branch picks elements of S / U / StringDType data) keeps the string store.
        /// </summary>
        /// <param name="target">The out (or its keepdims view): one element.</param>
        /// <param name="scalar">The 0-d result.</param>
        /// <exception cref="ValueError">A read-only out (<c>assignment destination is read-only</c>, checked first, as
        ///     NumPy's subscript assignment does), or a NaN into a signed integer out (<c>cannot convert float NaN to
        ///     integer</c>).</exception>
        /// <exception cref="OverflowError">Into a signed integer out: an infinity (<c>cannot convert float infinity to
        ///     integer</c>), a value outside C long (<c>Python int too large to convert to C long</c>; C long is 64 bits here:
        ///     NumPy on Windows has a 32-bit long, and the LP64 (Linux / macOS) answer is the one pinned), or a value outside
        ///     the out's range (<c>Python integer 300 out of bounds for int8</c>).</exception>
        internal static unsafe void StoreNumPyScalar(NDArray target, NDArray scalar)
        {
            NumSharpException.ThrowIfNotWriteable(target.Shape);
            NPTypeCode tt = target.typecode;
            if (!tt.IsNumerical() || !scalar.typecode.IsNumerical())
            {
                // A text out or a text answer (S / U / StringDType: the weighted branch picks elements of text data) goes
                // through the string store, whose casts and refusals are the text paths' own.
                UnmanagedStorage.Copyto(target, scalar, NPY_CASTING.NPY_UNSAFE_CASTING, null);
                return;
            }

            byte* slot = stackalloc byte[ReductionInitial.SlotBytes];
            ReductionInitial.PackNumPyScalar(scalar.Storage.GetAtIndex(0), tt,
                new Span<byte>(slot, ReductionInitial.SlotBytes));
            using var packed = new NDArray(tt, Shape.Scalar, false);
            Buffer.MemoryCopy(slot, (byte*)packed.Address, packed.dtypesize, packed.dtypesize);
            // The packed element already has out's dtype, so the store is exact (and reaches a keepdims view's element).
            UnmanagedStorage.Copyto(target, packed, NPY_CASTING.NPY_UNSAFE_CASTING, null);
        }

        /// <summary>Whether a float array holds a NaN anywhere (any of its lines holds one).</summary>
        /// <param name="x">The array.</param>
        /// <returns>True when an element is NaN.</returns>
        private static bool HasNaN(NDArray x)
        {
            using var nan = x.TensorEngine.IsNan(x, null, null, null);
            return nan.TensorEngine.Any(nan);
        }

        /// <summary>
        ///     The lookups of an array with no element (the take's index check, or <c>arr[previous_indexes]</c> /
        ///     <c>arr[next_indexes]</c>): each index of the plan in q's order must lie in <c>[-n, n)</c>.
        /// </summary>
        /// <param name="raw">The plan's raw indexes (2 per quantile).</param>
        /// <param name="qLen">The number of quantiles.</param>
        /// <param name="slot">0 for the previous (or taken) index, 1 for the next one.</param>
        /// <param name="n">The axis' length.</param>
        /// <exception cref="IndexOutOfRangeException">NumPy's IndexError <c>index k is out of bounds for axis 0 with size
        ///     n</c> for the first index out of range (k as computed).</exception>
        private static void CheckLookups(long[] raw, int qLen, int slot, long n)
        {
            for (int j = 0; j < qLen; j++)
            {
                long k = raw[2 * j + slot];
                if (k < -n || k >= n)
                    throw new IndexOutOfRangeException(string.Create(CultureInfo.InvariantCulture, $"index {k} is out of bounds for axis 0 with size {n}"));
            }
        }

        /// <summary>The ascending distinct values of a list (the partition's kth list).</summary>
        /// <param name="values">The values (not modified).</param>
        /// <returns>A new sorted array without repeats.</returns>
        private static int[] SortedDistinct(int[] values)
        {
            var sorted = (int[])values.Clone();
            Array.Sort(sorted);
            int u = 0;
            for (int i = 0; i < sorted.Length; i++)
                if (u == 0 || sorted[u - 1] != sorted[i])
                    sorted[u++] = sorted[i];
            Array.Resize(ref sorted, u);
            return sorted;
        }

        /// <summary>
        ///     NumPy's refusal at <c>_lerp</c>'s second statement over a TEXT out: <c>subtract(b, diff_b_a * (1 - t),
        ///     out=out, where=t &gt;= 0.5, casting='unsafe', dtype=type(out.dtype))</c> fixes the loop's output to out's class
        ///     (<c>StrDType</c>, <c>BytesDType</c> or <c>StringDType</c>), and no subtract loop produces text. The first
        ///     statement, <c>add(a, diff_b_a * t, out=out)</c>, already wrote out: a number casts into text under same_kind
        ///     (<c>np.percentile(np.array([3, 1, 2]), 50, out=np.zeros((), 'U6'))</c> raises with <c>'2.0'</c> in out, probed).
        /// </summary>
        /// <param name="a">The data (<c>b</c> has its dtype).</param>
        /// <param name="lerpType">The lerp's dtype, which is also <c>diff_b_a * (1 - t)</c>'s: the data's dtype promoted
        ///     with the weight's.</param>
        /// <param name="target">The text out.</param>
        /// <returns>The exception (not thrown): <c>ufunc 'subtract' did not contain a loop with signature matching types
        ///     (&lt;class 'numpy.dtypes.Int64DType'&gt;, &lt;class 'numpy.dtypes.Float64DType'&gt;) -&gt; &lt;class
        ///     'numpy.dtypes.StrDType'&gt;</c>.</returns>
        /// <remarks>
        ///     NumPy's out then holds the add's value at every position; NumSharp's holds the lerp, which differs from it only
        ///     in the last bits of the positions whose weight is at least 0.5 (where NumPy's subtract would have written).
        /// </remarks>
        private static UFuncNoLoopError LerpTextOutError(NDArray a, NPTypeCode lerpType, NDArray target)
            => Backends.Strings.NDStringUfuncs.VStringNoLoop("subtract",
                new[] { a.dtype.Meta, DType.From(lerpType).Meta }, target.dtype.Meta);

        /// <summary>NumPy's TypeError for <c>_lerp</c>'s <c>b - a</c> over bool data.</summary>
        /// <returns>The exception to throw.</returns>
        private static TypeError QuantileBooleanSubtractError()
            => new TypeError("numpy boolean subtract, the `-` operator, is not supported, use the "
                             + "bitwise_xor, the `^` operator, or the logical_xor function instead.");

        /// <summary>A shape as NumPy prints it in error texts: <c>(2,3)</c>, <c>(3,)</c>, <c>()</c>.</summary>
        /// <param name="dims">The dimensions.</param>
        /// <returns>The text.</returns>
        private static string PyTuple(long[] dims)
            => dims.Length == 0 ? "()" : dims.Length == 1 ? string.Create(CultureInfo.InvariantCulture, $"({dims[0]},)") : "(" + string.Join(",", Array.ConvertAll(dims, d => d.ToString(CultureInfo.InvariantCulture))) + ")";

        private static int TypeSize(NPTypeCode tc) => tc switch
        {
            NPTypeCode.Boolean => 1,
            NPTypeCode.Byte    => 1,
            NPTypeCode.SByte   => 1,
            NPTypeCode.Int16   => 2,
            NPTypeCode.UInt16  => 2,
            NPTypeCode.Half    => 2,
            NPTypeCode.Char    => 2,
            NPTypeCode.Int32   => 4,
            NPTypeCode.UInt32  => 4,
            NPTypeCode.Single  => 4,
            NPTypeCode.Int64   => 8,
            NPTypeCode.UInt64  => 8,
            NPTypeCode.Double  => 8,
            NPTypeCode.Decimal => 16,
            NPTypeCode.Complex => 16,
            _                  => throw new NotSupportedException(tc.ToString()),
        };
    }
}
