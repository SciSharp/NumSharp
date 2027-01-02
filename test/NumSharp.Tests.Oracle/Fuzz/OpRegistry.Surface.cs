using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using NumSharp;
using NumSharp.IO;

namespace NumSharp.Tests.Fuzz
{
    /// <summary>
    ///     The C# side of <c>test/oracle/gen_surface_oracle.py</c>: the APIs the coverage inventory lists as available but
    ///     unproven — the np.linalg Array-API forms, the histogram family, array_equiv, the memory predicates,
    ///     broadcast_shapes, apply_along_axis / apply_over_axes, bmat, the text formatters, the ndarray members and the
    ///     attributes of finfo, iinfo, dtype, ndarray.flags and poly1d. Each op key is the API's own name, so the coverage
    ///     join credits the contracts to it.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     Every adapter calls the public NumSharp member the way a C# port of the NumPy call would, and converts only
    ///     what C# cannot spell the NumPy way: a function argument arrives as a name from the generator's menu
    ///     (<see cref="AlongAxisFunc"/>, <see cref="OverAxesFunc"/>), two views of one buffer as step recipes
    ///     (<see cref="ApplySteps"/>), a Python list or scalar result as NumPy's <c>repr</c> text (<see cref="PyRepr"/>).
    ///     A converter must never repair a NumSharp answer: it formats or wraps it, so a wrong value stays wrong.
    ///     </para>
    ///     <para>
    ///     Reached from the default branches of <c>ApplyExtended</c>, <c>ApplyTuple</c>, <c>ApplyText</c> and
    ///     <c>ApplyDtype</c>; an unknown key still throws <see cref="NotSupportedException"/> there.
    ///     </para>
    /// </remarks>
    public static partial class OpRegistry
    {
        // ---- array and scalar results -----------------------------------------------------------------------------

        /// <summary>The surface tier's array / scalar ops (a scalar is returned as a 0-d array).</summary>
        /// <param name="op">The corpus op key.</param>
        /// <param name="p">The case params.</param>
        /// <param name="ops">The reconstructed operands.</param>
        /// <returns>NumSharp's result.</returns>
        /// <exception cref="NotSupportedException">The key is not a surface op either (an unregistered key).</exception>
        internal static NDArray ApplySurface(string op, IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops)
        {
            if (TryApplyIndexedBinarySurface(op, p, ops, out NDArray indexed))
                return indexed;
            switch (op)
            {
                case "from_dlpack":
                    return np.from_dlpack(ops[0], copy: p["copy"].ValueKind == JsonValueKind.Null ? null : p["copy"].GetBoolean());
                case "ndarray.__dlpack__":
                {
                    using NumSharp.Interop.DLPackCapsule capsule = ops[0].__dlpack__();
                    return np.from_dlpack(capsule);
                }
                case "errstate":
                {
                    using IDisposable scope = np.errstate(all: SurfNullableStr(p, "all"), over: SurfNullableStr(p, "over"));
                    NDArray where = p.ContainsKey("where") ? ops[^2] : null;
                    NDArray output = p.ContainsKey("where") ? ops[^1] : null;
                    return SurfStr(p, "ufunc") switch
                    {
                        "divide" => np.divide(ops[0], ops[1], output, where),
                        "sqrt" => np.sqrt(ops[0]),
                        "exp" => np.exp(ops[0]),
                        "add" => np.add(ops[0], ops[1]),
                        "subtract" => np.subtract(ops[0], ops[1]),
                        "multiply" => np.multiply(ops[0], ops[1]),
                        "log" => np.log(ops[0], output, where),
                        "log2" => np.log2(ops[0], output, where),
                        "log10" => np.log10(ops[0], output, where),
                        "log1p" => np.log1p(ops[0], output, where),
                        "arcsin" => np.arcsin(ops[0], output, where),
                        "arccos" => np.arccos(ops[0], output, where),
                        "arccosh" => np.arccosh(ops[0], output, where),
                        "arctanh" => np.arctanh(ops[0], output, where),
                        "reciprocal" => np.reciprocal(ops[0], output, where),
                        "square" => np.square(ops[0], output, where),
                        _ => throw new NotSupportedException("Unknown floating-point oracle ufunc.")
                    };
                }
                case "ufunc.add.outer":
                case "ufunc.subtract.outer":
                case "ufunc.multiply.outer":
                case "ufunc.true_divide.outer":
                case "ufunc.floor_divide.outer":
                case "ufunc.power.outer":
                case "ufunc.float_power.outer":
                case "ufunc.remainder.outer":
                case "ufunc.fmod.outer":
                case "ufunc.maximum.outer":
                case "ufunc.minimum.outer":
                case "ufunc.fmax.outer":
                case "ufunc.fmin.outer":
                case "ufunc.equal.outer":
                case "ufunc.not_equal.outer":
                case "ufunc.less.outer":
                case "ufunc.less_equal.outer":
                case "ufunc.greater.outer":
                case "ufunc.greater_equal.outer":
                case "ufunc.logical_and.outer":
                case "ufunc.logical_or.outer":
                case "ufunc.logical_xor.outer":
                case "ufunc.bitwise_and.outer":
                case "ufunc.bitwise_or.outer":
                case "ufunc.bitwise_xor.outer":
                case "ufunc.left_shift.outer":
                case "ufunc.right_shift.outer":
                case "ufunc.gcd.outer":
                case "ufunc.lcm.outer":
                case "ufunc.hypot.outer":
                case "ufunc.arctan2.outer":
                case "ufunc.logaddexp.outer":
                case "ufunc.logaddexp2.outer":
                case "ufunc.nextafter.outer":
                case "ufunc.copysign.outer":
                case "ufunc.heaviside.outer":
                case "ufunc.ldexp.outer":
                {
                    DType dtype = p.ContainsKey("dtype") ? SurfDType(p, "dtype") : null;
                    NDArray output = p.ContainsKey("out") ? ops[2] : null;
                    NDArray where = p.ContainsKey("mask") ? ops[^1] : null;
                    using IDisposable errors = p.ContainsKey("err") ? np.errstate(all: SurfStr(p, "err")) : null;
                    return op switch
                    {
                        "ufunc.add.outer" => np.ufunc.add.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.subtract.outer" => np.ufunc.subtract.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.multiply.outer" => np.ufunc.multiply.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.true_divide.outer" => np.ufunc.true_divide.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.floor_divide.outer" => np.ufunc.floor_divide.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.power.outer" => np.ufunc.power.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.float_power.outer" => np.ufunc.float_power.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.remainder.outer" => np.ufunc.remainder.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.fmod.outer" => np.ufunc.fmod.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.maximum.outer" => np.ufunc.maximum.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.minimum.outer" => np.ufunc.minimum.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.fmax.outer" => np.ufunc.fmax.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.fmin.outer" => np.ufunc.fmin.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.equal.outer" => np.ufunc.equal.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.not_equal.outer" => np.ufunc.not_equal.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.less.outer" => np.ufunc.less.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.less_equal.outer" => np.ufunc.less_equal.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.greater.outer" => np.ufunc.greater.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.greater_equal.outer" => np.ufunc.greater_equal.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.logical_and.outer" => np.ufunc.logical_and.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.logical_or.outer" => np.ufunc.logical_or.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.logical_xor.outer" => np.ufunc.logical_xor.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.bitwise_and.outer" => np.ufunc.bitwise_and.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.bitwise_or.outer" => np.ufunc.bitwise_or.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.bitwise_xor.outer" => np.ufunc.bitwise_xor.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.left_shift.outer" => np.ufunc.left_shift.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.right_shift.outer" => np.ufunc.right_shift.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.gcd.outer" => np.ufunc.gcd.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.lcm.outer" => np.ufunc.lcm.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.hypot.outer" => np.ufunc.hypot.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.arctan2.outer" => np.ufunc.arctan2.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.logaddexp.outer" => np.ufunc.logaddexp.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.logaddexp2.outer" => np.ufunc.logaddexp2.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.nextafter.outer" => np.ufunc.nextafter.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.copysign.outer" => np.ufunc.copysign.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.heaviside.outer" => np.ufunc.heaviside.outer(ops[0], ops[1], output, where, dtype),
                        "ufunc.ldexp.outer" => np.ufunc.ldexp.outer(ops[0], ops[1], output, where, dtype),
                        _ => throw new InvalidOperationException($"Unregistered ufunc outer operation '{op}'.")
                    };
                }
                case "ufunc.subtract.reduce":
                case "ufunc.true_divide.reduce":
                case "ufunc.floor_divide.reduce":
                case "ufunc.power.reduce":
                case "ufunc.float_power.reduce":
                case "ufunc.remainder.reduce":
                case "ufunc.fmod.reduce":
                case "ufunc.left_shift.reduce":
                case "ufunc.right_shift.reduce":
                case "ufunc.gcd.reduce":
                case "ufunc.lcm.reduce":
                case "ufunc.hypot.reduce":
                case "ufunc.arctan2.reduce":
                case "ufunc.logaddexp.reduce":
                case "ufunc.logaddexp2.reduce":
                case "ufunc.nextafter.reduce":
                case "ufunc.copysign.reduce":
                case "ufunc.heaviside.reduce":
                case "ufunc.subtract.accumulate":
                case "ufunc.true_divide.accumulate":
                case "ufunc.floor_divide.accumulate":
                case "ufunc.power.accumulate":
                case "ufunc.float_power.accumulate":
                case "ufunc.remainder.accumulate":
                case "ufunc.fmod.accumulate":
                case "ufunc.left_shift.accumulate":
                case "ufunc.right_shift.accumulate":
                case "ufunc.gcd.accumulate":
                case "ufunc.lcm.accumulate":
                case "ufunc.hypot.accumulate":
                case "ufunc.arctan2.accumulate":
                case "ufunc.logaddexp.accumulate":
                case "ufunc.logaddexp2.accumulate":
                case "ufunc.nextafter.accumulate":
                case "ufunc.copysign.accumulate":
                case "ufunc.heaviside.accumulate":
                case "ufunc.subtract.reduceat":
                case "ufunc.true_divide.reduceat":
                case "ufunc.floor_divide.reduceat":
                case "ufunc.power.reduceat":
                case "ufunc.float_power.reduceat":
                case "ufunc.remainder.reduceat":
                case "ufunc.fmod.reduceat":
                case "ufunc.left_shift.reduceat":
                case "ufunc.right_shift.reduceat":
                case "ufunc.gcd.reduceat":
                case "ufunc.lcm.reduceat":
                case "ufunc.hypot.reduceat":
                case "ufunc.arctan2.reduceat":
                case "ufunc.logaddexp.reduceat":
                case "ufunc.logaddexp2.reduceat":
                case "ufunc.nextafter.reduceat":
                case "ufunc.copysign.reduceat":
                case "ufunc.heaviside.reduceat":
                case "ufunc.ldexp.reduce":
                    return ApplyOrderedFold(op, p, ops);
                case "ufunc.equal.reduce":
                case "ufunc.not_equal.reduce":
                case "ufunc.less.reduce":
                case "ufunc.less_equal.reduce":
                case "ufunc.greater.reduce":
                case "ufunc.greater_equal.reduce":
                case "ufunc.equal.accumulate":
                case "ufunc.not_equal.accumulate":
                case "ufunc.less.accumulate":
                case "ufunc.less_equal.accumulate":
                case "ufunc.greater.accumulate":
                case "ufunc.greater_equal.accumulate":
                case "ufunc.equal.reduceat":
                case "ufunc.not_equal.reduceat":
                case "ufunc.less.reduceat":
                case "ufunc.less_equal.reduceat":
                case "ufunc.greater.reduceat":
                case "ufunc.greater_equal.reduceat":
                    return ApplyComparisonReduction(op, p, ops);
                case "ufunc.logical_and.reduce":
                case "ufunc.logical_or.reduce":
                case "ufunc.logical_xor.reduce":
                case "ufunc.bitwise_and.reduce":
                case "ufunc.bitwise_or.reduce":
                case "ufunc.bitwise_xor.reduce":
                {
                    NDAxis? axis = SurfaceUfuncAxis(p);
                    DType dtype = p.ContainsKey("dtype") ? SurfDType(p, "dtype") : null;
                    NDArray output = p.ContainsKey("out") ? ops[1] : null;
                    NDArray mask = p.ContainsKey("mask") ? ops[^1] : null;
                    object initial = !p.TryGetValue("initial", out JsonElement init) ? Missing.Value
                        : init.ValueKind is JsonValueKind.Null ? null : init.GetInt64();
                    bool keepdims = ParseKeepdims(p);
                    return op switch
                    {
                        "ufunc.logical_and.reduce" => np.ufunc.logical_and.reduce(ops[0], axis, dtype, output, keepdims, initial, mask),
                        "ufunc.logical_or.reduce" => np.ufunc.logical_or.reduce(ops[0], axis, dtype, output, keepdims, initial, mask),
                        "ufunc.logical_xor.reduce" => np.ufunc.logical_xor.reduce(ops[0], axis, dtype, output, keepdims, initial, mask),
                        "ufunc.bitwise_and.reduce" => np.ufunc.bitwise_and.reduce(ops[0], axis, dtype, output, keepdims, initial, mask),
                        "ufunc.bitwise_or.reduce" => np.ufunc.bitwise_or.reduce(ops[0], axis, dtype, output, keepdims, initial, mask),
                        _ => np.ufunc.bitwise_xor.reduce(ops[0], axis, dtype, output, keepdims, initial, mask)
                    };
                }
                case "ufunc.logical_and.accumulate":
                case "ufunc.logical_or.accumulate":
                case "ufunc.logical_xor.accumulate":
                case "ufunc.bitwise_and.accumulate":
                case "ufunc.bitwise_or.accumulate":
                case "ufunc.bitwise_xor.accumulate":
                {
                    NDAxis? axis = SurfaceUfuncAxis(p);
                    DType dtype = p.ContainsKey("dtype") ? SurfDType(p, "dtype") : null;
                    NDArray output = p.ContainsKey("out") ? ops[1] : null;
                    return op switch
                    {
                        "ufunc.logical_and.accumulate" => np.ufunc.logical_and.accumulate(ops[0], axis, dtype, output),
                        "ufunc.logical_or.accumulate" => np.ufunc.logical_or.accumulate(ops[0], axis, dtype, output),
                        "ufunc.logical_xor.accumulate" => np.ufunc.logical_xor.accumulate(ops[0], axis, dtype, output),
                        "ufunc.bitwise_and.accumulate" => np.ufunc.bitwise_and.accumulate(ops[0], axis, dtype, output),
                        "ufunc.bitwise_or.accumulate" => np.ufunc.bitwise_or.accumulate(ops[0], axis, dtype, output),
                        _ => np.ufunc.bitwise_xor.accumulate(ops[0], axis, dtype, output)
                    };
                }
                case "ufunc.logical_and.reduceat":
                case "ufunc.logical_or.reduceat":
                case "ufunc.logical_xor.reduceat":
                case "ufunc.bitwise_and.reduceat":
                case "ufunc.bitwise_or.reduceat":
                case "ufunc.bitwise_xor.reduceat":
                {
                    NDAxis? axis = SurfaceUfuncAxis(p);
                    DType dtype = p.ContainsKey("dtype") ? SurfDType(p, "dtype") : null;
                    NDArray output = p.ContainsKey("out") ? ops[1] : null;
                    int[] indices = ParseIntArray(p["indices"]);
                    return op switch
                    {
                        "ufunc.logical_and.reduceat" => np.ufunc.logical_and.reduceat(ops[0], indices, axis, dtype, output),
                        "ufunc.logical_or.reduceat" => np.ufunc.logical_or.reduceat(ops[0], indices, axis, dtype, output),
                        "ufunc.logical_xor.reduceat" => np.ufunc.logical_xor.reduceat(ops[0], indices, axis, dtype, output),
                        "ufunc.bitwise_and.reduceat" => np.ufunc.bitwise_and.reduceat(ops[0], indices, axis, dtype, output),
                        "ufunc.bitwise_or.reduceat" => np.ufunc.bitwise_or.reduceat(ops[0], indices, axis, dtype, output),
                        _ => np.ufunc.bitwise_xor.reduceat(ops[0], indices, axis, dtype, output)
                    };
                }
                case "ufunc.fmax.reduce":
                case "ufunc.fmin.reduce":
                case "ufunc.add.reduce":
                case "ufunc.multiply.reduce":
                case "ufunc.maximum.reduce":
                case "ufunc.minimum.reduce":
                {
                    NDAxis? axis = SurfaceUfuncAxis(p);
                    DType dtype = p.ContainsKey("dtype") ? SurfDType(p, "dtype") : null;
                    NDArray output = p.ContainsKey("out") ? ops[1] : null;
                    NDArray mask = p.ContainsKey("mask") ? ops[^1] : null;
                    object initial = !p.TryGetValue("initial", out JsonElement init) ? Missing.Value
                        : init.ValueKind is JsonValueKind.Null ? null : init.GetInt64();
                    bool keepdims = ParseKeepdims(p);
                    return op switch
                    {
                        "ufunc.fmax.reduce" => np.ufunc.fmax.reduce(ops[0], axis, dtype, output, keepdims, initial, mask),
                        "ufunc.fmin.reduce" => np.ufunc.fmin.reduce(ops[0], axis, dtype, output, keepdims, initial, mask),
                        "ufunc.add.reduce" => np.ufunc.add.reduce(ops[0], axis, dtype, output, keepdims, initial, mask),
                        "ufunc.multiply.reduce" => np.ufunc.multiply.reduce(ops[0], axis, dtype, output, keepdims, initial, mask),
                        "ufunc.maximum.reduce" => np.ufunc.maximum.reduce(ops[0], axis, dtype, output, keepdims, initial, mask),
                        _ => np.ufunc.minimum.reduce(ops[0], axis, dtype, output, keepdims, initial, mask)
                    };
                }
                case "ufunc.fmax.reduceat":
                case "ufunc.fmin.reduceat":
                case "ufunc.add.reduceat":
                case "ufunc.multiply.reduceat":
                case "ufunc.maximum.reduceat":
                case "ufunc.minimum.reduceat":
                case "ufunc.fmax.accumulate":
                case "ufunc.fmin.accumulate":
                case "ufunc.add.accumulate":
                case "ufunc.multiply.accumulate":
                case "ufunc.maximum.accumulate":
                case "ufunc.minimum.accumulate":
                {
                    NDAxis? axis = SurfaceUfuncAxis(p);
                    DType dtype = p.ContainsKey("dtype") ? SurfDType(p, "dtype") : null;
                    NDArray output = ops.Length > 1 ? ops[1] : null;
                    return op switch
                    {
                        "ufunc.fmax.reduceat" => np.ufunc.fmax.reduceat(ops[0], ParseIntArray(p["indices"]), axis, dtype, output),
                        "ufunc.fmin.reduceat" => np.ufunc.fmin.reduceat(ops[0], ParseIntArray(p["indices"]), axis, dtype, output),
                        "ufunc.add.reduceat" => np.ufunc.add.reduceat(ops[0], ParseIntArray(p["indices"]), axis, dtype, output),
                        "ufunc.multiply.reduceat" => np.ufunc.multiply.reduceat(ops[0], ParseIntArray(p["indices"]), axis, dtype, output),
                        "ufunc.maximum.reduceat" => np.ufunc.maximum.reduceat(ops[0], ParseIntArray(p["indices"]), axis, dtype, output),
                        "ufunc.minimum.reduceat" => np.ufunc.minimum.reduceat(ops[0], ParseIntArray(p["indices"]), axis, dtype, output),
                        "ufunc.fmax.accumulate" => np.ufunc.fmax.accumulate(ops[0], axis, dtype, output),
                        "ufunc.fmin.accumulate" => np.ufunc.fmin.accumulate(ops[0], axis, dtype, output),
                        "ufunc.add.accumulate" => np.ufunc.add.accumulate(ops[0], axis, dtype, output),
                        "ufunc.multiply.accumulate" => np.ufunc.multiply.accumulate(ops[0], axis, dtype, output),
                        "ufunc.maximum.accumulate" => np.ufunc.maximum.accumulate(ops[0], axis, dtype, output),
                        _ => np.ufunc.minimum.accumulate(ops[0], axis, dtype, output)
                    };
                }
                case "ufunc.add.at":
                case "ufunc.maximum.at":
                case "ufunc.subtract.at":
                case "ufunc.multiply.at":
                case "ufunc.true_divide.at":
                case "ufunc.remainder.at":
                case "ufunc.minimum.at":
                case "ufunc.fmax.at":
                case "ufunc.fmin.at":
                case "ufunc.logical_and.at":
                case "ufunc.logical_or.at":
                case "ufunc.logical_xor.at":
                case "ufunc.bitwise_and.at":
                case "ufunc.bitwise_or.at":
                case "ufunc.bitwise_xor.at":
                case "ufunc.negative.at":
                case "ufunc.absolute.at":
                case "ufunc.square.at":
                {
                    object indices = SurfaceAtIndex(p["indices"], ops);
                    switch (op)
                    {
                        case "ufunc.add.at": np.ufunc.add.at(ops[0], indices, ops[1]); break;
                        case "ufunc.maximum.at": np.ufunc.maximum.at(ops[0], indices, ops[1]); break;
                        case "ufunc.subtract.at": np.ufunc.subtract.at(ops[0], indices, ops[1]); break;
                        case "ufunc.multiply.at": np.ufunc.multiply.at(ops[0], indices, ops[1]); break;
                        case "ufunc.true_divide.at": np.ufunc.true_divide.at(ops[0], indices, ops[1]); break;
                        case "ufunc.remainder.at": np.ufunc.remainder.at(ops[0], indices, ops[1]); break;
                        case "ufunc.minimum.at": np.ufunc.minimum.at(ops[0], indices, ops[1]); break;
                        case "ufunc.fmax.at": np.ufunc.fmax.at(ops[0], indices, ops[1]); break;
                        case "ufunc.fmin.at": np.ufunc.fmin.at(ops[0], indices, ops[1]); break;
                        case "ufunc.logical_and.at": np.ufunc.logical_and.at(ops[0], indices, ops[1]); break;
                        case "ufunc.logical_or.at": np.ufunc.logical_or.at(ops[0], indices, ops[1]); break;
                        case "ufunc.logical_xor.at": np.ufunc.logical_xor.at(ops[0], indices, ops[1]); break;
                        case "ufunc.bitwise_and.at": np.ufunc.bitwise_and.at(ops[0], indices, ops[1]); break;
                        case "ufunc.bitwise_or.at": np.ufunc.bitwise_or.at(ops[0], indices, ops[1]); break;
                        case "ufunc.bitwise_xor.at": np.ufunc.bitwise_xor.at(ops[0], indices, ops[1]); break;
                        case "ufunc.negative.at": np.ufunc.negative.at(ops[0], indices); break;
                        case "ufunc.absolute.at": np.ufunc.absolute.at(ops[0], indices); break;
                        case "ufunc.square.at": np.ufunc.square.at(ops[0], indices); break;
                    }
                    return ops[0];
                }
                case "isnat":
                {
                    using NDArray temporal = ops[0].view(np.dtype(SurfStr(p, "dtype")));
                    return np.isnat(temporal);
                }
                case "is_busday":
                    return ApplyIsBusday(p, ops);
                case "busday_count":
                case "busday_offset":
                {
                    DType day = np.dtype("M8[D]");
                    using NDArray dates = ops[0].view(day);
                    using NDArray holidays = ops[2].view(day);
                    string week = SurfStr(p, "weekmask");
                    if (op == "busday_count")
                    {
                        using NDArray ends = ops[1].view(day);
                        return np.busday_count(dates, ends, weekmask: week, holidays: holidays);
                    }
                    using NDArray shifted = np.busday_offset(dates, ops[1], SurfStr(p, "roll"), weekmask: week, holidays: holidays);
                    if (shifted.dtype != day)
                        throw new InvalidOperationException($"busday_offset produced {shifted.dtype}, expected {day}.");
                    return shifted.view(DType.Int64);
                }
                case "genfromtxt":
                    return (NDArray)SurfaceGenFromTxt(p, false);
                case "linalg.cross": return np.linalg.cross(ops[0], ops[1], SurfInt(p, "axis"));
                case "linalg.diagonal": return np.linalg.diagonal(ops[0], SurfInt(p, "offset"));
                case "linalg.outer": return np.linalg.outer(ops[0], ops[1]);
                case "linalg.trace":
                    return np.linalg.trace(ops[0], SurfInt(p, "offset"), SurfDType(p, "dtype"));
                case "histogram_bin_edges": return HistogramBinEdges(p, ops);
                case "array_equiv": return NDArray.Scalar(np.array_equiv(ops[0], ops[1]));
                // The scalar-type section: a class's isinstance / issubclass checks, np.True_ / np.False_ and
                // np.longdouble's array facets.
                case "sctype": return ScalarTypeCheck(p, ops);
                case "True_": return BoolScalarFacet(np.True_, p);
                case "False_": return BoolScalarFacet(np.False_, p);
                case "longdouble": return LongDoubleFacet(p);
                case "ScalarType": return ScalarTypeListFacet(p);
                case "shares_memory":
                case "may_share_memory":
                    return MemoryPredicate(op, p, ops);
                case "broadcast_shapes":
                {
                    var shapes = p["shapes"].EnumerateArray()
                        .Select(s => new Shape(s.EnumerateArray().Select(x => x.GetInt64()).ToArray())).ToArray();
                    return np.array(np.broadcast_shapes(shapes).dimensions.ToArray());
                }
                case "apply_along_axis":
                {
                    // apply_along_axis leaves every array the callback returns to the CALLER (documented ownership:
                    // a callback may return an array it keeps), so the per-slice results of the menu functions are
                    // released by this scope; only the reassembled result leaves it.
                    using var scope = NDScope.Open();
                    return scope.Returns(np.apply_along_axis(AlongAxisFunc(p["func"].GetString()), SurfInt(p, "axis"),
                                                             ops[0]));
                }
                case "apply_over_axes":
                {
                    // The same ownership rule: each per-axis result the callback returns is the caller's.
                    using var scope = NDScope.Open();
                    var f = OverAxesFunc(p["func"].GetString());
                    var axes = p["axes"];
                    return scope.Returns(axes.ValueKind == JsonValueKind.Array
                        ? np.apply_over_axes(f, ops[0], axes.EnumerateArray().Select(x => x.GetInt32()).ToArray())
                        : np.apply_over_axes(f, ops[0], axes.GetInt32()));
                }
                case "bmat": return Bmat(p, ops);
                // A numeric dtype's result; a text dtype's case is the text kind (ApplySurfaceText's "fromiter").
                case "fromiter": return FromIterCall(p);
                case "fromfunction":
                    // numpy.ma's menu (FromFunctionFunc, OpRegistry.MaSurface). No scope, as np.ma.fromfunction's replay:
                    // the menu callbacks dispose their own temporaries and np.fromfunction releases its grids, so a leak
                    // inside np.fromfunction itself stays visible to the leak sweep.
                    return np.fromfunction(FromFunctionFunc(SurfStr(p, "func")),
                                           new Shape(p["shape"].EnumerateArray().Select(x => x.GetInt64()).ToArray()),
                                           SurfDType(p, "dtype"));
                case "sliding_window_view":
                {
                    var window = new Shape(p["window"].EnumerateArray().Select(x => x.GetInt64()).ToArray());
                    var axisElement = p["axis"];
                    NDAxis? axis = axisElement.ValueKind switch
                    {
                        JsonValueKind.Null => null,
                        JsonValueKind.Array => (NDAxis?)axisElement.EnumerateArray().Select(x => x.GetInt32()).ToArray(),
                        _ => (NDAxis?)axisElement.GetInt32(),
                    };
                    return np.lib.stride_tricks.sliding_window_view(ops[0], window, axis);
                }
                case "ndarray.shape": return np.array(ops[0].shape);
                // numpy.shape(a): NumSharp's np.shape, the tuple as an int64 array.
                case "shape": return np.array(np.shape(ops[0]));
                // numpy.ndim(a): NumSharp's np.ndim, the rank as an int64 0-d array.
                case "ndim": return NDArray.Scalar((long)np.ndim(ops[0]));
                case "cumulative_sum":
                case "cumulative_prod":
                {
                    // NumSharp's own np.cumulative_sum / np.cumulative_prod (NumPy's _cumulative_func), keyword for keyword.
                    int? axis = SurfNullableInt(p, "axis");
                    DType dtype = SurfDType(p, "dtype");
                    bool include = p.TryGetValue("include_initial", out var ii) && ii.GetBoolean();
                    return op == "cumulative_sum"
                        ? np.cumulative_sum(ops[0], axis: axis, dtype: dtype, include_initial: include)
                        : np.cumulative_prod(ops[0], axis: axis, dtype: dtype, include_initial: include);
                }
                case "ndarray.tofile":
                {
                    using var stream = new MemoryStream();
                    ops[0].tofile(stream, SurfStr(p, "sep"), SurfStr(p, "format"));
                    return np.array(stream.ToArray());
                }
                case "ndarray.to_device":
                    return ops[0].to_device(SurfStr(p, "device"),
                                            p.TryGetValue("stream", out var stream2) && stream2.ValueKind != JsonValueKind.Null
                                                ? stream2.GetInt64()
                                                : null);
                case "ndarray.setfield":
                {
                    object value = p.TryGetValue("value_operand", out var vi) ? ops[vi.GetInt32()] : PyNumber(p["value"]);
                    ops[0].setfield(value, SurfStr(p, "dtype"), SurfInt(p, "offset"));
                    return ops[0];
                }
                // A poly1d OWNS its coefficient array (Dispose releases it), so returning .coeffs hands that ownership
                // to the caller, which disposes the result; a member that returns anything else disposes the polynomial.
                case "poly1d.coeffs": return new poly1d(ops[0]).coeffs;
                case "poly1d.c": return new poly1d(ops[0]).c;
                case "poly1d.coef": return new poly1d(ops[0]).coef;
                case "poly1d.coefficients": return new poly1d(ops[0]).coefficients;
                case "poly1d.order":
                {
                    using var poly = new poly1d(ops[0]);
                    return NDArray.Scalar((long)poly.order);
                }
                case "poly1d.o":
                {
                    using var poly = new poly1d(ops[0]);
                    return NDArray.Scalar((long)poly.o);
                }
                case "poly1d.deriv":
                {
                    using var poly = new poly1d(ops[0]);
                    return poly.deriv(SurfInt(p, "m")).coeffs;
                }
                case "poly1d.integ":
                {
                    // k: NumPy's integration constants (null = the default 0); the array is this adapter's own.
                    using NDArray k = p.TryGetValue("k", out var kv) && kv.ValueKind == JsonValueKind.Array
                        ? np.array(kv.EnumerateArray().Select(x => x.GetDouble()).ToArray())
                        : null;
                    using var poly = new poly1d(ops[0]);
                    return poly.integ(SurfInt(p, "m"), k).coeffs;
                }
                // poly1d.r / poly1d.roots = np.roots(coeffs): a fresh array the caller disposes, so the polynomial (which
                // owns its coefficients) is released here. The cases keep np.roots off its companion-matrix path (at most
                // one term after stripping), so no LAPACK backend is needed.
                case "poly1d.r":
                {
                    using var poly = new poly1d(ops[0]);
                    return poly.r;
                }
                case "poly1d.roots":
                {
                    using var poly = new poly1d(ops[0]);
                    return poly.roots;
                }
            }
            if (op.StartsWith("finfo.", StringComparison.Ordinal))
                return FinfoAttribute(op.Substring("finfo.".Length), np.finfo(SurfStr(p, "dtype")));
            if (op.StartsWith("iinfo.", StringComparison.Ordinal))
                return IinfoAttribute(op.Substring("iinfo.".Length), np.iinfo(SurfStr(p, "dtype")));
            if (op.StartsWith("ndarray.flags.", StringComparison.Ordinal))
                return FlagAttribute(op.Substring("ndarray.flags.".Length), ops[0].flags);
            // The iteration objects, the buffer size, ndarray.data and np.frompyfunc (OpRegistry.Surface.Objects.cs).
            if (TrySurfaceObject(op, p, ops, out var objectResult))
                return objectResult;
            return ApplyUnaryAtSurface(op, p, ops);
        }

        // ---- tuple results ----------------------------------------------------------------------------------------

        /// <summary>The surface tier's tuple ops: the histogram family and ndarray.base.</summary>
        /// <param name="op">The corpus op key.</param>
        /// <param name="p">The case params.</param>
        /// <param name="ops">The reconstructed operands.</param>
        /// <returns>The slots, in NumPy's tuple order.</returns>
        /// <exception cref="NotSupportedException">The key is not a surface tuple op either.</exception>
        internal static NDArray[] ApplySurfaceTuple(string op, IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops)
        {
            switch (op)
            {
                case "ufunc.divmod.outer":
                {
                    DType dtype = p.ContainsKey("dtype") ? SurfDType(p, "dtype") : null;
                    (NDArray Quotient, NDArray Remainder) output = p.ContainsKey("out") ? (ops[2], ops[3]) : default;
                    NDArray where = p.ContainsKey("mask") ? ops[^1] : null;
                    (NDArray quotient, NDArray remainder) = np.ufunc.divmod.outer(ops[0], ops[1], output, where, dtype);
                    return [quotient, remainder];
                }
                case "genfromtxt":
                {
                    NDMaskedArray masked = (NDMaskedArray)SurfaceGenFromTxt(p, true);
                    return new[] { masked._data, masked._mask };
                }
                case "histogram":
                {
                    var r = Histogram(p, ops);
                    return new[] { r.hist, r.bin_edges };
                }
                case "histogram2d":
                {
                    var r = Histogram2d(p, ops);
                    return new[] { r.H, r.xedges, r.yedges };
                }
                case "histogramdd":
                {
                    var r = Histogramdd(p, ops);
                    return new[] { r.H }.Concat(r.edges).ToArray();
                }
                case "ndarray.base":
                {
                    var view = ApplySteps(ops[0], p["views"][0]);
                    try
                    {
                        var b = view.@base;
                        return b is null ? Array.Empty<NDArray>() : new[] { b };
                    }
                    finally
                    {
                        ReleaseView(view, ops[0]);   // base holds its own reference to the owner's storage
                    }
                }
                // The iteration objects' tuple results and np.frompyfunc's two-output form; unknown keys throw there.
                default:
                    return SurfaceObjectTuple(op, p, ops);
            }
        }

        // ---- text results -----------------------------------------------------------------------------------------

        /// <summary>The surface tier's text ops: the formatters, tolist / tofile text, device and the str-valued
        /// attributes.</summary>
        /// <param name="op">The corpus op key.</param>
        /// <param name="p">The case params.</param>
        /// <param name="ops">The reconstructed operands.</param>
        /// <returns>NumSharp's text (a Python list or tuple as NumPy's <c>repr</c>).</returns>
        /// <exception cref="NotSupportedException">The key is not a surface text op either.</exception>
        internal static string ApplySurfaceText(string op, IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops)
        {
            if (op == "floating_error_protocol")
                return ApplyFloatingErrorProtocol(p);
            if (op == "ufunc_object")
                return UFuncObjectText(p, ops);
            if (op == "array_dispatch")
                return ArrayDispatchText(p);
            if (op == "array_exchange")
                return ApplyArrayExchange(p);
            if (op == "record_metadata")
                return ApplyRecordMetadata(p);
            if (op == "numpy_version")
                return ApplyNumpyVersion(p);
            if (op == "runtime_metadata")
                return ApplyRuntimeMetadata(p);
            if (op == "random_protocol")
                return ApplyRandomProtocols(p);
            if (op.StartsWith("recfunctions.", StringComparison.Ordinal))
                return ApplyRecFunctions(op["recfunctions.".Length..], p);
            switch (op)
            {
                case "ndarray.__dlpack_device__": return ops[0].__dlpack_device__().ToString();
                case "dtypes.register_dlpack_dtype": return ApplyDLPackRegistration(p);
                case "ctypeslib.as_array":
                case "ctypeslib.as_ctypes":
                case "ctypeslib.load_library": return ApplyCtypesLib(op, p);
                case "geterr":
                {
                    using IDisposable scope = np.errstate(all: SurfNullableStr(p, "all") ?? "warn",
                        under: SurfNullableStr(p, "under") ?? "ignore", divide: SurfNullableStr(p, "divide"),
                        invalid: SurfNullableStr(p, "invalid"), over: SurfNullableStr(p, "over"));
                    return string.Join(",", np.geterr().Values);
                }
                case "seterr":
                {
                    using IDisposable scope = np.errstate(all: "ignore");
                    Dictionary<string, string> previous = np.seterr(all: SurfNullableStr(p, "all"), divide: SurfNullableStr(p, "divide"));
                    return string.Join(",", previous.Values) + "/" + string.Join(",", np.geterr().Values);
                }
                case "geterrcall":
                {
                    string kind = SurfNullableStr(p, "handler");
                    using StringWriter writer = kind == "writer" ? new StringWriter(CultureInfo.InvariantCulture) : null;
                    Action<string, int> callback = static (_, _) => { };
                    object handler = kind == "writer" ? writer : kind is null ? null : callback;
                    using IDisposable scope = np.errstate(call: handler);
                    if (kind is null)
                        return PyRepr(np.geterrcall());
                    if (kind == "nested")
                    {
                        bool disabled;
                        using (np.errstate(call: null))
                            disabled = np.geterrcall() is null;
                        return PyRepr(disabled) + "/" + PyRepr(ReferenceEquals(handler, np.geterrcall()));
                    }
                    return PyRepr(ReferenceEquals(handler, np.geterrcall()));
                }
                case "seterrcall":
                {
                    using IDisposable scope = np.errstate(call: null, all: "call");
                    List<(string kind, int flags)> events = new List<(string kind, int flags)>();
                    Action<string, int> handler = (kind, flags) => events.Add((kind, flags));
                    object previous = np.seterrcall(handler);
                    using NDArray result = np.divide(ops[0], ops[1]);
                    return PyRepr(previous) + "/" + string.Join(",", events.Select(item => $"{item.kind}:{item.flags}"));
                }
                case "datetime_as_string":
                {
                    using NDArray temporal = ops[0].view(np.dtype(SurfStr(p, "dtype")));
                    using NDArray formatted = np.datetime_as_string(temporal, SurfNullableStr(p, "unit"), SurfStr(p, "tz"));
                    StringBuilder text = new(formatted.dtype.str);
                    text.Append(':');
                    for (long i = 0; i < formatted.size; i++)
                    {
                        if (i != 0)
                            text.Append('|');
                        text.Append((string)formatted.GetAtIndex(i));
                    }
                    return text.ToString();
                }
                case "busdaycalendar":
                {
                    DType day = np.dtype("M8[D]");
                    using NDArray holidays = ops[0].view(day);
                    NDBusinessDayCalendar calendar = np.busdaycalendar(SurfStr(p, "weekmask"), holidays);
                    using NDArray week = calendar.weekmask;
                    using NDArray normalized = calendar.holidays;
                    using NDArray counts = normalized.view(DType.Int64);
                    return PyRepr(week.tolist()) + "/" + PyRepr(counts.tolist());
                }
                case "rec.fromarrays":
                {
                    using NDRecArray records = np.rec.fromarrays(ops, formats: SurfNullableStr(p, "formats"), names: SurfStr(p, "names"));
                    return PackedRecordText(records);
                }
                case "rec.array":
                case "rec.find_duplicate":
                case "rec.format_parser.dtype":
                case "rec.fromfile":
                case "rec.fromrecords":
                case "rec.fromstring":
                    return ApplyRecordConstructor(op, p);
                case "record_operator":
                    return ApplyRecordOperator(p);
                case "record.__getitem__":
                case "record.__repr__":
                case "record.__str__":
                case "record.pprint":
                case "recarray.__repr__":
                case "recarray.__str__":
                case "recarray.field":
                case "memmap.__repr__":
                case "memmap.__str__":
                    return ApplyRecordProtocol(op, p);
                case "masked_container":
                    return ApplyMaskedContainer(p);
                case "masked_records":
                    return ApplyMaskedRecords(p);
                case "existing_array_protocol":
                    return ApplyExistingArrayProtocol(p);
                case "array_metadata":
                case "array_mutation":
                case "array_protocol":
                    return ApplyArrayLifecycle(op, p);
                case "mrecords":
                    return ApplyMRecords(p);
                case "fromregex":
                {
                    string text = SurfStr(p, "text");
                    using TextReader reader = new StringReader(text);
                    using Stream stream = p["binary"].GetBoolean() ? new MemoryStream(Encoding.Latin1.GetBytes(text)) : null;
                    using NDArray records = np.fromregex((object)stream ?? reader, SurfStr(p, "regexp"), np.dtype(SurfStr(p, "dtype")));
                    return PackedRecordText(records);
                }
                case "genfromtxt.records":
                {
                    bool mask = p.TryGetValue("usemask", out JsonElement option) && option.GetBoolean();
                    object result = SurfaceGenFromTxt(p, mask);
                    return LoadedRecordText(result);
                }
                case "array2string":
                    return np.array2string(ops[0],
                        max_line_width: SurfNullableInt(p, "max_line_width"),
                        precision: SurfNullableInt(p, "precision"),
                        suppress_small: p.TryGetValue("suppress_small", out var ss) ? ss.GetBoolean() : null,
                        separator: p.TryGetValue("separator", out var sep) ? sep.GetString() : " ",
                        prefix: p.TryGetValue("prefix", out var pre) ? pre.GetString() : "",
                        threshold: SurfNullableInt(p, "threshold"),
                        edgeitems: SurfNullableInt(p, "edgeitems"),
                        sign: p.TryGetValue("sign", out var sg) ? sg.GetString()[0] : null,
                        floatmode: p.TryGetValue("floatmode", out var fm) ? fm.GetString() : null,
                        suffix: p.TryGetValue("suffix", out var suf) ? suf.GetString() : "");
                case "format_float_positional":
                    return np.format_float_positional(FormatFloatArgument(p, ops),
                        precision: SurfNullableInt(p, "precision"),
                        unique: !p.TryGetValue("unique", out var u) || u.GetBoolean(),
                        fractional: !p.TryGetValue("fractional", out var fr) || fr.GetBoolean(),
                        trim: p.TryGetValue("trim", out var tr) ? tr.GetString() : "k",
                        sign: p.TryGetValue("sign", out var sp) && sp.GetBoolean(),
                        pad_left: SurfNullableInt(p, "pad_left"),
                        pad_right: SurfNullableInt(p, "pad_right"),
                        min_digits: SurfNullableInt(p, "min_digits"));
                case "format_float_scientific":
                    return np.format_float_scientific(FormatFloatArgument(p, ops),
                        precision: SurfNullableInt(p, "precision"),
                        unique: !p.TryGetValue("unique", out var u2) || u2.GetBoolean(),
                        trim: p.TryGetValue("trim", out var tr2) ? tr2.GetString() : "k",
                        sign: p.TryGetValue("sign", out var sp2) && sp2.GetBoolean(),
                        pad_left: SurfNullableInt(p, "pad_left"),
                        exp_digits: SurfNullableInt(p, "exp_digits"),
                        min_digits: SurfNullableInt(p, "min_digits"));
                case "base_repr":
                    return np.base_repr(PyInt(p["number"]), SurfInt(p, "base"), SurfInt(p, "padding"));
                case "binary_repr":
                    return np.binary_repr(PyInt(p["num"]), SurfNullableInt(p, "width"));
                case "typename": return np.typename(SurfStr(p, "char"));
                // The scalar-type section: a class's own attributes, np.typecodes, the repr of np.sctypeDict's string values.
                case "sctype": return ScalarTypeAttribute(p);
                case "typecodes": return TypeCodes(p);
                case "sctypeDict": return SctypeDictRepr(p);
                case "datetime_data":
                {
                    var (unit, count) = np.datetime_data(SurfStr(p, "dtype"));
                    return "(" + PyRepr(unit) + ", " + PyRepr(count) + ")";
                }
                case "ndarray.bit_count":
                case "ndarray.numerator":
                case "ndarray.denominator":
                case "ndarray.is_integer":
                case "ndarray.as_integer_ratio":
                    return ScalarNumericMember(op, p, ops[0]);
                case "ndarray.tolist": return PyRepr(ops[0].tolist());
                case "fromiter":
                {
                    // np.fromiter into a U / S dtype: the case records NumPy's repr of the result (values and dtype in one
                    // text, since the array record reads numeric dtypes only); np.array_repr is NumSharp's twin of it.
                    using var result = FromIterCall(p);
                    return np.array_repr(result);
                }
                case "ndarray.tofile":
                {
                    using var stream = new MemoryStream();
                    ops[0].tofile(stream, SurfStr(p, "sep"), SurfStr(p, "format"));
                    return Encoding.Latin1.GetString(stream.ToArray());
                }
                case "ndarray.device": return ops[0].device;
                case "iinfo.kind": return np.iinfo(SurfStr(p, "dtype")).kind.ToString();
                case "poly1d.variable":
                {
                    using var poly = new poly1d(ops[0], variable: SurfNullableStr(p, "variable"));
                    return poly.variable;
                }
            }
            if (op.StartsWith("dtype.", StringComparison.Ordinal))
                return DTypeAttribute(op.Substring("dtype.".Length), np.dtype(SurfStr(p, "dtype")));
            // flatiter.coords, nditer's text members, the print options and ndarray.data's text members.
            if (TrySurfaceObjectText(op, p, ops, out var objectText))
                return objectText;
            throw new NotSupportedException($"text op '{op}' is not registered in OpRegistry");
        }

        private static string ScalarNumericMember(string op, IReadOnlyDictionary<string, JsonElement> p, NDArray operand)
        {
            using NDArray scalar = NDArray.Scalar(operand.GetAtIndex(0), np.dtype(SurfStr(p, "dtype")));
            switch (op)
            {
                case "ndarray.bit_count": return scalar.bit_count().ToString(CultureInfo.InvariantCulture);
                case "ndarray.numerator":
                {
                    NDArray numerator = scalar.numerator;
                    if (!ReferenceEquals(numerator, scalar))
                    {
                        numerator.Dispose();
                        throw new InvalidOperationException("The numerator must be the integer scalar itself.");
                    }
                    return Convert.ToString(numerator.GetAtIndex(0), CultureInfo.InvariantCulture);
                }
                case "ndarray.denominator": return scalar.denominator.ToString(CultureInfo.InvariantCulture);
                case "ndarray.is_integer": return scalar.is_integer() ? "True" : "False";
                case "ndarray.as_integer_ratio":
                {
                    (BigInteger numerator, BigInteger denominator) = scalar.as_integer_ratio();
                    return string.Create(CultureInfo.InvariantCulture, $"({numerator}, {denominator})");
                }
                default: throw new NotSupportedException(op);
            }
        }

        private static string LoadedRecordText(object result)
        {
            switch (result)
            {
                case NDMaskedArray masked:
                    using (NDArray values = masked._data)
                    using (NDArray mask = masked._mask)
                        return PackedRecordText(values) + "/" + PackedRecordText(mask);
                case NDArray data:
                    using (data)
                        return PackedRecordText(data);
                case Array columns:
                    List<string> rendered = new(columns.Length);
                    foreach (object column in columns)
                        rendered.Add(LoadedRecordText(column));
                    return string.Join(";", rendered);
                default:
                    throw new InvalidOperationException("Unexpected result from genfromtxt.");
            }
        }

        // ---- dtype results ----------------------------------------------------------------------------------------

        /// <summary>The surface tier's dtype ops: ndarray.dtype, finfo.dtype, iinfo.dtype (of a dtype string or of a scalar class), np.sctypeDict's values and np.longdouble.</summary>
        /// <param name="op">The corpus op key.</param>
        /// <param name="p">The case params.</param>
        /// <param name="ops">The reconstructed operands.</param>
        /// <returns>The dtype's type code (compared by NumPy name).</returns>
        /// <exception cref="NotSupportedException">The key is not a surface dtype op either.</exception>
        internal static NPTypeCode ApplySurfaceDtype(string op, IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops)
            => op switch
            {
                "ndarray.dtype" => ops[0].dtype.typecode,
                // finfo / iinfo of a scalar CLASS (the scalar-type section) rather than of a dtype string.
                "finfo.dtype" when IsScalarTypeDtypeCase(p) => ScalarTypeDtype("finfo", p),
                "iinfo.dtype" when IsScalarTypeDtypeCase(p) => ScalarTypeDtype("iinfo", p),
                "finfo.dtype" => np.finfo(SurfStr(p, "dtype")).dtype.typecode,
                "iinfo.dtype" => np.iinfo(SurfStr(p, "dtype")).dtype.typecode,
                // The scalar-type section's relatives: np.sctypeDict's dtype per key, np.longdouble.
                "sctypeDict" => np.sctypeDict[SurfStr(p, "key")].typecode,
                "longdouble" => np.longdouble.typecode,
                _ => throw new NotSupportedException($"dtype op '{op}' is not registered in OpRegistry"),
            };

        // ---- the histogram family ---------------------------------------------------------------------------------

        /// <summary>np.histogram with NumPy's polymorphic <c>bins</c> (an int, an estimator name or an edge array).</summary>
        /// <param name="p">The case params (<c>bins</c> / <c>bins_operand</c>, <c>range</c>, <c>density</c>,
        /// <c>weights_operand</c>).</param>
        /// <param name="ops">Operand 0 is the sample; the others are edges / weights named by index.</param>
        /// <returns>NumSharp's (hist, bin_edges).</returns>
        private static np.HistogramResult Histogram(IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops)
        {
            var range = SurfRange(p);
            bool density = p.TryGetValue("density", out var d) && d.ValueKind == JsonValueKind.True;
            var weights = p.TryGetValue("weights_operand", out var w) ? ops[w.GetInt32()] : null;
            if (p.TryGetValue("bins_operand", out var bo))
                return np.histogram(ops[0], ops[bo.GetInt32()], range, density, weights);
            var bins = p["bins"];
            return bins.ValueKind switch
            {
                JsonValueKind.String => np.histogram(ops[0], bins.GetString(), range, density, weights),
                JsonValueKind.Null => np.histogram(ops[0], 10, range, density, weights),
                _ => np.histogram(ops[0], bins.GetInt32(), range, density, weights),
            };
        }

        /// <summary>np.histogram_bin_edges with the same <c>bins</c> forms as <see cref="Histogram"/>.</summary>
        /// <param name="p">The case params.</param>
        /// <param name="ops">The operands.</param>
        /// <returns>NumSharp's edges.</returns>
        private static NDArray HistogramBinEdges(IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops)
        {
            var range = SurfRange(p);
            var weights = p.TryGetValue("weights_operand", out var w) ? ops[w.GetInt32()] : null;
            if (p.TryGetValue("bins_operand", out var bo))
                return np.histogram_bin_edges(ops[0], ops[bo.GetInt32()], range, weights);
            var bins = p["bins"];
            return bins.ValueKind switch
            {
                JsonValueKind.String => np.histogram_bin_edges(ops[0], bins.GetString(), range, weights),
                JsonValueKind.Null => np.histogram_bin_edges(ops[0], 10, range, weights),
                _ => np.histogram_bin_edges(ops[0], bins.GetInt32(), range, weights),
            };
        }

        /// <summary>np.histogram2d with an int, a per-axis int pair, one edge array or a pair of edge arrays.</summary>
        /// <param name="p">The case params.</param>
        /// <param name="ops">Operands 0 and 1 are x and y; the others are edges / weights named by index.</param>
        /// <returns>NumSharp's (H, xedges, yedges).</returns>
        private static np.Histogram2dResult Histogram2d(IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops)
        {
            var range = SurfRanges(p);
            bool density = p.TryGetValue("density", out var d) && d.ValueKind == JsonValueKind.True;
            var weights = p.TryGetValue("weights_operand", out var w) ? ops[w.GetInt32()] : null;
            if (p.TryGetValue("bins_operand", out var bo))
                return np.histogram2d(ops[0], ops[1], ops[bo.GetInt32()], range, density, weights);
            if (p.TryGetValue("bins_operands", out var bos))
                return np.histogram2d(ops[0], ops[1], bos.EnumerateArray().Select(i => ops[i.GetInt32()]).ToArray(),
                                      range, density, weights);
            // One edge list (a Python float list of length != 2) for both axes: NumSharp's double[] overload.
            if (p.TryGetValue("bins_edges", out var be))
                return np.histogram2d(ops[0], ops[1], be.EnumerateArray().Select(PyFloat).ToArray(), range, density,
                                      weights);
            var bins = p["bins"];
            return bins.ValueKind == JsonValueKind.Array
                ? np.histogram2d(ops[0], ops[1], bins.EnumerateArray().Select(x => x.GetInt32()).ToArray(), range,
                                 density, weights)
                : np.histogram2d(ops[0], ops[1], bins.GetInt32(), range, density, weights);
        }

        /// <summary>np.histogramdd over an (N, D) sample or a list of D 1-D samples.</summary>
        /// <param name="p">The case params (<c>sample_list</c> makes every operand one coordinate array).</param>
        /// <param name="ops">The operands.</param>
        /// <returns>NumSharp's (H, edges).</returns>
        private static np.HistogramddResult Histogramdd(IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops)
        {
            var range = SurfRanges(p);
            bool density = p.TryGetValue("density", out var d) && d.ValueKind == JsonValueKind.True;
            var weights = p.TryGetValue("weights_operand", out var w) ? ops[w.GetInt32()] : null;
            if (p.TryGetValue("sample_list", out var sl) && sl.ValueKind == JsonValueKind.True)
                return np.histogramdd(ops, p["bins"].GetInt32(), range, density, weights);
            if (p.TryGetValue("bins_operands", out var bos))
                return np.histogramdd(ops[0], bos.EnumerateArray().Select(i => ops[i.GetInt32()]).ToArray(), range,
                                      density, weights);
            var bins = p["bins"];
            return bins.ValueKind == JsonValueKind.Array
                ? np.histogramdd(ops[0], bins.EnumerateArray().Select(x => x.GetInt32()).ToArray(), range, density,
                                 weights)
                : np.histogramdd(ops[0], bins.GetInt32(), range, density, weights);
        }

        /// <summary>A <c>range</c> param <c>[lo, hi]</c> (or null) as np.histogram's tuple.</summary>
        private static (double, double)? SurfRange(IReadOnlyDictionary<string, JsonElement> p)
        {
            if (!p.TryGetValue("range", out var r) || r.ValueKind == JsonValueKind.Null)
                return null;
            return (PyFloat(r[0]), PyFloat(r[1]));
        }

        /// <summary>A per-axis <c>range</c> param <c>[[lo, hi], …]</c> (or null) as np.histogram2d / dd's array.</summary>
        private static (double, double)?[] SurfRanges(IReadOnlyDictionary<string, JsonElement> p)
        {
            if (!p.TryGetValue("range", out var r) || r.ValueKind == JsonValueKind.Null)
                return null;
            return r.EnumerateArray().Select(x => ((double, double)?)(PyFloat(x[0]), PyFloat(x[1]))).ToArray();
        }

        // ---- memory predicates, view recipes, bmat ----------------------------------------------------------------

        /// <summary>np.shares_memory / np.may_share_memory over two views of operand 0 (an owner).</summary>
        /// <param name="op">"shares_memory" or "may_share_memory".</param>
        /// <param name="p">The case params: <c>views</c> (two step recipes) and an optional <c>max_work</c>.</param>
        /// <param name="ops">Operand 0 is the owner both views are cut from.</param>
        /// <returns>The answer as a 0-d bool array.</returns>
        private static NDArray MemoryPredicate(string op, IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops)
        {
            var a = ApplySteps(ops[0], p["views"][0]);
            var b = ApplySteps(ops[0], p["views"][1]);
            try
            {
                bool hasWork = p.TryGetValue("max_work", out var mw) && mw.ValueKind != JsonValueKind.Null;
                bool r = op == "shares_memory"
                    ? (hasWork ? np.shares_memory(a, b, mw.GetInt64()) : np.shares_memory(a, b))
                    : (hasWork ? np.may_share_memory(a, b, mw.GetInt64()) : np.may_share_memory(a, b));
                return NDArray.Scalar(r);
            }
            finally
            {
                // The views are this adapter's own (an empty slice may even own a fresh buffer); the operand is the
                // caller's, so a recipe without steps (the operand itself) is left alone.
                ReleaseView(a, ops[0]);
                ReleaseView(b, ops[0]);
            }
        }

        /// <summary>Dispose a view this adapter made, unless it is the operand itself (an empty recipe).</summary>
        /// <param name="view">The view.</param>
        /// <param name="operand">The operand the recipe started from.</param>
        private static void ReleaseView(NDArray view, NDArray operand)
        {
            if (!ReferenceEquals(view, operand))
                view.Dispose();
        }

        /// <summary>
        ///     A view recipe (the generator's <c>apply_steps</c>): <c>["s", "1:5, ::2"]</c> indexes with a slice string,
        ///     <c>["T"]</c> transposes, <c>["r", [dims]]</c> reshapes, <c>["sw", a, b]</c> swaps two axes, <c>["rev"]</c>
        ///     reverses axis 0.
        /// </summary>
        /// <param name="a">The array the recipe starts from.</param>
        /// <param name="steps">The recipe (a JSON array of steps).</param>
        /// <returns>The resulting array (a view wherever NumSharp makes one): <paramref name="a"/> itself for an empty
        ///     recipe, else a new array the caller disposes (<see cref="ReleaseView"/>).</returns>
        /// <exception cref="NotSupportedException">A step name the generator does not define.</exception>
        /// <remarks>Each intermediate view is disposed once the next step has its own reference to the storage, so a
        ///     multi-step recipe leaves only its result behind.</remarks>
        private static NDArray ApplySteps(NDArray a, JsonElement steps)
        {
            var current = a;
            foreach (var st in steps.EnumerateArray())
            {
                string kind = st[0].GetString();
                var next = kind switch
                {
                    "s" => current[st[1].GetString()],
                    "T" => current.T,
                    "r" => current.reshape(st[1].EnumerateArray().Select(x => x.GetInt64()).ToArray()),
                    "sw" => np.swapaxes(current, st[1].GetInt32(), st[2].GetInt32()),
                    "rev" => current["::-1"],
                    _ => throw new NotSupportedException($"view step '{kind}'"),
                };
                if (!ReferenceEquals(current, a) && !ReferenceEquals(current, next))
                    current.Dispose();
                current = next;
            }
            return current;
        }

        /// <summary>np.bmat over a nested list of operands (by index) or a string with name dictionaries.</summary>
        /// <param name="p">The case params: <c>layout</c> (nested indices) or <c>string</c> + <c>ldict</c> / <c>gdict</c>.</param>
        /// <param name="ops">The block operands.</param>
        /// <returns>NumSharp's 2-D result.</returns>
        private static NDArray Bmat(IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops)
        {
            if (p.TryGetValue("string", out var s))
            {
                Dictionary<string, NDArray> Dict(string key)
                    => p[key].EnumerateObject().ToDictionary(kv => kv.Name, kv => ops[kv.Value.GetInt32()]);
                return np.bmat(s.GetString(), Dict("ldict"), Dict("gdict"));
            }
            var layout = p["layout"];
            if (layout.GetArrayLength() > 0 && layout[0].ValueKind == JsonValueKind.Array)
                return np.bmat(layout.EnumerateArray()
                    .Select(row => row.EnumerateArray().Select(i => ops[i.GetInt32()]).ToArray()).ToArray());
            return np.bmat(layout.EnumerateArray().Select(i => ops[i.GetInt32()]).ToArray());
        }

        // ---- the function menus -----------------------------------------------------------------------------------

        /// <summary>
        ///     np.fromiter over one gen_batch7 case: the decoded item list (or a Python str, which iterates its
        ///     characters), NumPy's dtype spelling (null is None, float64) and count. Shared by the array kind (a numeric
        ///     dtype) and the text kind (a U / S dtype, rendered by the caller).
        /// </summary>
        /// <param name="p">The case params: <c>items</c> (see <see cref="FromIterItem"/>) or <c>text</c>, <c>dtype</c>,
        ///     <c>count</c>.</param>
        /// <returns>np.fromiter's result (owned by the caller).</returns>
        /// <exception cref="Exception">np.fromiter's own refusal (TypeError, ValueError, OverflowError …), which an error
        ///     case expects.</exception>
        /// <remarks>The ndarray items this decoder builds (the menu's <c>arr0d</c> / <c>arr1</c> / <c>arr2</c>) are the
        ///     replay's own inputs, not operands the harness releases, so they are released here after the call, on a
        ///     refusal too: the leak sweep (UndisposedIntermediateTests) then sees only what np.fromiter itself leaves
        ///     behind. The result never aliases an item (np.fromiter packs every item into a fresh buffer).</remarks>
        private static NDArray FromIterCall(IReadOnlyDictionary<string, JsonElement> p)
        {
            if (p.TryGetValue("text", out var text))
                return np.fromiter(text.GetString(), SurfDType(p, "dtype"), p["count"].GetInt64());
            object[] items = p["items"].EnumerateArray().Select(FromIterItem).ToArray();
            try
            {
                return np.fromiter(items, SurfDType(p, "dtype"), p["count"].GetInt64());
            }
            finally
            {
                foreach (var item in items)
                    (item as NDArray)?.Dispose();
            }
        }

        /// <summary>
        ///     One np.fromiter item of gen_batch7's menu, decoded as the generator's <c>_fromiter_item</c> builds its Python
        ///     value: an integral number is a Python int (<see cref="long"/>), any other number a float, a string a str, null
        ///     None, a bool a bool, a list a Python list (<c>object[]</c>), <c>{"tuple": [a, b]}</c> a 2-tuple,
        ///     <c>{"float": "nan"}</c> a non-finite float, <c>{"complex": [re, im]}</c> a complex and
        ///     <c>{"array": v, "dtype": "int64"}</c> an int64 array item (0-d for a scalar <c>v</c>).
        /// </summary>
        /// <param name="v">The item's JSON.</param>
        /// <returns>The C# value standing in for the Python item.</returns>
        /// <exception cref="FormatException">An object of another form (a corpus bug).</exception>
        private static object FromIterItem(JsonElement v)
        {
            switch (v.ValueKind)
            {
                case JsonValueKind.Null:
                    return null;
                case JsonValueKind.True:
                    return true;
                case JsonValueKind.False:
                    return false;
                case JsonValueKind.String:
                    return v.GetString();
                case JsonValueKind.Number:
                    return PyNumber(v);
                case JsonValueKind.Array:
                    return v.EnumerateArray().Select(FromIterItem).ToArray();
            }
            if (v.TryGetProperty("tuple", out var tuple))
            {
                var items = tuple.EnumerateArray().Select(FromIterItem).ToArray();
                return (items[0], items[1]);
            }
            if (v.TryGetProperty("float", out var special))
                return PyFloat(special);
            if (v.TryGetProperty("complex", out var complex))
            {
                var parts = complex.EnumerateArray().ToArray();
                return new Complex(parts[0].GetDouble(), parts[1].GetDouble());
            }
            if (v.TryGetProperty("array", out var array))
                return array.ValueKind == JsonValueKind.Array
                    ? np.array(array.EnumerateArray().Select(x => x.GetInt64()).ToArray())
                    : np.asarray(array.GetInt64());
            throw new FormatException($"fromiter item '{v.GetRawText()}'");
        }

        /// <summary>
        ///     The generator's <c>APPLY_FUNCS</c> menu as NumSharp computations on a 1-D slice. Each entry is the C# spelling
        ///     of the same NumPy call; the values are gated elsewhere, so a case here gates apply_along_axis' iteration,
        ///     result shape and dtype.
        /// </summary>
        /// <param name="name">The menu name.</param>
        /// <returns>The slice function.</returns>
        /// <exception cref="NotSupportedException">A name the generator does not define.</exception>
        private static Func<NDArray, NDArray> AlongAxisFunc(string name) => name switch
        {
            "sum" => v => np.sum(v),
            "mean" => v => np.mean(v),
            "max" => v => np.max(v),
            "cumsum" => v => np.cumsum(v),
            "sort" => v => np.sort(v),
            "first" => v => v[0],
            "outer" => v => np.outer(v, v),
            "diff" => v => np.diff(v),
            "argmax" => v => NDArray.Scalar(np.argmax(v)),
            "double" => v => v * 2,
            _ => throw new NotSupportedException($"apply_along_axis function '{name}'"),
        };

        /// <summary>The generator's <c>OVER_FUNCS</c> menu as NumSharp <c>(array, axis)</c> computations.</summary>
        /// <param name="name">The menu name.</param>
        /// <returns>The function apply_over_axes calls once per axis.</returns>
        /// <exception cref="NotSupportedException">A name the generator does not define.</exception>
        private static Func<NDArray, int, NDArray> OverAxesFunc(string name) => name switch
        {
            "sum" => (x, axis) => np.sum(x, axis),
            "mean" => (x, axis) => np.mean(x, axis),
            "max" => (x, axis) => np.max(x, axis),
            "min" => (x, axis) => np.min(x, axis),
            "prod" => (x, axis) => np.prod(x, axis),
            "cumsum" => (x, axis) => np.cumsum(x, axis),
            _ => throw new NotSupportedException($"apply_over_axes function '{name}'"),
        };

        // ---- object attributes ------------------------------------------------------------------------------------

        /// <summary>One finfo attribute: the float ones as a 0-d float64 (NumSharp's finfo carries double), the int ones
        /// as a 0-d int64.</summary>
        private static NDArray FinfoAttribute(string attr, finfo f) => attr switch
        {
            "eps" => NDArray.Scalar(f.eps),
            "epsneg" => NDArray.Scalar(f.epsneg),
            "max" => NDArray.Scalar(f.max),
            "min" => NDArray.Scalar(f.min),
            "tiny" => NDArray.Scalar(f.tiny),
            "smallest_normal" => NDArray.Scalar(f.smallest_normal),
            "smallest_subnormal" => NDArray.Scalar(f.smallest_subnormal),
            "resolution" => NDArray.Scalar(f.resolution),
            "bits" => NDArray.Scalar((long)f.bits),
            "precision" => NDArray.Scalar((long)f.precision),
            "maxexp" => NDArray.Scalar((long)f.maxexp),
            "minexp" => NDArray.Scalar((long)f.minexp),
            _ => throw new NotSupportedException($"finfo attribute '{attr}'"),
        };

        /// <summary>
        ///     One iinfo attribute as a 0-d array. <c>max</c> of an unsigned dtype reads <see cref="iinfo.maxUnsigned"/>:
        ///     NumSharp's <see cref="iinfo.max"/> is a <c>long</c> by design and documents maxUnsigned as the true value.
        /// </summary>
        private static NDArray IinfoAttribute(string attr, iinfo info) => attr switch
        {
            "bits" => NDArray.Scalar((long)info.bits),
            "min" => NDArray.Scalar(info.min),
            "max" => info.kind == 'u' ? NDArray.Scalar(info.maxUnsigned) : NDArray.Scalar(info.max),
            _ => throw new NotSupportedException($"iinfo attribute '{attr}'"),
        };

        /// <summary>One ndarray.flags attribute: a 0-d bool, or a 0-d int64 for <c>num</c>.</summary>
        private static NDArray FlagAttribute(string attr, NDArrayFlags f) => attr switch
        {
            "aligned" => NDArray.Scalar(f.aligned),
            "behaved" => NDArray.Scalar(f.behaved),
            "c_contiguous" => NDArray.Scalar(f.c_contiguous),
            "carray" => NDArray.Scalar(f.carray),
            "contiguous" => NDArray.Scalar(f.contiguous),
            "f_contiguous" => NDArray.Scalar(f.f_contiguous),
            "farray" => NDArray.Scalar(f.farray),
            "fnc" => NDArray.Scalar(f.fnc),
            "forc" => NDArray.Scalar(f.forc),
            "fortran" => NDArray.Scalar(f.fortran),
            "num" => NDArray.Scalar((long)f.num),
            "owndata" => NDArray.Scalar(f.owndata),
            "writeable" => NDArray.Scalar(f.writeable),
            "writebackifcopy" => NDArray.Scalar(f.writebackifcopy),
            _ => throw new NotSupportedException($"flags attribute '{attr}'"),
        };

        /// <summary>One dtype attribute as the text the generator records: a str attribute raw, anything else as NumPy's
        /// <c>repr</c>.</summary>
        private static string DTypeAttribute(string attr, DType d) => attr switch
        {
            "alignment" => PyRepr(d.alignment),
            "base" => d.@base.ToString(true),
            "byteorder" => d.byteorder.ToString(),
            "char" => d.@char.ToString(),
            "descr" => PyRepr(d.descr.Select(t => (object)(t.name, t.typestr)).ToList()),
            "fields" => PyRepr(d.fields),
            "flags" => PyRepr(d.flags),
            "hasobject" => PyRepr(d.hasobject),
            "isbuiltin" => PyRepr(d.isbuiltin),
            "isnative" => PyRepr(d.isnative),
            "itemsize" => PyRepr(d.itemsize),
            "kind" => d.kind.ToString(),
            "metadata" => PyRepr(d.metadata),
            "name" => d.name,
            "names" => PyRepr(d.names),
            "ndim" => PyRepr(d.ndim),
            "num" => PyRepr(d.num),
            "shape" => PyTuple(d.shape.Select(x => (object)x)),
            "str" => d.str,
            "subdtype" => PyRepr(d.subdtype),
            "newbyteorder" => d.newbyteorder().ToString(true),
            "type" => ScalarClassRepr(d.type),
            _ => throw new NotSupportedException($"dtype attribute '{attr}'"),
        };

        // ---- Python repr ------------------------------------------------------------------------------------------

        /// <summary>
        ///     Python's <c>repr</c> of a value NumSharp returns where NumPy returns a Python object: a nested list (tolist),
        ///     a number, a bool, a string, None, a tuple. Floats follow CPython's <c>float_repr</c> (the shortest
        ///     round-trip digits, fixed notation for a decimal exponent in [-4, 16), otherwise <c>1e+16</c> style; ".0"
        ///     on an integral fixed value); complex numbers CPython's <c>complex_repr</c>.
        /// </summary>
        /// <param name="v">The value: an <see cref="IList"/> (any C# array or list) is a Python list, an
        ///     <see cref="ITuple"/> (a value tuple) a Python tuple.</param>
        /// <returns>The repr text.</returns>
        /// <remarks>Half and float values are widened exactly to double first, as NumPy's tolist hands back a Python
        /// float of the same value.</remarks>
        private static string PyRepr(object v)
        {
            switch (v)
            {
                case null: return "None";
                case bool b: return b ? "True" : "False";
                case string s: return "'" + s.Replace("\\", "\\\\").Replace("'", "\\'") + "'";
                case char c: return "'" + c + "'";
                case sbyte or byte or short or ushort or int or uint or long or ulong:
                    return Convert.ToString(v, CultureInfo.InvariantCulture);
                case BigInteger bi: return bi.ToString(CultureInfo.InvariantCulture);
                case Half h: return PyFloat((double)h, true);
                case float f: return PyFloat(f, true);
                case double d: return PyFloat(d, true);
                case decimal m: return m.ToString(CultureInfo.InvariantCulture);
                case Complex z: return PyComplex(z);
                case IList list:
                {
                    var sb = new StringBuilder("[");
                    for (int i = 0; i < list.Count; i++)
                    {
                        if (i > 0) sb.Append(", ");
                        sb.Append(PyRepr(list[i]));
                    }
                    return sb.Append(']').ToString();
                }
                case ITuple t:
                    return PyTuple(Enumerable.Range(0, t.Length).Select(i => t[i]));
                default:
                    return Convert.ToString(v, CultureInfo.InvariantCulture);
            }
        }

        /// <summary>Python's repr of a tuple: <c>()</c>, <c>(x,)</c> or <c>(x, y)</c>.</summary>
        private static string PyTuple(IEnumerable<object> items)
        {
            var parts = items.Select(x => PyRepr(x)).ToList();
            return parts.Count == 1 ? "(" + parts[0] + ",)" : "(" + string.Join(", ", parts) + ")";
        }

        /// <summary>
        ///     CPython's float formatting in mode 'r' (repr): shortest round-trip digits; scientific when the decimal
        ///     exponent is below -4 or above 15 (<c>1e-05</c>, <c>1e+16</c>), fixed otherwise.
        /// </summary>
        /// <param name="x">The value.</param>
        /// <param name="addDot0">Append ".0" to an integral fixed value (float repr does; complex repr does not).</param>
        /// <returns>The text.</returns>
        private static string PyFloat(double x, bool addDot0)
        {
            if (double.IsNaN(x)) return "nan";
            if (double.IsPositiveInfinity(x)) return "inf";
            if (double.IsNegativeInfinity(x)) return "-inf";
            bool neg = x < 0 || (x == 0 && double.IsNegative(x));
            if (x == 0) return (neg ? "-0" : "0") + (addDot0 ? ".0" : "");
            // "E16" of the shortest round-trip string: .NET's "R" gives the shortest digits; re-derive them with an
            // explicit exponent so the decimal point position (decpt) is exact.
            string r = Math.Abs(x).ToString("R", CultureInfo.InvariantCulture);
            int e = 0;
            int ei = r.IndexOfAny(new[] { 'E', 'e' });
            string mant = r;
            if (ei >= 0)
            {
                e = int.Parse(r.Substring(ei + 1), CultureInfo.InvariantCulture);
                mant = r.Substring(0, ei);
            }
            int dot = mant.IndexOf('.');
            string digits = dot >= 0 ? mant.Remove(dot, 1) : mant;
            int decpt = (dot >= 0 ? dot : mant.Length) + e;
            int lead = 0;
            while (lead < digits.Length - 1 && digits[lead] == '0') { lead++; decpt--; }
            digits = digits.Substring(lead).TrimEnd('0');
            if (digits.Length == 0) digits = "0";
            string body;
            if (decpt <= -4 || decpt > 16)
            {
                int exp = decpt - 1;
                body = digits[0] + (digits.Length > 1 ? "." + digits.Substring(1) : "") +
                       "e" + (exp < 0 ? "-" : "+") + Math.Abs(exp).ToString("00", CultureInfo.InvariantCulture);
            }
            else if (decpt <= 0)
                body = "0." + new string('0', -decpt) + digits;
            else if (decpt >= digits.Length)
                body = digits + new string('0', decpt - digits.Length) + (addDot0 ? ".0" : "");
            else
                body = digits.Substring(0, decpt) + "." + digits.Substring(decpt);
            return (neg ? "-" : "") + body;
        }

        /// <summary>CPython's complex repr: <c>{imag}j</c> for a +0 real part, else <c>({real}{±imag}j)</c>.</summary>
        private static string PyComplex(Complex z)
        {
            string im = PyFloat(z.Imaginary, false);
            if (z.Real == 0 && !double.IsNegative(z.Real))
                return im + "j";
            string sign = im.StartsWith("-", StringComparison.Ordinal) ? "" : "+";
            return "(" + PyFloat(z.Real, false) + sign + im + "j)";
        }

        // ---- params -----------------------------------------------------------------------------------------------

        /// <summary>
        ///     The x of a <c>format_float_positional</c> / <c>format_float_scientific</c> case, as the C# value standing for
        ///     what NumPy was handed: the operand's element as the NumPy scalar of its width (a <see cref="Half"/> /
        ///     <see cref="float"/> / <see cref="double"/>: NumPy's <c>PyArray_IsScalar</c> path, each width with its own
        ///     digits); the operand ARRAY itself (params <c>as_array</c>: NumPy's <c>float(a)</c>, a float64 for every
        ///     dtype, a TypeError for a complex or non-0-d one); or a Python int (params <c>pyint</c>, a decimal string of
        ///     any size, as a <see cref="BigInteger"/>: correctly rounded, OverflowError past the float range).
        /// </summary>
        /// <param name="p">The case params.</param>
        /// <param name="ops">The rebuilt operands (none for a Python-int case).</param>
        /// <returns>The argument.</returns>
        private static object FormatFloatArgument(IReadOnlyDictionary<string, JsonElement> p, NDArray[] ops)
        {
            if (p.TryGetValue("pyint", out var pyint))
                return BigInteger.Parse(pyint.GetString(), CultureInfo.InvariantCulture);
            if (p.TryGetValue("as_array", out var asArray) && asArray.GetBoolean())
                return ops[0];
            return ops[0].GetAtIndex(0);
        }

        /// <summary>An int param.</summary>
        private static int SurfInt(IReadOnlyDictionary<string, JsonElement> p, string key) => p[key].GetInt32();

        /// <summary>An optional int param (absent or null → null).</summary>
        private static int? SurfNullableInt(IReadOnlyDictionary<string, JsonElement> p, string key)
            => p.TryGetValue(key, out var v) && v.ValueKind != JsonValueKind.Null ? v.GetInt32() : null;

        /// <summary>A string param.</summary>
        private static string SurfStr(IReadOnlyDictionary<string, JsonElement> p, string key) => p[key].GetString();

        /// <summary>An optional string param (absent or null → null).</summary>
        private static string SurfNullableStr(IReadOnlyDictionary<string, JsonElement> p, string key)
            => p.TryGetValue(key, out var v) && v.ValueKind != JsonValueKind.Null ? v.GetString() : null;

        private static NDAxis? SurfaceUfuncAxis(IReadOnlyDictionary<string, JsonElement> p)
        {
            if (!p.TryGetValue("axis", out JsonElement axis))
                return new NDAxis(0);
            return axis.ValueKind switch
            {
                JsonValueKind.Null => (NDAxis?)null,
                JsonValueKind.Array => (NDAxis?)ParseIntArray(axis),
                _ => new NDAxis(axis.GetInt32())
            };
        }

        /// <summary>Decodes an index passed to a ufunc's in-place method.</summary>
        private static object SurfaceAtIndex(JsonElement spec, NDArray[] ops)
        {
            if (spec.ValueKind == JsonValueKind.Object && spec.TryGetProperty("op", out JsonElement op))
                return ops[op.GetInt32()];
            if (spec.ValueKind == JsonValueKind.Object && spec.TryGetProperty("tuple", out JsonElement tuple))
            {
                object[] items = tuple.EnumerateArray().Select(item => SurfaceAtIndex(item, ops)).ToArray();
                return items.Length switch
                {
                    0 => default(ValueTuple),
                    1 => ValueTuple.Create(items[0]),
                    2 => (items[0], items[1]),
                    3 => (items[0], items[1], items[2]),
                    _ => throw new NotSupportedException("Unsupported ufunc.at oracle tuple length.")
                };
            }
            return spec.ValueKind switch
            {
                JsonValueKind.Number => spec.GetInt64(),
                JsonValueKind.Array => ParseIntArray(spec),
                JsonValueKind.String => spec.GetString(),
                JsonValueKind.Null => null,
                _ => spec.GetBoolean()
            };
        }

        private static object SurfaceGenFromTxt(IReadOnlyDictionary<string, JsonElement> p, bool useMask)
        {
            object delimiter = p.TryGetValue("delimiter", out JsonElement sep) && sep.ValueKind == JsonValueKind.Array
                ? ParseIntArray(sep) : Value("delimiter");
            object usecols = Value("usecols");
            Dictionary<int, Func<string, object>> converters = new Dictionary<int, Func<string, object>>();
            foreach (JsonElement column in p["converter_cols"].EnumerateArray())
            {
                converters.Add(column.GetInt32(), text =>
                {
                    if (double.TryParse(text.TrimEnd('%'), NumberStyles.Float, CultureInfo.InvariantCulture, out double parsed))
                        return parsed / 100;
                    throw new ValueError("invalid percentage");
                });
            }
            string[] lines = p["lines"].EnumerateArray().Select(line => line.GetString()).ToArray();
            return np.genfromtxt(lines, dtype: p.ContainsKey("dtype") ? Value("dtype") : "float64",
                comments: p.ContainsKey("comments") ? (string)Value("comments") : "#",
                delimiter: delimiter, skip_header: (int?)Value("skip_header") ?? 0,
                skip_footer: (int?)Value("skip_footer") ?? 0, converters: converters, missing_values: Value("missing_values"),
                filling_values: Value("filling_values"), usecols: usecols, names: StringList("names"),
                excludelist: StringList("excludelist"), deletechars: (string)Value("deletechars"),
                replace_space: (string)Value("replace_space") ?? "_", defaultfmt: (string)Value("defaultfmt") ?? "f%i",
                case_sensitive: Value("case_sensitive"), autostrip: (bool?)Value("autostrip") ?? false,
                unpack: (bool?)Value("unpack") ?? false, usemask: useMask, loose: (bool?)Value("loose") ?? true,
                invalid_raise: (bool?)Value("invalid_raise") ?? true, max_rows: (int?)Value("max_rows"),
                encoding: (string)Value("encoding"), ndmin: (int?)Value("ndmin") ?? 0);

            object Value(string key) => p.TryGetValue(key, out JsonElement value) ? ConvertValue(value) : null;
            object StringList(string key) => p.TryGetValue(key, out JsonElement value) && value.ValueKind == JsonValueKind.Array
                ? value.EnumerateArray().Select(item => item.GetString()).ToArray() : Value(key);

            static object ConvertValue(JsonElement value) => value.ValueKind switch
            {
                JsonValueKind.Null => null,
                JsonValueKind.String => value.GetString(),
                JsonValueKind.False => false,
                JsonValueKind.True => true,
                JsonValueKind.Number => value.TryGetInt32(out int whole) ? (object)whole : value.GetDouble(),
                JsonValueKind.Array => value.EnumerateArray().Select(ConvertValue).ToArray(),
                JsonValueKind.Object => value.EnumerateObject().ToDictionary(
                    pair => int.TryParse(pair.Name, CultureInfo.InvariantCulture, out int index)
                        ? (object)index : pair.Name, pair => ConvertValue(pair.Value)),
                _ => throw new NotSupportedException("Unknown genfromtxt oracle argument.")
            };
        }

        /// <summary>An optional dtype param (absent or null → null, NumPy's <c>dtype=None</c>).</summary>
        private static string PackedRecordText(NDArray records)
            => PyLiteral.Repr(np.lib.format.dtype_to_descr(records.dtype)) + ":" + PyRepr(records.shape)
                + ":" + Convert.ToHexString(records.tobytes()).ToLowerInvariant();

        private static DType SurfDType(IReadOnlyDictionary<string, JsonElement> p, string key)
        {
            string s = SurfNullableStr(p, key);
            return s is null ? null : np.dtype(s);
        }

        /// <summary>A Python int param of any size.</summary>
        private static BigInteger PyInt(JsonElement v) => BigInteger.Parse(v.GetRawText(), CultureInfo.InvariantCulture);

        /// <summary>
        ///     A Python float param: a JSON number (an integer reads as its value), or the generator's string form of a
        ///     non-finite float (<c>"nan"</c>, <c>"inf"</c>, <c>"-inf"</c> — strict JSON has no such numbers).
        /// </summary>
        /// <param name="v">The param element.</param>
        /// <returns>The value.</returns>
        /// <exception cref="FormatException">A string that is not one of the three non-finite forms (a corpus bug).</exception>
        private static double PyFloat(JsonElement v) => v.ValueKind == JsonValueKind.String
            ? v.GetString() switch
            {
                "nan" => double.NaN,
                "inf" => double.PositiveInfinity,
                "-inf" => double.NegativeInfinity,
                var s => throw new FormatException($"float param '{s}'"),
            }
            : v.GetDouble();

        /// <summary>A Python number param as its C# literal: an integral JSON number as long, any other as double.</summary>
        /// <param name="v">The JSON number.</param>
        /// <returns>A boxed <see cref="long"/> (a Python int) or <see cref="double"/> (a Python float).</returns>
        /// <exception cref="InvalidOperationException">The element is not a JSON number (a corpus bug).</exception>
        /// <remarks>The long arm is cast to <see cref="object"/>: a bare <c>cond ? l : v.GetDouble()</c> is typed
        ///     <c>double</c>, which boxed every Python int as a float (ndarray.setfield's value and np.fromiter's items then
        ///     reached NumSharp as floats: <c>'0.0'</c> for NumPy's <c>'0'</c>, no OverflowError for an out-of-range int).
        /// </remarks>
        private static object PyNumber(JsonElement v)
            => v.TryGetInt64(out long l) ? (object)l : v.GetDouble();

    }
}
