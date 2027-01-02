using System;
using System.Numerics;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Strings;

namespace NumSharp
{
    public partial class NDArray
    {
        /// <summary>Returns the element-wise absolute value, following NumPy's <c>__abs__</c> protocol.</summary>
        public NDArray __abs__()
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            if (typecode == NPTypeCode.Void)
                throw new UFuncNoLoopError("absolute", 1, dtype.Meta, null);
            if (NDSubclass.IsOperand(this))
                return SubclassAbsolute();
            if (IsNumPyScalar && FloatingPointErrors.Active is { } errors &&
                (errors.Needed & FloatingPointStatus.Overflow) != 0 && IsMinimumSignedScalar())
                errors.Report("scalar absolute", FloatingPointStatus.Overflow);
            return PreserveProtocolDType(TensorEngine.Abs(this), this);
        }

        [NDScoped]
        private NDArray SubclassAbsolute()
        {
            NDArray input = NDSubclass.PlainUfuncInput(this);
            return NDSubclass.ArrayWrap(input.TensorEngine.Abs(input), null, this, null, null);
        }

        /// <summary>Returns the floor quotient, or null when NumPy's scalar slot returns NotImplemented.</summary>
        [NDScoped]
        public NDArray __floordiv__(object other) => FloorDivideProtocol(other, reflected: false);

        /// <summary>Returns the floor quotient with the operands reversed.</summary>
        [NDScoped]
        public NDArray __rfloordiv__(object other) => FloorDivideProtocol(other, reflected: true);

        /// <summary>Returns the floor quotient and remainder, or null for NotImplemented.</summary>
        public (NDArray Quotient, NDArray Remainder)? __divmod__(object other)
            => DeclinesScalarDivision(other) ? null : DivmodProtocol(other, reflected: false);

        /// <summary>Returns the floor quotient and remainder with the operands reversed.</summary>
        public (NDArray Quotient, NDArray Remainder)? __rdivmod__(object other)
            => DeclinesScalarDivision(other) ? null : DivmodProtocol(other, reflected: true);

        /// <summary>Raises the array or scalar to a power. A non-null modulus returns NotImplemented as null.</summary>
        [NDScoped]
        public NDArray __pow__(object other, object modulo = null)
            => modulo is not null ? null : this is NDMatrix matrix ? matrix.__pow__(other) : PowerProtocol(other, reflected: false);

        /// <summary>Raises another operand to the elements of this array or scalar.</summary>
        [NDScoped]
        public NDArray __rpow__(object other, object modulo = null)
            => modulo is not null ? null : this is NDMatrix matrix ? matrix.__rpow__(other) : PowerProtocol(other, reflected: true);

        /// <summary>Returns the Python integer index of a NumPy integer scalar or zero-dimensional integer array.</summary>
        [NDAnchored]
        public BigInteger __index__()
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            if (ndim == 0 && (typecode.IsInteger() || typecode == NPTypeCode.Char))
                return ReadIntegerIndex();
            if (IsNumPyScalar)
                throw MissingScalarMember(nameof(__index__));
            throw new TypeError("only integer scalar arrays can be converted to a scalar index");
        }

        /// <summary>Rounds a NumPy scalar. An omitted or null digit count returns a Python integer.</summary>
        public object __round__(object ndigits = null)
        {
            RequireScalarReceiver(nameof(__round__));
            bool integer = typecode.IsInteger() || typecode == NPTypeCode.Char;
            if (!integer && dtype.kind is not ('f' or 'm'))
                throw MissingScalarMember(nameof(__round__));
            if (ndigits is null && integer)
                return ReadIntegerIndex();

            int digits = ndigits is null ? 0 : RoundDigits(ndigits);
            if (ndigits is not null)
                return RoundNumericScalar(digits);

            using NDArray rounded = RoundNumericScalar(0);
            double value = rounded.ReadFloatingScalar(nameof(__round__));
            if (double.IsNaN(value))
                throw new ValueError("cannot convert float NaN to integer");
            if (double.IsInfinity(value))
                throw new OverflowError("cannot convert float infinity to integer");
            return new BigInteger(value);
        }

        [NDScoped]
        private NDArray RoundNumericScalar(int digits)
            => PreserveProtocolDType(TensorEngine.Round(this, digits).PyArray_Return(), this);

        [NDScopedCovered]
        private NDArray FloorDivideProtocol(object other, bool reflected)
        {
            if (DeclinesScalarDivision(other))
                return null;
            NDArray operand = NumericProtocolOperand(other, reflected, "//");
            RejectVoidNumericProtocol(operand, "floor_divide");
            NDArray left = reflected ? operand : this;
            NDArray right = reflected ? this : operand;
            bool scalar = UsesScalarMath(operand);
            using FloatingPointErrors.ScalarOperationLabel label = new(scalar, "floor_divide");
            NDArray first = NDSubclass.PlainUfuncInput(left);
            NDArray second = ReferenceEquals(left, right) ? first : NDSubclass.PlainUfuncInput(right);
            NDArray result = first.TensorEngine.FloorDivide(first, second);
            return NDSubclass.ArrayWrap(RetainBinaryProtocolDType(result, scalar, left, right), null, left, right, null);
        }

        [NDScoped]
        private (NDArray Quotient, NDArray Remainder) DivmodProtocol(object other, bool reflected)
        {
            NDArray operand = NumericProtocolOperand(other, reflected, "divmod()");
            RejectVoidNumericProtocol(operand, "divmod");
            NDArray left = reflected ? operand : this;
            NDArray right = reflected ? this : operand;
            bool scalar = UsesScalarMath(operand);
            using FloatingPointErrors.ScalarOperationLabel label = new(scalar, "divmod");
            NDArray first = NDSubclass.PlainUfuncInput(left);
            NDArray second = ReferenceEquals(left, right) ? first : NDSubclass.PlainUfuncInput(right);
            (NDArray quotient, NDArray remainder) = first.TensorEngine.DivMod(first, second);
            return NDSubclass.ArrayWrap(
                (RetainBinaryProtocolDType(quotient, scalar, left, right), RetainBinaryProtocolDType(remainder, scalar, left, right)),
                null, left, right, null, -1);
        }

        [NDScopedCovered]
        private NDArray PowerProtocol(object other, bool reflected)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            if (DefersToScalar(other))
                return null;
            if (!reflected && !IsNumPyScalar && typecode != NPTypeCode.Void)
            {
                if (FastArrayPowerOperation(other) is { } fast)
                    return PreserveProtocolDType(ApplyFastArrayPower(fast), this);
            }
            if (IsNumPyScalar)
            {
                NDArray scalar = typecode switch
                {
                    NPTypeCode.Half => RealScalarPower<Half>(other, reflected),
                    NPTypeCode.Single => RealScalarPower<float>(other, reflected),
                    NPTypeCode.Double => RealScalarPower<double>(other, reflected),
                    _ => null
                };
                if (scalar is not null)
                    return scalar;
            }

            NDArray operand = NumericProtocolOperand(other, reflected, "** or pow()");
            RejectVoidNumericProtocol(operand, "power");
            NDArray left = reflected ? operand : this;
            NDArray right = reflected ? this : operand;
            bool scalarMath = UsesScalarMath(operand);
            using FloatingPointErrors.ScalarOperationLabel label = new(scalarMath, "power");
            DType loop = WeakComplexPowerLoop(operand);
            NDArray result = left.TensorEngine.Power(left, right, loop);
            return RetainBinaryProtocolDType(result, scalarMath, left, right);
        }

        private void RejectVoidNumericProtocol(NDArray other, string name)
        {
            if (typecode == NPTypeCode.Void || other.typecode == NPTypeCode.Void)
                throw new TypeError($"ufunc '{name}' not supported for the input types, and the inputs could not " +
                    "be safely coerced to any supported types according to the casting rule ''safe''");
        }

        private DType WeakComplexPowerLoop(NDArray operand)
            => operand.WasPythonLiteral && operand.typecode == NPTypeCode.Complex &&
               typecode is NPTypeCode.Half or NPTypeCode.Single ? DType.Complex64 : null;

        private protected UnaryOp? FastArrayPowerOperation(object other)
        {
            // NumPy's ndarray fast_scalar_power only recognizes exact Python int and float.
            object literal = other is NDArray marked && marked.WasPythonLiteral ? marked.Nep50Operand : other;
            if (IsPythonInteger(literal, out BigInteger exponent))
            {
                if (exponent == 2)
                    return UnaryOp.Square;
                if (exponent == -1 && dtype.kind is 'f' or 'c')
                    return UnaryOp.Reciprocal;
            }
            return literal is 0.5 or 0.5f && dtype.kind is 'f' or 'c' ? UnaryOp.Sqrt : null;
        }

        private protected NDArray ApplyFastArrayPower(UnaryOp operation, NDArray output = null) => operation switch
        {
            UnaryOp.Square => TensorEngine.Square(this, @out: output),
            UnaryOp.Reciprocal => TensorEngine.Reciprocal(this, @out: output),
            UnaryOp.Sqrt => TensorEngine.Sqrt(this, @out: output),
            _ => throw new ArgumentOutOfRangeException(nameof(operation))
        };

        private bool DeclinesScalarDivision(object other)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            return IsNumPyScalar && (dtype.kind == 'c' || DefersToScalar(other));
        }

        [NDScopedCovered]
        private NDArray NumericProtocolOperand(object other, bool reflected, string operation, bool checkNarrowCast = true)
        {
            if (other is NDArray array)
                ObjectDisposedException.ThrowIf(array.IsDisposed, array);
            if (other is BigInteger integer)
                return PackProtocolInteger(integer);
            if (other is long wide && (wide < int.MinValue || wide > int.MaxValue) && dtype.kind is 'b' or 'i' or 'u')
                return PackProtocolInteger(wide);
            if (other is uint word && word > int.MaxValue && dtype.kind is 'b' or 'i' or 'u')
                return PackProtocolInteger(word);
            if (other is ulong unsigned && unsigned > int.MaxValue && dtype.kind is 'b' or 'i' or 'u')
                return PackProtocolInteger(unsigned);
            if (other is null || other.GetType() == typeof(object))
            {
                if (operation == "divmod()" && !IsNumPyScalar)
                    throw NDStringUfuncs.NotSupportedForInputTypes("divmod");
                string own = dtype.kind switch
                {
                    'b' => "bool", 'i' or 'u' => "int", 'f' => "float", 'c' => "complex",
                    _ => "numpy.ndarray"
                };
                string name = other is null ? "NoneType" : "object";
                string left = reflected ? name : own, right = reflected ? own : name;
                throw new TypeError($"unsupported operand type(s) for {operation}: '{left}' and '{right}'");
            }
            if (checkNarrowCast && typecode is NPTypeCode.Half or NPTypeCode.Single or NPTypeCode.Complex64 &&
                FloatingPointErrors.Active is { } errors && (errors.Needed & FloatingPointStatus.Overflow) != 0)
            {
                object literal = other is NDArray python && python.WasPythonLiteral ? python.Nep50Operand : other;
                double value = literal switch
                {
                    ushort x => x, int x => x, uint x => x, long x => x, ulong x => x, float x => x, double x => x,
                    _ => 0d
                };
                bool narrowOverflow = double.IsFinite(value) &&
                    (typecode == NPTypeCode.Half ? Half.IsInfinity((Half)value) : OverflowsSingle(value));
                bool narrowsComplex = operation is "** or pow()" or "power" or "add" or "subtract" or "multiply" or "divide" or "@";
                if (narrowOverflow || narrowsComplex && literal is Complex complex &&
                    (OverflowsSingle(complex.Real) || OverflowsSingle(complex.Imaginary)))
                    errors.Report("cast", FloatingPointStatus.Overflow);
            }
            return OperatorOperand(other);
        }

        private static bool OverflowsSingle(double value) => double.IsFinite(value) && float.IsInfinity((float)value);

        private NDArray PackProtocolInteger(BigInteger value)
        {
            if (dtype.kind is 'f' or 'c')
            {
                double number = ProtocolIntegerAsDouble(value);
                if (typecode == NPTypeCode.Half && Half.IsInfinity((Half)number) ||
                    typecode is NPTypeCode.Single or NPTypeCode.Complex64 && float.IsInfinity((float)number))
                    FloatingPointErrors.Active?.Report("cast", FloatingPointStatus.Overflow);
                return PythonLiteral(number);
            }
            BigInteger minimum = DTypeRegistry.CLongIs32Bit ? int.MinValue : long.MinValue;
            BigInteger maximum = DTypeRegistry.CLongIs32Bit ? int.MaxValue : long.MaxValue;
            switch (typecode)
            {
                case NPTypeCode.Boolean:
                case NPTypeCode.Int64:
                    if (value < long.MinValue || value > long.MaxValue)
                        throw new OverflowError(dtype.@char == 'l'
                            ? "Python int too large to convert to C long" : "int too big to convert");
                    break;
                case NPTypeCode.UInt64:
                    if (value < long.MinValue || value > ulong.MaxValue)
                        throw new OverflowError(dtype.@char == 'L'
                            ? "Python int too large to convert to C long" : "int too big to convert");
                    break;
                case NPTypeCode.UInt32:
                    if (value > uint.MaxValue && DTypeRegistry.CLongIs32Bit || value < minimum || value > ulong.MaxValue)
                        throw new OverflowError("Python int too large to convert to C long");
                    break;
                default:
                    if (value < minimum || value > maximum)
                        throw new OverflowError("Python int too large to convert to C long");
                    break;
            }
            return value > long.MaxValue ? PythonLiteral((ulong)value) : PythonLiteral((long)value);
        }

        private static double ProtocolIntegerAsDouble(BigInteger value)
        {
            try
            {
                return PyScalar.IntTrueDivide(value, BigInteger.One);
            }
            catch (OverflowError)
            {
                throw new OverflowError("int too large to convert to float");
            }
        }

        private bool DefersToScalar(object other)
        {
            if (other is NDArray candidate)
                ObjectDisposedException.ThrowIf(candidate.IsDisposed, candidate);
            if (!IsNumPyScalar || dtype.kind is not ('i' or 'u' or 'f' or 'c') ||
                other is not NDArray scalar || !scalar.IsNumPyScalar || scalar.WasPythonLiteral || scalar.WasPythonBool ||
                scalar.dtype.kind is not ('i' or 'u' or 'f' or 'c'))
                return false;
            return !DTypeCasting.CanCastTypeTo(scalar.dtype, dtype, NPY_CASTING.NPY_SAFE_CASTING) &&
                DTypeCasting.CanCastTypeTo(dtype, scalar.dtype, NPY_CASTING.NPY_SAFE_CASTING);
        }

        private bool UsesScalarMath(NDArray operand)
            => IsNumPyScalar && dtype.kind is 'i' or 'u' or 'f' or 'c' && operand.IsNumPyScalar &&
                (operand.WasPythonLiteral ? DTypePromotion.ResultType(this, operand.Nep50Operand).typecode == typecode
                    : DTypeCasting.CanCastTypeTo(operand.dtype, dtype, NPY_CASTING.NPY_SAFE_CASTING));

        [NDAnchored]
        private bool IsMinimumSignedScalar() => typecode switch
        {
            NPTypeCode.SByte => GetAtIndex<sbyte>(0) == sbyte.MinValue,
            NPTypeCode.Int16 => GetAtIndex<short>(0) == short.MinValue,
            NPTypeCode.Int32 => GetAtIndex<int>(0) == int.MinValue,
            NPTypeCode.Int64 => GetAtIndex<long>(0) == long.MinValue,
            _ => false
        };

        [NDAnchored]
        private NDArray RealScalarPower<T>(object other, bool reflected) where T : unmanaged, IFloatingPointIeee754<T>
        {
            T value;
            switch (other)
            {
                case bool x: value = x ? T.One : T.Zero; break;
                case sbyte x: value = T.CreateTruncating(x); break;
                case byte x: value = T.CreateTruncating(x); break;
                case short x: value = T.CreateTruncating(x); break;
                case ushort x: value = PackRealPowerLiteral<T>(x); break;
                case int x: value = PackRealPowerLiteral<T>(x); break;
                case uint x: value = PackRealPowerLiteral<T>(x); break;
                case long x: value = PackRealPowerLiteral<T>(x); break;
                case ulong x: value = PackRealPowerLiteral<T>(x); break;
                case BigInteger x: value = PackRealPowerLiteral<T>(ProtocolIntegerAsDouble(x)); break;
                case float x: value = PackRealPowerLiteral<T>(x); break;
                case double x: value = PackRealPowerLiteral<T>(x); break;
                case NDArray scalar when scalar.IsNumPyScalar && scalar.WasPythonLiteral:
                    return RealScalarPower<T>(scalar.Nep50Operand, reflected);
                case NDArray scalar when scalar.IsNumPyScalar && scalar.typecode == typecode:
                    value = scalar.GetAtIndex<T>(0);
                    break;
                case NDArray scalar when scalar.IsNumPyScalar &&
                    DTypeCasting.CanCastTypeTo(scalar.dtype, dtype, NPY_CASTING.NPY_SAFE_CASTING):
                    if (!TryReadSmallerRealScalar(scalar, out value))
                        return null;
                    break;
                default: return null;
            }

            T own = GetAtIndex<T>(0);
            T left = reflected ? value : own, right = reflected ? own : value;
            T power = T.Pow(left, right);
            FloatingPointErrors.State errors = FloatingPointErrors.Active;
            if (errors is not null && errors.Needed != FloatingPointStatus.None)
            {
                FloatingPointStatus status = FloatingPointErrors.Fold(BinaryOp.Power, false, typecode, false, left, right, power);
                // UCRT pow returns zero early when the natural exponent reaches -1024. The smaller
                // underflow tail still reports the normal IEEE underflow flag.
                if (typeof(T) == typeof(double) && power == T.Zero && OperatingSystem.IsWindows() &&
                    T.Log(T.Abs(left)) * right <= T.CreateChecked(-1024))
                    status &= ~FloatingPointStatus.Underflow;
                if (status != FloatingPointStatus.None)
                    errors.Report("scalar power", status);
            }
            NDArray result = Scalar(power);
            return PreserveProtocolDType(result, this);
        }

        private static T PackRealPowerLiteral<T>(double value) where T : unmanaged, IFloatingPointIeee754<T>
        {
            T packed = T.CreateTruncating(value);
            if (T.IsInfinity(packed) && double.IsFinite(value))
                FloatingPointErrors.Active?.Report("cast", FloatingPointStatus.Overflow);
            return packed;
        }

        [NDAnchored]
        private static bool TryReadSmallerRealScalar<T>(NDArray scalar, out T value)
            where T : unmanaged, IFloatingPointIeee754<T>
        {
            switch (scalar.typecode)
            {
                case NPTypeCode.Boolean: value = scalar.GetAtIndex<bool>(0) ? T.One : T.Zero; return true;
                case NPTypeCode.SByte: value = T.CreateTruncating(scalar.GetAtIndex<sbyte>(0)); return true;
                case NPTypeCode.Byte: value = T.CreateTruncating(scalar.GetAtIndex<byte>(0)); return true;
                case NPTypeCode.Int16: value = T.CreateTruncating(scalar.GetAtIndex<short>(0)); return true;
                case NPTypeCode.UInt16: value = T.CreateTruncating(scalar.GetAtIndex<ushort>(0)); return true;
                case NPTypeCode.Int32: value = T.CreateTruncating(scalar.GetAtIndex<int>(0)); return true;
                case NPTypeCode.UInt32: value = T.CreateTruncating(scalar.GetAtIndex<uint>(0)); return true;
                case NPTypeCode.Int64: value = T.CreateTruncating(scalar.GetAtIndex<long>(0)); return true;
                case NPTypeCode.UInt64: value = T.CreateTruncating(scalar.GetAtIndex<ulong>(0)); return true;
                case NPTypeCode.Half: value = T.CreateTruncating(scalar.GetAtIndex<Half>(0)); return true;
                case NPTypeCode.Single: value = T.CreateTruncating(scalar.GetAtIndex<float>(0)); return true;
                default: value = default; return false;
            }
        }

        private static NDArray PreserveProtocolDType(NDArray result, NDArray left, NDArray right = null)
        {
            if (left.dtype.Meta is not LegacyBuiltinDTypeMeta { OwnsTypeCode: false } &&
                right?.dtype.Meta is not LegacyBuiltinDTypeMeta { OwnsTypeCode: false })
                return result;
            if (ReferenceEquals(result.Storage, left.Storage) || right is not null && ReferenceEquals(result.Storage, right.Storage))
                return result;

            DTypeMeta selected = right is null ? left.dtype.Meta : DTypePromotion.ResultType(left.Nep50Operand, right.Nep50Operand).Meta;
            if (selected == DTypeRegistry.CLongDouble && result.typecode == NPTypeCode.Double)
                selected = DTypeRegistry.LongDouble;
            if (selected is LegacyBuiltinDTypeMeta { OwnsTypeCode: false } && result.typecode == selected.TypeCode)
                result.Storage.AdoptLaneSharingDescr(selected.default_descr());
            return result;
        }

        private NDArray RetainBinaryProtocolDType(NDArray result, bool scalar, NDArray left, NDArray right)
        {
            if (!scalar)
                return PreserveProtocolDType(result, left, right);
            if (result.typecode == typecode && result.dtype.Meta != dtype.Meta &&
                !ReferenceEquals(result.Storage, left.Storage) && !ReferenceEquals(result.Storage, right.Storage))
                result.Storage.SetLaneDescr(dtype.Meta.singleton);
            return result;
        }

        private static int RoundDigits(object value)
        {
            if (!TryIntegerIndex(value, out BigInteger digits))
            {
                NDScalarType scalar = value is NDArray nd && nd.IsNumPyScalar ? NDScalarType.Of(nd.dtype.Meta) : null;
                string type = scalar is null ? NDPyObject.TypeName(value) : $"{scalar.__module__}.{scalar.__name__}";
                throw new TypeError($"'{type}' object cannot be interpreted as an integer");
            }
            if (digits < int.MinValue || digits > int.MaxValue)
            {
                if (OperatingSystem.IsWindows() || digits < long.MinValue || digits > long.MaxValue)
                    throw new OverflowError("Python int too large to convert to C long");
                throw new OverflowError(digits < 0 ? "signed integer is less than minimum" : "signed integer is greater than maximum");
            }
            return (int)digits;
        }

        internal static bool TryIntegerIndex(object value, out BigInteger index)
        {
            switch (value)
            {
                case bool b: index = b ? BigInteger.One : BigInteger.Zero; return true;
                case char c: index = c; return true;
                case NDArray nd:
                    ObjectDisposedException.ThrowIf(nd.IsDisposed, nd);
                    if (nd.ndim == 0 && (nd.typecode.IsInteger() || nd.typecode == NPTypeCode.Char))
                    {
                        index = nd.ReadIntegerIndex();
                        return true;
                    }
                    index = default;
                    return false;
                default: return IsPythonInteger(value, out index);
            }
        }

        private static bool IsPythonInteger(object value, out BigInteger integer)
        {
            switch (value)
            {
                case sbyte x: integer = x; return true;
                case byte x: integer = x; return true;
                case short x: integer = x; return true;
                case ushort x: integer = x; return true;
                case int x: integer = x; return true;
                case uint x: integer = x; return true;
                case long x: integer = x; return true;
                case ulong x: integer = x; return true;
                case BigInteger x: integer = x; return true;
                default: integer = default; return false;
            }
        }

        [NDAnchored]
        private BigInteger ReadIntegerIndex() => typecode switch
        {
            NPTypeCode.SByte => GetAtIndex<sbyte>(0),
            NPTypeCode.Byte => GetAtIndex<byte>(0),
            NPTypeCode.Int16 => GetAtIndex<short>(0),
            NPTypeCode.UInt16 => GetAtIndex<ushort>(0),
            NPTypeCode.Int32 => GetAtIndex<int>(0),
            NPTypeCode.UInt32 => GetAtIndex<uint>(0),
            NPTypeCode.Int64 => GetAtIndex<long>(0),
            NPTypeCode.UInt64 => GetAtIndex<ulong>(0),
            _ => GetAtIndex<char>(0),
        };
    }
}
