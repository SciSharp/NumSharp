namespace NumSharp
{
    public partial class np
    {
        /// <summary>
        /// Machine limits for floating point types.
        /// </summary>
        /// <returns>An finfo object describing the floating point type limits.</returns>
        /// <exception cref="TypeError"><paramref name="dtype"/> is null (NumPy 2.5's <c>dtype must not be None</c>).</exception>
        /// <exception cref="ValueError">Not a floating point or complex dtype: NumPy 2.5's <c>data type dtype('int32') not
        ///     compatible with finfo</c>.</exception>
        /// <remarks>
        /// https://numpy.org/doc/stable/reference/generated/numpy.finfo.html
        /// <para>An ARRAY is not a dtype: NumPy's <c>np.finfo(arr)</c> raises <c>data type dtype('O') not compatible with
        /// finfo</c>; NumSharp has no array overload since API-parity batch 7, so pass <c>arr.dtype</c>.</para>
        /// </remarks>
        /// <example>
        /// <code>
        /// var info = np.finfo(np.float64);
        /// Console.WriteLine(info.bits);       // 64
        /// Console.WriteLine(info.eps);        // ~2.22e-16
        /// Console.WriteLine(info.precision);  // 15
        /// </code>
        /// </example>
        /// <param name="dtype">
        ///     The floating point dtype — one descriptor parameter, like NumPy's: a C# <see cref="Type"/> (<c>typeof(double)</c>),
        ///     an <see cref="NPTypeCode"/> or a <see cref="DType"/> (<c>np.float64</c>, <c>arr.dtype</c>) convert implicitly; a
        ///     string binds <see cref="finfo(string)"/>, which reads it as NumPy does.
        /// </param>
        public static finfo finfo(DType dtype) => new finfo(dtype);

        /// <summary>
        ///     Machine limits of a floating-point scalar CLASS — NumPy's <c>np.finfo(cls)</c>: a concrete class gives its
        ///     dtype's limits (<c>np.finfo((NDScalarType)np.float32)</c> is <c>np.finfo(np.float32)</c>), a complex class its
        ///     real part's (<c>np.finfo(np.complex64)</c> is float32's, although NumSharp has no complex64 dtype), and a
        ///     Python built-in class the limits of the NumPy class NumPy reads it as (<c>np.finfo(NDScalarType.PyFloat)</c>
        ///     is float64's).
        /// </summary>
        /// <param name="dtype">The scalar class.</param>
        /// <returns>The limits.</returns>
        /// <exception cref="TypeError"><paramref name="dtype"/> is null (NumPy 2.5's <c>dtype must not be None</c>).</exception>
        /// <exception cref="ValueError">
        ///     The class is not inexact — NumPy 2.5's text, which names the class's dtype: <c>data type dtype('int64') not
        ///     compatible with finfo</c> (also for <c>int</c>, whose NumPy class is int64). An abstract class is
        ///     <c>data type dtype('O') not compatible with finfo</c>: NumPy's <c>finfo</c> retries a value that converts to
        ///     no dtype with the dtype of its TYPE, and the type of a class is Python's <c>type</c>, an object dtype — so
        ///     even <c>np.finfo(np.floating)</c> names <c>dtype('O')</c>.
        /// </exception>
        public static finfo finfo(NDScalarType dtype)
        {
            if (dtype is null)
                throw new TypeError("dtype must not be None");
            if (dtype.IsAbstract)
                throw new ValueError("data type dtype('O') not compatible with finfo");

            // A Python built-in class is read as NumPy's dtype(cls).type (float -> float64, int -> int64), as every NumPy
            // dtype argument is; a class that is not inexact has no floating-point constants, and NumPy's error names
            // its dtype.
            var cls = dtype.NumPyClass;
            if (!inexact.__subclasscheck__(cls))
            {
                // A class NumSharp has no dtype for (object_, void: the NumPy dtypes of Python's object / memoryview too)
                // is named by its NumPy kind, which for those two IS the descriptor's character: dtype('O') / dtype('V').
                if (cls.IsDtypeless)
                    throw new ValueError($"data type dtype('{cls.NumPyKind}') not compatible with finfo");
                throw global::NumSharp.finfo.NotCompatible(cls.ToDescriptor());
            }
            // NumPy's _convert_to_float: a complex class has its real part's limits. complex64 has no NumSharp dtype, so
            // its float32 part is named here instead of reached through the descriptor.
            if (cls.IsDtypeless)
                return new finfo(float32);
            return new finfo(cls.ToDescriptor());
        }

        /// <summary>
        ///     Machine limits of the floating-point dtype a STRING names — NumPy's <c>np.finfo("float64")</c>, read as NumPy
        ///     reads it: <c>numeric.dtype(dtype)</c>, and when that raises TypeError (the string names no dtype) the dtype of
        ///     the value's TYPE, <c>str</c> — so <c>np.finfo("foo")</c> and <c>np.finfo("")</c> are NumPy 2.5's <c>data type
        ///     dtype('&lt;U') not compatible with finfo</c>.
        /// </summary>
        /// <param name="dtype">A dtype string (<c>"float32"</c>, <c>"f2"</c>, <c>"double"</c>); null is NumPy's None, which
        ///     NumPy 2.5 refuses (NumPy 2.4 still read it as float64, with a DeprecationWarning since 1.25).</param>
        /// <returns>An finfo object describing the floating point type limits.</returns>
        /// <exception cref="TypeError"><paramref name="dtype"/> is null (NumPy 2.5's <c>dtype must not be None</c>).</exception>
        /// <exception cref="ValueError">The string names a non-inexact dtype (<c>"int32"</c>: <c>data type dtype('int32')
        ///     not compatible with finfo</c>) or no dtype at all (<c>dtype('&lt;U')</c>) — NumPy 2.5's texts.</exception>
        /// <exception cref="NotSupportedException">The string names a NumPy dtype NumSharp does not model (<c>"O"</c>,
        ///     <c>"V"</c>): <see cref="dtype(string)"/>'s refusal.</exception>
        /// <example>
        /// <code>
        /// var info = np.finfo("float64");
        /// Console.WriteLine(info.bits);  // 64
        /// </code>
        /// </example>
        /// <remarks>An ARRAY is not a dtype: NumPy's <c>np.finfo(arr)</c> reads its type (an object dtype) and raises
        ///     <c>data type dtype('O') not compatible with finfo</c>; NumSharp has no array overload since API-parity
        ///     batch 7, so pass <c>arr.dtype</c>. Before that batch this parameter was named <c>dtypeName</c>, and a null or
        ///     empty string raised NumSharp's own ArgumentException.</remarks>
        public static finfo finfo(string dtype)
        {
            // NumPy 2.5: `if dtype is None: raise TypeError("dtype must not be None")`, then `try: dtype =
            // numeric.dtype(dtype) except TypeError: dtype = numeric.dtype(type(dtype))`. A string naming no dtype falls
            // back to str's dtype, which the constructor refuses with NumPy's text; only a TypeError takes the fallback
            // (an unmodelled NumPy dtype's NotSupportedException propagates). `np.dtype` — not the parameter, which
            // shadows the method's simple name here.
            if (dtype is null)
                throw new TypeError("dtype must not be None");
            DType resolved;
            try
            {
                resolved = np.dtype(dtype);
            }
            catch (TypeError)
            {
                resolved = str_;
            }
            return new finfo(resolved);
        }
    }
}
