using System;

namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            public static partial class add
            {
                /// <summary>Applies <see cref="np.add"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.add), np.add);
            }

            /// <summary>Method forms of <see cref="np.subtract"/>.</summary>
            public static partial class subtract
            {
                /// <summary>Applies <see cref="np.subtract"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.subtract), np.subtract);
            }

            public static partial class multiply
            {
                /// <summary>Applies <see cref="np.multiply"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.multiply), np.multiply);
            }

            /// <summary>Method forms of <see cref="np.true_divide"/>.</summary>
            public static partial class true_divide
            {
                /// <summary>Applies <see cref="np.true_divide"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.divide), np.true_divide);
            }

            /// <summary>Method forms of <see cref="np.floor_divide"/>.</summary>
            public static partial class floor_divide
            {
                /// <summary>Applies <see cref="np.floor_divide"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.floor_divide), np.floor_divide);
            }

            /// <summary>Method forms of <see cref="np.power"/>.</summary>
            public static partial class power
            {
                /// <summary>Applies <see cref="np.power"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.power), np.power);
            }

            /// <summary>Method forms of <see cref="np.float_power"/>.</summary>
            public static partial class float_power
            {
                /// <summary>Applies <see cref="np.float_power"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.float_power), np.float_power);
            }

            /// <summary>Method forms of <see cref="np.remainder"/>.</summary>
            public static partial class remainder
            {
                /// <summary>Applies <see cref="np.remainder"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.remainder), np.remainder);
            }

            /// <summary>Method forms of <see cref="np.fmod"/>.</summary>
            public static partial class fmod
            {
                /// <summary>Applies <see cref="np.fmod"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.fmod), np.fmod);
            }

            public static partial class maximum
            {
                /// <summary>Applies <see cref="np.maximum"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.maximum), np.maximum);
            }

            public static partial class minimum
            {
                /// <summary>Applies <see cref="np.minimum"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.minimum), np.minimum);
            }

            /// <summary>Method forms of <see cref="np.fmax"/>.</summary>
            public static partial class fmax
            {
                /// <summary>Applies <see cref="np.fmax"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.fmax), np.fmax);
            }

            /// <summary>Method forms of <see cref="np.fmin"/>.</summary>
            public static partial class fmin
            {
                /// <summary>Applies <see cref="np.fmin"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.fmin), np.fmin);
            }

            /// <summary>Method forms of <see cref="np.divmod"/>.</summary>
            public static partial class divmod
            {
                /// <summary>Computes the quotient and remainder for every pair of elements in the operands.</summary>
                public static (NDArray Quotient, NDArray Remainder) outer(NDArray A, NDArray B,
                    (NDArray Quotient, NDArray Remainder) @out = default, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.divmod), np.divmod);
            }

            [SubclassAware]
            private static TResult Outer<TOut, TResult>(NDArray A, NDArray B, TOut @out, NDArray where, DType dtype,
                string name, Func<NDArray, NDArray, TOut, NDArray, DType, TResult> apply)
            {
                ArgumentNullException.ThrowIfNull(A);
                ArgumentNullException.ThrowIfNull(B);
                if (A is NDMatrix || B is NDMatrix)
                    throw new TypeError($"{name}.outer() was passed a numpy matrix as {(A is NDMatrix ? "first" : "second")} argument. " +
                        "Special handling of matrix is removed. Convert to a ndarray via 'matrix.A' ");

                int rank = A.ndim + B.ndim;
                if (rank > NPY_MAXDIMS)
                    throw new ValueError(FormattableString.Invariant(
                        $"maximum supported dimension for an ndarray is {NPY_MAXDIMS}, but `{name}.outer()` result would have {rank}."));

                using NDArray left = PrepareOuterOperand(A, B.ndim);
                using NDArray right = PrepareOuterOperand(B, 0);
                TResult result = apply(left ?? A, right ?? B, @out, where, dtype);
                if (dtype?.Meta is LegacyBuiltinDTypeMeta { OwnsTypeCode: false })
                {
                    if (@out is null && result is NDArray array)
                        PreserveOuterDescriptor(array, A, B, dtype);
                    else if (result is ValueTuple<NDArray, NDArray> pair && @out is ValueTuple<NDArray, NDArray> supplied)
                    {
                        if (supplied.Item1 is null)
                            PreserveOuterDescriptor(pair.Item1, A, B, dtype);
                        if (supplied.Item2 is null)
                            PreserveOuterDescriptor(pair.Item2, A, B, dtype);
                    }
                }
                return result;
            }

            private static void PreserveOuterDescriptor(NDArray result, NDArray left, NDArray right, DType dtype)
            {
                if (!ReferenceEquals(result.Storage, left.Storage) && !ReferenceEquals(result.Storage, right.Storage))
                    result.Storage.AdoptLaneSharingDescr(dtype);
            }

            // PyArray_FROM_O materializes Python scalars as strong arrays before the ufunc resolves the loop.
            // Return only owned wrappers so callers can dispose them without touching either original operand.
            private static NDArray PrepareOuterOperand(NDArray input, int trailingAxes)
            {
                NDArray strong = NDArray.PythonScalarAsArray(input);
                if (ReferenceEquals(strong, input))
                    return trailingAxes == 0 ? (input.WasScalarArgument ? input.view() : null) : AppendOuterAxes(input, trailingAxes);
                if (trailingAxes == 0)
                    return strong;

                using (strong)
                    return AppendOuterAxes(strong, trailingAxes);
            }

            private static NDArray AppendOuterAxes(NDArray input, int count)
            {
                long[] dims = new long[input.ndim + count];
                input.Shape.dimensions.AsSpan().CopyTo(dims);
                dims.AsSpan(input.ndim).Fill(1);
                return input.reshape(new Shape(dims, copy: false), copy: false);
            }
        }
    }
}
