namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            /// <summary>Method forms of <see cref="np.gcd"/>.</summary>
            public static partial class gcd
            {
                /// <summary>Applies <see cref="np.gcd"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.gcd), np.gcd);
            }

            /// <summary>Method forms of <see cref="np.lcm"/>.</summary>
            public static partial class lcm
            {
                /// <summary>Applies <see cref="np.lcm"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.lcm), np.lcm);
            }

            /// <summary>Method forms of <see cref="np.hypot"/>.</summary>
            public static partial class hypot
            {
                /// <summary>Applies <see cref="np.hypot"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.hypot), np.hypot);
            }

            /// <summary>Method forms of <see cref="np.arctan2"/>.</summary>
            public static partial class arctan2
            {
                /// <summary>Applies <see cref="np.arctan2"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.arctan2), np.arctan2);
            }

            /// <summary>Method forms of <see cref="np.logaddexp"/>.</summary>
            public static partial class logaddexp
            {
                /// <summary>Applies <see cref="np.logaddexp"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.logaddexp), np.logaddexp);
            }

            /// <summary>Method forms of <see cref="np.logaddexp2"/>.</summary>
            public static partial class logaddexp2
            {
                /// <summary>Applies <see cref="np.logaddexp2"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.logaddexp2), np.logaddexp2);
            }

            /// <summary>Method forms of <see cref="np.nextafter"/>.</summary>
            public static partial class nextafter
            {
                /// <summary>Applies <see cref="np.nextafter"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.nextafter), np.nextafter);
            }

            /// <summary>Method forms of <see cref="np.copysign"/>.</summary>
            public static partial class copysign
            {
                /// <summary>Applies <see cref="np.copysign"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.copysign), np.copysign);
            }

            /// <summary>Method forms of <see cref="np.heaviside"/>.</summary>
            public static partial class heaviside
            {
                /// <summary>Applies <see cref="np.heaviside"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.heaviside), np.heaviside);
            }
        }
    }
}
