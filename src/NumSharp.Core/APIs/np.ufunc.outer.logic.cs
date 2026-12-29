namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            /// <summary>Method forms of <see cref="np.equal"/>.</summary>
            public static partial class equal
            {
                /// <summary>Applies <see cref="np.equal"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.equal), np.equal);
            }

            /// <summary>Method forms of <see cref="np.not_equal"/>.</summary>
            public static partial class not_equal
            {
                /// <summary>Applies <see cref="np.not_equal"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.not_equal), np.not_equal);
            }

            /// <summary>Method forms of <see cref="np.less"/>.</summary>
            public static partial class less
            {
                /// <summary>Applies <see cref="np.less"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.less), np.less);
            }

            /// <summary>Method forms of <see cref="np.less_equal"/>.</summary>
            public static partial class less_equal
            {
                /// <summary>Applies <see cref="np.less_equal"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.less_equal), np.less_equal);
            }

            /// <summary>Method forms of <see cref="np.greater"/>.</summary>
            public static partial class greater
            {
                /// <summary>Applies <see cref="np.greater"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.greater), np.greater);
            }

            /// <summary>Method forms of <see cref="np.greater_equal"/>.</summary>
            public static partial class greater_equal
            {
                /// <summary>Applies <see cref="np.greater_equal"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.greater_equal), np.greater_equal);
            }

            /// <summary>Method forms of <see cref="np.logical_and"/>.</summary>
            public static partial class logical_and
            {
                /// <summary>Applies <see cref="np.logical_and"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.logical_and), np.logical_and);
            }

            /// <summary>Method forms of <see cref="np.logical_or"/>.</summary>
            public static partial class logical_or
            {
                /// <summary>Applies <see cref="np.logical_or"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.logical_or), np.logical_or);
            }

            /// <summary>Method forms of <see cref="np.logical_xor"/>.</summary>
            public static partial class logical_xor
            {
                /// <summary>Applies <see cref="np.logical_xor"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.logical_xor), np.logical_xor);
            }

            /// <summary>Method forms of <see cref="np.bitwise_and"/>.</summary>
            public static partial class bitwise_and
            {
                /// <summary>Applies <see cref="np.bitwise_and"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.bitwise_and), np.bitwise_and);
            }

            /// <summary>Method forms of <see cref="np.bitwise_or"/>.</summary>
            public static partial class bitwise_or
            {
                /// <summary>Applies <see cref="np.bitwise_or"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.bitwise_or), np.bitwise_or);
            }

            /// <summary>Method forms of <see cref="np.bitwise_xor"/>.</summary>
            public static partial class bitwise_xor
            {
                /// <summary>Applies <see cref="np.bitwise_xor"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.bitwise_xor), np.bitwise_xor);
            }

            /// <summary>Method forms of <see cref="np.left_shift"/>.</summary>
            public static partial class left_shift
            {
                /// <summary>Applies <see cref="np.left_shift"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.left_shift), np.left_shift);
            }

            /// <summary>Method forms of <see cref="np.right_shift"/>.</summary>
            public static partial class right_shift
            {
                /// <summary>Applies <see cref="np.right_shift"/> to every pair of elements of <paramref name="A"/> and <paramref name="B"/>.</summary>
                public static NDArray outer(NDArray A, NDArray B, NDArray @out = null, NDArray where = null, DType dtype = null)
                    => Outer(A, B, @out, where, dtype, nameof(np.right_shift), np.right_shift);
            }
        }
    }
}
