using System;
using System.Linq;
using AwesomeAssertions;
using AwesomeAssertions.Execution;

namespace NumSharp.Tests.LinearAlgebra
{
    /// <summary>
    ///     The product of two stacks of matrices is computed into memory that nobody cleared: whoever computes a matrix writes every one of its
    ///     elements, and a product over an inner dimension of 0, which nobody computes, is zeros all the same.
    /// </summary>
    [TestClass]
    public class MatmulStackMemoryTests
    {
        /// <summary>
        ///     Leaves buffers full of ones bits (a NaN in every float dtype, -1 or the largest number in every other) for the next allocations
        ///     of this size: the pool hands out what was given back last.
        /// </summary>
        /// <param name="dtype">The dtype of the arrays the next product allocates.</param>
        /// <param name="size">Their elements.</param>
        private static unsafe void Poison(NPTypeCode dtype, long size)
        {
            if (size == 0)
                return;
            var held = Enumerable.Range(0, 4).Select(_ => new NDArray(dtype, new Shape(size), false)).ToArray();
            foreach (var array in held)
                new Span<byte>((void*)array.Address, checked((int)(size * array.dtypesize))).Fill(0xFF);
            foreach (var array in held)
                array.Dispose();
        }

        /// <summary>
        ///     Every dtype, and every shape that goes a way of its own (a row, a column, one element in the middle, a repeated operand, views in
        ///     another order), against the same matrices multiplied one after another by the definition.
        /// </summary>
        /// <param name="dtype">The dtype.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for another element.</exception>
        [NDScoped]
        [TestMethod]
        [DataRow(NPTypeCode.Boolean), DataRow(NPTypeCode.SByte), DataRow(NPTypeCode.Byte), DataRow(NPTypeCode.Int16), DataRow(NPTypeCode.UInt16), DataRow(NPTypeCode.Int32),
         DataRow(NPTypeCode.UInt32), DataRow(NPTypeCode.Int64), DataRow(NPTypeCode.UInt64), DataRow(NPTypeCode.Char), DataRow(NPTypeCode.Half), DataRow(NPTypeCode.Single),
         DataRow(NPTypeCode.Double), DataRow(NPTypeCode.Decimal), DataRow(NPTypeCode.Complex)]
        public void EveryElement_IsWritten(NPTypeCode dtype)
        {
            // Small numbers: every dtype holds the products and their sums.
            NDArray Some(int seed, params long[] shape)
            {
                long size = shape.Aggregate(1L, (p, q) => p * q);
                return np.array(Enumerable.Range(0, checked((int)size)).Select(k => (long)((k * 7 + seed) % 3)).ToArray()).astype(dtype).reshape(new Shape(shape));
            }

            using var scope = new AssertionScope();
            foreach (var (name, a, b) in new (string, NDArray, NDArray)[]
                     {
                         ("matrices", Some(1, 9, 20, 5), Some(2, 9, 5, 24)), ("rows", Some(1, 40, 1, 5), Some(2, 40, 5, 120)), ("columns", Some(1, 40, 120, 5), Some(2, 40, 5, 1)),
                         ("one element in the middle", Some(1, 9, 20, 1), Some(2, 9, 1, 24)), ("rows by columns", Some(1, 4200, 1, 5), Some(2, 4200, 5, 1)),
                         ("one matrix for all", Some(1, 9, 20, 5), Some(2, 5, 24)), ("two axes of matrices", Some(1, 3, 1, 20, 5), Some(2, 4, 5, 24)),
                         ("turned operands", Some(1, 9, 5, 20).swapaxes(-1, -2), Some(2, 9, 24, 5).swapaxes(-1, -2)), ("steps", Some(1, 18, 20, 10)["::2, :, ::2"], Some(2, 9, 10, 24)[":, ::2, ::-1"]),
                         ("nothing in the middle", Some(1, 9, 20, 0), Some(2, 9, 0, 24)),
                     })
            {
                long[] stack = np.broadcast_shapes(a.Shape.dimensions[..^2], b.Shape.dimensions[..^2]).dimensions;
                long m = a.shape[^2], n = b.shape[^1], middle = a.shape[^1];
                var shape = new Shape(stack.Concat(new[] { m, n }).ToArray());
                Poison(dtype, shape.size);
                using var product = np.matmul(a, b);
                product.shape.Should().Equal(shape.dimensions, name);
                product.typecode.Should().Be(dtype, name);

                // The definition, in int64: sum over the middle axis of a's columns times b's rows. Booleans add up to one at most.
                NDArray expected = np.zeros(shape, np.int64);
                for (long k = 0; k < middle; k++)
                    expected = expected + a[Slice.Ellipsis, new Slice(k, k + 1)].astype(np.int64) * b[Slice.Ellipsis, new Slice(k, k + 1), Slice.All].astype(np.int64);
                if (dtype == NPTypeCode.Boolean)
                    expected = np.minimum(expected, 1);
                np.array_equal(product.astype(np.int64), expected).Should().BeTrue("{0} of {1}", name, dtype);
            }
        }
    }
}
