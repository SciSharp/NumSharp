using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using AwesomeAssertions;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends;
using NumSharp.Backends.Kernels;

namespace NumSharp.Tests.LinearAlgebra
{
    /// <summary>
    ///     The managed float32 and float64 products over panels (<c>SimdMatMul.Panels.cs</c>) against the older routes of the class: the
    ///     same bits for every shape, layout and register width, and the older routes' own results wherever a number is not finite.
    /// </summary>
    [TestClass]
    public class ManagedProductPanelTests
    {
        /// <summary>The operand layouts of the comparison: an operand's rows side by side, its columns, a gap after every element, both
        ///     directions reversed, one row repeated, one column repeated, and rows a multiple of 4 KB apart.</summary>
        private static readonly string[] Layouts = { "C", "F", "stepped", "reversed", "one row", "one column", "colliding" };

        /// <summary>Leaves the hooks as other tests of this thread expect them, also after a failure.</summary>
        [TestCleanup]
        public void ResetHooks()
        {
            SimdMatMul.PanelsDisabled = false;
            SimdMatMul.PanelBits = 0;
        }

        /// <summary>Random shapes up to 300 in every layout: at each register width the same bits as the older routes, and nothing written
        ///     beside the result.</summary>
        [TestMethod]
        public void EveryShapeAndLayout_HasTheOlderRoutesBits()
        {
            if (!Avx.IsSupported)
                Assert.Inconclusive("The route needs 256-bit registers.");
            // Edges of tiles (6, 8), panels (8, 16, 32), parts (128, 256) and of the older routes (128, 4,096 multiplications).
            int[] lengths = { 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 16, 17, 20, 24, 31, 32, 33, 47, 48, 49, 63, 64, 65, 100, 127, 128, 129, 130, 200, 255, 256, 257, 300 };
            var random = new System.Random(20261226);
            var failures = new List<string>();
            for (int n = 0; n < 900; n++)
            {
                // One length in three is free, so that a product of three large ones stays rare and the test short.
                int cap = random.Next(3) == 0 ? lengths.Length : 26;
                int rows = lengths[random.Next(cap)], cols = lengths[random.Next(cap)], depth = random.Next(12) == 0 ? 1 : lengths[random.Next(cap)];
                string left = Layouts[random.Next(Layouts.Length)], right = Layouts[random.Next(Layouts.Length)];
                if (n % 2 == 0)
                    Compare<float>(rows, cols, depth, left, right, random.Next(), failures);
                else
                    Compare<double>(rows, cols, depth, left, right, random.Next(), failures);
            }

            failures.Should().BeEmpty();
        }

        /// <summary>A NaN of either sign, an infinity, or finite numbers whose products overflow: the older routes' bits, payloads
        ///     included, since the operands' order in an instruction decides which NaN survives.</summary>
        [TestMethod]
        public void NumbersThatAreNotFinite_ComeFromTheOlderRoutes()
        {
            if (!Avx.IsSupported)
                Assert.Inconclusive("The route needs 256-bit registers.");
            var random = new System.Random(7);
            foreach (string right in new[] { "C", "F" })
                foreach (int depth in new[] { 9, 40, 300 })
                    for (int kind = 0; kind < 6; kind++)
                    {
                        Poisoned<float>(depth, right, kind, random.Next());
                        Poisoned<double>(depth, right, kind, random.Next());
                    }
        }

        /// <summary>A single number of the result that overflows, at every place in turn: the check sees each of them. (A NaN in an operand
        ///     spoils a whole row or column, so it doesn't show a place that the check leaves out.)</summary>
        [TestMethod]
        public void OneNumberThatOverflows_IsFoundAtEveryPlace()
        {
            if (!Avx.IsSupported)
                Assert.Inconclusive("The route needs 256-bit registers.");
            // The square of the first is beyond float32, the square of the second beyond float64; times any other number they stay finite.
            Everywhere<float>(0x62800000u, 0);
            Everywhere<double>(0, 0x6070000000000000ul);
        }

        /// <summary>Numbers so large that the check's own sum overflows, though every result is finite: the product is computed twice and
        ///     right.</summary>
        [TestMethod]
        public unsafe void LargeFiniteNumbers_AreRight()
        {
            if (!Avx.IsSupported)
                Assert.Inconclusive("The route needs 256-bit registers.");
            const int n = 32;
            float[] a = new float[n * n], b = new float[n * n], c = new float[n * n];
            Array.Fill(a, 1e19f);
            for (int i = 0; i < n; i++)
                b[i * n + i] = 1e19f;
            fixed (float* x = a, y = b, z = c)
                SimdMatMul.MatMulFloat(x, n, 1, y, n, 1, z, n, n, n);
            c.Should().OnlyContain(v => v == 1e19f * 1e19f);
        }

        /// <summary>What users write: a stack times a transposed matrix. The route serves each matrix of the stack, and gives what the older
        ///     ones do.</summary>
        [TestMethod]
        public void Matmul_WithATransposedMatrix_UsesThePanels()
        {
            if (!Avx.IsSupported)
                Assert.Inconclusive("The route needs 256-bit registers.");
            np.random.seed(5);
            NDArray stack = np.random.rand(3, 32, 64).astype(np.float32), matrix = np.random.rand(64, 64).astype(np.float32);
            int before = SimdMatMul.PanelRuns;
            byte[] now = np.matmul(stack, matrix.T).tobytes();
            int runs = SimdMatMul.PanelRuns - before;
            SimdMatMul.PanelsDisabled = true;
            now.Should().Equal(np.matmul(stack, matrix.T).tobytes());
            runs.Should().Be(3);
            SimdMatMul.PanelRuns.Should().Be(before + 3);
        }

        /// <summary>Which float32 products take the panels: from a size on that depends on what the older routes have for them. They have
        ///     nothing but scalar code for a transposed right operand and for less than eight columns.</summary>
        /// <param name="rows">Rows of the result.</param>
        /// <param name="cols">Columns of the result.</param>
        /// <param name="depth">The summed length.</param>
        /// <param name="transposed">Whether the right operand is.</param>
        /// <param name="runs">1 when the panels compute it.</param>
        [TestMethod]
        [DataRow(1, 64, 64, false, 0)]
        [DataRow(64, 1, 64, false, 0)]
        [DataRow(8, 8, 8, false, 0)]
        [DataRow(16, 16, 16, false, 1)]
        [DataRow(20, 20, 20, false, 0)]
        [DataRow(33, 33, 33, false, 1)]
        [DataRow(64, 64, 2, false, 0)]
        [DataRow(4, 4, 4, true, 0)]
        [DataRow(8, 8, 8, true, 1)]
        [DataRow(64, 2, 64, false, 1)]
        public unsafe void Products_TakeThePanelsFromTheirSize(int rows, int cols, int depth, bool transposed, int runs)
        {
            if (!Avx.IsSupported)
                Assert.Inconclusive("The route needs 256-bit registers.");
            float[] a = new float[rows * depth], b = new float[depth * cols], c = new float[rows * cols];
            int before = SimdMatMul.PanelRuns;
            fixed (float* x = a, y = b, z = c)
                SimdMatMul.MatMulFloat(x, depth, 1, y, transposed ? 1 : cols, transposed ? depth : 1, z, rows, cols, depth);
            (SimdMatMul.PanelRuns - before).Should().Be(runs);
        }

        /// <summary>Compares a product at every register width with the older routes.</summary>
        /// <typeparam name="T">float or double.</typeparam>
        /// <param name="rows">Rows of the result.</param>
        /// <param name="cols">Columns of the result.</param>
        /// <param name="depth">The summed length.</param>
        /// <param name="left">The left operand's layout.</param>
        /// <param name="right">The right operand's layout.</param>
        /// <param name="seed">Of the numbers.</param>
        /// <param name="failures">Gets a line for each difference.</param>
        private static unsafe void Compare<T>(int rows, int cols, int depth, string left, string right, int seed, List<string> failures) where T : unmanaged
        {
            using var a = new Operand<T>(rows, depth, left, seed);
            using var b = new Operand<T>(depth, cols, right, seed + 1);
            T[] expected = Product(a, b, rows, cols, depth, -1, out _);
            foreach (int bits in Avx512F.IsSupported ? new[] { 0, 256, 512 } : new[] { 0, 256 })
            {
                T[] actual = Product(a, b, rows, cols, depth, bits, out int runs);
                string what = $"{typeof(T).Name} ({rows}, {depth}) {left} @ ({depth}, {cols}) {right}, {bits} bits";
                // At its own choice the route leaves small products to the others.
                if (bits != 0 && runs != 1)
                    failures.Add($"{what}: not computed over panels");
                if (!MemoryMarshal.AsBytes(actual.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(expected.AsSpan())))
                    failures.Add($"{what}: other bits, first at {MemoryMarshal.AsBytes(actual.AsSpan()).CommonPrefixLength(MemoryMarshal.AsBytes(expected.AsSpan())) / sizeof(T)}");
            }
        }

        /// <summary>Compares a product with numbers that are not finite, or overflow, with the older routes.</summary>
        /// <typeparam name="T">float or double.</typeparam>
        /// <param name="depth">The summed length.</param>
        /// <param name="right">The right operand's layout.</param>
        /// <param name="kind">0: a NaN with a payload on the left, 1: a negative one on the right, 2: both, 3: an infinity, 4: products that
        ///     overflow in the very last number of the result, 5: in one between the others.</param>
        /// <param name="seed">Of the numbers.</param>
        private static unsafe void Poisoned<T>(int depth, string right, int kind, int seed) where T : unmanaged
        {
            const int rows = 19, cols = 45;
            using var a = new Operand<T>(rows, depth, "C", seed);
            using var b = new Operand<T>(depth, cols, right, seed + 1);
            var random = new System.Random(seed);
            if (kind is 0 or 2)
                *a.At(random.Next(rows), random.Next(depth)) = Bits<T>(0x7fc00123u, 0x7ff8000000000123ul);
            if (kind is 1 or 2)
                *b.At(random.Next(depth), random.Next(cols)) = Bits<T>(0xffc00456u, 0xfff8000000000456ul);
            if (kind == 3)
                *a.At(random.Next(rows), random.Next(depth)) = Bits<T>(0x7f800000u, 0x7ff0000000000000ul);
            if (kind >= 4)
            {
                int row = kind == 4 ? rows - 1 : 3, col = kind == 4 ? cols - 1 : 12;
                *a.At(row, 1) = *b.At(1, col) = Bits<T>(0x7f000000u, 0x7fe0000000000000ul);
                *a.At(row, 2) = Bits<T>(0x7f000000u, 0x7fe0000000000000ul);
                *b.At(2, col) = Bits<T>(0xff000000u, 0xffe0000000000000ul);
            }

            T[] expected = Product(a, b, rows, cols, depth, -1, out _);
            foreach (int bits in Avx512F.IsSupported ? new[] { 256, 512 } : new[] { 256 })
            {
                T[] actual = Product(a, b, rows, cols, depth, bits, out int runs);
                runs.Should().Be(0, "a result with such a number is the older routes'");
                MemoryMarshal.AsBytes(actual.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(expected.AsSpan())).Should().BeTrue($"{typeof(T).Name}, depth {depth}, {right}, kind {kind}, {bits} bits");
            }
        }

        /// <summary>Lets each number of a result overflow alone, and expects the panels to give up on every one of these products.</summary>
        /// <typeparam name="T">float or double.</typeparam>
        /// <param name="single">For float: the bits of a number whose square overflows.</param>
        /// <param name="wide">The same for double.</param>
        private static unsafe void Everywhere<T>(uint single, ulong wide) where T : unmanaged
        {
            const int rows = 19, cols = 45, depth = 9;
            using var a = new Operand<T>(rows, depth, "C", 1);
            using var b = new Operand<T>(depth, cols, "C", 2);
            foreach (int bits in Avx512F.IsSupported ? new[] { 256, 512 } : new[] { 256 })
                for (int row = 0; row < rows; row++)
                    for (int col = 0; col < cols; col++)
                    {
                        (T x, T y) = (*a.At(row, 1), *b.At(1, col));
                        *a.At(row, 1) = *b.At(1, col) = Bits<T>(single, wide);
                        Product(a, b, rows, cols, depth, bits, out int runs);
                        (*a.At(row, 1), *b.At(1, col)) = (x, y);
                        if (runs != 0)
                            Assert.Fail($"{typeof(T).Name}, {bits} bits: the overflow at ({row}, {col}) was not seen");
                    }
        }

        /// <summary>A number from its bits.</summary>
        /// <typeparam name="T">float or double.</typeparam>
        /// <param name="single">The bits of a float.</param>
        /// <param name="wide">The bits of a double.</param>
        /// <returns>The number.</returns>
        private static T Bits<T>(uint single, ulong wide) where T : unmanaged
            => typeof(T) == typeof(float) ? (T)(object)BitConverter.UInt32BitsToSingle(single) : (T)(object)BitConverter.UInt64BitsToDouble(wide);

        /// <summary>Computes a product between two borders that must stay as they are.</summary>
        /// <typeparam name="T">float or double.</typeparam>
        /// <param name="a">The left operand.</param>
        /// <param name="b">The right operand.</param>
        /// <param name="rows">Rows of the result.</param>
        /// <param name="cols">Columns of the result.</param>
        /// <param name="depth">The summed length.</param>
        /// <param name="bits">The register width, 0 for the route's own choice, -1 for the older routes.</param>
        /// <param name="runs">How many products the panels computed.</param>
        /// <returns>The result.</returns>
        private static unsafe T[] Product<T>(Operand<T> a, Operand<T> b, int rows, int cols, int depth, int bits, out int runs) where T : unmanaged
        {
            const int border = 64;
            var memory = new T[rows * cols + 2 * border];
            MemoryMarshal.AsBytes(memory.AsSpan()).Fill(0xA5);
            SimdMatMul.PanelsDisabled = bits < 0;
            SimdMatMul.PanelBits = System.Math.Max(bits, 0);
            int before = SimdMatMul.PanelRuns;
            fixed (T* start = memory)
            {
                if (typeof(T) == typeof(float))
                    SimdMatMul.MatMulFloat((float*)a.At(0, 0), a.Row, a.Next, (float*)b.At(0, 0), b.Row, b.Next, (float*)(start + border), rows, cols, depth);
                else
                    SimdMatMul.MatMulDouble((double*)a.At(0, 0), a.Row, a.Next, (double*)b.At(0, 0), b.Row, b.Next, (double*)(start + border), rows, cols, depth);
            }

            runs = SimdMatMul.PanelRuns - before;
            var all = MemoryMarshal.AsBytes(memory.AsSpan());
            int edge = border * sizeof(T);
            (all[..edge].IndexOfAnyExcept((byte)0xA5) < 0 && all[^edge..].IndexOfAnyExcept((byte)0xA5) < 0).Should().BeTrue("nothing beside the result may change");
            return memory.AsSpan(border, rows * cols).ToArray();
        }

        /// <summary>
        ///     An operand in unmanaged memory whose other bytes are NaNs: a kernel that reads one of them into a sum gives a result that is
        ///     not finite, and so shows as a product that the panels did not compute.
        /// </summary>
        /// <typeparam name="T">float or double.</typeparam>
        private sealed unsafe class Operand<T> : IDisposable where T : unmanaged
        {
            /// <summary>The memory, and element (0, 0) in it.</summary>
            private readonly T* _memory, _first;

            /// <summary>Elements from one row to the next, and from one element of a row to the next.</summary>
            internal readonly long Row, Next;

            /// <summary>Lays the operand out and fills it with numbers of many sizes, so that another order of additions shows.</summary>
            /// <param name="rows">Its rows.</param>
            /// <param name="cols">Its columns.</param>
            /// <param name="layout">One of <see cref="Layouts"/>.</param>
            /// <param name="seed">Of the numbers.</param>
            internal Operand(int rows, int cols, string layout, int seed)
            {
                long page = 4096 / sizeof(T);
                (Row, Next) = layout switch
                {
                    "F" => (1L, (long)rows),
                    "stepped" => (2L * cols + 3, 2L),
                    "reversed" => (-(long)cols, -1L),
                    "one row" => (0L, 1L),
                    "one column" => (1L, 0L),
                    "colliding" => ((cols + page - 1) / page * page, 1L),
                    _ => (cols, 1L)
                };
                long low = System.Math.Min(0, (rows - 1) * Row) + System.Math.Min(0, (cols - 1) * Next), high = System.Math.Max(0, (rows - 1) * Row) + System.Math.Max(0, (cols - 1) * Next);
                long count = high - low + 1;
                _memory = (T*)NativeMemory.AlignedAlloc((nuint)(count * sizeof(T)), 64);
                new Span<byte>(_memory, checked((int)(count * sizeof(T)))).Fill(0xFF);
                _first = _memory - low;
                var random = new System.Random(seed);
                for (int r = 0; r < rows; r++)
                    for (int c = 0; c < cols; c++)
                    {
                        double number = (random.NextDouble() - 0.5) * System.Math.Pow(2, random.Next(-6, 7));
                        *At(r, c) = typeof(T) == typeof(float) ? (T)(object)(float)number : (T)(object)number;
                    }
            }

            /// <summary>The address of an element.</summary>
            /// <param name="row">Its row.</param>
            /// <param name="col">Its column.</param>
            /// <returns>The address.</returns>
            internal T* At(int row, int col) => _first + row * Row + col * Next;

            /// <summary>Frees the memory.</summary>
            public void Dispose() => NativeMemory.AlignedFree(_memory);
        }
    }
}
