using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Threading.Tasks;
using AwesomeAssertions.Execution;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Unmanaged.Pooling;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     <c>np.evaluate(tree, where: mask)</c>: the selected elements are written and no other, whatever the mask looks like, however
    ///     the arrays lie, and whichever of its ways the driver takes for a block (<see cref="NDIterRef.ForEachSelected"/>).
    /// </summary>
    /// <remarks>
    ///     What a scattered mask costs is held by <c>OpenBugs.NDExpr.Masks.cs</c>, and the pieces the ways are made of by
    ///     <see cref="Kernels.SelectedElementsTests"/>. The reference is a loop over bytes (<see cref="Written"/>), which no kernel of
    ///     NumSharp's is involved in, and in <see cref="TheElementsWritten_AreNumPys"/> what NumPy 2.5.4 leaves in <c>out=</c>.
    /// </remarks>
    [TestClass]
    public class NDEvaluateMaskTests
    {
        // ---------------------------------------------------------------------
        // Numbers and masks: the formulas of the NumPy script the checksums come from
        // ---------------------------------------------------------------------

        /// <summary>The elements of an array: whole numbers from 1 to 97, exact in every dtype.</summary>
        /// <param name="dtype">The dtype; bools are 0 and 1.</param>
        /// <param name="seed">Where they begin.</param>
        /// <param name="dims">The shape.</param>
        /// <returns>A row-major array.</returns>
        private static NDArray Numbers(NPTypeCode dtype, int seed, params long[] dims)
        {
            var v = new double[dims.Aggregate(1L, (a, b) => a * b)];
            for (long i = 0; i < v.Length; i++)
            {
                long n = (i * 7919 + seed * 131) % 1009 % 97 + 1;
                v[i] = dtype == NPTypeCode.Boolean ? n % 2 : n;
            }

            return np.array(v).astype(dtype).reshape(dims);
        }

        /// <summary>The kinds of masks, by which way each is best computed.</summary>
        private static readonly string[] Kinds = { "none", "all", "alternating", "scattered", "few", "runs" };

        /// <summary>A mask.</summary>
        /// <param name="kind">One of <see cref="Kinds"/>.</param>
        /// <param name="dims">Its shape.</param>
        /// <returns>A row-major array of bools.</returns>
        /// <exception cref="ArgumentException">There is no such kind.</exception>
        private static NDArray Mask(string kind, params long[] dims)
        {
            var m = new bool[dims.Aggregate(1L, (a, b) => a * b)];
            for (long i = 0; i < m.Length; i++)
                m[i] = kind switch
                {
                    "none" => false, "all" => true, "alternating" => i % 2 == 0, "scattered" => (i * i + 3 * i) % 7 < 3, "few" => i * 7919 % 1009 < 40, "runs" => i / 200 % 2 == 0,
                    _ => throw new ArgumentException(kind),
                };
            return np.array(m).reshape(dims);
        }

        /// <summary>The elements of an array in row-major order, as bytes.</summary>
        /// <param name="a">The array, in any layout.</param>
        /// <returns>The bytes.</returns>
        private static unsafe byte[] Bytes(NDArray a)
        {
            using var c = a.copy('C');
            var b = new byte[c.size * c.dtypesize];
            if (b.Length > 0)
                Marshal.Copy((IntPtr)((byte*)c.Address + c.Shape.offset * c.dtypesize), b, 0, b.Length);
            return b;
        }

        /// <summary>What a masked call has to leave: the values where the mask is true, and what was there elsewhere.</summary>
        /// <param name="before">What was there.</param>
        /// <param name="values">What the call computes, for every element.</param>
        /// <param name="mask">The mask; it broadcasts to the shape of <paramref name="before"/>.</param>
        /// <returns>The elements in row-major order, as text.</returns>
        private static string Written(NDArray before, NDArray values, NDArray mask)
        {
            byte[] result = Bytes(before), from = Bytes(np.broadcast_to(values, before.Shape)), chosen = Bytes(np.broadcast_to(mask, before.Shape));
            int size = before.dtypesize;
            for (int i = 0; i < chosen.Length; i++)
                if (chosen[i] != 0)
                    Array.Copy(from, i * size, result, i * size, size);
            return Convert.ToHexString(result);
        }

        /// <summary>The elements of an array in row-major order, as text.</summary>
        /// <param name="a">The array, in any layout.</param>
        /// <returns>The text.</returns>
        private static string Text(NDArray a) => Convert.ToHexString(Bytes(a));

        /// <summary>The kernel calls over blocks that an action makes on this thread.</summary>
        /// <param name="action">The action.</param>
        /// <returns>The calls.</returns>
        private static long RunsOf(Action action)
        {
            long before = NDIterRef.RunCalls;
            action();
            return NDIterRef.RunCalls - before;
        }

        // ---------------------------------------------------------------------
        // What is written
        // ---------------------------------------------------------------------

        /// <summary>
        ///     The bytes in <c>out=</c> are the ones NumPy leaves there, for 18 pairs of dtypes, six kinds of masks, and four ways the
        ///     arrays lie: one long row, rows of three under a mask per row, every second column of a wider array, and a column-major
        ///     array under a mask per column.
        /// </summary>
        /// <param name="from">The operands' dtype.</param>
        /// <param name="into">The dtype of <c>out=</c>; where it is another one, every way has a conversion to do as well.</param>
        /// <param name="numpy">The checksum of the 24 results' checksums, from NumPy 2.5.4.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for other bytes.</exception>
        [NDScoped]
        [TestMethod]
        [DataRow(NPTypeCode.Boolean, NPTypeCode.Boolean, "9f1db85302bf82a16177e0d457d62500")]
        [DataRow(NPTypeCode.Byte, NPTypeCode.Byte, "8df01c062adcaedc12c99a257a44ea41")]
        [DataRow(NPTypeCode.Int16, NPTypeCode.Int16, "52544e714bc5f09b416bd2599f5a54bb")]
        [DataRow(NPTypeCode.Half, NPTypeCode.Half, "ed0537a67dea9882ab29d3a6fdcf4acd")]
        [DataRow(NPTypeCode.Int32, NPTypeCode.Int32, "8762ce4d8e7951c26f86cff44ef48f64")]
        [DataRow(NPTypeCode.Single, NPTypeCode.Single, "d55445229878065eb6ba907f4686bb33")]
        [DataRow(NPTypeCode.Int64, NPTypeCode.Int64, "1807c2d67da4a9a3976f7bd1a6dd9821")]
        [DataRow(NPTypeCode.Double, NPTypeCode.Double, "c1b37a63bc2736e88a790d76067e652f")]
        [DataRow(NPTypeCode.Complex, NPTypeCode.Complex, "d88b705539782cfc4cd52fc243aafd3b")]
        [DataRow(NPTypeCode.Double, NPTypeCode.Single, "d55445229878065eb6ba907f4686bb33")]
        [DataRow(NPTypeCode.Double, NPTypeCode.Int32, "8762ce4d8e7951c26f86cff44ef48f64")]
        [DataRow(NPTypeCode.Int32, NPTypeCode.Double, "c1b37a63bc2736e88a790d76067e652f")]
        [DataRow(NPTypeCode.Byte, NPTypeCode.Int16, "050602c7812b69a0c1f05fe02b9a722e")]
        [DataRow(NPTypeCode.Single, NPTypeCode.Half, "4667f9781a0c32630ea25903481656da")]
        [DataRow(NPTypeCode.Int64, NPTypeCode.Boolean, "ede5e32e299de5abeb47b592d02f909a")]
        [DataRow(NPTypeCode.Double, NPTypeCode.Complex, "d88b705539782cfc4cd52fc243aafd3b")]
        [DataRow(NPTypeCode.Complex, NPTypeCode.Double, "c1b37a63bc2736e88a790d76067e652f")]
        [DataRow(NPTypeCode.Double, NPTypeCode.Byte, "8df01c062adcaedc12c99a257a44ea41")]
        public void TheElementsWritten_AreNumPys(NPTypeCode from, NPTypeCode into, string numpy)
        {
            var parts = new List<string>();
            NDExpr X = NDExpr.Input(0), Y = NDExpr.Input(1);
            void Call(NDArray x, NDArray y, NDArray owner, NDArray part, NDArray mask)
            {
                np.evaluate(X * Y + X, new[] { x, y }, @out: part, where: mask, casting: "unsafe").Should().BeSameAs(part);
                parts.Add(Sha(owner));
            }

            foreach (string kind in Kinds)
            {
                NDArray o = Numbers(into, 3, 5000);
                Call(Numbers(from, 1, 5000), Numbers(from, 2, 5000), o, o, Mask(kind, 5000));
                NDArray x = Numbers(from, 4, 900, 3), y = Numbers(from, 5, 3);
                o = Numbers(into, 6, 900, 3);
                Call(x, y, o, o, Mask(kind, 900, 1));
                o = Numbers(into, 7, 900, 7);
                Call(x, y, o, o[":, 1::2"], Mask(kind, 900, 3));
                o = Numbers(into, 10, 50, 90).copy('F');
                Call(Numbers(from, 8, 50, 90), Numbers(from, 9, 50, 1), o, o, Mask(kind, 90));
            }

            Convert.ToHexString(SHA256.HashData(System.Text.Encoding.ASCII.GetBytes(string.Concat(parts)))).ToLowerInvariant()[..32].Should().Be(numpy);
        }

        /// <summary>The checksum of an array's elements in row-major order.</summary>
        /// <param name="a">The array.</param>
        /// <returns>The first 16 digits of its SHA-256.</returns>
        private static string Sha(NDArray a) => Convert.ToHexString(SHA256.HashData(Bytes(a))).ToLowerInvariant()[..16];

        /// <summary>
        ///     <c>out=</c> may be an operand, the same elements or the ones beside them, and it may be the mask: NumPy's bytes, every
        ///     value and every choice made by what the arrays held before.
        /// </summary>
        /// <param name="kind">The kind of mask.</param>
        /// <param name="itself">NumPy's checksum when <c>out=</c> is the first operand.</param>
        /// <param name="beside">When it is the operand moved by one element.</param>
        /// <param name="mask">When it is the mask.</param>
        /// <param name="besideTheMask">When it is the mask moved by one element.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for other bytes.</exception>
        [NDScoped]
        [TestMethod]
        [DataRow("alternating", "5f54dc23d817a1bc", "97358c958a62a3c8", "1fa89260218b1a50", "970de86f4fe1e0a6")]
        [DataRow("scattered", "a84c0f9c158e9275", "0481cc5c82a268c2", "f5e1fbc70fdb6ff1", "bc1a52047871c379")]
        [DataRow("runs", "da96ef396d7b9083", "3cb2f2612566074c", "af0cb898f47afcca", "869f629c2f56f5a2")]
        public void AResultThatIsAnOperandOrTheMask_IsNumPys(string kind, string itself, string beside, string mask, string besideTheMask)
        {
            using var scope = new AssertionScope();
            NDArray x = Numbers(NPTypeCode.Double, 1, 5000), y = Numbers(NPTypeCode.Double, 2, 5000);
            np.evaluate((NDExpr)x * y + x, @out: x, where: Mask(kind, 5000));
            Sha(x).Should().Be(itself, "out= is an operand");

            NDArray s = Numbers(NPTypeCode.Int32, 1, 5001);
            np.evaluate((NDExpr)s["1:"] * 3 + s[":-1"], @out: s["1:"], where: Mask(kind, 5000));
            Sha(s).Should().Be(beside, "out= is an operand, one element on");

            NDArray m = Mask(kind, 5000), b = Numbers(NPTypeCode.Boolean, 2, 5000);
            np.evaluate(((NDExpr)m | b) ^ b, @out: m, where: m);
            Sha(m).Should().Be(mask, "out= is the mask");

            NDArray n = Mask(kind, 5001);
            np.evaluate(((NDExpr)n["1:"] & b) ^ b, @out: n["1:"], where: n[":-1"]);
            Sha(n).Should().Be(besideTheMask, "out= is the mask, one element on");
        }

        /// <summary>The dtypes.</summary>
        private static readonly NPTypeCode[] Dtypes =
        {
            NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.SByte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64,
            NPTypeCode.Char, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex,
        };

        /// <summary>The rows of the tests that go through every dtype.</summary>
        public static IEnumerable<object[]> EveryDtype => Dtypes.Select(t => new object[] { t });

        /// <summary>The ways an array of a shape can be a part of a larger one.</summary>
        /// <param name="rows">The rows.</param>
        /// <param name="width">The elements of a row.</param>
        /// <returns>Each way's name, the shape of the larger array, and how the part is taken from it.</returns>
        private static (string How, long[] Owner, Func<NDArray, NDArray> Part)[] EveryWay(long rows, long width) => new (string, long[], Func<NDArray, NDArray>)[]
        {
            ("the whole", new[] { rows, width }, a => a), ("the transpose", new[] { width, rows }, a => a.T), ("cut from wider rows", new[] { rows, width + 3 }, a => a[$":, 2:{width + 2}"]),
            ("every second element", new[] { rows, 2 * width }, a => a[":, 1::2"]), ("from last to first", new[] { rows, width }, a => a["::-1, ::-1"]),
            ("every third row", new[] { 3 * rows, width }, a => a["::3"]),
        };

        /// <summary>
        ///     Every way <c>out=</c> can lie, under every way the mask can lie, in rows of 3 to 700 elements: the selected elements have
        ///     their values, and neither the others nor the rest of the array they are a part of has changed. A mask in columns of 300
        ///     is fetched transposed, a few rows at a time, as an operand is.
        /// </summary>
        /// <param name="dtype">The dtype of the operands and the result.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong or a touched element.</exception>
        [NDScoped]
        [TestMethod]
        [DynamicData(nameof(EveryDtype))]
        public void EveryLayout_OfTheResultAndOfTheMask(NPTypeCode dtype)
        {
            using var scope = new AssertionScope();
            foreach (var (rows, width) in new (long, long)[] { (1, 90), (200, 3), (24, 64), (3, 700), (40, 300) })
            {
                NDArray x = Numbers(dtype, 1, rows, width), y = Numbers(dtype, 2, width), values = np.add(np.multiply(x, y), x);
                foreach (var (how, shape, part) in EveryWay(rows, width))
                    foreach (var (name, mask) in EveryMask(rows, width))
                    {
                        NDArray owner = Numbers(dtype, 60, shape), before = owner.copy(), into = part(owner);
                        string expected = Written(into, values, mask);
                        np.evaluate((NDExpr)x * y + x, @out: into, where: mask);
                        Text(into).Should().Be(expected, "{0}, {1} x {2}, into {3}, {4}", dtype, rows, width, how, name);
                        // With the part put into the copy, the rest must be the copy's.
                        np.copyto(part(before), into);
                        Text(owner).Should().Be(Text(before), "the rest of the array: {0}, {1} x {2}, into {3}, {4}", dtype, rows, width, how, name);
                    }
            }
        }

        /// <summary>Masks for a shape: per element, in every layout and several kinds, per row, per column, and one for all.</summary>
        /// <param name="rows">The rows.</param>
        /// <param name="width">The elements of a row.</param>
        /// <returns>Each one's name and the array.</returns>
        private static IEnumerable<(string Name, NDArray Mask)> EveryMask(long rows, long width)
        {
            foreach (string kind in Kinds)
                yield return ($"{kind} of the elements", Mask(kind, rows, width));
            foreach (var (how, shape, part) in EveryWay(rows, width).Skip(1))
                yield return ($"scattered ones, {how}", part(Mask("scattered", shape)));
            yield return ("alternating rows", Mask("alternating", rows, 1));
            yield return ("scattered columns", Mask("scattered", width));
            yield return ("one true", Mask("all", 1, 1));
            yield return ("one false", Mask("none"));
        }

        /// <summary>
        ///     Every pair of a computed dtype and a dtype of <c>out=</c>: what is stored is what converting the whole result gives,
        ///     and an element that is not selected keeps its bits.
        /// </summary>
        /// <param name="from">The operands' dtype.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong or a touched element.</exception>
        [NDScoped]
        [TestMethod]
        [DynamicData(nameof(EveryDtype))]
        public void EveryConversion(NPTypeCode from)
        {
            using var scope = new AssertionScope();
            NDArray x = Numbers(from, 1, 60, 40), y = Numbers(from, 2, 40), values = np.add(np.multiply(x, y), x);
            foreach (NPTypeCode into in Dtypes)
            {
                NDArray converted = values.astype(into);
                foreach (var (how, shape, part) in EveryWay(60, 40).Take(4))
                    foreach (string kind in Kinds)
                    {
                        NDArray target = part(Numbers(into, 60, shape)), mask = Mask(kind, 60, 40);
                        string expected = Written(target, converted, mask);
                        np.evaluate((NDExpr)x * y + x, @out: target, where: mask, casting: "unsafe");
                        Text(target).Should().Be(expected, "{0} into {1}, {2}, {3}", from, into, how, kind);
                    }
            }
        }

        /// <summary>
        ///     One element of a block is left out, or one alone is selected, wherever it stands: the block is not taken for one that is
        ///     selected as a whole, or not at all.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong or a touched element.</exception>
        [NDScoped]
        [TestMethod]
        public void OneElementAgainstTheRest()
        {
            using var scope = new AssertionScope();
            const long n = 2100;   // two blocks of doubles and the beginning of a third
            foreach (NPTypeCode dtype in new[] { NPTypeCode.Byte, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Complex })
            {
                NDArray x = Numbers(dtype, 1, n), y = Numbers(dtype, 2, n), values = np.add(np.multiply(x, y), x);
                foreach (bool others in new[] { true, false })
                    foreach (long one in new long[] { 0, 1, 31, 32, 63, 511, 512, 1023, 1024, 1050, 2047, 2048, 2099 })
                    {
                        NDArray mask = np.full(new Shape(n), others), into = Numbers(dtype, 3, n);
                        mask.SetAtIndex(!others, one);
                        string expected = Written(into, values, mask);
                        np.evaluate((NDExpr)x * y + x, @out: into, where: mask);
                        Text(into).Should().Be(expected, "{0}, element {1} {2}", dtype, one, others ? "left out" : "alone");
                    }
            }
        }

        /// <summary>
        ///     A mask's byte is true unless it is 0: a bool array over somebody's bytes selects by the bytes it has, as in NumPy, for
        ///     every way of computing and of storing.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong element.</exception>
        [NDScoped]
        [TestMethod]
        public void AnyByteButZero_IsTrue()
        {
            using var scope = new AssertionScope();
            foreach (NPTypeCode dtype in new[] { NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Complex })
                foreach (string kind in Kinds)
                {
                    byte[] bytes = Bytes(Mask(kind, 3000));
                    for (int i = 0; i < bytes.Length; i++)
                        bytes[i] = bytes[i] == 0 ? (byte)0 : (byte)(1 << i % 8);
                    NDArray mask = np.frombuffer(bytes, np.bool_), x = Numbers(dtype, 1, 3000), y = Numbers(dtype, 2, 3000), into = Numbers(dtype, 3, 3000);
                    string expected = Written(into, np.add(np.multiply(x, y), x), mask);
                    np.evaluate((NDExpr)x * y + x, @out: into, where: mask);
                    Text(into).Should().Be(expected, "{0}, {1}", dtype, kind);
                }
        }

        /// <summary>
        ///     Without <c>out=</c> the result is a new array with the values of the selected elements; what it holds elsewhere is
        ///     unspecified, as in NumPy. The mask takes part in the shape.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong element, shape or dtype.</exception>
        [NDScoped]
        [TestMethod]
        public void WithoutOut_TheSelectedElementsAreComputed()
        {
            using var scope = new AssertionScope();
            NDArray x = Numbers(NPTypeCode.Single, 1, 500), values = np.add(np.multiply(x, x), x);
            foreach (string kind in Kinds)
                foreach (NDArray mask in new[] { Mask(kind, 500), Mask(kind, 40, 500), Mask(kind, 40, 1) })
                    foreach (NPTypeCode into in new[] { NPTypeCode.Single, NPTypeCode.Double })
                    {
                        NDArray result = np.evaluate((NDExpr)x * x + x, dtype: DType.From(into), where: mask);
                        result.typecode.Should().Be(into);
                        result.Shape.Should().Be(np.broadcast_shapes(new Shape(500), mask.Shape));
                        // The elements that are not selected are taken from the result itself: they are whatever they are.
                        Text(result).Should().Be(Written(result, values.astype(into), mask), "{0}, a mask of {1}", kind, mask.Shape);
                    }
        }

        /// <summary>
        ///     Arrays of a few hundred thousand elements, in and across cache lines, with masks that change their character along the
        ///     way: every block takes its own way, and the ways fit together.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong element.</exception>
        [NDScoped]
        [TestMethod]
        public void AMaskThatChangesItsCharacter()
        {
            using var scope = new AssertionScope();
            foreach (NPTypeCode dtype in new[] { NPTypeCode.Byte, NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Complex })
            {
                const long n = 200_003;
                NDArray mask = np.concatenate(new[] { Mask("scattered", 50_000), Mask("none", 40_000), Mask("runs", 60_000), Mask("all", 30_001), Mask("few", 20_002) });
                NDArray x = Numbers(dtype, 1, n + 1)["1:"], y = Numbers(dtype, 2, n), into = Numbers(dtype, 3, n + 2)["2:"];
                string expected = Written(into, np.add(np.multiply(x, y), x), mask);
                np.evaluate((NDExpr)x * y + x, @out: into, where: mask);
                (Text(into) == expected).Should().BeTrue("{0}", dtype);
            }
        }

        // ---------------------------------------------------------------------
        // What is computed
        // ---------------------------------------------------------------------

        /// <summary>
        ///     How often the kernel is entered, by what the mask looks like: a call per block for a scattered mask, whether the block
        ///     is computed whole or packed, a call per run for long runs, and none where nothing is selected.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another number of calls.</exception>
        /// <remarks>16,384 doubles are 16 blocks. A delegate must not see an element that is not selected, so its blocks are
        ///     packed.</remarks>
        [NDScoped]
        [TestMethod]
        public void TheKernelIsEntered_AsTheMaskNeedsIt()
        {
            using var scope = new AssertionScope();
            const long n = 16_384;
            NDArray x = Numbers(NPTypeCode.Double, 1, n), into = np.zeros(new Shape(n), np.float64);
            Func<double, double> half = v => v / 2;
            foreach (var (how, tree) in new (string, NDExpr)[] { ("numbers", (NDExpr)x * x + x), ("a delegate", NDExpr.Call(half, (NDExpr)x * x)) })
            {
                // One element in 25 is not worth taking the others apart for: each of the 650 is a call, unless all may be computed. Without
                // AVX2 the elements are taken out one after another, which costs next to nothing for so few.
                int fewCalls = how == "numbers" || !System.Runtime.Intrinsics.X86.Avx2.IsSupported ? 16 : 650;
                foreach (var (kind, calls) in new[] { ("none", 0), ("all", 16), ("alternating", 16), ("scattered", 16), ("few", fewCalls) })
                    RunsOf(() => np.evaluate(tree, @out: into, where: Mask(kind, n))).Should().Be(calls, "{0}, {1}", how, kind);
                // 41 runs of 200 elements, and the ends of the blocks cut some of them in two.
                RunsOf(() => np.evaluate(tree, @out: into, where: Mask("runs", n))).Should().BeInRange(41, 41 + 15, "{0}, runs of 200", how);
                RunsOf(() => np.evaluate(tree, @out: into, where: np.array(true))).Should().Be(16, "{0}, one bool for all", how);
                RunsOf(() => np.evaluate(tree, @out: into, where: np.array(false))).Should().Be(0, "{0}, one bool for all", how);
                NDArray narrow = np.zeros(new Shape(n), np.float32);
                foreach (var (kind, calls) in new[] { ("none", 0), ("all", 16), ("alternating", 16), ("scattered", 16) })
                    RunsOf(() => np.evaluate(tree, @out: narrow, where: Mask(kind, n))).Should().Be(calls, "{0}, {1}, into float32", how, kind);
            }

            // What is computed is larger than what is read and what is stored: a block is 8 KB of doubles all the same.
            NDArray bytes = Numbers(NPTypeCode.Byte, 1, n), floats = np.zeros(new Shape(n), np.float32);
            RunsOf(() => np.evaluate((NDExpr)bytes * 0.5, @out: floats, where: Mask("scattered", n))).Should().Be(16, "bytes through float64 into float32");
        }

        /// <summary>
        ///     A delegate is called for the selected elements only, once each and in the order of the iteration, however scattered they
        ///     are and wherever the operands lie.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for another sequence of calls.</exception>
        [NDScoped]
        [TestMethod]
        public void ADelegate_SeesTheSelectedElementsOnly()
        {
            using var scope = new AssertionScope();
            var seen = new List<double>();
            Func<double, double> note = v => { seen.Add(v); return -v; };
            foreach (var (rows, width) in new (long, long)[] { (1, 20), (1, 5000), (700, 3), (5, 900) })
                foreach (string kind in Kinds)
                    foreach (var (how, shape, part) in EveryWay(rows, width).Take(5))
                        foreach (bool columnMajor in new[] { false, true })
                        {
                            // Every element another number, so that the sequence says which were seen. The order is that of out='s memory:
                            // in a column-major one the row that is added is one value for a while, and then the next.
                            NDArray x = part(np.arange((double)shape[0] * shape[1]).reshape(shape)), row = np.arange((double)width) / 1024, mask = Mask(kind, rows, width);
                            NDArray into = np.zeros(new Shape(rows, width), np.float64).copy(columnMajor ? 'F' : 'C'), sums = np.add(x, row);
                            seen.Clear();
                            np.evaluate(NDExpr.Call(note, (NDExpr)x + row), @out: into, where: mask);
                            bool[] chosen = (columnMajor ? mask.T : mask).ToArray<bool>();
                            seen.Should().Equal((columnMajor ? sums.T : sums).ToArray<double>().Where((_, i) => chosen[i]), "{0} x {1}, {2}, {3}", rows, width, kind, how);
                            Text(into).Should().Be(Written(np.zeros_like(into), np.negative(sums), mask), "{0} x {1}, {2}, {3}", rows, width, kind, how);
                        }
        }

        /// <summary>
        ///     A delegate's value below the masked operation is there once, for every element, however many of the operands read it: NumPy's
        ///     <c>v = f(x)</c> is an array before <c>np.add(v * 2, v * 3, where=m)</c>. Each operand called the delegate again.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when it is called again, or the operands see different
        ///     values.</exception>
        [NDScoped]
        [TestMethod]
        public void ADelegateBelowTheMask_IsCalledOnce()
        {
            using var scope = new AssertionScope();
            NDArray x = np.arange(600.0).reshape(20, 30), mask = Mask("scattered", 20, 30);
            int calls = 0;
            Func<double, double> next = v => v + ++calls;   // every call gives another value
            foreach (var (what, tree, run) in new (string, Func<NDExpr, NDExpr>, Func<NDArray, NDArray>)[]
                     {
                         ("v * 2 + v * 3", v => v * 2 + v * 3, v => np.add(np.multiply(v, 2), np.multiply(v, 3))), ("v + v", v => v + v, v => np.add(v, v)),
                         ("v * 2 + x", v => v * 2 + x, v => np.add(np.multiply(v, 2), x)), ("v * 2 * 3 + v", v => v * 2 * 3 + v, v => np.add(np.multiply(np.multiply(v, 2), 3), v)),
                         ("(v + 1) * 2 - (v + 1) / 3", v => (v + 1) is var w ? w * 2 - w / 3 : null, v => np.subtract(np.multiply(np.add(v, 1), 2), np.divide(np.add(v, 1), 3))),
                         ("where(m, v, -v)", v => NDExpr.Where(mask, v, -v), v => np.where(mask, v, np.negative(v))),
                     })
            {
                calls = 0;
                NDArray value = np.evaluate(NDExpr.Call(next, x)), into = np.zeros(new Shape(20, 30));
                calls = 0;
                np.evaluate(tree(NDExpr.Call(next, x)), @out: into, where: mask);
                calls.Should().Be(600, "{0}", what);
                Text(into).Should().Be(Written(np.zeros_like(into), run(value), mask), "{0}", what);
            }
        }

        /// <summary>
        ///     The last operation, whose mask it is, raises when a value that makes it raise is selected, and not otherwise: an
        ///     integer to a negative power, a product too large for a decimal. An operation before it computes every element, as NumPy's
        ///     statement does (<c>np.add(np.power(a, b), 1, where=m)</c>), and raises whatever is selected. A conversion into
        ///     <c>out=</c> never does: what is no decimal is 0, as <c>astype</c> has it.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an element raises that is not selected, or
        ///     one does not that has to.</exception>
        /// <remarks>One element in two, seven, 33 and 500 is left out: were nothing known about the operation, the cheapest way for
        ///     some of these masks would be to compute them all.</remarks>
        [NDScoped]
        [TestMethod]
        public void AValueThatRaises_RaisesWhereItIsSelected()
        {
            const long n = 4000;
            using var scope = new AssertionScope();
            NDArray numbers = (np.arange(n) % 9).astype(np.int32);
            foreach (int every in new[] { 2, 7, 33, 500 })
            {
                NDArray some = np.array(Enumerable.Range(0, (int)n).Select(i => i % every != 1).ToArray()), more = some.copy();
                more.SetAtIndex(true, 2 * every + 1);   // one of those that are left out

                NDArray powers = np.where(some, np.array(3), np.array(-2)).astype(np.int32), integers = np.zeros(new Shape(n), np.int32);
                np.evaluate(NDExpr.Power(numbers, powers), @out: integers, where: some);
                Text(integers).Should().Be(Written(np.zeros(new Shape(n), np.int32), np.power(numbers, 3).astype(np.int32), some), "powers, 1 in {0} left out", every);
                foreach (var (what, tree, mask) in new (string, NDExpr, NDArray)[] { ("selected", NDExpr.Power(numbers, powers), more), ("before the last operation", NDExpr.Power(numbers, powers) + 1, some) })
                    new Action(() => np.evaluate(tree, @out: integers, where: mask)).Should().Throw<ValueError>("a negative exponent {0}, 1 in {1} left out", what, every)
                        .WithMessage("Integers to negative integer powers are not allowed.");

                NDArray large = np.where(some, np.array(7m), np.array(1e20m)), decimals = np.zeros(new Shape(n), np.dtype(typeof(decimal)));
                np.evaluate((NDExpr)large * large, @out: decimals, where: some);
                Text(decimals).Should().Be(Written(np.zeros_like(decimals), np.full(new Shape(n), 49m), some), "decimals, 1 in {0} left out", every);
                foreach (var (what, tree, mask) in new (string, NDExpr, NDArray)[] { ("selected", (NDExpr)large * large, more), ("before the last operation", (NDExpr)large * large + 1m, some) })
                    new Action(() => np.evaluate(tree, @out: decimals, where: mask)).Should().Throw<OverflowException>("a product {0}, 1 in {1} left out", what, every);

                NDArray doubles = np.where(some, np.array(2.5), np.array(double.NaN));
                foreach (NDArray mask in new[] { some, more, Mask("all", n) })
                {
                    NDArray target = np.full(new Shape(n), 9m);
                    np.evaluate((NDExpr)doubles * 1e30, @out: target, where: mask, casting: "unsafe");
                    Text(target).Should().Be(Written(np.full(new Shape(n), 9m), np.multiply(doubles, 1e30).astype(NPTypeCode.Decimal), mask), "NaN and 2.5e30 are no decimals");
                }
            }
        }

        // ---------------------------------------------------------------------
        // What is not written
        // ---------------------------------------------------------------------

        /// <summary>
        ///     An element that is not selected is not written, not even with the value it has: half of <c>out=</c> is on a page that
        ///     cannot be written, and the mask selects nothing there.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception for a wrong element. A write to the page ends the
        ///     test host.</exception>
        /// <exception cref="AssertInconclusiveException">The host is not Windows.</exception>
        /// <remarks>The boundary of the pages falls within one block, and within its vectors.</remarks>
        [NDScoped]
        [TestMethod]
        public unsafe void AnElementThatIsNotSelected_IsNotWritten()
        {
            if (!FencedMemory.IsSupported)
                Assert.Inconclusive("needs Windows' VirtualAlloc");
            foreach (NPTypeCode dtype in Dtypes)
                foreach (NPTypeCode from in new[] { dtype, dtype == NPTypeCode.Double ? NPTypeCode.Single : NPTypeCode.Double })
                    foreach (string kind in Kinds)
                        for (int beyond = 1; beyond <= 9; beyond += 2)
                        {
                            // The last elements of the array, `beyond` and more of them, are the ones on the second page.
                            using var memory = new FencedMemory(2);
                            int size = DType.From(dtype).itemsize, first = FencedMemory.PageBytes / size, n = first + 40;
                            byte* at = memory.Start + (long)beyond * size % FencedMemory.PageBytes;
                            NDArray into = np.frombuffer((IntPtr)at, (long)n * size, DType.From(dtype));
                            NDArray before = Numbers(dtype, 3, n), mask = Mask(kind, n), x = Numbers(from, 1, n), y = Numbers(from, 2, n);
                            np.copyto(into, before);
                            mask[$"{first - beyond}:"] = false;
                            memory.MakeReadOnly(1, 1);
                            np.evaluate((NDExpr)x * y + x, @out: into, where: mask, casting: "unsafe");
                            Text(into).Should().Be(Written(before, np.add(np.multiply(x, y), x).astype(dtype), mask), "{0} from {1}, {2}, {3}", dtype, from, kind, beyond);
                        }
        }

        /// <summary>
        ///     Threads fill one array together, each through a mask of its own that excludes the others', beside each other in the same
        ///     vectors: no value is lost.
        /// </summary>
        /// <param name="dtype">The dtype.</param>
        /// <param name="computed">The dtype of the operands.</param>
        /// <exception cref="Exception">The assertion framework's failure exception for an element that one thread computed and another
        ///     one put back.</exception>
        [TestMethod]
        [DataRow(NPTypeCode.Byte, NPTypeCode.Byte)]
        [DataRow(NPTypeCode.Int16, NPTypeCode.Int16)]
        [DataRow(NPTypeCode.Single, NPTypeCode.Single)]
        [DataRow(NPTypeCode.Double, NPTypeCode.Double)]
        [DataRow(NPTypeCode.Single, NPTypeCode.Double)]
        [DataRow(NPTypeCode.Complex, NPTypeCode.Complex)]
        public void ThreadsWithMasksThatExcludeEachOther_LoseNothing(NPTypeCode dtype, NPTypeCode computed)
        {
            const int threads = 4, n = 3000;
            using var x = Numbers(computed, 1, n);
            using var y = Numbers(computed, 2, n);
            using var product = np.multiply(x, y);
            using var sum = np.add(product, x);
            using var values = sum.astype(dtype);
            using var into = np.zeros(new Shape(n), DType.From(dtype));
            var masks = Enumerable.Range(0, threads).Select(t => np.array(Enumerable.Range(0, n).Select(i => i * 7919 % 1009 % threads == t).ToArray())).ToArray();
            string expected = Text(values);
            NDExpr X = NDExpr.Input(0), Y = NDExpr.Input(1), tree = X * Y + X;
            for (int round = 0; round < 300; round++)
            {
                into.fill(0);
                Parallel.For(0, threads, new ParallelOptions { MaxDegreeOfParallelism = threads }, t => np.evaluate(tree, new[] { x, y }, @out: into, where: masks[t], casting: "unsafe"));
                if (Text(into) != expected)
                    Assert.Fail($"round {round}: a value is lost");
            }

            foreach (var mask in masks)
                mask.Dispose();
        }

        // ---------------------------------------------------------------------
        // Failures, and the memory
        // ---------------------------------------------------------------------

        /// <summary>
        ///     When the kernel throws, a result that shares memory with an operand is left as it was: it was being computed into a copy,
        ///     which is dropped.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when the copy is written back.</exception>
        /// <exception cref="InvalidOperationException">What the delegate throws; the test catches it.</exception>
        [NDScoped]
        [TestMethod]
        public void AFailure_LeavesAnOverlappingResultAsItWas()
        {
            NDArray owner = np.arange(3000.0), before = owner.copy();
            Func<double, double> refuse = v => v > 2990 ? throw new InvalidOperationException("the last ones") : -v;
            foreach (string kind in new[] { "all", "alternating", "runs" })
            {
                NDArray mask = Mask(kind, 2999);
                mask.SetAtIndex(true, 2995);
                var act = () => np.evaluate(NDExpr.Call(refuse, (NDExpr)owner[":-1"] * 1.0), @out: owner["1:"], where: mask);
                act.Should().Throw<InvalidOperationException>().WithMessage("the last ones");
                Text(owner).Should().Be(Text(before), "{0}: the elements computed before the failure were a copy's", kind);
            }
        }

        /// <summary>The blocks that come from the pool go back to it, whether the kernel returns or throws.</summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a call keeps one.</exception>
        /// <exception cref="InvalidOperationException">What the delegate throws; the test catches it.</exception>
        /// <remarks>The pool's counters are the process's, so the test runs alone; arrays that other tests left to the finalizer can
        ///     only make the number of held buffers smaller.</remarks>
        [NDScoped]
        [TestMethod, DoNotParallelize]
        public void ABlockFromThePool_GoesBack()
        {
            var parts = Enumerable.Range(0, 6).Select(i => Numbers(NPTypeCode.Double, i, 2000, 5)[":, 1:4"]).ToArray();
            NDExpr sum = parts.Skip(1).Aggregate((NDExpr)parts[0], (all, part) => all + part);
            Func<double, double> refuse = _ => throw new InvalidOperationException("no");
            NDExpr refused = NDExpr.Call(refuse, sum);
            NDArray result = np.zeros(new Shape(2000, 3), np.float64), mask = Mask("scattered", 2000, 3);
            long Held() => SizeBucketedBufferPool.Hits + SizeBucketedBufferPool.Misses + SizeBucketedBufferPool.ZeroedAllocs - SizeBucketedBufferPool.Returns - SizeBucketedBufferPool.ReturnsFreed;

            foreach (var (what, call) in new (string, Action)[]
                     {
                         ("returns", () => np.evaluate(sum, @out: result, where: mask)),
                         ("throws", () => ((Action)(() => np.evaluate(refused, @out: result, where: mask))).Should().Throw<InvalidOperationException>()),
                     })
            {
                call();
                long before = Held();
                for (int i = 0; i < 100; i++)
                    call();
                (Held() - before).Should().BeLessThan(50, "100 calls of a kernel that {0} hold nothing", what);
            }

            NDArray expected = np.zeros(new Shape(2000, 3), np.float64), whole = np.evaluate(sum);
            np.evaluate(sum, @out: result, where: mask);
            Text(result).Should().Be(Written(expected, whole, mask), "after a hundred that failed");
        }
    }
}
