using System;
using System.Collections.Generic;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    [TestClass]
    public class BroadcastUnaryOracleTests
    {
        // Repeat the NumPy unary corpus's input and golden bytes independently. The original
        // 1-D cases have infinities, NaNs and signed zeros, but never reach the broadcast route.
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void BroadcastUnary_NumPy()
        {
            if (!OperatingSystem.IsWindows())
                Assert.Inconclusive("The transcendental results in unary.jsonl are pinned to Windows libm.");

            using var corpus = FuzzCorpus.Open("unary.jsonl");
            var seen = new HashSet<(string, string)>();
            foreach (var c in corpus)
            {
                if (c.Layout != "c_contiguous_1d") continue;
                var operand = c.Operands[0];
                bool eligible = c.Op switch
                {
                    "abs" => operand.Dtype == "complex128",
                    "sqrt" => operand.Dtype == "float16",
                    "exp" or "sin" or "cos" or "log" => operand.Dtype is "float16" or "float32" or "float64",
                    _ => false
                };
                if (!eligible) continue;
                seen.Add((c.Op, operand.Dtype));

                using var source = np.frombuffer(FuzzCorpus.FromHex(operand.Buffer), FuzzCorpus.DtypeToTC(operand.Dtype));
                var expected = FuzzCorpus.FromHex(c.Expected.Buffer);
                int width = checked((int)source.size);
                int size = expected.Length / width;
                foreach (int count in new[] { 63, 64, 65 })
                {
                    using var rows = np.broadcast_to(source, new Shape(count, width));
                    using var columns = rows.T;
                    using var reversed = rows[":,::-1"];
                    foreach (var a in new[] { rows, columns, reversed })
                    {
                        bool column = ReferenceEquals(a, columns);
                        bool reverse = ReferenceEquals(a, reversed);
                        string label = $"{c.Id}, repeats={count}, column={column}, reverse={reverse}";
                        using var result = c.Op switch
                        {
                            "exp" => np.exp(a),
                            "sin" => np.sin(a),
                            "cos" => np.cos(a),
                            "log" => np.log(a),
                            "sqrt" => np.sqrt(a),
                            "abs" => np.abs(a),
                            _ => throw new InvalidOperationException()
                        };
                        Assert.AreEqual(FuzzCorpus.DtypeToTC(c.Expected.Dtype), result.typecode, label);
                        CollectionAssert.AreEqual(a.shape, result.shape, label);
                        CollectionAssert.AreEqual(new long[] { column ? count : width, 1 }, result.Shape.Strides, label);
                        Assert.IsTrue(result.flags.owndata && result.Shape.IsWriteable, label);
                        var actual = result.tobytes();
                        Assert.AreEqual(expected.Length * count, actual.Length, label);
                        for (int i = 0; i < count * width; i++)
                        {
                            int lane = column ? i / count : i % width;
                            if (reverse) lane = width - 1 - lane;
                            if (!actual.AsSpan(i * size, size).SequenceEqual(expected.AsSpan(lane * size, size)))
                                Assert.Fail($"{label}, element {i}, source {lane}");
                        }
                    }
                }
            }
            Assert.AreEqual(14, seen.Count);
        }
    }
}
