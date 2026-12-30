using System;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Backends.Iterators;

[TestClass]
public class NDEvaluateIntegerProductTests
{
    // NumPy 2.4.2 and 2.5.4 preserve both words on multiplication by one.
    // Also check powers of two and products carrying across the word boundary.
    [TestMethod, NDScoped]
    [DataRow(NPTypeCode.Int64)]
    [DataRow(NPTypeCode.UInt64)]
    public void LiteralProducts_PreserveBothWordsOfEveryLane(NPTypeCode type)
    {
        ulong[] bits = [unchecked((ulong)-128L), 0x12345678abcdff00, 1UL << 63, uint.MaxValue,
            1UL << 32, (1UL << 32) + 1, long.MaxValue, ulong.MaxValue, unchecked((ulong)-128L)];
        var x = np.array(bits).astype(type);
        var one = np.ones(1, dtype: x.dtype);
        var a = NDExpr.Arr(x);
        void Check(NDExpr product, byte[] expected)
        {
            var result = np.evaluate(product);
            Assert.AreEqual(type, result.typecode);
            CollectionAssert.AreEqual(expected, result.tobytes());
        }

        var original = x.tobytes();
        Check(a * true, original);
        Check(true * a, original);
        Check(a * NDExpr.Arr(one), original);
        Check(NDExpr.Arr(one) * a, original);
        foreach (ulong scale in new ulong[] { 1, 2, 3, 1UL << 31, 1UL << 32, (1UL << 32) + 1, 1UL << 62 })
        {
            var factor = type == NPTypeCode.Int64 ? NDExpr.Const((long)scale) : NDExpr.Const(scale);
            var expected = np.array(Array.ConvertAll(bits, v => unchecked(v * scale))).tobytes();
            Check(a * factor, expected);
            Check(factor * a, expected);
        }
    }

    // NumPy 2.4.2 and 2.5.4: y = x[::-1], z = roll(x, 1).
    // For both z and broadcast_to(z[2], x.shape), record the low 64 bits
    // of where(x > y, x * z, y + z). The middle lane is an equality.
    [TestMethod, NDScoped]
    [DataRow(NPTypeCode.Int64)]
    [DataRow(NPTypeCode.UInt64)]
    public void SelectProduct_UsesTheWholeIntegerAndWrapsBothBranches(NPTypeCode type)
    {
        ulong[] raw = [0, 1, 2, 3, 1UL << 32, uint.MaxValue, (1UL << 53) + 1, (1UL << 53) + 3,
            long.MaxValue, 1UL << 63, ulong.MaxValue, ulong.MaxValue - 1, 0x89abcdef01234567,
            0xfedcba9876543210, 0xaaaaaaaa55555555, 0x55555555aaaaaaaa, 1UL << 32];
        ulong[][] expected = type == NPTypeCode.Int64
            ? [
                [ 0x200000000, 0x55555555AAAAAAAA, 2, 6,
                  0x300000000, 0xFFFFFFFF00000000, 0xFFE00000FFFFFFFF, 0x80000000000003,
                  0x8020000000000002, 0x8020000000000002, 0x8020000000000001, 0xFFFFFFFE,
                  0xFFFFFFFE, 0x89ABCDEF0123456A, 0xFEDCBA9876543212, 0x5555555571C71C72,
                  0xAAAAAAAA00000000 ],
                [ 0x100000001, 0x55555555AAAAAAAB, 2, 3,
                  0x100000000, 0xFFFFFFFF, 0x20000000000001, 0x20000000000003,
                  0x8000000000000000, 0x20000000000004, 0x20000000000002, 0x100000000,
                  0x100000001, 4, 3, 0x55555555AAAAAAAA,
                  0x100000000 ]
            ]
            : [
                [ 0x200000000, 0x55555555AAAAAAAA, 0xAAAAAAAA55555556, 0xFEDCBA9876543212,
                  0x89ABCDEF0123456A, 0xFFFFFFFE, 0xFFFFFFFE, 0x8020000000000001,
                  0x8020000000000002, 0x8000000000000000, 0x8000000000000000, 2,
                  0xECA86421FDB97532, 0x9CA39E1358E7470, 0xD8EFB11D2DE3EF50, 0x5555555571C71C72,
                  0xAAAAAAAA00000000 ],
                [ 0x100000001, 0x55555555AAAAAAAB, 0xAAAAAAAA55555556, 0xFEDCBA9876543211,
                  0x89ABCDEF01234568, 0xFFFFFFFFFFFFFFFF, 0, 0x8000000000000001,
                  0x8000000000000000, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFE,
                  0x89ABCDEF01234567, 0xFEDCBA9876543210, 0xAAAAAAAA55555555, 0x55555555AAAAAAAA,
                  0x100000000 ]
            ];
        var x = np.array(raw).astype(type);
        var y = x["::-1"].copy();
        var z = np.roll(x, 1);
        NDExpr a = NDExpr.Input(0), b = NDExpr.Input(1), c = NDExpr.Input(2);
        var expression = NDExpr.Where(a > b, a * c, b + c);
        for (int i = 0; i < 2; ++i)
        {
            var operand = i == 0 ? z : np.broadcast_to(z["2:3"], new Shape(raw.Length));
            var want = np.array(expected[i]);
            foreach (string slice in new[] { ":", ":0", "8:9", "1:", "1::2", "::-1", "::-3" })
            {
                NDArray[] inputs = [x[slice], y[slice], operand[slice]];
                var result = np.evaluate(expression, inputs);
                Assert.AreEqual(type, result.typecode);
                CollectionAssert.AreEqual(want[slice].tobytes(), result.tobytes(), $"{type} {i} {slice}");
            }
            var alias = x.copy();
            Assert.AreSame(alias, np.evaluate(expression, new[] { alias, y, operand }, @out: alias));
            CollectionAssert.AreEqual(want.tobytes(), alias.tobytes());
        }
    }
}
