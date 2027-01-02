using System;

namespace NumSharp.Tests.Backends;

/// <summary>Return kinds and ownership observed with NumPy 2.5.4. A shape of () alone cannot distinguish them.</summary>
[TestClass]
public class ScalarReturnRegressionTests
{
    private static void Scalar(NDArray result)
    {
        Assert.AreEqual(0, result.ndim);
        Assert.IsTrue(np.isscalar(result));
        Assert.IsFalse(result.flags.writeable);
    }

    private static void Array0(NDArray result)
    {
        Assert.AreEqual(0, result.ndim);
        Assert.IsFalse(np.isscalar(result));
        Assert.IsTrue(result.flags.writeable);
    }

    [TestMethod]
    public void MaskedNullComparisonsRespectTheMaskAndExplicitOutput()
    {
        using var x = np.array(2);
        using var yes = np.array(true);
        using var no = np.array(false);
        using var equal = np.equal(x, (NDArray)null, where: yes);
        using var different = np.not_equal(x, (NDArray)null, where: yes);
        using var skipped = np.less(x, (NDArray)null, where: no);
        Scalar(equal);
        Scalar(different);
        Scalar(skipped); // The value of a skipped, freshly allocated slot is unspecified.
        Assert.IsFalse(equal.GetBoolean(0));
        Assert.IsTrue(different.GetBoolean(0));
        Assert.ThrowsException<ValueError>(() => np.copyto(equal, yes));
        using var dst = np.array(true);
        Assert.AreSame(dst, np.equal(x, (NDArray)null, @out: dst, where: no));
        Assert.IsTrue(dst.GetBoolean(0));
        Assert.AreSame(dst, np.equal(x, (NDArray)null, @out: dst, where: yes));
        Assert.IsFalse(dst.GetBoolean(0));
        Array0(dst);
        Array0(x);
    }

    [TestMethod]
    public void DivmodFinalizesOnlyTheUnspecifiedSlot()
    {
        using var a = np.array(5);
        using var b = np.array(2);
        using var mask = np.array(true);
        foreach (bool supplyQuotient in new[] { true, false })
        {
            using var dst = np.array(0);
            var (q, r) = np.divmod(a, b, where: mask,
                @out: supplyQuotient ? (dst, (NDArray)null) : ((NDArray)null, dst));
            using var fresh = supplyQuotient ? r : q;
            Assert.AreSame(dst, supplyQuotient ? q : r);
            Array0(dst);
            Scalar(fresh);
            Assert.AreEqual(2, q.GetInt32(0));
            Assert.AreEqual(1, r.GetInt32(0));
        }
    }

    [TestMethod]
    public void PowerShortcutsPredicatesAndAngleFinalizeFreshValues()
    {
        using var i = np.array(2);
        using var x = np.array(2f);
        using var zero = np.power(i, 0);
        using var one = np.power(i, 1);
        using var floatZero = np.power(x, 0);
        using var real = np.isreal(i);
        using var complex = np.iscomplex(i);
        using var angle = np.angle(x);
        Scalar(zero);
        Scalar(one);
        Scalar(floatZero);
        Scalar(real);
        Scalar(complex);
        Scalar(angle);
        Assert.AreEqual(1, zero.GetInt32(0));
        Assert.AreEqual(2, one.GetInt32(0));
        Assert.AreEqual(NPTypeCode.Single, angle.typecode);
        Array0(i);
        Array0(x);
    }

    [TestMethod]
    public void AxisReductionsFinalizeAfterTheLastCast()
    {
        using var h = np.array(new Half[] { (Half)1, (Half)2 });
        using var v = np.array(new[] { 1, 0 });
        using var sum = np.sum(h, axis: 0);
        using var product = np.prod(v, axis: 0, dtype: NPTypeCode.Boolean);
        Scalar(sum);
        Scalar(product);
        Assert.AreEqual((Half)3, sum.GetHalf(0));
        Assert.IsFalse(product.GetBoolean(0));
        using var dst = np.array((Half)0);
        Assert.AreSame(dst, np.sum(h, axis: 0, @out: dst));
        Array0(dst);
        Assert.AreEqual((Half)3, dst.GetHalf(0));
        using var kept = np.sum(h, axis: 0, keepdims: true);
        Assert.AreEqual(1, kept.ndim);
        Assert.IsTrue(kept.flags.writeable);
    }

    [TestMethod]
    public void ZeroDimensionalIndicesYieldValuesUnlessTakeHasAnOutput()
    {
        using var v = np.array(new[] { 2, 4 });
        using var index = np.array(1);
        using var taken = np.take(v, index);
        using var member = v.take(index);
        using var position = np.searchsorted(v, taken);
        using var found = v.searchsorted(taken);
        Scalar(taken);
        Scalar(member);
        Scalar(position);
        Scalar(found);
        Assert.AreEqual(4, taken.GetInt32(0));
        Assert.AreEqual(1L, position.GetInt64(0));
        using var dst = np.array(0);
        Assert.AreSame(dst, np.take(v, index, @out: dst));
        Array0(dst);
        Assert.AreEqual(4, dst.GetInt32(0));
        Array0(index);
    }

    [TestMethod]
    public void KeepdimsOnAZeroDimensionalInputReturnsAnArrayView()
    {
        using var x = np.array(3.0);
        using var q = np.array(0.5);
        using var plain = np.median(x);
        Scalar(plain);
        foreach (var result in new[] { np.median(x, keepdims: true), np.nanmedian(x, keepdims: true),
                     np.quantile(x, q, keepdims: true), np.nanquantile(x, q, keepdims: true),
                     np.percentile(x, q, keepdims: true), np.nanpercentile(x, q, keepdims: true) })
        {
            using (result)
            {
                Array0(result);
                Assert.IsFalse(result.flags.owndata);
                Assert.AreEqual(3.0, result.GetDouble(0));
            }
        }
    }

    [TestMethod]
    public void WeightedQuantileAllocatesAnArrayEvenWhenItsInternalTakeIsScalar()
    {
        using var v = np.array(new[] { 1.0, 3.0 });
        using var nan = np.array(new[] { 1.0, double.NaN });
        using var w = np.array(new[] { 1.0, 1.0 });
        using var q = np.array(0.5);
        using var normal = np.quantile(v, q, method: "inverted_cdf", weights: w);
        using var propagated = np.quantile(nan, q, method: "inverted_cdf", weights: w);
        using var ignored = np.nanquantile(nan, q, method: "inverted_cdf", weights: w);
        Array0(normal);
        Array0(ignored);
        Scalar(propagated);
        Assert.AreEqual(1.0, normal.GetDouble(0));
        Assert.AreEqual(1.0, ignored.GetDouble(0));
        Assert.IsTrue(double.IsNaN(propagated.GetDouble(0)));
    }

    [TestMethod]
    public void ArrayProducingOperationsKeepTheirZeroDimensionalArrays()
    {
        using var x = np.array(1.0);
        using var mask = np.array(true);
        using var v = np.array(new[] { 1.0, 2.0 });
        using var selected = np.where(mask, x, x);
        using var found = np.isin(x, v);
        using var bessel = np.i0(x);
        using var cov = np.cov(v);
        using var dot = np.tensordot(v, v, 1);
        Array0(selected);
        Array0(found);
        Array0(bessel);
        Array0(cov);
        Array0(dot);
        Assert.AreEqual(5.0, dot.GetDouble(0));
        Assert.AreEqual(0.5, cov.GetDouble(0));
    }

    [TestMethod]
    public void SqueezedViewsKeepTheirSourceWriteability()
    {
        using var v = np.array(new[] { 2 });
        using var view = np.squeeze(v);
        using var x = np.array(7);
        Array0(view);
        np.copyto(view, x);
        Assert.AreEqual(7, v.GetInt32(0));
        using var sameShape = np.squeeze(x);
        Array0(sameShape);
        using var broadcast = np.broadcast_to(x, new Shape(1));
        using var readOnly = np.squeeze(broadcast, axis: new[] { 0 });
        Assert.AreEqual(0, readOnly.ndim);
        Assert.IsFalse(np.isscalar(readOnly));
        Assert.IsFalse(readOnly.flags.writeable);
    }
}
