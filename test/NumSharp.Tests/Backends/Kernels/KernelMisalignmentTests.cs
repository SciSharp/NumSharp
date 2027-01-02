namespace NumSharp.Tests.Backends.Kernels;

/// <summary>
/// Tests documenting NumSharp vs NumPy misalignments in kernel operations.
/// These tests verify current NumSharp behavior which differs from NumPy.
/// </summary>
[TestClass]
public class KernelMisalignmentTests
{
    /// <summary>
    /// np.square keeps an integer's dtype. A C# int is Python's int, so np.square(3) is NumPy's np.int64(9); an int32 array
    /// element is an np.int32 and stays one.
    /// </summary>
    [TestMethod]
    public void Square_IntegerInput_PreservesDtype()
    {
        // >>> np.square(3)
        // np.int64(9)
        var result = np.square(3);
        Assert.AreEqual(typeof(long), result.dtype);
        Assert.AreEqual(9L, (long)result);

        // >>> np.square(np.int32(3))
        // np.int32(9)
        var element = np.square(np.array(new[] { 3 })[0]);
        Assert.AreEqual(typeof(int), element.dtype);
        Assert.AreEqual(9, (int)element);
    }

    /// <summary>
    /// NumPy: np.square([1, 2, 3]) -> array([1, 4, 9], dtype=int32)
    /// NumSharp: np.square([1, 2, 3]) -> array([1, 4, 9], dtype=int32) - FIXED
    /// </summary>
    [TestMethod]
    public void Square_IntegerArray_PreservesDtype()
    {
        // NumPy behavior:
        // >>> np.square(np.array([1, 2, 3], dtype=np.int32)).dtype
        // dtype('int32')

        var arr = np.array(new[] { 1, 2, 3 });
        var result = np.square(arr);

        // NumSharp now preserves int dtype (matching NumPy)
        Assert.AreEqual(typeof(int), result.dtype);

        var values = result.ToArray<int>();
        Assert.AreEqual(1, values[0]);
        Assert.AreEqual(4, values[1]);
        Assert.AreEqual(9, values[2]);
    }

    /// <summary>
    /// NumPy: np.invert(True) -> False (logical NOT for boolean)
    /// NumSharp: np.invert(true) -> False (logical NOT) - FIXED
    /// </summary>
    [TestMethod]
    public void Invert_Boolean_LogicalNot()
    {
        // NumPy behavior:
        // >>> np.invert(True)
        // np.False_
        // >>> np.invert(False)
        // np.True_

        // NumSharp now uses logical NOT for booleans (matching NumPy)
        var trueResult = np.invert(true);
        Assert.IsFalse((bool)trueResult);

        var falseResult = np.invert(false);
        Assert.IsTrue((bool)falseResult);
    }

    /// <summary>
    /// NumPy: np.invert(np.array([True, False])) -> array([False, True])
    /// NumSharp: np.invert([true, false]) -> [False, True] - FIXED
    /// </summary>
    [TestMethod]
    public void Invert_BooleanArray_LogicalNot()
    {
        // NumPy behavior:
        // >>> np.invert(np.array([True, False]))
        // array([False,  True])

        var arr = np.array(new[] { true, false });
        var result = np.invert(arr);
        var values = result.ToArray<bool>();

        // NumSharp now uses logical NOT for booleans (matching NumPy)
        Assert.AreEqual(2, values.Length);
        Assert.IsFalse(values[0]);  // True -> False
        Assert.IsTrue(values[1]);   // False -> True
    }

    /// <summary>
    /// Verify np.square works correctly for floating point (no misalignment).
    /// </summary>
    [TestMethod]
    public void Square_FloatingPoint_Correct()
    {
        // Float input preserves float
        var floatResult = np.square(3.0f);
        Assert.AreEqual(typeof(float), floatResult.dtype);
        Assert.AreEqual(9.0f, (float)floatResult);

        // Double input preserves double
        var doubleResult = np.square(3.0);
        Assert.AreEqual(typeof(double), doubleResult.dtype);
        Assert.AreEqual(9.0, (double)doubleResult);
    }

    /// <summary>
    /// Verify np.invert works correctly for integers (no misalignment).
    /// </summary>
    [TestMethod]
    public void Invert_Integer_Correct()
    {
        // NumPy: np.invert(0) -> -1
        // NumPy: np.invert(1) -> -2
        var zeroResult = np.invert(0);
        var oneResult = np.invert(1);

        Assert.AreEqual(-1, (int)zeroResult);
        Assert.AreEqual(-2, (int)oneResult);
    }

    /// <summary>
    /// np.reciprocal keeps an integer's dtype with a C-truncated 1/x. A C# int is Python's int, an int64.
    /// </summary>
    [TestMethod]
    public void Reciprocal_Integer_TypePromotion()
    {
        // NumPy behavior:
        // >>> np.reciprocal(2)
        // np.int64(0)
        // >>> np.reciprocal(np.array([2, 3, 4]))
        // array([0, 0, 0])

        var result = np.reciprocal(2);

        Assert.AreEqual(typeof(long), result.dtype);
        Assert.AreEqual(0L, (long)result);
    }

    /// <summary>
    /// Verify np.reciprocal floating point is correct.
    /// </summary>
    [TestMethod]
    public void Reciprocal_FloatingPoint_Correct()
    {
        // NumPy: np.reciprocal(2.0) -> 0.5
        var result = np.reciprocal(2.0);
        Assert.AreEqual(0.5, (double)result);

        // NumPy: np.reciprocal(0.0) -> inf
        var zeroResult = np.reciprocal(0.0);
        Assert.IsTrue(double.IsPositiveInfinity((double)zeroResult));
    }
}
