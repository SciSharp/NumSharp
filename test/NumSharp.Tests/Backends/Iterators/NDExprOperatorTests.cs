using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Reflection;
using AwesomeAssertions.Execution;
using Microsoft.CSharp.RuntimeBinder;
using NumSharp.Backends.Iteration;
using NumSharp.Generic;

namespace NumSharp.Tests.Backends.Iterators
{
    /// <summary>
    ///     An operator of an expression means what it means on the arrays: every overload is its NumPy function, whatever the
    ///     other operand is, and the matrix product beside a matrix; a C# number has the dtype it has beside an array, and ==
    ///     compares elements.
    /// </summary>
    /// <remarks>
    ///     The overloads are walked by reflection, so a new one is tested by being there. Which of them C# chooses is asked through
    ///     <c>dynamic</c>, whose binder repeats the compiler's overload resolution.
    /// </remarks>
    [TestClass]
    public class NDExprOperatorTests
    {
        /// <summary>NumPy's <c>x * y</c>, which goes by the class of the values and not, as C#'s does, by the types of the
        ///     variables.</summary>
        /// <param name="x">The left operand.</param>
        /// <param name="y">The right operand.</param>
        /// <returns>The matrix product beside a matrix, else the product of the elements.</returns>
        private static NDArray Times(NDArray x, NDArray y) => x is NDMatrix left ? left * y : y is NDMatrix right ? x * right : np.multiply(x, y);

        /// <summary>The function of every binary operator, by its metadata name.</summary>
        private static readonly Dictionary<string, Func<NDArray, NDArray, NDArray>> Functions = new()
        {
            ["op_Addition"] = (x, y) => np.add(x, y), ["op_Subtraction"] = (x, y) => np.subtract(x, y), ["op_Multiply"] = Times, ["op_Division"] = (x, y) => np.divide(x, y), ["op_Modulus"] = (x, y) => np.remainder(x, y),
            ["op_BitwiseAnd"] = (x, y) => np.bitwise_and(x, y), ["op_BitwiseOr"] = (x, y) => np.bitwise_or(x, y), ["op_ExclusiveOr"] = (x, y) => np.bitwise_xor(x, y), ["op_LeftShift"] = (x, y) => np.left_shift(x, y), ["op_RightShift"] = (x, y) => np.right_shift(x, y),
            ["op_LessThan"] = (x, y) => np.less(x, y), ["op_GreaterThan"] = (x, y) => np.greater(x, y), ["op_LessThanOrEqual"] = (x, y) => np.less_equal(x, y), ["op_GreaterThanOrEqual"] = (x, y) => np.greater_equal(x, y),
            ["op_Equality"] = (x, y) => np.equal(x, y), ["op_Inequality"] = (x, y) => np.not_equal(x, y),
        };

        /// <summary>The operators as C# writes them, bound at run time.</summary>
        private static readonly Dictionary<string, Func<dynamic, dynamic, object>> Spellings = new()
        {
            ["op_Addition"] = (x, y) => x + y, ["op_Subtraction"] = (x, y) => x - y, ["op_Multiply"] = (x, y) => x * y, ["op_Division"] = (x, y) => x / y, ["op_Modulus"] = (x, y) => x % y,
            ["op_BitwiseAnd"] = (x, y) => x & y, ["op_BitwiseOr"] = (x, y) => x | y, ["op_ExclusiveOr"] = (x, y) => x ^ y, ["op_LeftShift"] = (x, y) => x << y, ["op_RightShift"] = (x, y) => x >> y,
            ["op_LessThan"] = (x, y) => x < y, ["op_GreaterThan"] = (x, y) => x > y, ["op_LessThanOrEqual"] = (x, y) => x <= y, ["op_GreaterThanOrEqual"] = (x, y) => x >= y,
            ["op_Equality"] = (x, y) => x == y, ["op_Inequality"] = (x, y) => x != y,
        };

        /// <summary>A number of every C# type an operator takes, as the number and as the array NumSharp's functions get for it.</summary>
        private static readonly (object Number, Func<NDArray> Argument)[] Numbers =
        {
            (true, () => true), ((sbyte)3, () => (sbyte)3), ((byte)3, () => (byte)3), ((short)3, () => (short)3), ((ushort)3, () => (ushort)3), ('\u0003', () => '\u0003'), (3, () => 3), (3u, () => 3u), (3L, () => 3L), (3UL, () => 3UL),
            ((Half)1.5f, () => (Half)1.5f), (1.5f, () => 1.5f), (1.5, () => 1.5), (1.5m, () => 1.5m), (new Complex(1, 2), () => new Complex(1, 2)),
        };

        private static readonly NPTypeCode[] Dtypes =
        {
            NPTypeCode.Boolean, NPTypeCode.SByte, NPTypeCode.Byte, NPTypeCode.Int16, NPTypeCode.UInt16, NPTypeCode.Char, NPTypeCode.Int32, NPTypeCode.UInt32, NPTypeCode.Int64, NPTypeCode.UInt64,
            NPTypeCode.Half, NPTypeCode.Single, NPTypeCode.Double, NPTypeCode.Decimal, NPTypeCode.Complex,
        };

        /// <summary>A call's answer as text: class, dtype, shape and bytes, or the error.</summary>
        /// <param name="call">The call.</param>
        /// <returns>The text.</returns>
        private static string Outcome(Func<NDArray> call)
        {
            NDArray r;
            try
            {
                r = call();
            }
            catch (Exception e)
            {
                return $"{e.GetType().Name}: {e.Message}";
            }

            return $"{(r is NDMatrix ? "matrix" : "ndarray")} {r.dtype} ({string.Join(",", r.shape)}) {Convert.ToHexString(r.copy('C').tobytes())}";
        }

        /// <summary>The operand an overload's parameter stands for, as the operator gets it and as the function does.</summary>
        /// <param name="parameter">The parameter's type.</param>
        /// <param name="array">The array behind an expression, an array or a matrix.</param>
        /// <returns>The pair.</returns>
        private static (object Operand, Func<NDArray> Argument) OperandOf(Type parameter, NDArray array)
        {
            if (parameter == typeof(NDExpr)) return (NDExpr.Arr(array), () => array);
            if (parameter == typeof(NDArray)) return (array, () => array);
            if (parameter == typeof(NDMatrix))
            {
                var matrix = np.asmatrix(array);
                return (matrix, () => matrix);
            }

            var (number, argument) = Numbers.Single(n => n.Number.GetType() == parameter);
            return (number, argument);
        }

        /// <summary>The binary operators that take or give an expression, NDArray's and NDMatrix' shifts included.</summary>
        /// <returns>The methods.</returns>
        private static List<MethodInfo> Overloads()
            => new[] { typeof(NDExpr), typeof(NDArray), typeof(NDMatrix) }.SelectMany(t => t.GetMethods(BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly))
                .Where(m => m.IsSpecialName && m.Name.StartsWith("op_") && m.GetParameters() is { Length: 2 } p && p.Any(x => x.ParameterType == typeof(NDExpr))).ToList();

        // ---------------------------------------------------------------------
        // What an overload computes
        // ---------------------------------------------------------------------

        /// <summary>
        ///     Each of the operator overloads gives its function's values, dtype, class and refusals, over bool, uint8 and float32
        ///     arrays; and there is one for every number type and array class in both orders.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an overload calls another factory, turns its
        ///     operands round or converts a number, or when one is missing.</exception>
        [NDScoped]
        [TestMethod]
        public void EveryOverload_IsItsFunction()
        {
            var overloads = Overloads();
            using var scope = new AssertionScope();
            foreach (var dtype in new[] { NPTypeCode.Boolean, NPTypeCode.Byte, NPTypeCode.Single })
            {
                NDArray a = np.array(new double[] { 1, 0, 5, 7 }).reshape(2, 2).astype(dtype), b = np.array(new double[] { 2, 3, 1, 7 }).reshape(2, 2).astype(dtype);
                foreach (var overload in overloads)
                {
                    var types = overload.GetParameters().Select(p => p.ParameterType).ToArray();
                    var (left, leftArgument) = OperandOf(types[0], a);
                    var (right, rightArgument) = OperandOf(types[1], b);
                    Outcome(() => np.evaluate((NDExpr)overload.Invoke(null, new[] { left, right }))).Should().Be(Outcome(() => Functions[overload.Name](leftArgument(), rightArgument())),
                        "{0}({1}, {2}) over {3}", overload.Name, types[0].Name, types[1].Name, dtype);
                }
            }

            // Bitwise operators and shifts have integer operands; a shift's left one is an expression or an array.
            var numbers = Numbers.Select(n => n.Number.GetType()).ToArray();
            foreach (var name in Functions.Keys)
            {
                bool integral = name is "op_BitwiseAnd" or "op_BitwiseOr" or "op_ExclusiveOr" or "op_LeftShift" or "op_RightShift", shift = name.EndsWith("Shift");
                var expected = new HashSet<(Type, Type)> { (typeof(NDExpr), typeof(NDExpr)) };
                foreach (var other in (integral ? numbers.Take(10) : numbers).Append(typeof(NDArray)).Append(typeof(NDMatrix)))
                {
                    expected.Add((typeof(NDExpr), other));
                    if (!shift || !numbers.Contains(other))
                        expected.Add((other, typeof(NDExpr)));
                }

                overloads.Where(m => m.Name == name).Select(m => (m.GetParameters()[0].ParameterType, m.GetParameters()[1].ParameterType)).Should().BeEquivalentTo(expected, "the operands of {0}", name);
            }
        }

        /// <summary>
        ///     C# finds one operator for every pair of operands, in both orders: the typed arrays, the integers of native size and
        ///     strings, which have no overload of their own, included. It finds none for a chararray's own operators and what C#'s
        ///     grammar excludes.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a spelling is ambiguous, or computes
        ///     something else than the function.</exception>
        /// <remarks>The binder's rules are the compiler's: it reports CS9342 or CS0457 where this catches a
        ///     <see cref="RuntimeBinderException"/>.</remarks>
        [NDScoped]
        [TestMethod]
        public void EveryOperand_BindsToOneOperator()
        {
            NDArray a = np.array(new[] { 1, 0, 5, 7 }).reshape(2, 2), b = np.array(new[] { 2, 3, 1, 7 }).reshape(2, 2);
            NDExpr x = a;
            var others = Numbers.Concat(new (object, Func<NDArray>)[]
            {
                (NDExpr.Arr(b), () => b), (b, () => b), (b.astype(np.float64).AsGeneric<double>(), () => b.astype(np.float64)), ((b > 1).AsGeneric<bool>(), () => b > 1), (np.asmatrix(b), () => np.asmatrix(b)),
                ("x", () => "x"), (np.@char.array(np.array(new[] { "a", "b" })), null),
            }).ToArray();

            var refused = new List<string>();
            using var scope = new AssertionScope();
            foreach (var (name, spell) in Spellings)
                foreach (var (other, argument) in others)
                    foreach (bool first in new[] { true, false })
                    {
                        object bound;
                        try
                        {
                            bound = first ? spell(x, other) : spell(other, x);
                        }
                        catch (RuntimeBinderException)
                        {
                            refused.Add(first ? $"{name}(expr, {other.GetType().Name})" : $"{name}({other.GetType().Name}, expr)");
                            continue;
                        }

                        if (argument is null || other is string && name is "op_Equality" or "op_Inequality")
                            continue;   // text: the tests below
                        // A string beside numbers has no loop, and with it on the left Python asks the array's reflected operator.
                        string function = other is string && !first ? name switch
                        {
                            "op_LessThan" => "op_GreaterThan", "op_GreaterThan" => "op_LessThan", "op_LessThanOrEqual" => "op_GreaterThanOrEqual", "op_GreaterThanOrEqual" => "op_LessThanOrEqual", _ => name,
                        } : name;
                        bool turned = function != name;
                        Outcome(() => np.evaluate((NDExpr)bound)).Should().Be(Outcome(() => first || turned ? Functions[function](a, argument()) : Functions[function](argument(), a)), "{0} {1} {2}", first ? "expr" : other.GetType().Name, name,
                            first ? other.GetType().Name : "expr");
                    }

            // The binder at run time does not know C#'s conversions of nint and nuint; the compiler does.
            nint native = 3;
            nuint positive = 3;
            foreach (var (what, tree, function) in new (string, NDExpr, Func<NDArray>)[]
                     {
                         ("expr + nint", x + native, () => np.add(a, 3L)), ("nint - expr", native - x, () => np.subtract(3L, a)), ("expr / nuint", x / positive, () => np.divide(a, 3UL)), ("nuint * expr", positive * x, () => np.multiply(3UL, a)),
                         ("expr & nint", x & native, () => np.bitwise_and(a, 3L)), ("expr << nint", x << (int)native, () => np.left_shift(a, 3)), ("expr < nuint", x < positive, () => np.less(a, 3UL)), ("nint == expr", native == x, () => np.equal(3L, a)),
                     })
                Outcome(() => np.evaluate(tree)).Should().Be(Outcome(function), "{0}", what);

            // The compiler refuses 2 << expr as well, which the binder takes: C# wants a shift's left operand to be the declaring
            // type.
            var expected = new List<string>();
            foreach (var name in new[] { "op_Addition", "op_Multiply", "op_Modulus", "op_LessThan", "op_GreaterThan", "op_LessThanOrEqual", "op_GreaterThanOrEqual", "op_Equality", "op_Inequality" })
                expected.AddRange(new[] { $"{name}(expr, NDCharArray)", $"{name}(NDCharArray, expr)" });
            refused.Should().BeEquivalentTo(expected, "what does not compile is known");
        }

        /// <summary>
        ///     Over plain arrays an operator and its function are one program, so that a formula written both ways compiles once; and
        ///     they are two where they answer differently, which is <c>==</c> and <c>!=</c> for text beside numbers.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when how a node was written makes another program, or
        ///     does not where it has to.</exception>
        [NDScoped]
        [TestMethod]
        public void AnOperator_SharesTheProgramOfItsFunction()
        {
            NDExpr x = np.array(new[] { 1, 2, 3 }), y = np.array(new[] { 3, 2, 1 });
            var functions = new Dictionary<string, Func<NDExpr, NDExpr, NDExpr>>
            {
                ["op_Addition"] = NDExpr.Add, ["op_Subtraction"] = NDExpr.Subtract, ["op_Multiply"] = NDExpr.Multiply, ["op_Division"] = NDExpr.Divide, ["op_Modulus"] = NDExpr.Mod, ["op_BitwiseAnd"] = NDExpr.BitwiseAnd, ["op_BitwiseOr"] = NDExpr.BitwiseOr,
                ["op_ExclusiveOr"] = NDExpr.BitwiseXor, ["op_LeftShift"] = NDExpr.LeftShift, ["op_RightShift"] = NDExpr.RightShift, ["op_LessThan"] = NDExpr.Less, ["op_GreaterThan"] = NDExpr.Greater, ["op_LessThanOrEqual"] = NDExpr.LessEqual,
                ["op_GreaterThanOrEqual"] = NDExpr.GreaterEqual, ["op_Equality"] = NDExpr.Equal, ["op_Inequality"] = NDExpr.NotEqual,
            };
            using var scope = new AssertionScope();
            foreach (var (name, spell) in Spellings)
            {
                NDExpr written = (NDExpr)spell(x, y), called = functions[name](x, y);
                (written.IsOperator, called.IsOperator).Should().Be((true, false), "{0}", name);
                ReferenceEquals(written.GetProgram(null), called.GetProgram(null)).Should().Be(name is not ("op_Equality" or "op_Inequality"), "{0}", name);
            }

            NDExpr none = x < null, less = np.less(x, null);
            (none.IsOperator, less.IsOperator).Should().Be((true, false));
            none.GetProgram(null).Should().BeSameAs(less.GetProgram(null));
        }

        /// <summary>The comparisons, each with the one Python asks of an array on the right of None.</summary>
        private static readonly Dictionary<string, string> Mirrored = new()
        {
            ["op_LessThan"] = "op_GreaterThan", ["op_GreaterThan"] = "op_LessThan", ["op_LessThanOrEqual"] = "op_GreaterThanOrEqual", ["op_GreaterThanOrEqual"] = "op_LessThanOrEqual", ["op_Equality"] = "op_Equality", ["op_Inequality"] = "op_Inequality",
        };

        /// <summary>
        ///     A null operand is refused where the operator is written, not when the expression runs; so is a disposed array. To a
        ///     comparison null is Python's None: its overload gives the statement's answer, class and refusal.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an overload builds a node over a missing or a
        ///     disposed operand, or compares with None as NumPy does not.</exception>
        [NDScoped]
        [TestMethod]
        public void NullAndDisposedOperands_OfEveryOverload()
        {
            NDArray live = np.array(new[] { 1, 2, 3, 4 }).reshape(2, 2);
            using var scope = new AssertionScope();
            foreach (var overload in Overloads())
            {
                var types = overload.GetParameters().Select(p => p.ParameterType).ToArray();
                for (int k = 0; k < 2; k++)
                {
                    if (types[k].IsValueType)
                        continue;
                    var operands = new[] { OperandOf(types[0], live).Operand, OperandOf(types[1], live).Operand };
                    operands[k] = null;
                    if (Mirrored.TryGetValue(overload.Name, out var mirrored))
                    {
                        // None asks an array on its right for the mirrored comparison; a number answers None no better than None does.
                        var other = OperandOf(types[1 - k], live).Argument;
                        Func<NDArray> statement = k == 1 ? () => Functions[overload.Name](other(), null) : types[1].IsValueType ? () => Functions[overload.Name](null, other()) : () => Functions[mirrored](other(), null);
                        Outcome(() => np.evaluate((NDExpr)overload.Invoke(null, operands))).Should().Be(Outcome(statement), "{0} with None for its {1} operand, {2}, beside {3}", overload.Name, k == 0 ? "left" : "right", types[k].Name, types[1 - k].Name);
                    }
                    else
                        Refusal(overload, operands).Should().BeOfType<ArgumentNullException>("{0} with null for its {1} operand, {2}", overload.Name, k == 0 ? "left" : "right", types[k].Name);

                    if (types[k] == typeof(NDExpr))
                        continue;
                    NDArray gone = types[k] == typeof(NDMatrix) ? np.asmatrix(live.copy()) : live.copy();
                    gone.Dispose();
                    operands[k] = gone;
                    Refusal(overload, operands).Should().BeOfType<ObjectDisposedException>("{0} with a disposed {1}", overload.Name, types[k].Name);
                }
            }
        }

        /// <summary>What a method raises.</summary>
        /// <param name="method">The method.</param>
        /// <param name="arguments">Its arguments.</param>
        /// <returns>The exception, or null.</returns>
        private static Exception Refusal(MethodInfo method, object[] arguments)
        {
            try
            {
                method.Invoke(null, arguments);
                return null;
            }
            catch (TargetInvocationException e)
            {
                return e.InnerException;
            }
        }

        // ---------------------------------------------------------------------
        // The dtype of a C# number
        // ---------------------------------------------------------------------

        /// <summary>
        ///     A C# number has one dtype, whichever spelling computes it: for every function of two operands, every array dtype and
        ///     every number type, on either side, the node's dtype is the function's. <c>np.where</c>, <c>np.clip</c> and
        ///     <c>np.select</c> promote by np.result_type, the ufuncs by their own table, and their nodes do the same.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception naming the pairs that differ.</exception>
        /// <remarks>Numbers that do not fit an array's dtype are among them: which functions refuse them is part of the rule, and an
        ///     integer past int64 is refused beside a bool array too. The rules part where the array's kind is lower than the number's: <c>bool * (short)2</c> is int16 and
        ///     <c>int8 * 2f</c> float32, <c>np.where(c, bool, (short)2)</c> int64 and <c>np.where(c, int8, 2f)</c> float64. NumPy has
        ///     no numbers of these types; its int and float are C#'s int, long and double.</remarks>
        [NDScoped]
        [TestMethod]
        public void ANumber_HasTheDtypeItHasBesideAnArray()
        {
            NDArray mask = np.array(new[] { true, false, true });
            NDExpr c = NDExpr.Input(1);
            var functions = new (string Name, Func<NDArray, NDArray, NDArray> Eager, Func<NDExpr, NDExpr, NDExpr> Node)[]
            {
                ("add", (x, y) => np.add(x, y), NDExpr.Add), ("subtract", (x, y) => np.subtract(x, y), NDExpr.Subtract), ("multiply", (x, y) => np.multiply(x, y), NDExpr.Multiply), ("divide", (x, y) => np.divide(x, y), NDExpr.Divide),
                ("remainder", (x, y) => np.remainder(x, y), NDExpr.Mod), ("floor_divide", (x, y) => np.floor_divide(x, y), NDExpr.FloorDivide), ("fmod", (x, y) => np.fmod(x, y), NDExpr.Fmod), ("power", (x, y) => np.power(x, y), NDExpr.Power),
                ("arctan2", (x, y) => np.arctan2(x, y), NDExpr.ATan2), ("hypot", (x, y) => np.hypot(x, y), NDExpr.Hypot), ("copysign", (x, y) => np.copysign(x, y), NDExpr.CopySign), ("nextafter", (x, y) => np.nextafter(x, y), NDExpr.NextAfter),
                ("logaddexp", (x, y) => np.logaddexp(x, y), NDExpr.LogAddExp), ("logaddexp2", (x, y) => np.logaddexp2(x, y), NDExpr.LogAddExp2), ("heaviside", (x, y) => np.heaviside(x, y), NDExpr.Heaviside), ("gcd", (x, y) => np.gcd(x, y), NDExpr.Gcd),
                ("lcm", (x, y) => np.lcm(x, y), NDExpr.Lcm), ("bitwise_and", (x, y) => np.bitwise_and(x, y), NDExpr.BitwiseAnd), ("bitwise_xor", (x, y) => np.bitwise_xor(x, y), NDExpr.BitwiseXor), ("left_shift", (x, y) => np.left_shift(x, y), NDExpr.LeftShift),
                ("right_shift", (x, y) => np.right_shift(x, y), NDExpr.RightShift), ("maximum", (x, y) => np.maximum(x, y), NDExpr.Maximum), ("minimum", (x, y) => np.minimum(x, y), NDExpr.Minimum), ("fmax", (x, y) => np.fmax(x, y), NDExpr.FMax),
                ("fmin", (x, y) => np.fmin(x, y), NDExpr.FMin), ("less", (x, y) => np.less(x, y), NDExpr.Less), ("equal", (x, y) => np.equal(x, y), NDExpr.Equal), ("logical_and", (x, y) => np.logical_and(x, y), NDExpr.LogicalAnd),
                ("where", (x, y) => np.where(mask, x, y), (x, y) => NDExpr.Where(c, x, y)), ("select", (x, y) => np.select(new[] { mask }, new[] { x }, y), (x, y) => NDExpr.Select(new[] { c }, new[] { x }, y)), ("clip", (x, y) => np.clip(x, y, 100), (x, y) => NDExpr.Clip(x, y, 100)),
            };

            var numbers = Numbers.Concat(new (object, Func<NDArray>)[] { (300, () => 300), ((short)-1, () => (short)-1), (70000u, () => 70000u), (long.MinValue, () => long.MinValue), (ulong.MaxValue, () => ulong.MaxValue) }).ToArray();
            var differ = new List<string>();
            foreach (var dtype in Dtypes)
            {
                NDArray a = np.array(new double[] { 1, 2, 3 }).astype(dtype);
                foreach (var (name, eager, node) in functions)
                    foreach (var (number, argument) in numbers)
                        foreach (bool first in new[] { true, false })
                        {
                            // The array of a clip is no scalar; whether a power is refused depends on the values.
                            if (name == "clip" && !first || name == "power" && Array.FindIndex(Numbers, n => ReferenceEquals(n.Number, number)) < 0)
                                continue;
                            NDExpr x = NDExpr.Input(0), literal = (NDExpr)(dynamic)number;
                            string expected = DtypeOf(() => (first ? eager(a, argument()) : eager(argument(), a)).typecode);
                            string typed = DtypeOf(() => (first ? node(x, literal) : node(literal, x)).ResolveNumPyTypes(new[] { dtype, NPTypeCode.Boolean }, out _));
                            if (expected != typed)
                                differ.Add($"{name}({(first ? $"{dtype}[], ({number.GetType().Name}){number}" : $"({number.GetType().Name}){number}, {dtype}[]")}): {expected}, the node {typed}");
                        }
            }

            string.Join("\n", differ.Take(40)).Should().BeEmpty("{0} pairs differ", differ.Count);
        }

        /// <summary>A dtype, or that there is none.</summary>
        /// <param name="typing">Finds it.</param>
        /// <returns>The dtype's name; "refused" for a pair without a loop or a number that does not fit.</returns>
        private static string DtypeOf(Func<NPTypeCode> typing)
        {
            try
            {
                return typing().ToString();
            }
            catch (Exception)
            {
                return "refused";
            }
        }

        /// <summary>
        ///     A narrow number computes in its own width, wraps in it, and has an expression of its own: <c>flags * (byte)200</c>
        ///     and <c>flags * 200</c> are uint8 and int64 also when one is evaluated right after the other.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a value or a dtype is another number's.</exception>
        [NDScoped]
        [TestMethod]
        public void ANarrowNumber_ComputesInItsOwnWidth()
        {
            NDArray flags = np.array(new[] { true, false, true, true, false }), small = np.array(new sbyte[] { 1, -2, 3, 100, -128 });
            NDExpr f = flags, s = small;
            using var scope = new AssertionScope();
            foreach (var (what, fused, eager) in new (string, Func<NDExpr>, Func<NDArray>)[]
                     {
                         ("flags * (byte)200 + (byte)100", () => f * (byte)200 + (byte)100, () => flags * (byte)200 + (byte)100), ("flags * 200 + 100", () => f * 200 + 100, () => flags * 200 + 100), ("flags * 200L + 100", () => f * 200L + 100, () => flags * 200L + 100),
                         ("flags - (short)2", () => f - (short)2, () => flags - (short)2), ("(uint)5 - flags", () => 5u - f, () => 5u - flags), ("flags + ulong.MaxValue", () => f + ulong.MaxValue, () => flags + ulong.MaxValue), ("flags * 0.1f", () => f * 0.1f, () => flags * 0.1f),
                         ("small * 0.1f", () => s * 0.1f, () => small * 0.1f), ("small * 0.1", () => s * 0.1, () => small * 0.1), ("small / 3f", () => s / 3f, () => small / 3f), ("small + 'a'", () => s + 'a', () => small + 'a'), ("small + (short)300", () => s + (short)300, () => small + (short)300),
                         ("small * (byte)200", () => s * (byte)200, () => small * (byte)200), ("small ^ (byte)3", () => s ^ (byte)3, () => small ^ (byte)3), ("flags | (sbyte)-4", () => f | (sbyte)-4, () => flags | (sbyte)-4), ("small < 0.1f", () => s < 0.1f, () => small < 0.1f),
                         ("maximum(small, 2.5f)", () => NDExpr.Maximum(s, 2.5f), () => np.maximum(small, 2.5f)), ("power(small, 2f)", () => NDExpr.Power(s, 2f), () => np.power(small, 2f)), ("where(flags, small, 2f)", () => NDExpr.Where(f, s, 2f), () => np.where(flags, small, 2f)),
                     })
                for (int round = 0; round < 2; round++)
                    Outcome(() => np.evaluate(fused())).Should().Be(Outcome(eager), "{0}, round {1}", what, round);
        }

        // ---------------------------------------------------------------------
        // == and !=
        // ---------------------------------------------------------------------

        /// <summary>
        ///     <c>==</c> and <c>!=</c> answer for every pair, as NumPy's operators do: text beside numbers, or str beside bytes,
        ///     differs everywhere, in the shape the two broadcast to. The functions refuse such a pair.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when an answer differs from NumPy's.</exception>
        /// <exception cref="InvalidOperationException">Never; the expected exceptions are raised by the evaluations.</exception>
        /// <remarks>NumPy 2.5.4 for the arrays below, printed.</remarks>
        [NDScoped]
        [TestMethod]
        public void Equality_OverTextAndNumbers()
        {
            NDArray u = np.array(new[] { "paris", "rome", "oslo" }), s = u.astype("S5"), t = u.astype("T"), i = np.array(new long[] { 1, 2, 3 }), f = np.array(new[] { 1.5, double.NaN, 3 }), column = np.array(new[] { "paris", "1" }).reshape(2, 1);
            NDExpr eu = u, es = s, et = t, ei = i, ef = f, ec = column;
            bool[] no = { false, false, false }, yes = { true, true, true }, second = { false, true, false };
            using var scope = new AssertionScope();
            foreach (var (what, tree, expected) in new (string, Func<NDExpr>, bool[])[]
                     {
                         ("u == 'rome'", () => eu == "rome", second), ("'rome' == u", () => "rome" == eu, second), ("u != 'rome'", () => eu != "rome", new[] { true, false, true }), ("i == 'rome'", () => ei == "rome", no), ("'rome' != i", () => "rome" != ei, yes),
                         ("u == i", () => eu == ei, no), ("i != u", () => i != eu, yes), ("u == s", () => eu == es, no), ("s != u", () => es != u, yes), ("t == u", () => et == eu, yes), ("t == i", () => et == i, no), ("s == t", () => es == et, no), ("u == 1", () => eu == 1, no),
                         ("u != 1.5", () => eu != 1.5, yes), ("f == f", () => ef == ef, new[] { true, false, true }), ("f != f", () => ef != ef, second), ("(u == 1) | (i > 2)", () => (eu == 1) | (ei > 2), new[] { false, false, true }),
                         ("'b' < u", () => "b" < eu, yes), ("u > 'p'", () => eu > "p", new[] { true, true, false }), ("(u == 'rome') == (i == 2)", () => (eu == "rome") == (ei == 2), yes),
                     })
            {
                var r = np.evaluate(tree());
                r.typecode.Should().Be(NPTypeCode.Boolean);
                r.ToArray<bool>().Should().Equal(expected, "{0}", what);
            }

            np.evaluate(NDExpr.Where(eu == "rome", ei, 0)).ToArray<long>().Should().Equal(new long[] { 0, 2, 0 }, "np.where(u == 'rome', i, 0)");
            var table = np.evaluate(ec != ei);
            table.shape.Should().Equal(new long[] { 2, 3 }, "the shape of col != i");
            table.ToArray<bool>().Should().AllSatisfy(v => v.Should().BeTrue());
            np.evaluate(NDExpr.Sum(eu == ei)).GetInt64().Should().Be(0);
            np.evaluate(NDExpr.Input(0) == "rome", new[] { u }).ToArray<bool>().Should().Equal(second, "a positional leaf beside a string");
            np.evaluate(NDExpr.Input(0) == "rome", new[] { i }).ToArray<bool>().Should().Equal(no);

            foreach (var (what, tree, text) in new (string, Func<NDExpr>, string)[]
                     {
                         ("np.equal(i, 'rome')", () => NDExpr.Equal(ei, "rome"), "ufunc 'equal' did not contain a loop with signature matching types (<class 'numpy.dtypes.Int64DType'>, <class 'numpy.dtypes.StrDType'>) -> None"),
                         ("np.not_equal(u, i)", () => NDExpr.NotEqual(eu, ei), "ufunc 'not_equal' did not contain a loop with signature matching types (<class 'numpy.dtypes.StrDType'>, <class 'numpy.dtypes.Int64DType'>) -> None"),
                         ("2 < u", () => 2 < eu, "ufunc 'greater' did not contain a loop with signature matching types (<class 'numpy.dtypes.StrDType'>, <class 'numpy.dtypes._PyLongDType'>) -> None"),
                         ("'b' < i", () => "b" < ei, "ufunc 'greater' did not contain a loop with signature matching types (<class 'numpy.dtypes.Int64DType'>, <class 'numpy.dtypes.StrDType'>) -> None"),
                         ("'b' >= i", () => "b" >= ei, "ufunc 'less_equal' did not contain a loop with signature matching types (<class 'numpy.dtypes.Int64DType'>, <class 'numpy.dtypes.StrDType'>) -> None"),
                         // The operator and the function side by side: one expression has both answers.
                         ("(i == 'rome') | np.equal(i, 'rome')", () => (ei == "rome") | NDExpr.Equal(ei, "rome"), "ufunc 'equal' did not contain a loop with signature matching types (<class 'numpy.dtypes.Int64DType'>, <class 'numpy.dtypes.StrDType'>) -> None"),
                     })
                FluentActions.Invoking(() => np.evaluate(tree())).Should().Throw<TypeError>("{0} has no loop", what).WithMessage(text);
            FluentActions.Invoking(() => np.evaluate(eu == i["0:2"])).Should().Throw<IncorrectShapeException>().WithMessage("operands could not be broadcast together with shapes (3,) (2,) ");
        }

        /// <summary>
        ///     Two nodes are told apart by <see cref="object.Equals(object)"/> and by the tables that use it, while <c>==</c> builds
        ///     a node even of an expression and itself. A null check is a pattern.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when identity and equality are mixed up.</exception>
        [NDScoped]
        [TestMethod]
        public void Identity_IsNotEquality()
        {
            NDArray a = np.array(new[] { 1, 2 });
            NDExpr x = NDExpr.Arr(a) + 1, y = NDExpr.Arr(a) + 1, nothing = null;
            x.Equals(x).Should().BeTrue();
            x.Equals(y).Should().BeFalse("two nodes, though equal in what they compute");
            x.Equals(null).Should().BeFalse();
            new HashSet<NDExpr> { x, y, x }.Should().HaveCount(2);
            (nothing is null).Should().BeTrue();
            np.evaluate(x == x).ToArray<bool>().Should().Equal(true, true);
            np.evaluate(x == y).ToArray<bool>().Should().Equal(true, true);
            np.evaluate(x != y).ToArray<bool>().Should().Equal(false, false);
        }

        // ---------------------------------------------------------------------
        // An expression where an array is expected
        // ---------------------------------------------------------------------

        /// <summary>
        ///     Where a function or an operator takes any array-like object, an expression is its value: np.asanyarray computes it,
        ///     and arithmetic with a masked array is masked arithmetic with that value, in both orders.
        /// </summary>
        /// <exception cref="Exception">The assertion framework's failure exception when a call refuses the expression or computes
        ///     something else.</exception>
        [NDScoped]
        [TestMethod]
        public void WhereAnArrayIsExpected_AnExpressionIsItsValue()
        {
            NDArray a = np.array(new[] { 1.0, 2, 3, 4 }), b = np.array(new[] { 4.0, 3, 0, 1 });
            NDExpr x = (NDExpr)a * 2;
            NDArray value = np.multiply(a, 2);
            object boxed = x;
            np.asanyarray(boxed).ToArray<double>().Should().Equal(2, 4, 6, 8);
            np.asanyarray(boxed, np.int32).ToArray<int>().Should().Equal(2, 4, 6, 8);
            (b + boxed).ToArray<double>().Should().Equal(6, 7, 6, 9);
            np.asanyarray((object)((NDExpr)np.asmatrix(a) + 1)).Should().BeOfType<NDMatrix>("np.asanyarray keeps the class of what it computes");

            var ma = np.ma.array(b, mask: np.array(new[] { false, true, false, false }));
            using var scope = new AssertionScope();
            foreach (var (what, fused, eager) in new (string, Func<NDMaskedArray>, Func<NDMaskedArray>)[]
                     {
                         ("x + ma", () => x + ma, () => value + ma), ("ma + x", () => ma + x, () => ma + value), ("x - ma", () => x - ma, () => value - ma), ("ma - x", () => ma - x, () => ma - value), ("x * ma", () => x * ma, () => value * ma), ("x / ma", () => x / ma, () => value / ma),
                         ("ma / x", () => ma / x, () => ma / value), ("x % ma", () => x % ma, () => value % ma), ("x < ma", () => x < ma, () => value < ma), ("ma >= x", () => ma >= x, () => ma >= value), ("(x > 4) & (ma > 0)", () => (x > 4) & (ma > 0), () => (value > 4) & (ma > 0)),
                     })
            {
                NDMaskedArray got = fused(), want = eager();
                got.ToString().Should().Be(want.ToString(), "{0}", what);
                Outcome(() => got.mask).Should().Be(Outcome(() => want.mask), "the mask of {0}", what);
                Outcome(() => got.data).Should().Be(Outcome(() => want.data), "the data of {0}", what);
            }
        }
    }
}
