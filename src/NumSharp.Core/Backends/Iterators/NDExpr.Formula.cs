using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Numerics;
using System.Reflection;
using System.Text;
using NumSharp.Backends.Kernels;
using NumSharp.Backends.Printing;
using NumSharp.Backends.Strings;

// =============================================================================
// NDExpr.Formula.cs — an expression prints the NumPy statement it stands for
// =============================================================================
//
// np.evaluate gives what the unfused NumPy statement gives, so the statement is the one text that says everything about an
// expression, and it can be run: paste it into Python, bind the names, and NumPy's answer is the reference.
//
//     (a0 - np.mean(a0, axis=1, keepdims=True)) / 2.5
//
//   NAMES      in0, in1 are NDExpr.Input(0), (1): the operands by position. a0, a1 are the arrays in the expression, in the order
//              the text comes to them. A 0-d array is written as the scalar it is read as, np.float64(0.5).
//   BRACKETS   where Python needs them to read the same tree back, and nowhere else. a + (b + c) keeps its own: another grouping
//              rounds differently.
//   OPERATORS  become functions where Python's would mean something else: np.add(1, 2) over numbers alone, which Python would add
//              itself, to a number that adopts another's dtype. When an array of the expression is a matrix or a chararray, whose
//              classes have operators of their own (a matrix's * is the matrix product), each is what it was written as: a0 * a1 or
//              np.multiply(a0, a1).
//   NUMBERS    are Python's: C#'s int, double, bool and Complex are nothing else. Its float and its short integers have a width that
//              a ufunc sees (NDExprTypeRules.PromoteUfunc): uint8 / 255f is float32, and so the text is a0 / np.float32(255.0). An
//              integer keeps its width only among numbers, where each is what it was written as: np.sqrt(np.int16(4)),
//              np.add(np.int8(3), 1). Beside a bool array, where the engine keeps it too, and for a float beside float16, whose
//              dtype it takes, there is no such text in NumPy.
//   A PART THAT SEVERAL OTHERS READ is written once and named, (t0 := a0 + a1) * t0. That is what an evaluation does (it is
//              computed once), and it keeps the text as long as the expression: written out at each reader a recurrence of 25
//              steps would be 33 million formulas long. Python evaluates left to right, as the text is written, so the name is
//              bound before it is read.
//   WHAT NUMPY DOES NOT HAVE prints as what it is: Decimal('1.10'), and a delegate by its name.
//
// Every node writes itself (WriteFormula), so a new one does not compile without a text.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    ///     How tightly a formula holds together in Python, loosest first: an operand that binds looser than its place asks for
    ///     goes in brackets.
    /// </summary>
    internal enum NDExprBinding : byte
    {
        /// <summary><c>&lt;</c>, <c>==</c>, ...: never beside one another, because Python reads <c>a &lt; b &lt; c</c> as a
        /// chain.</summary>
        Comparison,

        /// <summary><c>|</c>.</summary>
        Or,

        /// <summary><c>^</c>.</summary>
        Xor,

        /// <summary><c>&amp;</c>.</summary>
        And,

        /// <summary><c>&lt;&lt;</c>, <c>&gt;&gt;</c>.</summary>
        Shift,

        /// <summary><c>+</c>, <c>-</c>.</summary>
        Sum,

        /// <summary><c>*</c>, <c>/</c>, <c>//</c>, <c>%</c>.</summary>
        Product,

        /// <summary><c>-x</c>, <c>+x</c>, <c>~x</c>, and a negative number.</summary>
        Sign,

        /// <summary>A name, a number, a call: needs no brackets anywhere.</summary>
        Call,
    }

    /// <summary>What a C# number is written as, which depends on who reads it (the file header, NUMBERS).</summary>
    internal enum NDExprLiteralText : byte
    {
        /// <summary>Python's number: a value that adopts the dtype of its surroundings.</summary>
        Number,

        /// <summary>Beside an operand of a ufunc: a <c>float</c> with its dtype, <c>np.float32(0.1)</c>, all others as numbers.</summary>
        BesideAnOperand,

        /// <summary>Among numbers alone, whose C# types decide: a number that is not Python's own with its dtype, <c>np.int16(4)</c>.</summary>
        Typed,
    }

    public abstract partial class NDExpr
    {
        /// <summary>
        ///     The NumPy statement this expression stands for, for a log line, an exception or the debugger:
        ///     <c>np.sqrt(a0 * a0 + a1 * a1)</c>. It is Python, so NumPy's own answer is one paste away.
        /// </summary>
        /// <returns>The statement. <c>in0</c> is <c>NDExpr.Input(0)</c>; <c>a0</c>, <c>a1</c>, ... are the arrays in the expression in
        ///     the order the text comes to them, a 0-d one written as its value; a part that is read twice is written once and
        ///     named, <c>(t0 := a0 + a1) * t0</c>. A delegate and a <c>decimal</c>, which NumPy does not have, print as what they
        ///     are.</returns>
        /// <exception cref="InsufficientExecutionStackException">The expression is deeper than half a million levels.</exception>
        /// <remarks>Its length grows with the expression, and nothing is cut: a formula of 100,000 terms prints a megabyte. For the
        ///     identity of an expression use <see cref="AppendSignature"/>: two expressions over other arrays print alike.</remarks>
        public override string ToString() => NDExprFormula.Of(ExpandExtensions());

        /// <summary>How tightly this node's own text holds together.</summary>
        /// <param name="formula">The text it stands in, which decides between operators and functions.</param>
        /// <returns>The binding; a call's unless a node says otherwise.</returns>
        internal virtual NDExprBinding BindingIn(NDExprFormula formula) => NDExprBinding.Call;

        /// <summary>Writes this node as NumPy's operator or function of its operands.</summary>
        /// <param name="formula">Receives the text. An operand goes through <see cref="NDExprFormula.Operand"/> or an argument of a
        ///     call, never its own <see cref="WriteFormula"/>: that is what names a shared one and sets brackets.</param>
        internal virtual void WriteFormula(NDExprFormula formula) => formula.Argument(Definition);

        /// <summary>What the text of this node reads: its operands, but for the reductions whose tree is a rewrite of the function
        /// they print as.</summary>
        /// <param name="into">Receives them.</param>
        internal virtual void FormulaOperands(List<NDExpr> into)
        {
            for (int i = 0; i < OperandCount; i++)
                into.Add(OperandAt(i));
        }
    }

    /// <summary>
    ///     Writes one expression as a NumPy statement (the file header). Made for one text and thrown away.
    /// </summary>
    internal sealed class NDExprFormula
    {
        private readonly StringBuilder _text = new();

        /// <summary>The nodes that several others read, leaves aside.</summary>
        private readonly HashSet<NDExpr> _shared = new(ReferenceEqualityComparer.Instance);

        /// <summary>The names given so far to the shared nodes.</summary>
        private readonly Dictionary<NDExpr, int> _names = new(ReferenceEqualityComparer.Instance);

        /// <summary>The names given so far to the arrays.</summary>
        private readonly Dictionary<NDArray, int> _arrays = new(ReferenceEqualityComparer.Instance);

        /// <summary>Whether an array of the expression has a class with operators of its own, so that an operator and its function are
        /// two statements (the file header).</summary>
        private readonly bool _hasClass;

        /// <summary>An empty text.</summary>
        /// <param name="root">The expression it is for.</param>
        private NDExprFormula(NDExpr root) => _hasClass = root.Holds(NDExprContent.Subclass);

        /// <summary>The statement of an expression.</summary>
        /// <param name="root">The expression.</param>
        /// <returns>The text.</returns>
        /// <exception cref="InsufficientExecutionStackException">The expression is too deep even for the large stack.</exception>
        internal static string Of(NDExpr root) => NDExprStack.WithRoom(() =>
        {
            var formula = new NDExprFormula(root);
            formula.FindShared(root);
            if (root is ConstNode literal)
                formula.Write(literal.Text(AloneText(root)));
            else
                root.WriteFormula(formula);
            return formula._text.ToString();
        });

        /// <summary>Finds the nodes that the text would otherwise repeat. Walks with a list of its own, so depth costs nothing.</summary>
        /// <param name="root">The expression.</param>
        private void FindShared(NDExpr root)
        {
            var met = new HashSet<NDExpr>(ReferenceEqualityComparer.Instance);
            var open = new Stack<NDExpr>();
            var operands = new List<NDExpr>();
            open.Push(root);
            while (open.TryPop(out var node))
            {
                operands.Clear();
                node.FormulaOperands(operands);
                foreach (var operand in operands)
                {
                    if (met.Add(operand))
                        open.Push(operand);
                    else if (!operand.IsLeaf)
                        _shared.Add(operand);
                }
            }
        }

        /// <summary>Whether Python's operator would be another statement than a node is (the file header).</summary>
        /// <param name="node">A node that has an operator in Python.</param>
        /// <returns>True where the text has to call the function: over numbers alone, and beside an array with a class for a node that
        /// was not written as an operator.</returns>
        internal bool IsFunction(NDExpr node)
        {
            for (int i = 0; i < node.OperandCount; i++)
                if (node.OperandAt(i) is not ConstNode { IsPythonNumber: true })
                    return _hasClass && !node.IsOperator;
            return true;
        }

        /// <summary>What the numbers of a ufunc's operand list are written as.</summary>
        /// <param name="operands">The operands.</param>
        /// <returns>Beside an operand a number adopts its dtype, a <c>float</c> aside; numbers alone have their own.</returns>
        private static NDExprLiteralText AloneText(params NDExpr[] operands) => AreNumbers(operands) ? NDExprLiteralText.Typed : NDExprLiteralText.BesideAnOperand;

        /// <summary>What the numbers of a comparison are written as.</summary>
        /// <param name="left">The first operand.</param>
        /// <param name="right">The second operand.</param>
        /// <returns>Beside an operand Python's number, whatever type it was written in; two numbers have their own.</returns>
        internal static NDExprLiteralText ComparedText(NDExpr left, NDExpr right) => AreNumbers(left, right) ? NDExprLiteralText.Typed : NDExprLiteralText.Number;

        /// <summary>Whether operands are numbers alone.</summary>
        /// <param name="operands">The operands.</param>
        /// <returns>False when an array or anything computed is among them.</returns>
        private static bool AreNumbers(params NDExpr[] operands) => System.Array.TrueForAll(operands, operand => operand is ConstNode);

        /// <summary>Appends text as it stands.</summary>
        /// <param name="text">The text.</param>
        internal void Write(string text) => _text.Append(text);

        /// <summary>Writes an operand at a place that asks for a binding: itself, in brackets, or its name.</summary>
        /// <param name="node">The operand, or null for <c>None</c>.</param>
        /// <param name="atLeast">The loosest binding that needs no brackets there. A number needs none anywhere: a sign before it is
        ///     read with it, but before a point, where none is written (<see cref="CastNode"/>).</param>
        /// <param name="number">What it is written as if it is a number.</param>
        /// <exception cref="InsufficientExecutionStackException">This thread's stack is nearly full (<see cref="Of"/> starts over on a
        ///     larger one).</exception>
        internal void Operand(NDExpr node, NDExprBinding atLeast, NDExprLiteralText number = NDExprLiteralText.Number)
        {
            NDExprStack.Descend();
            if (node is null)
            {
                _text.Append("None");
                return;
            }

            if (node is ConstNode literal)
            {
                _text.Append(literal.Text(number));
                return;
            }

            if (_shared.Contains(node))
            {
                if (_names.TryGetValue(node, out int known))
                {
                    Name('t', known);
                    return;
                }

                // Named before it is written, so that the names count up as the text is read.
                int next = _names.Count;
                _names.Add(node, next);
                _text.Append('(');
                Name('t', next);
                _text.Append(" := ");
                node.WriteFormula(this);
                _text.Append(')');
                return;
            }

            bool brackets = node.BindingIn(this) < atLeast;
            if (brackets)
                _text.Append('(');
            node.WriteFormula(this);
            if (brackets)
                _text.Append(')');
        }

        /// <summary>Writes a binary operator, which groups from the left.</summary>
        /// <param name="left">The first operand; one that binds as tightly needs no brackets.</param>
        /// <param name="symbol">The operator.</param>
        /// <param name="right">The second operand; one that binds as tightly keeps its brackets, <c>a - (b - c)</c>.</param>
        /// <param name="binding">The operator's binding.</param>
        /// <exception cref="InsufficientExecutionStackException">See <see cref="Operand"/>.</exception>
        internal void Infix(NDExpr left, string symbol, NDExpr right, NDExprBinding binding)
        {
            // A comparison beside a comparison would be read as a chain on either side. It compares an array with Python's number,
            // whatever C# type that was written in (ComparisonNode's typing).
            bool isComparison = binding == NDExprBinding.Comparison;
            var number = isComparison ? ComparedText(left, right) : AloneText(left, right);
            Operand(left, isComparison ? binding + 1 : binding, number);
            _text.Append(' ').Append(symbol).Append(' ');
            Operand(right, binding + 1, number);
        }

        /// <summary>Writes the call of a ufunc that computes at the dtype its operands promote to.</summary>
        /// <param name="function">The function.</param>
        /// <param name="operands">The operands.</param>
        /// <exception cref="InsufficientExecutionStackException">See <see cref="Operand"/>.</exception>
        internal void Ufunc(string function, params NDExpr[] operands) => Items(function + "(", operands, ')', AloneText(operands));

        /// <summary>Writes a call to which a number is Python's: of np.where, np.clip or a delegate.</summary>
        /// <param name="function">The function.</param>
        /// <param name="arguments">The arguments; a null one is Python's <c>None</c>.</param>
        /// <exception cref="InsufficientExecutionStackException">See <see cref="Operand"/>.</exception>
        internal void Call(string function, params NDExpr[] arguments) => Call(function, NDExprLiteralText.Number, arguments);

        /// <summary>Writes a call.</summary>
        /// <param name="function">The function.</param>
        /// <param name="number">What a number among the arguments is written as.</param>
        /// <param name="arguments">The arguments; a null one is Python's <c>None</c>.</param>
        /// <exception cref="InsufficientExecutionStackException">See <see cref="Operand"/>.</exception>
        internal void Call(string function, NDExprLiteralText number, params NDExpr[] arguments) => Items(function + "(", arguments, ')', number);

        /// <summary>Writes a list of operands, <c>[a0, a1]</c>.</summary>
        /// <param name="nodes">The operands.</param>
        /// <exception cref="InsufficientExecutionStackException">See <see cref="Operand"/>.</exception>
        internal void List(NDExpr[] nodes) => Items("[", nodes, ']', NDExprLiteralText.Number);

        /// <summary>Writes operands with commas between them.</summary>
        /// <param name="open">What stands before the first.</param>
        /// <param name="nodes">The operands.</param>
        /// <param name="close">What stands behind the last.</param>
        /// <param name="number">What a number among them is written as.</param>
        /// <exception cref="InsufficientExecutionStackException">See <see cref="Operand"/>.</exception>
        private void Items(string open, NDExpr[] nodes, char close, NDExprLiteralText number)
        {
            _text.Append(open);
            for (int i = 0; i < nodes.Length; i++)
            {
                if (i > 0)
                    _text.Append(", ");
                Argument(nodes[i], number);
            }
            _text.Append(close);
        }

        /// <summary>Writes the operand of a function that reads it alone: of a reduction, of np.round.</summary>
        /// <param name="node">The operand.</param>
        /// <exception cref="InsufficientExecutionStackException">See <see cref="Operand"/>.</exception>
        internal void Alone(NDExpr node) => Argument(node, AloneText(node));

        /// <summary>Writes an operand where a comma or a bracket ends it.</summary>
        /// <param name="node">The operand, or null for <c>None</c>.</param>
        /// <param name="number">What it is written as if it is a number.</param>
        /// <exception cref="InsufficientExecutionStackException">See <see cref="Operand"/>.</exception>
        internal void Argument(NDExpr node, NDExprLiteralText number = NDExprLiteralText.Number)
        {
            if (node is null)
                _text.Append("None");
            else
                Operand(node, NDExprBinding.Comparison, number);
        }

        /// <summary>Writes a keyword argument with a text for a value: <c>, axis=0</c>.</summary>
        /// <param name="name">The keyword.</param>
        /// <param name="value">The value.</param>
        internal void Keyword(string name, string value) => _text.Append(", ").Append(name).Append('=').Append(value);

        /// <summary>Writes a keyword argument that is an operand, unless there is none.</summary>
        /// <param name="name">The keyword.</param>
        /// <param name="value">The operand, or null to write nothing.</param>
        /// <exception cref="InsufficientExecutionStackException">See <see cref="Operand"/>.</exception>
        /// <remarks>A number is Python's there: it is cast to the dtype the reduction runs in.</remarks>
        internal void Keyword(string name, NDExpr value)
        {
            if (value is null)
                return;
            _text.Append(", ").Append(name).Append('=');
            Argument(value);
        }

        /// <summary>Writes an array: its name, or for a 0-d one its value.</summary>
        /// <param name="array">The array.</param>
        /// <remarks>A 0-d array is a scalar to every formula, so its value says more than a name. One that cannot be read any more
        ///     (disposed) has a name like the others: a text must not fail.</remarks>
        internal void Array(NDArray array)
        {
            if (array.IsDisposed || array.ndim != 0)
            {
                if (!_arrays.TryGetValue(array, out int number))
                    _arrays.Add(array, number = _arrays.Count);
                Name('a', number);
                return;
            }

            _text.Append(Scalar(array.GetAtIndex(0), array.dtype));
        }

        /// <summary>Writes a name with its number.</summary>
        /// <param name="letter">The letter: <c>a</c> an array, <c>t</c> a part that is read twice.</param>
        /// <param name="number">The number.</param>
        private void Name(char letter, int number) => _text.Append(letter).Append(number.ToString(CultureInfo.InvariantCulture));

        /// <summary>The Python expression of a number.</summary>
        /// <param name="value">A float64.</param>
        /// <returns>The shortest text that reads back as it, or NumPy's name of what is no number.</returns>
        internal static string Number(double value)
            => double.IsNaN(value) ? "np.nan"
                : double.IsInfinity(value) ? value > 0 ? "np.inf" : "-np.inf"
                : ArrayFormatter.PythonFloatRepr(value, FloatKind.Double);

        /// <summary>The Python expression of a complex number.</summary>
        /// <param name="value">The number.</param>
        /// <returns><c>(1+2j)</c>, or <c>complex(-0.0, 1.0)</c> where the short form would lose a sign, a NaN or an infinity.</returns>
        internal static string Number(Complex value)
        {
            static bool Plain(double part) => double.IsFinite(part) && !(part == 0 && double.IsNegative(part));
            return Plain(value.Real) && Plain(value.Imaginary)
                ? ArrayFormatter.PythonComplexRepr(value)
                : $"complex({Number(value.Real)}, {Number(value.Imaginary)})";
        }

        /// <summary>The Python expression of a value that has a dtype of its own.</summary>
        /// <param name="value">The value, in the C# type of <paramref name="dtype"/>.</param>
        /// <param name="dtype">The dtype.</param>
        /// <returns>For example <c>np.float32(0.1)</c>, <c>np.True_</c>, <c>np.str_('abc')</c>.</returns>
        internal static string Scalar(object value, DType dtype)
        {
            // A NaN and an infinity are read from a text by the float types, and no other text makes one.
            static string Float(double number, string digits) => double.IsFinite(number) ? digits : $"'{digits}'";
            switch (value)
            {
                case bool b: return b ? "np.True_" : "np.False_";
                case decimal m: return Decimal(m);
                case string s: return Text("np.str_", PyRepr.Str(s), s.EnumerateRunes().Count());
                case byte[] s: return Text("np.bytes_", PyRepr.Bytes(s), s.Length);
                case Half h: return $"np.float16({Float((double)h, ArrayFormatter.PythonFloatRepr(h, FloatKind.Half))})";
                case float f: return $"np.float32({Float(f, ArrayFormatter.PythonFloatRepr(f, FloatKind.Single))})";
                case double d: return $"np.float64({Float(d, ArrayFormatter.PythonFloatRepr(d, FloatKind.Double))})";
                case Complex z: return $"np.complex128({Number(z)})";
                case char c: return string.Create(CultureInfo.InvariantCulture, $"np.uint16({(int)c})");
                case null: return Text(null, null, 0);   // StringDType's missing value
                default: return string.Create(CultureInfo.InvariantCulture, $"np.{dtype.typecode.AsNumpyDtypeName()}({value})");
            }

            // A text scalar is as wide as its text and never of StringDType, and both decide the dtype of what is made of it.
            string Text(string scalar, string text, int length)
            {
                if (dtype.VString is { } parameters)
                    return $"np.array({text ?? MissingValue(parameters)}, dtype={Dtype(dtype)})";
                bool isAsWide = dtype.itemsize == Math.Max(length, 1) * (value is string ? 4 : 1);
                return isAsWide ? $"{scalar}({text})" : $"np.array({text}, dtype={Dtype(dtype)})";
            }
        }

        /// <summary>A decimal, which NumPy has no dtype for.</summary>
        /// <param name="value">The value.</param>
        /// <returns><c>Decimal('1.10')</c>, Python's type of the same name.</returns>
        internal static string Decimal(decimal value) => string.Create(CultureInfo.InvariantCulture, $"Decimal('{value}')");

        /// <summary>The Python expression of a dtype.</summary>
        /// <param name="dtype">The dtype.</param>
        /// <returns><c>np.float32</c>, <c>np.dtype('&lt;U5')</c>, <c>np.dtypes.StringDType()</c>; <c>Decimal</c> for the dtype NumPy
        ///     does not have.</returns>
        internal static string Dtype(DType dtype)
        {
            if (dtype.VString is { } parameters)
            {
                string missing = parameters.HasNAObject ? "na_object=" + MissingValue(parameters) : "";
                string strict = parameters.coerce ? "" : "coerce=False";
                return $"np.dtypes.StringDType({missing}{(missing != "" && strict != "" ? ", " : "")}{strict})";
            }

            return dtype.typecode switch
            {
                NPTypeCode.Decimal => "Decimal",
                NPTypeCode.String => "np." + dtype.ToString(true),
                _ => "np." + dtype.typecode.AsNumpyDtypeName(),
            };
        }

        /// <summary>The Python expression of a StringDType's missing value.</summary>
        /// <param name="parameters">The dtype's parameters.</param>
        /// <returns><c>None</c>, <c>np.nan</c>, <c>'NA'</c>: the object's <c>repr()</c> but for a NaN, whose own is no name in
        ///     Python.</returns>
        private static string MissingValue(VStringParameters parameters) => parameters.na_object switch
        {
            double number => Number(number),
            float number => Number(number),
            var other => NDPyObject.Repr(other),
        };

        /// <summary>The name of a method as it is called.</summary>
        /// <param name="method">The method.</param>
        /// <returns><c>Math.Sqrt</c>; the plain name of a local function; <c>&lt;lambda&gt;</c>, Python's own word, for a lambda.</returns>
        internal static string Callee(MethodInfo method)
        {
            string name = method.Name;
            // The C# compiler names a lambda <Method>b__0_1 and a local function <Method>g__Name|0_1.
            if (name.StartsWith('<'))
            {
                int local = name.IndexOf(">g__", StringComparison.Ordinal), end = name.IndexOf('|');
                return local >= 0 && end > local + 4 ? name[(local + 4)..end] : "<lambda>";
            }
            return method.DeclaringType is { } type && !type.Name.StartsWith('<') ? $"{type.Name}.{name}" : name;
        }
    }

    // ---- the nodes ------------------------------------------------------------------------------------------------------------

    public sealed partial class InputNode
    {
        /// <inheritdoc/>
        internal override void WriteFormula(NDExprFormula formula)
            => formula.Write(string.Create(CultureInfo.InvariantCulture, $"in{_index}"));
    }

    public sealed partial class ArrayNode
    {
        /// <inheritdoc/>
        internal override void WriteFormula(NDExprFormula formula) => formula.Array(_array);
    }

    public sealed partial class ConstNode
    {
        /// <inheritdoc/>
        internal override void WriteFormula(NDExprFormula formula) => formula.Write(Text(NDExprLiteralText.Number));

        /// <summary>Whether it is a number of Python's own, which has operators and adopts a dtype. A half, a char and a decimal are
        /// scalars with one.</summary>
        internal bool IsPythonNumber => Shown.Kind is not (NDExprLiteralKind.Half or NDExprLiteralKind.Char or NDExprLiteralKind.Decimal);

        /// <summary>The number in Python.</summary>
        /// <param name="form">Whether its C# type shows.</param>
        /// <returns>The text.</returns>
        internal string Text(NDExprLiteralText form)
        {
            var value = Shown;
            // A half, a char and a decimal are written with their type below, wherever they stand.
            bool isTyped = form == NDExprLiteralText.Typed && IsPythonNumber && Own != NPTypeCode.Boolean && !NDArray.IsPythonsOwn(Own);
            if (isTyped || form == NDExprLiteralText.BesideAnOperand && Own == NPTypeCode.Single)
            {
                // Boxed one by one: in one expression a float would be widened to the double beside it.
                object typed = value.Kind switch
                {
                    NDExprLiteralKind.Float => (object)(float)value.AsDouble(),
                    NDExprLiteralKind.UInt64 => (object)(ulong)value.AsInt64(),
                    _ => (object)value.AsInt64(),
                };
                return NDExprFormula.Scalar(typed, Own);
            }

            return value.Kind switch
            {
                NDExprLiteralKind.Bool => value.AsBoolean() ? "True" : "False",
                NDExprLiteralKind.Float => NDExprFormula.Number(value.AsDouble()),
                NDExprLiteralKind.Complex => NDExprFormula.Number(value.AsComplex()),
                NDExprLiteralKind.Half => NDExprFormula.Scalar((Half)value.AsDouble(), NPTypeCode.Half),
                NDExprLiteralKind.Char => NDExprFormula.Scalar((char)value.AsInt64(), NPTypeCode.Char),
                NDExprLiteralKind.Decimal => NDExprFormula.Decimal(value.AsDecimal()),
                NDExprLiteralKind.UInt64 => ((ulong)value.AsInt64()).ToString(CultureInfo.InvariantCulture),
                _ => value.AsInt64().ToString(CultureInfo.InvariantCulture),
            };
        }
    }

    public sealed partial class BinaryNode
    {
        /// <summary>Python's operator of an operation, and its binding.</summary>
        /// <param name="op">The operation.</param>
        /// <returns>The operator, or null for one that is a function only. Power is: <c>a ** 0.5</c> is <c>np.sqrt(a)</c>, which is not
        ///     <c>np.power(a, 0.5)</c> for float16 and complex128, and <c>a ** 2</c> of bools is int8.</returns>
        private static (string Symbol, NDExprBinding Binding) Operator(BinaryOp op) => op switch
        {
            BinaryOp.Add => ("+", NDExprBinding.Sum),
            BinaryOp.Subtract => ("-", NDExprBinding.Sum),
            BinaryOp.Multiply => ("*", NDExprBinding.Product),
            BinaryOp.Divide => ("/", NDExprBinding.Product),
            BinaryOp.FloorDivide => ("//", NDExprBinding.Product),
            BinaryOp.Mod => ("%", NDExprBinding.Product),
            BinaryOp.BitwiseAnd => ("&", NDExprBinding.And),
            BinaryOp.BitwiseOr => ("|", NDExprBinding.Or),
            BinaryOp.BitwiseXor => ("^", NDExprBinding.Xor),
            BinaryOp.LeftShift => ("<<", NDExprBinding.Shift),
            BinaryOp.RightShift => (">>", NDExprBinding.Shift),
            _ => (null, NDExprBinding.Call),
        };

        /// <inheritdoc/>
        internal override NDExprBinding BindingIn(NDExprFormula formula)
            => formula.IsFunction(this) ? NDExprBinding.Call : Operator(_op).Binding;

        /// <inheritdoc/>
        internal override void WriteFormula(NDExprFormula formula)
        {
            var (symbol, binding) = Operator(_op);
            if (symbol is null || formula.IsFunction(this))
            {
                formula.Ufunc("np." + DefaultEngine.UfuncName(_op), _left, _right);
            }
            else
            {
                formula.Infix(_left, symbol, _right, binding);
            }
        }
    }

    public sealed partial class UnaryNode
    {
        /// <summary>Python's operator of the operation in a text.</summary>
        /// <param name="formula">The text.</param>
        /// <returns>The sign, or null where the operation is written as a function.</returns>
        private string SignIn(NDExprFormula formula) => formula.IsFunction(this)
            ? null
            : _op switch
            {
                UnaryOp.Negate => "-",
                UnaryOp.Positive => "+",
                UnaryOp.BitwiseNot => "~",
                _ => null,
            };

        /// <inheritdoc/>
        internal override NDExprBinding BindingIn(NDExprFormula formula) => SignIn(formula) is null ? NDExprBinding.Call : NDExprBinding.Sign;

        /// <inheritdoc/>
        internal override void WriteFormula(NDExprFormula formula)
        {
            if (SignIn(formula) is { } sign)
            {
                formula.Write(sign);
                formula.Operand(_child, NDExprBinding.Sign);
                return;
            }

            // The function's name where it is not its ufunc's, or the ufunc's name is not the operation's.
            formula.Ufunc("np." + _op switch
            {
                UnaryOp.Abs => "abs",
                UnaryOp.Round => "round",
                UnaryOp.BitwiseCount => "bitwise_count",
                _ => DefaultEngine.UfuncName(_op),
            }, _child);
        }
    }

    public sealed partial class CastNode
    {
        /// <inheritdoc/>
        /// <remarks>Python's numbers have no <c>astype</c>. <c>np.int8(300)</c> is no replacement: it raises, where a cast
        ///     wraps.</remarks>
        internal override void WriteFormula(NDExprFormula formula)
        {
            if (_child is ConstNode { IsPythonNumber: true })
                formula.Ufunc("np.asarray", _child);
            else
                formula.Operand(_child, NDExprBinding.Call);
            formula.Write($".astype({NDExprFormula.Dtype(_textTarget ?? _target)})");
        }
    }

    public sealed partial class RoundNode
    {
        /// <inheritdoc/>
        internal override void WriteFormula(NDExprFormula formula)
        {
            formula.Write("np.round(");
            formula.Alone(_child);
            formula.Write(string.Create(CultureInfo.InvariantCulture, $", {_decimals})"));
        }
    }

    public sealed partial class ComparisonNode
    {
        /// <summary>Whether it prints as a function. <c>np.equal</c> and <c>np.not_equal</c> refuse text beside numbers, where the
        /// operators answer, so the text has to keep them apart; the four orderings are the same either way.</summary>
        /// <param name="formula">The text it stands in.</param>
        /// <returns>True for a function.</returns>
        private bool IsFunctionIn(NDExprFormula formula)
            => formula.IsFunction(this) || _form == NDExprComparisonForm.Function && _op is ComparisonOp.Equal or ComparisonOp.NotEqual;

        /// <summary>Python's operator of a comparison.</summary>
        /// <param name="op">The comparison.</param>
        /// <returns>The operator.</returns>
        internal static string Symbol(ComparisonOp op) => op switch
        {
            ComparisonOp.Equal => "==",
            ComparisonOp.NotEqual => "!=",
            ComparisonOp.Less => "<",
            ComparisonOp.LessEqual => "<=",
            ComparisonOp.Greater => ">",
            _ => ">=",
        };

        /// <inheritdoc/>
        internal override NDExprBinding BindingIn(NDExprFormula formula) => IsFunctionIn(formula) ? NDExprBinding.Call : NDExprBinding.Comparison;

        /// <inheritdoc/>
        internal override void WriteFormula(NDExprFormula formula)
        {
            if (IsFunctionIn(formula))
                formula.Call("np." + UfuncName(_op), NDExprFormula.ComparedText(_left, _right), _left, _right);
            else
                formula.Infix(_left, Symbol(_op), _right, NDExprBinding.Comparison);
        }
    }

    public sealed partial class MinMaxNode
    {
        /// <inheritdoc/>
        internal override void WriteFormula(NDExprFormula formula) => formula.Ufunc(_isMin ? "np.minimum" : "np.maximum", _left, _right);
    }

    public sealed partial class WhereNode
    {
        /// <inheritdoc/>
        internal override void WriteFormula(NDExprFormula formula) => formula.Call("np.where", _cond, _a, _b);
    }

    public sealed partial class LogicalNode
    {
        /// <inheritdoc/>
        internal override void WriteFormula(NDExprFormula formula) => formula.Ufunc(_op switch
        {
            LogicalOp.And => "np.logical_and",
            LogicalOp.Or => "np.logical_or",
            _ => "np.logical_xor",
        }, _left, _right);
    }

    public sealed partial class ClipNode
    {
        /// <inheritdoc/>
        /// <remarks>An absent bound is Python's <c>None</c>, which is what np.clip takes for it. A number that is clipped has a dtype, that
        ///     of its C# type; one that is a bound is Python's.</remarks>
        internal override void WriteFormula(NDExprFormula formula)
        {
            formula.Write("np.clip(");
            formula.Argument(_x, NDExprLiteralText.Typed);
            formula.Write(", ");
            formula.Argument(_lo);
            formula.Write(", ");
            formula.Argument(_hi);
            formula.Write(")");
        }
    }

    public sealed partial class SelectNode
    {
        /// <inheritdoc/>
        internal override void WriteFormula(NDExprFormula formula)
        {
            formula.Write("np.select(");
            formula.List(_conditions);
            formula.Write(", ");
            formula.List(_choices);
            formula.Write(", ");
            formula.Argument(_default);
            formula.Write(")");
        }
    }

    public sealed partial class StringsNode
    {
        /// <inheritdoc/>
        /// <remarks>An absent start is NumPy's <c>0</c>; it is written only before an end.</remarks>
        internal override void WriteFormula(NDExprFormula formula)
        {
            formula.Write($"np.strings.{NumPyName}(");
            formula.Argument(_a);
            if (_sub is not null)
            {
                formula.Write(", ");
                formula.Argument(_sub);
            }
            formula.Keyword("start", _start);
            formula.Keyword("end", _end);
            formula.Write(")");
        }
    }

    public sealed partial class CallNode
    {
        /// <inheritdoc/>
        internal override void WriteFormula(NDExprFormula formula) => formula.Call(NDExprFormula.Callee(_method), _args);
    }

    public sealed partial class ReduceNode
    {
        /// <summary>NumPy's function: the reduction's own, or the one whose rewrite the tree is.</summary>
        private string FormulaFunction => IsCountNonzero ? "count_nonzero"
            : _args.IsAverage ? "average"
            : _nanFamily ? "nan" + NDExprReduceStage.FunctionName(_kind)
            : NDExprReduceStage.FunctionName(_kind);

        /// <inheritdoc/>
        /// <remarks>What the function is called on, not the truth test or the NaN replacement it is computed as.</remarks>
        internal override void FormulaOperands(List<NDExpr> into)
        {
            into.Add(StatementOperand);
            foreach (var argument in new[] { _args.Initial, _args.Where, _args.Mean })
                if (argument is not null)
                    into.Add(argument);
        }

        /// <inheritdoc/>
        /// <remarks>The keywords in the order of NumPy's signatures, and only those that were given.</remarks>
        internal override void WriteFormula(NDExprFormula formula)
        {
            formula.Write($"np.{FormulaFunction}(");
            formula.Alone(StatementOperand);
            if (_args.Axis is { } axis)
                formula.Keyword("axis", axis.ToString());
            if (_args.Dtype is { } dtype)
                formula.Keyword("dtype", NDExprFormula.Dtype(dtype));
            if (_args.Ddof != 0)
                formula.Keyword("ddof", _args.Ddof.ToString(CultureInfo.InvariantCulture));
            if (_args.Keepdims)
                formula.Keyword("keepdims", "True");
            formula.Keyword("initial", _args.Initial);
            formula.Keyword("where", _args.Where);
            formula.Keyword("mean", _args.Mean);
            if (_args.Correction is int correction)
                formula.Keyword("correction", correction.ToString(CultureInfo.InvariantCulture));
            formula.Write(")");
        }
    }

    public sealed partial class WeightedAverageNode
    {
        /// <inheritdoc/>
        internal override void WriteFormula(NDExprFormula formula)
        {
            formula.Write("np.average(");
            formula.Alone(_values);
            if (_axis is { } axis)
                formula.Keyword("axis", axis.ToString());
            formula.Keyword("weights", _weights);
            if (_keepdims)
                formula.Keyword("keepdims", "True");
            formula.Write(")");
        }
    }
}
