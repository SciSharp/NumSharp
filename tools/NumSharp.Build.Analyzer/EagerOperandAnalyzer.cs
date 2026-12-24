using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.Linq;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Diagnostics;
using Microsoft.CodeAnalysis.Operations;

namespace NumSharp.Build.Analyzer
{
    /// <summary>
    ///     <b>NDW032 — a forgotten cast in front of an expression.</b> <c>np.evaluate</c> computes an <c>NDExpr</c> in one pass over its
    ///     arrays, without the temporaries of NumPy's statements. An <c>NDArray</c> converts to an <c>NDExpr</c> implicitly, so
    ///     <c>np.evaluate(a * b + c)</c> compiles as well as <c>np.evaluate((NDExpr)a * b + c)</c>, and gives the same numbers: but there C#
    ///     runs NDArray's own operators first, both temporaries are made, and np.evaluate receives a finished array to copy. Nothing at run
    ///     time shows it but the time.
    ///     <para>
    ///     Reported is an array that was computed for an expression alone: it is converted to one, or an operand of one of NDExpr's
    ///     operators, or an argument of a function that builds one, and it comes straight from an operator of <c>NDArray</c> or from an
    ///     <c>np</c> function that builds an expression when it is given one (<c>np.sqrt</c>, <c>np.where</c>). Such a function is known by its
    ///     overloads, so one that gets a node later is covered without a change here.
    ///     </para>
    ///     <para>
    ///     Not reported, because nothing is lost or it is meant: an array from a variable, a slice, a creation function; a function of plain
    ///     numbers (<c>x * np.sqrt(2.0)</c>), which is computed once for all elements; a function that np.evaluate runs as a statement of its own
    ///     anyway, which its overload over expressions tells by being generic (np.mean), or which is named here (np.cumsum), or one of
    ///     np.strings; a call with a keyword that the function has over arrays only (<c>out=</c>, <c>dtype=</c>), which a cast
    ///     would not compile with; the operators of a matrix, whose <c>*</c> no expression has;
    ///     <c>NDExpr.Arr</c>, which says that an array is meant, and an <c>np.evaluate</c> inside the expression, which says it as well.
    ///     </para>
    /// </summary>
    [DiagnosticAnalyzer(LanguageNames.CSharp)]
    public sealed class EagerOperandAnalyzer : DiagnosticAnalyzer
    {
        private const string HelpLink = "https://scisharp.github.io/NumSharp/docs/numsharp-build-compiler.html#ndw032";

        /// <summary>The longest piece of the caller's code that a message repeats; the build line has the position.</summary>
        private const int LongestQuote = 80;

        /// <summary>
        ///     NDW032. <c>{0}</c> is what runs too early, <c>{1}</c> the same text with the casts that make it an expression: the line can be
        ///     corrected from the message alone.
        /// </summary>
        internal static readonly DiagnosticDescriptor Nw032 = new DiagnosticDescriptor(
            "NDW032",
            "Arithmetic on arrays runs before the expression that it is written in",
            "'{0}' is computed into an array of its own before the expression is evaluated, so np.evaluate saves nothing of it: C# runs the " +
            "operators and functions of NDArray first and converts their result to an NDExpr. Make it a part of the expression by casting an " +
            "operand instead: '{1}'. If this array is meant to be computed by itself, assign it to a variable before the expression and use " +
            "that.",
            "NumSharp.Build",
            DiagnosticSeverity.Warning,
            isEnabledByDefault: true,
            description: "np.evaluate computes an NDExpr in one pass over its arrays. An NDArray converts to an NDExpr implicitly, so an operator " +
                         "or a function between two arrays compiles there too, but it runs before the conversion: np.evaluate(a * b + c) makes the " +
                         "two temporaries that the call is meant to avoid and then copies the result. One operand that is an NDExpr makes the " +
                         "whole operator one: (NDExpr)a * b + c, or an NDExpr variable, NDExpr x = a, from which a formula reads as it does in " +
                         "NumPy. Each product of a sum needs one of its own: (NDExpr)a * b + (NDExpr)c * d. A function of np takes an expression in " +
                         "the same way: np.sqrt((NDExpr)b). The result is the same either way. Not reported: an array from a variable, a slice, a " +
                         "function of plain numbers, a function that np.evaluate runs as a statement of its own (np.mean, np.cumsum), and a call with a keyword that the " +
                         "function has over arrays only (out=, dtype=).",
            helpLinkUri: HelpLink);

        /// <inheritdoc />
        public override ImmutableArray<DiagnosticDescriptor> SupportedDiagnostics { get; } = ImmutableArray.Create(Nw032);

        /// <summary>Registers the scan of every body in a file that mentions expressions.</summary>
        /// <param name="context">The analysis context Roslyn hands every analyzer once.</param>
        public override void Initialize(AnalysisContext context)
        {
            context.EnableConcurrentExecution();
            // Like the other analyzers: generated code is not analyzed, and CompilationFacts.Generated drops a report that lands in it.
            context.ConfigureGeneratedCodeAnalysis(GeneratedCodeAnalysisFlags.ReportDiagnostics);
            context.RegisterCompilationStartAction(start =>
            {
                var facts = CompilationFacts.Get(start.Compilation);
                // A project without NumSharp, or with one that predates the expressions.
                if (facts?.Known.NDExpr == null)
                    return;
                var scan = new Scan(facts);
                start.RegisterOperationBlockAction(scan.Block);
            });
        }

        /// <summary>The scan of one compilation: what it has learned about files and functions is shared by all bodies.</summary>
        /// <remarks>Used by several threads at a time; the two memos hold pure answers.</remarks>
        private sealed class Scan
        {
            /// <summary>The functions whose overload over expressions is not generic, though they are not computed element by element. Those over
            ///     whole arrays np.evaluate runs over arrays, as the call itself does; and whoever writes np.evaluate inside an expression asks for
            ///     that step by itself.</summary>
            private static readonly HashSet<string> OverWholeArrays = new HashSet<string>(StringComparer.Ordinal)
            {
                "cumsum", "cumprod", "nancumsum", "nancumprod", "isin", "trapezoid", "unwrap", "evaluate",
            };

            private readonly CompilationFacts _facts;
            private readonly INamedTypeSymbol _ndarray, _ndexpr, _np;

            /// <summary>Per file, whether an identifier in it can bring an expression in.</summary>
            private readonly ConcurrentDictionary<SyntaxTree, bool> _mentions = new ConcurrentDictionary<SyntaxTree, bool>();

            /// <summary>Per function of np, its elementwise overloads over expressions.</summary>
            private readonly ConcurrentDictionary<(INamedTypeSymbol Type, string Name), ImmutableArray<IMethodSymbol>> _nodes =
                new ConcurrentDictionary<(INamedTypeSymbol Type, string Name), ImmutableArray<IMethodSymbol>>();

            /// <summary>Stores the compilation's facts.</summary>
            /// <param name="facts">The facts, NDExpr among the known types.</param>
            internal Scan(CompilationFacts facts)
            {
                _facts = facts;
                _ndarray = facts.Known.NDArray;
                _ndexpr = facts.Known.NDExpr;
                _np = facts.Known.Np;
            }

            /// <summary>Looks through one body: of a method, an accessor or a field's initializer, with the lambdas in it.</summary>
            /// <param name="context">The body and the reporter.</param>
            internal void Block(OperationBlockAnalysisContext context)
            {
                foreach (var block in context.OperationBlocks)
                {
                    // Creating the operations of a body costs more than reading them, so a file without the words is not asked for them. (An
                    // expression can reach it nameless, through a method of the project that takes one: such a call is not looked at.)
                    if (!_mentions.GetOrAdd(block.Syntax.SyntaxTree, MentionsExpressions))
                        continue;
                    foreach (var operation in block.DescendantsAndSelf())
                        foreach (var array in ArraysInto(operation))
                            if (Made(array) is { } made)
                                Report(context, made);
                }
            }

            /// <summary>Whether a file names <c>NDExpr</c> or <c>evaluate</c>.</summary>
            /// <param name="tree">The file.</param>
            /// <returns>True when one of the two words is in its text.</returns>
            private static bool MentionsExpressions(SyntaxTree tree)
            {
                string text = tree.GetText().ToString();
                return text.IndexOf("NDExpr", StringComparison.Ordinal) >= 0 || text.IndexOf("evaluate", StringComparison.Ordinal) >= 0;
            }

            /// <summary>The arrays that become a part of an expression in an operation.</summary>
            /// <param name="operation">The operation.</param>
            /// <returns>What NDExpr's conversion from an array converts, written or not; an operand of its operators and an argument of a
            ///     function that gives an expression, where they take an array as it is. NDExpr.Arr says that an array is meant.</returns>
            private IEnumerable<IOperation> ArraysInto(IOperation operation)
            {
                switch (operation)
                {
                    case IConversionOperation { OperatorMethod: { Parameters.Length: 1 } method } conversion
                        when SymbolEqualityComparer.Default.Equals(conversion.Type, _ndexpr) && SymbolEqualityComparer.Default.Equals(method.Parameters[0].Type, _ndarray):
                        yield return conversion.Operand;
                        break;
                    case IBinaryOperation { OperatorMethod: { } method } binary when SymbolEqualityComparer.Default.Equals(method.ContainingType, _ndexpr):
                        if (IsArray(binary.LeftOperand.Type))
                            yield return binary.LeftOperand;
                        if (IsArray(binary.RightOperand.Type))
                            yield return binary.RightOperand;
                        break;
                    case IInvocationOperation { TargetMethod: { IsStatic: true } method } call
                        when SymbolEqualityComparer.Default.Equals(method.ReturnType, _ndexpr) && (SymbolEqualityComparer.Default.Equals(method.ContainingType, _ndexpr) && method.Name != "Arr" || IsOfNp(method)):
                        foreach (var argument in call.Arguments)
                            if (argument.Parameter is { } parameter && SymbolEqualityComparer.Default.Equals(parameter.Type, _ndarray))
                                yield return argument.Value;
                        break;
                }
            }

            /// <summary>The operation that computed an array for the expression that reads it.</summary>
            /// <param name="operand">The array.</param>
            /// <returns>The operator or the call; null for any other value.</returns>
            private IOperation Made(IOperation operand)
            {
                operand = Unconverted(operand);
                return RunsTooEarly(operand) ? operand : null;
            }

            /// <summary>A value as it was before the conversions that change nothing: an NDArray&lt;bool&gt; is an NDArray by one.</summary>
            /// <param name="value">The value.</param>
            /// <returns>The value; one that an operator converts, as a C# number becomes an array, is that conversion.</returns>
            private static IOperation Unconverted(IOperation value)
            {
                while (value is IConversionOperation { OperatorMethod: null } inner)
                    value = inner.Operand;
                return value;
            }

            /// <summary>Whether an operation computes for every element what an expression would compute on its way.</summary>
            /// <param name="operation">The operation.</param>
            /// <returns>False for one that no expression has, and for one over plain numbers alone: an expression wants <c>np.sqrt(2.0)</c>
            ///     computed once.</returns>
            private bool RunsTooEarly(IOperation operation)
                => IsOfAnExpression(operation) && OperandsOf(operation).Select(Unconverted).Any(operand => IsOfAnExpression(operand) ? RunsTooEarly(operand) : IsAnArray(operand));

            /// <summary>Whether an operand is an array, and not a number that C# has made one of.</summary>
            /// <param name="operand">The operand.</param>
            /// <returns>True for an array of NumSharp's and for a C# array.</returns>
            private bool IsAnArray(IOperation operand)
                => operand is IConversionOperation conversion ? conversion.Operand.Type is IArrayTypeSymbol or { SpecialType: SpecialType.System_Array } : IsArray(operand.Type);

            /// <summary>Whether an operation has a counterpart over expressions that is computed element by element.</summary>
            /// <param name="operation">The operation.</param>
            /// <returns>True for an operator of NDArray, and for a call of np that could be written over an expression
            ///     (<see cref="HasNode"/>).</returns>
            private bool IsOfAnExpression(IOperation operation) => operation switch
            {
                IBinaryOperation { OperatorMethod: { } method } => SymbolEqualityComparer.Default.Equals(method.ContainingType, _ndarray),
                IUnaryOperation { OperatorMethod: { } method } => SymbolEqualityComparer.Default.Equals(method.ContainingType, _ndarray),
                IInvocationOperation call => HasNode(call),
                _ => false,
            };

            /// <summary>Whether a method is np's, or of a class in it (np.strings).</summary>
            /// <param name="method">The method.</param>
            /// <returns>True for one of the two. Those of np.strings build nodes too, but each is a statement of its own.</returns>
            private bool IsOfNp(IMethodSymbol method)
                => _np != null && (SymbolEqualityComparer.Default.Equals(method.ContainingType, _np) || SymbolEqualityComparer.Default.Equals(method.ContainingType?.ContainingType, _np));

            /// <summary>Whether a call of a function of np would build a node of a kernel if an operand were an expression.</summary>
            /// <param name="call">The call, over arrays.</param>
            /// <returns>True when an overload of its name takes an <c>NDExpr</c> itself, and every argument that is written. Most functions that need
            ///     their operands whole take a type parameter instead, for the sake of C#'s overload resolution; the others are in
            ///     <see cref="OverWholeArrays"/>.</returns>
            private bool HasNode(IInvocationOperation call)
            {
                var method = call.TargetMethod;
                return method.IsStatic && SymbolEqualityComparer.Default.Equals(method.ContainingType, _np) && !OverWholeArrays.Contains(method.Name) && _nodes.GetOrAdd((method.ContainingType, method.Name), key => key.Type.GetMembers(key.Name).OfType<IMethodSymbol>()
                        .Where(m => !m.IsGenericMethod && m.Parameters.Any(p => SymbolEqualityComparer.Default.Equals(p.Type, _ndexpr))).ToImmutableArray())
                    .Any(node => call.Arguments.All(argument => IsTakenBy(node, argument)));
            }

            /// <summary>Whether an overload over expressions has a place for an argument of a call over arrays.</summary>
            /// <param name="node">The overload.</param>
            /// <param name="argument">The argument.</param>
            /// <returns>True for a parameter of the same name, for one at the same place when the argument has no name, and for a default value. An
            ///     <c>out=</c> has none, however it is written: at its place np.clip has another parameter there.</returns>
            private static bool IsTakenBy(IMethodSymbol node, IArgumentOperation argument)
                => argument.ArgumentKind != ArgumentKind.Explicit || !(argument.Parameter is { } parameter) || node.Parameters.Any(p => p.Name == parameter.Name)
                   || argument.Syntax is ArgumentSyntax { NameColon: null } && parameter.Name != "out" && parameter.Ordinal < node.Parameters.Length;

            /// <summary>Reports an operation that runs too early.</summary>
            /// <param name="context">The reporter.</param>
            /// <param name="made">The operation.</param>
            private void Report(OperationBlockAnalysisContext context, IOperation made)
            {
                var location = made.Syntax.GetLocation();
                if (_facts.Generated.IsInGeneratedCode(location, context.Options, context.CancellationToken))
                    return;
                var casts = new List<int>();
                PlacesOfCasts(made, casts);
                string code = made.Syntax.ToString(), corrected = code;
                // From the last to the first, so that a place stays where it is until its turn.
                foreach (int at in casts.OrderByDescending(at => at))
                    corrected = corrected.Insert(at - made.Syntax.SpanStart, "(NDExpr)");
                context.ReportDiagnostic(Diagnostic.Create(Nw032, location, Quote(code), Quote(corrected)));
            }

            /// <summary>Lists where a cast makes an operation, and every one inside it, a part of the expression.</summary>
            /// <param name="operation">The operation, one that <see cref="RunsTooEarly"/>: it has an array among its operands.</param>
            /// <param name="places">Receives the positions in the file.</param>
            /// <remarks>One operand that is an expression makes the operator one, and an operand that is computed itself needs a cast of its own
            ///     inside, or it would be an array still.</remarks>
            private void PlacesOfCasts(IOperation operation, List<int> places)
            {
                bool isExpression = false;
                IOperation first = null;
                foreach (var operand in OperandsOf(operation).Select(Unconverted))
                    if (RunsTooEarly(operand))
                    {
                        PlacesOfCasts(operand, places);
                        isExpression = true;
                    }
                    else if (IsAnArray(operand))
                        first ??= operand;

                if (!isExpression)
                    places.Add(first.Syntax.SpanStart);
            }

            /// <summary>What an operation computes with.</summary>
            /// <param name="operation">An operator or a call.</param>
            /// <returns>Its operands in the order in which they are written.</returns>
            private static IEnumerable<IOperation> OperandsOf(IOperation operation) => operation switch
            {
                IBinaryOperation binary => new[] { binary.LeftOperand, binary.RightOperand },
                IUnaryOperation unary => new[] { unary.Operand },
                IInvocationOperation call => call.Arguments.Where(a => a.ArgumentKind == ArgumentKind.Explicit).Select(a => a.Value),   // as they are evaluated
                _ => Array.Empty<IOperation>(),
            };

            /// <summary>Whether a type is an array of NumSharp's.</summary>
            /// <param name="type">The type.</param>
            /// <returns>True for NDArray and what derives from it.</returns>
            private bool IsArray(ITypeSymbol type)
            {
                for (var t = type; t != null; t = t.BaseType)
                    if (SymbolEqualityComparer.Default.Equals(t, _ndarray))
                        return true;
                return false;
            }

            /// <summary>A piece of code for a message: on one line, and not longer than a line.</summary>
            /// <param name="code">The code.</param>
            /// <returns>The text, cut where it is too long.</returns>
            private static string Quote(string code)
            {
                code = string.Join(" ", code.Split((char[])null, StringSplitOptions.RemoveEmptyEntries));
                return code.Length <= LongestQuote ? code : code.Substring(0, LongestQuote - 3) + "...";
            }
        }
    }
}
