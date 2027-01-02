using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Build.Analyzer
{
    /// <summary>
    ///     Which overload C# picks where np.* has one over arrays and one over expressions (np.expressions.cs): the one over arrays for every
    ///     call without an expression, as if there were no other, and the one that builds a node for a call with an expression.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///         The calls are made from the signatures in the assembly: every number of arguments by position, each optional one by name, and for
    ///         an argument every kind of value that C# converts to its type. An overload that C# finds better in one argument and worse in another
    ///         makes only the calls with both of them ambiguous (CS0121), and code written by hand has few of those:
    ///         <c>np.all(a, 0, true)</c> was one.
    ///     </para>
    ///     <para>
    ///         Compiled as C# 12, which is what a consumer on .NET 8 has: it knows no <c>[OverloadResolutionPriority]</c>, so an overload that
    ///         needs the attribute is an ambiguity here.
    ///     </para>
    /// </remarks>
    [TestClass]
    public class NpExpressionResolutionTests
    {
        /// <summary>What the arguments of the calls are, in a method that is compiled and never run.</summary>
        private const string Prelude = """
            using System;
            using NumSharp;
            using NumSharp.Generic;
            using NumSharp.Backends.Iteration;
            /// <summary>One statement per call, for the semantic model alone.</summary>
            static class Calls
            {
                /// <summary>Holds the calls; never run.</summary>
                /// <param name="x">An expression.</param><param name="a">An array.</param><param name="t">A typed one.</param><param name="m">A matrix.</param>
                /// <param name="ints">A C# array.</param><param name="grid">One of two dimensions.</param><param name="maybe">An axis or none.</param><param name="two">Two axes.</param>
                static void Run(NDExpr x, NDArray a, NDArray<double> t, NDMatrix m, int[] ints, double[,] grid, int? maybe, NDAxis two)
                {

            """;

        /// <summary>The values an argument over arrays is tried with: arrays of each static type, numbers, text and C# arrays.</summary>
        private static readonly string[] Arrays = { "a", "t", "m", "5", "2.5f", "2.5", "true", "(short)5", "3m", "'c'", "\"s\"", "ints", "grid", "null" };

        /// <summary>One call and what was asked of it.</summary>
        /// <param name="Code">The call.</param>
        /// <param name="HasExpression">Whether an expression is among its arguments.</param>
        private sealed record Call(string Code, bool HasExpression);

        /// <summary>A type as C# writes it, without the namespaces.</summary>
        /// <param name="type">The type.</param>
        /// <returns>For example <c>NDArray</c>, <c>int?</c> or <c>NDExpr[]</c>.</returns>
        private static string Name(ITypeSymbol type) => type.ToDisplayString(SymbolDisplayFormat.MinimallyQualifiedFormat);

        /// <summary>Whether a parameter takes an expression, or some of them.</summary>
        /// <param name="parameter">The parameter.</param>
        /// <returns>True for <c>NDExpr</c>, a type parameter that has to be one, and an array of expressions.</returns>
        private static bool IsExpression(IParameterSymbol parameter)
            => Name(parameter.Type) is "NDExpr" or "NDExpr[]" || parameter.Type is ITypeParameterSymbol type && type.ConstraintTypes.Any(c => Name(c) == "NDExpr");

        /// <summary>The values that a parameter is tried with. The first is the one the others of a call have while one is varied.</summary>
        /// <param name="parameter">The parameter.</param>
        /// <returns>Expressions of C#, <c>null</c> among them where the type has it; null for a type that has no values here: a new one
        ///     needs an entry (<see cref="Methods"/> says which).</returns>
        private static string[] Values(IParameterSymbol parameter)
        {
            string type = parameter.Type is ITypeParameterSymbol ? "TExpr" : Name(parameter.Type);
            return type switch
            {
                "NDArray" or "object" => Arrays,
                "NDArray[]" => new[] { "new[] { a, a }" },
                "object[]" => new[] { "new object[] { a, 1 }" },
                "(NDArray, NDArray)" or "(NDArray Quotient, NDArray Remainder)" => new[] { "(a, a)", "default" },
                "NDExpr" => new[] { "x", "x + 1" }.Concat(Arrays).ToArray(),
                "NDExpr[]" => new[] { "new[] { x, x }" },
                "TExpr" => new[] { "x", "x + 1" },
                "NDAxis?" => new[] { "two", "(0, 1)", "maybe", "0", "ints", "null" },
                "int[]" => new[] { "ints", "0", "null" },
                "int?" => new[] { "maybe", "0", "null" },
                "int" => new[] { "0", "(short)1" },
                "DType" => new[] { "np.float32", "typeof(float)", "null" },
                "bool" => new[] { "true" },
                "string" => new[] { "\"raise\"", "null" },
                "double" or "double?" or "float" => new[] { "2", "1.5f" },
                _ => null,
            };
        }

        /// <summary>The calls of one method: each number of arguments by position with one of them varied, and each optional one by name.</summary>
        /// <param name="method">The method, over arrays or over expressions.</param>
        /// <returns>The calls, some of them more than once.</returns>
        private static IEnumerable<Call> CallsOf(IMethodSymbol method)
        {
            string name = (method.ContainingType.Name == "np" ? "np." : "np.strings.") + method.Name;
            var parameters = method.Parameters;
            int[] operands = Enumerable.Range(0, parameters.Length).Where(i => IsExpression(parameters[i])).ToArray();
            int required = parameters.Count(p => !p.IsOptional);

            // Over expressions one of the arguments is an expression, each in its turn, and the others are what they may be: an array first.
            foreach (int expression in operands.Length == 0 ? new[] { -1 } : operands)
            {
                string[][] values = parameters.Select((p, i) => i == expression ? Values(p).Take(1).ToArray() : Values(p).Where(v => operands.Length == 0 || Name(p.Type) != "NDExpr" || !v.StartsWith('x')).ToArray()).ToArray();
                for (int count = Math.Max(required, expression + 1); count <= parameters.Length; count++)
                {
                    for (int varied = 0; varied < count; varied++)
                        foreach (string value in values[varied])
                            yield return new Call($"{name}({string.Join(", ", Enumerable.Range(0, count).Select(i => i == varied ? value : values[i][0]))})", expression >= 0);
                    // Every one that can be left out as a null: what stands before the argument one means.
                    yield return new Call($"{name}({string.Join(", ", Enumerable.Range(0, count).Select(i => i >= required && i != expression && values[i].Contains("null") ? "null" : values[i][0]))})", expression >= 0);
                }

                for (int named = required; named < parameters.Length; named++)
                    foreach (string value in values[named])
                    {
                        var arguments = Enumerable.Range(0, required).Select(i => values[i][0]).ToList();
                        if (expression >= required && expression != named)
                            arguments.Add($"@{parameters[expression].Name}: {values[expression][0]}");
                        arguments.Add($"@{parameters[named].Name}: {value}");
                        yield return new Call($"{name}({string.Join(", ", arguments)})", expression >= 0);
                    }
            }
        }

        /// <summary>Compiles calls and says which of them C# binds to another kind of overload than asked, or to none.</summary>
        /// <param name="calls">The calls.</param>
        /// <param name="checkedCalls">How many of them say something: a call over arrays that is an error anyway says nothing.</param>
        /// <returns>A line for each wrong one.</returns>
        private static List<string> Misbound(IReadOnlyList<Call> calls, out int checkedCalls)
        {
            var source = new StringBuilder(Prelude);
            foreach (var call in calls)
                source.Append("        { var r = ").Append(call.Code).Append("; }\n");
            var tree = CSharpSyntaxTree.ParseText(source.Append("    }\n}\n").ToString(), new CSharpParseOptions(LanguageVersion.CSharp12));
            var compilation = CSharpCompilation.Create("NpExpressionResolution", new[] { tree }, AnalyzerTestHarness.References, new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
            var model = compilation.GetSemanticModel(tree);
            var bound = tree.GetRoot().DescendantNodes().OfType<EqualsValueClauseSyntax>().Where(e => e.Parent?.Parent?.Parent?.Parent is BlockSyntax).Select(e => (InvocationExpressionSyntax)e.Value).ToList();
            Assert.AreEqual(calls.Count, bound.Count);
            // Each call has a line of its own.
            static int Line(Location location) => location.GetLineSpan().StartLinePosition.Line;
            var refusals = compilation.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error).ToLookup(d => Line(d.Location), d => $"{d.Id}: {d.GetMessage()}");

            var wrong = new List<string>();
            checkedCalls = 0;
            for (int i = 0; i < calls.Count; i++)
            {
                var info = model.GetSymbolInfo(bound[i]);
                bool isNode = info.Symbol is IMethodSymbol picked && picked.OriginalDefinition.Parameters.Any(IsExpression);
                // The refusal names the two overloads it cannot choose between: two over arrays (np.strings.add("a", "b", ...)) are no matter
                // of the expressions.
                string refusal = string.Join("; ", refusals[Line(bound[i].GetLocation())]);
                if (calls[i].HasExpression ? !isNode || refusal.Length > 0 : isNode || refusal.Contains("CS0121") && refusal.Contains("Expr"))
                    wrong.Add($"{calls[i].Code}: {(refusal.Length > 0 ? refusal : info.Symbol?.ToDisplayString())}");
                if (refusal.Length == 0)
                    checkedCalls++;
            }

            return wrong;
        }

        /// <summary>The functions with an overload over expressions, and all overloads of each.</summary>
        /// <returns>The methods of np and np.strings with such a name.</returns>
        /// <exception cref="AssertFailedException">One has a parameter whose type <see cref="Values"/> does not know.</exception>
        private static List<IMethodSymbol> Methods()
        {
            var compilation = CSharpCompilation.Create("NpExpressionSignatures", references: AnalyzerTestHarness.References);
            var np = compilation.GetTypeByMetadataName("NumSharp.np")!;
            var methods = new[] { np, np.GetTypeMembers("strings").Single() }
                .SelectMany(type => type.GetMembers().OfType<IMethodSymbol>().Where(m => m is { MethodKind: MethodKind.Ordinary, DeclaredAccessibility: Accessibility.Public } && m.Name != "evaluate").GroupBy(m => m.Name))
                .Where(overloads => overloads.Any(m => m.Parameters.Any(IsExpression))).SelectMany(overloads => overloads).ToList();
            var unknown = methods.SelectMany(m => m.Parameters).Where(p => Values(p) is null).Select(p => $"{Name(p.Type)} ({p.ContainingSymbol.ToDisplayString()})").Distinct().ToList();
            Assert.AreEqual(0, unknown.Count, "no values for parameters of these types: " + string.Join("; ", unknown));
            return methods;
        }

        /// <summary>
        ///     No call without an expression means anything else, or nothing, because np.* has overloads over expressions.
        /// </summary>
        [TestMethod]
        public void ACallWithoutAnExpression_BindsAsIfThereWereNoOther()
        {
            var calls = Methods().Where(m => !m.Parameters.Any(IsExpression) && !m.IsGenericMethod).SelectMany(CallsOf).Distinct().ToList();
            var wrong = Misbound(calls, out int bound);
            Assert.AreEqual(0, wrong.Count, $"{wrong.Count} of {calls.Count} calls:\n" + string.Join("\n", wrong.Take(30)));
            Assert.IsTrue(bound > 10_000, $"only {bound} of {calls.Count} calls compile");
        }

        /// <summary>
        ///     A call with an expression in any place that has one builds a node, whatever the other arguments are.
        /// </summary>
        [TestMethod]
        public void ACallWithAnExpression_BuildsANode()
        {
            var calls = Methods().Where(m => m.Parameters.Any(IsExpression)).SelectMany(CallsOf).Distinct().ToList();
            var wrong = Misbound(calls, out int bound);
            Assert.AreEqual(0, wrong.Count, $"{wrong.Count} of {calls.Count} calls:\n" + string.Join("\n", wrong.Take(30)));
            Assert.IsTrue(bound > 5_000, $"only {bound} of {calls.Count} calls compile");
        }
    }
}
