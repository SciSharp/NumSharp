// Roslyn is referenced for net10.0 only (NumSharp.Tests.csproj, beside KarpathyMicroGptTests). C#'s binding of these
// casts is a language rule, the same for a net8.0 consumer, so checking it once on net10.0 covers both.
#if NET10_0_OR_GREATER
using System;
using System.IO;
using System.Linq;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace NumSharp.Tests.Casting
{
    /// <summary>
    ///     The compile-time half of NDArray's explicit casts into C# arrays, checked by compiling consumer code against the
    ///     built NumSharp.dll with Roslyn: which casts compile, which operator each binds (the exact target beats
    ///     <c>(object[])</c>, which beats <c>(Array)</c>; a jagged cast deeper than 6 and a generic <c>(T[][])nd</c> bind
    ///     <c>(object[])</c> and a downcast, rank 7 and an unconstrained generic <c>(T[])nd</c> bind <c>(Array)</c> and a
    ///     downcast, a built-in conversion binds none), and which casts are ambiguous - every cast to a type that two or
    ///     more jagged targets convert into by array covariance is CS0457, while <c>(object[])nd</c> compiles because it
    ///     has its own operator.
    /// </summary>
    /// <remarks>
    ///     These are the statements the operators' XML documentation makes about C#'s binding, which no runtime test can
    ///     reach: a regression here (an operator added or removed) changes what consumer code compiles to.
    /// </remarks>
    [TestClass]
    public class ExplicitManagedArrayCastCompileTests
    {
        /// <summary>
        ///     Compiles a consumer class whose <c>Run</c> method returns <paramref name="castExpression"/> applied to an
        ///     NDArray parameter <c>nd</c>, beside three generic casts: an unconstrained <c>(T[])nd</c>, a <c>(T[][])nd</c>
        ///     and a class-constrained <c>(T[])nd</c>.
        /// </summary>
        /// <param name="castExpression">The cast, e.g. <c>(int[][])nd</c>.</param>
        /// <returns>The compilation (not emitted): read its errors with <see cref="Errors"/>, its binding with <see cref="Bound"/>.</returns>
        private static CSharpCompilation Compile(string castExpression)
        {
            // Cast 0 is Run's; casts 1-3 are the generic shapes: an unconstrained T[], a T[][] and a class-constrained T[].
            string source = "using System; using System.Collections; using System.Collections.Generic; using NumSharp;\n" +
                            "public static class Probe\n{\n" +
                            "    public static object Run(NDArray nd) => " + castExpression + ";\n" +
                            "    public static T[] Generic<T>(NDArray nd) => (T[])nd;\n" +
                            "    public static T[][] GenericJagged<T>(NDArray nd) => (T[][])nd;\n" +
                            "    public static T[] GenericClass<T>(NDArray nd) where T : class => (T[])nd;\n" +
                            "}\n";
            var parse = CSharpParseOptions.Default.WithLanguageVersion(LanguageVersion.Latest);
            // The shared framework the test host runs on plus NumSharp.Core: what a consumer project references.
            string framework = Path.GetDirectoryName(typeof(object).Assembly.Location)!;
            var references = ((string)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES")!).Split(Path.PathSeparator)
                .Where(path => string.Equals(Path.GetDirectoryName(path), framework, StringComparison.OrdinalIgnoreCase))
                .Append(typeof(NDArray).Assembly.Location)
                .Select(path => (MetadataReference)MetadataReference.CreateFromFile(path));
            return CSharpCompilation.Create("castprobe", new[] { CSharpSyntaxTree.ParseText(source, parse) }, references,
                new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        }

        /// <summary>The compilation's errors as <c>ID: message</c> lines.</summary>
        /// <param name="compilation">The compilation.</param>
        /// <returns>The errors (empty when it compiles).</returns>
        private static string[] Errors(CSharpCompilation compilation)
            => compilation.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error).Select(d => d.Id + ": " + d.GetMessage()).ToArray();

        /// <summary>The user-defined conversion operator a cast binds, and the cast's target type.</summary>
        /// <param name="compilation">The compilation.</param>
        /// <param name="index">
        ///     Which cast in source order: 0 is <c>Run</c>'s; 1 the unconstrained <c>(T[])nd</c>, 2 the <c>(T[][])nd</c>,
        ///     3 the class-constrained <c>(T[])nd</c>.
        /// </param>
        /// <returns>The operator (null for a built-in conversion) and the target type.</returns>
        /// <exception cref="ArgumentOutOfRangeException">The source has fewer than <paramref name="index"/> + 1 casts.</exception>
        /// <remarks>
        ///     The cast's explicit conversion is classified (<c>ClassifyConversion(..., isExplicitInSource: true)</c>) rather
        ///     than read through <c>GetSymbolInfo</c>, which names a user-defined operator only when it converts straight to
        ///     the target: the <c>(object[])</c> or <c>(Array)</c> operator followed by a downcast (depth 7, generics)
        ///     reports no symbol there.
        /// </remarks>
        private static (IMethodSymbol Operator, ITypeSymbol Target) Bound(CSharpCompilation compilation, int index)
        {
            var tree = compilation.SyntaxTrees.Single();
            var model = compilation.GetSemanticModel(tree);
            var cast = tree.GetRoot().DescendantNodes().OfType<CastExpressionSyntax>().ElementAt(index);
            ITypeSymbol target = model.GetTypeInfo(cast).Type;
            Conversion conversion = model.ClassifyConversion(cast.Expression, target, isExplicitInSource: true);
            return (conversion.IsUserDefined ? conversion.MethodSymbol : null, target);
        }

        /// <summary>
        ///     The casts the documentation says compile do compile, each binding the documented operator: an exact target
        ///     its own operator (every element type and shape kind, <c>object[]</c> and <c>(Array)</c> included); an array
        ///     of reference elements with no exact operator (a jagged cast deeper than 6, <c>(Exception[])</c>) the
        ///     <c>object[]</c> operator, the most specific candidate (and a downcast that fails at run time); rank 7 the
        ///     <c>(Array)</c> operator (a rectangular array is no <c>object[]</c>); <c>(IEnumerable&lt;int&gt;[])</c> the one
        ///     jagged operator that converts into it; a built-in conversion (<c>(IList)</c>, <c>(object)</c>) none; and the
        ///     generic shapes - an unconstrained <c>(T[])nd</c> the <c>(Array)</c> operator, a <c>(T[][])nd</c> and a
        ///     class-constrained <c>(T[])nd</c> the <c>object[]</c> one.
        /// </summary>
        /// <exception cref="AssertFailedException">A cast fails to compile or binds another operator.</exception>
        [TestMethod]
        public void TheDocumentedCasts_Compile_AndBindTheDocumentedOperator()
        {
            // (cast, the operator's return type: "exact" = the cast's own target, a display name, or null = no operator)
            var cases = new (string Cast, string Expected)[]
            {
                ("(int[])nd", "exact"), ("(int[][])nd", "exact"), ("(double[,,])nd", "exact"), ("(string[][])nd", "exact"),
                ("(string[,])nd", "exact"), ("(object[])nd", "exact"), ("(System.Numerics.Complex[][][][][][])nd", "exact"),
                ("(Half[,,,,,])nd", "exact"), ("(char[])nd", "exact"), ("(byte[][])nd", "exact"), ("(decimal[])nd", "exact"),
                ("(bool[,])nd", "exact"), ("(Array)nd", "exact"),
                ("(int[][][][][][][])nd", "object[]"),
                ("(string[][][][][][][])nd", "object[]"),
                ("(Exception[])nd", "object[]"),
                ("(int[,,,,,,])nd", "System.Array"),
                ("(IEnumerable<int>[])nd", "int[][]"),
                ("(IList)nd", null),
                ("(object)nd", null),
            };
            foreach (var (cast, expected) in cases)
            {
                var compilation = Compile(cast);
                Errors(compilation).Should().BeEmpty(cast);
                var (op, target) = Bound(compilation, 0);
                if (expected is null)
                {
                    op.Should().BeNull($"{cast} is a built-in conversion");
                    continue;
                }
                op.Should().NotBeNull(cast);
                if (expected == "exact")
                    SymbolEqualityComparer.Default.Equals(op.ReturnType, target).Should().BeTrue($"{cast} must bind its own operator, not {op}");
                else
                    op.ReturnType.ToDisplayString().Should().Be(expected, cast);
            }

            var generic = Compile("(int[])nd");
            Bound(generic, 1).Operator.ReturnType.ToDisplayString()
                .Should().Be("System.Array", "an unconstrained T[] may hold values, so only (Array) encompasses it");
            Bound(generic, 2).Operator.ReturnType.ToDisplayString()
                .Should().Be("object[]", "T[][] is an array of arrays, which converts to object[]: the more specific candidate");
            Bound(generic, 3).Operator.ReturnType.ToDisplayString()
                .Should().Be("object[]", "a class-constrained T[] converts to object[]");
        }

        /// <summary>
        ///     A cast to a type that two or more jagged targets convert into by array covariance is ambiguous (CS0457):
        ///     <c>Array[]</c>, <c>IList[]</c>, <c>ICloneable[]</c>, <c>IEnumerable[]</c>, <c>object[][]</c> - casts that
        ///     compiled before the operators and could never succeed.
        /// </summary>
        /// <exception cref="AssertFailedException">One of them compiles, or fails for another reason.</exception>
        [TestMethod]
        public void CovariantSupertypesOfTheJaggedTargets_AreAmbiguous()
        {
            foreach (string cast in new[] { "(Array[])nd", "(IList[])nd", "(ICloneable[])nd", "(IEnumerable[])nd", "(object[][])nd" })
                Errors(Compile(cast)).Should().Contain(e => e.StartsWith("CS0457", StringComparison.Ordinal), cast);
        }
    }
}
#endif
