using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using Microsoft.CodeAnalysis;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using NumSharp.Backends.Iteration;
using NumSharp.Build.Analyzer;

namespace NumSharp.Tests.Build.Analyzer
{
    /// <summary>
    ///     NDW032: arithmetic on arrays inside an expression, which C# computes before np.evaluate starts (a forgotten cast).
    /// </summary>
    /// <remarks>The pin of the finding, with the formulas of the review, is <c>NDExprOpenBugsTests</c>.</remarks>
    [TestClass]
    public class EagerOperandTests
    {
        /// <summary>The members that the snippets use.</summary>
        private const string Prelude = "using System;\nusing NumSharp;\nusing NumSharp.Generic;\nusing NumSharp.Backends.Iteration;\npublic static class T\n{\n" +
                                       "    static NDArray a, b, c, d, t; static NDArray<double> f; static NDMatrix m, n; static NDExpr x; static double s;\n    static NDExpr Mine(NDArray table) => x;\n";

        /// <summary>What a message quotes: the operation, then the same with its casts.</summary>
        private static readonly Regex Quotes = new("^'(?<code>.*?)' is computed into an array of its own .* casting an operand instead: '(?<corrected>.*?)'\\. If this array", RegexOptions.Singleline);

        /// <summary>Runs the analyzers over one member and keeps what NDW032 says.</summary>
        /// <param name="member">The member, compiled in a class with the names of <see cref="Prelude"/>.</param>
        /// <returns>The reports, in the order of the code.</returns>
        /// <exception cref="AssertFailedException">The member does not compile.</exception>
        private static async Task<List<(string Code, string Corrected, Diagnostic Diagnostic)>> Reports(string member)
        {
            var r = await AnalyzerTestHarness.RunAsync(Prelude + "    " + member + "\n}", "eager_operand.cs");
            Assert.IsTrue(r.CompileErrors.IsEmpty, $"{member}: must compile:\n{string.Join("\n", r.CompileErrors)}");
            return r.Ndw.Where(found => found.Id == "NDW032").OrderBy(found => found.Location.SourceSpan.Start).Select(found =>
            {
                var match = Quotes.Match(found.GetMessage());
                Assert.IsTrue(match.Success, "the message quotes the code and its correction: " + found.GetMessage());
                return (match.Groups["code"].Value, match.Groups["corrected"].Value, found);
            }).ToList();
        }

        /// <summary>
        ///     What runs too early is reported with the casts that make it a part of the expression. Written into the code, the correction
        ///     compiles and is reported no more.
        /// </summary>
        /// <param name="expression">The expression, of type NDExpr or NDArray.</param>
        /// <param name="corrections">For each report the correction it names.</param>
        /// <returns>The test's task.</returns>
        /// <exception cref="AssertFailedException">A report is missing, one is too many, or a correction does not hold.</exception>
        [DataTestMethod]
        [DataRow("np.evaluate(a * b + c)", "(NDExpr)a * b + c")]
        [DataRow("np.evaluate(a * b + c * d)", "(NDExpr)a * b + (NDExpr)c * d")]
        [DataRow("np.evaluate((NDExpr)a * b + c * d)", "(NDExpr)c * d")]
        [DataRow("np.evaluate(c * d - (NDExpr)a * b)", "(NDExpr)c * d")]
        [DataRow("np.evaluate((a + b) * c)", "((NDExpr)a + b) * c")]
        [DataRow("np.evaluate((NDExpr)(a * b) + c)", "(NDExpr)a * b")]
        [DataRow("np.evaluate(NDExpr.Sum(a * b))", "(NDExpr)a * b")]
        [DataRow("np.evaluate(NDExpr.Where(a > b, a, 0))", "(NDExpr)a > b")]
        [DataRow("np.evaluate(-a)", "-(NDExpr)a")]
        [DataRow("np.evaluate(2 * a)", "2 * (NDExpr)a")]
        [DataRow("np.evaluate(1 - -a * 2)", "1 - -(NDExpr)a * 2")]
        [DataRow("np.evaluate(a[\"1:\"] - a[\":-1\"])", "(NDExpr)a[\"1:\"] - a[\":-1\"]")]
        [DataRow("np.evaluate(np.arange(5) * 2)", "(NDExpr)np.arange(5) * 2")]
        [DataRow("np.evaluate(np.sqrt(a))", "np.sqrt((NDExpr)a)")]
        [DataRow("np.evaluate(np.sqrt(np.square(a) + np.square(b)))", "np.sqrt(np.square((NDExpr)a) + np.square((NDExpr)b))")]
        [DataRow("np.evaluate(x + np.maximum(0, a))", "np.maximum(0, (NDExpr)a)")]
        [DataRow("np.evaluate(np.where(a > 0, a, b) * x)", "np.where((NDExpr)a > 0, a, b)")]
        [DataRow("np.evaluate(np.equal(x, a * b))", "(NDExpr)a * b")]
        [DataRow("np.evaluate(np.take(a * 2, x))", "(NDExpr)a * 2")]
        [DataRow("np.evaluate(x * np.log(a) + np.exp(b))", "np.log((NDExpr)a)", "np.exp((NDExpr)b)")]
        [DataRow("np.evaluate(x + np.round(a, 1))", "np.round((NDExpr)a, 1)")]
        [DataRow("np.evaluate(x + np.angle(a, deg: true))", "np.angle((NDExpr)a, deg: true)")]
        [DataRow("np.evaluate(x + np.clip(a, max: 3))", "np.clip((NDExpr)a, max: 3)")]
        [DataRow("np.evaluate(x + np.astype(a, np.float32))", "np.astype((NDExpr)a, np.float32)")]
        [DataRow("np.evaluate(np.sqrt(2.0) * a + x)", "(NDExpr)np.sqrt(2.0) * a")]
        [DataRow("np.evaluate(np.power(s * a, 2) + x)", "np.power(s * (NDExpr)a, 2)")]
        [DataRow("np.evaluate(f * f + x)", "(NDExpr)f * f")]
        [DataRow("np.evaluate(x + np.sqrt(new[] { 1.0, 2 }))", "np.sqrt((NDExpr)new[] { 1.0, 2 })")]
        [DataRow("np.evaluate((x + a * b, x - a * b))", "(NDExpr)a * b", "(NDExpr)a * b")]
        [DataRow("np.evaluate(x + np.evaluate(a * b))", "(NDExpr)a * b")]
        [DataRow("np.evaluate(x, where: a > 0)")]
        [DataRow("np.evaluate(NDExpr.Mean(x, where: a > 0))", "(NDExpr)a > 0")]
        public async Task WhatRunsTooEarly_IsReportedWithItsCorrection(string expression, params string[] corrections)
        {
            var reports = await Reports($"static NDArray F() {{ var r = {expression}; return null; }}");
            CollectionAssert.AreEqual(corrections, reports.Select(found => found.Corrected).ToList(), expression);

            string corrected = expression;
            foreach (var (code, correction, _) in reports.Distinct())
            {
                StringAssert.Contains(corrected, code);
                corrected = corrected.Replace(code, correction);
            }

            Assert.AreEqual(0, (await Reports($"static NDArray F() {{ var r = {corrected}; return null; }}")).Count, $"{corrected} is one expression");
        }

        /// <summary>Every place an expression can be written in: a variable, a field, a property, a lambda, a local function, an argument.</summary>
        /// <param name="member">The member.</param>
        /// <returns>The test's task.</returns>
        /// <exception cref="AssertFailedException">It is not reported, or more than once.</exception>
        [DataTestMethod]
        [DataRow("static void F() { NDExpr e = a * b; }")]
        [DataRow("static NDExpr E = a * b;")]
        [DataRow("static NDExpr E => a * b;")]
        [DataRow("static NDExpr F() => a * b;")]
        [DataRow("static Func<NDExpr> F() => () => a * b;")]
        [DataRow("static NDExpr F() { return G(); NDExpr G() => a * b; }")]
        [DataRow("static void F() { Take(a * b); } static void Take(NDExpr e) { }")]
        [DataRow("static NDExpr F(bool on) => on ? x : a * b;")]
        [DataRow("static void F() { var all = new NDExpr[] { x, a * b }; }")]
        public async Task EveryPlaceOfAnExpression_IsLookedAt(string member)
            => CollectionAssert.AreEqual(new[] { "a * b" }, (await Reports(member)).Select(found => found.Code).ToList(), member);

        /// <summary>
        ///     What is meant, or loses nothing: arrays from variables, slices and creation functions; a function of plain numbers; one that
        ///     np.evaluate runs as a statement of its own, or that has no node; a call with an argument that the node does not have, or that names
        ///     its operand as only the function over arrays does (a cast there would not compile); the product of matrices; and arithmetic that no
        ///     expression reads.
        /// </summary>
        /// <param name="member">The member.</param>
        /// <returns>The test's task.</returns>
        /// <exception cref="AssertFailedException">Something is reported.</exception>
        [DataTestMethod]
        [DataRow("static NDArray F() => np.evaluate((NDExpr)a * b + c);")]
        [DataRow("static NDArray F() => np.evaluate(x * b[\"1:\"] - a);")]
        [DataRow("static NDArray F() { var product = a * b; return np.evaluate((NDExpr)product + c * x); }")]
        [DataRow("static NDArray F() => np.evaluate(x - np.mean(a));")]
        [DataRow("static NDArray F() => np.evaluate(x * np.sqrt(2.0) / np.log(10));")]
        [DataRow("static NDArray F() => np.evaluate(x * np.exp(np.square(-0.5 * s)));")]
        [DataRow("static NDArray F() => np.evaluate(x + np.strings.str_len(a));")]
        [DataRow("static NDArray F() => np.evaluate(x * np.cumsum(a, 0));")]
        [DataRow("static NDArray F() => np.evaluate(x + np.arange(3) - np.zeros(3) - np.array(new[] { 1, 2, 3 }));")]
        [DataRow("static NDArray F() => np.evaluate(x + np.dot(a, b) - np.linalg.solve(a, b));")]
        [DataRow("static NDArray F() => np.evaluate(x + np.sqrt(b, @out: t));")]
        [DataRow("static NDArray F() => np.evaluate(x + np.add(a, b, t));")]
        [DataRow("static NDArray F() => np.evaluate(x + np.clip(a, 0, 1, t));")]
        [DataRow("static NDArray F() => np.evaluate(x + np.sqrt(b, dtype: np.float32));")]
        [DataRow("static NDArray F() => np.evaluate(x + np.exp(a: b));")]
        [DataRow("static NDArray F() => np.evaluate(x + np.astype(a, np.float32, true));")]
        [DataRow("static NDArray F() => np.evaluate((NDExpr)(m * n) + 1);")]
        [DataRow("static NDArray F() => np.evaluate(x + a.astype(np.float32));")]
        [DataRow("static NDArray F() => np.evaluate(x * NDExpr.Arr(a * b));")]
        [DataRow("static NDArray F() => np.evaluate(x + np.evaluate(NDExpr.Sum((NDExpr)a * b)));")]
        [DataRow("static NDArray F() => np.evaluate(Mine(a * b));")]
        [DataRow("static NDArray F() => np.sqrt(a * b + c);")]
        [DataRow("static NDArray F() => np.evaluate(x, @out: a);")]
        [DataRow("static NDArray F() => np.evaluate(NDExpr.Input(0) * 2, new[] { a * b });")]
        [DataRow("static string F() { string evaluate = \"a\" + \"b\"; return evaluate; }")]
        public async Task WhatIsMeant_IsNotReported(string member)
            => CollectionAssert.AreEqual(Array.Empty<string>(), (await Reports(member)).Select(found => found.Code).ToList(), member);

        /// <summary>
        ///     Every function of np that takes an expression, called over arrays inside one: it is reported when np.evaluate computes it element by
        ///     element, and not when it runs it over arrays, as the call does. The assembly is asked which is which, so a new function is held
        ///     to it.
        /// </summary>
        /// <returns>The test's task.</returns>
        /// <exception cref="AssertFailedException">A function is on the wrong side.</exception>
        [TestMethod]
        public async Task EveryFunction_IsOnItsSide()
        {
            var holds = typeof(NDExpr).GetMethod("Holds", BindingFlags.Instance | BindingFlags.NonPublic)!;
            object content = Enum.Parse(holds.GetParameters()[0].ParameterType, "ArrayFunction, Reduction");
            var array = np.array(new[] { 1.0, 2, 3 });
            NDExpr expression = array;
            var functions = new List<(string Call, bool IsElementwise)>();
            foreach (var overloads in typeof(np).GetMethods(BindingFlags.Public | BindingFlags.Static).GroupBy(m => m.Name))
            {
                // The node that the function builds, and a call over arrays with the arguments it cannot do without.
                var building = overloads.FirstOrDefault(m => m.ReturnType == typeof(NDExpr) && m.GetParameters().All(p => p.HasDefaultValue || p.ParameterType == typeof(NDExpr) || p.ParameterType.IsGenericParameter));
                var calling = overloads.FirstOrDefault(m => typeof(NDArray).IsAssignableFrom(m.ReturnType) && m.GetParameters().All(p => p.HasDefaultValue || p.ParameterType == typeof(NDArray)));
                if (building == null || calling == null || overloads.Key == "nan_to_num")   // generic for the sake of its copy=, though it has a kernel
                    continue;
                var method = building.IsGenericMethodDefinition ? building.MakeGenericMethod(typeof(NDExpr)) : building;
                var node = (NDExpr)method.Invoke(null, method.GetParameters().Select(p => p.HasDefaultValue ? p.DefaultValue : expression).ToArray())!;
                functions.Add(($"np.{overloads.Key}({string.Join(", ", calling.GetParameters().Where(p => !p.HasDefaultValue).Select(_ => "a"))})", !(bool)holds.Invoke(node, new[] { content })!));
            }

            Assert.IsTrue(functions.Count(f => f.IsElementwise) > 60 && functions.Count(f => !f.IsElementwise) > 25, $"{functions.Count} functions");
            var reported = (await Reports($"static void F() {{\n{string.Join("\n", functions.Select(f => $"        {{ NDExpr e = {f.Call}; }}"))}\n    }}")).Select(found => found.Code).ToList();
            CollectionAssert.AreEqual(functions.Where(f => f.IsElementwise).Select(f => f.Call).ToList(), reported);
        }

        /// <summary>The report is a warning, at the operation, on one line however the code is broken, and not longer for a longer formula.</summary>
        /// <returns>The test's task.</returns>
        /// <exception cref="AssertFailedException">The descriptor or a message is not as described.</exception>
        [TestMethod]
        public async Task TheMessage_FitsABuildLog()
        {
            var descriptor = new EagerOperandAnalyzer().SupportedDiagnostics.Single();
            Assert.AreEqual(DiagnosticSeverity.Warning, descriptor.DefaultSeverity, "the numbers are right, so it breaks no build");
            Assert.IsTrue(descriptor.IsEnabledByDefault);
            Assert.IsTrue(descriptor.HelpLinkUri.EndsWith("#ndw032", StringComparison.Ordinal), "its anchor on the build-compiler page");

            string sum = string.Join("\n            + ", Enumerable.Repeat("a * b", 30));
            var found = (await Reports($"static NDArray F() => np.evaluate({sum});")).Single();
            Assert.IsFalse(found.Diagnostic.GetMessage().Contains('\n'), "one line");
            Assert.IsTrue(found.Diagnostic.GetMessage().Length < 620, $"{found.Diagnostic.GetMessage().Length} characters");
            Assert.IsTrue(found.Code.StartsWith("a * b + a * b", StringComparison.Ordinal) && found.Code.EndsWith("...", StringComparison.Ordinal), found.Code);
            Assert.IsTrue(found.Corrected.StartsWith("(NDExpr)a * b + (NDExpr)a * b", StringComparison.Ordinal), found.Corrected);
            Assert.AreEqual(sum, found.Diagnostic.Location.SourceTree!.GetText().ToString(found.Diagnostic.Location.SourceSpan), "the position is the operation's");
        }

        /// <summary>An expression needs no name in the file: np.evaluate alone makes one of its argument.</summary>
        /// <returns>The test's task.</returns>
        /// <exception cref="AssertFailedException">It is not reported.</exception>
        [TestMethod]
        public async Task AFileThatNamesOnlyEvaluate_IsLookedAt()
        {
            var r = await AnalyzerTestHarness.RunAsync("using NumSharp;\nstatic class T { static NDArray F(NDArray a, NDArray b) => np.evaluate(a * b); }", "named_evaluate.cs");
            Assert.IsTrue(r.CompileErrors.IsEmpty, string.Join("\n", r.CompileErrors));
            Assert.AreEqual(1, r.Ndw.Count(d => d.Id == "NDW032"));
        }

        /// <summary>Generated code is left alone, and so is a project without NumSharp.</summary>
        /// <returns>The test's task.</returns>
        /// <exception cref="AssertFailedException">Something is reported.</exception>
        [TestMethod]
        public async Task GeneratedCodeAndOtherProjects_AreLeftAlone()
        {
            string code = Prelude + "    static NDArray F() => np.evaluate(a * b + c);\n}";
            Assert.AreEqual(1, (await AnalyzerTestHarness.RunAsync(code, "written.cs")).Ndw.Count(d => d.Id == "NDW032"), "the control");
            Assert.AreEqual(0, (await AnalyzerTestHarness.RunAsync("// <auto-generated/>\n" + code, "made.cs")).Ndw.Count(d => d.Id == "NDW032"));
            Assert.AreEqual(0, (await AnalyzerTestHarness.RunAsync(code, "made.g.cs")).Ndw.Count(d => d.Id == "NDW032"));
            Assert.AreEqual(0, (await AnalyzerTestHarness.RunAsync(code.Replace("    static NDArray F()", "#line hidden\n    static NDArray F()"), "template.cs")).Ndw.Count(d => d.Id == "NDW032"), "what a template engine wrote around the author's lines");
            const string Inside = "using NumSharp;\n#line default\nstatic class T\n{\n    static void F(NDArray a, NDArray b)\n    {\n#line hidden\n        np.evaluate(a * b);\n" +
                                  "#line default\n        np.evaluate(a + b);\n    }\n}";
            CollectionAssert.AreEqual(new[] { "a + b" }, (await AnalyzerTestHarness.RunAsync(Inside, "mixed.cs")).Ndw.Where(d => d.Id == "NDW032").Select(d => Quotes.Match(d.GetMessage()).Groups["code"].Value).ToList(),
                "and between them, inside one method");
            var without = await AnalyzerTestHarness.RunWithoutNumSharpAsync("class NDExpr { public static NDExpr operator *(NDExpr a, NDExpr b) => a; static NDExpr evaluate(NDExpr a) => a * a; }", "other.cs");
            Assert.AreEqual(0, without.Ndw.Length);
        }
    }
}
