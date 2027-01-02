#:package Microsoft.CodeAnalysis.CSharp@4.14.0
#:property TargetFramework=net10.0
#:property PublishAot=false

// Finds every CPU-dependent branch ("gate") in NumSharp.Core and the source lines of each of its outcomes, as JSON for
// reach.py, which joins them with per-CPU-profile line coverage to show which outcomes the oracle executes under which
// profile — and which no profile reaches.
//
// A gate is an if / ?: / switch whose condition (or a switch arm's pattern or when-clause) refers to a CPU PRIMITIVE —
//   an x86 / Arm intrinsic class's IsSupported (nested .X64 / .VL / ... included), Vector64/128/256/512's and Vector's
//   IsHardwareAccelerated, Vector<T>.Count, DirectILKernelGenerator.VectorBits / VectorBytes
// — or to a CAPABILITY derived from one: a field or property whose initializer / getter refers to a primitive or another
// capability, or a bool / int method of at most MaxDerivedStatements statements that does (found by fixed point over
// Roslyn's semantic model, so references resolve to exact symbols, never to a same-named member elsewhere). Larger methods
// are not followed: a long method that branches on the CPU somewhere inside is a set of gates of its own, not a capability.
//
// Outcomes and the lines that prove each ran (1-based):
//   if / else       "then" = the then-statement, "else" = the else-statement;
//   if, no else     "then", plus "else" = the NEXT statement of the enclosing block when the then-statement always leaves
//                   it (return / throw / break / continue / goto); otherwise no measurable "else" (line coverage cannot
//                   see a skipped block);
//   ?:              "then" / "else" when the branches start on different lines, otherwise one "same-line" outcome;
//   switch          one outcome per arm or section ("arm 512", "case 256:").
// A block's proof lines are the start lines of its statements (braces never get a coverage hit).
//
// Usage: dotnet run find_gates.cs -- [<NumSharp.Core dir> [<out.json>]]   (defaults: ../../src/NumSharp.Core, stdout)
// Parses with .NET 10's preprocessor symbols and binds against the installed .NET 10 reference pack: the framework the
// coverage runs on.

using System.Text.Json;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

const int MaxDerivedStatements = 8;

string scriptDir = AppContext.GetData("EntryPointFileDirectoryPath") as string ?? ".";
string root = Path.GetFullPath(args.Length > 0 ? args[0] : Path.Combine(scriptDir, "..", "..", "src", "NumSharp.Core"));
string? outPath = args.Length > 1 ? args[1] : null;

var parseOptions = new CSharpParseOptions(LanguageVersion.Preview, preprocessorSymbols: new[]
{
    "NET", "NETCOREAPP", "NET10_0", "NET10_0_OR_GREATER", "NET9_0_OR_GREATER", "NET8_0_OR_GREATER",
    "NET7_0_OR_GREATER", "NET6_0_OR_GREATER", "NET5_0_OR_GREATER", "NETCOREAPP3_1_OR_GREATER", "RELEASE",
});
string sep = Path.DirectorySeparatorChar.ToString();
var trees = Directory.EnumerateFiles(root, "*.cs", SearchOption.AllDirectories)
    .Where(f => !f.Contains(sep + "obj" + sep) && !f.Contains(sep + "bin" + sep))
    .Select(f => CSharpSyntaxTree.ParseText(File.ReadAllText(f), parseOptions, f))
    .ToList();

// The .NET 10 reference pack beside the running host (dotnet/shared/Microsoft.NETCore.App/<v> -> dotnet/packs/...).
string dotnetRoot = Path.GetFullPath(Path.Combine(System.Runtime.InteropServices.RuntimeEnvironment.GetRuntimeDirectory(), "..", "..", ".."));
string refDir = Directory.GetDirectories(Path.Combine(dotnetRoot, "packs", "Microsoft.NETCore.App.Ref"), "10.*")
    .OrderBy(d => d, StringComparer.Ordinal).Last();
refDir = Path.Combine(refDir, "ref", "net10.0");
var references = Directory.EnumerateFiles(refDir, "*.dll").Select(f => MetadataReference.CreateFromFile(f)).ToList();
var compilation = CSharpCompilation.Create("NumSharp", trees, references,
    new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary, allowUnsafe: true));
var models = trees.ToDictionary(t => t, t => compilation.GetSemanticModel(t));

// ---- primitives ---------------------------------------------------------------------------------------------------
// Whether a referenced symbol is a CPU primitive (the gate roots). s: the symbol a node binds to (null when Roslyn
// could not bind it). Returns true for an intrinsic class's IsSupported, a vector container's IsHardwareAccelerated,
// Vector<T>.Count and DirectILKernelGenerator.VectorBits / VectorBytes; compared on the ORIGINAL definition, so a
// generic instantiation counts as its definition.
bool IsPrimitive(ISymbol? s)
{
    if (s == null) return false;
    s = s.OriginalDefinition;
    string ns = s.ContainingType?.ContainingNamespace?.ToDisplayString() ?? "";
    string type = s.ContainingType?.Name ?? "";
    string outer = s.ContainingType?.ContainingType?.Name ?? "";
    return s switch
    {
        IPropertySymbol { Name: "IsSupported" } => ns is "System.Runtime.Intrinsics.X86" or "System.Runtime.Intrinsics.Arm",
        IPropertySymbol { Name: "IsHardwareAccelerated" } => (ns == "System.Runtime.Intrinsics" && type.StartsWith("Vector", StringComparison.Ordinal))
                                                             || (ns == "System.Numerics" && type == "Vector"),
        IPropertySymbol { Name: "Count" } => ns == "System.Numerics" && type == "Vector" && s.ContainingType!.IsGenericType,
        IFieldSymbol { Name: "VectorBits" or "VectorBytes" } => type == "DirectILKernelGenerator" || outer == "DirectILKernelGenerator",
        _ => false,
    };
}

// ---- capabilities, by fixed point ---------------------------------------------------------------------------------
var derived = new Dictionary<ISymbol, string>(SymbolEqualityComparer.Default); // symbol -> "file:line"

// The symbol a node binds to. m: its tree's semantic model; n: an identifier, member access, invocation or generic
// name. Returns the bound symbol, else the first candidate (an overload Roslyn could not pick without the missing
// generated code still names the right member), else null.
ISymbol? SymbolOf(SemanticModel m, SyntaxNode n)
{
    var info = m.GetSymbolInfo(n);
    return info.Symbol ?? info.CandidateSymbols.FirstOrDefault();
}

// The symbols a body refers to, computed once per body (the fixed point re-reads them every round).
var mentionCache = new Dictionary<SyntaxNode, List<ISymbol>>();
// Every symbol a body refers to, cached per body because the fixed point rereads each body every round.
// body: a member body, initializer or condition. Returns the original definitions of the bound symbols.
List<ISymbol> SymbolsIn(SyntaxNode body)
{
    if (mentionCache.TryGetValue(body, out var list)) return list;
    var m = models[body.SyntaxTree];
    list = new List<ISymbol>();
    foreach (var n in body.DescendantNodesAndSelf())
        if (n is IdentifierNameSyntax or MemberAccessExpressionSyntax or InvocationExpressionSyntax or GenericNameSyntax)
            if (SymbolOf(m, n) is { } s)
                list.Add(s.OriginalDefinition);
    return mentionCache[body] = list;
}

// Whether a body (or condition) refers to a primitive or an already-derived capability. body: the syntax, or null
// (false). The fixed point and the gate search both use it, so a capability found late reaches every gate.
bool Mentions(SyntaxNode? body) => body != null && SymbolsIn(body).Any(s => IsPrimitive(s) || derived.ContainsKey(s));

var candidates = new List<(ISymbol Symbol, SyntaxNode Body, SyntaxNode Decl)>();
foreach (var t in trees)
{
    var m = models[t];
    foreach (var d in t.GetRoot().DescendantNodes())
    {
        switch (d)
        {
            case VariableDeclaratorSyntax v when v.Parent?.Parent is FieldDeclarationSyntax && v.Initializer != null:
                if (m.GetDeclaredSymbol(v) is { } fs) candidates.Add((fs, v.Initializer, d));
                break;
            case PropertyDeclarationSyntax p:
            {
                SyntaxNode? body = (SyntaxNode?)p.ExpressionBody ?? p.Initializer;
                if (body == null && p.AccessorList?.Accessors.FirstOrDefault(a => a.Keyword.IsKind(SyntaxKind.GetKeyword)) is { } get)
                    body = (SyntaxNode?)get.Body ?? get.ExpressionBody;
                if (body != null && m.GetDeclaredSymbol(p) is { } ps) candidates.Add((ps, body, d));
                break;
            }
            case MethodDeclarationSyntax md when IsBoolOrInt(md.ReturnType) && Small(md.Body, md.ExpressionBody):
                if (m.GetDeclaredSymbol(md) is { } ms) candidates.Add((ms, (SyntaxNode?)md.ExpressionBody ?? md.Body!, d));
                break;
            case LocalFunctionStatementSyntax lf when IsBoolOrInt(lf.ReturnType) && Small(lf.Body, lf.ExpressionBody):
                if (m.GetDeclaredSymbol(lf) is { } ls) candidates.Add((ls, (SyntaxNode?)lf.ExpressionBody ?? lf.Body!, d));
                break;
        }
    }
}
for (bool grew = true; grew;)
{
    grew = false;
    foreach (var (sym, body, decl) in candidates)
    {
        if (derived.ContainsKey(sym) || IsPrimitive(sym)) continue;
        if (Mentions(body))
        {
            var pos = decl.GetLocation().GetLineSpan();
            derived[sym] = $"{Rel(pos.Path)}:{pos.StartLinePosition.Line + 1}";
            grew = true;
        }
    }
}

// Whether a declared type is bool or int: the capability shapes (a predicate, or a width such as VectorBits).
static bool IsBoolOrInt(TypeSyntax t)
    => t is PredefinedTypeSyntax p && (p.Keyword.IsKind(SyntaxKind.BoolKeyword) || p.Keyword.IsKind(SyntaxKind.IntKeyword));

// Whether a method is small enough to be a capability: expression-bodied, or at most MaxDerivedStatements statements.
// A long method that branches on the CPU inside is a set of gates of its own, not a predicate to follow.
static bool Small(BlockSyntax? body, ArrowExpressionClauseSyntax? arrow)
    => arrow != null || (body != null && body.DescendantNodes().OfType<StatementSyntax>().Count() <= MaxDerivedStatements);

// ---- gate sites ---------------------------------------------------------------------------------------------------
var gates = new List<object>();
foreach (var t in trees)
{
    string file = Rel(t.FilePath);
    foreach (var n in t.GetRoot().DescendantNodes())
    {
        switch (n)
        {
            case IfStatementSyntax ifs when Mentions(ifs.Condition):
            {
                var outcomes = new List<object> { Outcome("then", ifs.Statement) };
                if (ifs.Else != null)
                    outcomes.Add(Outcome("else", ifs.Else.Statement));
                else if (AlwaysLeaves(ifs.Statement) && NextStatement(ifs) is { } next)
                    outcomes.Add(Outcome("else", next));
                gates.Add(Gate(file, ifs, "if", ifs.Condition.ToString(), Primary(ifs.Condition), outcomes));
                break;
            }
            case ConditionalExpressionSyntax c when Mentions(c.Condition):
            {
                int lt = Line(c.WhenTrue), lf = Line(c.WhenFalse);
                var outcomes = lt != lf
                    ? new List<object> { Outcome("then", c.WhenTrue), Outcome("else", c.WhenFalse) }
                    : new List<object> { new { label = "same-line", first = lt, last = lt, lines = new[] { lt } } };
                gates.Add(Gate(file, c, "?:", c.Condition.ToString(), Primary(c.Condition), outcomes));
                break;
            }
            case SwitchExpressionSyntax s when Mentions(s.GoverningExpression) || s.Arms.Any(a => Mentions(a.Pattern) || Mentions(a.WhenClause)):
                gates.Add(Gate(file, s, "switch", s.GoverningExpression.ToString(),
                    Primary(s.GoverningExpression) || s.Arms.Any(a => Primary(a.WhenClause)),
                    s.Arms.Select(a => Outcome("arm " + a.Pattern + (a.WhenClause != null ? " " + a.WhenClause : ""), a.Expression)).ToList()));
                break;
            case SwitchStatementSyntax ss when Mentions(ss.Expression) || ss.Sections.Any(sec => sec.Labels.Any(l => Mentions(l))):
                gates.Add(Gate(file, ss, "switch", ss.Expression.ToString(), Primary(ss.Expression),
                    ss.Sections.Select(sec => (object)OutcomeOf(string.Join(" ", sec.Labels.Select(l => l.ToString().Trim())), sec.Statements)).ToList()));
                break;
        }
    }
}

var json = JsonSerializer.Serialize(new
{
    root = root.Replace('\\', '/'),
    derived = derived.OrderBy(kv => kv.Value, StringComparer.Ordinal)
        .ToDictionary(kv => kv.Key.ContainingType?.Name + "." + kv.Key.Name + "@" + kv.Value, kv => kv.Value),
    gates,
}, new JsonSerializerOptions { WriteIndented = true });
if (outPath == null) Console.WriteLine(json); else File.WriteAllText(outPath, json);
Console.Error.WriteLine($"{gates.Count} gate sites ({gates.Count(g => ((dynamic)g).primary)} direct), {derived.Count} derived capabilities, {trees.Count} files");

// ---- helpers ------------------------------------------------------------------------------------------------------
// A source path relative to NumSharp.Core with forward slashes (the key reach.py joins coverage on).
string Rel(string path) => Path.GetRelativePath(root, path).Replace('\\', '/');
// Whether a condition refers to a primitive DIRECTLY (reported as "primary"), not only through a capability.
bool Primary(SyntaxNode? n) => n != null && SymbolsIn(n).Any(IsPrimitive);
// The 1-based line a node starts on.
static int Line(SyntaxNode n) => n.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
// The 1-based line a node ends on.
static int LastLine(SyntaxNode n) => n.GetLocation().GetLineSpan().EndLinePosition.Line + 1;

// The lines whose coverage hit proves an outcome ran: a block's statement start lines (braces are never hit), or an
// expression's / statement's first line. n: the outcome's statement or expression. An empty block has none.
static int[] ProofLines(SyntaxNode n) => n switch
{
    BlockSyntax b when b.Statements.Count > 0 => b.Statements.Select(Line).Distinct().ToArray(),
    BlockSyntax => Array.Empty<int>(),
    _ => new[] { Line(n) },
};

// One outcome of a gate: its label, its first and last line and its proof lines. label: "then", "else", "arm ...".
static object Outcome(string label, SyntaxNode n)
    => new { label, first = Line(n), last = LastLine(n), lines = ProofLines(n) };

// One outcome made of a switch section's statements (an empty section has no proof lines and is not measurable).
static object OutcomeOf(string label, SyntaxList<StatementSyntax> statements)
    => statements.Count == 0
        ? new { label, first = 0, last = 0, lines = Array.Empty<int>() }
        : new { label, first = Line(statements[0]), last = LastLine(statements[statements.Count - 1]),
                lines = statements.Select(Line).Distinct().ToArray() };

// One gate record: file, line, kind (if / ?: / switch), whether its condition is primary, the condition text (cut at
// 200 characters for the report) and its outcomes.
static object Gate(string file, SyntaxNode n, string kind, string condition, bool primary, List<object> outcomes)
    => new { file, line = Line(n), kind, primary, condition = condition.Length > 200 ? condition[..200] + " ..." : condition, outcomes };

// Whether a statement always leaves the enclosing block (return / throw / break / continue / goto, or a block that
// ends with one): then the statement after an if-without-else is that gate's "else" outcome.
static bool AlwaysLeaves(StatementSyntax s) => s switch
{
    ReturnStatementSyntax or ThrowStatementSyntax or BreakStatementSyntax or ContinueStatementSyntax or GotoStatementSyntax => true,
    BlockSyntax b => b.Statements.Count > 0 && AlwaysLeaves(b.Statements[^1]),
    _ => false,
};

// The statement after s in its block or switch section, or null when s is the last one.
static StatementSyntax? NextStatement(StatementSyntax s) => s.Parent switch
{
    BlockSyntax b when b.Statements.IndexOf(s) is var i and >= 0 && i + 1 < b.Statements.Count => b.Statements[i + 1],
    SwitchSectionSyntax sec when sec.Statements.IndexOf(s) is var j and >= 0 && j + 1 < sec.Statements.Count => sec.Statements[j + 1],
    _ => null,
};
