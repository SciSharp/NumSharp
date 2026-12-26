#:project ../../../src/NumSharp.Core
#:property AssemblyName=NumSharp.DotNetRunScript
#:property PublishAot=false
#:property AllowUnsafeBlocks=true
#:property LangVersion=latest
#:property Nullable=disable

// =============================================================================
// replay.cs - replays gen.py's random NDExpr trees through np.evaluate.
//
// Each case runs on the DEFAULT route and is compared with NumPy's recorded answer (dtype, shape, bytes, the out
// operand's whole base buffer, the fresh result's layout). The same case then runs on every other internal route -
// NDExpr.ForceScalar, DisableTrivialLoop, DisableStreamingReduce, DisableDirectOp, positional operands,
// Compile().Evaluate, and a second evaluation of a rebuilt tree (the structural cache) - and each route is compared
// with the default one byte for byte: two routes that disagree are a bug whichever of them NumPy sides with.
//
// Run (from the repository root; Release, because a Debug build taints the hand-written kernels):
//   dotnet run -c Release test/oracle/ndexpr_tree_fuzz/replay.cs -- <cases.jsonl> <results.jsonl> [start]
//       [--only=<case id>] [--variants=scalar,notrivial,nostream,nodirect,positional,compiled,again]
//
// One JSON line per case goes to the results file, after a {"start": index, "id": ...} marker line: a case that ends
// the process (an access violation, a stack overflow) leaves its marker as the last line, and the sweep resumes with
// `start` = that index + 1. A case that runs past 30 seconds is written as HANG and the process exits with code 3.
// triage.py reads the results.
// =============================================================================
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading;
using NumSharp;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;
using NumSharp.Backends.Unmanaged;

/// <summary>An operand as gen.py describes it: a view (shape, element strides, element offset) of a base buffer.</summary>
public sealed class Desc
{
    /// <summary>The NumPy dtype name.</summary>
    public string dtype { get; set; }

    /// <summary>The view's shape.</summary>
    public long[] shape { get; set; }

    /// <summary>The view's strides, in elements.</summary>
    public long[] strides { get; set; }

    /// <summary>The view's first element, as an element index into the base buffer.</summary>
    public long offset { get; set; }

    /// <summary>The base buffer's length in elements.</summary>
    public long bufferSize { get; set; }

    /// <summary>The base buffer's bytes in hex.</summary>
    public string buffer { get; set; }

    /// <summary>False for a view NumPy holds read-only without a stride saying so (a same-shape broadcast).</summary>
    public bool? writeable { get; set; }

    /// <summary>For an out= operand that views another operand's base buffer: that operand's index.</summary>
    public int? aliasOf { get; set; }
}

/// <summary>A case's root reduction.</summary>
public sealed class Reduce
{
    /// <summary>The kind in the corpus grammar (sum, nanmean, argmax, average, ...).</summary>
    public string kind { get; set; }

    /// <summary>The axis, or null for the flat reduction.</summary>
    public int? axis { get; set; }

    /// <summary>NumPy's keepdims.</summary>
    public bool keepdims { get; set; }

    /// <summary>NumPy's ddof for var / std.</summary>
    public int? ddof { get; set; }

    /// <summary>For "average": the weights tree in the corpus grammar.</summary>
    public string weights { get; set; }
}

/// <summary>NumPy's result: the dtype name, the shape and the C-ordered bytes in hex.</summary>
public sealed class Expected
{
    /// <summary>The NumPy dtype name.</summary>
    public string dtype { get; set; }

    /// <summary>The result's shape.</summary>
    public long[] shape { get; set; }

    /// <summary>The result's elements in C order, in hex.</summary>
    public string buffer { get; set; }
}

/// <summary>NumPy's exception: the Python class name and its text.</summary>
public sealed class Err
{
    /// <summary>The Python exception class.</summary>
    public string type { get; set; }

    /// <summary><c>str(e)</c>.</summary>
    public string text { get; set; }
}

/// <summary>The layout of NumPy's fresh result.</summary>
public sealed class NpFlags
{
    /// <summary><c>flags.c_contiguous</c>.</summary>
    public bool c { get; set; }

    /// <summary><c>flags.f_contiguous</c>.</summary>
    public bool f { get; set; }
}

/// <summary>One case of gen.py (see its module docstring for the fields).</summary>
public sealed class Case
{
    /// <summary>The case id, <c>s&lt;seed&gt;/&lt;n&gt;</c>.</summary>
    public string id { get; set; }

    /// <summary>The tree in the corpus prefix grammar.</summary>
    public string expr { get; set; }

    /// <summary>The operands <c>in0</c>, <c>in1</c>, ... name.</summary>
    public Desc[] operands { get; set; }

    /// <summary>The root reduction, or null.</summary>
    public Reduce reduce { get; set; }

    /// <summary>The out= operand, or null.</summary>
    public Desc @out { get; set; }

    /// <summary>The where= mask, or null.</summary>
    public Desc where { get; set; }

    /// <summary>The dtype= keyword, or null.</summary>
    public string dtype { get; set; }

    /// <summary>The order= keyword, or null.</summary>
    public string order { get; set; }

    /// <summary>The casting= keyword, or null.</summary>
    public string casting { get; set; }

    /// <summary>NumPy's result, or null when NumPy raised.</summary>
    public Expected expected { get; set; }

    /// <summary>NumPy's exception, or null.</summary>
    public Err error { get; set; }

    /// <summary>The out operand's whole base buffer after NumPy's call, in hex.</summary>
    public string out_base { get; set; }

    /// <summary>For where= without out=: one byte per result element, nonzero where the element is defined.</summary>
    public string cmp_mask { get; set; }

    /// <summary>The layout of NumPy's fresh result (a computed, keyword-free tree only).</summary>
    public NpFlags np_flags { get; set; }
}

/// <summary>What one route produced: a result, or the exception it raised.</summary>
public sealed class Outcome
{
    /// <summary>The exception's CLR type name, or null when the route returned.</summary>
    public string ErrType;

    /// <summary>The exception's message.</summary>
    public string ErrText;

    /// <summary>The result's dtype under its NumPy name.</summary>
    public string Dtype;

    /// <summary>The result's shape.</summary>
    public long[] Shape;

    /// <summary>The result's elements in C order.</summary>
    public byte[] Bytes;

    /// <summary>The out operand's whole base buffer after the call, or null without out=.</summary>
    public byte[] OutBase;

    /// <summary>Whether a call with out= returned that very object.</summary>
    public bool ReturnedOut = true;

    /// <summary>The result's C-contiguity.</summary>
    public bool CContig;

    /// <summary>The result's F-contiguity.</summary>
    public bool FContig;
}

/// <summary>The replay driver (see the file header).</summary>
public static unsafe class Replay
{
    /// <summary>NumPy's <c>np.nan</c>: C#'s <see cref="double.NaN"/> has the sign bit set, which signbit and copysign read.</summary>
    private static readonly double PositiveNaN = BitConverter.Int64BitsToDouble(0x7FF8000000000000);

    /// <summary>The id of the case in flight, for the watchdog's HANG line.</summary>
    private static volatile string s_current = "";

    /// <summary>When the case in flight started (a <see cref="Stopwatch"/> timestamp), or 0 between cases.</summary>
    private static long s_caseStartTicks;

    /// <summary>The results file.</summary>
    private static StreamWriter s_results;

    /// <summary>Serializes the main thread and the watchdog on <see cref="s_results"/>.</summary>
    private static readonly object s_resultsLock = new object();

    /// <summary>Runs the sweep described in the file header.</summary>
    /// <param name="args"><c>cases.jsonl results.jsonl [start] [--only=id] [--variants=a,b]</c>.</param>
    /// <returns>0 when every case from <c>start</c> on was replayed; the process exits with 3 on a hung case.</returns>
    /// <exception cref="IndexOutOfRangeException">Fewer than two arguments.</exception>
    /// <exception cref="IOException">A file cannot be read or written.</exception>
    /// <exception cref="JsonException">A case line is not a case.</exception>
    public static int Main(string[] args)
    {
        string casesFile = args[0], resultsFile = args[1];
        int start = 0;
        string only = null;
        string[] variants = { "scalar", "notrivial", "nostream", "nodirect", "positional", "compiled", "again" };
        for (int i = 2; i < args.Length; i++)
        {
            if (args[i].StartsWith("--only=", StringComparison.Ordinal)) only = args[i].Substring(7);
            else if (args[i].StartsWith("--variants=", StringComparison.Ordinal))
                variants = args[i].Substring(11).Split(',', StringSplitOptions.RemoveEmptyEntries);
            else start = int.Parse(args[i], CultureInfo.InvariantCulture);
        }

        // A resumed sweep appends: the lines before `start` are the crashed run's.
        s_results = new StreamWriter(new FileStream(resultsFile, start > 0 ? FileMode.Append : FileMode.Create, FileAccess.Write, FileShare.Read));
        var watchdog = new Thread(() =>
        {
            while (true)
            {
                Thread.Sleep(1000);
                long t0 = Interlocked.Read(ref s_caseStartTicks);
                if (t0 != 0 && Stopwatch.GetElapsedTime(t0).TotalSeconds > 30)
                {
                    lock (s_resultsLock)
                    {
                        s_results.WriteLine(JsonSerializer.Serialize(new { id = s_current, cls = "HANG" }));
                        s_results.Flush();
                    }

                    // The hung kernel cannot be interrupted: leave, and let the caller resume after this case.
                    Environment.Exit(3);
                }
            }
        }) { IsBackground = true };
        watchdog.Start();

        var options = new JsonSerializerOptions { PropertyNameCaseInsensitive = true };
        int index = -1, ran = 0;
        foreach (var line in File.ReadLines(casesFile))
        {
            index++;
            if (index < start || line.Length == 0) continue;
            var c = JsonSerializer.Deserialize<Case>(line, options);
            if (only != null && c.id != only) continue;
            s_current = c.id;
            // The marker a process-fatal case leaves as the file's last line.
            lock (s_resultsLock)
            {
                s_results.WriteLine("{\"start\":" + index.ToString(CultureInfo.InvariantCulture) + ",\"id\":\"" + c.id + "\"}");
                s_results.Flush();
            }

            Interlocked.Exchange(ref s_caseStartTicks, Stopwatch.GetTimestamp());
            string json;
            try { json = RunCase(c, variants, only != null); }
            catch (Exception e)
            {
                // The replay's own failure (a descriptor it cannot build), never np.evaluate's: those are outcomes.
                json = JsonSerializer.Serialize(new { id = c.id, cls = "HARNESS", detail = e.GetType().Name + ": " + Cut(e.Message, 300) + " @ " + Cut(e.StackTrace, 400), expr = c.expr });
            }

            Interlocked.Exchange(ref s_caseStartTicks, 0);
            lock (s_resultsLock)
            {
                s_results.WriteLine(json);
                s_results.Flush();
            }

            if (only != null) Console.WriteLine(json);
            // The operands are unmanaged buffers released by finalizers: keep the backlog small.
            if (++ran % 100 == 0)
            {
                GC.Collect();
                GC.WaitForPendingFinalizers();
            }
        }

        s_results.Flush();
        Console.WriteLine($"done: ran {ran}");
        return 0;
    }

    /// <summary>The first <paramref name="n"/> characters of a text (an empty string for null).</summary>
    /// <param name="s">The text.</param>
    /// <param name="n">The limit.</param>
    /// <returns>The shortened text.</returns>
    private static string Cut(string s, int n) => s == null ? "" : (s.Length <= n ? s : s.Substring(0, n));

    /// <summary>Replays one case on every route and classifies it.</summary>
    /// <param name="c">The case.</param>
    /// <param name="variants">The routes to compare with the default one.</param>
    /// <param name="verbose">Whether to print the classification (the <c>--only</c> mode).</param>
    /// <returns>The case's result line: <c>cls</c> (ok, ok-nanbits, dtype, shape, value, zero-sign, nan-vs-num,
    /// ulp&lt;=2, ulp&lt;=16, ulp-big, layout, err-both, err-np-only, err-ns-only, ...), <c>detail</c>, and <c>vdiff</c>,
    /// the routes that differ from the default one.</returns>
    /// <exception cref="Exception">A descriptor the replay cannot build (reported as HARNESS by the caller).</exception>
    private static string RunCase(Case c, string[] variants, bool verbose)
    {
        var def = Execute(c, "default");
        var routeDiffs = new List<string>();
        foreach (var v in variants)
        {
            // Compile().Evaluate takes out= only; the streaming switch matters to reductions only.
            if (v == "compiled" && (c.where != null || c.dtype != null || c.order != null || c.casting != null)) continue;
            if (v == "nostream" && c.reduce == null) continue;
            Outcome o;
            try { o = Execute(c, v); }
            catch (Exception e)
            {
                routeDiffs.Add(v + ":HARNESS " + e.GetType().Name + " " + Cut(e.Message, 120));
                continue;
            }

            string d = SameOutcome(def, o, c);
            if (d != null) routeDiffs.Add(v + ":" + d);
        }

        string cls, detail = "";
        if (c.error != null)
        {
            if (def.ErrType != null)
            {
                cls = "err-both";
                detail = $"np={c.error.type}: {Cut(c.error.text, 160)} || ns={def.ErrType}: {Cut(def.ErrText, 160)}";
            }
            else
            {
                cls = "err-np-only";
                detail = $"np={c.error.type}: {Cut(c.error.text, 200)} || ns returned {def.Dtype}{ShapeText(def.Shape)}";
            }
        }
        else if (def.ErrType != null)
        {
            cls = "err-ns-only";
            detail = $"ns={def.ErrType}: {Cut(def.ErrText, 300)} || np returned {c.expected.dtype}{ShapeText(c.expected.shape)}";
        }
        else
        {
            (cls, detail) = CompareExpected(c, def);
        }

        if (verbose)
        {
            Console.WriteLine("expr: " + c.expr);
            Console.WriteLine("cls: " + cls + " | " + detail);
            foreach (var d in routeDiffs) Console.WriteLine("variant: " + d);
        }

        return JsonSerializer.Serialize(new
        {
            id = c.id, cls, detail, vdiff = routeDiffs.Count == 0 ? null : routeDiffs, expr = c.expr,
            ops = string.Join(" ", c.operands.Select(o => o.dtype + ShapeText(o.shape) + (o.shape.Length == 0 ? "" : LayoutTag(o)))),
            red = c.reduce == null ? null : $"{c.reduce.kind} ax={c.reduce.axis?.ToString(CultureInfo.InvariantCulture) ?? "None"} kd={c.reduce.keepdims} ddof={c.reduce.ddof}" + (c.reduce.weights != null ? " w=" + c.reduce.weights : ""),
            kw = (c.@out != null ? "out:" + c.@out.dtype + ShapeText(c.@out.shape) + (c.@out.aliasOf != null ? "@alias" + c.@out.aliasOf : "") + " " : "")
                 + (c.where != null ? "where" + ShapeText(c.where.shape) + " " : "") + (c.dtype != null ? "dtype:" + c.dtype + " " : "")
                 + (c.order != null ? "order:" + c.order + " " : "") + (c.casting != null ? "casting:" + c.casting : ""),
            exp = c.expected == null ? null : c.expected.dtype + ShapeText(c.expected.shape),
        });
    }

    /// <summary>A short tag for an operand's layout: empty for a C-contiguous view at offset 0.</summary>
    /// <param name="o">The operand.</param>
    /// <returns><c>{s=strides;o=offset}</c>, or an empty string.</returns>
    private static string LayoutTag(Desc o)
    {
        long acc = 1;
        bool contiguous = o.offset == 0;
        for (int d = o.shape.Length - 1; d >= 0; d--)
        {
            if (o.shape[d] != 1 && o.strides[d] != acc) contiguous = false;
            acc *= o.shape[d];
        }

        return contiguous ? "" : "{s=" + string.Join(",", o.strides) + ";o=" + o.offset + "}";
    }

    /// <summary>A shape as <c>(a,b,c)</c>.</summary>
    /// <param name="s">The shape, or null.</param>
    /// <returns>The text.</returns>
    private static string ShapeText(long[] s) => s == null ? "?" : "(" + string.Join(",", s) + ")";

    /// <summary>Runs one case on one route.</summary>
    /// <param name="c">The case.</param>
    /// <param name="variant">"default" or a route name.</param>
    /// <returns>The result, or the exception np.evaluate raised.</returns>
    /// <exception cref="Exception">A descriptor the replay cannot build.</exception>
    /// <remarks>Every route gets FRESH operands: a route with out= writes into them.</remarks>
    private static Outcome Execute(Case c, string variant)
    {
        var o = new Outcome();
        int n = c.operands.Length;
        var ops = new NDArray[n];
        var bases = new UnmanagedStorage[n];
        for (int i = 0; i < n; i++) (ops[i], bases[i]) = Reconstruct(c.operands[i], null);
        NDArray outArray = null;
        UnmanagedStorage outBase = null;
        if (c.@out != null)
        {
            UnmanagedStorage alias = c.@out.aliasOf is int k ? bases[k] : null;
            (outArray, outBase) = Reconstruct(c.@out, alias);
            // The same view as the aliased operand is the SAME object, as NumPy's in-place call passes it.
            if (c.@out.aliasOf is int k2 && SameView(c.@out, c.operands[k2])) outArray = ops[k2];
        }

        NDArray mask = null;
        if (c.where != null) (mask, _) = Reconstruct(c.where, null);

        bool positional = variant == "positional";
        // The route switches are [ThreadStatic]: set for this call, cleared in the finally below.
        NDExpr.ForceScalar = variant == "scalar";
        NDExpr.DisableTrivialLoop = variant == "notrivial";
        NDExpr.DisableStreamingReduce = variant == "nostream";
        NDExpr.DisableDirectOp = variant == "nodirect";
        try
        {
            NDArray r;
            // The positional route passes ONLY the operands the tree reads, renumbered: an unread positional operand
            // joins the broadcast, which is a question of its own and not one of route equivalence.
            int[] refs = positional ? Referenced(c) : null;
            NDArray[] positionalOps = positional ? refs.Select(i => ops[i]).ToArray() : null;
            var tree = BuildTree(c, ops, positional, refs);
            DType dtype = c.dtype != null ? (DType)TypeCodeOf(c.dtype) : null;
            char order = c.order != null ? c.order[0] : 'K';
            if (variant == "compiled")
            {
                r = tree.Compile().Evaluate(outArray);
            }
            else
            {
                r = np.evaluate(tree, positional ? positionalOps : null, @out: outArray, where: mask, dtype: dtype, casting: c.casting, order: order);
                if (variant == "again" && outArray is null)
                {
                    // A REBUILT tree of the same structure: the program comes from the structural cache.
                    r = np.evaluate(BuildTree(c, ops, positional, refs), null, @out: null, where: mask, dtype: dtype, casting: c.casting, order: order);
                }
            }

            o.Dtype = NumPyName(r.typecode);
            o.Shape = (long[])r.Shape.dimensions.Clone();
            o.Bytes = Gather(r);
            o.CContig = r.Shape.IsContiguous;
            o.FContig = r.Shape.IsFContiguous;
            if (outArray is not null)
            {
                o.ReturnedOut = ReferenceEquals(r, outArray);
                if (outBase != null) o.OutBase = RawBytes(outBase, c.@out);
            }
        }
        catch (Exception e)
        {
            o.ErrType = e.GetType().Name;
            o.ErrText = e.Message;
        }
        finally
        {
            NDExpr.ForceScalar = false;
            NDExpr.DisableTrivialLoop = false;
            NDExpr.DisableStreamingReduce = false;
            NDExpr.DisableDirectOp = false;
        }

        return o;
    }

    /// <summary>Whether two descriptors name the same view of one buffer.</summary>
    /// <param name="a">One descriptor.</param>
    /// <param name="b">The other.</param>
    /// <returns>True for equal dtype, shape, strides and offset.</returns>
    private static bool SameView(Desc a, Desc b)
        => a.offset == b.offset && a.shape.SequenceEqual(b.shape) && a.strides.SequenceEqual(b.strides) && a.dtype == b.dtype;

    /// <summary>Compares a route with the default route, NaN payloads included.</summary>
    /// <param name="a">The default route's outcome.</param>
    /// <param name="b">The other route's outcome.</param>
    /// <param name="c">The case (for the where= comparison mask).</param>
    /// <returns>Null when the routes agree, else what differs.</returns>
    private static string SameOutcome(Outcome a, Outcome b, Case c)
    {
        if ((a.ErrType == null) != (b.ErrType == null))
            return $"error-presence default={(a.ErrType ?? "ok")} variant={(b.ErrType ?? "ok")}: {Cut(b.ErrText ?? a.ErrText, 160)}";
        if (a.ErrType != null) return a.ErrType == b.ErrType ? null : $"error-type {a.ErrType} vs {b.ErrType}";
        if (a.Dtype != b.Dtype) return $"dtype {a.Dtype} vs {b.Dtype}";
        if (!a.Shape.SequenceEqual(b.Shape)) return $"shape {ShapeText(a.Shape)} vs {ShapeText(b.Shape)}";
        byte[] mask = c.cmp_mask != null ? Convert.FromHexString(c.cmp_mask) : null;
        var (cls, detail) = CompareBytes(a.Dtype, a.Bytes, b.Bytes, mask, strictNaN: true);
        if (cls != "ok") return cls + " " + detail;
        if (a.OutBase != null && b.OutBase != null && !a.OutBase.AsSpan().SequenceEqual(b.OutBase))
            return "out-base differs";
        return null;
    }

    /// <summary>Compares the default route with NumPy's answer.</summary>
    /// <param name="c">The case.</param>
    /// <param name="def">The default route's outcome (a result, not an exception).</param>
    /// <returns>The class and its detail.</returns>
    private static (string, string) CompareExpected(Case c, Outcome def)
    {
        var e = c.expected;
        if (def.Dtype != e.dtype) return ("dtype", $"np={e.dtype} ns={def.Dtype} shape np={ShapeText(e.shape)} ns={ShapeText(def.Shape)}");
        if (!def.Shape.SequenceEqual(e.shape)) return ("shape", $"np={ShapeText(e.shape)} ns={ShapeText(def.Shape)}");
        byte[] mask = c.cmp_mask != null ? Convert.FromHexString(c.cmp_mask) : null;
        var (cls, detail) = CompareBytes(e.dtype, Convert.FromHexString(e.buffer), def.Bytes, mask, strictNaN: false);
        if (cls != "ok") return (cls, detail);
        if (c.out_base != null && def.OutBase != null)
        {
            // The view's values agree; the WHOLE base buffer says whether anything outside the view was written.
            var expectedBase = Convert.FromHexString(c.out_base);
            if (!expectedBase.AsSpan().SequenceEqual(def.OutBase))
            {
                var (baseCls, baseDetail) = CompareBytes(c.@out.dtype, expectedBase, def.OutBase, null, strictNaN: false);
                if (baseCls != "ok") return ("outbase-" + baseCls, baseDetail);
            }
        }

        if (c.@out != null && !def.ReturnedOut) return ("not-out-object", "np.evaluate(out=) returned another object");
        if (c.np_flags != null && def.Bytes.Length > 0 && (def.CContig != c.np_flags.c || def.FContig != c.np_flags.f))
            return ("layout", $"np C={c.np_flags.c} F={c.np_flags.f} | ns C={def.CContig} F={def.FContig}");
        return ("ok", "");
    }

    /// <summary>Compares two C-ordered buffers of one dtype element by element.</summary>
    /// <param name="dtype">The NumPy dtype name.</param>
    /// <param name="expected">The reference bytes.</param>
    /// <param name="actual">The bytes under test.</param>
    /// <param name="mask">One byte per element, zero for an element to skip; or null.</param>
    /// <param name="strictNaN">True to count two NaNs of different bits as a difference (route against route); false to
    /// treat every NaN as equal (against NumPy, whose NaN payloads the oracle does not pin).</param>
    /// <returns>The class (ok, ok-nanbits, length, value, nan-vs-num, zero-sign, nan-bits, ulp&lt;=2, ulp&lt;=16, ulp-big)
    /// and a detail naming the first differing element.</returns>
    private static (string, string) CompareBytes(string dtype, byte[] expected, byte[] actual, byte[] mask, bool strictNaN)
    {
        if (expected.Length != actual.Length) return ("length", $"{expected.Length} vs {actual.Length}");
        if (mask == null && expected.AsSpan().SequenceEqual(actual)) return ("ok", "");
        int itemSize = ItemSize(dtype);
        long n = expected.Length / itemSize;
        long diffs = 0, first = -1, nanOnly = 0, zeroSign = 0, nanVsNumber = 0, maxUlp = 0;
        bool isFloat = dtype is "float16" or "float32" or "float64" or "complex128";
        for (long i = 0; i < n; i++)
        {
            if (mask != null && mask[i] == 0) continue;
            var a = expected.AsSpan((int)(i * itemSize), itemSize);
            var b = actual.AsSpan((int)(i * itemSize), itemSize);
            if (a.SequenceEqual(b)) continue;
            if (!isFloat)
            {
                diffs++;
                if (first < 0) first = i;
                continue;
            }

            int parts = dtype == "complex128" ? 2 : 1;
            int partSize = itemSize / parts;
            bool hard = false;
            for (int k = 0; k < parts; k++)
            {
                var pa = a.Slice(k * partSize, partSize);
                var pb = b.Slice(k * partSize, partSize);
                if (pa.SequenceEqual(pb)) continue;
                double da = ToDouble(pa), db = ToDouble(pb);
                if (double.IsNaN(da) && double.IsNaN(db))
                {
                    if (strictNaN) hard = true;
                    else nanOnly++;
                    continue;
                }

                hard = true;
                if (double.IsNaN(da) || double.IsNaN(db)) nanVsNumber++;
                else if (da == 0 && db == 0) zeroSign++;
                else maxUlp = System.Math.Max(maxUlp, UlpDistance(pa, pb));
            }

            if (hard)
            {
                diffs++;
                if (first < 0) first = i;
            }
        }

        if (diffs == 0) return nanOnly > 0 ? ("ok-nanbits", $"{nanOnly} NaN payload/sign diffs") : ("ok", "");
        string cls;
        if (!isFloat) cls = "value";
        else if (nanVsNumber > 0) cls = "nan-vs-num";
        else if (zeroSign > 0 && maxUlp == 0) cls = "zero-sign";
        else if (strictNaN && maxUlp == 0) cls = "nan-bits";
        else cls = maxUlp <= 2 ? "ulp<=2" : maxUlp <= 16 ? "ulp<=16" : "ulp-big";
        return (cls, $"{diffs}/{n} differ; first@{first}: np={Format(dtype, expected, first, itemSize)} ns={Format(dtype, actual, first, itemSize)}; maxUlp={maxUlp} zeroSign={zeroSign} nanVsNum={nanVsNumber}");
    }

    /// <summary>Reads a float16, float32 or float64 as a double.</summary>
    /// <param name="b">The element's bytes (2, 4 or 8).</param>
    /// <returns>The value.</returns>
    private static double ToDouble(ReadOnlySpan<byte> b)
        => b.Length == 2 ? (double)BitConverter.ToHalf(b) : b.Length == 4 ? BitConverter.ToSingle(b) : BitConverter.ToDouble(b);

    /// <summary>The distance between two floats of one width in units in the last place.</summary>
    /// <param name="a">One float's bytes.</param>
    /// <param name="b">The other's.</param>
    /// <returns>The number of representable values between them (saturating at <see cref="long.MaxValue"/>).</returns>
    private static long UlpDistance(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b)
    {
        if (a.Length == 2) return System.Math.Abs(Ordered(BitConverter.ToInt16(a), 15) - Ordered(BitConverter.ToInt16(b), 15));
        if (a.Length == 4) return System.Math.Abs(Ordered(BitConverter.ToInt32(a), 31) - Ordered(BitConverter.ToInt32(b), 31));
        long xa = BitConverter.ToInt64(a), xb = BitConverter.ToInt64(b);
        // sign-magnitude to two's complement, so the integers order like the floats
        xa = xa < 0 ? long.MinValue - xa : xa;
        xb = xb < 0 ? long.MinValue - xb : xb;
        var d = BigInteger.Abs((BigInteger)xa - xb);
        return d > long.MaxValue ? long.MaxValue : (long)d;
    }

    /// <summary>Maps a sign-magnitude float bit pattern to an integer that orders like the float.</summary>
    /// <param name="bits">The bit pattern, sign-extended.</param>
    /// <param name="signBit">The index of the sign bit.</param>
    /// <returns>The ordered integer.</returns>
    private static long Ordered(long bits, int signBit) => bits < 0 ? -(bits & ((1L << signBit) - 1)) : bits;

    /// <summary>One element as <c>value[hex]</c>.</summary>
    /// <param name="dtype">The NumPy dtype name.</param>
    /// <param name="buffer">The buffer.</param>
    /// <param name="i">The element index (negative: none).</param>
    /// <param name="itemSize">The element size in bytes.</param>
    /// <returns>The text.</returns>
    private static string Format(string dtype, byte[] buffer, long i, int itemSize)
    {
        if (i < 0) return "?";
        var s = buffer.AsSpan((int)(i * itemSize), itemSize);
        var inv = CultureInfo.InvariantCulture;
        string value = dtype switch
        {
            "bool" => (s[0] != 0).ToString(),
            "int8" => ((sbyte)s[0]).ToString(inv),
            "uint8" => s[0].ToString(inv),
            "int16" => BitConverter.ToInt16(s).ToString(inv),
            "uint16" => BitConverter.ToUInt16(s).ToString(inv),
            "int32" => BitConverter.ToInt32(s).ToString(inv),
            "uint32" => BitConverter.ToUInt32(s).ToString(inv),
            "int64" => BitConverter.ToInt64(s).ToString(inv),
            "uint64" => BitConverter.ToUInt64(s).ToString(inv),
            "float16" => ((double)BitConverter.ToHalf(s)).ToString("R", inv),
            "float32" => BitConverter.ToSingle(s).ToString("R", inv),
            "float64" => BitConverter.ToDouble(s).ToString("R", inv),
            "complex128" => "(" + BitConverter.ToDouble(s).ToString("R", inv) + "," + BitConverter.ToDouble(s.Slice(8)).ToString("R", inv) + ")",
            _ => "?",
        };
        return value + "[" + Convert.ToHexString(s) + "]";
    }

    /// <summary>The NumSharp type code of a NumPy dtype name.</summary>
    /// <param name="name">The dtype name.</param>
    /// <returns>The type code.</returns>
    /// <exception cref="NotSupportedException">A dtype the corpus does not carry.</exception>
    public static NPTypeCode TypeCodeOf(string name) => name switch
    {
        "bool" => NPTypeCode.Boolean, "int8" => NPTypeCode.SByte, "uint8" => NPTypeCode.Byte,
        "int16" => NPTypeCode.Int16, "uint16" => NPTypeCode.UInt16, "int32" => NPTypeCode.Int32,
        "uint32" => NPTypeCode.UInt32, "int64" => NPTypeCode.Int64, "uint64" => NPTypeCode.UInt64,
        "float16" => NPTypeCode.Half, "float32" => NPTypeCode.Single, "float64" => NPTypeCode.Double,
        "complex128" => NPTypeCode.Complex,
        _ => throw new NotSupportedException("dtype " + name),
    };

    /// <summary>The NumPy name of a NumSharp type code.</summary>
    /// <param name="tc">The type code.</param>
    /// <returns>The dtype name (the enum's own name for a code NumPy has none for).</returns>
    private static string NumPyName(NPTypeCode tc) => tc switch
    {
        NPTypeCode.Boolean => "bool", NPTypeCode.SByte => "int8", NPTypeCode.Byte => "uint8",
        NPTypeCode.Int16 => "int16", NPTypeCode.UInt16 => "uint16", NPTypeCode.Int32 => "int32",
        NPTypeCode.UInt32 => "uint32", NPTypeCode.Int64 => "int64", NPTypeCode.UInt64 => "uint64",
        NPTypeCode.Half => "float16", NPTypeCode.Single => "float32", NPTypeCode.Double => "float64",
        NPTypeCode.Complex => "complex128", NPTypeCode.Char => "char", NPTypeCode.Decimal => "decimal",
        _ => tc.ToString(),
    };

    /// <summary>The element size of a dtype.</summary>
    /// <param name="dtype">The NumPy dtype name.</param>
    /// <returns>The size in bytes.</returns>
    /// <exception cref="NotSupportedException">An unknown name.</exception>
    private static int ItemSize(string dtype) => dtype switch
    {
        "bool" or "int8" or "uint8" => 1, "int16" or "uint16" or "float16" or "char" => 2,
        "int32" or "uint32" or "float32" => 4, "int64" or "uint64" or "float64" => 8,
        "complex128" or "decimal" => 16, _ => throw new NotSupportedException(dtype),
    };

    /// <summary>Copies bytes into an unmanaged buffer of a dtype.</summary>
    /// <param name="bytes">The elements' bytes.</param>
    /// <param name="tc">The dtype.</param>
    /// <returns>The buffer.</returns>
    /// <exception cref="NotSupportedException">A dtype the corpus does not carry.</exception>
    private static IArraySlice SliceOf(byte[] bytes, NPTypeCode tc) => tc switch
    {
        NPTypeCode.Boolean => ArraySlice.FromBuffer<bool>(bytes, true),
        NPTypeCode.SByte => ArraySlice.FromBuffer<sbyte>(bytes, true),
        NPTypeCode.Byte => ArraySlice.FromBuffer<byte>(bytes, true),
        NPTypeCode.Int16 => ArraySlice.FromBuffer<short>(bytes, true),
        NPTypeCode.UInt16 => ArraySlice.FromBuffer<ushort>(bytes, true),
        NPTypeCode.Int32 => ArraySlice.FromBuffer<int>(bytes, true),
        NPTypeCode.UInt32 => ArraySlice.FromBuffer<uint>(bytes, true),
        NPTypeCode.Int64 => ArraySlice.FromBuffer<long>(bytes, true),
        NPTypeCode.UInt64 => ArraySlice.FromBuffer<ulong>(bytes, true),
        NPTypeCode.Half => ArraySlice.FromBuffer<Half>(bytes, true),
        NPTypeCode.Single => ArraySlice.FromBuffer<float>(bytes, true),
        NPTypeCode.Double => ArraySlice.FromBuffer<double>(bytes, true),
        NPTypeCode.Complex => ArraySlice.FromBuffer<Complex>(bytes, true),
        _ => throw new NotSupportedException(tc.ToString()),
    };

    /// <summary>Builds the operand a descriptor names: a view of a 1-D base built from its bytes.</summary>
    /// <param name="o">The descriptor.</param>
    /// <param name="alias">Another operand's base storage to view instead of building one, or null.</param>
    /// <returns>The view and its base storage (null for an empty operand without a buffer).</returns>
    /// <exception cref="NotSupportedException">A dtype the corpus does not carry.</exception>
    private static (NDArray, UnmanagedStorage) Reconstruct(Desc o, UnmanagedStorage alias)
    {
        var tc = TypeCodeOf(o.dtype);
        bool empty = false;
        foreach (var d in o.shape) if (d == 0) empty = true;
        if (empty && alias == null)
            return (new NDArray(tc, new Shape(o.shape), false), null);
        UnmanagedStorage storage = alias ?? new UnmanagedStorage(SliceOf(Convert.FromHexString(o.buffer), tc), new Shape(new[] { o.bufferSize }));
        var view = new NDArray(storage, new Shape(o.shape, o.strides, o.offset, o.bufferSize));
        if (o.writeable == false) view.setflags(write: false);
        return (view, storage);
    }

    /// <summary>The whole base buffer of an operand.</summary>
    /// <param name="baseStorage">The base storage.</param>
    /// <param name="d">The operand's descriptor (dtype and buffer length).</param>
    /// <returns>The buffer's bytes.</returns>
    private static byte[] RawBytes(UnmanagedStorage baseStorage, Desc d)
    {
        var bytes = new byte[checked((int)(d.bufferSize * ItemSize(d.dtype)))];
        fixed (byte* p = bytes) Buffer.MemoryCopy((byte*)baseStorage.Address, p, bytes.Length, bytes.Length);
        return bytes;
    }

    /// <summary>A result's elements in logical C order, gathered by index arithmetic over its buffer.</summary>
    /// <param name="r">The result.</param>
    /// <returns>The bytes.</returns>
    /// <remarks>No NumSharp kernel copies them, so a layout bug in a copy kernel cannot hide one in the result.</remarks>
    private static byte[] Gather(NDArray r)
    {
        var shape = r.Shape;
        int itemSize = r.typecode.SizeOf();
        long n = shape.size;
        var bytes = new byte[checked((int)(n * itemSize))];
        if (n == 0) return bytes;
        int nd = shape.NDim;
        var dims = shape.dimensions;
        var strides = shape.strides;
        byte* src = (byte*)r.Storage.Address;
        var index = new long[nd];
        fixed (byte* dst = bytes)
        {
            for (long k = 0; k < n; k++)
            {
                long at = shape.offset;
                for (int d = 0; d < nd; d++) at += index[d] * strides[d];
                Buffer.MemoryCopy(src + at * itemSize, dst + k * itemSize, itemSize, itemSize);
                for (int d = nd - 1; d >= 0; d--)
                {
                    if (++index[d] < dims[d]) break;
                    index[d] = 0;
                }
            }
        }

        return bytes;
    }

    /// <summary>The operand indices a case's trees read, ascending.</summary>
    /// <param name="c">The case.</param>
    /// <returns>The indices.</returns>
    private static int[] Referenced(Case c)
    {
        var set = new SortedSet<int>();
        foreach (Match m in Regex.Matches(c.expr + "," + (c.reduce?.weights ?? ""), @"(?<![A-Za-z_0-9])in(\d+)"))
            set.Add(int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture));
        return set.ToArray();
    }

    /// <summary>Builds a case's NDExpr: its tree, under its root reduction when it has one.</summary>
    /// <param name="c">The case.</param>
    /// <param name="ops">The operands.</param>
    /// <param name="positional">True for <see cref="NDExpr.Input"/> leaves, false for embedded arrays.</param>
    /// <param name="refs">For the positional form: the operand indices passed, in order.</param>
    /// <returns>The expression.</returns>
    /// <exception cref="FormatException">A tree the grammar does not parse.</exception>
    /// <exception cref="NotSupportedException">A node or a reduction kind without an NDExpr factory.</exception>
    private static NDExpr BuildTree(Case c, NDArray[] ops, bool positional, int[] refs)
    {
        NDExpr tree = new Parser(c.expr, ops, positional, refs).Parse();
        var red = c.reduce;
        if (red == null) return tree;
        string kind = red.kind;
        int? axis = red.axis;
        bool keepdims = red.keepdims;
        int ddof = red.ddof ?? 0;
        if (kind == "average")
        {
            NDExpr w = new Parser(red.weights, ops, positional, refs).Parse();
            return axis is int averageAxis ? NDExpr.Average(tree, averageAxis, w, keepdims)
                : keepdims ? NDExpr.Average(tree, weights: w, keepdims: true) : NDExpr.Average(tree, weights: w);
        }

        return (kind, axis) switch
        {
            ("sum", null) => keepdims ? NDExpr.Sum(tree, keepdims: true) : NDExpr.Sum(tree),
            ("prod", null) => keepdims ? NDExpr.Prod(tree, keepdims: true) : NDExpr.Prod(tree),
            ("min", null) => keepdims ? NDExpr.Min(tree, keepdims: true) : NDExpr.Min(tree),
            ("max", null) => keepdims ? NDExpr.Max(tree, keepdims: true) : NDExpr.Max(tree),
            ("mean", null) => keepdims ? NDExpr.Mean(tree, keepdims: true) : NDExpr.Mean(tree),
            ("any", null) => keepdims ? NDExpr.Any(tree, keepdims: true) : NDExpr.Any(tree),
            ("all", null) => keepdims ? NDExpr.All(tree, keepdims: true) : NDExpr.All(tree),
            ("count_nonzero", null) => keepdims ? NDExpr.CountNonzero(tree, keepdims: true) : NDExpr.CountNonzero(tree),
            ("nansum", null) => keepdims ? NDExpr.NanSum(tree, keepdims: true) : NDExpr.NanSum(tree),
            ("nanprod", null) => keepdims ? NDExpr.NanProd(tree, keepdims: true) : NDExpr.NanProd(tree),
            ("ptp", null) => keepdims ? NDExpr.Ptp(tree, keepdims: true) : NDExpr.Ptp(tree),
            ("nanmin", null) => keepdims ? NDExpr.NanMin(tree, keepdims: true) : NDExpr.NanMin(tree),
            ("nanmax", null) => keepdims ? NDExpr.NanMax(tree, keepdims: true) : NDExpr.NanMax(tree),
            ("argmax", null) => keepdims ? NDExpr.ArgMax(tree, keepdims: true) : NDExpr.ArgMax(tree),
            ("argmin", null) => keepdims ? NDExpr.ArgMin(tree, keepdims: true) : NDExpr.ArgMin(tree),
            ("nanmean", null) => keepdims ? NDExpr.NanMean(tree, keepdims: true) : NDExpr.NanMean(tree),
            ("var", null) => keepdims ? NDExpr.Var(tree, keepdims: true, ddof: ddof) : NDExpr.Var(tree, ddof: ddof),
            ("std", null) => keepdims ? NDExpr.Std(tree, keepdims: true, ddof: ddof) : NDExpr.Std(tree, ddof: ddof),
            ("sum", int a) => NDExpr.Sum(tree, a, keepdims: keepdims),
            ("prod", int a) => NDExpr.Prod(tree, a, keepdims: keepdims),
            ("min", int a) => NDExpr.Min(tree, a, keepdims: keepdims),
            ("max", int a) => NDExpr.Max(tree, a, keepdims: keepdims),
            ("mean", int a) => NDExpr.Mean(tree, a, keepdims: keepdims),
            ("any", int a) => NDExpr.Any(tree, a, keepdims: keepdims),
            ("all", int a) => NDExpr.All(tree, a, keepdims: keepdims),
            ("count_nonzero", int a) => NDExpr.CountNonzero(tree, a, keepdims: keepdims),
            ("nansum", int a) => NDExpr.NanSum(tree, a, keepdims: keepdims),
            ("nanprod", int a) => NDExpr.NanProd(tree, a, keepdims: keepdims),
            ("ptp", int a) => NDExpr.Ptp(tree, a, keepdims: keepdims),
            ("nanmin", int a) => NDExpr.NanMin(tree, a, keepdims: keepdims),
            ("nanmax", int a) => NDExpr.NanMax(tree, a, keepdims: keepdims),
            ("argmax", int a) => NDExpr.ArgMax(tree, a, keepdims: keepdims),
            ("argmin", int a) => NDExpr.ArgMin(tree, a, keepdims: keepdims),
            ("nanmean", int a) => NDExpr.NanMean(tree, a, keepdims: keepdims),
            ("var", int a) => NDExpr.Var(tree, a, keepdims: keepdims, ddof: ddof),
            ("std", int a) => NDExpr.Std(tree, a, keepdims: keepdims, ddof: ddof),
            _ => throw new NotSupportedException("reduce kind " + kind),
        };
    }

    /// <summary>
    ///     The corpus grammar's parser (the one of <c>OpRegistry.Evaluate.cs</c>, plus <c>clip</c>): <c>in&lt;k&gt;</c>,
    ///     the literals <c>li: lu: lf: lb: lc: lh:</c>, and <c>name(arg, ...)</c> nodes.
    /// </summary>
    private sealed class Parser
    {
        /// <summary>The tree's tokens.</summary>
        private readonly List<string> _tokens = new List<string>();

        /// <summary>The case's operands.</summary>
        private readonly NDArray[] _ops;

        /// <summary>Whether a leaf is a positional input.</summary>
        private readonly bool _positional;

        /// <summary>For the positional form: the operand indices passed, in order.</summary>
        private readonly int[] _refs;

        /// <summary>The next token.</summary>
        private int _pos;

        /// <summary>Tokenizes a tree.</summary>
        /// <param name="expr">The tree in the prefix grammar.</param>
        /// <param name="ops">The case's operands.</param>
        /// <param name="positional">True for <see cref="NDExpr.Input"/> leaves.</param>
        /// <param name="refs">For the positional form: the operand indices passed, in order.</param>
        public Parser(string expr, NDArray[] ops, bool positional, int[] refs)
        {
            _ops = ops;
            _positional = positional;
            _refs = refs;
            int i = 0;
            while (i < expr.Length)
            {
                char ch = expr[i];
                if (char.IsWhiteSpace(ch))
                {
                    i++;
                    continue;
                }

                if (ch == '(' || ch == ')' || ch == ',')
                {
                    _tokens.Add(ch.ToString());
                    i++;
                    continue;
                }

                int start = i;
                while (i < expr.Length && expr[i] != '(' && expr[i] != ')' && expr[i] != ',') i++;
                _tokens.Add(expr.Substring(start, i - start));
            }
        }

        /// <summary>Parses the whole tree.</summary>
        /// <returns>The expression.</returns>
        /// <exception cref="FormatException">Tokens the grammar does not accept.</exception>
        /// <exception cref="NotSupportedException">A node without an NDExpr factory.</exception>
        public NDExpr Parse()
        {
            var e = Node();
            if (_pos != _tokens.Count) throw new FormatException("trailing tokens");
            return e;
        }

        /// <summary>Takes the next token.</summary>
        /// <returns>The token.</returns>
        private string Next() => _tokens[_pos++];

        /// <summary>Parses one node.</summary>
        /// <returns>The node.</returns>
        /// <exception cref="FormatException">Tokens the grammar does not accept.</exception>
        /// <exception cref="NotSupportedException">A node without an NDExpr factory.</exception>
        private NDExpr Node()
        {
            string token = Next();
            if (token.StartsWith("in", StringComparison.Ordinal) && int.TryParse(token.AsSpan(2), out int k))
                return _positional ? NDExpr.Input(Array.IndexOf(_refs, k)) : NDExpr.Arr(_ops[k]);
            int colon = token.IndexOf(':');
            if (colon > 0) return Literal(token.Substring(0, colon), token.Substring(colon + 1));
            if (Next() != "(") throw new FormatException("expected ( after " + token);
            var args = new List<NDExpr>();
            while (true)
            {
                args.Add(Node());
                string separator = Next();
                if (separator == ")") break;
                if (separator != ",") throw new FormatException("expected , or )");
            }

            return Build(token, args);
        }

        /// <summary>Parses a float as Python prints it.</summary>
        /// <param name="s">The text (<c>nan</c>, <c>inf</c>, <c>-inf</c> or a number).</param>
        /// <returns>The value; <c>nan</c> is NumPy's positive NaN.</returns>
        private static double Float(string s)
        {
            s = s.Trim();
            return s switch
            {
                "nan" => PositiveNaN,
                "inf" => double.PositiveInfinity,
                "-inf" => double.NegativeInfinity,
                _ => double.Parse(s, NumberStyles.Float, CultureInfo.InvariantCulture),
            };
        }

        /// <summary>Builds a literal leaf.</summary>
        /// <param name="kind">The literal kind (<c>li lu lf lb lc lh</c>).</param>
        /// <param name="value">Its text.</param>
        /// <returns>The constant node.</returns>
        /// <exception cref="FormatException">An unknown kind.</exception>
        private static NDExpr Literal(string kind, string value)
        {
            switch (kind)
            {
                case "li":
                {
                    long v = long.Parse(value, CultureInfo.InvariantCulture);
                    // both C# spellings of a Python int, as the corpus replay passes them
                    return v >= int.MinValue && v <= int.MaxValue ? NDExpr.Const((int)v) : NDExpr.Const(v);
                }
                case "lu": return NDExpr.Const(ulong.Parse(value, CultureInfo.InvariantCulture));
                case "lf": return NDExpr.Const(Float(value));
                case "lb": return NDExpr.Const(value.Trim() == "1");
                case "lc":
                {
                    var p = value.Split(';');
                    return NDExpr.Const(new Complex(Float(p[0]), Float(p[1])));
                }
                case "lh": return NDExpr.Const((Half)Float(value));
                default: throw new FormatException("literal " + kind);
            }
        }

        /// <summary>Builds a node from its name and arguments.</summary>
        /// <param name="name">The node's name in the grammar.</param>
        /// <param name="a">Its arguments.</param>
        /// <returns>The node.</returns>
        /// <exception cref="NotSupportedException">A name without an NDExpr factory.</exception>
        private static NDExpr Build(string name, List<NDExpr> a)
        {
            if (name.StartsWith("cast_", StringComparison.Ordinal))
                return NDExpr.Cast(a[0], (DType)TypeCodeOf(name.Substring(5)));
            if (name.StartsWith("round_", StringComparison.Ordinal))
            {
                // round_<d>, a negative d spelled m<n>
                string s = name.Substring(6);
                int d = s.StartsWith("m", StringComparison.Ordinal)
                    ? -int.Parse(s.Substring(1), CultureInfo.InvariantCulture)
                    : int.Parse(s, CultureInfo.InvariantCulture);
                return NDExpr.Round(a[0], d);
            }

            switch (name)
            {
                case "add": return NDExpr.Add(a[0], a[1]);
                case "sub": return NDExpr.Subtract(a[0], a[1]);
                case "mul": return NDExpr.Multiply(a[0], a[1]);
                case "div": return NDExpr.Divide(a[0], a[1]);
                case "mod": return NDExpr.Mod(a[0], a[1]);
                case "pow": return NDExpr.Power(a[0], a[1]);
                case "floordiv": return NDExpr.FloorDivide(a[0], a[1]);
                case "atan2": return NDExpr.ATan2(a[0], a[1]);
                case "and": return NDExpr.BitwiseAnd(a[0], a[1]);
                case "or": return NDExpr.BitwiseOr(a[0], a[1]);
                case "xor": return NDExpr.BitwiseXor(a[0], a[1]);
                case "min": return NDExpr.Min(a[0], a[1]);
                case "max": return NDExpr.Max(a[0], a[1]);
                case "fmax": return NDExpr.FMax(a[0], a[1]);
                case "fmin": return NDExpr.FMin(a[0], a[1]);
                case "fmod": return NDExpr.Fmod(a[0], a[1]);
                case "copysign": return NDExpr.CopySign(a[0], a[1]);
                case "nextafter": return NDExpr.NextAfter(a[0], a[1]);
                case "logaddexp": return NDExpr.LogAddExp(a[0], a[1]);
                case "logaddexp2": return NDExpr.LogAddExp2(a[0], a[1]);
                case "hypot": return NDExpr.Hypot(a[0], a[1]);
                case "heaviside": return NDExpr.Heaviside(a[0], a[1]);
                case "gcd": return NDExpr.Gcd(a[0], a[1]);
                case "lcm": return NDExpr.Lcm(a[0], a[1]);
                case "lshift": return NDExpr.LeftShift(a[0], a[1]);
                case "rshift": return NDExpr.RightShift(a[0], a[1]);
                case "land": return NDExpr.LogicalAnd(a[0], a[1]);
                case "lor": return NDExpr.LogicalOr(a[0], a[1]);
                case "lxor": return NDExpr.LogicalXor(a[0], a[1]);
                case "eq": return NDExpr.Equal(a[0], a[1]);
                case "ne": return NDExpr.NotEqual(a[0], a[1]);
                case "lt": return NDExpr.Less(a[0], a[1]);
                case "le": return NDExpr.LessEqual(a[0], a[1]);
                case "gt": return NDExpr.Greater(a[0], a[1]);
                case "ge": return NDExpr.GreaterEqual(a[0], a[1]);
                case "where": return NDExpr.Where(a[0], a[1], a[2]);
                case "clip": return NDExpr.Clip(a[0], a[1], a[2]);
                case "neg": return NDExpr.Negate(a[0]);
                case "abs": return NDExpr.Abs(a[0]);
                case "sqrt": return NDExpr.Sqrt(a[0]);
                case "square": return NDExpr.Square(a[0]);
                case "recip": return NDExpr.Reciprocal(a[0]);
                case "sign": return NDExpr.Sign(a[0]);
                case "cbrt": return NDExpr.Cbrt(a[0]);
                case "exp": return NDExpr.Exp(a[0]);
                case "exp2": return NDExpr.Exp2(a[0]);
                case "expm1": return NDExpr.Expm1(a[0]);
                case "log": return NDExpr.Log(a[0]);
                case "log2": return NDExpr.Log2(a[0]);
                case "log10": return NDExpr.Log10(a[0]);
                case "log1p": return NDExpr.Log1p(a[0]);
                case "sin": return NDExpr.Sin(a[0]);
                case "cos": return NDExpr.Cos(a[0]);
                case "tan": return NDExpr.Tan(a[0]);
                case "sinh": return NDExpr.Sinh(a[0]);
                case "cosh": return NDExpr.Cosh(a[0]);
                case "tanh": return NDExpr.Tanh(a[0]);
                case "asin": return NDExpr.ASin(a[0]);
                case "acos": return NDExpr.ACos(a[0]);
                case "atan": return NDExpr.ATan(a[0]);
                case "asinh": return NDExpr.Asinh(a[0]);
                case "acosh": return NDExpr.Acosh(a[0]);
                case "atanh": return NDExpr.Atanh(a[0]);
                case "deg2rad": return NDExpr.Deg2Rad(a[0]);
                case "rad2deg": return NDExpr.Rad2Deg(a[0]);
                case "floor": return NDExpr.Floor(a[0]);
                case "ceil": return NDExpr.Ceil(a[0]);
                case "round": return NDExpr.Round(a[0]);
                case "rint": return NDExpr.Rint(a[0]);
                case "trunc": return NDExpr.Truncate(a[0]);
                case "not": return NDExpr.BitwiseNot(a[0]);
                case "lnot": return NDExpr.LogicalNot(a[0]);
                case "isnan": return NDExpr.IsNaN(a[0]);
                case "isfinite": return NDExpr.IsFinite(a[0]);
                case "isinf": return NDExpr.IsInf(a[0]);
                case "positive": return NDExpr.Positive(a[0]);
                case "conj": return NDExpr.Conjugate(a[0]);
                case "fabs": return NDExpr.Fabs(a[0]);
                case "spacing": return NDExpr.Spacing(a[0]);
                case "signbit": return NDExpr.SignBit(a[0]);
                case "isposinf": return NDExpr.IsPosInf(a[0]);
                case "isneginf": return NDExpr.IsNegInf(a[0]);
                case "bitwise_count": return NDExpr.BitwiseCount(a[0]);
                case "real": return NDExpr.Real(a[0]);
                case "imag": return NDExpr.Imag(a[0]);
                case "angle": return NDExpr.Angle(a[0]);
                case "if": return NDExpr.If(a[0], a[1], a[2]);
                case "ifnot": return NDExpr.IfNot(a[0], a[1], a[2]);
                case "when": return NDExpr.When(a[0], a[1]);
                case "unless": return NDExpr.Unless(a[0], a[1]);
                case "clampmin": return NDExpr.ClampMin(a[0], a[1]);
                case "clampmax": return NDExpr.ClampMax(a[0], a[1]);
                case "saturate": return NDExpr.Saturate(a[0]);
                case "nanto": return NDExpr.NanTo(a[0], a[1]);
                case "coalesce": return NDExpr.Coalesce(a[0], a[1]);
                case "relu": return NDExpr.Relu(a[0]);
                case "leakyrelu": return NDExpr.LeakyRelu(a[0], a[1]);
                case "elu": return NDExpr.Elu(a[0], a[1]);
                case "sigmoid": return NDExpr.Sigmoid(a[0]);
                case "swish": return NDExpr.Swish(a[0]);
                case "softplus": return NDExpr.Softplus(a[0]);
                case "gelu": return NDExpr.Gelu(a[0]);
                case "hardsigmoid": return NDExpr.HardSigmoid(a[0]);
                case "step": return NDExpr.Step(a[0]);
                case "nand": return NDExpr.Nand(a[0], a[1]);
                case "nor": return NDExpr.Nor(a[0], a[1]);
                case "xnor": return NDExpr.Xnor(a[0], a[1]);
                case "implies": return NDExpr.Implies(a[0], a[1]);
                case "majority3": return NDExpr.Majority3(a[0], a[1], a[2]);
                case "ispositive": return NDExpr.IsPositive(a[0]);
                case "isnegative": return NDExpr.IsNegative(a[0]);
                case "isinteger": return NDExpr.IsInteger(a[0]);
                case "isclose": return NDExpr.IsClose(a[0], a[1], a[2], a[3]);
                case "samesign": return NDExpr.SameSign(a[0], a[1]);
                case "between": return NDExpr.Between(a[0], a[1], a[2]);
                case "cmp": return NDExpr.Cmp(a[0], a[1]);
                case "steptoward": return NDExpr.StepToward(a[0], a[1], a[2]);
                case "maxmagnitude": return NDExpr.MaxMagnitude(a[0], a[1]);
                case "median3": return NDExpr.Median3(a[0], a[1], a[2]);
                case "threshold": return NDExpr.Threshold(a[0], a[1], a[2]);
                case "lerp": return NDExpr.Lerp(a[0], a[1], a[2]);
                case "switch":
                {
                    // switch(default, c0, v0, c1, v1, ...)
                    var cases = new List<(NDExpr, NDExpr)>();
                    for (int i = 1; i + 1 < a.Count; i += 2) cases.Add((a[i], a[i + 1]));
                    return NDExpr.Switch(a[0], cases.ToArray());
                }
                case "mux": return NDExpr.Mux(a[0], a.GetRange(1, a.Count - 1).ToArray());
                case "bucketize": return NDExpr.Bucketize(a[0], a.GetRange(1, a.Count - 1).ToArray());
                default: throw new NotSupportedException("node " + name);
            }
        }
    }
}
