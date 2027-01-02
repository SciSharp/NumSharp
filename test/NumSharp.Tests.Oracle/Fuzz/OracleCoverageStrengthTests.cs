using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    /// <summary>
    ///     Anti-coverage-theater gates. Surface coverage proves an op is named; these checks prove
    ///     it is represented by a small matrix rather than one duplicate happy-path row.
    /// </summary>
    [TestClass]
    public class OracleCoverageStrengthTests
    {
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void EveryOrdinaryOracleOp_HasFourCasesAndAChangingAxis()
        {
            var byOp = new Dictionary<string, Strength>(StringComparer.Ordinal);
            // The shared header survey already excludes the host pins; its signatures are built exactly as this
            // loop built them from a full parse (operand dtypes joined by ',', params as ordinal key=rawJson|...).
            foreach (var file in CorpusSurvey.Files)
            {
                if (file.Name.StartsWith("index_", StringComparison.Ordinal) ||
                    file.Name.StartsWith("ma_", StringComparison.Ordinal))
                    continue; // the advanced-indexing schema, and the masked-array schema (NDMaskedArray
                              // operands + ApplyMasked; gated by FuzzCorpusTests.Ma with its own coverage
                              // model — many ma helper ops legitimately have <4 cases)

                foreach (var c in file.Cases)
                {
                    if (string.IsNullOrEmpty(c.Op))
                        continue;
                    if (!byOp.TryGetValue(c.Op, out var s))
                        byOp[c.Op] = s = new Strength();
                    s.Count++;
                    s.Layouts.Add(c.Layout ?? "");
                    s.ValueClasses.Add(c.Valueclass ?? "");
                    s.DtypeSignatures.Add(c.DtypeSignature);
                    s.ParameterSignatures.Add(c.ParamSignature);
                    s.Outcomes.Add(c.IsError ? "error" : c.ExpectedKind);
                }
            }

            var thin = byOp.Where(kv => kv.Value.Count < 4)
                .Select(kv => $"{kv.Key}={kv.Value.Count}").OrderBy(x => x).ToArray();
            var duplicateOnly = byOp.Where(kv => !kv.Value.HasVariation)
                .Select(kv => kv.Key).OrderBy(x => x).ToArray();

            Assert.AreEqual(0, thin.Length,
                "Every ordinary op needs at least four committed cases; thin: " + string.Join(", ", thin));
            Assert.AreEqual(0, duplicateOnly.Length,
                "Every ordinary op must vary layout, params, operand dtype, value class, or outcome; duplicates only: " +
                string.Join(", ", duplicateOnly));

            int underTen = byOp.Count(kv => kv.Value.Count < 10);
            int oneLayout = byOp.Count(kv => kv.Value.Layouts.Count == 1);
            int oneDtypeSignature = byOp.Count(kv => kv.Value.DtypeSignatures.Count == 1);
            int errorCovered = byOp.Count(kv => kv.Value.Outcomes.Contains("error"));
            Console.WriteLine($"[OracleStrength] ops={byOp.Count}, min_cases={byOp.Min(kv => kv.Value.Count)}, " +
                              $"under10={underTen}, one_layout={oneLayout}, " +
                              $"one_dtype_signature={oneDtypeSignature}, error_covered={errorCovered}");
        }

        // ================= dtype-spread gate (the "all 15 dtypes" validation) ==================
        //
        // NumSharp supports 15 dtypes and the DOD says every op handles all of them or documents
        // the exception. The corpus expresses 13 directly, Char through the uint16 proxy weave,
        // and Decimal through the independent C# oracle (decimal_*.jsonl) — so "covered" here
        // means the op key carries the dtype as an operand (value OR error cell; a gated
        // rejection IS coverage of the combination). Descriptor resolvers count the concrete input
        // descriptors supplied in params.dtypes. Zero-operand creation ops use the requested or
        // expected dtype. Two rules, both ratchets:
        //   1. every op reaches >= 4 distinct dtypes, or carries a one-line entry in
        //      FixedDtypeOps saying why its dtype axis is narrower BY DESIGN — self-retiring in
        //      both directions (a listed op that disappears, or that grows past the floor, fails
        //      so the ledger tracks reality);
        //   2. per-dtype GLOBAL op-count floors (like MinCases: filled spread only ratchets up),
        //      so a regeneration that silently drops a dtype axis turns the gate red.
        // ma_* files are skipped exactly as in the case-count gate above (own coverage model).

        /// <summary>
        ///     Ops whose dtype axis is legitimately narrower than four dtypes, each with the
        ///     reviewed one-line reason (the MisalignedRegistry discipline applied to the dtype
        ///     axis). Grouped by cause; every entry is asserted stale when the op vanishes or its
        ///     spread grows to >= 4.
        /// </summary>
        private static readonly Dictionary<string, string> FixedDtypeOps = new(StringComparer.Ordinal)
        {
            // Fixed-output GENERATORS: scalar parameters in, one blessed dtype out.
            ["bartlett"] = "window generator: scalar M -> float64 taper (NumPy forces >= float64)",
            ["blackman"] = "window generator: scalar M -> float64 taper",
            ["hamming"] = "window generator: scalar M -> float64 taper",
            ["hanning"] = "window generator: scalar M -> float64 taper",
            ["kaiser"] = "window generator: scalar (M, beta) -> float64 taper",
            ["fftfreq"] = "frequency generator: scalar (n, d) -> float64 grid",
            ["rfftfreq"] = "frequency generator: scalar (n, d) -> float64 grid",
            ["diag_indices"] = "index generator: n/ndim -> intp coordinate arrays",
            ["diag_indices_from"] = "index accessor: reads only the operand's SHAPE (dtype-blind)",
            ["tril_indices"] = "index generator: (n, k, m) -> intp coordinate arrays",
            ["tril_indices_from"] = "index accessor: reads only the operand's SHAPE (dtype-blind)",
            ["triu_indices"] = "index generator: (n, k, m) -> intp coordinate arrays",
            ["triu_indices_from"] = "index accessor: reads only the operand's SHAPE (dtype-blind)",
            ["mask_indices"] = "index generator: (n, mask_func, k) -> intp coordinate arrays",
            ["indices"] = "coordinate-grid generator; dtype axis is the param sweep int32/float64 (default intp + the float request)",
            ["indices_sparse"] = "coordinate-grid generator; same param sweep as indices",
            ["ndindex"] = "index-space odometer: shape in, int64 indices out — no operand dtype exists",
            ["ndindex.__iter__"] = "shape-only iteration protocol: rank, empty axes and coordinate counts are varied",
            ["ndindex.__next__"] = "shape-only cursor protocol: rank, empty axes and coordinate counts are varied",
            ["ravel_multi_index"] = "coordinate<->flat converter: intp indices by contract",
            ["unravel_index"] = "coordinate<->flat converter: intp indices by contract",
            ["unravel_index_all"] = "coordinate<->flat converter: intp indices by contract",
            ["unpackbits"] = "uint8-only by NumPy contract (packbits' inverse)",

            // Dtype axis lives in PARAMS, not operands: the promotion/dtype-predicate family
            // sweeps dtype PAIRS as strings, which the operand-dtype metric cannot see.
            ["can_cast"] = "dtype-pair predicate: the axis is the (from, to, casting) PARAM sweep",
            ["issubdtype"] = "dtype-pair predicate: the axis is the (a, b) PARAM sweep",
            ["promote_types"] = "dtype-pair function: the axis is the (a, b) PARAM sweep",
            ["result_type_dtypes"] = "dtype-pair function: the axis is the (a, b) PARAM sweep",
            ["min_scalar_type"] = "scalar-value function: the axis is the VALUE param sweep",
            ["mintypecode"] = "typechar-string function: the axis is the typechars PARAM sweep",

            // PRNG protocol: the stream IS the contract; dtype is the distribution's own. ("rnd" retired 2026-09-26:
            // its array-parameter broadcast cases carry the distribution parameters as operands of 9 dtypes.)
            ["seed"] = "seeding protocol case (float64 draw pinned after seeding)",
            ["get_state"] = "state-tuple serialization (text kind) — no operand dtype",
            ["set_state"] = "state-tuple round-trip (uint32 key vector by MT19937 contract)",

            // Host-pinned LAPACK/CBLAS parity family: float32/float64/complex128 are the three
            // dtypes NumPy itself routes through the backend; int/bool ride the managed tiers. (cond, eig, eigh,
            // eigvals, norm, pinv, svd and svdvals retired 2026-10-08: the portable linalg_empty tier gives them
            // empty operands of 7-8 dtypes, int / uint8 / bool widened to float64 by _commonType.)
            ["corrcoef"] = "normalized cov: f64/c128 (weighted lanes are 1-ULP battle-tests)",
            ["cov"] = "GEMM-bound composition: int64/f64/c128 span the exactness classes",
            ["dot_aat"] = "matmul_parity syrk-shortcut probe: f32/f64/c128 (the BLAS dtypes)",
            ["dot_ata"] = "matmul_parity syrk-shortcut probe: f32/f64/c128",
            ["matmul_aat"] = "matmul_parity syrk-shortcut probe: f32/f64/c128",
            ["matmul_ata"] = "matmul_parity syrk-shortcut probe: f32/f64/c128",
            ["polyfit"] = "lstsq-backed: f32/f64 (the gelsd dtypes exercised)",
            ["roots"] = "eigvals-backed: f32/f64/c128",
            ["tensorinv"] = "LU-backed: f32/f64/c128",
            ["tensorsolve"] = "LU-backed: f32/f64/c128",

            // Variant keys whose PRIMARY op key carries the full dtype axis.
            ["average_returned"] = "tuple twin of average (arity gate); average itself carries the full axis",
            ["modf"] = "tuple form (arity gate); the per-piece modf_frac/modf_int keys carry 13 dtypes",
            ["std_ddof"] = "ddof=1 variant; std itself carries the full axis",
            ["var_ddof"] = "ddof=1 variant; var itself carries the full axis",

            // Deliberately narrow by op semantics. ("einsum" retired 2026-10-04: einsum.jsonl still keeps its random
            // contractions small-EXACT in int64/f64/c128, but reduce_start.jsonl's all-(-0.0) contractions are exact
            // in every float width and add float32/float16.)
            ["einsum_path"] = "contraction PLANNER: shape-derived info string, operand dtype irrelevant",
            ["interp"] = "1-D linear interpolation: int64->f64 promotion, f64, and the complex fp lane — NumPy's own loop set",
            ["meshgrid"] = "dtype-PRESERVING coordinate construction: int32/f64/c128 span the width classes",
            ["nested_iters"] = "iteration-ORDER protocol: traversal is dtype-independent (int32/f64/c128 span widths)",
            ["nditer_values"] = "iteration-ORDER protocol: the value stream's ORDER is dtype-independent",
            ["ndarray.as_integer_ratio"] = "floating scalar ratios use float16, float32 and float64; longdouble shares the float64 lane",
            ["ndarray.getfield"] = "dtype-window accessor: complex128->float64 offsets are the canonical NumPy use (same-size reinterprets ride ndarray.view)",
            ["unique_values"] = "float lanes only: int/complex unique_values is NumPy-hash-order divergent [Misaligned]; the sorted twins gate those",

            // The array-object oracle's shape-argument vehicle: its axis is the C# FORM of one shape (Shape, long[],
            // int[], int, a view's Shape of every view layout), not the dtype.
            ["shapearg"] = "shape-form axis: float64 / int32 (the creators' dtype parameter) and int64 (the operand of the shape-taking methods) only carry the call",

            // The surface tier (gen_surface_oracle.py): APIs whose inputs are not arrays, or whose dtype axis is NumPy's
            // own narrow set. Their case axis is the param sweep named in each reason.
            ["base_repr"] = "Python-int formatter: the axis is the (number, base, padding) PARAM sweep, no array operand",
            ["binary_repr"] = "Python-int formatter: the axis is the (num, width) PARAM sweep, no array operand",
            ["typename"] = "type-code string lookup: the axis is the type-code PARAM sweep",
            ["datetime_data"] = "datetime descriptor accessor: the axis is the M8 / m8 unit PARAM sweep",
            ["broadcast_shapes"] = "shape arithmetic: shape lists in, an int64 shape out — no operand dtype exists",
            ["getbufsize"] = "thread-local config getter: the axis is the buffer-size PARAM sweep (int64 result)",
            ["setbufsize"] = "thread-local config setter: the axis is the buffer-size PARAM sweep (int64 previous size)",
            ["geterr"] = "scoped configuration getter; the cases vary the error modes",
            ["seterr"] = "scoped configuration setter; the cases vary the modes and validation outcome",
            ["geterrcall"] = "scoped callback getter; the cases vary handler kind and scope",
            ["floating_error_protocol"] = "errstate scopes and delegates are tested through context operations with no array operands",
            ["isnat"] = "the unit matrix uses signed 64-bit operand carriers",
            ["datetime_as_string"] = "the unit and timezone matrix uses signed 64-bit operand carriers",
            ["busday_count"] = "date and holiday operands use signed 64-bit day counts",
            ["busday_offset"] = "date and holiday counts are int64; offsets exercise int32 and int64",
            ["busdaycalendar"] = "weekday masks are parameters and holiday dates use signed 64-bit counts",
            ["fromregex"] = "record field dtypes are descriptor strings; the input is text or bytes",
            ["genfromtxt.records"] = "the case parameters and inferred fields carry the dtype axis; the input is text",
            ["array_metadata"] = "lifecycle headers vary array class, layout, mapping mode and mask state; the adapter constructs the arrays",
            ["array_mutation"] = "lifecycle writes vary array class, field, index and storage sharing; structured field dtypes are part of the fixture",
            ["array_exchange"] = "exchange fixtures vary class, byte-stride layout, descriptor and Array API version",
            ["array_dispatch"] = "the scenario adapter constructs the operands; the fixtures vary array class, dtype and dispatch protocol",
            ["existing_array_protocol"] = "protocol fixtures construct operands from scenario parameters across scalar classes, structured fields, layouts and subclasses",
            ["record_metadata"] = "scalar and masked record fixtures vary composition, layout, field masks and metadata values",
            ["random_protocol"] = "random object fixtures vary engines, seeds, state snapshots and reconstruction arguments",
            ["numpy_version"] = "version strings and comparison operands are parameters, with no array dtype",
            ["runtime_metadata"] = "inspection arguments and exception fields are parameters, with no array operands",
            ["ctypeslib.as_array"] = "pointer and managed buffer recipes carry the native element type; the cases vary shape and pointer validation",
            ["ctypeslib.as_ctypes"] = "native export fixtures construct int16, bytes and complex arrays in the adapter and vary layout and writeability",
            ["ctypeslib.load_library"] = "file names and native library directories are parameters; there is no array operand",
            ["dtypes.register_dlpack_dtype"] = "the cases construct dtype descriptors and ABI pairs in the registration adapter",
            ["floating_error_protocol"] = "policy context, operands and dtype transfers are constructed from scenario parameters",
            ["info"] = "the fixture creates array layouts or passes a named object; the result is a diagnostic report",
            ["ndarray_pickle"] = "the fixture constructs descriptors, layouts, payloads and reconstruction state from parameters",
            ["pickle_protocol"] = "reconstruction recipes carry the descriptor and scalar layout as scenario parameters",
            ["pickle_wire"] = "serialization dispatch fixtures vary array subclasses and layouts; separate Python loads validate the wire data",
            ["poly1d.__array__"] = "the fixture supplies coefficients, requested dtype and copy policy as recipe parameters",
            ["poly1d.__iter__"] = "the fixture constructs polynomials of differing lengths and coefficient dtypes",
            ["poly1d.__len__"] = "polynomial degree depends on coefficient count and leading zero coefficients",
            ["poly1d.__pow__"] = "the fixture constructs coefficients and exponent objects, including error paths",
            ["poly1d.__radd__"] = "reflected dispatch fixtures vary the CLR operand kind and polynomial coefficients",
            ["poly1d.__rsub__"] = "reflected dispatch fixtures vary the CLR operand kind and polynomial coefficients",
            ["poly1d.__rtruediv__"] = "reflected dispatch fixtures vary the CLR operand kind and polynomial coefficients",
            ["poly1d.__str__"] = "formatting fixtures construct the polynomial, coefficients and variable name from parameters",
            ["record_operator"] = "the fixtures construct records and their field types to test reflected and in-place dispatch",
            ["show_config"] = "process build configuration only; the cases vary the report mode",
            ["show_runtime"] = "process runtime and SIMD information only; there are no array operands",
            ["vectorize.cache"] = "callback cache fixtures select the delegate and its inputs by recipe",
            ["vectorize.excluded"] = "delegate parameter and array recipes vary exclusion and binding rather than raw operands",
            ["vectorize.otypes"] = "the test mutates output descriptor lists and compares the dtype of each produced array",
            ["vectorize.pyfunc"] = "delegate fixtures vary replacement callback, arity and signature mode",
            ["array_protocol"] = "lifecycle protocols vary array class, copy mode, scalar formatting and ufunc context; fixtures name these inputs in parameters",
            ["masked_container"] = "the fixtures vary mask shape, structured fields, writeability and scalar conversion; the adapter constructs the buffers",
            ["masked_records"] = "structured data and masks are built from named field descriptors, with packed, nested, subarray and swapped fields",
            ["memmap.__repr__"] = "repr fixtures vary mapped layout and array rank; the byte-backed descriptor is part of each fixture",
            ["memmap.__str__"] = "str fixtures vary mapped layout and array rank; the byte-backed descriptor is part of each fixture",
            ["mrecords"] = "the fixtures vary record field descriptors, masks, assignment layout and text columns rather than homogeneous operands",
            ["rec.array"] = "constructor fixtures vary record field descriptors and Python row versus column input form",
            ["rec.find_duplicate"] = "operates on field-name lists; there is no array operand",
            ["rec.format_parser.dtype"] = "parses record descriptor, field names, titles, alignment and byte order parameters",
            ["rec.fromfile"] = "loads binary records using the fixture's field descriptors, offset and file size",
            ["rec.fromrecords"] = "reads Python row sequences; the names and component dtypes are part of the record descriptor",
            ["rec.fromstring"] = "reads raw record bytes and descriptor parameters, including offset and shape",
            ["recarray.__repr__"] = "repr fixtures vary structured descriptors, shape and field values",
            ["recarray.__str__"] = "str fixtures vary structured descriptors, shape and field values",
            ["recarray.field"] = "selects fields by name or ordinal from the fixture's structured descriptor",
            ["record.__getitem__"] = "reads a structured row's fields by name or ordinal; the fixture constructs the record",
            ["record.__repr__"] = "formats structured rows with field descriptors in the fixture",
            ["record.__str__"] = "formats structured rows with field descriptors in the fixture",
            ["record.pprint"] = "formats structured rows and their named fields in the fixture",
            ["get_printoptions"] = "config getter: the axis is the (options, key) PARAM sweep, text results",
            // np.nditer's iteration-protocol section reads multi_index after k Python next() calls over ONE float32
            // operand; its four cases joined the gate when the strings rebase (2026-10-12) closed gap SU42, which had
            // carved all of them, and the index a step reports does not depend on the dtype.
            ["nditer.multi_index"] = "iteration-protocol probe: the multi_index after k next() calls is dtype-independent; the protocol section's one float32 operand carries it",
            // finfo.minexp / resolution / smallest_normal / tiny left this ledger when API-parity batch 7 fixed gaps
            // SU11, SU12 and SU14 (their carved cases joined surface.jsonl): each now spreads past the floor, and a
            // non-inexact dtype's refusal is NumPy 2.5's text, which NumSharp raises.

            // The scalar-type section's relatives (gen_scalar_types): single NumPy objects and name tables, whose case
            // axis is the facet or the key, not an operand dtype.
            ["True_"] = "NumPy's bool scalar constant: bool by definition; the cases vary the facet (value, ~, int(), asarray)",
            ["False_"] = "NumPy's bool scalar constant: bool by definition; the cases vary the facet (value, ~, int(), asarray)",
            ["longdouble"] = "one NumPy class (float64 on win-amd64): the cases vary the facet (dtype, itemsize, family, zeros, issubdtype(float64, longdouble))",
            ["ScalarType"] = "one NumPy list of scalar classes: the cases vary the facet (its length, which classes it holds), no operand dtype exists",
            ["sctypeDict"] = "name -> scalar-class table: the axis is the KEY param sweep (each key's dtype is the result)",
            ["typecodes"] = "type-code string table: the axis is the KEY param sweep, text results",
        };

        /// <summary>
        ///     Adds the 24 numpy.polynomial module constants (<c>{module}.{p}domain/zero/one/x</c>) to
        ///     <see cref="FixedDtypeOps"/> under ONE reviewed reason — a constant is a single NumPy-defined array
        ///     (float64 domains and hermx, int64 zero/one/x), so its dtype axis is fixed by NumPy; its four corpus
        ///     cases vary the observed FACET (value, identity, writeable, owndata) instead.
        /// </summary>
        static OracleCoverageStrengthTests()
        {
            foreach (var (module, prefix) in new[] { ("polynomial", "poly"), ("chebyshev", "cheb"), ("legendre", "leg"),
                                                     ("laguerre", "lag"), ("hermite", "herm"), ("hermite_e", "herme") })
                foreach (string name in new[] { "domain", "zero", "one", "x" })
                    FixedDtypeOps[$"{module}.{prefix}{name}"] =
                        "numpy.polynomial module constant: one NumPy-defined array (dtype fixed by NumPy); the facet param is the case axis";
        }

        /// <summary>
        ///     Per-dtype GLOBAL floors: how many distinct op keys must carry each dtype (gate
        ///     scope: ma_/index_/host files excluded). ~95% of the measured 2026-09-18 spread
        ///     after the dtype-axis widening pass (instance 13 dtypes + char weave, emath
        ///     unsigned lanes, modf all-non-complex, nanquantile integer lanes, out_where
        ///     f16/uint8) — bump after intentional expansions, never lower silently.
        /// </summary>
        private static readonly Dictionary<string, int> DtypeOpFloors = new(StringComparer.Ordinal)
        {
            ["bool"] = 298, ["int8"] = 279, ["uint8"] = 327, ["int16"] = 261, ["uint16"] = 272,
            ["int32"] = 385, ["uint32"] = 261, ["int64"] = 331, ["uint64"] = 261, ["char"] = 216,
            ["float16"] = 299, ["float32"] = 345, ["float64"] = 417, ["decimal"] = 117,
            ["complex128"] = 369,
        };

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void EveryOrdinaryOp_MeetsItsDtypeSpreadFloor()
        {
            var opDtypes = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal);
            foreach (var file in CorpusSurvey.Files)   // the shared header survey: host pins already excluded
            {
                if (file.Name.StartsWith("index_", StringComparison.Ordinal) ||
                    file.Name.StartsWith("ma_", StringComparison.Ordinal))
                    continue;

                foreach (var c in file.Cases)
                {
                    if (string.IsNullOrEmpty(c.Op))
                        continue;
                    if (!opDtypes.TryGetValue(c.Op, out var set))
                        opDtypes[c.Op] = set = new HashSet<string>(StringComparer.Ordinal);
                    bool any = false;
                    foreach (string dtype in c.OperandDtypes)
                        if (DtypeOpFloors.ContainsKey(dtype ?? ""))
                        {
                            set.Add(dtype);
                            any = true;
                        }
                    if (!any)
                    {
                        // Zero-operand creation ops: the dtype request/result is the axis. ParamDtype is the
                        // dtype param only when it is a JSON string, the kind this gate ever accepted.
                        if (c.ParamDtype != null && DtypeOpFloors.ContainsKey(c.ParamDtype))
                            set.Add(c.ParamDtype);
                        else if (c.ExpectedDtype != null && DtypeOpFloors.ContainsKey(c.ExpectedDtype))
                            set.Add(c.ExpectedDtype);
                    }
                }

                if (file.ResolverInputDtypes is not null)
                    foreach (KeyValuePair<string, HashSet<string>> resolver in file.ResolverInputDtypes)
                        foreach (string dtype in resolver.Value)
                            if (DtypeOpFloors.ContainsKey(dtype))
                                opDtypes[resolver.Key].Add(dtype);
            }

            var failures = new List<string>();

            // Rule 1: >= 4 distinct dtypes per op, or an explicit reviewed reason.
            foreach (var kv in opDtypes.OrderBy(k => k.Key, StringComparer.Ordinal))
            {
                if (kv.Value.Count >= 4 || FixedDtypeOps.ContainsKey(kv.Key))
                    continue;
                failures.Add($"{kv.Key}: only {kv.Value.Count} dtypes " +
                             $"[{string.Join(",", kv.Value.OrderBy(x => x, StringComparer.Ordinal))}] " +
                             "— widen the generator's dtype axis or add a reviewed FixedDtypeOps reason");
            }

            // Ledger hygiene: entries self-retire when the op vanishes or outgrows the floor.
            foreach (var kv in FixedDtypeOps)
            {
                if (!opDtypes.TryGetValue(kv.Key, out var set))
                    failures.Add($"stale FixedDtypeOps entry: '{kv.Key}' has no corpus cases");
                else if (set.Count >= 4)
                    failures.Add($"stale FixedDtypeOps entry: '{kv.Key}' now spreads {set.Count} dtypes — retire the reason (\"{kv.Value}\")");
            }

            // Rule 2: per-dtype global ratchets.
            foreach (var kv in DtypeOpFloors)
            {
                int count = opDtypes.Values.Count(s => s.Contains(kv.Key));
                if (count < kv.Value)
                    failures.Add($"dtype '{kv.Key}' spread regressed: {count} ops carry it, floor {kv.Value} " +
                                 "(a regeneration dropped a dtype axis?)");
            }

            Console.WriteLine($"[DtypeSpread] ops={opDtypes.Count}, fixed_dtype_ledger={FixedDtypeOps.Count}, " +
                              "per-dtype=" + string.Join(" ", DtypeOpFloors.Keys.Select(d =>
                                  $"{d}:{opDtypes.Values.Count(s => s.Contains(d))}")));

            if (failures.Count > 0)
                Assert.Fail($"{failures.Count} dtype-spread failures:\n  " + string.Join("\n  ", failures));
        }

        [TestMethod]
        [TestCategory("FuzzMatrix")]
        public void AdvancedIndexingCorpora_KeepTheirMatrixFloors()
        {
            var floors = new Dictionary<string, int>(StringComparer.Ordinal)
            {
                ["index_curated.jsonl"] = 2_000,
                ["index_dtype.jsonl"] = 100,
                ["index_setter_dtype.jsonl"] = 10,
                ["index_random_20240626.jsonl"] = 10_000,
            };

            foreach (var pair in floors)
            {
                int count = File.ReadLines(FuzzCorpus.CorpusPath(pair.Key)).Count(line =>
                    !string.IsNullOrWhiteSpace(line));
                Assert.IsTrue(count >= pair.Value,
                    $"{pair.Key} has {count} cases; expected at least {pair.Value}");
            }
        }

        private sealed class Strength
        {
            public int Count;
            public readonly HashSet<string> Layouts = new(StringComparer.Ordinal);
            public readonly HashSet<string> ValueClasses = new(StringComparer.Ordinal);
            public readonly HashSet<string> DtypeSignatures = new(StringComparer.Ordinal);
            public readonly HashSet<string> ParameterSignatures = new(StringComparer.Ordinal);
            public readonly HashSet<string> Outcomes = new(StringComparer.Ordinal);

            public bool HasVariation => Layouts.Count > 1 || ValueClasses.Count > 1 ||
                                        DtypeSignatures.Count > 1 || ParameterSignatures.Count > 1 ||
                                        Outcomes.Count > 1;
        }
    }
}
