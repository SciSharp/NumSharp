using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    /// <summary>What kind of public member a <see cref="SurfaceMember"/> is.</summary>
    internal enum SurfaceKind
    {
        /// <summary>A named method group (all overloads of one name).</summary>
        Method,

        /// <summary>A property without index parameters (read — and, when settable, round-trip written — by the reflective read gate).</summary>
        Property,

        /// <summary>An indexer property (<c>this[...]</c>): needs index arguments, so it is covered by a corpus family or a catalogue entry.</summary>
        Indexer,

        /// <summary>A public field (read by the reflective read gate).</summary>
        Field,

        /// <summary>An operator (<c>op_*</c> special-name method group).</summary>
        Operator,
    }

    /// <summary>
    ///     One member of the NumPy-facing public surface the leak gate must cover.
    /// </summary>
    /// <param name="Id">The coverage id: <c>&lt;owner&gt;.&lt;name&gt;</c> — the [ModuleName] for module
    /// members (<c>np.histogram</c>, <c>ndarray.GetData</c>, <c>np.ma.sum</c>), the owner's short name
    /// for object members and operators (<c>Generator.normal</c>, <c>NDMaskedArray.op_Addition</c>).</param>
    /// <param name="Owner">The owner id (module name or object short name).</param>
    /// <param name="Name">The member name.</param>
    /// <param name="Kind">The member kind.</param>
    /// <param name="OwnerType">The reflected owner type.</param>
    /// <param name="Members">Every reflected member behind the name (all overloads / the property / field).</param>
    internal sealed record SurfaceMember(string Id, string Owner, string Name, SurfaceKind Kind, Type OwnerType, MemberInfo[] Members);

    /// <summary>
    ///     Enumerates the surface the leak gate covers, with the SAME discovery rules as
    ///     <c>coverage/NumSharp.Tools.ApiInventory</c> (the repo's authoritative API inventory):
    ///     <list type="bullet">
    ///       <item><b>Modules</b> — every exported type carrying <c>[ModuleName]</c> (np, ndarray,
    ///             np.random, np.fft, np.linalg, np.emath, np.ma, np.dtypes), members reflected
    ///             <c>Public | Static | Instance | DeclaredOnly</c>, special names excluded — the inventory
    ///             tool's <c>InspectType</c>, verbatim.</item>
    ///       <item><b>Operators</b> — the <c>op_*</c> special names of <see cref="NDArray"/>,
    ///             <see cref="NumSharp.Generic.NDArray{TDType}"/>, <see cref="NDMaskedArray"/> and every object
    ///             owner that declares any (<see cref="DType"/>, <see cref="NDArrayFlags"/>, <see cref="poly1d"/>),
    ///             which the inventory filters out by construction but which run code — and, for the array
    ///             and polynomial types, allocate — on every use.</item>
    ///       <item><b>Object surfaces</b> — the NumPy object types <c>coverage/object_surfaces.py</c> maps
    ///             to CLR owners (Generator, SeedSequence, the bit generators, the iterator objects,
    ///             DType, finfo/iinfo, NDArrayFlags, poly1d, NpzFile), plus <see cref="NDMaskedArray"/>
    ///             and <c>NDArray&lt;T&gt;</c>, reflected the way the inventory's <c>objectTypes</c> is
    ///             (inherited NumSharp members included, System.Object's excluded).</item>
    ///     </list>
    /// </summary>
    internal static class LeakSurface
    {
        /// <summary>
        ///     The object-surface owners: <c>coverage/object_surfaces.py</c>'s CLR-mapped NumPy objects
        ///     (every bit generator NumPy ships, the seed sequences, the iterator objects, …) plus the two
        ///     array types whose instance surface is the masked/typed half of ndarray. Keyed by the
        ///     short owner id used in coverage ids.
        /// </summary>
        public static readonly (string Id, Type Type, bool DeclaredOnly)[] ObjectOwners =
        [
            ("Generator", typeof(Generator), false),
            ("SeedSequence", typeof(SeedSequence), false),
            ("BitGenerator", typeof(BitGenerator), false),
            ("PCG64", typeof(PCG64), false),
            ("PCG64DXSM", typeof(PCG64DXSM), false),
            ("Philox", typeof(Philox), false),
            ("SFC64", typeof(SFC64), false),
            ("MT19937", typeof(MT19937), false),
            ("NDUFunc", typeof(NDUFunc), false),
            ("NumpyVersion", typeof(np.lib.NumpyVersion), true),
            ("AxisError", typeof(AxisError), true),
            ("__array_namespace_info__", typeof(np.__array_namespace_info__), true),
            ("NDIterator", typeof(np.NDIterator), false),
            ("FlatIterator", typeof(np.FlatIterator), false),
            ("NDIndex", typeof(np.NDIndex), false),
            ("NDEnumerate", typeof(np.NDEnumerate), false),
            ("Broadcast", typeof(np.Broadcast), false),
            ("DType", typeof(DType), false),
            ("finfo", typeof(finfo), false),
            ("iinfo", typeof(iinfo), false),
            ("NDArrayFlags", typeof(NDArrayFlags), false),
            ("poly1d", typeof(poly1d), false),
            ("NpzFile", typeof(NumSharp.IO.NpzFile), false),
            ("NDMaskedArray", typeof(NDMaskedArray), false),
            // NDArray<T>'s inherited NDArray surface is the ndarray module's; only its OWN members count.
            ("NDArray<T>", typeof(NumSharp.Generic.NDArray<>), true),
            // NDMatrix (numpy.matrix): the members it declares — the matrix-only ones and every ndarray member it
            // re-declares to return a matrix. What it merely inherits is the ndarray module's.
            ("NDMatrix", typeof(NDMatrix), true),
            // NDCharArray (numpy.char.chararray): the members it declares — the stripping indexers and enumerator and every
            // ndarray member it re-declares to return a chararray. What it merely inherits is the ndarray module's.
            ("NDCharArray", typeof(NDCharArray), true),
            ("NDMemmap", typeof(NDMemmap), true),
            ..typeof(np.ufunc).GetNestedTypes(BindingFlags.Public)
                .Where(type => type != typeof(np.ufunc.ma))
                .Select(type => ($"np.ufunc.{type.Name}", type, true)),
            ..typeof(np.ufunc.ma).GetNestedTypes(BindingFlags.Public)
                .Select(type => ($"np.ufunc.ma.{type.Name}", type, true)),
            // NDListArray (numpy.char's object array of lists): it holds NumSharp arrays (the pieces and the element
            // ranges), and every member that moves the lists builds new ones.
            ("NDListArray", typeof(NDListArray), false),
            // numpy.polynomial's six series classes: each concrete class with every member NDPolyBase (the port of
            // ABCPolyBase) gives it, as coverage/object_surfaces.py credits them.
            ("NDPolynomial", typeof(NDPolynomial), false),
            ("NDChebyshev", typeof(NDChebyshev), false),
            ("NDLegendre", typeof(NDLegendre), false),
            ("NDLaguerre", typeof(NDLaguerre), false),
            ("NDHermite", typeof(NDHermite), false),
            ("NDHermiteE", typeof(NDHermiteE), false),
            // Their class objects (NDChebyshev.Class, p.__class__): NumPy's class attributes domain / window / maxpower /
            // basis_name under NumPy's names, __name__ / __module__, the printed <class '...'> and the conversion to the
            // CLR type. domain / window hand out the process-wide shared arrays (Ownership.SharedArrays).
            ("NDPolyClass", typeof(NDPolyClass), false),
        ];

        /// <summary>
        ///     The types whose operators are enumerated, with their owner id: the array types, plus every
        ///     <see cref="ObjectOwners"/> type that declares <c>op_*</c> members. The completeness gate fails when
        ///     an object owner declares an operator but is missing here (see
        ///     <see cref="LeakSurfaceCoverageTests.EveryInventoryMember_IsLeakAudited"/>), so a new operator on,
        ///     say, <see cref="finfo"/> cannot ship leak-unaudited.
        /// </summary>
        public static readonly (string Id, Type Type)[] OperatorOwners =
        {
            ("ndarray", typeof(NDArray)),
            ("NDArray<T>", typeof(NumSharp.Generic.NDArray<>)),
            ("NDMaskedArray", typeof(NDMaskedArray)),
            ("NDMatrix", typeof(NDMatrix)),
            // NDCharArray's implicit conversions from a C# string / byte[] (the 0-d stand-ins its typed indexer setters take).
            ("NDCharArray", typeof(NDCharArray)),
            // NDListArray's comparisons, + (concatenation) and * (repetition): each builds a new bool array or list array.
            ("NDListArray", typeof(NDListArray)),
            // Object owners with operators: DType's conversions and safe-cast ordering, the flags object's
            // equality, and poly1d's arithmetic (which allocates a new polynomial per call).
            ("DType", typeof(DType)),
            ("NDArrayFlags", typeof(NDArrayFlags)),
            ("poly1d", typeof(poly1d)),
            // The series classes' Python operators (each concrete class declares its own set, typed with itself), and the
            // base class's set, which binds where a series is typed NDPolyBase.
            ("NDPolyBase", typeof(NDPolyBase)),
            ("NDPolynomial", typeof(NDPolynomial)),
            ("NDChebyshev", typeof(NDChebyshev)),
            ("NDLegendre", typeof(NDLegendre)),
            ("NDLaguerre", typeof(NDLaguerre)),
            ("NDHermite", typeof(NDHermite)),
            ("NDHermiteE", typeof(NDHermiteE)),
            // The class object's conversion to its CLR type (convert(kind: NDLegendre.Class) binds the Type parameter).
            ("NDPolyClass", typeof(NDPolyClass)),
        };

        /// <summary>Whether <paramref name="type"/> declares (not inherits) at least one public static <c>op_*</c> member.</summary>
        /// <param name="type">The owner type.</param>
        /// <returns>True when the type declares an operator or conversion.</returns>
        public static bool DeclaresOperators(Type type)
            => type.GetMethods(BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly)
                   .Any(m => m.IsSpecialName && m.Name.StartsWith("op_", StringComparison.Ordinal));

        /// <summary>Every surface member, in a stable (owner, name) order.</summary>
        /// <returns>The full list.</returns>
        public static IReadOnlyList<SurfaceMember> Enumerate()
        {
            var core = typeof(np).Assembly;
            var list = new List<SurfaceMember>();

            // ---- [ModuleName] modules: the inventory tool's discovery, verbatim ----
            const BindingFlags ModuleFlags = BindingFlags.Public | BindingFlags.Static | BindingFlags.Instance | BindingFlags.DeclaredOnly;
            foreach (var type in core.GetExportedTypes())
            {
                var module = type.GetCustomAttribute<ModuleNameAttribute>(inherit: false);
                if (module is null)
                    continue;
                AddMembers(list, module.Name, type, ModuleFlags, core);
            }

            // ---- operators ----
            foreach (var (id, type) in OperatorOwners)
            {
                foreach (var g in type.GetMethods(BindingFlags.Public | BindingFlags.Static | BindingFlags.DeclaredOnly)
                             .Where(m => m.IsSpecialName && m.Name.StartsWith("op_", StringComparison.Ordinal))
                             .GroupBy(m => m.Name, StringComparer.Ordinal))
                    list.Add(new SurfaceMember($"{id}.{g.Key}", id, g.Key, SurfaceKind.Operator, type, g.Cast<MemberInfo>().ToArray()));
            }

            // ---- object surfaces ----
            foreach (var (id, type, declaredOnly) in ObjectOwners)
            {
                var flags = BindingFlags.Public | BindingFlags.Static | BindingFlags.Instance |
                            (declaredOnly ? BindingFlags.DeclaredOnly : BindingFlags.FlattenHierarchy);
                AddMembers(list, id, type, flags, core);
            }

            return list.OrderBy(m => m.Owner, StringComparer.Ordinal).ThenBy(m => m.Name, StringComparer.Ordinal).ToList();
        }

        /// <summary>Adds one owner's methods, properties and fields (declared in the Core assembly, special names excluded).</summary>
        /// <param name="list">The accumulating list.</param>
        /// <param name="owner">The owner id.</param>
        /// <param name="type">The owner type.</param>
        /// <param name="flags">Reflection flags (DeclaredOnly for modules, FlattenHierarchy for objects).</param>
        /// <param name="core">The NumSharp.Core assembly (members declared elsewhere — System.Object's — are excluded).</param>
        private static void AddMembers(List<SurfaceMember> list, string owner, Type type, BindingFlags flags, Assembly core)
        {
            foreach (var g in type.GetMethods(flags)
                         .Where(m => !m.IsSpecialName && m.DeclaringType?.Assembly == core)
                         .GroupBy(m => m.Name, StringComparer.Ordinal))
                list.Add(new SurfaceMember($"{owner}.{g.Key}", owner, g.Key, SurfaceKind.Method, type, g.Cast<MemberInfo>().ToArray()));

            foreach (var g in type.GetProperties(flags)
                         .Where(p => p.DeclaringType?.Assembly == core)
                         .GroupBy(p => p.Name, StringComparer.Ordinal))
            {
                bool indexer = g.Any(p => p.GetIndexParameters().Length > 0);
                list.Add(new SurfaceMember($"{owner}.{g.Key}", owner, g.Key, indexer ? SurfaceKind.Indexer : SurfaceKind.Property,
                                           type, g.Cast<MemberInfo>().ToArray()));
            }

            foreach (var g in type.GetFields(flags)
                         .Where(f => f.DeclaringType?.Assembly == core)
                         .GroupBy(f => f.Name, StringComparer.Ordinal))
                list.Add(new SurfaceMember($"{owner}.{g.Key}", owner, g.Key, SurfaceKind.Field, type, g.Cast<MemberInfo>().ToArray()));
        }
    }

    /// <summary>
    ///     Everything the completeness gate may credit a surface member with — the observations of the four
    ///     runs of the process — so <see cref="LeakSurfaceCoverageTests.Resolve"/> can only ever credit what
    ///     was actually MEASURED, never what was merely declared (a catalogue entry that could not run, a
    ///     property whose target could not be built, a LAPACK op key listed for a backend pass that did not
    ///     measure it).
    /// </summary>
    /// <param name="Corpus">The shared corpus sweep (<see cref="UndisposedIntermediateTests.SharedSweep"/>).</param>
    /// <param name="Catalogue">The shared catalogue run (<see cref="UndisposedIntermediateTests.SharedCatalogue"/>).</param>
    /// <param name="Properties">The shared property/field read run (<see cref="UndisposedIntermediateTests.SharedPropertyReads"/>).</param>
    /// <param name="Backend">The shared backend pass (<see cref="UndisposedIntermediateTests.SharedBackendSweep"/>).</param>
    internal sealed record LeakCoverageEvidence(
        UndisposedIntermediateTests.SweepResult Corpus,
        UndisposedIntermediateTests.DirectRunResult Catalogue,
        UndisposedIntermediateTests.DirectRunResult Properties,
        UndisposedIntermediateTests.BackendSweepResult Backend)
    {
        /// <summary>
        ///     Whether the corpus sweep exercised <paramref name="key"/> on a SUCCESS path — a confirmed
        ///     measurement, or one a GC made inconclusive (the case ran; never red). An op whose every case
        ///     raised is NOT credited: its success path went unaudited.
        /// </summary>
        /// <param name="key">An op key or derived coverage key (<c>rnd:…</c>, <c>grnd:…</c>, <c>index.get</c>); null is never covered.</param>
        /// <returns>True when the corpus audited the key's success path.</returns>
        public bool CorpusAudited(string key)
            => key != null && (Corpus.MeasuredByOp.GetValueOrDefault(key) > 0 || Corpus.InconclusiveIds.Contains(key));

        /// <summary>
        ///     The route label crediting backend-only op key <paramref name="op"/>: measured by the backend pass,
        ///     or — on a host where no CBLAS/LAPACK library loads — credited as skipped, exactly as the host-pinned
        ///     parity tiers go Inconclusive there instead of red. Null when the pass ran and did NOT measure it.
        /// </summary>
        /// <param name="op">A corpus op key in <see cref="UndisposedIntermediateTests.BackendOnlyOpKeys"/>.</param>
        /// <returns>The route label, or null when uncovered.</returns>
        public string BackendRoute(string op)
        {
            if (Backend.SkipReason != null)
                return "corpus: backend pass (skipped: no CBLAS/LAPACK library)";
            return Backend.Attempted(op) ? "corpus: backend pass" : null;
        }
    }

    /// <summary>
    ///     COMPLETENESS gate for the leak audit: every member of the NumPy-facing public surface
    ///     (<see cref="LeakSurface"/> — the ApiInventory modules, the operators, the mapped object
    ///     surfaces) must be LEAK-MEASURED somewhere — a measured corpus case (any family of
    ///     <see cref="UndisposedIntermediateTests.SharedSweep"/>, or the backend pass for the LAPACK-only
    ///     ops), a <see cref="LeakCatalogue"/> entry, or (properties and fields) the reflective read gate.
    ///     A new public API therefore cannot ship leak-unaudited: it fails here until it gains corpus
    ///     rows or a catalogue entry.
    /// </summary>
    /// <remarks>
    ///     <para>Credit follows MEASUREMENT, not declaration: a catalogue entry or property read counts only when
    ///     its run actually exercised the member (<see cref="UndisposedIntermediateTests.DirectRunResult.Attempted"/>),
    ///     and a LAPACK-only op only when the backend pass measured it — an entry whose warm invocation throws
    ///     therefore leaves its member uncovered here as well as failing its own gate.</para>
    ///     <para>The resolution maps below are the ONLY place a member is credited through a differently
    ///     named corpus key; each one is checked against the reflected surface (a renamed member makes
    ///     its mapping fail instead of rotting), and every catalogue id must name a real member.</para>
    /// </remarks>
    [TestClass]
    [DoNotParallelize]   // reads the shared sweep, which measures process-global pool counters
    [TestCategory(Cpu.CpuProfileChild.SweepCategory)]
    public class LeakSurfaceCoverageTests
    {
        /// <summary>
        ///     np.linalg member → the corpus op key whose case invokes it (OpRegistry spells the linalg
        ///     products by their bare names; a key named like an np.* function — <c>trace</c>, <c>outer</c> —
        ///     calls the np.* one, which is why the Array-API forms are catalogue entries, not mapped here).
        /// </summary>
        internal static readonly Dictionary<string, string> LinalgOpKeys = new(StringComparer.Ordinal)
        {
            ["cholesky"] = "cholesky", ["cond"] = "cond", ["det"] = "det", ["eig"] = "eig", ["eigh"] = "eigh",
            ["eigvals"] = "eigvals", ["eigvalsh"] = "eigvalsh", ["inv"] = "inv", ["lstsq"] = "lstsq",
            ["matrix_norm"] = "matrix_norm", ["matrix_power"] = "matrix_power", ["matrix_rank"] = "matrix_rank",
            ["multi_dot"] = "multi_dot", ["norm"] = "norm", ["pinv"] = "pinv", ["qr"] = "qr",
            ["slogdet"] = "slogdet", ["solve"] = "solve", ["svd"] = "svd", ["svdvals"] = "svdvals",
            ["tensorinv"] = "tensorinv", ["tensorsolve"] = "tensorsolve", ["vector_norm"] = "vector_norm",
        };

        /// <summary>
        ///     np.random (NumPyRandom) members credited through a stream/state corpus key other than
        ///     <c>rnd:&lt;name&gt;</c>: the state ops have their own keys, <c>random</c> is the
        ///     <c>random_sample</c> alias, and <c>bytes</c>/<c>random_integers</c> ride the Generator tier's
        ///     RandomState helpers (<c>OpRegistry.GeneratorDraw</c>).
        /// </summary>
        internal static readonly Dictionary<string, string> RandomOpKeys = new(StringComparer.Ordinal)
        {
            ["random"] = "rnd:random_sample",
            ["seed"] = "seed",
            ["set_state"] = "set_state",
            ["get_state"] = "get_state",
            ["bytes"] = "grnd:rs_bytes",
            ["random_integers"] = "grnd:random_integers",
        };

        /// <summary>
        ///     NDMatrix operator → the matrix tier's op keys whose cases invoke it (<c>OpRegistry.Matrix.cs</c> maps
        ///     Python's dunder names onto the C# operators, so the corpus sweep measures them; every other owner's
        ///     operators are catalogue-only). An operator is credited when ANY of its keys was measured.
        /// </summary>
        internal static readonly Dictionary<string, string[]> MatrixOperatorKeys = new(StringComparer.Ordinal)
        {
            ["op_Multiply"] = new[] { "matrix.__mul__", "matrix.__rmul__" },
            ["op_Addition"] = new[] { "matrix.__add__", "matrix.__radd__" },
            ["op_Subtraction"] = new[] { "matrix.__sub__", "matrix.__rsub__" },
            ["op_Division"] = new[] { "matrix.__truediv__", "matrix.__rtruediv__" },
            ["op_Modulus"] = new[] { "matrix.__mod__", "matrix.__rmod__" },
            ["op_BitwiseAnd"] = new[] { "matrix.__and__", "matrix.__rand__" },
            ["op_BitwiseOr"] = new[] { "matrix.__or__", "matrix.__ror__" },
            ["op_ExclusiveOr"] = new[] { "matrix.__xor__", "matrix.__rxor__" },
            ["op_LeftShift"] = new[] { "matrix.__lshift__" },
            ["op_RightShift"] = new[] { "matrix.__rshift__" },
            ["op_UnaryNegation"] = new[] { "matrix.__neg__" },
            ["op_UnaryPlus"] = new[] { "matrix.__pos__" },
            ["op_OnesComplement"] = new[] { "matrix.__invert__" },
            ["op_Equality"] = new[] { "matrix.__eq__" },
            ["op_Inequality"] = new[] { "matrix.__ne__" },
            ["op_LessThan"] = new[] { "matrix.__lt__" },
            ["op_GreaterThan"] = new[] { "matrix.__gt__" },
            ["op_LessThanOrEqual"] = new[] { "matrix.__le__" },
            ["op_GreaterThanOrEqual"] = new[] { "matrix.__ge__" },
        };

        /// <summary>
        ///     The series classes' owner ids → the polyclass tier's key prefix: <c>gen_oracle.py gen_polyclass</c> keys a
        ///     member <c>&lt;module&gt;.&lt;Class&gt;.&lt;name&gt;</c> (the constructor <c>&lt;module&gt;.&lt;Class&gt;</c>), and
        ///     <c>OpRegistry.PolyClass.cs</c> calls the class's own member for it.
        /// </summary>
        internal static readonly Dictionary<string, string> PolyClassKeyPrefixes = new(StringComparer.Ordinal)
        {
            ["NDPolynomial"] = "polynomial.Polynomial",
            ["NDChebyshev"] = "chebyshev.Chebyshev",
            ["NDLegendre"] = "legendre.Legendre",
            ["NDLaguerre"] = "laguerre.Laguerre",
            ["NDHermite"] = "hermite.Hermite",
            ["NDHermiteE"] = "hermite_e.HermiteE",
        };

        /// <summary>
        ///     A series class's C# spellings of NumPy members → the Python names whose polyclass cases invoke them (every
        ///     other member keeps NumPy's name, <c>__call__</c> included): <c>foreach</c> (its <c>__iter__</c> case
        ///     enumerates the series), <c>ToString()</c> and the <c>IFormattable</c> overload (the <c>__str__</c> case
        ///     compares <c>ToString()</c> with <c>__str__()</c>, the <c>__format__</c> case <c>string.Format</c> with
        ///     <c>__format__</c>), <c>Equals</c> (what <c>__eq__</c> and <c>==</c> run) and <c>Deconstruct</c> (the full fit's
        ///     <c>var (series, status) = fit(...)</c>). Each key must name a live series-class member: the completeness gate
        ///     lists a key that no longer does as stale, so a member renamed to NumPy's spelling cannot leave its mapping
        ///     behind.
        /// </summary>
        internal static readonly Dictionary<string, string[]> PolyClassMemberNames = new(StringComparer.Ordinal)
        {
            ["GetEnumerator"] = new[] { "__iter__" },
            ["ToString"] = new[] { "__str__", "__format__" },
            ["Equals"] = new[] { "__eq__", "__ne__" },
            ["Deconstruct"] = new[] { "fit" },
        };

        /// <summary>
        ///     The series classes' operators → the dunder names the polyclass registry spells with them (it binds both
        ///     operands dynamically, so each concrete class's own operator runs; the equality operators are NDPolyBase's
        ///     alone, measured through every class's <c>__eq__</c> / <c>__ne__</c> cases).
        /// </summary>
        internal static readonly Dictionary<string, string[]> PolyClassOperatorNames = new(StringComparer.Ordinal)
        {
            ["op_Addition"] = new[] { "__add__", "__radd__" },
            ["op_Subtraction"] = new[] { "__sub__", "__rsub__" },
            ["op_Multiply"] = new[] { "__mul__", "__rmul__" },
            ["op_Division"] = new[] { "__truediv__", "__rtruediv__" },
            ["op_Modulus"] = new[] { "__mod__", "__rmod__" },
            ["op_UnaryNegation"] = new[] { "__neg__" },
            ["op_UnaryPlus"] = new[] { "__pos__" },
            ["op_Equality"] = new[] { "__eq__" },
            ["op_Inequality"] = new[] { "__ne__" },
        };

        /// <summary>
        ///     The polyclass corpus keys that invoke a series-class member: the owner's key prefix with the member's Python
        ///     name(s); an operator of a concrete class maps through <see cref="PolyClassOperatorNames"/>, and an operator of
        ///     <see cref="NDPolyBase"/> to every class's keys of that name (its equality operators are the only ones a dynamic
        ///     call binds; its arithmetic ones are the catalogue's).
        /// </summary>
        /// <param name="m">A surface member.</param>
        /// <returns>The keys, or an empty sequence when the member's owner is not a series class.</returns>
        internal static IEnumerable<string> PolyClassKeys(SurfaceMember m)
        {
            if (m.Kind == SurfaceKind.Operator)
            {
                if (!PolyClassOperatorNames.TryGetValue(m.Name, out var dunders))
                    yield break;
                IEnumerable<string> prefixes = m.Owner == "NDPolyBase"
                    ? (m.Name is "op_Equality" or "op_Inequality" ? PolyClassKeyPrefixes.Values : Array.Empty<string>())
                    : PolyClassKeyPrefixes.TryGetValue(m.Owner, out var own) ? new[] { own } : Array.Empty<string>();
                foreach (string prefix in prefixes)
                    foreach (string dunder in dunders)
                        yield return prefix + "." + dunder;
                yield break;
            }

            if (!PolyClassKeyPrefixes.TryGetValue(m.Owner, out var keyPrefix))
                yield break;
            foreach (string name in PolyClassMemberNames.TryGetValue(m.Name, out var names) ? names : new[] { m.Name })
                yield return keyPrefix + "." + name;
        }

        /// <summary>
        ///     The completeness verdict: lists every surface member no measurement covers, then every
        ///     stale mapping/catalogue id and every object owner whose operators are not enumerated. See the
        ///     class remarks for the resolution order.
        /// </summary>
        /// <remarks>
        ///     Reads all four shared runs (corpus sweep, catalogue, property reads, backend pass), so run in
        ///     isolation it pays for each of them once; in a ScopeAudit/FuzzMatrix run they are already built.
        /// </remarks>
        /// <exception cref="AssertFailedException">A member is unaudited, a mapping/catalogue id is stale, or an
        /// object owner declares operators outside <see cref="LeakSurface.OperatorOwners"/>.</exception>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [TestCategory("ScopeAudit")]
        public void EveryInventoryMember_IsLeakAudited()
        {
            var evidence = new LeakCoverageEvidence(
                UndisposedIntermediateTests.SharedSweep.Value,
                UndisposedIntermediateTests.SharedCatalogue.Value,
                UndisposedIntermediateTests.SharedPropertyReads.Value,
                UndisposedIntermediateTests.SharedBackendSweep.Value);
            var declaredCatalogue = LeakCatalogue.ApiIds;
            var surface = LeakSurface.Enumerate();
            var ids = new HashSet<string>(surface.Select(m => m.Id), StringComparer.Ordinal);

            var missing = new List<string>();
            var byRoute = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var m in surface)
            {
                string route = Resolve(m, evidence);
                if (route == null)
                {
                    // Say WHY when a declaration exists without a measurement — that is a broken entry or
                    // target, not a missing one, and the fix is different.
                    string why = declaredCatalogue.Contains(m.Id)
                        ? "a catalogue entry is DECLARED but was never measured (it is a harness error — see the catalogue gate's list)"
                        : m.Kind is SurfaceKind.Property or SurfaceKind.Field
                            ? "the reflective read never exercised it (no read target could be built — see the read gate's harness errors)"
                            : "no measured corpus case, backend-pass op, catalogue entry or reflective read covers it";
                    missing.Add($"{m.Id} ({m.Kind}) — {why}");
                }
                else
                    byRoute[route] = byRoute.GetValueOrDefault(route) + 1;
            }

            // Self-retirement: every mapping and catalogue id must name a live member.
            var stale = new List<string>();
            foreach (var id in declaredCatalogue)
                if (!ids.Contains(id))
                    stale.Add($"catalogue entry '{id}' names no surface member (renamed/removed API, or a typo)");
            foreach (var name in LinalgOpKeys.Keys)
                if (!ids.Contains("np.linalg." + name))
                    stale.Add($"LinalgOpKeys entry '{name}' names no np.linalg member");
            foreach (var name in RandomOpKeys.Keys)
                if (!ids.Contains("np.random." + name))
                    stale.Add($"RandomOpKeys entry '{name}' names no np.random member");
            // A C# spelling of a NumPy member must still exist on the series classes: once a member takes NumPy's own
            // name (Call became __call__), its mapping would route a vanished name and hide nothing — stale, not harmless.
            foreach (var name in PolyClassMemberNames.Keys)
                if (!PolyClassKeyPrefixes.Keys.Any(owner => ids.Contains(owner + "." + name)))
                    stale.Add($"PolyClassMemberNames entry '{name}' names no series-class member");
            // A module-qualified key ("legendre.leggauss") is a numpy.polynomial submodule's member, "np.polynomial." + key;
            // a class-qualified one ("chebyshev.Chebyshev.fit") a series class's member (PolyClassKeys).
            var polyClassKeys = new HashSet<string>(surface.SelectMany(PolyClassKeys), StringComparer.Ordinal);
            foreach (var op in UndisposedIntermediateTests.BackendOnlyOpKeys)
                if (!LinalgOpKeys.ContainsValue(op) && !ids.Contains("np." + op) && !ids.Contains("np.polynomial." + op)
                    && !polyClassKeys.Contains(op))
                    stale.Add($"BackendOnlyOpKeys entry '{op}' maps to no np / np.linalg / np.polynomial / series-class member");

            // Operator enumeration must track the owners: an object owner that gains an operator (or a
            // conversion) outside OperatorOwners would be invisible to this gate, not merely uncovered.
            foreach (var (id, type, _) in LeakSurface.ObjectOwners)
                if (LeakSurface.DeclaresOperators(type) && !LeakSurface.OperatorOwners.Any(o => o.Type == type))
                    stale.Add($"object owner '{id}' declares op_* members but is missing from LeakSurface.OperatorOwners");

            Console.WriteLine($"[leak-surface] members={surface.Count} covered={surface.Count - missing.Count} " +
                              $"missing={missing.Count} catalogueIds={declaredCatalogue.Count} " +
                              $"measuredOpKeys={evidence.Corpus.MeasuredByOp.Count}" +
                              (evidence.Backend.SkipReason != null ? $" backendSkipped=({evidence.Backend.SkipReason})" : "") + "\n  " +
                              string.Join("\n  ", byRoute.OrderByDescending(k => k.Value).Select(k => $"{k.Key}: {k.Value}")));

            var problems = missing.Concat(stale).ToList();
            if (problems.Count > 0)
                Assert.Fail($"{missing.Count} surface members are not leak-audited and {stale.Count} mappings are stale:\n  " +
                            string.Join("\n  ", problems.Take(400)));
        }

        /// <summary>
        ///     Resolves which MEASUREMENT covers <paramref name="m"/>, or null when none does. Order:
        ///     properties/fields → the reflective read gate (it attempts EVERY one); then, for every kind, a
        ///     catalogue entry that ran; indexers → the index tiers (ndarray only); operators → catalogue only;
        ///     methods → a measured corpus key (per-owner naming + the alias maps), then the backend pass.
        /// </summary>
        /// <param name="m">The surface member.</param>
        /// <param name="ev">The four shared runs' observations.</param>
        /// <returns>A route label (for the rollup), or null when uncovered.</returns>
        internal static string Resolve(SurfaceMember m, LeakCoverageEvidence ev)
        {
            bool Has(string key) => ev.CorpusAudited(key);

            if (m.Kind is SurfaceKind.Property or SurfaceKind.Field)
            {
                if (ev.Properties.Attempted(m.Id))
                    return "reflective read";
                if (ev.Properties.Skipped(m.Id))
                    return "reflective read (backend skipped)";
                // Not read (its target could not be built): a catalogue entry may still cover it below.
            }

            if (ev.Catalogue.Attempted(m.Id))
                return "catalogue";
            if (ev.Catalogue.Skipped(m.Id))
                return "catalogue (backend skipped)";

            if (m.Owner == "NDUFunc" && Has("ufunc." + (m.Name == nameof(ToString) ? "__str__" : m.Name)))
                return "corpus: ufunc objects";

            if (m.Owner is "SeedSequence" or "BitGenerator" or "PCG64" or "PCG64DXSM" or "MT19937" or "Philox" or "SFC64" or "Generator" or "np.random")
            {
                string owner = m.Owner == "np.random" ? "RandomState" : m.Owner;
                if (Has($"random.{owner}.{m.Name}"))
                    return "corpus: random object protocols";
            }

            if (m.Kind is SurfaceKind.Property or SurfaceKind.Field)
                return null;

            if (m.Kind == SurfaceKind.Indexer)
                return m.Owner == "ndarray" && Has("index.get") && Has("index.set") ? "corpus: index tiers" : null;

            if (m.Kind == SurfaceKind.Operator)
            {
                // Operators are catalogue-only (the corpus drives np.* functions) — except the matrix tier, whose
                // registry calls the C# operators for Python's dunder methods.
                if (m.Owner == "NDMatrix" && MatrixOperatorKeys.TryGetValue(m.Name, out var matrixKeys)
                    && matrixKeys.Any(Has))
                    return "corpus: matrix operators";
                if (m.Owner == "DType" && m.Name == "op_Multiply" && Has("dtype.__mul__") && Has("dtype.__rmul__"))
                    return "corpus: dtype repetition operators";
                // ... and the polyclass tier, whose registry spells NumPy's operators with the series classes' C# ones.
                if (PolyClassKeys(m).Any(Has))
                    return "corpus: polyclass operators";
                return null;
            }

            if (m.Owner.StartsWith("np.ufunc.", StringComparison.Ordinal))
            {
                // Masked methods share the ma corpus namespace with the rest of numpy.ma.
                string prefix = m.Owner.StartsWith("np.ufunc.ma.", StringComparison.Ordinal) ? "np.ufunc." : "np.";
                if (Has(m.Id[prefix.Length..]))
                    return "corpus: ufunc";
            }

            switch (m.Owner)
            {
                case "Broadcast":
                    return Has("broadcast." + m.Name) ? "corpus: broadcast protocols" : null;
                case "FlatIterator":
                    return Has("flatiter." + m.Name) ? "corpus: flat iterator protocols" : null;
                case "NDEnumerate":
                    return Has("ndenumerate." + m.Name) ? "corpus: ndenumerate protocols" : null;
                case "NDIndex":
                    return Has("ndindex." + m.Name) ? "corpus: ndindex protocols" : null;
                case "NDIterator":
                    return Has("nditer." + m.Name) ? "corpus: nditer protocols" : null;
                case "np":
                    if (Has(m.Name))
                        return "corpus: np";
                    if (OracleSurfaceCoverageTests.EquivalentAliases.TryGetValue(m.Name, out var npCanonical) && Has(npCanonical))
                        return "corpus: np alias";
                    if (UndisposedIntermediateTests.BackendOnlyOpKeys.Contains(m.Name))
                        return ev.BackendRoute(m.Name);
                    return null;
                case "ndarray":
                    if (Has("array_operator:ndarray." + m.Name))
                        return "corpus: ndarray operators";
                    if (Has("ndarray." + m.Name))
                        return "corpus: ndarray";
                    if (OracleSurfaceCoverageTests.NdarrayAliases.TryGetValue(m.Name, out var ndTarget) && Has(ndTarget))
                        return "corpus: ndarray alias";
                    return null;
                case "np.ma":
                    if (Has("ma." + m.Name))
                        return "corpus: ma";
                    if (OracleSurfaceCoverageTests.MaAliases.TryGetValue(m.Name, out var maTarget) && Has(maTarget))
                        return "corpus: ma alias";
                    return null;
                case "np.ma.mrecords":
                    return Has("ma.mrecords." + m.Name) ? "corpus: masked records" : null;
                case "np.rec":
                    return Has("rec." + m.Name) ? "corpus: rec" : null;
                case "np.lib.recfunctions":
                    return Has("recfunctions." + m.Name) ? "corpus: recfunctions" : null;
                case "np.emath":
                    return Has("emath." + m.Name) ? "corpus: emath" : null;
                case "np.dtypes":
                    return Has("dtypes." + m.Name) ? "corpus: dtypes" : null;
                case "np.ctypeslib":
                    return Has("ctypeslib." + m.Name) ? "corpus: ctypeslib" : null;
                // numpy.polynomial submodules: module-qualified corpus keys ("chebyshev.chebval", plan D5) —
                // the key's prefix is the submodule's own name, so np.polynomial.X.f maps to "X.f"
                // (polyutils included: "polyutils.mapparms").
                case "np.polynomial.polynomial":
                case "np.polynomial.chebyshev":
                case "np.polynomial.legendre":
                case "np.polynomial.laguerre":
                case "np.polynomial.hermite":
                case "np.polynomial.hermite_e":
                case "np.polynomial.polyutils":
                {
                    string key = m.Owner.Substring("np.polynomial.".Length) + "." + m.Name;
                    if (Has(key))
                        return "corpus: polynomial";
                    // A function whose every success needs LAPACK (the Gauss quadratures' eigvalsh): the backend pass.
                    return UndisposedIntermediateTests.BackendOnlyOpKeys.Contains(key) ? ev.BackendRoute(key) : null;
                }
                // The numpy.polynomial package itself: its function set_default_printstyle is keyed bare (the polyprint
                // tier; a "polynomial." key would name the numpy.polynomial.polynomial submodule).
                case "np.polynomial":
                    return Has(m.Name) ? "corpus: polynomial" : null;
                case "np.fft":
                    return Has(m.Name) ? "corpus: fft" : null;
                case "np.linalg":
                    if (LinalgOpKeys.TryGetValue(m.Name, out var linKey))
                    {
                        if (Has(linKey))
                            return "corpus: linalg";
                        if (UndisposedIntermediateTests.BackendOnlyOpKeys.Contains(linKey))
                            return ev.BackendRoute(linKey);
                    }
                    return null;
                case "np.random":
                    if (Has("rnd:" + m.Name))
                        return "corpus: rnd stream";
                    if (RandomOpKeys.TryGetValue(m.Name, out var rndKey) && Has(rndKey))
                        return "corpus: random state/helper";
                    // The random-API tier invokes every overload by signature; its NumPy-level member for an np.random
                    // (NumPyRandom) method is RandomState.<name> ...
                    if (Has("random_api:RandomState." + m.Name))
                        return "corpus: random_api";
                    // ... except numpy.random's classes called through the module (np.random.PCG64(42),
                    // np.random.SeedSequence(...), np.random.Generator(bit_generator)): NumPyRandom's factory methods,
                    // which the tier records under the class's own NumPy name — the key their constructor cases share,
                    // both replayed by the sweep (G2 proves each factory overload has cases of its own).
                    return Has("random_api:" + m.Name) ? "corpus: random_api" : null;
                case "NDMatrix":
                    // The matrix tier keys every member as matrix.<name> (gen_matrix_oracle.py).
                    return Has("matrix." + m.Name) ? "corpus: matrix" : null;
                case "NDMaskedArray":
                    if (Has("array_operator:ma.MaskedArray." + m.Name))
                        return "corpus: masked operators";
                    return Has("ma.MaskedArray." + (m.Name switch
                    {
                        "GetImag" => "get_imag",
                        "GetReal" => "get_real",
                        _ => m.Name,
                    })) ? "corpus: masked array" : null;
                case "NDMemmap":
                    return Has("memmap." + (m.Name == "Item" ? "item" : m.Name)) ? "corpus: memmap" : null;
                case "NDCharArray":
                    return Has("char.chararray." + m.Name) ? "corpus: chararray"
                        : Has("array_operator:char.chararray." + m.Name) ? "corpus: chararray operators" : null;
                case "NumpyVersion":
                    return Has("lib.NumpyVersion." + (m.Name == "ToString" ? "__repr__" : m.Name))
                        ? "corpus: NumpyVersion" : null;
                case "AxisError":
                    return Has("exceptions.AxisError." + m.Name) ? "corpus: AxisError" : null;
                case "__array_namespace_info__":
                    return Has("__array_namespace_info__." + m.Name) ? "corpus: array namespace metadata" : null;
                case "DType":
                    return Has("dtype." + m.Name) ? "corpus: dtype protocols" : null;
                case "poly1d":
                    return Has("poly1d." + m.Name) ? "corpus: polynomial protocols" : null;
                case "finfo":
                case "iinfo":
                    return Has(m.Owner + "." + m.Name) ? "corpus: machine limits" : null;
                // numpy.polynomial's series classes: the polyclass tier's <module>.<Class>.<name> keys. A class method whose
                // every success needs LAPACK (fit: lstsq) is measured by the backend pass.
                case "NDPolynomial":
                case "NDChebyshev":
                case "NDLegendre":
                case "NDLaguerre":
                case "NDHermite":
                case "NDHermiteE":
                    foreach (string key in PolyClassKeys(m))
                    {
                        if (Has(key))
                            return "corpus: polyclass";
                        if (UndisposedIntermediateTests.BackendOnlyOpKeys.Contains(key) && ev.BackendRoute(key) is { } route)
                            return route;
                    }
                    return null;
                case "Generator":
                    if (Has("grnd:" + m.Name))
                        return "corpus: grnd stream";
                    return Has("random_api:Generator." + m.Name) ? "corpus: random_api" : null;
                default:
                    return null;
            }
        }
    }
}
