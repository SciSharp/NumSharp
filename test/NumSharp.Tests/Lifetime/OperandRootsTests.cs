using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using NumSharp.Backends;
using NumSharp.Backends.Iteration;

namespace NumSharp.Tests.Lifetime
{
    /// <summary>
    ///     The OPERAND ROOTS of the woven NumSharp.Core, checked in its IL — the deterministic half of the fix for the lost
    ///     GC anchors the lifetime oracle found (LT01–LT31, <c>test/NumSharp.Tests.Oracle/Fuzz/Lifetime</c>). Every method
    ///     that opens an <see cref="NDScope"/> and takes an <see cref="NDArray"/> must call <see cref="NDScope.Anchor"/>
    ///     (the weaver roots its operands), every <see cref="NDAnchoredAttribute"/> method must, and so must the entry point
    ///     of each of the 31 fixed sites.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     <b>Why an IL check.</b> The lifetime oracle proves the class at run time, under a stress thread, in an optimized
    ///     child process — a race it wins with high probability, never with certainty. These tests read the woven IL of the
    ///     assembly the suite runs against, so a weaver regression (roots no longer injected), a site whose entry point lost
    ///     its attribute, or a new hand-written scope the weaver no longer sees fails on every run, in Debug as in Release
    ///     (the weave runs in both configurations).
    ///     </para>
    ///     <para>
    ///     <b>How calls are read.</b> <see cref="IlReader"/> walks a method's IL and resolves every call operand in the method's
    ///     generic context.
    ///     </para>
    /// </remarks>
    [TestClass]
    public class OperandRootsTests
    {
        /// <summary>
        ///     The library-wide invariant: a method that opens an NDScope (woven from <see cref="NDScopedAttribute"/>, or a
        ///     hand-written <c>NDScope.Open()</c>) and takes an NDArray parameter roots it — its body calls
        ///     <see cref="NDScope.Anchor"/>. A scope roots only the arrays it tracks, never the caller's operands.
        /// </summary>
        /// <exception cref="AssertFailedException">A scope-opening method with an NDArray parameter has no roots (the weaver
        ///     missed it), or the scan found too few scope-opening methods to mean anything.</exception>
        [TestMethod]
        public void EveryScopeOpeningMethod_RootsItsNDArrayParameters()
        {
            int scoped = 0;
            var unrooted = new List<string>();
            foreach (var m in AllMethods())
            {
                var calls = CalledMethods(m);
                if (!calls.Any(c => c.DeclaringType == typeof(NDScope) && c.Name == nameof(NDScope.Open)))
                    continue;
                scoped++;
                bool takesArray = m.GetParameters().Any(p => !p.ParameterType.IsByRef && typeof(NDArray).IsAssignableFrom(p.ParameterType));
                if (takesArray && !calls.Any(IsAnchor))
                    unrooted.Add(IlReader.Describe(m));
            }

            // About 600 methods open a scope (2026-10-09); far fewer means the scan stopped seeing them.
            Assert.IsTrue(scoped >= 400, $"only {scoped} scope-opening methods found: is the assembly woven, and the IL scan sound?");
            Assert.AreEqual(0, unrooted.Count, "scope-opening methods whose NDArray operands are not rooted:\n  " +
                                               string.Join("\n  ", unrooted.Take(40)));
        }

        /// <summary>Every <see cref="NDAnchoredAttribute"/> method calls <see cref="NDScope.Anchor"/> (the weaver wove it).</summary>
        /// <exception cref="AssertFailedException">An anchored method without roots, or no anchored method at all.</exception>
        [TestMethod]
        public void EveryAnchoredMethod_Roots()
        {
            var anchored = AllMethods().Where(m => m.IsDefined(typeof(NDAnchoredAttribute), inherit: false)).ToList();
            Assert.IsTrue(anchored.Count >= 10, $"only {anchored.Count} [NDAnchored] methods found");
            var unrooted = anchored.Where(m => !CalledMethods(m).Any(IsAnchor)).Select(IlReader.Describe).ToList();
            Assert.AreEqual(0, unrooted.Count, "[NDAnchored] methods without roots:\n  " + string.Join("\n  ", unrooted));
        }

        /// <summary>
        ///     The entry point of each of the 31 sites the lifetime oracle found roots its operands: the method that held the
        ///     operand while its kernel ran (or the scoped frame above it) now calls <see cref="NDScope.Anchor"/>.
        /// </summary>
        /// <param name="gap">The fixed gap id (for the failure message).</param>
        /// <param name="owner">The declaring type's name: <c>np</c>, <c>np.linalg</c>, <c>NDArray</c>, <c>DefaultEngine</c>,
        ///     <c>TensorEngine</c>, <c>NDIter</c>, <c>PowerSeriesModule</c>, <c>NDPolyEval</c>, <c>StringArraySlice</c> or
        ///     <c>UnmanagedStorage</c>.</param>
        /// <param name="name">The method name.</param>
        /// <param name="signature">The parameter type names, comma-separated (<c>Nullable`1</c> for an <c>int?</c>).</param>
        /// <exception cref="AssertFailedException">The entry point is missing, ambiguous, or does not root its operands.</exception>
        [TestMethod]
        [DataRow("LT01", "np", "take", "NDArray,NDArray,Nullable`1,NDArray,String")]
        [DataRow("LT02", "np", "put", "NDArray,NDArray,NDArray,String")]
        [DataRow("LT03", "UnmanagedStorage", "PlaceCore", "NDArray,NDArray,Object")]
        [DataRow("LT04", "UnmanagedStorage", "PutMaskCore", "NDArray,NDArray,Object")]
        [DataRow("LT05", "np", "take_along_axis", "NDArray,NDArray,Nullable`1")]
        [DataRow("LT06", "np", "put_along_axis", "NDArray,NDArray,NDArray,Nullable`1")]
        [DataRow("LT07", "NDArray", "where", "NDArray,NDArray,NDArray")]
        [DataRow("LT08", "np", "copyto", "NDArray,NDArray,String,NDArray")]
        [DataRow("LT09", "NDIter", "Copy", "NDArray,NDArray")]
        [DataRow("LT09", "NDIter", "CopyAs", "DType,NDArray,Char,TensorEngine")]
        [DataRow("LT10", "DefaultEngine", "MaxMinNumPy", "NDArray,Nullable`1,NDArray,Boolean,Object,NDArray,MinMaxOp,DType,Boolean")]
        [DataRow("LT11", "DefaultEngine", "ReduceAMax", "NDArray,Nullable`1,Boolean,DType,NDArray,Object,NDArray")]
        [DataRow("LT12", "np", "cumsum", "NDArray,Nullable`1,DType,NDArray")]
        [DataRow("LT12", "np", "cumprod", "NDArray,Nullable`1,DType,NDArray")]
        [DataRow("LT13", "np", "nancumsum", "NDArray,Nullable`1,DType,NDArray")]
        [DataRow("LT14", "np", "searchsorted", "NDArray,NDArray,String,NDArray")]
        [DataRow("LT15", "np", "digitize", "NDArray,NDArray,Boolean")]
        [DataRow("LT16", "np", "bincount", "NDArray,NDArray,Int32")]
        [DataRow("LT17", "np", "reciprocal", "NDArray,NDArray,NDArray,DType")]
        [DataRow("LT18", "np", "dot", "NDArray,NDArray,NDArray")]
        [DataRow("LT18", "TensorEngine", "Inner", "NDArray,NDArray")]
        [DataRow("LT19", "np", "matvec", "NDArray,NDArray,NDArray,Int32[][],Nullable`1,Boolean,DType,String,Char")]
        [DataRow("LT19", "np", "vecmat", "NDArray,NDArray,NDArray,Int32[][],Nullable`1,Boolean,DType,String,Char")]
        [DataRow("LT21", "np.linalg", "det", "NDArray")]
        [DataRow("LT21", "np.linalg", "inv", "NDArray")]
        [DataRow("LT21", "np.linalg", "solve", "NDArray,NDArray")]
        [DataRow("LT22", "NDArray", "convolve", "NDArray,String")]
        [DataRow("LT22", "NDArray", "correlate", "NDArray,String")]
        [DataRow("LT23", "PowerSeriesModule", "polyder", "Object,Int32,Object,Int32")]
        [DataRow("LT24", "PowerSeriesModule", "polyvander", "Object,Int32")]
        [DataRow("LT25", "NDArray", "op_LogicalNot", "NDArray")]
        [DataRow("LT26", "DefaultEngine", "All", "NDArray")]
        [DataRow("LT27", "NDArray", "ToMuliDimArray", "")]
        [DataRow("LT28", "np", "unique_values", "NDArray")]
        [DataRow("LT28", "np", "unique_counts", "NDArray")]
        [DataRow("LT29", "NDArray", "tolist", "")]
        [DataRow("LT29", "NDArray", "AsStringArray", "NDArray")]
        [DataRow("LT29", "NDArray", "AsString", "NDArray")]
        [DataRow("LT29", "NDArray", "GetString", "Int64[]")]
        [DataRow("LT29", "StringArraySlice", "GetIndex", "Int64")]
        [DataRow("LT29", "StringArraySlice", "GetItems", "Int64,Int64,Span`1")]
        [DataRow("LT29", "StringArraySlice", "ToArray", "")]
        [DataRow("LT30", "DefaultEngine", "NanSum", "NDArray,Nullable`1,Boolean,DType,NDArray,Object,NDArray")]
        [DataRow("LT30", "DefaultEngine", "NanProd", "NDArray,Nullable`1,Boolean,DType,NDArray,Object,NDArray")]
        [DataRow("LT30", "DefaultEngine", "NanMinMax", "NDArray,Nullable`1,Boolean,MinMaxOp")]
        // LT31 (2026-11-07, PR #633's CI: the lifetime oracle's polyval / chebval cases on Linux and macOS): every {p}val
        // reaches its recurrence kernel through this overload.
        [DataRow("LT31", "NDPolyEval", "Val", "PolyBasis,Object,NDArray,Boolean")]
        public void FixedSite_RootsItsOperands(string gap, string owner, string name, string signature)
        {
            var type = owner switch
            {
                "np" => typeof(np),
                "np.linalg" => typeof(np.linalg),
                "NDArray" => typeof(NDArray),
                "DefaultEngine" => typeof(DefaultEngine),
                "TensorEngine" => typeof(TensorEngine),
                "NDIter" => typeof(NDIter),
                "PowerSeriesModule" => typeof(NDArray).Assembly.GetTypes().Single(t => t.Name == "PowerSeriesModule"),
                "NDPolyEval" => typeof(NDArray).Assembly.GetTypes().Single(t => t.Name == "NDPolyEval"),
                "StringArraySlice" => typeof(NumSharp.Backends.Unmanaged.StringArraySlice),
                "UnmanagedStorage" => typeof(NumSharp.Backends.UnmanagedStorage),
                _ => throw new AssertFailedException($"unknown owner {owner}")
            };
            var wanted = signature.Length == 0 ? Array.Empty<string>() : signature.Split(',');
            var hits = type.GetMethods(IlReader.Declared)
                .Where(m => m.Name == name && m.GetParameters().Select(p => p.ParameterType.Name).SequenceEqual(wanted))
                .ToList();
            // A generic twin with the same parameter list (StringArraySlice.GetIndex<T>(long), which only throws) loses to
            // the non-generic method; a site whose entry point IS generic (NDArray.ToMuliDimArray<T>) has no such twin.
            if (hits.Count > 1)
                hits = hits.Where(m => !m.IsGenericMethodDefinition).ToList();
            Assert.AreEqual(1, hits.Count, $"{gap}: expected exactly one {owner}.{name}({signature}), found {hits.Count}");
            Assert.IsTrue(CalledMethods(hits[0]).Any(IsAnchor),
                $"{gap}: {owner}.{name}({signature}) does not root its operands (no NDScope.Anchor call in its woven IL)");
        }

        // ------------------------------------------------------------------ helpers

        /// <summary>Every method and constructor with a body declared in NumSharp.Core, the NDScope type itself excluded.</summary>
        /// <returns>The methods (types that fail to load are skipped).</returns>
        private static IEnumerable<MethodBase> AllMethods() => IlReader.Methods(typeof(NDArray).Assembly).Where(m => m.DeclaringType != typeof(NDScope));

        /// <summary>Whether <paramref name="m"/> is <see cref="NDScope.Anchor"/>.</summary>
        /// <param name="m">A called method.</param>
        /// <returns>True for the anchor.</returns>
        private static bool IsAnchor(MethodBase m) => m.DeclaringType == typeof(NDScope) && m.Name == nameof(NDScope.Anchor);

        /// <summary>
        ///     The methods <paramref name="m"/>'s IL calls (<c>call</c>, <c>callvirt</c>, <c>newobj</c>, <c>ldftn</c>: every
        ///     <c>InlineMethod</c> operand), resolved in its generic context. Operands that do not resolve are skipped: a call to
        ///     NDScope always resolves.
        /// </summary>
        /// <param name="m">A method with a body.</param>
        /// <returns>The called methods, in IL order (empty without a body).</returns>
        private static List<MethodBase> CalledMethods(MethodBase m)
            => IlReader.Read(m).Select(i => IlReader.Target(m, i)).Where(target => target != null).ToList();
    }
}
