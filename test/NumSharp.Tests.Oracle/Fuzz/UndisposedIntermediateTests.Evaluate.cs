using System;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace NumSharp.Tests.Fuzz
{
    /// <summary>
    ///     The leak sweep over np.evaluate with its operands given by position. The sweep over all tiers
    ///     (<see cref="UndisposedIntermediateTests.Corpus_AllOps_LeaveNoUndisposedIntermediates"/>) replays expressions that embed their
    ///     arrays, and the entry of those alone has a scope, which releases whatever the routes below it have forgotten.
    /// </summary>
    public partial class UndisposedIntermediateTests
    {
        /// <summary>
        ///     np.evaluate over an operand list leaves no array to the finalizer, in an answer and in a refusal. A compiled handle and
        ///     each of several expressions take the same way, below the entry that has the scope.
        /// </summary>
        /// <remarks>It was 800 of 62,700 cases on 2026-12-23: a function over whole arrays (np.cumsum, np.quantile), np.argmax with an
        ///     <c>out=</c>, and a fresh result whose pass refused an integer power. An engine's member that relies on the scope of its
        ///     np.* function has to release its temporaries itself, or be called in a scope (<c>[NDScoped]</c>) by np.evaluate.</remarks>
        /// <exception cref="AssertFailedException">A case leaves an array behind, or too few were measured.</exception>
        [TestMethod]
        [TestCategory("FuzzMatrix")]
        [TestCategory("ScopeAudit")]
        public void Corpus_EvaluateOverPositionalOperands_LeavesNoUndisposedIntermediates()
        {
            ScopeAudit.Settle();
            var acc = new SweepAccumulator();
            OpRegistry.EvaluatesPositionally.Value = true;
            try
            {
                foreach (string file in new[] { "evaluate.jsonl", "evaluate_statements.jsonl" })
                    SweepOrdinaryFile(file, _ => true, acc);
            }
            finally
            {
                OpRegistry.EvaluatesPositionally.Value = false;
            }

            Console.WriteLine($"[scope-audit/positional] measured={acc.Ordinary} errorPaths={acc.ErrorPaths} gcInconclusive={acc.GcInconclusive}");
            Assert.IsTrue(acc.Ordinary > 55_000, $"only {acc.Ordinary} cases measured");
            Assert.IsTrue(acc.ErrorPaths > 3_500, $"only {acc.ErrorPaths} refusals measured");
            AssertNoUnclassifiedEscapes(acc.ToResult(files: 2), "scope-audit/positional");
        }
    }
}
