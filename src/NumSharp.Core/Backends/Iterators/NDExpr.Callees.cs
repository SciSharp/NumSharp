using System;
using System.Collections.Generic;
using System.Reflection.Emit;
using NumSharp.Backends.Kernels;

// =============================================================================
// NDExpr.Callees.cs — the objects an expression calls are inputs of its evaluation
// =============================================================================
//
// A kernel is IL and cannot hold a managed object, so a delegate that is more than a static method (a lambda, a closure, an
// instance method) has to reach it at run time. It did so through a process-wide table: the kernel held the object's number and
// looked it up FOR EVERY ELEMENT, ten times the cost of the call itself, and the table kept every delegate it had ever seen,
// with all it captured, and one compiled kernel each.
//
// Now they travel like arrays. Binding numbers the distinct objects an expression calls (its CALLEES) in the order they are met,
// next to its arrays; the program and the kernel know only the number and the type. Each evaluation brings the objects
// themselves (NDExprSupply), and the kernel's prologue loads each once into a local (NDExprCalleeLocals). So
//
//   • one kernel serves every closure of a lambda: `np.vectorize(v => v * k)` in a method compiles once, not once per call;
//   • nothing that outlives the expression refers to the closure: the caches hold the bound tree, which has numbers;
//   • an element costs the call. A single delegate to an instance method, which is what C# makes of a lambda, is called as that
//     method and not through the delegate, so the JIT can even inline it.
//
// What an evaluation brings, the values of its literals among it (NDExpr.Literals.cs), is published for the thread and not passed
// along, because a kernel is reached by a dozen drivers over raw pointers. It is read before a kernel's first element, so a
// delegate that evaluates another expression, which publishes its own, disturbs nobody.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    ///     What an evaluation brings to the kernels it runs besides arrays: the objects its expression calls, and the numbers its
    ///     literals are.
    /// </summary>
    /// <remarks>Published per thread for as long as the evaluation runs (<see cref="Enter"/>). The parts an evaluation is divided
    ///     into are expressions of their own but bring nothing: they were bound with the whole, and share its numbering.</remarks>
    internal class NDExprSupply
    {
        [ThreadStatic] private static NDExprSupply t_current;

        /// <summary>The method a kernel's prologue asks for the objects.</summary>
        internal static readonly System.Reflection.MethodInfo CurrentCalleesMethod
            = typeof(NDExprSupply).GetMethod(nameof(CurrentCallees), System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)
              ?? throw new MissingMethodException(nameof(NDExprSupply), nameof(CurrentCallees));

        /// <summary>The objects the expression calls, by number; null when it calls none.</summary>
        private readonly object[] Callees;

        /// <summary>The numbers its literals are, by number; null when it has none that an evaluation brings
        ///     (<see cref="NDExprNumber.IsOfTheFormula"/>).</summary>
        internal readonly NDExprNumber[] Numbers;

        /// <summary>Lists what an evaluation brings.</summary>
        /// <param name="callees">The objects, or null.</param>
        /// <param name="numbers">The numbers, or null.</param>
        internal NDExprSupply(object[] callees, NDExprNumber[] numbers)
        {
            Callees = callees;
            Numbers = numbers;
        }

        /// <summary>This, or null when there is nothing to publish: an evaluation then saves itself the trouble.</summary>
        internal NDExprSupply OrNull => Callees is null && Numbers is null ? null : this;

        /// <summary>What the thread's running evaluation brought, or null.</summary>
        internal static NDExprSupply Current => t_current;

        /// <summary>Publishes what an evaluation brings.</summary>
        /// <param name="supply">It.</param>
        /// <returns>What to give <see cref="Leave"/>: the supply of the evaluation this one runs inside of, or null.</returns>
        internal static NDExprSupply Enter(NDExprSupply supply)
        {
            var outer = t_current;
            t_current = supply;
            return outer;
        }

        /// <summary>Takes it back; in a finally block, or the next evaluation of the thread would keep its objects alive.</summary>
        /// <param name="outer">What <see cref="Enter"/> returned.</param>
        internal static void Leave(NDExprSupply outer) => t_current = outer;

        /// <summary>The objects of the running evaluation, for its kernels.</summary>
        /// <returns>The objects, by number.</returns>
        internal static object[] CurrentCallees() => t_current.Callees;

        /// <summary>The running evaluation's numbers.</summary>
        /// <returns>The numbers.</returns>
        /// <exception cref="InvalidOperationException">No evaluation of an expression with literals runs: a defect of the caller,
        ///     who has a program or a literal of one.</exception>
        internal static NDExprNumber[] CurrentNumbers()
            => t_current?.Numbers ?? throw new InvalidOperationException("a program is used outside of the evaluation that brings its literals.");
    }

    public abstract partial class NDExpr
    {
        /// <summary>
        ///     An inner loop that brings the objects it calls itself: what the raw compile of the custom-op API returns for an
        ///     expression with a closure, since no evaluation will publish them.
        /// </summary>
        /// <remarks>The shared kernel stays in the kernel cache without them; they live as long as this loop's delegate.</remarks>
        private sealed unsafe class NDExprCalleeLoop
        {
            private readonly NDInnerLoopFunc _loop;
            private readonly NDExprSupply _callees;

            /// <summary>Pairs a kernel with its objects.</summary>
            /// <param name="loop">The kernel.</param>
            /// <param name="callees">The objects, by number.</param>
            private NDExprCalleeLoop(NDInnerLoopFunc loop, object[] callees)
            {
                _loop = loop;
                _callees = new NDExprSupply(callees, null);   // the literals of a raw compile are constants
            }

            /// <summary>A kernel that finds the objects it calls.</summary>
            /// <param name="loop">The kernel.</param>
            /// <param name="callees">The objects, by number.</param>
            /// <returns>The kernel itself when it calls none.</returns>
            public static NDInnerLoopFunc Over(NDInnerLoopFunc loop, List<object> callees)
                => callees.Count == 0 ? loop : new NDExprCalleeLoop(loop, callees.ToArray()).Run;

            /// <summary>Runs the kernel over one inner loop.</summary>
            /// <param name="dataptrs">Per operand, the address of its first element.</param>
            /// <param name="strides">Per operand, the bytes from one element to the next.</param>
            /// <param name="count">The number of elements.</param>
            /// <param name="aux">The iterator's auxiliary data, passed on.</param>
            private void Run(void** dataptrs, long* strides, long count, void* aux)
            {
                var outer = NDExprSupply.Enter(_callees);
                try
                {
                    _loop(dataptrs, strides, count, aux);
                }
                finally
                {
                    NDExprSupply.Leave(outer);
                }
            }
        }
    }

    /// <summary>
    ///     The locals one kernel keeps the objects it calls in.
    /// </summary>
    /// <remarks>A kernel is several methods, one per memory pattern: each runs the prologue and has locals of its own, which
    ///     replace the ones of the method emitted before it.</remarks>
    internal sealed class NDExprCalleeLocals
    {
        private readonly List<(int Number, Type Type)> _callees = new();
        private readonly List<LocalBuilder> _locals = new();

        /// <summary>Finds the objects an expression calls.</summary>
        /// <param name="nodes">The expression's nodes.</param>
        /// <returns>The locals to be, or null when it calls static methods at most: nearly every expression.</returns>
        internal static NDExprCalleeLocals Of(IEnumerable<NDExpr> nodes)
        {
            NDExprCalleeLocals locals = null;
            foreach (var node in nodes)
                if (node is CallNode { Callee: { } callee } && locals?._callees.Contains(callee) != true)
                    (locals ??= new NDExprCalleeLocals())._callees.Add(callee);
            return locals;
        }

        /// <summary>Emits the loading of every object into its local.</summary>
        /// <param name="il">The method, at its beginning.</param>
        internal void EmitPrologue(ILGenerator il)
        {
            _locals.Clear();
            foreach (var (number, type) in _callees)
            {
                // The program was matched to these objects' types (CallNode.NodeEquals), so the cast only guards a defect.
                il.EmitCall(OpCodes.Call, NDExprSupply.CurrentCalleesMethod, null);
                il.Emit(OpCodes.Ldc_I4, number);
                il.Emit(OpCodes.Ldelem_Ref);
                il.Emit(OpCodes.Castclass, type);
                var local = il.DeclareLocal(type);
                il.Emit(OpCodes.Stloc, local);
                _locals.Add(local);
            }
        }

        /// <summary>Emits the loading of an object from its local.</summary>
        /// <param name="il">The method.</param>
        /// <param name="callee">The object's number and the type it is called at.</param>
        internal void EmitLoad(ILGenerator il, (int Number, Type Type) callee) => il.Emit(OpCodes.Ldloc, _locals[_callees.IndexOf(callee)]);
    }
}
