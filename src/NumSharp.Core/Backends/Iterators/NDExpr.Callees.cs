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
// themselves (Enter), and the kernel's prologue loads each once into a local (NDExprCalleeLocals). So
//
//   • one kernel serves every closure of a lambda: `np.vectorize(v => v * k)` in a method compiles once, not once per call;
//   • nothing that outlives the expression refers to the closure: the caches hold the bound tree, which has numbers;
//   • an element costs the call. A single delegate to an instance method, which is what C# makes of a lambda, is called as that
//     method and not through the delegate, so the JIT can even inline it.
//
// The objects are published for the thread and not passed along, because a kernel is reached by a dozen drivers over raw
// pointers. A kernel reads them before its first element, so a delegate that evaluates another expression, which publishes its
// own, disturbs nobody.
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    ///     The objects that the running evaluation's kernels call, per thread.
    /// </summary>
    internal static class NDExprCallees
    {
        [ThreadStatic] private static object[] t_current;

        /// <summary>The method a kernel's prologue asks.</summary>
        internal static readonly System.Reflection.MethodInfo CurrentMethod
            = typeof(NDExprCallees).GetMethod(nameof(Current), System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)
              ?? throw new MissingMethodException(nameof(NDExprCallees), nameof(Current));

        /// <summary>Publishes an evaluation's objects.</summary>
        /// <param name="callees">The objects, by number.</param>
        /// <returns>What to give <see cref="Leave"/>: those of the evaluation this one runs inside of, or null.</returns>
        internal static object[] Enter(object[] callees)
        {
            var outer = t_current;
            t_current = callees;
            return outer;
        }

        /// <summary>Takes them back; in a finally block, or the next evaluation of the thread would keep them alive.</summary>
        /// <param name="outer">What <see cref="Enter"/> returned.</param>
        internal static void Leave(object[] outer) => t_current = outer;

        /// <summary>The objects of the running evaluation, for its kernels.</summary>
        /// <returns>The objects, by number.</returns>
        internal static object[] Current() => t_current;
    }

    /// <summary>
    ///     An inner loop that brings the objects it calls itself: what the raw compile of the custom-op API returns for an
    ///     expression with a closure, since no evaluation will publish them.
    /// </summary>
    /// <remarks>The shared kernel stays in the kernel cache without them; they live as long as this loop's delegate.</remarks>
    internal sealed unsafe class NDExprCalleeLoop
    {
        private readonly NDInnerLoopFunc _loop;
        private readonly object[] _callees;

        /// <summary>Pairs a kernel with its objects.</summary>
        /// <param name="loop">The kernel.</param>
        /// <param name="callees">The objects, by number.</param>
        private NDExprCalleeLoop(NDInnerLoopFunc loop, object[] callees)
        {
            _loop = loop;
            _callees = callees;
        }

        /// <summary>A kernel that finds the objects it calls.</summary>
        /// <param name="loop">The kernel.</param>
        /// <param name="callees">The objects, by number.</param>
        /// <returns>The kernel itself when it calls none.</returns>
        internal static NDInnerLoopFunc Over(NDInnerLoopFunc loop, List<object> callees)
            => callees.Count == 0 ? loop : new NDExprCalleeLoop(loop, callees.ToArray()).Run;

        /// <summary>Runs the kernel over one inner loop.</summary>
        /// <param name="dataptrs">Per operand, the address of its first element.</param>
        /// <param name="strides">Per operand, the bytes from one element to the next.</param>
        /// <param name="count">The number of elements.</param>
        /// <param name="aux">The iterator's auxiliary data, passed on.</param>
        private void Run(void** dataptrs, long* strides, long count, void* aux)
        {
            var outer = NDExprCallees.Enter(_callees);
            try
            {
                _loop(dataptrs, strides, count, aux);
            }
            finally
            {
                NDExprCallees.Leave(outer);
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
                il.EmitCall(OpCodes.Call, NDExprCallees.CurrentMethod, null);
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
