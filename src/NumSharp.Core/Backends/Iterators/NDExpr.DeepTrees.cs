using System;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Threading;

// =============================================================================
// NDExpr.DeepTrees.cs — an expression may be thousands of levels deep
// =============================================================================
//
// A loop that adds a term per turn (t = t * y + x) builds an expression as deep as it turns, and every pass over an expression
// calls itself for a node's operands. Three to six thousand levels fill the stack of an ordinary thread, and .NET cannot catch
// a stack overflow: it ends the process. NumPy's statements have no such limit, so np.evaluate must not have one either.
//
//   • Each pass asks whether there is stack left as it descends, and raises when there is not (NDExprStack.Descend; the two
//     walks that every call may need ask once per 64 nodes, NDExprOperandScratch).
//   • Whoever started the pass starts it over on a thread with a large stack (NDExprStack.OnLargeStack). Only passes run
//     there, never a kernel: they touch no array and no scope of the caller, so nothing but the time tells the difference.
//
// Evaluating does not descend, and the kernels of a large tree are many small ones (NDExpr.Blocks.cs).
// =============================================================================

namespace NumSharp.Backends.Iteration
{
    /// <summary>
    ///     Stack for the passes over deep expressions (the file header).
    /// </summary>
    internal static class NDExprStack
    {
        /// <summary>The large stack: half a million levels or more in a 64-bit process. Address space, not memory: the
        ///     operating system commits what is touched.</summary>
        private static readonly int LargeStackBytes = IntPtr.Size == 8 ? 256 << 20 : 32 << 20;

        /// <summary>
        ///     Makes sure that a pass may call itself for another node. Costs a nanosecond, so a pass that runs once per
        ///     program asks at every node.
        /// </summary>
        /// <exception cref="InsufficientExecutionStackException">The thread's stack is nearly full. Caught by the pass's
        ///     caller, which starts over with <see cref="OnLargeStack"/>.</exception>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static void Descend() => RuntimeHelpers.EnsureSufficientExecutionStack();

        /// <summary>
        ///     Runs a pass here, or on a large stack when this thread's is too small for it.
        /// </summary>
        /// <typeparam name="T">What the pass produces.</typeparam>
        /// <param name="pass">The pass, from its beginning; it may run twice.</param>
        /// <returns>The pass's result.</returns>
        /// <exception cref="InsufficientExecutionStackException">The expression is too deep even for the large stack.</exception>
        internal static T WithRoom<T>(Func<T> pass)
        {
            try
            {
                return pass();
            }
            catch (InsufficientExecutionStackException)
            {
                return OnLargeStack(pass);
            }
        }

        /// <summary>
        ///     Runs a pass on a thread with a large stack and waits for it.
        /// </summary>
        /// <typeparam name="T">What the pass produces.</typeparam>
        /// <param name="pass">The pass, from its beginning. It must not read thread-static state of its caller; the
        ///     scalar-kernels test hook and what the running evaluation brought (<see cref="NDExprSupply"/>) are carried
        ///     over.</param>
        /// <returns>The pass's result.</returns>
        /// <exception cref="InsufficientExecutionStackException">The expression is too deep even for the large stack: catch it
        ///     and evaluate the expression in several calls.</exception>
        /// <exception cref="Exception">Whatever the pass throws, with its own stack trace.</exception>
        internal static T OnLargeStack<T>(Func<T> pass)
        {
            T result = default;
            ExceptionDispatchInfo failure = null;
            bool forceScalar = NDExpr.ForceScalar;
            var supply = NDExprSupply.Current;
            var thread = new Thread(() =>
            {
                NDExpr.ForceScalar = forceScalar;
                NDExprSupply.Enter(supply);
                try
                {
                    result = pass();
                }
                catch (Exception e)
                {
                    // An exception that left this thread would end the process; it belongs to the caller.
                    failure = ExceptionDispatchInfo.Capture(e);
                }
            }, LargeStackBytes)
            {
                IsBackground = true,
                Name = "NumSharp deep expression",
            };
            thread.Start();
            thread.Join();
            failure?.Throw();
            return result;
        }
    }
}
