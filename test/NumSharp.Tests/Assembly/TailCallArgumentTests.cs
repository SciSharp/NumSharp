using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;

namespace NumSharp.Tests.Assembly
{
    /// <summary>
    ///     No method of NumSharp ends by handing a parameter that came on the stack over as a nullable in the same place.
    /// </summary>
    /// <remarks>
    ///     <para>
    ///     .NET turns a call that is a method's last act into a jump, and builds its arguments over the ones that came in. .NET
    ///     10.0.0 and 10.0.1 build an <c>int?</c> there field by field, <c>HasValue</c> first, and read the <c>int</c> it is made of
    ///     afterwards, out of the place they have just written: axis 0 arrives as axis 1 (dotnet/runtime #122138, fixed in 10.0.2).
    ///     Nothing is raised. <c>np.evaluate(NDExpr.ArgMax(x * y, axis: 0))</c> gave the index along axis 1, from the call on at
    ///     which its methods had been optimized, 1,800 or so into the process.
    ///     </para>
    ///     <para>
    ///     Values cannot hold this: it takes the optimizing compiler with its profile, which the test hosts run without, to leave the
    ///     parameter where it came. The form can be read off the IL. A new case is cured by an <c>int</c> with a value for "none" (or
    ///     by an argument that comes in a register, among the first four), or by <c>NoInlining</c> on the method that makes the call:
    ///     out of such a method the runtime never jumps.
    ///     </para>
    /// </remarks>
    [TestClass]
    public class TailCallArgumentTests
    {
        /// <summary>The arguments that come in registers on Windows x64, the fewest of the platforms .NET runs on (Linux x64 has
        ///     six, arm64 eight): <c>this</c> and the place for a returned structure are among them.</summary>
        private const int InRegisters = 4;

        /// <summary>
        ///     NumSharp's own methods have no such call.
        /// </summary>
        /// <exception cref="AssertFailedException">A method has one, or the scan saw too few calls to mean anything.</exception>
        /// <remarks>A Debug build ends no method with a call (Roslyn stores the result first), so there is nothing to look for in
        ///     one, and nothing to go wrong.</remarks>
        [TestMethod]
        public void NoMethod_EndsByHandingAStackParameterOver_AsANullable()
        {
            var assembly = typeof(np).Assembly;
            if (assembly.GetCustomAttribute<DebuggableAttribute>() is { IsJITOptimizerDisabled: true })
                return;
            var found = HandOvers(IlReader.Methods(assembly), out int lastCalls);
            Assert.IsTrue(lastCalls > 10_000, $"only {lastCalls} calls that end a method: is the scan sound? (18,800 on 2026-12-23)");
            Assert.AreEqual(0, found.Count, "a parameter that .NET 10.0.0 and 10.0.1 overwrite before they read it:\n  " + string.Join("\n  ", found));
        }

        /// <summary>
        ///     The scan sees the form it looks for, and not its neighbours: an argument in a register, a parameter handed over as it
        ///     is, another parameter's place, a call there is no room for, and a method the runtime does not jump out of.
        /// </summary>
        /// <exception cref="AssertFailedException">The scan reports another set of methods.</exception>
        [TestMethod]
        public void TheScan_SeesTheForm()
        {
            if (typeof(TailCallArgumentTests).Assembly.GetCustomAttribute<DebuggableAttribute>() is { IsJITOptimizerDisabled: true })
                return;
            var found = HandOvers(typeof(Forms).GetMethods(IlReader.Declared), out int lastCalls);
            Assert.AreEqual(6, lastCalls);   // all but NotToBeInlined's
            CollectionAssert.AreEquivalent(new[] { nameof(Forms.TheForm), nameof(Forms.OfAnInstance) }, found.Select(f => f.Split('(')[0].Split('.')[^1]).ToArray());
        }

        /// <summary>The calls that end a method and make a nullable out of a parameter, in the place on the stack where that
        ///     parameter lies.</summary>
        /// <param name="methods">The methods to look in.</param>
        /// <param name="lastCalls">Receives how many calls end a method the runtime may jump out of.</param>
        /// <returns>One line per call: the method and what it calls.</returns>
        private static List<string> HandOvers(IEnumerable<MethodBase> methods, out int lastCalls)
        {
            lastCalls = 0;
            var found = new List<string>();
            foreach (var m in methods)
            {
                if ((m.GetMethodImplementationFlags() & MethodImplAttributes.NoInlining) != 0)
                    continue;
                var il = IlReader.Read(m);
                var parameters = Arguments(m);
                for (int at = 0; at + 1 < il.Count; at++)
                {
                    if (il[at].OpCode != OpCodes.Call && il[at].OpCode != OpCodes.Callvirt || il[at + 1].OpCode != OpCodes.Ret)
                        continue;
                    lastCalls++;   // a call inside a try block is followed by a leave, never by a ret
                    if (parameters.Count <= InRegisters || IlReader.Target(m, il[at]) is not { } target)
                        continue;
                    var arguments = Arguments(target);
                    if (arguments.Count > parameters.Count)
                        continue;   // what goes out has no room in what came in, so it stays a call
                    for (int place = InRegisters; place < System.Math.Min(parameters.Count, arguments.Count); place++)
                        if (Nullable.GetUnderlyingType(arguments[place]) is { } value && value == parameters[place]
                            && il.Take(at).Zip(il.Skip(1)).Any(pair => Loads(m, pair.First, place) && pair.Second.OpCode == OpCodes.Newobj))
                            found.Add($"{IlReader.Describe(m)} -> {target.Name}: argument {place + 1}, {value.Name} as {value.Name}?");
                }
            }

            return found;
        }

        /// <summary>The types a method takes, in the order they are placed in: <c>this</c>, the place for a returned structure, and
        ///     the parameters.</summary>
        /// <param name="m">The method.</param>
        /// <returns>The types; typeof(void*) for the place of a returned structure.</returns>
        private static List<Type> Arguments(MethodBase m)
        {
            var types = new List<Type>();
            if (!m.IsStatic)
                types.Add(m.DeclaringType);
            if (m is MethodInfo { ReturnType: { IsValueType: true, IsPrimitive: false, IsEnum: false } type } && type != typeof(void))
                types.Add(typeof(void*));
            types.AddRange(m.GetParameters().Select(p => p.ParameterType));
            return types;
        }

        /// <summary>Whether an instruction loads the parameter that lies in a place.</summary>
        /// <param name="m">The method.</param>
        /// <param name="i">The instruction.</param>
        /// <param name="place">The place, as <see cref="Arguments"/> counts them.</param>
        /// <returns>True for <c>ldarg</c> of it (its short form for every index the scan asks for but the rarest).</returns>
        private static bool Loads(MethodBase m, IlReader.Instruction i, int place)
        {
            int hidden = Arguments(m).Count - m.GetParameters().Length - (m.IsStatic ? 0 : 1);
            return (i.OpCode == OpCodes.Ldarg_S || i.OpCode == OpCodes.Ldarg) && i.Operand == place - hidden;
        }

        /// <summary>The form and its neighbours, for <see cref="TheScan_SeesTheForm"/> to read. Nothing calls them.</summary>
        private sealed class Forms
        {
            /// <summary>The target of the static forms.</summary>
            /// <param name="a">Unused, as the next three.</param>
            /// <param name="b">Unused.</param>
            /// <param name="c">Unused.</param>
            /// <param name="d">Unused.</param>
            /// <param name="axis">The fifth argument.</param>
            /// <param name="more">The sixth.</param>
            /// <returns>-1 without an axis.</returns>
            [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
            private static int Take(object a, object b, object c, object d, int? axis, int more)
            {
                int result = axis ?? -1;
                return result;
            }

            /// <summary>The form: the fifth argument, an int, handed over as an int? in the same place.</summary>
            /// <param name="a">The first argument, as the next three handed over as it is.</param>
            /// <param name="b">The second.</param>
            /// <param name="c">The third.</param>
            /// <param name="d">The fourth.</param>
            /// <param name="axis">The fifth, on the stack.</param>
            /// <param name="more">The sixth.</param>
            /// <returns>What <see cref="Take"/> does.</returns>
            internal static int TheForm(object a, object b, object c, object d, int axis, int more) => Take(a, b, c, d, axis, more);

            /// <summary>The form in an instance method, whose fourth parameter is the fifth argument.</summary>
            /// <param name="b">The second argument.</param>
            /// <param name="c">The third.</param>
            /// <param name="d">The fourth.</param>
            /// <param name="axis">The fifth, on the stack.</param>
            /// <param name="more">The sixth.</param>
            /// <returns>What <see cref="Take"/> does.</returns>
            internal int OfAnInstance(object b, object c, object d, int axis, int more) => Take(this, b, c, d, axis, more);

            /// <summary>A neighbour: the axis moves to another place, whose parameter nobody reads any more.</summary>
            /// <param name="a">The first argument.</param>
            /// <param name="b">The second.</param>
            /// <param name="c">The third.</param>
            /// <param name="d">The fourth.</param>
            /// <param name="more">The fifth, where the axis goes.</param>
            /// <param name="axis">The sixth.</param>
            /// <returns>What <see cref="Take"/> does.</returns>
            internal static int AnotherPlace(object a, object b, object c, object d, long more, int axis) => Take(a, b, c, d, axis, (int)more);

            /// <summary>A neighbour: the parameter is an int? already and stays where it lies.</summary>
            /// <param name="a">The first argument.</param>
            /// <param name="b">The second.</param>
            /// <param name="c">The third.</param>
            /// <param name="d">The fourth.</param>
            /// <param name="axis">The fifth, on the stack.</param>
            /// <param name="more">The sixth.</param>
            /// <returns>What <see cref="Take"/> does.</returns>
            internal static int AsItIs(object a, object b, object c, object d, int? axis, int more) => Take(a, b, c, d, axis, more);

            /// <summary>The target of <see cref="InARegister"/>.</summary>
            /// <param name="a">Unused, as the next two.</param>
            /// <param name="b">Unused.</param>
            /// <param name="c">Unused.</param>
            /// <param name="axis">The fourth argument.</param>
            /// <param name="more">The fifth.</param>
            /// <returns>-1 without an axis.</returns>
            [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
            private static int TakeFourth(object a, object b, object c, int? axis, int more)
            {
                int result = axis ?? -1;
                return result;
            }

            /// <summary>A neighbour: the axis is the fourth argument and comes in a register.</summary>
            /// <param name="a">The first argument.</param>
            /// <param name="b">The second.</param>
            /// <param name="c">The third.</param>
            /// <param name="axis">The fourth.</param>
            /// <param name="more">The fifth.</param>
            /// <returns>What <see cref="TakeFourth"/> does.</returns>
            internal static int InARegister(object a, object b, object c, int axis, int more) => TakeFourth(a, b, c, axis, more);

            /// <summary>A neighbour: the call takes one argument more than came in, so it cannot be made in their place.</summary>
            /// <param name="a">The first argument.</param>
            /// <param name="b">The second.</param>
            /// <param name="c">The third.</param>
            /// <param name="d">The fourth.</param>
            /// <param name="axis">The fifth, on the stack.</param>
            /// <returns>What <see cref="Take"/> does.</returns>
            internal static int WithoutRoom(object a, object b, object c, object d, int axis) => Take(a, b, c, d, axis, 0);

            /// <summary>A neighbour: the runtime does not jump out of a method that is not to be inlined.</summary>
            /// <param name="a">The first argument.</param>
            /// <param name="b">The second.</param>
            /// <param name="c">The third.</param>
            /// <param name="d">The fourth.</param>
            /// <param name="axis">The fifth, on the stack.</param>
            /// <param name="more">The sixth.</param>
            /// <returns>What <see cref="Take"/> does.</returns>
            [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
            internal static int NotToBeInlined(object a, object b, object c, object d, int axis, int more) => Take(a, b, c, d, axis, more);
        }
    }
}
