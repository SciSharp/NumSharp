using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;

namespace NumSharp.Tests
{
    /// <summary>
    ///     Reads the IL of a loaded assembly's methods, for the tests about how NumSharp was compiled and woven. Such a defect (an
    ///     operand without a root, an argument the JIT loses) shows at run time only in some process, some time; in the IL it shows
    ///     on every run.
    /// </summary>
    /// <remarks>It reads the assembly the suite runs against, so what it sees is the weaver's output. A Debug build has other IL
    ///     than a Release one: Roslyn keeps every local and gives a method one <c>ret</c>.</remarks>
    internal static class IlReader
    {
        /// <summary>One instruction.</summary>
        /// <param name="Offset">Its place in the method, which exception regions are given in.</param>
        /// <param name="OpCode">What it does.</param>
        /// <param name="Operand">Its operand when that is a number of up to four bytes (a token, an argument's or a local's index);
        ///     0 for none, and for the wider ones (<c>ldc.i8</c>, <c>ldc.r8</c>, <c>switch</c>).</param>
        internal readonly record struct Instruction(int Offset, OpCode OpCode, int Operand);

        /// <summary>Every declared method and constructor, any visibility, static or instance.</summary>
        internal const BindingFlags Declared = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static | BindingFlags.Instance | BindingFlags.DeclaredOnly;

        /// <summary>One-byte opcodes by value.</summary>
        private static readonly OpCode[] s_oneByte = new OpCode[0x100];

        /// <summary>Two-byte (<c>0xFE</c>-prefixed) opcodes by their second byte.</summary>
        private static readonly OpCode[] s_twoByte = new OpCode[0x100];

        /// <summary>Fills the opcode tables from <see cref="OpCodes"/>.</summary>
        static IlReader()
        {
            foreach (var f in typeof(OpCodes).GetFields(BindingFlags.Public | BindingFlags.Static))
            {
                if (f.GetValue(null) is not OpCode op)
                    continue;
                ushort v = unchecked((ushort)op.Value);
                if (v < 0x100)
                    s_oneByte[v] = op;
                else if ((v & 0xFF00) == 0xFE00)
                    s_twoByte[v & 0xFF] = op;
            }
        }

        /// <summary>Every method and constructor with a body that an assembly declares, nested types and lambdas included.</summary>
        /// <param name="assembly">The assembly.</param>
        /// <returns>The methods (types that fail to load are skipped).</returns>
        internal static IEnumerable<MethodBase> Methods(System.Reflection.Assembly assembly)
        {
            Type[] types;
            try
            {
                types = assembly.GetTypes();
            }
            catch (ReflectionTypeLoadException e)
            {
                types = e.Types.Where(t => t != null).ToArray();
            }

            foreach (var t in types)
                foreach (var m in t.GetMethods(Declared).Cast<MethodBase>().Concat(t.GetConstructors(Declared)))
                    if (!m.IsAbstract)
                        yield return m;
        }

        /// <summary>A method's instructions.</summary>
        /// <param name="m">The method.</param>
        /// <returns>The instructions in order; empty for a method without a body the runtime can hand out (an extern or a dynamic
        ///     one).</returns>
        internal static List<Instruction> Read(MethodBase m)
        {
            var result = new List<Instruction>();
            byte[] il;
            try
            {
                il = m.GetMethodBody()?.GetILAsByteArray();
            }
            catch (Exception)
            {
                return result;
            }

            for (int pos = 0; il != null && pos < il.Length;)
            {
                int offset = pos, operand = 0;
                byte b = il[pos++];
                OpCode op = b == 0xFE ? s_twoByte[il[pos++]] : s_oneByte[b];
                switch (op.OperandType)
                {
                    case OperandType.InlineNone:
                        break;
                    case OperandType.ShortInlineBrTarget:
                    case OperandType.ShortInlineI:
                    case OperandType.ShortInlineVar:
                        operand = il[pos];
                        pos += 1;
                        break;
                    case OperandType.InlineVar:
                        operand = BitConverter.ToUInt16(il, pos);
                        pos += 2;
                        break;
                    case OperandType.InlineI8:
                    case OperandType.InlineR:
                        pos += 8;
                        break;
                    case OperandType.InlineSwitch:
                        pos += 4 + 4 * BitConverter.ToInt32(il, pos);
                        break;
                    default:
                        // InlineBrTarget, InlineField, InlineI, InlineMethod, InlineSig, InlineString, InlineTok, InlineType, ShortInlineR
                        operand = BitConverter.ToInt32(il, pos);
                        pos += 4;
                        break;
                }

                result.Add(new Instruction(offset, op, operand));
            }

            return result;
        }

        /// <summary>The method an instruction calls, creates or loads, in the generic context of the method it stands in.</summary>
        /// <param name="m">The method the instruction stands in.</param>
        /// <param name="i">The instruction.</param>
        /// <returns>The method; null for an instruction without one, and for one this context cannot resolve (a vararg signature, a
        ///     missing reference).</returns>
        internal static MethodBase Target(MethodBase m, Instruction i)
        {
            if (i.OpCode.OperandType != OperandType.InlineMethod)
                return null;
            try
            {
                return m.Module.ResolveMethod(i.Operand,
                    m.DeclaringType is { IsGenericType: true } type ? type.GetGenericArguments() : null,
                    m.IsGenericMethod ? m.GetGenericArguments() : null);
            }
            catch (Exception)
            {
                return null;
            }
        }

        /// <summary>The method's name with its declaring type and parameter types, for messages.</summary>
        /// <param name="m">The method.</param>
        /// <returns>The description.</returns>
        internal static string Describe(MethodBase m)
            => $"{m.DeclaringType?.FullName}.{m.Name}({string.Join(", ", m.GetParameters().Select(p => p.ParameterType.Name))})";
    }
}
