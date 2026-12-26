using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using System.Numerics;

namespace SimdAudit;

// Only the diagnostic copy of Core calls these hooks. Keep the ordinary
// assembly unchanged for all timing and differential checks.
public static class Observation
{
    [ThreadStatic] public static int Seen;
    [ThreadStatic] public static HashSet<int> Entries;
    public static void Visit(int index)
    {
        if (Entries != null) Entries.Add(index);
        else TestEntries.Record(index);
    }

    // Optional whole-process reachability for a disposable copy of the unit test host.
    static class TestEntries
    {
        static readonly string Path = Environment.GetEnvironmentVariable("SIMD_AUDIT_ENTRIES");
        static readonly System.Collections.Concurrent.ConcurrentDictionary<int, byte> Seen = new();
        public static void Record(int index)
        {
            if (Path != null && Seen.TryAdd(index, 0))
            {
                lock (Seen) File.AppendAllText(Path, index + "\n");
            }
        }
    }
    static readonly MethodInfo Sink = typeof(Observation).GetMethod(nameof(Mark))!;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Mark(int bits) => Seen |= bits;

    // The rewriter and the measured process can disagree on Vector<T>.Count.
    // Resolve System.Numerics.Vector at the call site in the target process.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void MarkPortable(int bits)
        => Seen |= (Vector<byte>.Count / 8) << ((bits & 0xf00) == 0 ? 0 : 8);

    // Bits 0..3 (compiled) and 4..7 (generated) record computational
    // intrinsics. Bits 8..11 and 12..15 record loads and stores only.
    // Bits 16/20 mark scalar math calls, 17/21 mark scalar intrinsics.
    public static int Classify(string owner, string name, string signature)
    {
        if (owner is "System.Math" or "System.MathF")
            return name is "Exp" or "Log" or "Log10" or "Log2" or "Pow" or "Asin" or "Acos" or
                "Atan" or "Atan2" or "Sin" or "Cos" or "Tan" or "Sinh" or "Cosh" or "Tanh" or
                "Asinh" or "Acosh" or "Atanh" ? 1 << 16 : 0;
        if (!owner.StartsWith("System.Runtime.Intrinsics.", StringComparison.Ordinal)
            && !owner.StartsWith("System.Numerics.Vector", StringComparison.Ordinal)) return 0;
        if (name == ".ctor" || name.StartsWith("get_") || name.StartsWith("As") || name.StartsWith("Create")
            || name is "ToVector128" or "ToVector256" or "ToVector512" or "op_Explicit"
                or "GetElement" or "GetLower" or "GetUpper" or "WithElement" or "ToScalar") return 0;
        if (name.Contains("Scalar")) return 1 << 17;
        int width = signature.Contains("Vector512") ? 8 : signature.Contains("Vector256") ? 4 :
            signature.Contains("Vector128") ? 2 : signature.Contains("Vector64") ? 1 :
            signature.Contains("System.Numerics.Vector`1") ? Vector<byte>.Count / 8 : 0;
        if (name.StartsWith("Load") || name.StartsWith("Store") || name.StartsWith("CopyTo")) width <<= 8;
        return width;
    }

    // Emit the mark into the actual dynamic method. Merely generating or
    // caching a vector body says nothing about whether its loop executed.
    static void Before(ILGenerator il, OpCode op, MethodInfo method)
    {
        if ((op != OpCodes.Call && op != OpCodes.Callvirt) || method.DeclaringType == null) return;
        string owner = method.DeclaringType.FullName!;
        int bits = Classify(owner, method.Name, owner + " " + method);
        if (bits == 0) return;
        il.Emit(OpCodes.Ldc_I4, bits << 4);
        il.Emit(OpCodes.Call, Sink);
    }

    public static void Emit(ILGenerator il, OpCode op, MethodInfo method)
    {
        Before(il, op, method);
        il.Emit(op, method);
    }

    public static void EmitCall(ILGenerator il, OpCode op, MethodInfo method, Type[] optional)
    {
        Before(il, op, method);
        il.EmitCall(op, method, optional);
    }
}
