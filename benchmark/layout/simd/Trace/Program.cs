using Mono.Cecil;
using Mono.Cecil.Cil;
using Mono.Cecil.Rocks;
using SimdAudit;

if ((args.Length != 3 && (args.Length != 4 || args[3] is not ("--entries" or "--entries-only"))) ||
    File.Exists(args[1]) || File.Exists(args[2]) ||
    File.Exists(Path.ChangeExtension(args[2], "surface.tsv")) ||
    Path.GetFullPath(args[0]) == Path.GetFullPath(args[1]))
    throw new ArgumentException("Expected input DLL, unused diagnostic DLL path and inventory path.");

using var module = ModuleDefinition.ReadModule(args[0]);
MethodReference Hook(string name) => module.ImportReference(typeof(Observation).GetMethod(name)!);
var mark = Hook("Mark");
var portable = Hook("MarkPortable");
var emit = Hook("Emit");
var emitCall = Hook("EmitCall");
var visit = Hook("Visit");
var entryPoints = new Dictionary<MethodDefinition, int>();
int sites = 0, generators = 0;
using var file = new StreamWriter(args[2]);
file.WriteLine("type\tmethod\towner\toperation\tbits");
using var api = new StreamWriter(Path.ChangeExtension(args[2], "surface.tsv"));
api.WriteLine("type\tmethod\tparameters\treturn_type\thas_body");
static bool Visible(TypeDefinition t) => t.IsPublic || (t.IsNestedPublic && Visible(t.DeclaringType));
foreach (var type in module.GetTypes().Where(Visible))
foreach (var method in type.Methods.Where(m => m.IsPublic && !m.IsConstructor && !m.IsGetter && !m.IsSetter &&
                                               !m.IsAddOn && !m.IsRemoveOn))
{
    var parameters = string.Join(",", method.Parameters.Select(p => p.ParameterType.FullName));
    api.WriteLine($"{type.FullName}\t{method.Name}\t{parameters}\t{method.ReturnType.FullName}\t{method.HasBody}");
    if (args.Length == 4) entryPoints.Add(method, entryPoints.Count);
}
foreach (var type in module.GetTypes())
foreach (var method in type.Methods.Where(m => m.HasBody))
{
    var body = method.Body;
    var il = body.GetILProcessor();
    if (entryPoints.TryGetValue(method, out int index))
    {
        var first = body.Instructions[0];
        il.InsertBefore(first, il.Create(OpCodes.Ldc_I4, index));
        il.InsertBefore(first, il.Create(OpCodes.Call, visit));
    }
    if (args.Length == 4 && args[3] == "--entries-only") continue;
    bool changed = false;
    foreach (var call in body.Instructions.ToArray())
    {
        if (call.OpCode.Code is not (Code.Call or Code.Callvirt) || call.Operand is not MethodReference target) continue;
        string owner = target.DeclaringType.FullName;
        if (owner == "System.Reflection.Emit.ILGenerator" && (target.Name is "EmitCall" or "Emit")
            && target.Parameters.Count == (target.Name == "Emit" ? 2 : 3)
            && target.Parameters[1].ParameterType.FullName == "System.Reflection.MethodInfo")
        {
            call.OpCode = OpCodes.Call;
            call.Operand = target.Name == "Emit" ? emit : emitCall;
            generators++;
            continue;
        }
        int bits = Observation.Classify(owner, target.Name, target.FullName);
        if (bits == 0) continue;
        if (call.Previous?.OpCode.OpCodeType == OpCodeType.Prefix)
            throw new InvalidOperationException("Unexpected call prefix in " + method.FullName);
        if (!changed) body.SimplifyMacros();
        changed = true;
        // Keep branches and exception boundaries pointing at the same instruction.
        var original = il.Create(call.OpCode, target);
        // Separate buffer-pool clearing from the operation on the array.
        bool pool = type.Namespace == "NumSharp.Backends.Unmanaged.Pooling";
        bool adaptive = owner.StartsWith("System.Numerics.Vector", StringComparison.Ordinal) && (bits & 0xf0f) != 0;
        call.OpCode = OpCodes.Ldc_I4;
        call.Operand = pool ? 1 << 26 : bits;
        il.InsertAfter(call, original);
        il.InsertAfter(call, il.Create(OpCodes.Call, adaptive && !pool ? portable : mark));
        file.WriteLine($"{type.FullName}\t{method.Name}\t{owner}\t{target.Name}\t{bits}");
        sites++;
    }
    if (changed) body.OptimizeMacros();
}
if ((sites == 0 || generators == 0) && args.Last() != "--entries-only")
    throw new InvalidOperationException("No trace sites");
module.Write(args[1]);
Console.WriteLine($"{sites} static call sites, {generators} emitter call sites");
