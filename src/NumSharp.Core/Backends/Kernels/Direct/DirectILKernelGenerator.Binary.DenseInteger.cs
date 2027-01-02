using System;
using System.Reflection.Emit;

namespace NumSharp.Backends.Kernels;

public static partial class DirectILKernelGenerator
{
    // Bind the lane width and its arithmetic together. A null divider uses
    // the usual product operation from VectorMethodCache.
    private readonly record struct DenseIntegerPlan(int InputBits, string? Divider = null, bool Split = false);

    // Same-dtype dense integer pairs and either scalar orientation. The arithmetic
    // chooses a complete group of input lanes, which may be narrower than the
    // working registers (e.g. four Int32 values divided in four double lanes).
    private static unsafe MixedTypeKernel GenerateDenseIntegerKernel(MixedTypeKernelKey key, DenseIntegerPlan plan)
    {
        int bits = plan.InputBits;
        var dm = new DynamicMethod($"Integer_{key}_{bits}", typeof(void),
            new[] { typeof(void*), typeof(void*), typeof(void*), typeof(long*), typeof(long*), typeof(long*), typeof(int), typeof(long) },
            typeof(DirectILKernelGenerator), true);
        var il = dm.GetILGenerator();
        bool product = plan.Divider == null;
        int scalar = key.Path switch
        {
            ExecutionPath.SimdScalarLeft => 0,
            ExecutionPath.SimdScalarRight => 1,
            ExecutionPath.SimdFull => -1,
            _ => throw new NotSupportedException($"No dense integer kernel for {key.Path}.")
        };
        var type = key.ResultType;
        int size = GetTypeSize(type);
        // The division bodies take raw signed words, including the UInt32 bit patterns.
        var lane = new VectorLane(bits, product ? type : NPTypeCode.Int32);
        var i = il.DeclareLocal(typeof(long));
        var last = il.DeclareLocal(typeof(long));
        var tail = il.DefineLabel();
        var done = il.DefineLabel();
        LocalBuilder? value = null, broadcast = null;

        void Count() => il.Emit(OpCodes.Ldarg_S, (byte)7);
        void Address(int operand)
        {
            il.Emit(OpCodes.Ldarg_S, (byte)operand);
            il.Emit(OpCodes.Ldloc, i);
            il.Emit(OpCodes.Ldc_I8, (long)size);
            il.Emit(OpCodes.Mul);
            il.Emit(OpCodes.Conv_I);
            il.Emit(OpCodes.Add);
        }

        void Load(int operand, bool vector)
        {
            if (operand == scalar)
                il.Emit(OpCodes.Ldloc, vector ? broadcast! : value!);
            else
            {
                Address(operand);
                if (vector) lane.Load(il);
                else EmitLoadIndirect(il, type);
            }
        }

        void Advance(int step)
        {
            il.Emit(OpCodes.Ldloc, i);
            il.Emit(OpCodes.Ldc_I8, (long)step);
            il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Stloc, i);
        }

        void Vector(bool twice)
        {
            if (twice)
            {
                Load(1 - scalar, true);
                il.Emit(OpCodes.Dup);
                EmitVectorOperationAt(il, BinaryOp.Add, type, bits);
            }
            else
            {
                Load(0, true);
                Load(1, true);
                if (product)
                    EmitVectorOperationAt(il, BinaryOp.Multiply, type, bits);
                else
                    EmitDWordDivision(il, key, lane, plan);
            }
            Address(2);
            lane.Store(il);
            Advance(lane.Count);
        }

        void Vectors(bool twice)
        {
            // Doubling needs only one add per vector. Amortize the branch
            // across four vectors, then take any remaining complete vectors.
            if (twice)
            {
                var group = il.DefineLabel();
                var singleCheck = il.DefineLabel();
                var groupLast = il.DeclareLocal(typeof(long));
                il.Emit(OpCodes.Ldloc, last);
                il.Emit(OpCodes.Ldc_I8, 3L * lane.Count);
                il.Emit(OpCodes.Sub);
                il.Emit(OpCodes.Stloc, groupLast);
                il.Emit(OpCodes.Ldloc, i);
                il.Emit(OpCodes.Ldloc, groupLast);
                il.Emit(OpCodes.Bgt, singleCheck);
                il.MarkLabel(group);
                for (int j = 0; j < 4; j++) Vector(twice: true);
                il.Emit(OpCodes.Ldloc, i);
                il.Emit(OpCodes.Ldloc, groupLast);
                il.Emit(OpCodes.Ble, group);
                il.MarkLabel(singleCheck);
                il.Emit(OpCodes.Ldloc, i);
                il.Emit(OpCodes.Ldloc, last);
                il.Emit(OpCodes.Bgt, tail);
            }
            var loop = il.DefineLabel();
            il.MarkLabel(loop);
            Vector(twice);
            il.Emit(OpCodes.Ldloc, i);
            il.Emit(OpCodes.Ldloc, last);
            il.Emit(OpCodes.Ble, loop);
        }

        // Snapshot a broadcast before writing the result, including for a pure tail.
        Count();
        il.Emit(OpCodes.Ldc_I8, 0L);
        il.Emit(OpCodes.Ble, done);
        il.Emit(OpCodes.Ldc_I8, 0L);
        il.Emit(OpCodes.Stloc, i);
        if (scalar >= 0)
        {
            value = il.DeclareLocal(GetClrType(type));
            il.Emit(OpCodes.Ldarg_S, (byte)scalar);
            EmitLoadIndirect(il, type);
            il.Emit(OpCodes.Stloc, value);
        }

        Count();
        il.Emit(OpCodes.Ldc_I8, (long)lane.Count);
        il.Emit(OpCodes.Sub);
        il.Emit(OpCodes.Stloc, last);
        il.Emit(OpCodes.Ldloc, i);
        il.Emit(OpCodes.Ldloc, last);
        il.Emit(OpCodes.Bgt, tail);
        if (scalar >= 0)
        {
            if (product)
            {
                var scale = il.DefineLabel();
                il.Emit(OpCodes.Ldloc, value!);
                il.Emit(OpCodes.Ldc_I8, 2L);
                il.Emit(OpCodes.Bne_Un, scale);
                Vectors(twice: true);
                il.Emit(OpCodes.Br, tail);
                il.MarkLabel(scale);
            }
            broadcast = il.DeclareLocal(lane.Register);
            il.Emit(OpCodes.Ldloc, value!);
            il.EmitCall(OpCodes.Call, VectorMethodCache.CreateBroadcast(bits, lane.Element), null);
            il.Emit(OpCodes.Stloc, broadcast);
        }
        Vectors(twice: false);

        il.MarkLabel(tail);
        il.Emit(OpCodes.Ldloc, i);
        Count();
        il.Emit(OpCodes.Bge, done);
        var single = il.DefineLabel();
        il.MarkLabel(single);
        Address(2);
        Load(0, false);
        Load(1, false);
        EmitScalarOperation(il, key.Op, type);
        EmitStoreIndirect(il, type);
        Advance(1);
        il.Emit(OpCodes.Ldloc, i);
        Count();
        il.Emit(OpCodes.Blt, single);

        il.MarkLabel(done);
        il.Emit(OpCodes.Ret);
        return dm.CreateDelegate<MixedTypeKernel>();
    }
}
