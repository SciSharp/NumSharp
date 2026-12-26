using System;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.Intrinsics.X86;

// =============================================================================
// DirectILKernelGenerator.MatMul.Panel - the register kernel of the managed float32 and float64 products
// =============================================================================
//
// One kernel multiplies one to eight rows of the left operand with a panel of columns of the right one, one or two registers wide,
// and adds the product to the result. The sums stay in registers over the whole depth:
//
//     for (k = 0; k < depth; k++)
//         for (r = 0; r < rows; r++)
//             sums[r] += left[r, k] * right[k, 0..columns)
//
// Each element of the result sees its products in increasing k and one addition a product, exactly as in a loop over single numbers.
// So the registers' width, the number of rows taken together and the order of the blocks do not change a bit of a finite result; only
// whether a product is rounded before it is added does, and that is part of the kernel's name.
//
// It is emitted because the loops over rows and registers are unrolled for the sizes that a processor's registers hold: 512 bits, 256
// bits with 32 or with 16 registers, and what is left at the edges.
//
// =============================================================================

namespace NumSharp.Backends.Kernels
{
    /// <summary>Adds the product of a few rows and a panel of columns to a part of the result; the sums stay in registers over the depth.</summary>
    /// <param name="left">Element (row 0, depth 0) of the left operand's rows.</param>
    /// <param name="leftRow">Signed bytes from one row of the left operand to the next.</param>
    /// <param name="leftNext">Signed bytes from one element of a left row to the next (along the depth).</param>
    /// <param name="right">Element (depth 0, column 0) of the panel. The columns of one depth lie side by side.</param>
    /// <param name="rightNext">Signed bytes from one depth of the panel to the next.</param>
    /// <param name="result">Element (row 0, column 0) of the part of the result; it is read first, so it holds zeros or an earlier part of
    ///     the sum.</param>
    /// <param name="resultRow">Signed bytes from one row of the result to the next.</param>
    /// <param name="depth">How many products each sum gets: at least 1, since the loop tests its end after the first.</param>
    internal unsafe delegate void ProductPanel(byte* left, nint leftRow, nint leftNext, byte* right, nint rightNext, byte* result, nint resultRow, nint depth);

    public static partial class DirectILKernelGenerator
    {
        /// <summary>The most rows a <see cref="ProductPanel"/> takes: with two registers of columns their sums fill 16 of 32 registers.</summary>
        internal const int ProductPanelRows = 8;

        /// <summary>
        ///     The kernels that were asked for, by <see cref="GetProductPanel"/>'s index. An array and no dictionary: a product of 16 by 16
        ///     numbers takes 0.2 microseconds and asks for two or three of them.
        /// </summary>
        private static readonly ProductPanel[] _productPanels = new ProductPanel[2 * 2 * 2 * 2 * ProductPanelRows];

        /// <summary>The kernel for a number of rows and registers; compiled at the first call.</summary>
        /// <param name="single">True for float32, false for float64.</param>
        /// <param name="bits">The registers' width: 512 (needs <see cref="Avx512F"/>) or 256 (needs <see cref="Avx"/>).</param>
        /// <param name="registers">Registers of columns: 1 or 2.</param>
        /// <param name="rows">Rows of the left operand: 1 to <see cref="ProductPanelRows"/>.</param>
        /// <param name="fused">True adds each product unrounded (needs <see cref="Fma"/>), false rounds it first. The two differ in the last
        ///     bits: the caller has to ask for what the columns had before.</param>
        /// <returns>The kernel. Two threads that ask at the same time may compile it twice; either one is right.</returns>
        internal static ProductPanel GetProductPanel(bool single, int bits, int registers, int rows, bool fused)
        {
            int index = ((((single ? 2 : 0) + (bits == 512 ? 1 : 0)) * 2 + registers - 1) * 2 + (fused ? 1 : 0)) * ProductPanelRows + rows - 1;
            return _productPanels[index] ??= EmitProductPanel(single ? typeof(float) : typeof(double), bits, registers, rows, fused);
        }

        /// <summary>Emits the kernel.</summary>
        /// <param name="type">float or double.</param>
        /// <param name="bits">The registers' width, 512 or 256.</param>
        /// <param name="registers">Registers of columns: 1 or 2.</param>
        /// <param name="rows">Rows of the left operand: 1 to <see cref="ProductPanelRows"/>.</param>
        /// <param name="fused">Whether the products are added unrounded.</param>
        /// <returns>The compiled kernel.</returns>
        private static ProductPanel EmitProductPanel(Type type, int bits, int registers, int rows, bool fused)
        {
            var method = new DynamicMethod($"IL_ProductPanel_{type.Name}_{bits}x{registers}_{rows}rows{(fused ? "_fused" : "")}", typeof(void),
                new[] { typeof(byte*), typeof(nint), typeof(nint), typeof(byte*), typeof(nint), typeof(byte*), typeof(nint), typeof(nint) },
                typeof(DirectILKernelGenerator), skipVisibility: true);
            var il = method.GetILGenerator();
            Type vector = VectorMethodCache.V(bits, type), api = bits == 512 ? typeof(Avx512F) : typeof(Avx);
            Type[] two = { vector, vector }, three = { vector, vector, vector };
            // The processor's own instructions: Vector512's operators may become two halves where .NET prefers 256 bits.
            MethodInfo fuse = bits == 512 ? typeof(Avx512F).GetMethod(nameof(Avx512F.FusedMultiplyAdd), three) : typeof(Fma).GetMethod(nameof(Fma.MultiplyAdd), three);
            MethodInfo multiply = api.GetMethod(nameof(Avx.Multiply), two), add = api.GetMethod(nameof(Avx.Add), two);

            var sums = new LocalBuilder[rows, registers];
            var columns = new LocalBuilder[registers];
            for (int v = 0; v < registers; v++)
            {
                columns[v] = il.DeclareLocal(vector);
                for (int r = 0; r < rows; r++)
                    sums[r, v] = il.DeclareLocal(vector);
            }

            LocalBuilder x = il.DeclareLocal(vector), at = il.DeclareLocal(typeof(byte*));
            LocalBuilder threeRows = il.DeclareLocal(typeof(nint)), lowerRows = il.DeclareLocal(typeof(byte*));

            // An address holds a pointer and one, two or four times a register: rows 3 and 7 need the triple step, rows 4 to 7 a pointer
            // of their own.
            il.Emit(OpCodes.Ldarg_1);
            il.Emit(OpCodes.Ldc_I4_3);
            il.Emit(OpCodes.Conv_I);
            il.Emit(OpCodes.Mul);
            il.Emit(OpCodes.Stloc, threeRows);
            il.Emit(OpCodes.Ldarg_0);
            il.Emit(OpCodes.Ldarg_1);
            il.Emit(OpCodes.Ldc_I4_4);
            il.Emit(OpCodes.Conv_I);
            il.Emit(OpCodes.Mul);
            il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Stloc, lowerRows);

            // The sums go on from what the result holds: a deep product comes here in several parts.
            EachSum((r, v) =>
            {
                EmitPlace(v);
                il.EmitCall(OpCodes.Call, VectorMethodCache.Load(bits, type), null);
                il.Emit(OpCodes.Stloc, sums[r, v]);
            });

            var top = il.DefineLabel();
            il.MarkLabel(top);
            for (int v = 0; v < registers; v++)
            {
                il.Emit(OpCodes.Ldarg_3);
                il.Emit(OpCodes.Ldc_I4, v * bits / 8);
                il.Emit(OpCodes.Conv_I);
                il.Emit(OpCodes.Add);
                il.EmitCall(OpCodes.Call, VectorMethodCache.Load(bits, type), null);
                il.Emit(OpCodes.Stloc, columns[v]);
            }

            for (int r = 0; r < rows; r++)
            {
                if (r < 4)
                    il.Emit(OpCodes.Ldarg_0);
                else
                    il.Emit(OpCodes.Ldloc, lowerRows);
                switch (r & 3)
                {
                    case 1:
                        il.Emit(OpCodes.Ldarg_1);
                        il.Emit(OpCodes.Add);
                        break;
                    case 2:
                        il.Emit(OpCodes.Ldarg_1);
                        il.Emit(OpCodes.Ldc_I4_2);
                        il.Emit(OpCodes.Conv_I);
                        il.Emit(OpCodes.Mul);
                        il.Emit(OpCodes.Add);
                        break;
                    case 3:
                        il.Emit(OpCodes.Ldloc, threeRows);
                        il.Emit(OpCodes.Add);
                        break;
                }

                il.Emit(type == typeof(float) ? OpCodes.Ldind_R4 : OpCodes.Ldind_R8);
                il.EmitCall(OpCodes.Call, VectorMethodCache.CreateBroadcast(bits, type), null);
                il.Emit(OpCodes.Stloc, x);
                for (int v = 0; v < registers; v++)
                {
                    if (!fused)
                        il.Emit(OpCodes.Ldloc, sums[r, v]);
                    il.Emit(OpCodes.Ldloc, x);
                    il.Emit(OpCodes.Ldloc, columns[v]);
                    if (fused)
                    {
                        il.Emit(OpCodes.Ldloc, sums[r, v]);
                        il.EmitCall(OpCodes.Call, fuse, null);
                    }
                    else
                    {
                        il.EmitCall(OpCodes.Call, multiply, null);
                        il.EmitCall(OpCodes.Call, add, null);
                    }

                    il.Emit(OpCodes.Stloc, sums[r, v]);
                }
            }

            // On to the next depth.
            il.Emit(OpCodes.Ldarg_0);
            il.Emit(OpCodes.Ldarg_2);
            il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Starg_S, (byte)0);
            il.Emit(OpCodes.Ldloc, lowerRows);
            il.Emit(OpCodes.Ldarg_2);
            il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Stloc, lowerRows);
            il.Emit(OpCodes.Ldarg_3);
            il.Emit(OpCodes.Ldarg_S, (byte)4);
            il.Emit(OpCodes.Add);
            il.Emit(OpCodes.Starg_S, (byte)3);
            il.Emit(OpCodes.Ldarg_S, (byte)7);
            il.Emit(OpCodes.Ldc_I4_1);
            il.Emit(OpCodes.Conv_I);
            il.Emit(OpCodes.Sub);
            il.Emit(OpCodes.Starg_S, (byte)7);
            il.Emit(OpCodes.Ldarg_S, (byte)7);
            il.Emit(OpCodes.Ldc_I4_0);
            il.Emit(OpCodes.Conv_I);
            il.Emit(OpCodes.Bgt, top);

            EachSum((r, v) =>
            {
                il.Emit(OpCodes.Ldloc, sums[r, v]);
                EmitPlace(v);
                il.EmitCall(OpCodes.Call, VectorMethodCache.Store(bits, type), null);
            });
            il.Emit(OpCodes.Ret);
            return method.CreateDelegate<ProductPanel>();

            // Walks the result row by row, "at" being the current one's address, and emits something for each of its registers.
            void EachSum(Action<int, int> emit)
            {
                il.Emit(OpCodes.Ldarg_S, (byte)5);
                il.Emit(OpCodes.Stloc, at);
                for (int r = 0; r < rows; r++)
                {
                    for (int v = 0; v < registers; v++)
                        emit(r, v);
                    if (r + 1 == rows)
                        break;
                    il.Emit(OpCodes.Ldloc, at);
                    il.Emit(OpCodes.Ldarg_S, (byte)6);
                    il.Emit(OpCodes.Add);
                    il.Emit(OpCodes.Stloc, at);
                }
            }

            // Pushes the address of a register's place in the current row of the result.
            void EmitPlace(int v)
            {
                il.Emit(OpCodes.Ldloc, at);
                il.Emit(OpCodes.Ldc_I4, v * bits / 8);
                il.Emit(OpCodes.Conv_I);
                il.Emit(OpCodes.Add);
            }
        }
    }
}
