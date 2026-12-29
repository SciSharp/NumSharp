using System;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using NumSharp.Backends.Kernels;
using NumSharp.Utilities;

namespace NumSharp.Backends.Iteration
{
    public sealed partial class BinaryNode
    {
        private void EmitComplex64Binary(ILGenerator il)
        {
            bool fusedMultiply = Fma.IsSupported || AdvSimd.Arm64.IsSupported;
            string method = _op switch
            {
                BinaryOp.Add => nameof(NDComplexMath.Add64),
                BinaryOp.Subtract => nameof(NDComplexMath.Subtract64),
                BinaryOp.Multiply => fusedMultiply ? nameof(NDComplexMath.Multiply64) : nameof(NDComplexMath.Multiply64Scalar),
                BinaryOp.Divide => nameof(NDComplexMath.Divide64),
                _ => throw new NotSupportedException($"{_op} has no complex64 loop"),
            };
            if (_op == BinaryOp.Add)
                il.Emit(_left is ConstNode && _right is not ConstNode ? OpCodes.Ldc_I4_0 : OpCodes.Ldc_I4_1);
            else if (_op == BinaryOp.Multiply && fusedMultiply)
                il.Emit(OpCodes.Ldc_I4_0);
            il.EmitCall(OpCodes.Call, typeof(NDComplexMath).GetMethod(method, BindingFlags.NonPublic | BindingFlags.Static), null);
        }
    }
    public sealed partial class UnaryNode
    {
        private void EmitComplex64Projection(ILGenerator il)
        {
            if (_op == UnaryOp.Abs)
            {
                DirectILKernelGenerator.EmitUnaryScalarOperation(il, _op, NPTypeCode.Complex64);
                return;
            }

            if (_op == UnaryOp.Angle)
            {
                il.EmitCall(OpCodes.Call, typeof(NDComplexMath).GetMethod(
                    nameof(NDComplexMath.Angle64), BindingFlags.NonPublic | BindingFlags.Static), null);
                return;
            }

            string field = _op == UnaryOp.Real ? nameof(Complex64.Real) : nameof(Complex64.Imaginary);
            il.Emit(OpCodes.Ldfld, typeof(Complex64).GetField(field));
        }
    }
}
