using System;
using System.Reflection;
using System.Reflection.Emit;

namespace NumSharp.Backends.Kernels
{
    public static partial class DirectILKernelGenerator
    {
        // A register as seen by the emitter. A body may use a different lane type from
        // storage (e.g. Half bits as Int16), or produce two registers for one input.
        // Width is a property of the selected loop, never mutable process state.
        private readonly struct VectorLane
        {
            internal readonly int Bits;
            internal readonly Type Element;
            internal readonly int Count;

            internal VectorLane(int bits, NPTypeCode type)
            {
                Bits = bits;
                Element = GetSimdLaneType(type);
                Count = bits / (8 * GetTypeSize(type));
            }

            internal Type Register => VectorMethodCache.V(Bits, Element);
            internal void Load(ILGenerator il) => EmitVectorLoadAt(il, Bits, Element);
            internal void Store(ILGenerator il) => EmitVectorStoreAt(il, Bits, Element);

            internal void As(ILGenerator il, Type target)
            {
                if (Element != target)
                    il.EmitCall(OpCodes.Call, VectorMethodCache.As(Bits, Element, target), null);
            }

            internal void From(ILGenerator il, Type source)
            {
                if (source != Element)
                    il.EmitCall(OpCodes.Call, VectorMethodCache.As(Bits, source, Element), null);
            }

            internal MethodInfo Binary(string name) => VectorMethodCache.Generic(Bits, name, Element, 2);
        }
    }
}
