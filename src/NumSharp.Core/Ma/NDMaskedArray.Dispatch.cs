using System;
using System.Collections.Generic;

namespace NumSharp
{
    public partial class NDMaskedArray
    {
        /// <summary>Executes the ndarray ufunc protocol with masked operands and returns its wrapped result.</summary>
        public virtual object __array_ufunc__(NDUFunc ufunc, string method, object[] inputs, IReadOnlyDictionary<string, object> kwargs = null)
            => NDUFuncDispatch.InvokeDefault(ufunc, method, inputs, kwargs);

        /// <summary>Runs the function's implementation if all participating types are NumPy array types.</summary>
        public virtual object __array_function__(NDArrayFunction func, IReadOnlyList<Type> types, object[] args,
            IReadOnlyDictionary<string, object> kwargs)
            => NDArrayProtocol.ArrayFunctionDefault(func, types, args, kwargs);
    }
}
