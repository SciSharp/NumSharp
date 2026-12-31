using System;
using System.Collections.Generic;

namespace NumSharp
{
    /// <summary>Optional override of NumPy's ufunc protocol for an array or array-like type.</summary>
    public interface INDArrayUFunc
    {
        /// <summary>Handles a ufunc call or returns <see cref="NDArrayProtocol.NotImplemented"/>.</summary>
        object __array_ufunc__(NDUFunc ufunc, string method, object[] inputs, IReadOnlyDictionary<string, object> kwargs = null);
    }

    /// <summary>Optional override of NumPy's array function protocol for an array or array-like type.</summary>
    public interface INDArrayFunction
    {
        /// <summary>Handles an array function or returns <see cref="NDArrayProtocol.NotImplemented"/>.</summary>
        object __array_function__(NDArrayFunction func, IReadOnlyList<Type> types, object[] args,
            IReadOnlyDictionary<string, object> kwargs);
    }

    /// <summary>A function with an implementation and a NumPy array-function dispatch entry point.</summary>
    public sealed class NDArrayFunction
    {
        private readonly Func<object[], IReadOnlyDictionary<string, object>, object> _implementation;

        public NDArrayFunction(string name, Func<object[], IReadOnlyDictionary<string, object>, object> implementation)
        {
            ArgumentException.ThrowIfNullOrEmpty(name);
            ArgumentNullException.ThrowIfNull(implementation);
            Name = name;
            _implementation = implementation;
        }

        public string Name { get; }

        /// <summary>Dispatches using the arguments that the NumPy function considers relevant to overriding its implementation.</summary>
        public object Invoke(ReadOnlySpan<object> relevant, object[] args, IReadOnlyDictionary<string, object> kwargs = null)
        {
            ArgumentNullException.ThrowIfNull(args);
            kwargs ??= NDArrayProtocol.EmptyKeywords;
            bool hasOverride = false;
            foreach (object operand in relevant)
                hasOverride |= operand is INDArrayFunction;
            if (!hasOverride)
                return Implement(args, kwargs);

            List<object> candidates = null;
            List<Type> types = null;
            foreach (object operand in relevant)
            {
                if (operand is not (INDArrayFunction or NDArray or NDMaskedArray))
                    continue;
                candidates ??= new List<object>();
                types ??= new List<Type>();
                NDArrayProtocol.AddCandidate(operand, candidates, types);
            }

            if (candidates is null)
                return Implement(args, kwargs);

            IReadOnlyList<Type> implementingTypes = types.AsReadOnly();
            foreach (object candidate in candidates)
            {
                object result = candidate is INDArrayFunction custom
                    ? custom.__array_function__(this, implementingTypes, args, kwargs)
                    : NDArrayProtocol.ArrayFunctionDefault(this, implementingTypes, args, kwargs);
                if (!ReferenceEquals(result, NDArrayProtocol.NotImplemented))
                    return result;
            }
            throw new TypeError($"no implementation found for '{Name}' on types that implement __array_function__: " +
                $"[{string.Join(", ", types)}]");
        }

        internal object Implement(object[] args, IReadOnlyDictionary<string, object> kwargs) => _implementation(args, kwargs);
    }

    /// <summary>Shared values and dispatch rules for the NumPy array override protocols.</summary>
    public static class NDArrayProtocol
    {
        /// <summary>A decline from an override. The dispatcher can then ask another operand type.</summary>
        public static object NotImplemented { get; } = new object();

        internal static readonly IReadOnlyDictionary<string, object> EmptyKeywords =
            new System.Collections.ObjectModel.ReadOnlyDictionary<string, object>(new Dictionary<string, object>(0));

        internal static void AddCandidate(object operand, List<object> candidates, List<Type> types)
        {
            Type type = operand.GetType();
            if (types.Contains(type))
                return;

            // Insert before the first superclass. Otherwise keep argument order.
            int index = 0;
            while (index < types.Count && !type.IsSubclassOf(types[index]))
                index++;
            types.Insert(index, type);
            candidates.Insert(index, operand);
        }

        internal static object ArrayFunctionDefault(NDArrayFunction func, IReadOnlyList<Type> types, object[] args,
            IReadOnlyDictionary<string, object> kwargs)
        {
            ArgumentNullException.ThrowIfNull(func);
            if (args is null)
                throw new TypeError("args must be a tuple.");
            if (kwargs is null)
                throw new TypeError("kwargs must be a dict.");
            if (types is null)
                throw new TypeError("types argument to ndarray.__array_function__ must be iterable");
            foreach (Type type in types)
            {
                if (type is null)
                    throw new TypeError("issubclass() arg 1 must be a class");
                if (!typeof(NDArray).IsAssignableFrom(type) && !typeof(NDMaskedArray).IsAssignableFrom(type))
                    return NotImplemented;
            }
            return func.Implement(args, kwargs);
        }
    }
}
