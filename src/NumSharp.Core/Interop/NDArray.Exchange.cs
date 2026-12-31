using System;
using NumSharp.Backends.Strings;
using NumSharp.Interop;

namespace NumSharp
{
    public partial class NDArray
    {
        /// <summary>Returns the static NumSharp namespace facade for supported Array API Standard versions.</summary>
        public Type __array_namespace__(object api_version = null) => ResolveArrayNamespace(api_version);

        /// <summary>Captures version-3 array-interface metadata and retains the underlying buffer.</summary>
        /// <remarks>Dispose the result when its data pointer is no longer used.</remarks>
        public NDArrayInterface __array_interface__ => new NDArrayInterface(this);

        /// <summary>Captures the array-struct layout and retains the underlying buffer.</summary>
        /// <remarks>The result is managed. The pythonnet bridge exposes this protocol as a CPython capsule.</remarks>
        public NDArrayStruct __array_struct__ => new NDArrayStruct(this);

        internal static Type ResolveArrayNamespace(object apiVersion)
        {
            if (apiVersion is null or "2021.12" or "2022.12" or "2023.12" or "2024.12")
                return typeof(np);
            if (apiVersion is string version)
                throw new ValueError($"Version \"{version}\" of the Array API Standard is not supported.");
            throw new ValueError($"Only None and strings are allowed as the Array API version, but received: {NDPyObject.Str(apiVersion)}.");
        }
    }

    public partial class NDMaskedArray
    {
        /// <inheritdoc cref="NDArray.__array_namespace__(object)"/>
        public Type __array_namespace__(object api_version = null) => NDArray.ResolveArrayNamespace(api_version);

        /// <inheritdoc cref="NDArray.__array_interface__"/>
        public NDArrayInterface __array_interface__ => _data.__array_interface__;

        /// <inheritdoc cref="NDArray.__array_struct__"/>
        public NDArrayStruct __array_struct__ => _data.__array_struct__;
    }
}
