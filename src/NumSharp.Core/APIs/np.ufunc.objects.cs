namespace NumSharp
{
    public static partial class np
    {
        public static partial class ufunc
        {
            /// <summary>Gets the universal function exported by NumPy under the given name.</summary>
            /// <remarks>Aliases, such as <c>abs</c> and <c>absolute</c>, return the same object.</remarks>
            public static NDUFunc Get(string name) => NDUFuncRegistry.Get(name);
        }
    }
}
