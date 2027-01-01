using System;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace NumSharp.Interop
{
    /// <summary>An owned handle to a native shared library.</summary>
    public sealed class CtypesLibrary : SafeHandleZeroOrMinusOneIsInvalid
    {
        internal CtypesLibrary(string path) : base(ownsHandle: true) => SetHandle(NativeLibrary.Load(path));

        /// <summary>Finds a symbol in the library. Keep the handle open while using the address.</summary>
        public nint GetExport(string name)
        {
            bool retained = false;
            try
            {
                DangerousAddRef(ref retained);
                return NativeLibrary.GetExport(handle, name);
            }
            finally
            {
                if (retained)
                    DangerousRelease();
            }
        }

        protected override bool ReleaseHandle()
        {
            NativeLibrary.Free(handle);
            return true;
        }
    }
}
