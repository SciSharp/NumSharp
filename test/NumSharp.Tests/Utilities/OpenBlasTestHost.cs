using System.Runtime.InteropServices;
using NumSharp.Interop.OpenBLAS;

namespace NumSharp.Tests;

/// <summary>Identifies the NumPy reference for a backend already enabled at one thread.</summary>
internal static class OpenBlasTestHost
{
    /// <summary>
    /// NumPy 2.5.4 on glibc Linux x64 with the bundled scipy-openblas Haswell kernel. The Windows build of
    /// the same kernel rounds some products differently. Check the loaded binary after enabling the backend.
    /// </summary>
    internal static bool IsLinuxHaswell =>
        RuntimeInformation.RuntimeIdentifier == "linux-x64" &&
        OpenBlasEngine.CoreName == "Haswell" && OpenBlasEngine.IsBundledLibrary;
}
