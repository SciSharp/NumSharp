namespace NumSharp
{
    public static partial class np
    {
        /// <summary>
        ///     Discrete Fourier Transform namespace — the port of Python's <c>numpy.fft</c> module.
        ///     Accessed exactly like Python: <c>np.fft.fft(x)</c>, <c>np.fft.rfft(x)</c>,
        ///     <c>np.fft.fftfreq(n)</c>, etc. Mirrors the <see cref="random"/> facade shape (a lowercase
        ///     property returning a module object whose methods are the functions).
        /// </summary>
        /// <remarks>https://numpy.org/doc/stable/reference/routines.fft.html</remarks>
        public static FourierModule fft { get; } = new FourierModule();
    }

    /// <summary>
    ///     The <c>numpy.fft</c> module surface, reachable as <see cref="np.fft"/>. Holds the 18 public
    ///     transforms/helpers (standard <c>fft/ifft/fft2/ifft2/fftn/ifftn</c>, real
    ///     <c>rfft/irfft/rfft2/irfft2/rfftn/irfftn</c>, hermitian <c>hfft/ihfft</c>, and helpers
    ///     <c>fftfreq/rfftfreq/fftshift/ifftshift</c>).
    ///
    ///     <para>The transforms and <c>fftfreq</c>/<c>rfftfreq</c> are members of the <see cref="TensorEngine.Fft"/>
    ///     sub-engine (<see cref="FftEngine"/>): each method here keeps its signature and its documentation and makes one
    ///     call into the sub-engine of its operand's engine (hfft on the plain view its <c>np.conjugate</c> needs),
    ///     so an engine assigned to <see cref="TensorEngine.Fft"/> computes every function of this module. The default,
    ///     <see cref="Backends.DefaultFftEngine"/>, validates and resolves everything NumPy's Python layer does —
    ///     n/axis/norm/shape/dtype and the N-D→1-D decomposition — then computes through
    ///     <c>PocketFFTDriver.Execute</c>, the managed port of pocketfft's 1-D engine.
    ///     <c>fftshift</c>/<c>ifftshift</c> roll the array object through <c>np.roll</c>.</para>
    ///     <para>By default, half, float32 and complex64 inputs produce complex64 for the complex transforms.
    ///     Inverse real transforms produce float16 for half inputs and float32 for float32 and complex64 inputs.
    ///     An explicit output receives a same-kind cast from the selected loop, which may use higher precision
    ///     than the default result.</para>
    /// </summary>
    /// <remarks>https://numpy.org/doc/stable/reference/routines.fft.html</remarks>
    [ModuleName("np.fft")]
    public partial class FourierModule
    {
        internal FourierModule() { }
    }
}
