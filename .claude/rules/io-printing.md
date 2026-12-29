---
paths:
  - "src/NumSharp.Core/IO/**"
  - "src/NumSharp.Core/APIs/np.{save,load,array2string}*.cs"
  - "src/NumSharp.Core/Backends/Printing/**"
  - "src/NumSharp.Core/Casting/NDArray.ToString.cs"
  - "test/NumSharp.Tests/IO/**"
  - "test/oracle/{gen_npy_oracle,verify_npy_interop}.py"
  - "test/oracle/interop_write.cs"
---

# File I/O and printing

## `.npy` / `.npz`

A port of NumPy 2.5.4's `numpy/lib/_format_impl.py` (NEP-01) in `IO/{NpyFormat,NpzFile,PyLiteral}.cs`, with
`APIs/np.{save,load}.cs`. The writer is byte-for-byte identical to NumPy's own `np.save`, not merely readable by it:
format versions 1.0 / 2.0 / 3.0 (2- or 4-byte header length; latin-1 or UTF-8), 64-byte `ARRAY_ALIGN` data alignment
(mmap-ready), `fortran_order` both ways (write through the transpose; read through reshape-reversed + transpose), and
big-endian files byte-swapped to native on read (per component: `>c16` swaps in 8s, `>U1` in 4s). Headers parse through
a Python-literal parser (`PyLiteral`, standing in for `ast.literal_eval`), so key order, whitespace, quoting, trailing
commas and the Python 2 `3L` suffix all work; `max_header_size` (default 10000) bounds hostile input, and `allow_pickle`
lifts it.
- `np.load` returns `object`: `NDArray` for a `.npy`, `NpzFile` for a `.npz`, dispatching on the magic bytes (NumPy's
  content-dependent return; C# has no union type). `np.load_npy` / `np.load_npz` are the typed forms, and each reports a
  directed error if handed the other kind. `NpzFile` is lazy and cached, takes `"w"` or `"w.npy"` as keys, and has
  NumPy's members and names: `NpzFile(fid, own_fid, allow_pickle, max_header_size)` (a path owns its file), `files`
  (stripped), `keys()` / `values()` / `items()` / `get(key, default)`, `f` (NumPy's `BagObj`: `npz.f.weights`), `zip`,
  `fid` (the stream only when owned), `allow_pickle`, `max_header_size` and `close()` (then `zip` / `fid` / `f` are null);
  the dictionary interface's `Count` / `Keys` / `Values` are explicit, `ContainsKey` / `TryGetValue` / the indexer /
  `foreach` stay C#'s, and it must be disposed. It is safe to share between
  threads: a cached member is returned without a lock, every read of the archive (a first load, `GetRawBytes`,
  `IsArray`'s magic check, `Dispose`) runs under one gate because a `ZipArchive` reads one stream, and two threads loading
  the same member first get one instance.

- `np.lib.format` (`APIs/np.lib.format.cs`) is NumPy's `numpy.lib.format` over `NpyFormat`'s statements, typed:
  `magic(major, minor)`, `read_magic(fp)` (a `(major, minor)` tuple), `dtype_to_descr(dtype)` (`dtype.str` for a legacy
  dtype, byte order kept; `'|O'` for a StringDType), `descr_to_dtype(descr)` (`np.dtype(descr)`, NumPy's statement for
  a string), `drop_metadata`, `header_data_from_array_1_0` (an `IDictionary` with a copied `long[]` shape),
  `write_array_header_1_0` / `_2_0`, `read_array_header_1_0` / `_2_0` (`(long[] shape, bool fortran_order, DType
  dtype)`, the header's own descriptor), `write_array` / `read_array` (`np.save` / `np.load`'s bytes), `open_memmap`,
  and the constants (`ARRAY_ALIGN`, `BUFFER_SIZE`, `MAGIC_LEN`, `MAGIC_PREFIX`, `GROWTH_AXIS_MAX_DIGITS`,
  `EXPECTED_KEYS`). NumPy's ValueErrors are `ValueError` with NumPy's texts (`Header length 80069 too big for
  version=(1, 0)` included). `isfileobj` is specific to CPython's file objects.

| Dtype | Maps to | Notes |
|-------|---------|-------|
| Boolean/SByte/Byte | `\|b1` / `\|i1` / `\|u1` | single-byte types take the `\|` prefix, never `<` |
| Int16…UInt64, Half, Single, Double | `<i2`…`<u8`, `<f2`, `<f4`, `<f8` | direct |
| Complex64 | `<c8` | Two float32 components, each swapped independently for big-endian input |
| Complex | `<c16` | Two float64 components |
| datetime64 / timedelta64 | `<M8[unit]` / `<m8[unit]` | Eight-byte counts and NaT. Native files can be mapped, and loading a big-endian file swaps each cell. |
| `S` / `U` (fixed width) | `\|S<n>` / `<U<n>` | byte for byte, mmap too; a `>U` file swaps per 4-byte code point |
| `StringDType` (`T`) | `\|O` + NumPy's pickle | below |
| Char | `<U1` | WRITES `<U1` (2-byte UTF-16 widened to 4-byte UCS-4; non-BMP rejected); a `<U1` file reads back as a `U1` string array |
| Decimal | — | `NotSupportedException`: no NumPy dtype (cast to Double) |

- Fixed-width records, their subarray fields, and opaque void descriptors round-trip. Subarray fields use NumPy's
  `(name, format, shape)` entry. Object arrays other than a `T` array's pickle and unsupported extended precision are
  rejected. Zero-width `<U0` and `|S0` parse as NumPy descriptors before the unsupported-storage check.
- `.npy` / `.npz` hold a `T` array as NumPy's pickle: NumPy writes the header `'descr': '|O'` and
  `pickle.dump(array, protocol=4)`, and `IO/NpyPickle.cs` writes the same bytes and reads them back, for a `T` array ONLY
  (NumSharp has no general unpickler).
  - Writer = CPython 3.12's C pickler for that object graph: a frame is committed at the first `save()` that finds it at
    64 KiB or more (EVERY save starts with that boundary check, atoms too), a frame under 4 bytes loses its header, a
    payload of 64 KiB or more goes outside the frames, `MEMOIZE` per memoized object, `BINGET` only where CPython hands
    out the SAME object (its cached strings `''` and one character below U+0100, and the na_object), `MARK … APPENDS`
    per 1000 items (a one-element list is item + `APPEND`). Elements in C logical order; `is_fortran` for an F-and-not-C
    array. It refuses an na_object with no pickle form it writes (`Half`, `decimal`).
  - Reader = the binary opcodes of protocols 2–5 over inert values (a global is two names, a `REDUCE` a record, nothing is
    ever called), then exactly NumPy's graph (`_reconstruct(ndarray, (0,), b'b')` + `(1, shape,
    _convert_to_stringdtype_kwargs(coerce[, na]), is_fortran, [elements])`); any other pickle is refused by name. The
    whole pickle sits in ONE buffer from `SizeBucketedBufferPool` (raw `NativeMemory` there fails the oracle gate
    `EveryRawNativeAllocation_IsAKnownChokepoint`), each text is an offset into it, and its UTF-8 bytes are packed
    straight into its cell (validated strictly; a string na_object compared by bytes), the arena reserved once: no string
    per element. The buffer grows only by what the stream delivers (a frame claiming 1 TB is a FormatException, never an
    allocation). An F array is filled in C order at F positions (the arena order NumPy's `_setlist_pkl` gives). A sparse
    `LONG_BINPUT` goes to a dictionary and counts towards `memo_len` as in CPython.
  - NumPy's texts: `Object arrays cannot be loaded when allow_pickle=False` (house FormatException), `Object arrays cannot
    be saved when allow_pickle=False` (ValueError, after the header), `Array can't be memory-mapped: Python objects in
    dtype.`, and `read_array`'s `UnicodeError: Unpickling a python object failed: UnicodeDecodeError('utf-8', b'\xff', 0,
    1, 'invalid start byte')` + its `encoding=` line for a text that is not UTF-8. NumPy ignores the header's shape and
    order for a pickle; so does NumSharp.
  - Gates: the `.npy` oracle's section 12 (`tpickle` byte-exact writes + reads with memory-order cells, `tpickle_raw`
    protocols 2–5 and an F source, `tnpz`), `IO/NpyOracleStringDTypeTests.cs`, `IO/NpyStringDTypePickleTests.cs`
    (several pickles in one stream, hostile lengths, the memo, refusals), and the reverse gate
    `test/oracle/verify_npy_interop.py` (NumPy reads `T` files and an `.npz` member NumSharp wrote).
- `np.memmap` maps raw file data and normalizes the four mode aliases. `np.lib.format.open_memmap` reads a `.npy` header
  or creates it in `w+` mode. Both return `NDMemmap`, with `flush()`, `filename`, `mode` and byte `offset`. Basic slices,
  transposes, axis swaps, reshapes, ravels and dtype views keep `flush()` when they share mapped elements. Raw maps and
  `.npy` maps use the same bounded accessor (`IO/NpyFormat.MemoryMapping.cs`). `np.load(path, mmap_mode=…)` returns
  an `NDMemmap` through its array route.
  As NumPy behaves through `np.load`: `r`/`readonly` → a read-only view; `r+` → read-write (flushes to disk);
  `c` → copy-on-write (not flushed). The other four documented spellings validate but fail downstream as in NumPy:
  `w+` → `TypeError "object of type 'NoneType' has no len()"`, `write`/`copyonwrite`/`readwrite` → `ValueError "invalid
  mode: '<mode>b'"` (they contain the letter w, so `open_memmap` misroutes them into its create branch; NumSharp does not
  truncate the file as NumPy's `w+` does). Validation happens only on the `.npy` branch: an `.npz` ignores `mmap_mode`
  (even an invalid value). mmap needs a real path: a stream / `byte[]` npy raises `ValueError "…Memmap cannot use existing
  file handles"`. Big-endian files are refused (`NotSupportedException`): NumSharp byte-swaps them on read. Native
  `<c8` maps directly to complex64 storage. An object (`T` pickle) file is NumPy's `ValueError "Array can't be
  memory-mapped: Python objects in dtype."`. Tests: `IO/NpyMemmapTests.cs`.
- Every file NumSharp opens by path is shared as Python's `open()` shares it on Windows (`FILE_SHARE_READ |
  FILE_SHARE_WRITE`, .NET's `FileShare.ReadWrite`), through `IO/NDFileShare.cs` (`OpenRead`, `Create`, `Open`): the
  memmap's handle, `np.load` (.npy / .npz), `np.save` / `np.savez`, `np.loadtxt` / `np.savetxt`, `ndarray.tofile`,
  `np.fromfile`. A live `r+` map admits other loads and maps of its file, and a file another handle holds open read-write
  is read and overwritten, as in NumPy (parity QA-39; .NET's defaults refused both). A new file-opening site takes its
  stream from `NDFileShare`. Sharing is not coordination: two writers interleave, as in NumPy. Gate:
  `IO/FileShareMode.Tests.cs`.
- Intentional divergences: the five unsupported dtypes above are the only files NumPy loads that NumSharp refuses. NumPy
  reports `shape: (True,)` and overflowing dims through a later TypeError/OverflowError where NumSharp rejects them up
  front (both refuse; the text differs). Big-endian files byte-swap to native (NumPy keeps a byte-swapped dtype), and
  `Char` round-trips U+0000 as a NUL where NumPy's `<U` reports `''` (the bytes are identical).
- Traps:
  - `(1)` is not a tuple: only a comma makes one in Python, so `'shape': (1)` is the int 1 and NumPy rejects it
    (`PyLiteral.ParseTuple` tracks `sawComma`).
  - A header-length field is attacker-controlled: `ReadBytes` sizes its buffer from what the stream holds (seekable ⇒
    exact) and grows as bytes arrive, never from `count` (a 28-byte file can claim a 4 GB header). Pinned by
    `HostileHeaderLength_DoesNotAllocateTheClaim`.
  - `NpzFile`'s name map needs NumPy's TWO passes, not one interleaved loop: `dict(zip(stripped, full))`, then
    `.update(zip(full, full))`. For an archive holding both `a` and `a.npy` (both strip to `a`), pass 2 re-points `a` at
    the entry literally named `a`. Within a pass, later entries win (a zip may repeat a name and Python's dict keeps the
    last; .NET's `GetEntry` returns the first). Pinned by the `npz_*_names` cases.
  - Never buffer an npz member to sniff its magic: `MemoryStream`/`byte[]` cap at 2 GB. `NpyFormat.ReadArray` is strictly
    forward-only, so `StartsWithNpyMagic` sniffs on one `entry.Open()` and the reader streams from a fresh one. Pinned by
    `Npz_StreamsMembers_RatherThanBufferingThem`.
- Size limits: `.npy` and `.npz` both round-trip > 4 GiB (verified at 5 GiB across every 32-bit boundary, NumPy reading
  the result; the 5 GiB header is byte-identical to NumPy's). Array data lives in unmanaged memory and both IO paths stream
  in 256 KB chunks; Zip64 comes from .NET's `ZipArchive` on demand (NumPy forces `force_zip64=True`, gh-10776). The only
  2 GB ceilings are the `byte[]`-returning conveniences (`np.save(arr)`, `np.savez(...)` → `byte[]`,
  `NpzFile.GetRawBytes`): use the path/stream overloads above 2 GB. Tests: `NpyLargeFileTests` (`[HighMemory]`
  `[LongIndexing]`, excluded from CI; ~8 GB RAM + ~6 GB disk).
- Gates: `test/oracle/gen_npy_oracle.py` → `IO/corpus/npy_oracle.zip` (real NumPy output) replayed by `NpyOracleTests`
  under `NpyOracle` (`oracle.md`); the manual reverse-interop gate `python test/oracle/verify_npy_interop.py` (NumPy reads
  NumSharp's output, the direction byte equality cannot cover for `.npz`). `NumpyCompatibilityTests` /
  `NpyFormatVersionTests` read the hand-made fixtures in `test_compat/` relative to the working directory, which the
  csproj copies (keep that rule: without the fixtures the tests would assert nothing).

## Text I/O

`np.savetxt`, `np.loadtxt`, `np.fromstring`, `np.fromfile`, `ndarray.tofile`, Python's codecs and the `%` operator:
`text-io.md`.

## Printing

`NDArray.ToString()` is a byte-exact port of NumPy 2.5.4's array printing (`numpy/_core/arrayprint.py` + `dragon4.c`;
`Backends/Printing/{PrintOptions,Dragon4,ElementFormatters,ArrayFormatter}.cs`, `APIs/np.array2string.cs`,
`Casting/NDArray.ToString.cs`): `ToString()` / `ToString(false)` → `np.array_str` (`[0 1 2]`), `ToString(true)` →
`np.array_repr` (`array([0, 1, 2], dtype=…)`). It covers decimal-point float alignment, the maxprec/unique/fixed float
modes, the exp-format cutoffs (per dtype, native-precision ratio), nan/inf fields, complex, summarization at `threshold`
(with `…` and edgeitems), line wrapping at `linewidth`, the 0-d `str`/`repr` asymmetry (`5.0` / `5.`), and the repr
dtype/shape suffixes. The class is read at run time, by the functions too (the formatter's entries are `[SubclassAware]`):
`np.array_repr(m)` is `matrix(...)`, and a chararray prints stripped text. The shortest digits come from Ryu in the value's own
precision (`FloatDigits.Shortest`; .NET's `"R"`, kept for reference as `ShortestR`, differs on the .NET 10 runtime for 2^-25 and
2^-958), but every rounding goes
through `ToString("F"|"E"+precision)` (which rounds the true binary value half to even), never through the shortest
string. NumSharp's `Char` dtype renders as strings (no NumPy equivalent). API: `array2string`, `array_repr`, `array_str`,
`format_float_positional`, `format_float_scientific`, `get_printoptions`, `printoptions` (an IDisposable context),
`set_printoptions`.
- The print options and `np.setbufsize` are context-local, NumPy's `ContextVar`s under the oracle's Python 3.12 (parity
  QA-40; `Utilities/NDContextVar.cs`): a value set with `set_printoptions` or inside `printoptions(...)` applies to the
  setting flow and to the asynchronous work it starts (an `await` continuation, `Task.Run`, the thread pool: asyncio
  copies the context into a task and into `asyncio.to_thread`), while a `new Thread` (or a long-running task) starts at
  the defaults, as `threading.Thread` does, and a worker's own setting stays in the worker. The entry remembers its
  setter's thread; a dedicated thread that inherited it drops it on its first read. `[Misaligned]`: the thread pool also
  serves what Python's `ThreadPoolExecutor` does (its workers start fresh), and a queued work item inherits here
  (`ThreadPool.UnsafeQueueUserWorkItem` or `ExecutionContext.SuppressFlow` give a clean slate). Gates:
  `Backends/Printing/PrintOptionsContext.Test.cs`, `APIs/np.bufsize.Test.cs`.
- The layout engine is NumPy's `_formatArray` text written by an explicit-stack WALK (`ArrayFormatter.FormatArray`,
  `FormatRow`, `CollectReducedValues`), not a recursion: elements are read at `Shape.offset + Σ index·stride`
  (`UnmanagedStorage.ElementAtResolvedOffset`, no view per level), the text goes in order into one buffer, a hanging
  indent is a counted run of spaces and a row's first indent is dropped as it is written (NumPy's
  `s[len(hanging_indent):]`). NumPy's 64-dimension cap bounds its recursion; NumSharp's uncapped rank did not, and the
  former recursive port overflowed the stack (ending the process) from about 2,000 dimensions and was quadratic in the
  rank (parity QA-50). Now any rank prints in time linear in the text (rank 300,000: 2.4 M characters in 68 ms), byte
  for byte what the recursion printed (a 4,757-case before/after corpus over dtypes, layouts, options, masked, text,
  object and matrix arrays). Gates: `Casting/np.ArrayPrint.ParityTests.cs` (`Deep_*`: NumPy's literal at rank 64, its
  pattern at 2,000 and 200,000).

`np.format_float_positional` / `np.format_float_scientific` are NumPy's `dragon4.c`, statement for statement
(`Backends/Printing/Dragon4.Port.cs`, `Dragon4.BigInt.cs`). The array printer keeps the emulation of `Dragon4.cs` (exact
for the options it uses); the scalar formatters take NumPy's WHOLE option set, where only NumPy's code gives NumPy's text.
- Signatures are NumPy's: `format_float_positional(object x, int? precision = null, bool unique = true, bool fractional
  = true, string trim = "k", bool sign = false, int? pad_left = null, int? pad_right = null, int? min_digits = null)` and
  `format_float_scientific(object x, int? precision = null, bool unique = true, string trim = "k", bool sign = false,
  int? pad_left = null, int? exp_digits = null, int? min_digits = null)`.
- x: a `Half` / `float` / `double` is the np.float16 / np.float32 / np.float64 scalar, each printed with its OWN digits
  (`0.1f` → `'0.1'`); anything else is CPython's `PyFloat_AsDouble` to float64: a C# integer, `BigInteger` or `bool` is a
  Python int, correctly rounded (`int too large to convert to float`, OverflowError); a `char` is np.uint16; a `decimal`
  its float64; a 0-d NDArray is `float(a)` (its element, a 0-d text array parsed; complex: `float() argument must be a
  string or a real number, not 'complex'`); a 1-D array `only 0-dimensional arrays can be converted to Python scalars`;
  anything else `must be real number, not str` / `NoneType` / `list` / `tuple` / `bytes`.
- Check order is NumPy's: the `_none_or_positive_arg` ValueErrors (precision, pad_left, pad_right / exp_digits,
  min_digits), `precision must be greater than 0 if fractional=False`, `min_digits must be less than or equal to
  precision`, then C's: trim's converter (TypeError, `str(trim)` right-aligned in 100 characters), ``in non-unique mode
  `precision` must be supplied``, then x.
- Digits: a unique request whose cutoffs do not bind is Ryu's shortest digits (`FloatDigits.Shortest`, the fast path);
  every other request runs NumPy's Dragon4 loop over NumPy's BigInt arithmetic, ported IN PLACE with 64-bit blocks
  (allocation-free; the division normalized to bit 59 of the top block, NumPy's rule for 32-bit blocks). Two exact
  shortcuts NumPy's loop does not take: in unique mode the margins are dropped once they reach the scale, and where the
  margins no longer matter 19 digits come out of ONE Knuth single-word division. The same loop on
  `System.Numerics.BigInteger` stays as the test reference (`Dragon4.UseReferenceDigits`). Inf / nan are NumPy's
  PrintInfNan (`inf` / `-inf` / `+inf`, `nan` never signed, never padded).
- NumPy's buffer: 16384 characters (`RuntimeError: Float formatting result too large`), and NumPy's FormatScientific
  overrun reproduced (its zero padding does not count the buffer down: `format_float_scientific(1.5, precision=20000,
  unique=False)` is 16387 characters).
- Gates: the surface tier's formatter cases (its section dragon4: random bit patterns of every width under random option
  sets, x as a 0-d array of every dtype, Python ints past float64, exact digits that END inside the precision (only
  scientific trim `'-'` shows a kept zero: `'1e+22'`, not `'1.e+22'`) and powers of two under min_digits, the only
  values whose last digit the high margin alone decides after a forced continuation) and `Casting/Dragon4PortTests.cs`
  (the three digit generators held to each other over every float16 pattern and sampled float32 / float64 patterns,
  Knuth's division against BigInteger's).
