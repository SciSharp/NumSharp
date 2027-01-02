# Karpathy's learning algorithms, running on NumSharp
**[microgpt.py and microgpt.cs, side by side](https://scisharp.github.io/NumSharp/docs/microgpt.html)**: every row of the page pairs Karpathy's lines with the C# lines that translate them. `tools/gen_microgpt_side_by_side.py` writes the page and the root README's picture of it from both files.

Latest testing: [two explicit parity levels](PARITY.md)—short runs of the hash-pinned original definitions through pythonnet, followed by strict NumPy byte checks at every update (40 live cases plus 38 managed regressions on each of .NET 8/10, 2026-09-09). microGPT is held to its original's own run: **[microgpt.cs](microgpt.cs) prints what `python microgpt.py` prints, byte for byte.**

Gist implementation filenames follow `GitHubHandle.GistName.cs`, such as `karpathy.BatchedLstm.cs`. microGPT keeps its original's name, `microgpt.cs`: it is a program of its own (`dotnet run microgpt.cs`), not a type of the example library. Historical verification paths can be resolved through [the filename rename map](../filename-renames.json); the rename did not change implementation bytes.

Four new functional ports join the existing NES and Stable Diffusion walk numerical examples. These are executable algorithms with forward passes, derivatives, optimizer state and bounded demonstrations—not interfaces that call Python for their computation. Python/NumPy is the independent test oracle.

## Run

From the repository root, using the .NET 10 SDK:

```powershell
dotnet run --file examples/gist/karpathy/run.cs -c Release --no-cache -- all
dotnet run --file examples/gist/karpathy/run.cs -c Release --no-cache -- rnn
dotnet run --file examples/gist/karpathy/run.cs -c Release --no-cache -- pong
dotnet run --file examples/gist/karpathy/run.cs -c Release --no-cache -- lstm

cd examples/gist/karpathy
dotnet run microgpt.cs -c Release     # python microgpt.py, in C#
```

microGPT is a program of its own, like Karpathy's: run it from this folder, where `input.txt` (his dataset) is. Without that file it downloads it, as his script does. It trains for his 1,000 steps and samples his 20 names in about 8 s on one core; his Python takes 126 s.

`--no-cache` is intentional: .NET 10's file-based up-to-date check reused a stale referenced example assembly after a library-only edit on this host. The verification runs force a rebuild. `nes` and `walk` run the two existing ports. [run.cs](run.cs) is a file-based C# application calling the same compiled classes the tests exercise. The shared example library targets .NET 8 and .NET 10. It references local NumSharp 0.70.0 source and the optional OpenBLAS package, enabled with one thread; no claim of an installed released NuGet package is made. Missing native assets can be staged with the downloader documented in the [parent README](../README.md). No new ML framework, checkpoint, Atari ROM or downloaded dataset is needed.

## What is implemented

| Example | Working numerical implementation | What its demonstration means |
|---|---|---|
| [karpathy.MinimalCharacterRnn.cs](karpathy.MinimalCharacterRnn.cs) | One-hot recurrent forward pass, softmax loss, full backpropagation through time, five clipped parameter gradients, persistent Adagrad, hidden-state resets, smoothed loss and categorical sampling | Learns a stated local character corpus in 40 updates. Original hidden size 100 and sequence length 25 are also exercised in tests; the small demo uses hidden size 16. |
| [karpathy.PongPolicyGradient.cs](karpathy.PongPolicyGradient.cs) | Original 210×160 RGB preprocessing and frame differencing, H=200/D=6400 policy network, action probabilities, point-reset reward discounting, standardized returns, policy gradients, accumulation and RMSProp ascent | Two explicit synthetic episodes produce a real parameter update. This is not an Atari environment or evidence of learning to win Pong. The original ten-episode accumulation interval is separately tested. |
| [karpathy.BatchedLstm.cs](karpathy.BatchedLstm.cs) | Packed IFOG gates, batched recurrent forward pass, every intermediate, complete backward pass and initial/final cell/hidden gradient carries | Original sequential-versus-batched assertions and all 414-coordinate finite-difference checks are executable tests. Source dimensions are time=5, batch=3, input=10, hidden=4. |
| [microgpt.cs](microgpt.cs) | Karpathy's microgpt.py statement for statement: his `Value` autograd with each node holding an NDArray (a vector or a matrix), token/position embeddings, causal multi-head attention over a key/value cache, RMSNorm/ReLU residual blocks, Adam with bias correction and linear decay, temperature sampling; plus CPython's `random` (`seed`/`shuffle`/`gauss`/`choices`) over NumSharp's MT19937 | Trains on his 32,033 names ([input.txt](input.txt), makemore's names.txt) for his 1,000 steps and prints his 1,000 loss lines and his 20 names, byte for byte ([microgpt-output.txt](microgpt-output.txt)). |
| [karpathy.NaturalEvolutionStrategies.cs](../karpathy.NaturalEvolutionStrategies.cs) | Original seeded quadratic optimizer and all 300 updates | Existing port, with all 301 states/rewards and 15 printed source checkpoints tested. |
| [karpathy.StableDiffusionWalk.cs](../karpathy.StableDiffusionWalk.cs) | Latent Slerp, classifier-free guidance and image-array conversion | Existing numerical-only port; not a diffusion model or image generator. |

The RNN demo reduces its per-batch loss from approximately **54.9297 to 0.699443** on its tiny repeated corpus. This demonstrates actual learning, not generalization. The [retained transcript](demo-output.txt) includes the sampled characters and every other demo output. [The archived verification report](../../../docs/stale-docs/KARPATHY_VERIFICATION.md) records executed tests and evidence.

## Fidelity and deliberate adaptations

- Scalars are extracted with `ndarray.item<T>()`. Neural arithmetic is float64; Pong frames are uint8. These examples do not claim arbitrary-dtype model training.
- RNN, Pong and LSTM are NumPy originals. Live tests compare complete states/gradients/updates against independently expressed NumPy references, starting with the same exported buffers. Source Python 2 syntax and removed dtype aliases are adapted explicitly.
- **microGPT is originally scalar Python, not NumPy, and the port keeps its shape.** Every statement of microgpt.py has its C# statement in the same order, with his names and his comments. The one change is that a `Value` holds an NDArray, so `linear` is one matrix-vector product and his list comprehensions over heads, keys and values are vector operations. It reads his data and draws his random numbers, so it prints his output byte for byte. Its parameters are not bit-identical to his: NumSharp sums a vector at once where his graph adds one product at a time, which leaves the trained parameters within 6.1e-15 of his (1.4e-11 relative), too little to change a printed digit or name. [PARITY.md](PARITY.md#microgpt-karpathys-output-byte-for-byte) has the measurements.
- microGPT's C# needs what Python has built in. The `Value` class follows the script, because C# declares types after top-level statements, and lists his members in his order. Everything only C# has comes last: the vector helpers in a second `partial class Value`, then CPython's `random` (seed, shuffle, gauss, choices). CPython seeds the Mersenne Twister with init_by_array, which NumSharp's `MT19937._legacy_seeding(uint[])` is. The comments are his, plus a few lines a reader needs; the file carries `nodoc-check` because it leaves out XML docs on purpose.
- The RNN vocabulary is sorted explicitly instead of relying on the source's nondeterministic set order. Its unspecified `input.txt` becomes a supplied corpus; its infinite loop becomes a caller-selected number of updates.
- Pong preprocessing intentionally retains the source's mutation of selected red-channel pixels. Copy a frame first if it must remain unchanged. Undefined zero-variance advantage normalization is rejected, not allowed to contaminate weights with NaNs.
- LSTM's code initializes a **positive +3 forget bias** despite an inconsistent source comment. The port follows the executable code. Empty sequences are rejected explicitly. Forward caches own independent weight/state snapshots rather than borrowing mutable input arrays.
- Models, caches, gradient containers and optimizer buffers have explicit ownership/disposal. Arrays exposed by a model/container are borrowed from that owner unless documented otherwise; standalone returned arrays belong to the caller.

## Tests and reproducibility

```powershell
dotnet test test/NumSharp.Tests/NumSharp.Tests.csproj -c Release -f net10.0 --filter 'FullyQualifiedName~.Karpathy'
$env:PYTHONNET_PYDLL='C:\Users\ELI\.claude\python\python312.dll'
dotnet test test/NumSharp.Tests.Interop/NumSharp.Tests.Interop.csproj -c Release -f net10.0 --filter 'FullyQualifiedName~.Karpathy'
```

Replace `net10.0` with `net8.0` for the second library target. Python/NumPy is needed only by live tests, not by the C# demos. The explicit DLL path above is the verified host's interpreter, not a portable installation requirement.

`KarpathyMicroGptTests` (net10.0 only, like `dotnet run file.cs`) compiles microgpt.cs as the .NET 10 SDK does, runs it beside a copy of `input.txt` and compares its whole stdout with [microgpt-output.txt](microgpt-output.txt), Karpathy's run recorded once. To record it again, run the pinned original (`test/NumSharp.Tests.Interop/Fixtures/Karpathy/karpathy.microgpt.py`) in this folder. On Windows, `print` writes each `\n` as `\r\n`, so undo that before comparing: the file holds the text as printed.

Every actual runner demo has a complete stdout regression assertion, including its sampled strings. Those golden outputs do not substitute for the independent numerical, gradient, training and live-parity checks. The coverage maps preserve this distinction:

- [RNN](coverage-rnn.json), [Pong](coverage-pong.json), [LSTM](coverage-lstm.json), [microGPT](coverage-microgpt.json), [all demo outputs](coverage-demo.json).
- [Source pins and acquisition record](sources.json), [archived verification report](../../../docs/stale-docs/KARPATHY_VERIFICATION.md), [machine-readable results](verification.json), [reusable verifier](verify.ps1).

## Source provenance and reuse

[input.txt](input.txt) is microgpt.py's dataset under the name the script gives it: makemore's `names.txt` at commit `988aa59` (https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt; 32,033 names, sha256 `0a30b555…`). karpathy/makemore is MIT-licensed (Copyright (c) 2022 Andrej Karpathy). [sources.json](sources.json) records it with the recorded output.

The author catalogue returned 13 public Gists in the observed page. These four are an editorial selection of substantial standalone learning code, not an updated popularity ranking. Original usage-research results remain unchanged.

Sources were retrieved using the repository's Claude curl/curl-research workflow, saved with HTTP receipts and SHA256 hashes. RNN and microGPT's large metadata endpoints returned HTTP 502; their complete source files were successfully retrieved at the **immutable raw-file URLs already supplied by the author catalogue**. Their raw-file revision is not mislabeled a verified Gist HEAD. Pong/LSTM metadata also supplies a verified Gist history revision. See `sources.json` for exact paths and failed receipts.

RNN's header says “BSD License” without specifying a variant or supplying full text. The other three pinned files declare no explicit license. Attribution is not a license grant. The RNN, Pong and LSTM C# files independently express the numerical algorithms; they do not copy the original docstrings, prose or full source. microgpt.cs is different by design: it is a statement-for-statement translation that keeps microgpt.py's comments and the opening lines of its docstring, so its header names the original's gist ([sources.json](sources.json) pins the raw-file revision and hash), and microgpt.py, like the files above, declares no license. Keep the provenance and observed license limitations with redistribution.
