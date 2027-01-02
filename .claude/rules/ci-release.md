---
paths:
  - ".github/**"
  - "Directory.Build.props"
  - "**/*.csproj"
  - "src/NumSharp.Core/Assembly/Properties.cs"
  - "src/NumSharp.Interop.OpenBLAS/AssemblyInfo.cs"
  - "docs/releases/**"
---

# CI, packaging and strong naming

## Workflows

- `.github/workflows/build-and-release.yml`: tests on three OSes (Windows, Ubuntu, macOS), builds the NuGet packages on a
  tag push, creates the GitHub Release and publishes to nuget.org. The `FuzzMatrix` gate runs here (it replays the
  committed corpora; no Python). The `interop-test` job builds and tests the interop packages, the unreleased ones
  included (`interop-packages.md`), with its "Package consumer:" steps last (`openblas.md`).
  `oracle-cpu-profiles` replays the oracle at every x64 CPU level (`oracle.md`). A run takes about 35 minutes.
- A macOS job that ends as "cancelled" after 15 minutes in the queue ("not acquired by Runner of type hosted") met
  GitHub's shortage of macOS runners and ran nothing: `gh run rerun <id> --failed` once the run is over. So no new job
  takes a macOS runner for a few minutes of work; add a step to `test` or `interop-test`.
- A release is a `v*` tag on master (`git tag -a v<version> -m "NumSharp <version>" <master commit>`, then push the
  tag). The tests, `validate-release` (the tag is on master), `build-nuget` and `create-release` (the GitHub Release with
  the install header, the notes file and every package with its checksum) run unattended; the run then PAUSES at
  `publish-nuget` with "Waiting for review" and GitHub notifies the reviewer. Nothing reaches nuget.org until the
  reviewer opens the run, clicks "Review deployments", ticks `nuget` and approves.
- `publish-nuget` runs in the `nuget` environment (Settings > Environments > nuget): the one required reviewer is Nucs,
  self-review is allowed (the owner approves the owner's own tag), admins cannot bypass the review, and only `v*` tags
  may deploy to it. A pending review fails after 30 days; "Re-run failed jobs" asks for the review again and reuses
  `build-nuget`'s artifact.
- `publish-nuget` publishes through nuget.org Trusted Publishing, so no API key is stored: `NuGet/login@v1` trades the
  job's GitHub OIDC token (`id-token: write`) for a one-hour key under the policy registered on nuget.org (Account >
  Trusted Publishing: package owner SciSharp, repository SciSharp/NumSharp, workflow file `build-and-release.yml`,
  environment `nuget`), so only a job running in the gated environment can get a key. Its `user` is the `NUGET_USER`
  repository secret: the nuget.org profile name of the account that OWNS the policy (`elibelash`; not an email, not the
  SciSharp organization). A wrong name fails the login with "Token exchange failed (HTTP 401) ... No matching trust
  policy owned by user" and pushes nothing (0.80.0's first attempt): fix the secret and re-run the failed job. The job
  pushes EVERY package even when nuget.org refuses one, then fails naming each refusal. The policy's scope decides
  whether a NEW id may be pushed, so before tagging a release that adds a package id (an unreleased bridge made
  packable), check that the policy is active, its scope is "Push new packages and package versions" and its glob
  (`*NumSharp*`) matches the id.
- The packages embed NO README: the "No embedded package README" guard in `Directory.Build.props` fails `dotnet pack` if
  a project sets `PackageReadmeFile`, because an embedded readme would lock each version's nuget.org README tab. After a
  release publishes, the owner pastes the GitHub release markdown into every package version's README by hand
  (nuget.org → Manage → Readme); the step is in the `changelog` skill.
- `.github/workflows/fuzz-soak.yml`: the nightly soak sweeps one fixed seed (a deterministic canary whose corpus
  `source_sha256` should repeat night to night) plus nine fresh random seeds through `test/oracle/fuzz_random.py`
  (200K cases each), replays them, and uploads any failing corpus; copy a shrunk repro into `Fuzz/corpus/regressions/` to
  pin it on every CI run. It also runs the `collections-stress` job (the authored stress budgets) and the
  `random-api-lp64` / `random-api-soak` jobs.
- `.github/workflows/benchmark.yml`: a post-release benchmark (triggered by a published GitHub Release or a manual
  dispatch; a separate workflow so that a slow or failed benchmark never gates a release). It runs the whole
  `benchmark/run_benchmark.py` comparison (the op/dtype/N matrix, the NDIter benchmark and cards, the layout / operand /
  cast / fusion subsystems, and the isolated Managed and OpenBLAS/LAPACK backend profiles), publishes the snapshot
  (report, subsystem sheets, cards) to the orphan `data` branch (`tools/dashboard_data/publish.py`), and triggers a docs
  redeploy, the site reading it through the `refs/data` submodule. Nothing is committed to master. On shared runners
  absolute times are not comparable run to run; each NPY/NS ratio is measured on one runner. The NDIter harness reports a
  section that crashes on every retry (its known intermittent AccessViolation) as NA.
- `.github/workflows/example-pythonnet.yml`: the pythonnet example pipeline (`interop-packages.md`).

## Strong naming (identity, not authenticity)

- Every assembly in the repo is strong-named with `Open.snk` at the repo root, configured once in `Directory.Build.props`
  (`SignAssembly` defaults to true; a project opts out with `<SignAssembly>false</SignAssembly>`). Public key token:
  `cc7b13ffcd2ddd51`.
- The key is Microsoft's PUBLISHED open-source key, byte-identical to `dotnet/arcade`'s
  `src/Microsoft.DotNet.Arcade.Sdk/tools/snk/Open.snk`: the identity of `netstandard`, `System.Memory` and
  `System.Buffers`, and the key TensorFlow.NET signs with (a NumSharp-owned key would break the cross-repo
  `InternalsVisibleTo("TensorFlowNET.UnitTest")`). Its private half is public by design, so this is assembly IDENTITY
  (version binding, telling this `NumSharp` from another), not a security property; `InternalsVisibleTo` is not an access
  control. Authenticity would be Authenticode plus NuGet author signing, which needs a code-signing certificate and does
  not exist here.
- Every `InternalsVisibleTo` must carry `PublicKey=` (a keyless one is `CS1726`, a hard error). The friend declarations
  live in `src/NumSharp.Core/Assembly/Properties.cs` and `src/NumSharp.Interop.OpenBLAS/AssemblyInfo.cs`, with the key
  literal written once per assembly in the `NumSharpFriendKey` / `BlasFriendKey` consts.
- `dotnet run` scripts outside the repo root need the signing properties to see internals (the root CLAUDE.md's script
  template).
- The identity is asserted at run time, not trusted to the build: `test/NumSharp.Tests/Assembly/StrongNameTests.cs`
  checks the token, the full public key, that friend access resolves, and that no friend declaration is keyless.
