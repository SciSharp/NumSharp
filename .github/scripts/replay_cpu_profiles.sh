#!/usr/bin/env bash
# replay_cpu_profiles.sh FRAMEWORK... - replays the oracle under every CPU profile that this machine can reach (CpuProfileReplayTests;
# .claude/rules/oracle.md, "CPU profiles"), the given frameworks side by side. Run it from the repository's root, after building
# test/NumSharp.Tests.Oracle in Release for each framework.
#
# Two jobs of build-and-release.yml use it: oracle-cpu-profiles for the x64 profiles, test (macos-latest) for Arm64 without SIMD. The
# NUMSHARP_CPU_PROFILE_* variables say how many children run at once in each framework (_PARALLEL), how long one may take
# (_TIMEOUT_MINUTES) and whether this machine's own profile gets a child too (_HOST=1).
#
# Every line of the log starts with its framework. The detailed logger prints what each child did and, from CoveredProfiles_AreListed,
# which profiles were covered. The exit code is 1 when a replay failed, and also when there was none.
set -o pipefail
logs=${RUNNER_TEMP:-${TMPDIR:-/tmp}}

# replay FRAMEWORK - one framework's replays, which start their children themselves. Runs in the background beside the other framework's.
# Parameter: the target framework, such as net10.0. Returns 1 when a child failed or when no profile was replayed, else 0. Its plain log
# stays in $logs/replay-FRAMEWORK.log.
replay() {
  dotnet test test/NumSharp.Tests.Oracle/NumSharp.Tests.Oracle.csproj \
    --configuration Release --no-build --framework "$1" \
    --filter "TestCategory=CpuProfileReplay" --logger "trx" --logger "console;verbosity=detailed" 2>&1 \
    | tee "$logs/replay-$1.log" | awk -v framework="$1" '{ print framework ": " $0; fflush() }' || return 1
  # dotnet test also succeeds when it finds no test to run, so ask for the one that only a replay prints.
  grep -q "Passed CoveredProfiles_AreListed" "$logs/replay-$1.log" || { echo "::error::$1: no CPU profile was replayed"; return 1; }
}

[ $# -gt 0 ] || { echo "::error::replay_cpu_profiles.sh needs a framework, such as net10.0"; exit 1; }
pids=()
for framework in "$@"; do replay "$framework" & pids+=($!); done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit $status
