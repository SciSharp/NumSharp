#!/usr/bin/env bash
# Run inside a dedicated fftab.slice service as in benchmark/worker1/fftab_w1.sh.
# The quiet check precedes every host change. Host setup and restoration stay outside Python.
set -eu -o pipefail
LAB=${NUMSHARP_WORKER1_LAB:-/root/bench/fftab}
TOOLS="$LAB/new/benchmark/worker2"
PREP="$LAB/host_prep_w1.py"
TURBO=/sys/devices/system/cpu/intel_pstate/no_turbo
HERE="$(cd "$(dirname "$0")" && pwd)"
ENV_PY=${GRAPH_PYTHON:-python3}
RUN="$(realpath -m "$1")"
shift
mkdir -p "$RUN"
# The monitor excludes the same fftab- unit prefix used by the FFT campaign.
if ! grep -q '/fftab.slice/fftab-' /proc/self/cgroup; then
    echo "Launch with systemd-run --slice=fftab.slice --unit=fftab-graph-... as in README.md" >&2
    exit 2
fi
exec 9>/run/numsharp-graph.lock
flock -n 9 || { echo "A graph measurement is already running" >&2; exit 2; }
test ! -e /root/bench-host-state.json || { echo "Host already prepared for another run" >&2; exit 2; }
# The monitor allows guest 802 on housekeeping CPUs only. The quiet gate also checks the bench
# cores and their siblings for any load, including a guest whose affinity has changed.
taskset -c 0,1,10,11 python3 "$TOOLS/bench_quiet.py" --bench 2-9 --bench-ct 802 --horizon 870 \
    | tee "$RUN/quiet-$(date +%s).log"
original=$(cat "$TURBO")
stamp=$(date +%s)
unit="fftab-graph-monitor-$stamp"
monitor="$RUN/monitor-$stamp.jsonl"
prepared=0
cleanup() {
    local rc=$?
    trap - EXIT
    set +e
    if [ "$prepared" = 1 ]; then
        # Restore turbo before writing the original scaling_max_freq. Otherwise intel_pstate
        # clamps it to the base clock even after turning turbo back on.
        echo "$original" > "$TURBO" || rc=1
        python3 "$PREP" restore || rc=1
        systemctl stop "$unit" 2>/dev/null || :
        test "$(cat "$TURBO")" = "$original" && test ! -e /root/bench-host-state.json || rc=1
    fi
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' INT TERM HUP
python3 "$PREP" prepare --mhz 3000 --cpus 2-9
prepared=1
echo 1 > "$TURBO"
test "$(cat "$TURBO")" = 1
systemd-run --unit "$unit" --property AllowedCPUs=0,10 python3 "$TOOLS/bench_monitor.py" \
    --out "$monitor" --run "fftab-graph-$stamp" --bench 2-9 --housekeeping 0,1,10,11 --bench-ct 0
sleep 5
# Keep the coordinator on housekeeping CPUs. Each worker pins itself before either runtime starts.
taskset -c 0,1,10,11 timeout -k 8 555 "$ENV_PY" "$HERE/paired_graph.py" \
    --lab "$LAB" --monitor "$monitor" --output "$RUN" "$@"
