#!/usr/bin/env bash
# From repository root: MN_CUDA_WORKER=target/p-final/worker scripts/release/stage-p-benchmark.sh
# Linux, Bash 5+, GNU coreutils. No builds. Only the private scratch directory is removed.
set -euo pipefail
export LC_ALL=C MN_NANO_TELEMETRY=1
: "${MN_CUDA_WORKER:?set MN_CUDA_WORKER to the Stage P worker executable}"
train=target/release/mn-train
data=data/tiny_test.txt
fail() { echo "stage-p: $*" >&2; exit 1; }
(( $# == 0 )) || fail 'no arguments accepted'
for exe in "$train" "$MN_CUDA_WORKER"; do
    [[ -f $exe && -x $exe ]] || fail "missing executable: $exe"
done
export MN_CUDA_WORKER="$(realpath -- "$MN_CUDA_WORKER")"
[[ $(wc -c < "$data") == 36 ]] || fail 'expected the 36-byte smoke fixture'
sha256sum -- "$train" "$MN_CUDA_WORKER" "$data"

umask 077
scratch=$(mktemp -d)
job_pid= rss_pid= gpu_pid=
stop() {
    [[ -n $1 ]] || return 0
    kill "$1" 2>/dev/null || :
    wait "$1" 2>/dev/null || :
}
cleanup() {
    stop "$job_pid"
    stop "$rss_pid"
    stop "$gpu_pid"
    rm -rf -- "$scratch"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

# Device-wide samples, including unrelated activity; not allocation peaks.
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw,temperature.gpu \
        --format=csv,noheader,nounits -lms 50 > "$scratch/gpu" &
    gpu_pid=$!
fi

# Follow timeout -> mn-train -> worker. Keep separate per-process samples.
sample_rss() {
    local pid children key value rest role
    while kill -0 "$1" 2>/dev/null; do
        pid=$1
        for role in trainer worker; do
            children=$(cat "/proc/$pid/task/$pid/children") || break
            pid=${children%% *}
            [[ $pid =~ ^[0-9]+$ ]] || break
            while read -r key value rest; do
                if [[ $key == VmRSS: ]]; then
                    echo "$role $value"
                    break
                fi
            done < "/proc/$pid/status"
        done
        sleep 0.025
    done
}

# One untimed reference, then five fresh CLI runs including startup and checkpoint I/O.
for run in 0 1 2 3 4 5; do
    out=$scratch/$run.mn
    [[ ! -e $out && ! -L $out ]] || fail "refusing to overwrite $out"
    echo "run=$run (0=warmup)"
    start=${EPOCHREALTIME/./}
    timeout -k 2s 30s "$train" nano-train "$data" "$out" --backend cuda-full \
        --size smoke --steps 6 --accum 2 --clip 0.01 > "$scratch/$run.log" 2>&1 &
    job_pid=$!
    sample_rss "$job_pid" >> "$scratch/rss" 2>/dev/null &
    rss_pid=$!
    status=0
    wait "$job_pid" || status=$?
    end=${EPOCHREALTIME/./}
    job_pid=
    stop "$rss_pid"
    rss_pid=
    cat "$scratch/$run.log"
    (( status == 0 )) || fail "run $run exited $status"
    grep -q '^MNG4 updates=6 bytes=420 ' "$scratch/$run.log" || fail 'unexpected training telemetry'
    [[ -s $out ]] || fail 'empty checkpoint'
    if (( run > 0 )); then
        cmp "$scratch/0.mn" "$out" || fail "checkpoint mismatch on run $run"
        elapsed=$((end - start))
        (( elapsed > 0 )) || fail 'invalid wall clock interval'
        echo "$elapsed" >> "$scratch/times"
        awk -v us="$elapsed" 'BEGIN {printf "wall_ms=%.3f predicted_bytes/s=%.2f\n", us/1000, 420e6/us}'
    fi
done
stop "$gpu_pid"
gpu_pid=
printf '6 identical checkpoints; SHA-256: '
sha256sum < "$scratch/0.mn"
sort -n "$scratch/times" | awk 'NR==3 {printf "median_wall_ms=%.3f median_predicted_bytes/s=%.2f\n", $1/1000, 420e6/$1}'
echo 'Sampled maxima across all runs including warmup (not true peaks):'
awk '{if ($2 > peak[$1]) peak[$1]=$2} END {
    print "trainer_RSS_KiB=" (peak["trainer"] ? peak["trainer"] : "N/A"), "worker_RSS_KiB=" (peak["worker"] ? peak["worker"] : "N/A")
}' "$scratch/rss"
if [[ -s $scratch/gpu ]]; then
    awk -F ', *' 'NF==5 && $1 ~ /^[0-9]+$/ {
        n[$1]++
        for (i=2;i<=5;i++) if ($i ~ /^[0-9]+([.][0-9]+)?$/ && (!(($1,i) in p) || $i+0>p[$1,i])) p[$1,i]=$i+0
    } END {
        for (g in n) {
            printf "GPU=%s samples=%d device_memory_MiB utilization_pct power_W temperature_C:", g,n[g]
            for (i=2;i<=5;i++) printf " %s", ((g,i) in p ? p[g,i] : "N/A")
            print ""
        }
        if (!NR) print "GPU samples: N/A"
    }' "$scratch/gpu"
else
    echo 'GPU samples: N/A'
fi
