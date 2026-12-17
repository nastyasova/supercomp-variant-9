#!/usr/bin/env bash
# Submit table 3 from the Polus login node. Each job runs its three repeats.
set -eo pipefail
script=$(cd "$(dirname "$0")" && pwd)/polus.sh
project=$(dirname "$(dirname "$script")")

load_mpi() {
    if ! type module >/dev/null 2>&1 && [[ -r /etc/profile.d/modules.sh ]]; then
        source /etc/profile.d/modules.sh
    fi
    module load SpectrumMPI
}

if [[ ${1:-} == worker ]]; then
    run=$2
    mode=$3
    p=$4
    t=$5
    : "${LSB_JOBID:?Run the worker through LSF}"
    load_mpi
    export OMP_NUM_THREADS=$t OMP_DYNAMIC=false
    if [[ $mode == seq ]]; then
        grids=(400 800)
        binary="$run/part1_seq"
    else
        if (( p == 2 )); then grids=(400); else grids=(800); fi
        binary="$run/part3_hybrid"
    fi
    for m in "${grids[@]}"; do
        n=$((m*3/2))
        for repeat in 1 2 3; do
            prefix="$run/$mode-${m}x${n}-p$p-t$t-$repeat"
            mpiexec -n "$p" python3 "$project/part3/polus_rank.py" \
                "$prefix" "$t" "$binary" "$m" "$n" 1e-8 > "$prefix.log" 2> "$prefix.err"
        done
    done
    touch "$run/done-$mode-p$p-t$t"
    exit 0
fi

case ${1:-} in
    ""|check) ;;
    *) echo "Usage: bash part3/polus.sh [check]" >&2; exit 2 ;;
esac
cd "$project"
load_mpi
command -v bsub >/dev/null
command -v python3 >/dev/null
run=$(mktemp -d "$project/polus-table3-XXXXXXXX")
echo "Results: $run"
g++ -O2 -std=c++11 part1/part1_seq.cpp part1/part1_common.cpp -o "$run/part1_seq"
mpicxx -O2 -std=c++11 -fopenmp part3/part3_hybrid.cpp -o "$run/part3_hybrid"

if [[ ${1:-} == check ]]; then
    # -K waits for this single LSF job before reading its measurements.
    bsub -K -q short -W 00:15 -n 2 -R 'span[hosts=1] affinity[core(2)]' \
        -J table3-check -o "$run/check.%J.out" -e "$run/check.%J.err" \
        bash "$script" worker "$run" hybrid 2 2 || {
            for err in "$run"/check.*.err "$run"/hybrid-*.err; do
                if [[ -s $err ]]; then tail -n 20 "$err" >&2; fi
            done
            exit 1
        }
    python3 "$project/part3/polus_table.py" "$run" --check
    exit 0
fi

dependencies=()
submit() {
    local mode=$1 p=$2 t=$3 span='span[hosts=1]' reply id
    if (( p*t == 32 )); then span='span[ptile=2]'; fi
    reply=$(bsub -q short -W 00:25 -n "$p" -R "$span affinity[core($t)]" \
        -J "table3-$mode-p$p-t$t" -o "$run/$mode-p$p-t$t.%J.out" -e "$run/$mode-p$p-t$t.%J.err" \
        bash "$script" worker "$run" "$mode" "$p" "$t")
    echo "$reply" | tee -a "$run/jobs.txt"
    id=$(sed -n 's/.*Job <\([0-9][0-9]*\)>.*/\1/p' <<< "$reply")
    [[ -n $id ]] || { echo "Cannot read job ID from bsub" >&2; return 1; }
    dependencies+=("ended($id)")
}
submit seq 1 1
for p in 2 4; do
    for t in 1 2 4 8; do submit hybrid "$p" "$t"; done
done
condition=$(printf ' && %s' "${dependencies[@]}")
bsub -q short -W 00:05 -n 1 -w "${condition:4}" -J table3-report \
    -o "$run/report.%J.out" -e "$run/report.%J.err" \
    python3 "$project/part3/polus_table.py" "$run" | tee -a "$run/jobs.txt"
echo "After the jobs finish: $run/table3.md"
