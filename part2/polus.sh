#!/usr/bin/env bash
# Run with "bash part2/polus.sh" from the extracted project on IBM Polus.
set -eo pipefail
if [[ ${1:-} == rank ]]; then
    shift
    # exec preserves this rank's CPU affinity for the solver.
    cpus=$(awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
    printf 'PLACEMENT host=%s rank=%s cpus=%s\n' "$(hostname)" "${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-unknown}}" "$cpus" >&2
    exec "$@"
fi

script=$(cd "$(dirname "$0")" && pwd)/polus.sh
project=$(dirname "$(dirname "$script")")

load_mpi() {
    if ! type module >/dev/null 2>&1 && [[ -r /etc/profile.d/modules.sh ]]; then
        source /etc/profile.d/modules.sh
    fi
    module load SpectrumMPI
}

run_case() {
    local m=$1 n=$2 repeat=$3
    local prefix="$run_dir/${mode}-${m}x${n}-p${slots}-$repeat"
    mpiexec -n "$slots" --bind-to core bash "$script" rank \
        "$binary" "$m" "$n" 1e-8 2> "$prefix.placement" |
        awk '/^(Grid|MPI processes|Iterations|Solver time \(s\)): /' > "$prefix.log"
}

if [[ ${1:-} == worker ]]; then
    run_dir=$2
    slots=$3
    : "${LSB_JOBID:?Start the worker through LSF}"
    load_mpi
    export OMP_NUM_THREADS=1
    mode=mpi
    binary="$run_dir/part2_mpi"
    if (( slots == 1 )); then
        mode=seq
        binary="$run_dir/part1_seq"
    fi
    for repeat in 1 2 3; do
        if (( slots <= 16 )); then run_case 400 600 "$repeat"; fi
        if (( slots != 2 )); then run_case 800 1200 "$repeat"; fi
    done
    touch "$run_dir/done-p$slots"
    exit 0
fi

cd "$project"
load_mpi
command -v bsub >/dev/null
run_dir=$(mktemp -d "$project/polus-$(date +%Y%m%d-%H%M%S)-XXXXXX")
echo "Results: $run_dir"
g++ -O2 -std=c++11 part1/part1_seq.cpp part1/part1_common.cpp -o "$run_dir/part1_seq"
mpicxx -O2 -std=c++11 part2/part2_mpi.cpp -o "$run_dir/part2_mpi"

# One allocation per process count keeps the three repeats on the same hosts.
for slots in 1 2 4 8 16 32; do
    placement='span[hosts=1] affinity[core(1)]'
    if (( slots == 32 )); then placement='span[ptile=16] affinity[core(1)]'; fi
    bsub -q short -W 00:25 -n "$slots" -R "$placement" -J "part2_p$slots" \
         -o "$run_dir/job-p$slots.%J.out" -e "$run_dir/job-p$slots.%J.err" \
         bash "$script" worker "$run_dir" "$slots" | tee -a "$run_dir/jobs.txt"
done
echo "After all six jobs finish: python3 part2/polus_table.py '$run_dir'"
