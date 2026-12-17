"""Submit the six final Polus configurations. Requires Python 3.4+ and SpectrumMPI."""
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
from statistics import median
import subprocess
import sys
import tempfile


HOST = "polus-c4-ib.bmc.hpc.cs.msu.ru"
GRID = ["12800", "19200"]
STEPS = "16"
MODES = ("seq", "omp", "mpi", "hybrid", "gpu1", "gpu2")
SAMPLES = ("1", "2", "3", "profile")
SOURCES = {
    "part1": "part1_seq.cpp part1_omp.cpp part1_common.cpp part1_common.hpp cpu_run.hpp",
    "part2": "part2_mpi.cpp",
    "part3": "part3_hybrid.cpp",
    "part4": "Makefile benchmark_gpu.py final_series.py part4_gpu.cu",
    "part4/include": "pcg_kernels.cuh mpi_block.hpp gpu_timings.hpp",
}


def build(run, here):
    # Accept both the repository layout and the flat WinSCP upload directory.
    for subdir, names in SOURCES.items():
        dest = run / subdir
        os.makedirs(str(dest), exist_ok=True)
        for name in names.split():
            path = here / name
            if not path.is_file():
                path = here.parent / subdir / name
            shutil.copyfile(str(path), str(dest / name))
    binaries = run / "bin"
    binaries.mkdir()
    env = dict(os.environ, OMPI_CC="gcc", OMPI_CXX="g++")
    commands = [
        ["make", "-C", "part4", "BUILD=../bin", "ARCH=sm_60", "one-gpu", "../bin/part1_seq"],
        ["g++", "-O2", "-std=c++11", "-fopenmp", "part1/part1_omp.cpp",
         "part1/part1_common.cpp", "-o", "bin/omp"],
        ["mpicxx", "-O2", "-std=c++11", "-DOMPI_SKIP_MPICXX=1", "part2/part2_mpi.cpp", "-o", "bin/mpi"],
        ["mpicxx", "-O2", "-std=c++11", "-DOMPI_SKIP_MPICXX=1", "-fopenmp",
         "part3/part3_hybrid.cpp", "-o", "bin/hybrid"],
    ]
    for command in commands:
        subprocess.check_call(command, cwd=str(run), env=env)


def submit():
    here = Path(__file__).resolve().parent
    run = Path(tempfile.mkdtemp(prefix="polus-final-", dir=str(here))).resolve()
    print("RESULTS " + str(run), flush=True)
    build(run, here)
    previous = None
    with (run / "jobs.txt").open("w") as jobs:
        for mode in MODES + ("summary",):
            slots = {"omp": 20, "mpi": 20, "hybrid": 20, "gpu2": 2}.get(mode, 1)
            opts = ["-q", "short", "-n", str(slots), "-J", "v9-" + mode, "-W", "00:25",
                    "-oo", str(run / (mode + ".%J.out")), "-eo", str(run / (mode + ".%J.err"))]
            if mode != "summary":
                opts += ["-m", HOST, "-R", "span[hosts=1]"]
            if mode.startswith("gpu"):
                opts += ["-gpu", "num={}:mode=exclusive_process".format(slots)]
            if previous:
                # Serialize our measurements while allowing independent modes to finish after a failure.
                opts += ["-w", "ended({})".format(previous)]
            cmd = ["python3", str(run / "part4" / "final_series.py")]
            cmd += ["collect", str(run)] if mode == "summary" else ["worker", str(run), mode]
            reply = subprocess.check_output(["bsub"] + opts + cmd, universal_newlines=True)
            print(mode, reply.strip(), flush=True)
            jobs.write(mode + " " + reply.strip() + "\n")
            jobs.flush()
            match = re.search(r"Job <(\d+)>", reply)
            if not match:
                raise RuntimeError("Cannot read job ID: " + reply)
            previous = match.group(1)


def cpu_rank(mode, cmd):
    # mpiexec binds one MPI process per core. OpenMP uses the hardware threads in that mask.
    allowed = sorted(os.sched_getaffinity(0))
    rank = os.getenv("OMPI_COMM_WORLD_RANK", "0")
    core_groups = {core_group(cpu) for cpu in allowed}
    with open("/sys/devices/system/cpu/online") as stream:
        online = stream.read().strip()
    print("CPU_BIND rank={} host={} cores={} node_online={} cpus={}".format(
        rank, socket.gethostname(), "/".join(sorted(core_groups)), online,
        ",".join(map(str, allowed))), flush=True)
    if mode in ("hybrid", "omp"):
        os.environ["OMP_PLACES"] = ",".join("{%d}" % c for c in allowed)
        os.environ["OMP_PROC_BIND"] = "close"
    os.execvp(cmd[0], cmd)


def core_group(cpu):
    with open("/sys/devices/system/cpu/cpu{}/topology/thread_siblings_list".format(cpu)) as stream:
        return stream.read().strip()


def worker(run, mode, binaries=None, profile_only=False):
    if not os.getenv("LSB_JOBID"):
        raise RuntimeError("Run the worker through LSF")
    os.environ["OMP_DYNAMIC"] = "false"
    os.environ["OMP_NUM_THREADS"] = {"omp": "160", "hybrid": "8"}.get(mode, "1")
    bins = binaries if binaries is not None else run / "bin"
    if mode.startswith("gpu"):
        ranks = mode[-1]
        command = ["mpiexec", "-n", ranks, "python3", str(run / "part4" / "benchmark_gpu.py"),
                   "--exec-rank", "alloc=" + os.getenv("CUDA_VISIBLE_DEVICES", ""),
                   str(bins / "part4_gpu-sm_60")]
    elif mode == "seq":
        command = [str(bins / "part1_seq")]
    else:
        command = ["mpiexec", "-n", "20", "--bind-to", "core"] if mode != "omp" else []
        command += ["python3", str(Path(__file__).resolve()), "cpu-rank", mode, str(bins / mode)]
    for sample in (("profile",) if profile_only else SAMPLES):
        args = ["--timings"] if sample == "profile" else []
        args += ["--max-iters", STEPS] + GRID + (["160"] if mode == "omp" else []) + ["1e-8"]
        log = run / ("{}-{}.log".format(mode, sample))
        output = log.with_suffix(".partial") if profile_only else log
        with output.open("w") as stream:
            subprocess.check_call(command + args, stdout=stream, stderr=subprocess.STDOUT)
        read_sample(output, mode, sample)
        if profile_only:
            os.replace(str(output), str(log))
        print("OK", log.name, flush=True)
    if not profile_only:
        (run / (mode + ".done")).touch()


def check_cpu_placement(path, lines, mode, topology):
    records = [dict(item.split("=", 1) for item in line.split()[1:])
               for line in lines if line.startswith("CPU_BIND ")]
    ranks = 1 if mode == "omp" else 20
    if (len(records) != ranks or {int(r["rank"]) for r in records} != set(range(ranks))
            or len({r["host"] for r in records}) != 1):
        raise ValueError("{}: expected {} ranks on one host".format(path, ranks))
    masks = [set(int(v) for v in r["cpus"].split(",")) for r in records]
    if len(set.union(*masks)) != sum(map(len, masks)):
        raise ValueError("{}: overlapping CPU masks".format(path))
    if all("cores" not in r for r in records):
        if topology is None or mode == "mpi":
            # Keep the original validation for previously completed series.
            threshold = {"omp": 160, "hybrid": 8, "mpi": 1}[mode]
            if any(len(mask) < threshold for mask in masks):
                raise ValueError("{}: physical topology needed for legacy CPU_BIND data".format(path))
            return
        if records[0]["host"] != topology["host"]:
            raise ValueError("{}: topology snapshot is from a different host".format(path))
        groups = [{topology["cores"][str(cpu)] for cpu in mask} for mask in masks]
    else:
        groups = [set(r.get("cores", "").split("/")) - {""} for r in records]
    per_rank = 20 if mode == "omp" else 1
    if any(len(g) != per_rank for g in groups) or len(set.union(*groups)) != 20:
        raise ValueError("{}: expected all 20 physical cores, {} per rank; see CPU_BIND".format(
            path, per_rank))


def read_sample(path, mode, sample, topology=None):
    with path.open(errors="replace") as stream:
        lines = stream.read().splitlines()
    fields = dict(line.split(": ", 1) for line in lines if ": " in line)
    expected = {"Grid": " x ".join(GRID), "Iterations": STEPS, "Requested iteration limit": STEPS,
                "Converged": "no", "Stop reason": "iteration limit"}
    if mode.startswith("gpu"):
        expected["MPI processes"] = mode[-1]
        pci = {line.split(" PCI=")[1] for line in lines if line.startswith("Rank ") and " PCI=" in line}
        if len(pci) != int(mode[-1]):
            raise ValueError("{}: unexpected GPU placement".format(path))
    if mode in ("mpi", "hybrid", "omp"):
        check_cpu_placement(path, lines, mode, topology)
    if mode in ("mpi", "hybrid"):
        expected["MPI processes"] = "20"
    if mode == "hybrid":
        expected["OpenMP threads per process"] = "8"
    if mode == "omp":
        expected["Actual threads"] = "160"
    for key, value in expected.items():
        if fields.get(key) != value:
            raise ValueError("{}: expected {}={}, got {}".format(path, key, value, fields.get(key)))
    values = [float(fields[k]) for k in ("Solver time (s)", "Program time (s)", "True residual norm")]
    if not all(math.isfinite(x) and x >= 0 for x in values) or min(values[:2]) <= 0:
        raise ValueError("{}: invalid time or residual".format(path))
    metrics = dict(line.split()[1:] for line in lines if line.startswith("PROFILE "))
    if sample != "profile" and metrics:
        raise ValueError("{}: unexpected profile in a plain run".format(path))
    if sample == "profile":
        required = ["root_setup", "root_solve", "root_finish", "MPI_PCG_total"]
        required += ["kernels_total", "H2D", "D2H", "D2D"] if mode.startswith("gpu") else ["loops_total"]
        if mode in ("omp", "hybrid"):
            required += ["assembly_loop", "stencil", "residual", "products", "functional",
                         "precondition", "step", "direction", "roundoff", "direction_copy",
                         "MPI_Sendrecv", "MPI_Allreduce"]
        if any(k not in metrics for k in required) or not all(
                math.isfinite(float(x)) and float(x) >= 0 for x in metrics.values()):
            raise ValueError("{}: incomplete profile".format(path))
    return values, metrics


def collect(run):
    rows, profiles = [], []
    topology = None
    topology_path = run / "cpu-topology.json"
    if topology_path.is_file():
        with topology_path.open() as stream:
            topology = json.load(stream)
    for mode in MODES:
        marker = run / (mode + ".done")
        if not marker.is_file():
            raise RuntimeError("{} did not finish; inspect {}.*.err and {}-*.log".format(
                mode, mode, mode))
        with marker.open() as stream:
            # Empty markers are from the original three-repeat series.
            plain = stream.read().split() or list(SAMPLES[:-1])
        if plain != [s for s in SAMPLES[:-1] if s in plain]:
            raise ValueError("{}: invalid plain sample list".format(marker))
        times = []
        for sample in plain + ["profile"]:
            values, metrics = read_sample(run / ("{}-{}.log".format(mode, sample)), mode, sample, topology)
            if sample == "profile":
                profiles.extend((mode, k, v) for k, v in sorted(metrics.items()))
            else:
                times.append(values)
        solver, program, residual = map(median, zip(*times))
        if mode == "seq":
            baseline = solver, program
        rows.append((mode, STEPS, solver, program, baseline[0] / solver, baseline[1] / program,
                     residual, len(times)))
    for filename, header, data in [
            ("summary.tsv", ["mode", "iterations", "solver_s", "program_s", "speedup_solver",
                             "speedup_program", "true_residual_norm", "plain_runs"], rows),
            ("profiles.tsv", ["mode", "metric", "seconds"], profiles)]:
        temporary = run / (filename + ".tmp")
        with temporary.open("w", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(header)
            writer.writerows(data)
        os.replace(str(temporary), str(run / filename))
    print("SUMMARY", run / "summary.tsv")


def finish_profiles(run, result):
    # Resolve the original logical masks using the topology on this same compute node.
    # Save the evidence so collect also works on the downloaded results.
    topology_path = result / "cpu-topology.json"
    if not topology_path.is_file():
        cores = {}
        with open("/sys/devices/system/cpu/online") as stream:
            online = stream.read().strip()
        for item in online.split(","):
            ends = item.split("-")
            for cpu in range(int(ends[0]), int(ends[-1]) + 1):
                cores[str(cpu)] = core_group(cpu)
        temporary = topology_path.with_suffix(".tmp")
        with temporary.open("w") as stream:
            json.dump({"host": socket.gethostname(), "cores": cores}, stream, sort_keys=True)
        os.replace(str(temporary), str(topology_path))
    with topology_path.open() as stream:
        topology = json.load(stream)
    if topology["host"] != socket.gethostname():
        raise ValueError("Resume on the same host as the topology snapshot")
    missing = {}
    for mode in MODES:
        marker = mode + ".done"
        if (result / marker).is_file():
            continue
        if (run / marker).is_file():
            for sample in SAMPLES:
                log = run / ("{}-{}.log".format(mode, sample))
                read_sample(log, mode, sample, topology)
                shutil.copyfile(str(log), str(result / log.name))
            (result / marker).touch()
        elif mode in ("omp", "hybrid"):
            plain = []
            for sample in SAMPLES[:-1]:
                log = run / ("{}-{}.log".format(mode, sample))
                if log.is_file():
                    read_sample(log, mode, sample, topology)
                    shutil.copyfile(str(log), str(result / log.name))
                    plain.append(sample)
            if not plain:
                raise ValueError("Missing original plain {} run in {}".format(mode, run))
            missing[mode] = plain
        else:
            raise RuntimeError("Missing completed {} measurements in {}".format(mode, run))
    for mode in ("omp", "hybrid"):
        if mode not in missing:
            continue
        log = result / (mode + "-profile.log")
        original = run / log.name
        if not log.is_file() and original.is_file():
            read_sample(original, mode, "profile", topology)
            shutil.copyfile(str(original), str(log))
        if not log.is_file():
            worker(result, mode, run / "bin", profile_only=True)
        read_sample(log, mode, "profile", topology)
        marker = result / (mode + ".done")
        temporary = marker.with_suffix(".tmp")
        with temporary.open("w") as stream:
            stream.write(" ".join(missing[mode]) + "\n")
        os.replace(str(temporary), str(marker))
    collect(result)


def recover(run):
    if not os.getenv("LSB_JOBID"):
        raise RuntimeError("Submit finish-profiles through LSF with 20 slots on one host")
    import fcntl  # Linux compute node only. Concurrent submissions share this results directory.
    result = run / "profile-results"
    try:
        result.mkdir()
    except FileExistsError:
        pass
    print("RESULTS", result, flush=True)
    with (result / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        finish_profiles(run, result)


def recorded_steps(run):
    with (run / "seq-1.log").open() as stream:
        for line in stream:
            if line.startswith("Requested iteration limit: "):
                return str(int(line.split(":", 1)[1]))
    raise ValueError("{}: missing iteration limit in seq-1.log".format(run))


if __name__ == "__main__":
    if sys.argv[1:] == ["submit"]:
        submit()
    elif sys.argv[1:2] == ["cpu-rank"]:
        cpu_rank(sys.argv[2], sys.argv[3:])
    elif sys.argv[1:2] == ["worker"] and len(sys.argv) == 4 and sys.argv[3] in MODES:
        worker(Path(sys.argv[2]), sys.argv[3])
    elif sys.argv[1:2] == ["collect"] and len(sys.argv) == 3:
        run = Path(sys.argv[2])
        STEPS = recorded_steps(run)
        collect(run)
    elif sys.argv[1:2] == ["finish-profiles"] and len(sys.argv) == 3:
        run = Path(sys.argv[2]).resolve()
        STEPS = recorded_steps(run)
        recover(run)
    else:
        sys.exit("Usage: python3 final_series.py submit | collect RESULTS_DIR | finish-profiles RESULTS_DIR")
