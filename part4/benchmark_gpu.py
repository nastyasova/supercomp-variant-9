"""Compare one and two GPUs on Polus (Python 3.4+)."""
import argparse
import math
import os
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys
import tempfile


def exec_rank(job_mask, solver_command):
    # Spectrum MPI supplies the local rank before the solver loads MPI or CUDA.
    rank = os.getenv("OMPI_COMM_WORLD_LOCAL_RANK", os.getenv("OMPI_COMM_WORLD_RANK", ""))
    inherited = os.getenv("CUDA_VISIBLE_DEVICES")
    mask = job_mask if inherited is None else inherited
    devices = mask.split(",")
    allocation = job_mask.split(",")
    if set(devices) == set(allocation):
        devices = allocation
    if rank.isdigit() and int(rank) < len(devices) and all(
            d.isdigit() or d.startswith("GPU-") for d in devices):
        mask = devices[int(rank)]
    # A singleton mask can already be private to rank 1. Keep empty masks empty.
    if inherited is not None or job_mask:
        os.environ["CUDA_VISIBLE_DEVICES"] = mask
    print("BIND rank={} job_mask={} rank_mask={} solver_mask={}".format(
        rank or "<unset>", job_mask or "<empty/unset>",
        "<unset>" if inherited is None else repr(inherited),
        repr(os.getenv("CUDA_VISIBLE_DEVICES"))), flush=True)
    os.execvp(solver_command[0], solver_command)


def launch(directory, options, ranks, label, arguments):
    log = directory / (label + ".log")
    command = ["mpiexec", "-n", str(ranks), options.solver] + arguments
    if options.lsf_host:
        print("SUBMIT {} host={} gpu={}".format(label, options.lsf_host, ranks), flush=True)
        # Expand the allocation mask on the compute node. Each rank narrows its
        # inherited view independently, before exec of the CUDA executable.
        payload = (
            "exec > {log} 2>&1\n"
            "mpiexec -n {ranks} python3 {script} --exec-rank \"alloc=${{CUDA_VISIBLE_DEVICES-}}\" {solver}\n"
            "status=$?\n"
            "if [ \"$status\" -ne 0 ]; then nvidia-smi; fi\n"
            "exit \"$status\"\n"
        ).format(log=shlex.quote(str(log)), ranks=ranks, script=shlex.quote(os.path.abspath(__file__)),
                 solver=" ".join(shlex.quote(arg) for arg in command[3:]))
        report = log.with_suffix(".lsf")
        submission = [
            "bsub", "-K", "-q", "short", "-m", options.lsf_host, "-n", str(ranks),
            "-R", "span[hosts=1]", "-gpu", "num={}:mode=exclusive_process".format(ranks),
            "-W", "00:15", "-oo", str(report)]
        with subprocess.Popen(submission, stdin=subprocess.PIPE, universal_newlines=True) as job:
            job.communicate(payload)
            code = job.returncode
        if not log.is_file():
            raise RuntimeError("{}: bsub exited with {}, missing {} (LSF report: {})".format(
                label, code, log, report))
    else:
        with log.open("w") as stream:
            code = subprocess.call(command, stdout=stream, stderr=subprocess.STDOUT)
    with log.open(errors="replace") as stream:
        output = stream.read()
    if code:
        raise RuntimeError("{} exited with {}\n{}".format(log, code, output))
    return output.splitlines()


def run_grid(directory, options, m, n):
    times = {1: [], 2: []}
    for run in range(1, 5):
        profile = run == 4
        for ranks in ((1, 2) if run % 2 else (2, 1)):
            label = "{}x{}-gpu{}-{}".format(m, n, ranks, "profile" if profile else run)
            args = ["--timings"] if profile else []
            lines = launch(directory, options, ranks, label, args + [str(m), str(n), "1e-8"])
            fields = dict(line.split(": ", 1) for line in lines if ": " in line)
            if (fields.get("Converged") != "yes" or fields.get("Grid") != "{} x {}".format(m, n)
                    or fields.get("MPI processes") != str(ranks)):
                raise ValueError("{}: unexpected solver result".format(label))
            if profile:
                counters = dict(line.split()[1:] for line in lines if line.startswith("PROFILE "))
                names = ["kernels_total", "copies_total", "H2D", "D2H", "D2D",
                         "MPI_PCG_total", "MPI_Sendrecv", "MPI_Allreduce"]
                print("PROFILE {}x{} gpu={} {}".format(m, n, ranks, " ".join(
                    "{}={}".format(name, counters[name]) for name in names)))
            else:
                sample = [float(fields[key]) for key in ("Solver time (s)", "Program time (s)")]
                if not all(math.isfinite(value) and value > 0 for value in sample):
                    raise ValueError("{}: invalid time".format(label))
                times[ranks].append(sample)
                print("RUN {} iterations={} residual={} solver_s={} program_s={}".format(
                    label, fields["Iterations"], fields["True residual norm"], *sample))
    one, two = ([median(column) for column in zip(*times[ranks])] for ranks in (1, 2))
    print("SUMMARY {}x{} solver_1gpu_s={:.6f} solver_2gpu_s={:.6f} speedup_solver={:.3f} "
          "program_1gpu_s={:.6f} program_2gpu_s={:.6f} speedup_program={:.3f}".format(
              m, n, one[0], two[0], one[0] / two[0], one[1], two[1], one[1] / two[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", default="../.build/part4/part4_gpu-sm_60")
    parser.add_argument("--reference", default="seq-80-80.dat")
    parser.add_argument("--lsf-host", metavar="HOST",
                        help="submit each mpiexec as a separate LSF job on this host")
    parser.add_argument("--grid", nargs=2, type=int, action="append", metavar=("M", "N"))
    parser.add_argument("--check-only", action="store_true", help="stop after the one- and two-rank checks")
    args = parser.parse_args()
    directory = Path(tempfile.mkdtemp(prefix="gpu-bench-{}-".format(os.getenv("LSB_JOBID", "local")),
                                      dir=".")).resolve()
    print("LOGS {}".format(directory), flush=True)
    for ranks, name in ((1, "one"), (2, "two")):
        lines = launch(directory, args, ranks, "check-{}".format(ranks),
                       ["--check", args.reference])
        marker = "PASS {}-GPU PCG 80x80".format(name)
        if marker not in lines:
            raise ValueError("Missing {} in check-{}.log".format(marker, ranks))
        for line in lines:
            if line.startswith(("BIND ", "Rank ")):
                print(line)
        print(marker)
    if args.check_only:
        return
    for m, n in args.grid or [(400, 600), (800, 1200)]:
        run_grid(directory, args, m, n)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--exec-rank"]:
        # Prefix keeps an unset job mask a non-empty argument for older mpiexec.
        exec_rank(sys.argv[2].split("=", 1)[1], sys.argv[3:])
    else:
        main()
