"""Compare a sequential or MPI run (.dat and .log) with a saved run of part1_seq."""

import argparse
import math
from itertools import zip_longest
from pathlib import Path


def read_log(prefix):
    with prefix.with_suffix(".log").open(encoding="utf-8-sig") as stream:
        return dict(line.strip().split(": ", 1) for line in stream if ": " in line)


def nodes(prefix):
    with prefix.with_suffix(".dat").open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip() and not line.startswith("#"):
                yield tuple(map(float, line.split()))


def check_sequential_run(reference, run):
    if reference["Mode"] != "sequential" or run["Mode"] != "sequential" or run["Converged"] != "yes":
        raise ValueError("Expected converged sequential runs")
    tolerance = float(reference["Tolerance"])
    if float(run["Tolerance"]) != tolerance or run["Restarts"] != reference["Restarts"]:
        raise ValueError("Different tolerance or restart count")
    if not 0 <= float(run["Last change norm"]) < tolerance:
        raise ValueError("The reference stopping criterion was not met")
    residual = float(run["True residual norm"])
    if not math.isfinite(residual) or residual < 0:
        raise ValueError("Invalid true residual norm")


def compare(reference, result, processes=None, threads=None):
    seq, run = read_log(reference), read_log(result)
    if processes is None:
        if threads is not None:
            raise ValueError("An OpenMP team check requires an MPI process count")
        check_sequential_run(seq, run)
    elif int(run["MPI processes"]) != processes:
        raise ValueError("Wrong MPI process count")
    if threads is not None:
        if int(run["OpenMP threads per process"]) != threads:
            raise ValueError("Wrong OpenMP team size")
        if run["Converged"] != "yes":
            raise ValueError("The hybrid solver did not converge")
    for key in ("Grid", "Iterations"):
        if run[key] != seq[key]:
            raise ValueError("{}: got {}, expected {}".format(key, run[key], seq[key]))
    if seq["Converged"] != "yes":
        raise ValueError("The reference solver did not converge")

    m, n = map(int, seq["Grid"].split(" x "))
    count, largest, sum_squared = 0, 0.0, 0.0
    for index, (a, b) in enumerate(zip_longest(nodes(reference), nodes(result))):
        if a is None or b is None or len(a) != 3 or len(b) != 3:
            raise ValueError("Missing or malformed node {}".format(index))
        if not all(map(math.isfinite, a + b)):
            raise ValueError("Non-finite node {}".format(index))
        if any(abs(x - y) > 2e-15 for x, y in zip(a[:2], b[:2])):
            raise ValueError("Wrong coordinates at node {}".format(index))
        i, j = divmod(index, n + 1)
        diff = abs(b[2] - a[2])
        if i in (0, m) or j in (0, n):
            if diff > 2e-15:
                raise ValueError("Boundary mismatch at ({}, {})".format(i, j))
        else:
            largest = max(largest, diff)
            sum_squared += diff * diff
        count += 1
    norm = math.sqrt((2.2 / m) * (1.2 / n) * sum_squared)
    if count != (m + 1) * (n + 1) or largest > 1e-12 or norm > 1e-12:
        raise ValueError("Solution mismatch: nodes={}, max={}, norm={}".format(count, largest, norm))
    mode = "sequential" if processes is None else "P={}".format(processes)
    if threads is not None:
        mode += " T={}".format(threads)
    print("PASS {}x{} {} iterations={} delta_inf={:.6e} delta_E={:.6e}".format(
        m, n, mode, run["Iterations"], largest, norm))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("processes", nargs="?", type=int, help="omit for a sequential rerun")
    parser.add_argument("--threads", type=int, help="expected OpenMP team size for a hybrid run")
    args = parser.parse_args()
    compare(args.reference, args.result, args.processes, args.threads)
