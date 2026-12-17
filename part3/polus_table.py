"""Build table 3 from a completed Polus run (Python 3.4+)."""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median


def check_placement(prefix, processes, threads):
    used = set()
    hosts = Counter()
    for rank in range(processes):
        with open("{}-rank{}.json".format(prefix, rank), encoding="utf-8") as stream:
            record = json.load(stream)
        host = record["host"]
        cores = {(host, core) for core in record["cores"]}
        if record["rank"] != rank or len(cores) != threads or used.intersection(cores):
            raise ValueError("{}: invalid core placement for rank {}".format(prefix.name, rank))
        used.update(cores)
        hosts[host] += 1
    expected = [2, 2] if processes * threads == 32 else [processes]
    if sorted(hosts.values()) != expected:
        raise ValueError("{}: unexpected ranks per node {}".format(prefix.name, dict(hosts)))
    return used


def measure(directory, mode, m, n, p, t):
    job = "{}-p{}-t{}".format(mode, p, t)
    if not (directory / ("done-" + job)).is_file():
        raise ValueError("Incomplete {} job. Inspect its .err files in {}.".format(job, directory))
    times, counts = [], []
    first_placement = None
    for repeat in (1, 2, 3):
        prefix = directory / "{}-{}x{}-p{}-t{}-{}".format(mode, m, n, p, t, repeat)
        with prefix.with_suffix(".log").open(encoding="utf-8") as stream:
            fields = dict(line.rstrip().split(": ", 1) for line in stream if ": " in line)
        if fields["Grid"] != "{} x {}".format(m, n) or fields["Converged"] != "yes":
            raise ValueError("{}: wrong grid or solver failed".format(prefix.name))
        if mode == "seq":
            if fields["Mode"] != "sequential":
                raise ValueError("{}: expected a sequential baseline".format(prefix.name))
        elif int(fields["MPI processes"]) != p or int(fields["OpenMP threads per process"]) != t:
            raise ValueError("{}: incorrect process count or OpenMP team".format(prefix.name))
        seconds = float(fields["Solver time (s)"])
        iterations = int(fields["Iterations"])
        if not math.isfinite(seconds) or seconds <= 0 or iterations <= 0:
            raise ValueError("{}: invalid time or iteration count".format(prefix.name))
        placement = check_placement(prefix, p, t)
        if first_placement is None:
            first_placement = placement
        elif placement != first_placement:
            print("{}: core placement changed across repeats".format(prefix.name), file=sys.stderr)
        times.append(seconds)
        counts.append(iterations)
    return median(times), counts


def build(directory):
    rows = ["# Таблица 3. Гибридная программа на IBM Polus", "",
            "| Процессы MPI | Нити на процесс | Сетка | Итерации | Время решения, с | Ускорение |",
            "|---:|---:|---:|---:|---:|---:|"]
    baselines = []
    for m, n, p in ((400, 600, 2), (800, 1200, 4)):
        baseline, seq_counts = measure(directory, "seq", m, n, 1, 1)
        baselines.append("- {}×{} — {:.6f} с.".format(m, n, baseline))
        for t in (1, 2, 4, 8):
            elapsed, counts = measure(directory, "hybrid", m, n, p, t)
            if set(counts) != set(seq_counts):
                print("{}x{} P={} T={}: iterations {}, sequential {}".format(
                    m, n, p, t, counts, seq_counts), file=sys.stderr)
            iterations = str(counts[0]) if len(set(counts)) == 1 else "/".join(map(str, counts))
            rows.append("| {} | {} | {}×{} | {} | {:.6f} | {:.3f} |".format(
                p, t, m, n, iterations, elapsed, baseline / elapsed))
    rows.extend(["", "Время решения — медиана трёх запусков. Ускорение рассчитано по последовательной медиане на той же сетке.", ""])
    rows.extend(baselines)
    output = directory / "table3.md"
    with output.open("w", encoding="utf-8") as stream:
        stream.write("\n".join(rows) + "\n")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true", help="check the 400x600 pilot job only")
    args = parser.parse_args()
    try:
        if args.check:
            seconds, counts = measure(args.directory, "hybrid", 400, 600, 2, 2)
            print("PASS 400x600 P=2 T=2 iterations={} median={:.6f} s".format(counts, seconds))
        else:
            build(args.directory)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, str(error) + "\n")
