"""Build table 2 from the completed Polus jobs. Uses Python 3.6+."""
import argparse
import math
import re
import sys
from pathlib import Path
from statistics import median


def check_placement(path, processes):
    reports = re.findall(r"PLACEMENT host=(\S+) rank=(\S+) cpus=([\d,-]+)", path.read_text())
    ranks = set()
    used = set()
    for host, rank, mask in reports:
        if rank in ranks:
            raise ValueError(f"{path.name}: duplicate rank {rank}")
        ranks.add(rank)
        for part in mask.split(","):
            bounds = [int(n) for n in part.split("-")]
            for cpu in range(bounds[0], bounds[-1] + 1):
                if (host, cpu) in used:
                    raise ValueError(f"{path.name}: CPU {cpu} on {host} used by multiple ranks")
                used.add((host, cpu))
    if ranks != {str(i) for i in range(processes)}:
        raise ValueError(f"{path.name}: expected placement for {processes} ranks, found {ranks}")
    return sorted(reports)


def timings(directory, mode, m, n, processes):
    times, iterations, layouts = [], [], []
    for repeat in (1, 2, 3):
        prefix = directory / f"{mode}-{m}x{n}-p{processes}-{repeat}"
        log = dict(line.split(": ", 1) for line in prefix.with_suffix(".log").read_text().splitlines()
                   if ": " in line)
        if log["Grid"] != f"{m} x {n}":
            raise ValueError(f"{prefix.name}: wrong grid")
        if mode == "mpi" and int(log["MPI processes"]) != processes:
            raise ValueError(f"{prefix.name}: wrong process count")
        seconds = float(log["Solver time (s)"])
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"{prefix.name}: invalid solver time")
        times.append(seconds)
        iterations.append(int(log["Iterations"]))
        layouts.append(check_placement(prefix.with_suffix(".placement"), processes))
    if layouts[1:] != layouts[:-1]:
        print(f"Check CPU placement across repeats for {prefix.name}", file=sys.stderr)
    counts = str(iterations[0]) if len(set(iterations)) == 1 else "/".join(map(str, iterations))
    return median(times), counts


def build(directory):
    pending = [p for p in (1, 2, 4, 8, 16, 32) if not (directory / f"done-p{p}").is_file()]
    if pending:
        raise ValueError(f"Unfinished jobs for {pending}. Check bjobs and job-p*.err.")
    rows, baselines = [], []
    for m, n, processes in [(400, 600, (2, 4, 8, 16)), (800, 1200, (4, 8, 16, 32))]:
        baseline, _ = timings(directory, "seq", m, n, 1)
        baselines.append(f"- {m}×{n} — {baseline:.6f} с.")
        for p in processes:
            elapsed, iterations = timings(directory, "mpi", m, n, p)
            rows.append(f"| {p} | {m}×{n} | {iterations} | {elapsed:.6f} | {baseline/elapsed:.3f} |")
    lines = ["# Таблица 2. Расчёты MPI на IBM Polus", "",
             "Время — медиана трёх запусков решателя. Ускорение равно Tпосл / TMPI.", "",
             "| Процессы MPI | Сетка | Итерации | Время, с | Ускорение |",
             "|---:|---:|---:|---:|---:|"] + rows
    lines += ["", "Последовательное время на Polus", ""] + baselines
    report = directory / "table2.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        build(args.directory)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, str(error) + "\n")
