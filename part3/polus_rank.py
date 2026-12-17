"""Use one allowed hardware thread per physical core in this Polus rank."""
import json
import os
import socket
import sys


def main(prefix, threads, argv):
    rank = next((os.environ[key] for key in ("OMPI_COMM_WORLD_RANK", "PMIX_RANK", "PMI_RANK")
                 if key in os.environ), None)
    if rank is None:
        raise ValueError("MPI launcher did not supply the rank")
    rank = int(rank)
    allowed = sorted(os.sched_getaffinity(0))
    cores = {}
    for cpu in allowed:
        topology = "/sys/devices/system/cpu/cpu{}/topology/thread_siblings_list".format(cpu)
        with open(topology, encoding="ascii") as stream:
            siblings = stream.read().strip()
        cores.setdefault(siblings, cpu)
    if len(cores) != threads:
        raise ValueError("rank {} on {} expected {} cores, got {} for CPUs {}".format(
            rank, socket.gethostname(), threads, len(cores), allowed))
    selected = list(sorted(cores.values()))
    os.sched_setaffinity(0, selected)
    os.environ["OMP_PLACES"] = ",".join("{%d}" % cpu for cpu in selected)
    os.environ["OMP_PROC_BIND"] = "close"
    record = dict(host=socket.gethostname(), rank=rank, allowed_cpus=allowed,
                  cores=sorted(cores), selected_cpus=selected)
    with open("{}-rank{}.json".format(prefix, rank), "w", encoding="utf-8") as stream:
        json.dump(record, stream)
    os.execv(argv[0], argv)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
