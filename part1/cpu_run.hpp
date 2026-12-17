#pragma once

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>

namespace cpu_run {

using Clock = std::chrono::steady_clock;
using Tick = Clock::time_point;

enum Metric {
    Assembly, Stencil, Residual, Products, Functional, Precondition, Step, Direction,
    Roundoff, DirectionCopy, Halo, Allreduce, LoopsTotal, MpiTotal, Count
};

struct Profile {
    bool enabled = false;
    double seconds[Count] = {};
    void totals() {
        seconds[LoopsTotal] = 0.0;
        for (int i = Assembly; i <= Roundoff; ++i) seconds[LoopsTotal] += seconds[i];
        seconds[MpiTotal] = seconds[Halo] + seconds[Allreduce];
    }
    Tick start() const { return enabled ? Clock::now() : Tick(); }
    void add(Metric m, Tick t) {
        if (enabled) seconds[m] += std::chrono::duration<double>(Clock::now() - t).count();
    }
};

inline Profile& profile() {
    static Profile instance;
    return instance;
}

inline void printMetrics(const double* seconds) {
    const char* names[] = {"assembly_loop", "stencil", "residual", "products", "functional",
                           "precondition", "step", "direction", "roundoff", "direction_copy",
                           "MPI_Sendrecv", "MPI_Allreduce", "loops_total", "MPI_PCG_total"};
    static_assert(sizeof(names) / sizeof(*names) == Count, "Missing CPU timing label");
    for (int i = 0; i < Count; ++i)
        std::cout << "PROFILE " << names[i] << ' ' << seconds[i] << '\n';
}

inline long long options(int& argc, char**& argv) {
    profile().enabled = argc > 1 && std::string(argv[1]) == "--timings";
    if (profile().enabled) { --argc; ++argv; }
    if (argc < 2 || std::string(argv[1]) != "--max-iters") return 0;
    const std::string value = argc > 2 ? argv[2] : "";
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("--max-iters requires a positive integer");
    const long long limit = std::stoll(value);
    if (limit == 0) throw std::invalid_argument("--max-iters requires a positive integer");
    argc -= 2;
    argv += 2;
    return limit;
}

inline void printLimit(long long limit, bool converged, long long iterations) {
    if (!limit) return;
    const char* reason = converged ? "converged" :
                         (iterations == limit ? "iteration limit" : "inner node limit");
    std::cout << "Requested iteration limit: " << limit << "\nStop reason: " << reason << '\n';
}

struct ProgramTimes {
    Tick begin = Clock::now(), solveStart, solveEnd;
    void report() const {
        const Tick end = Clock::now();
        using Seconds = std::chrono::duration<double>;
        if (profile().enabled)
            std::cout << "PROFILE root_setup " << Seconds(solveStart - begin).count()
                      << "\nPROFILE root_solve " << Seconds(solveEnd - solveStart).count()
                      << "\nPROFILE root_finish " << Seconds(end - solveEnd).count() << '\n';
        std::cout << "Program time (s): " << Seconds(end - begin).count() << '\n';
    }
};

} // namespace cpu_run
