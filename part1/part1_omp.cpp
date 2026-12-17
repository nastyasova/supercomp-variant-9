#include "part1_common.hpp"
#include "cpu_run.hpp"

#include <iomanip>
#include <iostream>
#include <omp.h>

using namespace std;

int main(int argc, char* argv[]) {
    cpu_run::ProgramTimes wall;
    try {
        const long long iterationLimit = cpu_run::options(argc, argv);
        if (argc < 4 || argc > 6)
            throw invalid_argument("Usage: part1_omp [--timings] [--max-iters K] M N threads [tolerance [solution.dat]]");
        int M = readIntervalCount(argv[1]);
        int N = readIntervalCount(argv[2]);
        int requestedThreads = readThreadCount(argv[3]);
        double tolerance = argc >= 5 ? readTolerance(argv[4]) : 1e-8;
        omp_set_dynamic(0);
        omp_set_num_threads(requestedThreads);
        int actualThreads = 1;
        #pragma omp parallel
        {
            #pragma omp single
            actualThreads = omp_get_num_threads();
        }

        RectangleMesh mesh(M, N);
        DifferenceSystem equations(mesh);
        buildSystem(mesh, equations);
        GridFunction solution(mesh);
        wall.solveStart = cpu_run::Clock::now();
        IterationResult result = solveConjugateGradient(mesh, equations, solution, tolerance, iterationLimit);
        wall.solveEnd = cpu_run::Clock::now();
        double seconds = chrono::duration<double>(wall.solveEnd - wall.solveStart).count();

        cout << setprecision(12);
        cout << "Mode: OpenMP\n";
        cout << "Actual threads: " << actualThreads << '\n';
        cout << "Grid: " << M << " x " << N << '\n';
        cout << "Tolerance: " << tolerance << '\n';
        cout << "Converged: " << (result.converged ? "yes" : "no") << '\n';
        cout << "Iterations: " << result.iterations << '\n';
        cout << "Restarts: " << result.restarts << '\n';
        cout << "Last change norm: " << result.lastChange << '\n';
        cout << "True residual norm: " << result.residualNorm << '\n';
        cout << "Solver time (s): " << seconds << '\n';

        if (cpu_run::profile().enabled) {
            cpu_run::profile().totals();
            cpu_run::printMetrics(cpu_run::profile().seconds);
        }
        cpu_run::printLimit(iterationLimit, result.converged, result.iterations);
        if (!result.converged && !(iterationLimit && result.iterations == iterationLimit)) return 2;
        if (argc == 6) saveSolution(mesh, solution, argv[5]);
    } catch (const exception& error) {
        cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    wall.report();
    return 0;
}
