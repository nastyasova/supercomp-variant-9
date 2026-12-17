#include "part1_common.hpp"
#include "cpu_run.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>

using namespace std;

int main(int argc, char* argv[]) {
    cpu_run::ProgramTimes wall;
    try {
        const long long iterationLimit = cpu_run::options(argc, argv);
        if (argc < 3 || argc > 5)
            throw invalid_argument("Usage: part1_seq [--timings] [--max-iters K] M N [tolerance [solution.dat]]");
        int M = readIntervalCount(argv[1]);
        int N = readIntervalCount(argv[2]);
        double tolerance = argc >= 4 ? readTolerance(argv[3]) : 1e-8;
        RectangleMesh mesh(M, N);
        DifferenceSystem equations(mesh);
        buildSystem(mesh, equations);
        GridFunction solution(mesh);

        wall.solveStart = cpu_run::Clock::now();
        IterationResult result = solveConjugateGradient(mesh, equations, solution, tolerance, iterationLimit);
        wall.solveEnd = cpu_run::Clock::now();
        double seconds = chrono::duration<double>(wall.solveEnd - wall.solveStart).count();

        cout << setprecision(12);
        cout << "Mode: sequential\n";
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
        if (argc == 5) saveSolution(mesh, solution, argv[4]);
    } catch (const exception& error) {
        cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    wall.report();
    return 0;
}
