#include "part1_common.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>

using namespace std;

int main(int argc, char* argv[]) {
    if (argc < 3 || argc > 5) {
        cerr << "Invalid arguments\n";
        return 1;
    }

    try {
        int M = readIntervalCount(argv[1]);
        int N = readIntervalCount(argv[2]);
        double tolerance = argc >= 4 ? readTolerance(argv[3]) : 1e-8;
        RectangleMesh mesh(M, N);
        DifferenceSystem equations(mesh);
        buildSystem(mesh, equations);
        GridFunction solution(mesh);

        chrono::steady_clock::time_point started = chrono::steady_clock::now();
        IterationResult result = solveConjugateGradient(mesh, equations, solution, tolerance);
        chrono::steady_clock::time_point finished = chrono::steady_clock::now();
        double seconds = chrono::duration<double>(finished - started).count();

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

        if (!result.converged) return 2;
        if (argc == 5) saveSolution(mesh, solution, argv[4]);
    } catch (const exception& error) {
        cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
