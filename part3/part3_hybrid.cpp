#include <mpi.h>
#include "../part1/cpu_run.hpp"
#include <omp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;

namespace hybrid {

struct RectangleMesh {
    int M, N;
    double xLeft = -1.1;
    double xRight = 1.1;
    double yBottom = -0.1;
    double yTop = 1.1;
    double hx, hy, epsilon;

    RectangleMesh(int intervalsX, int intervalsY): M(intervalsX), N(intervalsY) {
        hx = (xRight - xLeft) / M;
        hy = (yTop - yBottom) / N;
        const double h = max(hx, hy);
        epsilon = h * h;
    }

    double x(int i) const { return xLeft + i * hx; }
    double y(int j) const { return yBottom + j * hy; }
    long long nodeCount() const { return (M + 1LL) * (N + 1LL); }
    long long innerNodeCount() const { return (M - 1LL) * (N - 1LL); }
};

double boundaryValue(double x, double y) {
    return sin(x + y);
}

static double semicircleIntegral(double x) {
    x = max(-1.0, min(1.0, x));
    return 0.5 * (x * sqrt(max(0.0, 1.0 - x * x)) + asin(x));
}

double intersectionArea(double xLeft, double xRight, double yBottom, double yTop) {
    double left = max(xLeft, -1.0);
    double right = min(xRight, 1.0);
    double bottom = max(yBottom, 0.0);
    double top = min(yTop, 1.0);

    if (left >= right || bottom >= top) return 0.0;

    double nearestX = 0.0;
    if (left > 0.0) nearestX = left;
    else if (right < 0.0) nearestX = right;
    if (nearestX * nearestX + bottom * bottom >= 1.0) return 0.0;

    double farthestX = max(abs(left), abs(right));
    double rectangleArea = (right - left) * (top - bottom);
    if (farthestX * farthestX + top * top <= 1.0) return rectangleArea;

    const double atBottom = sqrt(max(0.0, 1.0 - bottom * bottom));
    const double atTop = sqrt(max(0.0, 1.0 - top * top));
    array<double, 6> cuts = {left, right, -atBottom, atBottom, -atTop, atTop};
    sort(cuts.begin(), cuts.end());

    double area = 0.0;
    for (size_t k = 1; k < cuts.size(); ++k) {
        double a = max(left, cuts[k - 1]);
        double b = min(right, cuts[k]);
        if (a >= b) continue;

        double middle = 0.5 * (a + b);
        double arcHeight = sqrt(max(0.0, 1.0 - middle * middle));

        if (arcHeight <= bottom) continue;
        else if (arcHeight >= top) area += (top - bottom) * (b - a);
        else area += semicircleIntegral(b) - semicircleIntegral(a) - bottom * (b - a);
    }

    return max(0.0, min(rectangleArea, area));
}

double cellFraction(const RectangleMesh& mesh, int i, int j) {
    double left = mesh.x(i) - 0.5 * mesh.hx;
    double right = mesh.x(i) + 0.5 * mesh.hx;
    double bottom = mesh.y(j) - 0.5 * mesh.hy;
    double top = mesh.y(j) + 0.5 * mesh.hy;

    double farthestX = max(abs(left), abs(right));
    if (bottom >= 0.0 && farthestX * farthestX + top * top <= 1.0) return 1.0;

    double area = intersectionArea(left, right, bottom, top);
    return max(0.0, min(1.0, area / (mesh.hx * mesh.hy)));
}

struct BlockLayout {
    int x, y;
};

struct AxisRange {
    int begin, end;  
    int firstOwnedNode() const { return begin == 0 ? 1 : begin; }
    int ownedCount() const { return end - firstOwnedNode(); }
};

AxisRange splitAxis(int intervals, int parts, int coordinate) {
    const int base = intervals / parts;
    const int extra = intervals % parts;
    const int begin = coordinate * base + min(coordinate, extra);
    return {begin, begin + base + (coordinate < extra)};
}

BlockLayout selectBlockLayout(int M, int N, int processes) {
    BlockLayout best = {0, 0};
    long long bestCost = numeric_limits<long long>::max();
    auto consider = [&](int px, int py) {
        if (px >= M || py >= N) return; 
        const long long minX = 1LL + M / px, maxX = minX + (M % px != 0);
        const long long minY = 1LL + N / py, maxY = minY + (N % py != 0);
        if (maxX > 2 * minY || maxY > 2 * minX) return;
        const long long cost = (px - 1LL) * (N - 1) + (py - 1LL) * (M - 1);
        if (cost < bestCost || (cost == bestCost && px < best.x)) {
            best = {px, py};
            bestCost = cost;
        }
    };
    for (int d = 1; d <= processes / d; ++d) {
        if (processes % d != 0) continue;
        consider(d, processes / d);
        if (d != processes / d) consider(processes / d, d);
    }
    if (!best.x)
        throw invalid_argument("No valid block layout");
    return best;
}

class LocalGridFunction;

class MeshBlock {
public:
    MeshBlock(const RectangleMesh& mesh, MPI_Comm parent);
    ~MeshBlock();
    MeshBlock(const MeshBlock&) = delete;
    MeshBlock& operator=(const MeshBlock&) = delete;

    const RectangleMesh mesh;
    BlockLayout grid;
    AxisRange x, y;
    MPI_Comm communicator;
    int rank, processCount;
    void rangesForRank(int processRank, AxisRange& xRange, AxisRange& yRange) const;
    void exchangeBorders(LocalGridFunction& field) const;

private:
    MPI_Datatype column;
    int left, right, bottom, top;
};

class LocalGridFunction {
public:
    explicit LocalGridFunction(const MeshBlock& block)
        : rowLength(size_t(block.y.ownedCount()) + 2),
          values((size_t(block.x.ownedCount()) + 2) * rowLength, 0.0) {}
    double& operator()(int i, int j) { return values[i * rowLength + j]; }
    double operator()(int i, int j) const { return values[i * rowLength + j]; }

private:
    size_t rowLength;
    vector<double> values;
};

struct LocalDifferenceSystem {
    explicit LocalDifferenceSystem(const MeshBlock& block);
    double xWeight, yWeight;
    LocalGridFunction diagonal, inverseDiagonal, rightHandSide;
};

MeshBlock::MeshBlock(const RectangleMesh& mesh, MPI_Comm parent) : mesh(mesh) {
    MPI_Comm_size(parent, &processCount);
    grid = selectBlockLayout(mesh.M, mesh.N, processCount);
    int dims[] = {grid.x, grid.y};
    int periods[] = {0, 0};
    MPI_Cart_create(parent, 2, dims, periods, 1, &communicator);
    MPI_Comm_rank(communicator, &rank);
    rangesForRank(rank, x, y);
    MPI_Cart_shift(communicator, 0, 1, &left, &right);
    MPI_Cart_shift(communicator, 1, 1, &bottom, &top);
    const MPI_Aint rowBytes = (MPI_Aint(y.ownedCount()) + 2) * sizeof(double);
    MPI_Type_create_hvector(x.ownedCount(), 1, rowBytes, MPI_DOUBLE, &column);
    MPI_Type_commit(&column);
}

MeshBlock::~MeshBlock() {
    MPI_Type_free(&column);
    MPI_Comm_free(&communicator);
}

void MeshBlock::rangesForRank(int processRank, AxisRange& xRange, AxisRange& yRange) const {
    int coords[2];
    MPI_Cart_coords(communicator, processRank, 2, coords);
    xRange = splitAxis(mesh.M, grid.x, coords[0]);
    yRange = splitAxis(mesh.N, grid.y, coords[1]);
}

void MeshBlock::exchangeBorders(LocalGridFunction& field) const {
    const int nx = x.ownedCount(), ny = y.ownedCount();
    if (left == MPI_PROC_NULL) for (int j = 1; j <= ny; ++j) field(0, j) = 0.0;
    if (right == MPI_PROC_NULL) for (int j = 1; j <= ny; ++j) field(nx + 1, j) = 0.0;
    if (bottom == MPI_PROC_NULL) for (int i = 1; i <= nx; ++i) field(i, 0) = 0.0;
    if (top == MPI_PROC_NULL) for (int i = 1; i <= nx; ++i) field(i, ny + 1) = 0.0;

    const auto startedHalo = cpu_run::profile().start();
    MPI_Sendrecv(&field(1, 1), ny, MPI_DOUBLE, left, 0, &field(nx + 1, 1), ny, MPI_DOUBLE, right, 0, communicator, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&field(nx, 1), ny, MPI_DOUBLE, right, 1, &field(0, 1), ny, MPI_DOUBLE, left, 1, communicator, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&field(1, 1), 1, column, bottom, 2, &field(1, ny + 1), 1, column, top, 2, communicator, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&field(1, ny), 1, column, top, 3, &field(1, 0), 1, column, bottom, 3, communicator, MPI_STATUS_IGNORE);
    cpu_run::profile().add(cpu_run::Halo, startedHalo);
}

LocalDifferenceSystem::LocalDifferenceSystem(const MeshBlock& block): diagonal(block), inverseDiagonal(block), rightHandSide(block) {
    const RectangleMesh& mesh = block.mesh;
    xWeight = 1.0 / (mesh.hx * mesh.hx);
    yWeight = 1.0 / (mesh.hy * mesh.hy);
    const double inverseEpsilonSquared = 1.0 / (mesh.epsilon * mesh.epsilon);
    const auto startedAssembly = cpu_run::profile().start();
    #pragma omp parallel for schedule(static)
    for (int i = 1; i <= block.x.ownedCount(); ++i) {
        const int globalI = block.x.firstOwnedNode() + (i - 1);
        const double x = mesh.x(globalI);
        for (int j = 1; j <= block.y.ownedCount(); ++j) {
            const int globalJ = block.y.firstOwnedNode() + (j - 1);
            const double y = mesh.y(globalJ);
            const double fraction = cellFraction(mesh, globalI, globalJ);
            const double potential = (1.0 - fraction) * inverseEpsilonSquared;
            diagonal(i, j) = 2.0 * xWeight + 2.0 * yWeight + potential;
            inverseDiagonal(i, j) = 1.0 / diagonal(i, j);
            double value = fraction + potential * boundaryValue(x, y);
            if (globalI == 1) value += xWeight * boundaryValue(mesh.xLeft, y);
            if (globalI == mesh.M - 1) value += xWeight * boundaryValue(mesh.xRight, y);
            if (globalJ == 1) value += yWeight * boundaryValue(x, mesh.yBottom);
            if (globalJ == mesh.N - 1) value += yWeight * boundaryValue(x, mesh.yTop);
            rightHandSide(i, j) = value;
        }
    }
    cpu_run::profile().add(cpu_run::Assembly, startedAssembly);
}

// The halo has already been exchanged by the thread that initialized MPI.
inline double stencilValue(const LocalDifferenceSystem& system, const LocalGridFunction& field, int i, int j) {
    double value = system.diagonal(i, j) * field(i, j);
    value -= system.xWeight * field(i - 1, j);
    value -= system.xWeight * field(i + 1, j);
    value -= system.yWeight * field(i, j - 1);
    value -= system.yWeight * field(i, j + 1);
    return value;
}

struct ResidualStats {
    double rho, normSquared, functional;
    bool finite() const { return isfinite(rho) && isfinite(normSquared) && isfinite(functional); }
};

ResidualStats reduceResidual(const MeshBlock& block, double rz, double rr, double brDotSolution) {
    double sums[] = {rz, rr, brDotSolution};
    const auto startedReduce = cpu_run::profile().start();
    MPI_Allreduce(MPI_IN_PLACE, sums, 3, MPI_DOUBLE, MPI_SUM, block.communicator);
    cpu_run::profile().add(cpu_run::Allreduce, startedReduce);
    const double weight = block.mesh.hx * block.mesh.hy;
    return {weight * sums[0], weight * sums[1], -0.5 * weight * sums[2]};
}

// Start PCG (or restart from the last accepted field) using the true residual.
ResidualStats resetDirection(const MeshBlock& block, const LocalDifferenceSystem& system,
                             LocalGridFunction& solution, LocalGridFunction& residual, LocalGridFunction& direction) {
    block.exchangeBorders(solution);
    double rz = 0.0, rr = 0.0, brDotSolution = 0.0;
    const auto startedResidual = cpu_run::profile().start();
    #pragma omp parallel for schedule(static) reduction(+:rz,rr,brDotSolution)
    for (int i = 1; i <= block.x.ownedCount(); ++i) {
        for (int j = 1; j <= block.y.ownedCount(); ++j) {
            const double b = system.rightHandSide(i, j);
            const double r = b - stencilValue(system, solution, i, j);
            const double z = r * system.inverseDiagonal(i, j);
            residual(i, j) = r;
            direction(i, j) = z;
            rz += r * z;
            rr += r * r;
            brDotSolution += (b + r) * solution(i, j);
        }
    }
    cpu_run::profile().add(cpu_run::Residual, startedResidual);
    const ResidualStats stats = reduceResidual(block, rz, rr, brDotSolution);
    if (!stats.finite()) throw runtime_error("Non-finite residual or functional");
    return stats;
}

bool residualAtRoundoff(const MeshBlock& block, const LocalDifferenceSystem& equations, const LocalGridFunction& solution, const LocalGridFunction& residual) {
    const double factor = 32.0 * numeric_limits<double>::epsilon();
    int accurate = 1;
    const auto startedRoundoff = cpu_run::profile().start();
    #pragma omp parallel for schedule(static) reduction(&:accurate)
    for (int i = 1; i <= block.x.ownedCount(); ++i) {
        for (int j = 1; j <= block.y.ownedCount(); ++j) {
            double scale = abs(equations.rightHandSide(i, j)) + abs(equations.diagonal(i, j) * solution(i, j))
                         + equations.xWeight * (abs(solution(i-1, j)) + abs(solution(i+1, j)))
                         + equations.yWeight * (abs(solution(i, j-1)) + abs(solution(i, j+1)));
            if (!isfinite(scale) || !isfinite(residual(i, j)) || abs(residual(i, j)) > factor * scale)
                accurate = 0;
        }
    }
    cpu_run::profile().add(cpu_run::Roundoff, startedRoundoff);
    const auto startedReduce = cpu_run::profile().start();
    MPI_Allreduce(MPI_IN_PLACE, &accurate, 1, MPI_INT, MPI_MIN, block.communicator);
    cpu_run::profile().add(cpu_run::Allreduce, startedReduce);
    return accurate != 0;
}

struct IterationResult {
    bool converged;
    long long iterations, restarts;
    double lastChange;
    int threads;
    double residualNorm;
};

IterationResult solveConjugateGradient(const MeshBlock& block, const LocalDifferenceSystem& system,
                                       LocalGridFunction& solution, double tolerance, long long requested = 0) {
    LocalGridFunction residual(block), direction(block), preconditionedResidual(block);
    LocalGridFunction matrixTimesDirection(block), nextSolution(block);
    const int nx = block.x.ownedCount(), ny = block.y.ownedCount();
    const double weight = block.mesh.hx * block.mesh.hy;
    const long long limit = requested ? min(requested, block.mesh.innerNodeCount()) : block.mesh.innerNodeCount();
    ResidualStats current = resetDirection(block, system, solution, residual, direction);
    IterationResult result = {current.normSquared == 0.0, 0, 0, 0.0, 1, 0.0};

    do {
        bool accepted = false, restart = false;
        const char* error = nullptr;
        double pAp = 0.0, pp = 0.0, rz = 0.0, rr = 0.0, brDotSolution = 0.0;
        double alpha = 0.0, beta = 0.0, change = 0.0;

        // Keep this team alive across iterations. All MPI and scalar decisions
        // inside the region belong to the initial thread of this rank.
        #pragma omp parallel
        {
            cpu_run::Tick loopStart; // Read and written only by the master thread.
            #pragma omp master
            { result.threads = omp_get_num_threads(); }

            while (!result.converged && result.iterations < limit) {
                #pragma omp master
                {
                    block.exchangeBorders(direction);
                    pAp = pp = rz = rr = brDotSolution = 0.0;
                    loopStart = cpu_run::profile().start();
                }
                #pragma omp barrier
                #pragma omp for schedule(static) reduction(+:pAp,pp)
                for (int i = 1; i <= nx; ++i) {
                    for (int j = 1; j <= ny; ++j) {
                        const double p = direction(i, j);
                        const double ap = stencilValue(system, direction, i, j);
                        matrixTimesDirection(i, j) = ap;
                        pAp += p * ap;
                        pp += p * p;
                    }
                }
                #pragma omp master
                {
                    cpu_run::profile().add(cpu_run::Products, loopStart);
                    double products[] = {pAp, pp};
                    const auto startedReduce = cpu_run::profile().start();
                    MPI_Allreduce(MPI_IN_PLACE, products, 2, MPI_DOUBLE, MPI_SUM, block.communicator);
                    cpu_run::profile().add(cpu_run::Allreduce, startedReduce);
                    const double denominator = weight * products[0];
                    if (!isfinite(denominator) || denominator <= 0.0 || current.rho <= 0.0) {
                        error = "Invalid PCG scalar product";
                    } else {
                        alpha = current.rho / denominator;
                        change = abs(alpha) * sqrt(weight * products[1]);
                        if (!isfinite(alpha) || !isfinite(change)) error = "Non-finite PCG step";
                    }
                    loopStart = cpu_run::profile().start();
                }
                #pragma omp barrier
                if (error) break;

                #pragma omp for schedule(static) reduction(+:rz,rr,brDotSolution)
                for (int i = 1; i <= nx; ++i) {
                    for (int j = 1; j <= ny; ++j) {
                        const double w = solution(i, j) + alpha * direction(i, j);
                        const double r = residual(i, j) - alpha * matrixTimesDirection(i, j);
                        const double z = r * system.inverseDiagonal(i, j);
                        nextSolution(i, j) = w;
                        residual(i, j) = r;
                        preconditionedResidual(i, j) = z;
                        rz += r * z;
                        rr += r * r;
                        brDotSolution += (system.rightHandSide(i, j) + r) * w;
                    }
                }
                #pragma omp master
                {
                    cpu_run::profile().add(cpu_run::Step, loopStart);
                    ++result.iterations;
                    const ResidualStats next = reduceResidual(block, rz, rr, brDotSolution);
                    const double allowance = 1e-12 * max(1.0, abs(current.functional));
                    accepted = next.functional <= current.functional + allowance;
                    if (!next.finite()) {
                        error = "Non-finite residual or functional";
                    } else if (accepted) {
                        swap(solution, nextSolution);
                        result.lastChange = change;
                        result.converged = change < tolerance;
                        if (!result.converged && next.normSquared > 0.0) {
                            beta = next.rho / current.rho;
                            if (next.rho <= 0.0 || !isfinite(beta)) error = "Invalid PCG direction";
                        }
                        current = next;
                    }
                    restart = !accepted || next.normSquared == 0.0;
                    loopStart = cpu_run::profile().start();
                }
                #pragma omp barrier
                if (error || result.converged || restart) break;

                #pragma omp for schedule(static)
                for (int i = 1; i <= nx; ++i)
                    for (int j = 1; j <= ny; ++j)
                        direction(i, j) = preconditionedResidual(i, j) + beta * direction(i, j);
                #pragma omp master
                { cpu_run::profile().add(cpu_run::Direction, loopStart); }
                // The implicit barrier completes every owned row before the next exchange.
            }
        }

        if (error) throw runtime_error(error);
        if (requested && result.converged)
            current = resetDirection(block, system, solution, residual, direction);
        if (!result.converged) {
            current = resetDirection(block, system, solution, residual, direction);
            const bool atLimit = result.iterations == limit;
            if (accepted || atLimit)
                result.converged = residualAtRoundoff(block, system, solution, residual);
            if (!result.converged && !atLimit) {
                ++result.restarts;
                result.converged = current.normSquared == 0.0;
            }
        }
    } while (!result.converged && result.iterations < limit);
    result.residualNorm = sqrt(current.normSquared);
    return result;
}

void saveSolution(const MeshBlock& block, const LocalGridFunction& solution, const string& filename) {
    const RectangleMesh& mesh = block.mesh;
    if (mesh.innerNodeCount() > numeric_limits<int>::max())
        throw invalid_argument("Solution output exceeds the index range");
    const int nx = block.x.ownedCount(), ny = block.y.ownedCount();
    vector<double> blockValues(nx * ny);
    for (int i = 1; i <= nx; ++i)
        for (int j = 1; j <= ny; ++j) blockValues[(i - 1) * ny + j - 1] = solution(i, j);

    const int solutionTag = 4;
    int written = 1;
    if (block.rank != 0) {
        MPI_Send(blockValues.data(), nx * ny, MPI_DOUBLE, 0, solutionTag, block.communicator);
    } else {
        const size_t rowLength = size_t(mesh.N) + 1;
        vector<double> values(mesh.nodeCount());
        for (int source = 0; source < block.processCount; ++source) {
            AxisRange rows, columns;
            block.rangesForRank(source, rows, columns);
            const int width = columns.ownedCount();
            if (source != 0) {
                const int count = rows.ownedCount() * width;
                blockValues.resize(count);
                MPI_Recv(blockValues.data(), count, MPI_DOUBLE, source, solutionTag, block.communicator, MPI_STATUS_IGNORE);
            }
            for (int row = 0; row < rows.ownedCount(); ++row) {
                const size_t start = (rows.firstOwnedNode() + row) * rowLength + columns.firstOwnedNode();
                copy_n(blockValues.begin() + row * width, width, values.begin() + start);
            }
        }
        ofstream output(filename);
        output << setprecision(17) << "# x y value" << endl;
        for (int i = 0; i <= mesh.M && output; ++i) {
            for (int j = 0; j <= mesh.N; ++j) {
                double x = mesh.x(i), y = mesh.y(j);
                double value = (i == 0 || i == mesh.M || j == 0 || j == mesh.N) ? boundaryValue(x, y) : values[i * rowLength + j];
                output << x << ' ' << y << ' ' << value << '\n';
            }
            output << '\n';
        }
        output.close();
        written = output ? 1 : 0;
    }
    MPI_Bcast(&written, 1, MPI_INT, 0, block.communicator);
    if (!written) throw runtime_error("Cannot write solution to " + filename);
}

int readIntervalCount(const string& text) {
    istringstream input(text);
    int value = 0;
    if (!(input >> value) || !input.eof() || value < 2) throw invalid_argument("Invalid grid size");
    return value;
}

double readTolerance(const string& text) {
    istringstream input(text);
    double value = 0.0;
    if (!(input >> value) || !input.eof() || !isfinite(value) || value <= 0.0) throw invalid_argument("Invalid tolerance");
    return value;
}

}  

int main(int argc, char* argv[]) {
    cpu_run::ProgramTimes wall;
    using namespace hybrid;
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int worldRank;
    MPI_Comm_rank(MPI_COMM_WORLD, &worldRank);
    int status = 0;
    try {
        if (provided < MPI_THREAD_FUNNELED) throw runtime_error("MPI_THREAD_FUNNELED support required");
        omp_set_dynamic(0);
        const long long requested = cpu_run::options(argc, argv);
        if (argc < 3 || argc > 5)
            throw invalid_argument("Usage: part3_hybrid [--timings] [--max-iters K] M N [tolerance [solution.dat]]");
        RectangleMesh mesh(readIntervalCount(argv[1]), readIntervalCount(argv[2]));
        const double tolerance = argc >= 4 ? readTolerance(argv[3]) : 1e-8;
        MeshBlock block(mesh, MPI_COMM_WORLD);
        LocalDifferenceSystem equations(block);
        LocalGridFunction solution(block);
        MPI_Barrier(block.communicator);
        wall.solveStart = cpu_run::Clock::now();
        double start = MPI_Wtime();
        IterationResult result = solveConjugateGradient(block, equations, solution, tolerance, requested);
        double elapsed = MPI_Wtime() - start, seconds = 0.0;
        wall.solveEnd = cpu_run::Clock::now();
        MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, block.communicator);
        // Verify the actual solver team on every rank, outside the timed interval.
        int minThreads, maxThreads;
        MPI_Allreduce(&result.threads, &minThreads, 1, MPI_INT, MPI_MIN, block.communicator);
        MPI_Allreduce(&result.threads, &maxThreads, 1, MPI_INT, MPI_MAX, block.communicator);
        if (minThreads != maxThreads) throw runtime_error("Unequal OpenMP team sizes across MPI ranks");
        if (cpu_run::profile().enabled) {
            double maxima[cpu_run::Count];
            cpu_run::profile().totals();
            MPI_Reduce(cpu_run::profile().seconds, maxima, cpu_run::Count, MPI_DOUBLE,
                       MPI_MAX, 0, block.communicator);
            if (block.rank == 0) {
                cout << setprecision(12);
                cpu_run::printMetrics(maxima);
            }
        }
        if (result.converged || (requested && result.iterations == requested)) {
            if (argc == 5) saveSolution(block, solution, argv[4]);
            if (block.rank == 0) {
                cout << setprecision(12) << "Converged: " << (result.converged ? "yes" : "no") << endl;
                cpu_run::printLimit(requested, result.converged, result.iterations);
                if (requested) cout << "True residual norm: " << result.residualNorm << endl;
                cout << "Grid: " << mesh.M << " x " << mesh.N << endl
                     << "MPI processes: " << block.processCount << endl
                     << "OpenMP threads per process: " << result.threads << endl
                     << "Restarts: " << result.restarts << endl
                     << "Last change norm: " << setprecision(12) << result.lastChange << endl
                     << "Iterations: " << result.iterations << endl
                     << "Solver time (s): " << setprecision(12) << seconds << endl;
            }
        } else {
            if (block.rank == 0) cerr << "PCG did not converge" << endl;
            status = 2;
        }
    } catch (const exception& error) {
        cerr << "Rank " << worldRank << ": " << error.what() << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
    if (worldRank == 0 && !status) wall.report();
    return status;
}
