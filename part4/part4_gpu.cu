#include <mpi.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include "pcg_kernels.cuh"
#include "part1_common.hpp"
#include "mpi_block.hpp"
#include "gpu_timings.hpp"
#include <cstring>

namespace {

using Clock = std::chrono::steady_clock;
struct ProgramTimes {
    Clock::time_point start, solveStart, solveEnd;
};

double secondsBetween(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

template <class T>
struct DeviceBuffer {
    T* data;
    explicit DeviceBuffer(size_t count) : data(NULL) {
        CUDA_CHECK(cudaMalloc(&data, count * sizeof(T)));
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

const int threads = 128;

class BorderExchange {
    const Block& block;
    GpuTimings& timing;
    double* buffers;
public:
    BorderExchange(const Block& block, GpuTimings& timing) : block(block), timing(timing), buffers(NULL) {
        if (block.faceSize())
            CUDA_CHECK(cudaMallocHost(&buffers, 2ULL * block.faceSize() * sizeof(double)));
    }
    ~BorderExchange() { if (buffers) cudaFreeHost(buffers); }
    BorderExchange(const BorderExchange&) = delete;
    BorderExchange& operator=(const BorderExchange&) = delete;

    void update(double* field) const {
        if (!buffers) return;
        int count = block.faceSize();
        double* send = buffers;
        double* recv = buffers + count;
        size_t width = block.splitX ? count * sizeof(double) : sizeof(double);
        size_t height = block.splitX ? 1 : count;
        size_t pitch = block.stride() * sizeof(double);
        timing.transfer(GpuTimings::DeviceToHost, [&] {
            CUDA_CHECK(cudaMemcpy2D(send, width, field + block.faceStart(false), pitch,
                                    width, height, cudaMemcpyDeviceToHost));
        });
        int peer = 1 - block.rank;
        timing.host(GpuTimings::Halo, [&] {
            MPI_Sendrecv(send, count, MPI_DOUBLE, peer, 0, recv, count, MPI_DOUBLE, peer, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        });
        timing.transfer(GpuTimings::HostToDevice, [&] {
            CUDA_CHECK(cudaMemcpy2D(field + block.faceStart(true), pitch, recv, width,
                                    width, height, cudaMemcpyHostToDevice));
        });
    }
};

struct DeviceSystem {
    const Block& block;
    GpuTimings& timing;
    gpu::Grid grid;
    int blocks;
    size_t bytes;
    DeviceBuffer<double> diagonal, rhs;
    BorderExchange border;

    DeviceSystem(const RectangleMesh& mesh, const Block& block, GpuTimings& timing)
        : block(block), timing(timing), grid{block.count(), block.stride(), block.nx + 1, block.ny + 1,
               1.0 / (mesh.hx * mesh.hx), 1.0 / (mesh.hy * mesh.hy),
               block.firstI > 1, block.firstI + block.nx < mesh.M,
               block.firstJ > 1, block.firstJ + block.ny < mesh.N},
          blocks(static_cast<int>(min(256LL, (grid.count + threads - 1) / threads))),
          bytes(grid.count * sizeof(double)), diagonal(grid.count), rhs(grid.count), border(block, timing) {
        vector<double> hostDiagonal(grid.count), hostRhs(grid.count);
        timing.host(GpuTimings::Assemble, [&] {
            buildSystemBlock(mesh, block.firstI, block.firstJ, block.nx, block.ny,
                             hostDiagonal.data(), hostRhs.data());
        });
        timing.transfer(GpuTimings::HostToDevice, [&] {
            CUDA_CHECK(cudaMemcpy(diagonal.data, hostDiagonal.data(), bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(rhs.data, hostRhs.data(), bytes, cudaMemcpyHostToDevice));
        });
    }

    void apply(double* v, double* av) const {
        border.update(v);
        timing.kernel(GpuTimings::Stencil, [&] {
            gpu::applyStencil<<<blocks, threads>>>(grid, diagonal.data, v, av);
        });
    }

    void trueResidual(double* x, double* r) const {
        apply(x, r);
        timing.kernel(GpuTimings::Subtract, [&] {
            gpu::subtractProduct<<<blocks, threads>>>(grid.count, rhs.data, r);
        });
    }

    void resetDirection(double* p, const double* z) const {
        timing.transfer(GpuTimings::DeviceToDevice, [&] {
            CUDA_CHECK(cudaMemcpy(p, z, bytes, cudaMemcpyDeviceToDevice));
        });
    }
};

struct ResidualStats {
    double rho, normSquared, functional;
};

class Reductions {
    const DeviceSystem& system;
    int warps;
    double weight;
    DeviceBuffer<gpu::Sums> partial, total;

    gpu::Sums finish() {
        system.timing.kernel(GpuTimings::FinishSum, [&] {
            gpu::finishSum<<<1, 32>>>(warps, partial.data, total.data);
        });
        gpu::Sums sums;
        system.timing.transfer(GpuTimings::DeviceToHost, [&] {
            CUDA_CHECK(cudaMemcpy(&sums, total.data, sizeof(sums), cudaMemcpyDeviceToHost));
        });
        if (system.block.ranks > 1) {
            double global[] = {sums.first, sums.second, sums.third};
            system.timing.host(GpuTimings::Allreduce, [&] {
                MPI_Allreduce(MPI_IN_PLACE, global, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            });
            sums = {global[0], global[1], global[2]};
        }
        if (!std::isfinite(sums.first) || !std::isfinite(sums.second) || !std::isfinite(sums.third))
            throw runtime_error("Non-finite PCG reduction");
        return sums;
    }
public:
    Reductions(const DeviceSystem& system, double weight)
        : system(system), warps(system.blocks * threads / 32), weight(weight), partial(warps), total(1) {}

    gpu::Sums products(const double* p, const double* ap) {
        system.timing.kernel(GpuTimings::Products, [&] {
            gpu::directionProducts<<<system.blocks, threads>>>(system.grid, p, ap, partial.data);
        });
        return finish();
    }

    ResidualStats state(const double* x, const double* r, double* z) {
        system.timing.kernel(GpuTimings::State, [&] {
            gpu::measureState<<<system.blocks, threads>>>(system.grid.count, system.diagonal.data,
                system.rhs.data, x, r, z, partial.data);
        });
        gpu::Sums sums = finish();
        return {weight * sums.first, weight * sums.second, -0.5 * weight * sums.third};
    }
};

bool atRoundoff(const DeviceSystem& system, const double* x, const double* r) {
    DeviceBuffer<int> inaccurate(1);
    system.timing.transfer(GpuTimings::Fill, [&] { CUDA_CHECK(cudaMemset(inaccurate.data, 0, sizeof(int))); });
    system.timing.kernel(GpuTimings::Roundoff, [&] {
        gpu::checkRoundoff<<<system.blocks, threads>>>(system.grid, system.diagonal.data,
            system.rhs.data, x, r, inaccurate.data);
    });
    int flag;
    system.timing.transfer(GpuTimings::DeviceToHost, [&] {
        CUDA_CHECK(cudaMemcpy(&flag, inaccurate.data, sizeof(flag), cudaMemcpyDeviceToHost));
    });
    if (system.block.ranks > 1) {
        system.timing.host(GpuTimings::Allreduce, [&] {
            MPI_Allreduce(MPI_IN_PLACE, &flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        });
    }
    return flag == 0;
}

void printDeviceMemory(int rank, const char* phase) {
    size_t available, total;
    CUDA_CHECK(cudaMemGetInfo(&available, &total));
    const double mib = 1024.0 * 1024.0;
    std::printf("GPU_MEMORY rank=%d phase=%s used_MiB=%.2f free_MiB=%.2f total_MiB=%.2f used_pct=%.2f\n",
                rank, phase, (total - available) / mib, available / mib, total / mib,
                100.0 * (total - available) / total);
    std::fflush(stdout);
}

IterationResult solve(const RectangleMesh& mesh, const DeviceSystem& system,
                      double tolerance, vector<double>& localSolution, long long maxIterations) {
    const long long count = system.grid.count;
    const double weight = mesh.hx * mesh.hy;
    DeviceBuffer<double> x(count), next(count), residual(count), z(count), p(count), ap(count);
    Reductions reduce(system, weight);
    if (maxIterations) printDeviceMemory(system.block.rank, "pcg_allocated");
    system.timing.transfer(GpuTimings::Fill, [&] { CUDA_CHECK(cudaMemset(x.data, 0, system.bytes)); });
    system.trueResidual(x.data, residual.data);
    ResidualStats current = reduce.state(x.data, residual.data, z.data);
    system.resetDirection(p.data, z.data);
    IterationResult result = {current.normSquared == 0.0, 0, 0, 0.0, 0.0};

    const long long limit = maxIterations ? min(maxIterations, mesh.innerNodeCount()) : mesh.innerNodeCount();
    while (!result.converged && result.iterations < limit) {
        system.apply(p.data, ap.data);
        gpu::Sums products = reduce.products(p.data, ap.data);
        double denominator = weight * products.first;
        if (!(current.rho > 0.0 && denominator > 0.0))
            throw runtime_error("Nonpositive PCG scalar product");
        double alpha = current.rho / denominator;
        double change = std::abs(alpha) * std::sqrt(weight * products.second);
        if (!std::isfinite(alpha) || !std::isfinite(change)) throw runtime_error("Invalid PCG step");
        ++result.iterations;
        system.timing.kernel(GpuTimings::Step, [&] {
            gpu::takeStep<<<system.blocks, threads>>>(count, alpha, x.data, p.data, ap.data,
                                                     next.data, residual.data);
        });
        ResidualStats trial = reduce.state(next.data, residual.data, z.data);
        double allowance = 1e-12 * max(1.0, std::abs(current.functional));
        bool accepted = trial.functional <= current.functional + allowance;
        if (accepted) {
            std::swap(x.data, next.data);
            result.lastChange = change;
            if (change < tolerance) {
                result.converged = true;
                break;
            }
            if (trial.normSquared > 0.0) {
                double beta = trial.rho / current.rho;
                if (!(trial.rho > 0.0) || !std::isfinite(beta)) throw runtime_error("Invalid PCG direction");
                system.timing.kernel(GpuTimings::Direction, [&] {
                    gpu::updateDirection<<<system.blocks, threads>>>(count, beta, z.data, p.data);
                });
                current = trial;
                continue;
            }
        }
        // A rejected step leaves x at the last accepted iterate.
        system.trueResidual(x.data, residual.data);
        if (accepted && atRoundoff(system, x.data, residual.data)) {
            result.converged = true;
            break;
        }
        ++result.restarts;
        current = reduce.state(x.data, residual.data, z.data);
        result.converged = current.normSquared == 0.0;
        system.resetDirection(p.data, z.data);
    }
    system.trueResidual(x.data, residual.data);
    result.residualNorm = std::sqrt(reduce.state(x.data, residual.data, z.data).normSquared);
    if (!result.converged) result.converged = atRoundoff(system, x.data, residual.data);
    if (!localSolution.empty()) {
        system.timing.transfer(GpuTimings::DeviceToHost, [&] {
            CUDA_CHECK(cudaMemcpy(localSolution.data(), x.data, system.bytes, cudaMemcpyDeviceToHost));
        });
    }
    return result;
}

void checkOperator(int m, int n, int rank, int ranks) {
    RectangleMesh mesh(m, n);
    Block block(mesh, rank, ranks);
    DifferenceSystem equations(mesh);
    buildSystem(mesh, equations);
    GpuTimings timing(false);
    DeviceSystem system(mesh, block, timing);
    GridFunction v(mesh), expected(mesh);
    DeviceBuffer<double> input(block.count()), output(block.count());
    vector<double> local(block.count()), av(block.count());
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i <= m; ++i)
            for (int j = 0; j <= n; ++j) {
                double f = 0.25 * ((i * 17 + j * 7 + i * j) % 37) - 0.125 * (i + 3*j);
                v(i,j) = pass == 0 ? f : 1.0 - 2.0*f;
            }
        applyOperator(mesh, equations, v, expected);
        // Poison each ghost layer so stale or misdirected exchanges are visible.
        fill(local.begin(), local.end(), numeric_limits<double>::quiet_NaN());
        for (int i = 1; i <= block.nx; ++i)
            for (int j = 1; j <= block.ny; ++j)
                local[block.index(i,j)] = v(block.firstI + i - 1, block.firstJ + j - 1);
        CUDA_CHECK(cudaMemcpy(input.data, local.data(), system.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(output.data, 0xff, system.bytes));
        system.apply(input.data, output.data);
        CUDA_CHECK(cudaMemcpy(av.data(), output.data, system.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(local.data(), input.data, system.bytes, cudaMemcpyDeviceToHost));
        for (int i = 0; i <= block.nx + 1; ++i) {
            for (int j = 0; j <= block.ny + 1; ++j) {
                int gi = block.firstI - 1 + i, gj = block.firstJ - 1 + j;
                long long k = block.index(i,j);
                bool owns = i > 0 && i <= block.nx && j > 0 && j <= block.ny;
                if (!owns) {
                    if (av[k] != 0.0) throw runtime_error("Nonzero operator output in ghost layer");
                    if (gi > 0 && gi < m && gj > 0 && gj < n && local[k] != v(gi,gj))
                        throw runtime_error("Wrong neighbor value in ghost layer");
                    continue;
                }
                double scale = std::abs(equations.diagonal(gi,gj) * v(gi,gj))
                    + system.grid.ax * (std::abs(v(gi-1,gj)) + std::abs(v(gi+1,gj)))
                    + system.grid.ay * (std::abs(v(gi,gj-1)) + std::abs(v(gi,gj+1)));
                if (!(std::abs(av[k] - expected(gi,gj)) <= 32 * DBL_EPSILON * scale))
                    throw runtime_error("Distributed stencil differs from CPU operator");
            }
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) cout << "PASS operator " << m << 'x' << n << " halo_values_per_rank="
                        << block.faceSize() << '\n';
}

// Check the original saved field, including coordinates and physical Dirichlet values.
void readReference(const RectangleMesh& mesh, const char* filename, GridFunction& reference) {
    ifstream in(filename);
    string header;
    if (!getline(in, header) || header.find("# x y value") != 0)
        throw runtime_error(string("Cannot read reference field: ") + filename);
    for (int i = 0; i <= mesh.M; ++i) {
        for (int j = 0; j <= mesh.N; ++j) {
            double x, y, expected;
            if (!(in >> x >> y >> expected) || !std::isfinite(expected) ||
                !(std::abs(x-mesh.x(i)) <= 2e-15 && std::abs(y-mesh.y(j)) <= 2e-15))
                throw runtime_error("Missing or invalid reference node");
            if (i == 0 || j == 0 || i == mesh.M || j == mesh.N) {
                if (!(std::abs(boundaryValue(mesh.x(i), mesh.y(j)) - expected) <= 2e-15))
                    throw runtime_error("Dirichlet boundary mismatch");
            } else reference(i,j) = expected;
        }
    }
    string extra;
    if (in >> extra) throw runtime_error("Reference has extra nodes");
}

void checkField(const RectangleMesh& mesh, const GridFunction& solution, const GridFunction& reference) {
    double largest = 0.0, squared = 0.0;
    for (int i = 1; i < mesh.M; ++i)
        for (int j = 1; j < mesh.N; ++j) {
            double error = std::abs(solution(i,j) - reference(i,j));
            if (!std::isfinite(error)) throw runtime_error("Non-finite field difference");
            largest = max(largest, error);
            squared += error * error;
        }
    double norm = std::sqrt(mesh.hx * mesh.hy * squared);
    cout << "Field delta_inf=" << largest << " delta_E=" << norm << '\n';
    if (largest > 1e-12 || norm > 1e-12) throw runtime_error("Reference field mismatch");
}

void printResult(const RectangleMesh& mesh, int ranks, double tolerance, const IterationResult& result, double seconds) {
    cout << "Mode: MPI+CUDA\nMPI processes: " << ranks << "\nGrid: " << mesh.M << " x " << mesh.N
         << "\nTolerance: " << tolerance << "\nConverged: " << (result.converged ? "yes" : "no")
         << "\nIterations: " << result.iterations << "\nRestarts: " << result.restarts
         << "\nLast change norm: " << result.lastChange << "\nTrue residual norm: " << result.residualNorm
         << "\nSolver time (s): " << seconds << '\n';
}

void selectDevice(int rank, int ranks) {
    if (ranks > 2) throw invalid_argument("Use one or two MPI ranks");
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int localSize;
    MPI_Comm_size(node, &localSize);
    MPI_Comm_free(&node);
    if (localSize != ranks) throw runtime_error("The GPU test requires both ranks on the same node");

    int count;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count < 1) throw runtime_error("No GPU visible to MPI rank");
    // Ordinals may be private to each rank when LSF sets CUDA_VISIBLE_DEVICES.
    char visible[2][32] = {};
    for (int d = 0; d < min(2, count); ++d)
        CUDA_CHECK(cudaDeviceGetPCIBusId(visible[d], sizeof(visible[d]), d));
    int selected = 0;
    if (ranks == 2) {
        char buses[2][2][32];
        MPI_Allgather(visible, sizeof(visible), MPI_CHAR, buses, sizeof(visible), MPI_CHAR, MPI_COMM_WORLD);
        selected = -1;
        for (int a = 0; a < 2 && selected < 0; ++a)
            for (int b = 0; b < 2; ++b)
                if (buses[0][a][0] && buses[1][b][0] && std::strcmp(buses[0][a], buses[1][b]) != 0) {
                    selected = rank == 0 ? a : b;
                    break;
                }
        if (selected < 0) throw runtime_error("Ranks cannot select two distinct PCI devices; check GPU allocation");
    }
    CUDA_CHECK(cudaSetDevice(selected));
    cudaDeviceProp device;
    CUDA_CHECK(cudaGetDeviceProperties(&device, selected));
    char host[MPI_MAX_PROCESSOR_NAME];
    int length;
    MPI_Get_processor_name(host, &length);
    std::printf("Rank %d host=%.*s GPU: %s PCI=%s\n", rank, length, host, device.name, visible[selected]);
    std::fflush(stdout);
}

int runCase(const RectangleMesh& mesh, const Block& block, double tolerance,
            bool checking, const char* referenceFile, const char* outputFile,
            GpuTimings& timing, ProgramTimes& wall, long long maxIterations = 0) {
    if (maxIterations) printDeviceMemory(block.rank, "before_system");
    DeviceSystem system(mesh, block, timing);
    vector<double> local;
    if (checking || outputFile) local.resize(block.count());
    MPI_Barrier(MPI_COMM_WORLD);
    wall.solveStart = Clock::now();
    double start = MPI_Wtime();
    IterationResult result = solve(mesh, system, tolerance, local, maxIterations);
    double elapsed = MPI_Wtime() - start, seconds;
    wall.solveEnd = Clock::now();
    MPI_Reduce(&elapsed, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    const bool reachedLimit = maxIterations > 0 && result.iterations == maxIterations;
    if (block.rank == 0) {
        printResult(mesh, block.ranks, tolerance, result, seconds);
        if (maxIterations) {
            const char* reason = result.converged ? "converged" :
                                 (reachedLimit ? "iteration limit" : "inner node limit");
            cout << "Requested iteration limit: " << maxIterations << "\nStop reason: " << reason << '\n';
        }
    }
    if (!result.converged && !reachedLimit) return 2;
    if (local.empty()) return 0;
    std::unique_ptr<GridFunction> solution;
    timing.host(GpuTimings::Gather, [&] { solution = gatherSolution(mesh, block, local); });
    if (block.rank != 0) return 0;
    if (outputFile) saveSolution(mesh, *solution, outputFile);
    if (checking) {
        DifferenceSystem equations(mesh);
        buildSystem(mesh, equations);
        GridFunction reference(mesh);
        long long expectedIterations = 217;
        if (referenceFile) readReference(mesh, referenceFile, reference);
        else {
            IterationResult serial = solveConjugateGradient(mesh, equations, reference, tolerance);
            if (!serial.converged) throw runtime_error("CPU reference did not converge");
            expectedIterations = serial.iterations;
        }
        checkField(mesh, *solution, reference);
        GridFunction r(mesh);
        applyOperator(mesh, equations, *solution, r);
        for (size_t k = 0; k < r.data.size(); ++k)
            r.data[k] = equations.rightHandSide.data[k] - r.data[k];
        double cpuNorm = functionNorm(mesh, r);
        // b and A*x nearly cancel. Allow for FP64 rounding at their scale.
        double allowed = 64 * DBL_EPSILON * max(1.0, functionNorm(mesh, equations.rightHandSide));
        cout << "CPU check of true residual: " << cpuNorm << '\n';
        if (!(std::abs(result.residualNorm - cpuNorm) <= allowed) || result.iterations != expectedIterations ||
            result.restarts != 0 || !(result.lastChange < tolerance))
            throw runtime_error("PCG convergence check failed");
        cout << "PASS " << (block.ranks == 1 ? "one" : "two") << "-GPU PCG "
             << mesh.M << 'x' << mesh.N << '\n';
    }
    return 0;
}

int run(int argc, char** argv, bool profile, ProgramTimes& wall) {
    if (profile) { --argc; ++argv; }
    long long maxIterations = 0;
    if (argc >= 2 && string(argv[1]) == "--max-iters") {
        string value = argc >= 3 ? argv[2] : "";
        if (value.empty() || value.find_first_not_of("0123456789") != string::npos ||
            (maxIterations = std::stoll(value)) == 0)
            throw invalid_argument("--max-iters requires a positive integer");
        argc -= 2;
        argv += 2;
    }
    bool checking = !profile && !maxIterations && argc == 3 && string(argv[1]) == "--check";
    if (!checking && (argc < 3 || argc > 5))
        throw invalid_argument("Usage: part4_gpu [--timings] [--max-iters K] M N [tolerance [solution.dat]] | --check seq-80-80.dat");
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    selectDevice(rank, ranks);
    GpuTimings timing(profile);
    cout << setprecision(12);
    if (checking) {
        checkOperator(2, ranks == 1 ? 2 : 3, rank, ranks);
        checkOperator(23, 31, rank, ranks);
        if (ranks == 2) {
            checkOperator(31, 23, rank, ranks);
            RectangleMesh small(23, 31);
            int status = runCase(small, Block(small, rank, ranks), 1e-8, true, NULL, NULL, timing, wall);
            if (status) return status;
        }
        checkOperator(80, 80, rank, ranks);
    }
    RectangleMesh mesh(checking ? 80 : readIntervalCount(argv[1]),
                       checking ? 80 : readIntervalCount(argv[2]));
    double tolerance = argc >= 4 ? readTolerance(argv[3]) : 1e-8;
    int status = runCase(mesh, Block(mesh, rank, ranks), tolerance, checking,
                         checking ? argv[2] : NULL, argc == 5 ? argv[4] : NULL, timing, wall, maxIterations);
    timing.report(rank);
    return status;
}

} // namespace

int main(int argc, char** argv) {
    ProgramTimes wall;
    wall.start = Clock::now();
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    bool profile = argc > 1 && string(argv[1]) == "--timings";
    int status;
    try {
        status = run(argc, argv, profile, wall);
    } catch (const exception& error) {
        cerr << "Rank " << rank << ": " << error.what() << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
        status = 1;
    }
    MPI_Finalize();
    Clock::time_point end = Clock::now();
    if (rank == 0 && status == 0) {
        if (profile)
            cout << "PROFILE root_setup " << secondsBetween(wall.start, wall.solveStart)
                 << "\nPROFILE root_solve " << secondsBetween(wall.solveStart, wall.solveEnd)
                 << "\nPROFILE root_finish " << secondsBetween(wall.solveEnd, end) << '\n';
        cout << "Program time (s): " << secondsBetween(wall.start, end) << '\n';
    }
    return status;
}
