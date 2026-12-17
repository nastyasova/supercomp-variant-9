#define main part2_solver_main
#include "../part2_mpi.cpp"
#undef main
#include "../../part1/part1_common.hpp"

#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>

using namespace part2;

static double testValue(const part2::RectangleMesh& mesh, int i, int j, int pass) {
    if (i == 0 || i == mesh.M || j == 0 || j == mesh.N) return 0.0;
    const double id = i * (mesh.N + 1.0) + j;
    // Irregular second differences exercise every stencil coefficient.
    const int ripple = (17 * (i % 31) + 7 * (j % 23) + (i % 11) * (j % 13)) % 37;
    return pass == 0 ? id + 0.25 * ripple : -id - 0.125 * ripple * ripple;
}

static const int fields = 4;  // Diagonal, right-hand side, A*v, preconditioned v.
struct Errors {
    std::array<double, fields> largest = {};
    bool passed = true;

    void compare(int k, double actual, double expected, double scale = 0.0) {
        const double error = std::isfinite(actual) ? std::abs(actual - expected)
                                                   : std::numeric_limits<double>::infinity();
        largest[k] = std::max(largest[k], error);
        const double tol = 32 * std::numeric_limits<double>::epsilon();
        if (!(error <= tol * std::max(1.0, std::max(scale, std::abs(expected))))) passed = false;
    }
};

// The serial oracle runs on rank zero.
static void checkGathered(const part2::RectangleMesh& grid, int pass, const std::vector<int>& rectangles,
                          const std::vector<double>& gathered, Errors& errors) {
    ::RectangleMesh mesh(grid.M, grid.N);
    DifferenceSystem reference(mesh);
    buildSystem(mesh, reference);
    GridFunction v(mesh), av(mesh), z(mesh);
    for (int i = 1; i < mesh.M; ++i)
        for (int j = 1; j < mesh.N; ++j) v(i, j) = testValue(grid, i, j, pass);
    ::applyOperator(mesh, reference, v, av);
    ::applyPreconditioner(mesh, reference, v, z);
    const double ax = 1.0 / (mesh.hx * mesh.hx), ay = 1.0 / (mesh.hy * mesh.hy);

    std::vector<int> owners(mesh.innerNodeCount(), 0);
    std::size_t pos = 0;
    for (std::size_t r = 0; r < rectangles.size(); r += 4) {
        const int x = rectangles[r], y = rectangles[r+1];
        const int nx = rectangles[r+2], ny = rectangles[r+3];
        if (x < 1 || y < 1 || nx < 1 || ny < 1 || x + nx > mesh.M || y + ny > mesh.N)
            throw std::runtime_error("Block extends outside the interior grid");
        for (int i = x; i < x + nx; ++i) {
            for (int j = y; j < y + ny; ++j) {
                ++owners[(i-1) * (mesh.N-1) + j-1];
                errors.compare(0, gathered.at(pos++), reference.diagonal(i, j));
                errors.compare(1, gathered.at(pos++), reference.rightHandSide(i, j));
                // Cancellation in A*v can make the result much smaller than its terms.
                const double scale = std::abs(reference.diagonal(i, j) * v(i, j))
                    + ax * (std::abs(v(i-1, j)) + std::abs(v(i+1, j)))
                    + ay * (std::abs(v(i, j-1)) + std::abs(v(i, j+1)));
                errors.compare(2, gathered.at(pos++), av(i, j), scale);
                errors.compare(3, gathered.at(pos++), z(i, j));
            }
        }
    }
    if (pos != gathered.size() || std::count(owners.begin(), owners.end(), 1) != mesh.innerNodeCount())
        throw std::runtime_error("Each interior node must have exactly one owner");
}

static bool run(const part2::RectangleMesh& mesh, int rank, int size) {
    if (mesh.innerNodeCount() > std::numeric_limits<int>::max() / fields)
        throw std::invalid_argument("Verification buffer exceeds MPI_Gatherv count range");
    MeshBlock block(mesh, MPI_COMM_WORLD);
    LocalDifferenceSystem system(block);
    LocalGridFunction v(block), av(block), z(block);
    const int nx = block.x.ownedCount(), ny = block.y.ownedCount();
    const int x = block.x.firstOwnedNode(), y = block.y.firstOwnedNode();
    const int rectangle[] = {x, y, nx, ny};
    std::vector<int> rectangles(rank == 0 ? 4 * size : 0);
    MPI_Gather(rectangle, 4, MPI_INT, rectangles.data(), 4, MPI_INT, 0, MPI_COMM_WORLD);
    std::vector<double> local(nx * ny * fields), gathered;
    std::vector<int> counts, offsets;
    if (rank == 0) {
        int total = 0;
        for (int r = 0; r < size; ++r) {
            offsets.push_back(total);
            counts.push_back(fields * rectangles[4*r+2] * rectangles[4*r+3]);
            total += counts.back();
        }
        gathered.resize(total);
    }
    int badFaces = 0;
    Errors errors;
    for (int pass = 0; pass < 2; ++pass) {
        const double poison = std::numeric_limits<double>::quiet_NaN();
        for (int i = 0; i <= nx + 1; ++i) {
            for (int j = 0; j <= ny + 1; ++j) {
                v(i, j) = (i >= 1 && i <= nx && j >= 1 && j <= ny)
                    ? testValue(mesh, x+i-1, y+j-1, pass) : poison;
                av(i, j) = z(i, j) = poison;
            }
        }
        part2::applyOperator(block, system, v, av);
        part2::measureResidual(block, system, v, v, z);
        for (int i = 1; i <= nx; ++i) {
            badFaces += v(i, 0) != testValue(mesh, x+i-1, y-1, pass);
            badFaces += v(i, ny+1) != testValue(mesh, x+i-1, y+ny, pass);
        }
        for (int j = 1; j <= ny; ++j) {
            badFaces += v(0, j) != testValue(mesh, x-1, y+j-1, pass);
            badFaces += v(nx+1, j) != testValue(mesh, x+nx, y+j-1, pass);
        }
        std::size_t k = 0;
        for (int i = 1; i <= nx; ++i) {
            for (int j = 1; j <= ny; ++j) {
                local[k++] = system.diagonal(i, j);
                local[k++] = system.rightHandSide(i, j);
                local[k++] = av(i, j);
                local[k++] = z(i, j);
            }
        }
        MPI_Gatherv(local.data(), static_cast<int>(local.size()), MPI_DOUBLE, gathered.data(),
                    counts.data(), offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank == 0) checkGathered(mesh, pass, rectangles, gathered, errors);
    }
    int totalBadFaces = 0;
    MPI_Reduce(&badFaces, &totalBadFaces, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    int passed = 0;
    if (rank == 0) {
        passed = errors.passed && totalBadFaces == 0;
        std::cout << (passed ? "PASS" : "FAIL") << " " << mesh.M << "x" << mesh.N
                  << " ranks=" << size << " grid=" << block.grid.x << "x" << block.grid.y
                  << " owned=" << mesh.innerNodeCount() << " halo_errors=" << totalBadFaces
                  << std::setprecision(5) << " max_abs(diag,rhs,Av,z)=";
        for (double e : errors.largest) std::cout << ' ' << e;
        std::cout << std::endl;
    }
    MPI_Bcast(&passed, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return passed != 0;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int status = 1;
    try {
        if (argc != 3) throw std::invalid_argument("Usage: check_operator M N");
        part2::RectangleMesh mesh(part2::readIntervalCount(argv[1]), part2::readIntervalCount(argv[2]));
        status = run(mesh, rank, size) ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << ": " << e.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    MPI_Finalize();
    return status;
}
