#pragma once

#include "part1_common.hpp"
#include <mpi.h>
#include <memory>

namespace {

// For two ranks, cut perpendicular to the longer axis. The interface node
// belongs to rank 1, as in part2. On equal axes the cut is along y.
struct Block {
    int rank, ranks;
    int firstI, firstJ, nx, ny;
    bool splitX;

    Block(const RectangleMesh& mesh, int rank, int ranks)
        : rank(rank), ranks(ranks), firstI(1), firstJ(1), nx(mesh.M - 1),
          ny(mesh.N - 1), splitX(mesh.M > mesh.N) {
        if (ranks == 1) return;
        if (ranks != 2) throw invalid_argument("Use one or two MPI ranks");
        int intervals = splitX ? mesh.M : mesh.N;
        if (intervals < 3) throw invalid_argument("Two ranks need at least two interior nodes");
        int cut = intervals / 2 + intervals % 2;
        int& first = splitX ? firstI : firstJ;
        int& length = splitX ? nx : ny;
        first = rank == 0 ? 1 : cut;
        length = (rank == 0 ? cut : intervals) - first;
    }

    long long stride() const { return ny + 2LL; }
    long long count() const { return (nx + 2LL) * stride(); }
    long long index(int i, int j) const { return i * stride() + j; }
    int faceSize() const { return ranks == 1 ? 0 : (splitX ? ny : nx); }
    long long faceStart(bool ghost) const {
        int edge = rank == 0 ? (splitX ? nx : ny) : 1;
        if (ghost) edge += rank == 0 ? 1 : -1;
        return splitX ? index(edge, 1) : index(1, edge);
    }
};

MPI_Datatype interiorType(const Block& block, long long stride) {
    MPI_Datatype interior;
    MPI_Type_create_hvector(block.nx, block.ny, static_cast<MPI_Aint>(stride) * sizeof(double),
                            MPI_DOUBLE, &interior);
    MPI_Type_commit(&interior);
    return interior;
}

std::unique_ptr<GridFunction> gatherSolution(const RectangleMesh& mesh, const Block& block,
                                              const vector<double>& local) {
    std::unique_ptr<GridFunction> field;
    if (block.rank == 0) {
        field.reset(new GridFunction(mesh));
        for (int i = 0; i < block.nx; ++i)
            copy_n(local.data() + block.index(i + 1, 1), block.ny,
                   &(*field)(block.firstI + i, block.firstJ));
        if (block.ranks == 2) {
            Block other(mesh, 1, 2);
            MPI_Datatype interior = interiorType(other, field->rowLength);
            MPI_Recv(&(*field)(other.firstI, other.firstJ), 1, interior, 1, 1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Type_free(&interior);
        }
    } else {
        MPI_Datatype interior = interiorType(block, block.stride());
        MPI_Send(local.data() + block.index(1, 1), 1, interior, 0, 1, MPI_COMM_WORLD);
        MPI_Type_free(&interior);
    }
    return field;
}

} // namespace
