#pragma once

namespace gpu {

struct Grid {
    long long count, stride;
    int m, n;
    double ax, ay;
    bool lowX, highX, lowY, highY;  // A neighbor supplies this exterior layer.
};

struct Sums {
    double first, second, third;
};

__device__ long long threadIndex() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}

__device__ int threadStride() {
    return gridDim.x * blockDim.x;
}

// Boundary terms for the physical Dirichlet data already belong to the RHS.
__global__ void applyStencil(Grid g, const double* diagonal, const double* v, double* av) {
    for (long long k = threadIndex(); k < g.count; k += threadStride()) {
        int i = k / g.stride, j = k % g.stride;
        double value = 0.0;
        if (i > 0 && i < g.m && j > 0 && j < g.n) {
            value = diagonal[k] * v[k];
            if (i > 1 || g.lowX) value -= g.ax * v[k - g.stride];
            if (i + 1 < g.m || g.highX) value -= g.ax * v[k + g.stride];
            if (j > 1 || g.lowY) value -= g.ay * v[k - 1];
            if (j + 1 < g.n || g.highY) value -= g.ay * v[k + 1];
        }
        av[k] = value;
    }
}

// Every lane participates, including the zero contributions in the last warp.
__device__ void writeWarpSum(Sums sum, Sums* totals) {
    for (int delta = 16; delta > 0; delta /= 2) {
        sum.first += __shfl_down_sync(0xffffffffu, sum.first, delta);
        sum.second += __shfl_down_sync(0xffffffffu, sum.second, delta);
        sum.third += __shfl_down_sync(0xffffffffu, sum.third, delta);
    }
    if (threadIdx.x % 32 == 0) totals[threadIndex() / 32] = sum;
}

__global__ void directionProducts(Grid g, const double* p, const double* ap, Sums* partial) {
    Sums sum = {};
    for (long long k = threadIndex(); k < g.count; k += threadStride()) {
        long long i = k / g.stride, j = k % g.stride;
        if (i == 0 || j == 0 || i == g.m || j == g.n) continue;
        sum.first += p[k] * ap[k];
        sum.second += p[k] * p[k];
    }
    writeWarpSum(sum, partial);
}

__global__ void measureState(long long count, const double* diagonal, const double* rhs,
                             const double* x, const double* r, double* z, Sums* partial) {
    Sums sum = {};
    for (long long k = threadIndex(); k < count; k += threadStride()) {
        if (diagonal[k] == 0.0) { // excludes physical boundaries and MPI ghost cells
            z[k] = 0.0;
            continue;
        }
        double zk = r[k] / diagonal[k];
        z[k] = zk;
        sum.first += r[k] * zk;
        sum.second += r[k] * r[k];
        sum.third += (rhs[k] + r[k]) * x[k];
    }
    writeWarpSum(sum, partial);
}

__global__ void finishSum(int count, const Sums* partial, Sums* result) {
    Sums sum = {};
    for (int k = threadIdx.x; k < count; k += 32) {
        sum.first += partial[k].first;
        sum.second += partial[k].second;
        sum.third += partial[k].third;
    }
    writeWarpSum(sum, result);
}

__global__ void takeStep(long long count, double alpha, const double* x, const double* p,
                         const double* ap, double* next, double* r) {
    for (long long k = threadIndex(); k < count; k += threadStride()) {
        next[k] = x[k] + alpha * p[k];
        r[k] -= alpha * ap[k];
    }
}

__global__ void updateDirection(long long count, double beta, const double* z, double* p) {
    for (long long k = threadIndex(); k < count; k += threadStride())
        p[k] = z[k] + beta * p[k];
}

__global__ void subtractProduct(long long count, const double* rhs, double* residual) {
    for (long long k = threadIndex(); k < count; k += threadStride())
        residual[k] = rhs[k] - residual[k];
}

__global__ void checkRoundoff(Grid g, const double* diagonal, const double* rhs,
                              const double* x, const double* r, int* inaccurate) {
    for (long long k = threadIndex(); k < g.count; k += threadStride()) {
        int i = k / g.stride, j = k % g.stride;
        if (i == 0 || j == 0 || i == g.m || j == g.n) continue;
        double scale = fabs(rhs[k]) + fabs(diagonal[k] * x[k])
            + g.ax * (fabs(x[k - g.stride]) + fabs(x[k + g.stride]))
            + g.ay * (fabs(x[k - 1]) + fabs(x[k + 1]));
        if (!isfinite(scale) || !isfinite(r[k]) || fabs(r[k]) > 32.0 * DBL_EPSILON * scale)
            atomicExch(inaccurate, 1);
    }
}

} // namespace gpu
