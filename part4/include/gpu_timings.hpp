#pragma once

#include <cuda_runtime.h>
#include <mpi.h>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
#define CUDA_CHECK(call) checkCuda((call), #call)

class GpuTimings {
public:
    enum Metric {
        Stencil, Subtract, Products, State, FinishSum, Step, Direction, Roundoff,
        Fill, HostToDevice, DeviceToHost, DeviceToDevice, Halo, Allreduce, Assemble, Gather,
        KernelsTotal, CopiesTotal, MpiPcgTotal, Count
    };

    explicit GpuTimings(bool enabled) : enabled(enabled), start(), stop(), elapsed{} {
        if (enabled) {
            CUDA_CHECK(cudaEventCreate(&start));
            try { CUDA_CHECK(cudaEventCreate(&stop)); }
            catch (...) { cudaEventDestroy(start); throw; }
        }
    }
    ~GpuTimings() {
        if (enabled) {
            cudaEventDestroy(stop);
            cudaEventDestroy(start);
        }
    }
    GpuTimings(const GpuTimings&) = delete;
    GpuTimings& operator=(const GpuTimings&) = delete;

    template<class Launch>
    void kernel(Metric id, Launch launch) {
        if (enabled) CUDA_CHECK(cudaEventRecord(start));
        launch();
        CUDA_CHECK(cudaGetLastError());
        if (enabled) {
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            elapsed[id] += 0.001 * ms;
        }
    }

    // Include host staging and wait for async D2D copies, pageable H2D, and memset.
    template<class Operation>
    void transfer(Metric id, Operation operation) {
        if (!enabled) { operation(); return; }
        double t = MPI_Wtime();
        operation();
        CUDA_CHECK(cudaDeviceSynchronize());
        elapsed[id] += MPI_Wtime() - t;
    }

    template<class Operation>
    void host(Metric id, Operation operation) {
        if (!enabled) { operation(); return; }
        double t = MPI_Wtime();
        operation();
        elapsed[id] += MPI_Wtime() - t;
    }

    void report(int rank) {
        if (!enabled) return;
        for (int i = Stencil; i <= Roundoff; ++i) elapsed[KernelsTotal] += elapsed[i];
        elapsed[CopiesTotal] = elapsed[HostToDevice] + elapsed[DeviceToHost] + elapsed[DeviceToDevice];
        elapsed[MpiPcgTotal] = elapsed[Halo] + elapsed[Allreduce];
        double maxima[Count];
        MPI_Reduce(elapsed, maxima, Count, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank != 0) return;
        const char* names[] = {
            "applyStencil", "subtractProduct", "directionProducts", "measureState", "finishSum",
            "takeStep", "updateDirection", "checkRoundoff", "cudaMemset", "H2D", "D2H", "D2D",
            "MPI_Sendrecv", "MPI_Allreduce", "CPU_buildSystemBlock", "gatherSolution",
            "kernels_total", "copies_total", "MPI_PCG_total"
        };
        static_assert(sizeof(names) / sizeof(*names) == Count, "Missing timing label");
        for (int i = 0; i < Count; ++i)
            std::cout << "PROFILE " << names[i] << " " << maxima[i] << '\n';
    }
private:
    bool enabled;
    cudaEvent_t start, stop;
    double elapsed[Count];
};

} // namespace
