#include <mpi.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

static void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        std::exit(EXIT_FAILURE);
    }
}

__global__ void doubleValues(double* values) {
    values[threadIdx.x] *= 2.0;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int processes = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    if (processes != 1) {
        std::fprintf(stderr, "Run this build check with one MPI process.\n");
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    checkCuda(cudaSetDevice(0), "select GPU");
    cudaDeviceProp device;
    checkCuda(cudaGetDeviceProperties(&device, 0), "read GPU properties");
    const int count = 32;
    double values[count];
    for (int i = 0; i < count; ++i) values[i] = i + 0.25;
    double* buffer = NULL;
    checkCuda(cudaMalloc(&buffer, sizeof(values)), "allocate GPU buffer");
    checkCuda(cudaMemcpy(buffer, values, sizeof(values), cudaMemcpyHostToDevice), "copy to GPU");
    doubleValues<<<1, count>>>(buffer);
    checkCuda(cudaGetLastError(), "launch kernel");
    checkCuda(cudaMemcpy(values, buffer, sizeof(values), cudaMemcpyDeviceToHost), "copy to CPU");
    checkCuda(cudaFree(buffer), "free GPU buffer");

    for (int i = 0; i < count; ++i) {
        if (values[i] != 2.0 * (i + 0.25)) {
            std::fprintf(stderr, "Incorrect kernel result at index %d: %.17g\n", i, values[i]);
            MPI_Finalize();
            return EXIT_FAILURE;
        }
    }
    std::printf("PASS MPI+CUDA: %s (cc %d.%d), 1 rank, %d FP64 values\n",
                device.name, device.major, device.minor, count);
    MPI_Finalize();
    return EXIT_SUCCESS;
}
