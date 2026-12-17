ARCH ?= sm_60
HOST_COMP ?= mpicc
NVCC ?= nvcc
CXXFLAGS ?= -O2 -std=c++11
NVCCFLAGS ?= -O2
MPIEXEC ?= mpiexec
PYTHON ?= python3
BUILD ?= ../.build/part4
PART1 ?= ../part1
REFERENCE_FIELD ?= ../results/reference-80x80/seq-80-80.dat

vpath %.hpp include
vpath %.cuh include

SEQ := $(BUILD)/part1_seq
PROBE := $(BUILD)/check_runtime-$(ARCH)
SOLVER := $(BUILD)/part4_gpu-$(ARCH)
RUN := $(BUILD)/seq-80-80
CUDA_FLAGS = $(NVCCFLAGS) -arch=$(ARCH) -ccbin $(HOST_COMP) -DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1

.PHONY: all one-gpu two-gpu reference check-gpu check-one-gpu check-two-gpu
all: $(SEQ) $(PROBE) $(SOLVER)
one-gpu two-gpu: $(SOLVER)

# Spectrum MPI's mpicc must use GCC to match the C++ ABI of part1_common.o.
$(SOLVER) $(PROBE): export OMPI_CC = gcc

$(BUILD):
	mkdir -p "$@"

$(BUILD)/part1_common.o: $(PART1)/part1_common.cpp $(PART1)/part1_common.hpp $(PART1)/cpu_run.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c "$<" -o "$@"

$(SEQ): $(PART1)/part1_seq.cpp $(PART1)/part1_common.hpp $(BUILD)/part1_common.o | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) "$<" "$(BUILD)/part1_common.o" -o "$@"

$(PROBE): tests/check_runtime.cu | $(BUILD)
	$(NVCC) $(CUDA_FLAGS) "$<" -o "$@"

$(SOLVER): part4_gpu.cu pcg_kernels.cuh mpi_block.hpp gpu_timings.hpp $(PART1)/part1_common.hpp $(BUILD)/part1_common.o | $(BUILD)
	$(NVCC) $(CUDA_FLAGS) -std=c++11 -Iinclude -I"$(PART1)" "$<" "$(BUILD)/part1_common.o" -lstdc++ -lm -o "$@"

reference: $(SEQ)
	"$(SEQ)" 80 80 1e-8 "$(RUN).dat" > "$(RUN).log"
	$(PYTHON) ../part2/tests/check_solution.py ../results/reference-80x80/seq-80-80 "$(RUN)"

check-gpu: $(PROBE)
	$(MPIEXEC) -n 1 "$(PROBE)"

check-one-gpu: $(SOLVER)
	$(MPIEXEC) -n 1 "$(SOLVER)" --check "$(REFERENCE_FIELD)"

check-two-gpu: $(SOLVER)
	$(MPIEXEC) -n 2 "$(SOLVER)" --check "$(REFERENCE_FIELD)"
