MPICXX ?= mpicxx
MPIEXEC ?= mpiexec
PYTHON ?= python3
CXXFLAGS ?= -O2 -std=c++11 -Wall -Wextra -Wpedantic
BUILD ?= ../.build
COMMON = ../part1/part1_common.cpp

.PHONY: all check
all: $(BUILD)/part2_mpi

$(BUILD):
	mkdir -p "$@"

$(BUILD)/part2_mpi: part2_mpi.cpp ../part1/cpu_run.hpp | $(BUILD)
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) $< -o "$@"

$(BUILD)/check_layout: tests/check_layout.cpp part2_mpi.cpp ../part1/cpu_run.hpp | $(BUILD)
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) $< -o "$@"

$(BUILD)/check_operator: tests/check_operator.cpp part2_mpi.cpp $(COMMON) ../part1/part1_common.hpp ../part1/cpu_run.hpp | $(BUILD)
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) -Wno-unknown-pragmas $< $(COMMON) -o "$@"

check: all $(BUILD)/check_layout $(BUILD)/check_operator
	$(BUILD)/check_layout
	$(MPIEXEC) -n 1 $(BUILD)/check_operator 80 80
	$(MPIEXEC) -n 2 $(BUILD)/check_operator 80 80
	$(MPIEXEC) -n 4 $(BUILD)/check_operator 80 80
	$(MPIEXEC) -n 4 $(BUILD)/check_operator 23 31
	$(MPIEXEC) -n 2 $(BUILD)/check_operator 31 23
	$(MPIEXEC) -n 1 $(BUILD)/check_operator 2 2
	$(MPIEXEC) -n 4 $(BUILD)/check_operator 3 3
	@set -e; for p in 1 2 4; do \
		out="$(BUILD)/mpi-80-80-p$$p"; \
		$(MPIEXEC) -n $$p $(BUILD)/part2_mpi 80 80 1e-8 "$$out.dat" > "$$out.log"; \
		$(PYTHON) tests/check_solution.py ../results/reference-80x80/seq-80-80 "$$out" $$p; \
	done
