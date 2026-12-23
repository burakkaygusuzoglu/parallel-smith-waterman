# make         -> CPU versions (sequential, OpenMP, MPI, hybrid)
# make cuda    -> GPU versions (needs nvcc)
# make test    -> check every built version for correctness
CC     = gcc
MPICC  = mpicc
NVCC   = nvcc
CFLAGS = -O3 -march=native -fopenmp-simd -std=gnu11 -Wall -Wextra -Wno-unused-parameter -Wno-unknown-pragmas
NVFLAGS = -O3

# only programs whose source file exists are built
CPU = $(patsubst src/%.c,bin/%,$(wildcard src/*.c)) bin/full_table
GPU = $(patsubst src/%.cu,bin/%,$(wildcard src/*.cu))

.PHONY: all cuda test clean
all: $(CPU)
cuda: $(GPU)

bin:
	mkdir -p bin
bin/sw_seq bin/sw_omp_diag bin/sw_omp_tiled: bin/%: src/%.c $(wildcard src/*.h) | bin
	$(CC) $(CFLAGS) -fopenmp $< -o $@
bin/pingpong bin/sw_mpi: bin/%: src/%.c $(wildcard src/*.h) | bin
	$(MPICC) $(CFLAGS) $< -o $@
bin/sw_hybrid: src/sw_hybrid.c $(wildcard src/*.h) | bin
	$(MPICC) $(CFLAGS) -fopenmp $< -o $@
bin/full_table: tests/full_table.c src/common.h | bin
	$(CC) $(CFLAGS) $< -o $@
bin/sw_cuda_%: src/sw_cuda_%.cu src/cuda_common.h src/common.h | bin
	$(NVCC) $(NVFLAGS) $< -o $@

test:
	bash tests/run_tests.sh
clean:
	rm -rf bin
