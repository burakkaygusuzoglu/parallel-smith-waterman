# CE-403 Term Project: Parallel Smith-Waterman

Burak Kaygusuzoğlu

Local sequence alignment score of two generated DNA sequences, computed sequentially and
with OpenMP, MPI, CUDA and MPI + OpenMP. Every program prints one line:
`best=<score> i=<row> j=<col> checksum=<value> time=<seconds>`

## Setup (Ubuntu 24.04 or WSL2)

    ./setup_wsl.sh     # gcc, Open MPI, matplotlib, nvcc
    source env.sh      # adds nvcc to PATH
    make               # CPU versions
    make cuda          # GPU versions
    make test          # correctness tests

## Programs

| Part | Source | Run |
|---|---|---|
| A.1 sequential | `src/sw_seq.c` | `bin/sw_seq N M ID` |
| A.2 OpenMP, anti-diagonal | `src/sw_omp_diag.c` | `OMP_NUM_THREADS=8 bin/sw_omp_diag N M ID` |
| A.3 OpenMP, tiled | `src/sw_omp_tiled.c` | `OMP_NUM_THREADS=8 bin/sw_omp_tiled N M ID [T]` |
| B.1 ping-pong | `src/pingpong.c` | `mpirun -np 2 bin/pingpong` |
| B.2-3 MPI pipeline | `src/sw_mpi.c` | `mpirun -np 4 bin/sw_mpi N M ID [Bh]` |
| C.1 CUDA naive | `src/sw_cuda_naive.cu` | `bin/sw_cuda_naive N M ID` |
| C.2 CUDA tiled | `src/sw_cuda_tiled.cu` | `bin/sw_cuda_tiled N M ID [T]` |
| C.3 CUDA optimized | `src/sw_cuda_opt.cu` | `bin/sw_cuda_opt N M ID [threads] [W]` |
| D2 MPI + OpenMP | `src/sw_hybrid.c` | `OMP_NUM_THREADS=4 mpirun -np 2 bin/sw_hybrid N M ID [Bh] [T] [barriers]` |

`ID` is the personal ID; the seed and the scoring parameters are computed from it.
Shared code: `common.h` (generator, recurrence, tie-break), `tile.h` (one tile and the tile
wavefront), `mpi_common.h` (column decomposition, reduction), `cuda_common.h` (GPU helpers).

## Reproducing the measurements

    ./run_all.sh              # everything, for personal ID 1007418
    ./run_all.sh omp plots    # only some parts
    ID=0 ./run_all.sh         # another ID

Raw output goes to `logs/`, plots and the summary table to `plots/`. Each configuration
runs 5 times and the median is used.

## Tests

`make test` compares best, i, j and checksum of every version with the public results and,
for random sizes and IDs, with a program that stores the whole table (`tests/full_table.c`).
On a machine without a GPU, `tests/build_emu.sh` and `EMU=1 tests/run_tests.sh` check the
logic of the kernels with a small CPU emulator.

`report/CE403_Report_Burak_Kaygusuzoglu.pdf` is the report, with the AI-usage statement in its appendix.
