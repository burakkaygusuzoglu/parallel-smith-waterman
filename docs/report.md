# Parallel Local Sequence Alignment with OpenMP, MPI and CUDA

Burak Kaygusuzoğlu, CE-403 Term Project

> DRAFT. Everything marked [TODO] needs the measurements in `logs/`.

## 1. Problem and correctness

The Smith-Waterman table H has N x M cells. Each cell needs its left, upper and upper-left
neighbours, so a loop over rows or columns cannot run in parallel directly. Cells with the same
i + j do not depend on each other: this is the wavefront.

Every version stores only borders or a few rows and diagonals, O(N + M) memory. Every version is
tested against the public results and, for random sizes and IDs, against a program that stores
the full table. The tests compare the best score, its position and the checksum.

**Tie-break.** Results are compared with the order "larger value, then smaller i, then smaller j".
This is a total order, so partial results can be merged in any order and always give the first
maximum in row-major order.

Personal parameters: ID k = 1007418, seed = 1000k + 17 = 1007418017, k mod 8 = 2, so match = 2,
mismatch = -2, gap = -4.

## 2. Hardware and method

[TODO: from logs/hardware.log]. Each value is the median of 5 runs. Baseline of every speedup:
the sequential program with the same compiler flags.

## 3. Part A: sequential and OpenMP

**Sequential.** Two row buffers. A row is computed in three passes: (1) the diagonal and upper
neighbours, which are in a finished row and can use SIMD instructions; (2) the left neighbour,
which is serial; (3) the checksum and the maximum, SIMD again.

**Anti-diagonal.** The threads share the cells of one diagonal with `omp for`. Three diagonal
buffers are indexed by the row i. Each thread swaps its own pointers to them, so one barrier per
diagonal is enough: N + M - 1, about 200,000 barriers for N = M = 100,000.

**Tiled.** One thread computes a whole T x T tile, and the wavefront runs over tiles. Only the
bottom edge `row[]`, the right edge `col[]` and one corner per tile row are stored. The number of
barriers is only about (N + M) / T, about 200 for T = 1024.

Expected reasons for the difference:

- *Synchronization:* about T times fewer barriers.
- *Cache:* a tile reuses T values of `row[]`, which stay in the L1 or L2 cache. A long diagonal walks
  through three buffers and both sequences.
- *Load balance:* at the start and the end there are fewer tiles than threads. Larger tiles make
  this phase longer, so T is a compromise. Tiles are given out dynamically, which also helps when
  the CPU has fast and slow cores.

[TODO: plots 1 and 1b, best T, speedups, discussion]

## 4. Part B: MPI

**Ping-pong.** T(n) = alpha + beta n is fitted by minimising the relative error, because the times
cover several orders of magnitude. [TODO: plot 2, alpha, beta]

**Pipeline.** Rank r owns about M / P consecutive columns. For each block of Bh rows it receives
Bh + 1 integers from rank r - 1 (the corner and the last column), computes the block and sends its
own last column to rank r + 1.

**Global result.** The checksum uses `MPI_Reduce` with `MPI_SUM` on `uint32_t`, which is modulo
2^32. `MPI_MAXLOC` keeps one index only and cannot compare (i, j) in row-major order. A user-defined
operation on the triple (best, i, j) applies the total order of Section 1. It is associative and
commutative, so the result does not depend on the reduction tree.

**Performance model.** One stage is one block: computing Bh * M / P cells and sending one message
of 4(Bh + 1) bytes:

    t_stage = Bh * (M / P) * t_c + alpha + 4 beta (Bh + 1)

The last rank starts after P - 1 stages and then computes N / Bh blocks:

    T(Bh) = (N / Bh + P - 1) * t_stage

The terms that depend on Bh are

    N (alpha + 4 beta) / Bh   +   (P - 1) * Bh * (M t_c / P + 4 beta)

The first falls with Bh (fewer messages), the second grows (longer start of the pipeline).
Setting the derivative to zero gives

    Bh* = sqrt( N (alpha + 4 beta) / ((P - 1) (M t_c / P + 4 beta)) )

[TODO: plot 3, table, predicted and measured optimum, explanation of the differences. Candidates:
the ranks share caches, memory bandwidth and power limit, so t_c is larger than in the sequential
run; fast and slow cores, where the slowest rank sets the speed of the pipeline]

**Scaling.** [TODO: plot 4, table]

## 5. Part C: CUDA

**Naive.** One launch per diagonal: N + M - 1 = 199,999 launches for N = M = 100,000. The average
diagonal has only about 50,000 cells, so the launch overhead is paid for very little work, and all
values go through global memory.

**Tiled.** One block per tile and one launch per tile diagonal. Thread t computes row t, and in step
s column s - t. Three diagonals are kept in shared memory, with one `__syncthreads()` per step. A
tile needs 2T - 1 steps for T^2 cells, so on average only about half of the threads have work.

**Optimized.** (1) Every thread computes 8 rows, so one synchronization pays for 8 times more cells.
(2) The left and diagonal neighbours stay in registers. (3) Tiles are wider than the number of
threads t: the share of busy threads is W / (W + t - 1), 94% for W = 1024 and t = 64. (4) The top edge
and the characters are copied to shared memory once per tile.

**Result on the GPU.** Each block adds its checksum with one atomic operation. The best cell is packed
into 64 bits, `best | (max - i) | (max - j)`, so a single `atomicMax` also applies the tie-break. Only
16 bytes are copied to the host.

[TODO: plot 5, memory, profiler evidence, what limits the fastest kernel]

## 6. Part D2: MPI + OpenMP

The pipeline of Part B, where the threads of a rank compute each block with the tile wavefront of
Part A. Fewer ranks mean a shorter pipeline and fewer messages, but the threads need barriers inside
every block. MPI is called only by the main thread (`MPI_THREAD_FUNNELED`).

[TODO: table with the same number of cores in every row, comparison with pure MPI]

## 7. Summary and limits

[TODO: summary table (6) from plots/summary.md and discussion]
