# AI-usage statement (DRAFT: read, correct and complete before submitting)

**Tool:** Claude (Anthropic).

**How we worked:** I worked with the tool step by step in a conversation. I gave it the assignment
and asked questions until I understood the algorithm: what Smith-Waterman computes, why a cell
waits for its left, upper and upper-left neighbours, and why the cells of one anti-diagonal can
run in parallel.

**What the tool did:** it wrote the source code of Parts A-D, the correctness tests, the
measurement and plotting scripts, the README and the first draft of the report. It also ran the
first CPU tests on my laptop and made the commits for me, at my request.

**What I did:**

- set up the environment on my laptop (WSL2, compilers, MPI, CUDA)
- ran the correctness tests of all versions, including the first run of the CUDA kernels on a
  real GPU (RTX 5070 Ti): 336 tests passed
- [ran all final measurements on my hardware: keep this line when the run has finished]
- [add after studying: code I changed myself, parameters I chose, parts of the report I wrote]

**Example where the tool was wrong or misleading:** The first tiled OpenMP version written by
the tool was correct but about two times slower than the anti-diagonal version on my laptop
(6.2 s against 3.2 s for N = M = 60,000 with one thread), although it was meant to be the
faster one. A timing run showed the problem: inside a row every cell waits for its left
neighbour, so the compiler could not use SIMD instructions. Splitting the row computation into
three passes fixed it (commit "Compute each row in passes so that the baseline uses SIMD").
[The tool found this itself during testing. Replace it with an example that you noticed.]
