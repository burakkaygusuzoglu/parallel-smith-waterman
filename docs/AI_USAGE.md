# AI-usage statement (DRAFT: read, correct and complete before submitting)

**Tool:** Claude (Anthropic).

**Used for:** writing the source code of Parts A-D, the correctness tests, the measurement
and plotting scripts, the README and the first draft of the report, and for explaining the
algorithm. The tool also ran the CPU tests on my laptop and made the first commits for me.

**Done by me:** [the measurements on my hardware, the GPU runs, changes to the code, ...]

**Example where the tool was wrong or misleading:** The first tiled OpenMP version written by
the tool was correct but about two times slower than the anti-diagonal version on my laptop
(6.2 s against 3.2 s for N = M = 60,000 with one thread), although it was meant to be the
faster one. A timing run showed the problem: inside a row every cell waits for its left
neighbour, so the compiler could not use SIMD instructions. Splitting the row computation into
three passes fixed it (commit "Compute each row in passes so that the baseline uses SIMD").
[The tool found this itself during testing. Replace it with an example that you noticed.]
