/* cuda_common.h - host helpers and the GPU result, used by the three CUDA versions */
#ifndef CUDA_COMMON_H
#define CUDA_COMMON_H
#include <cuda_runtime.h>
#include "common.h"

#define CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

typedef unsigned long long u64;

/* The triple (best, i, j) packed in 64 bits so that ONE atomicMax does the tie-break:
 *   20 bits best | 22 bits (MAXPOS - i) | 22 bits (MAXPOS - j)
 * A larger best gives a larger key; for equal best, a smaller i, then a smaller j. */
#define MAXPOS ((1 << 22) - 1)
HD static inline u64 make_key(int v, int i, int j) {
    return ((u64)v << 44) | ((u64)(MAXPOS - i) << 22) | (u64)(MAXPOS - j);
}

/* Lives in GPU memory; copied to the host once, at the end */
typedef struct { u64 key; uint32_t checksum; } GpuResult;

/* Fill seq[1..len] on the GPU; characters after len are padding */
__global__ void make_sequence(char *seq, uint32_t sid, int len) {
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (k <= len) seq[k] = seq_char(sid, k);
}

static void check_limits(Params p) {
    int shorter = p.N < p.M ? p.N : p.M;
    if (p.N > MAXPOS || p.M > MAXPOS || (long)shorter * p.match >= (1 << 20)) {
        fprintf(stderr, "sequence too long for the packed key\n");
        exit(1);
    }
}

static char *gpu_sequence(uint32_t sid, int len, int padded) {
    char *s;
    CHECK(cudaMalloc((void **)&s, padded + 1));
    CHECK(cudaMemset(s, 0, padded + 1));
    make_sequence<<<(len + 255) / 256, 256>>>(s, sid, len);
    CHECK(cudaGetLastError());
    return s;
}

static int *gpu_zeros(int n) {
    int *q;
    CHECK(cudaMalloc((void **)&q, n * sizeof(int)));
    CHECK(cudaMemset(q, 0, n * sizeof(int)));
    return q;
}

static GpuResult *gpu_result(void) {
    GpuResult r, *q;
    r.key = make_key(0, 1, 1);            /* answer if every cell is 0 */
    r.checksum = 0;
    CHECK(cudaMalloc((void **)&q, sizeof r));
    CHECK(cudaMemcpy(q, &r, sizeof r, cudaMemcpyHostToDevice));
    return q;
}

static Result read_result(GpuResult *q) {
    GpuResult g;
    Result r;
    CHECK(cudaMemcpy(&g, q, sizeof g, cudaMemcpyDeviceToHost));
    r.best = (int)(g.key >> 44);
    r.i = MAXPOS - (int)((g.key >> 22) & MAXPOS);
    r.j = MAXPOS - (int)(g.key & MAXPOS);
    r.checksum = g.checksum;
    return r;
}

/* Timing with CUDA events: from the first to the last kernel of the computation */
typedef struct { cudaEvent_t start, stop; } Timer;
static void timer_start(Timer *t) {
    CHECK(cudaEventCreate(&t->start));
    CHECK(cudaEventCreate(&t->stop));
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaEventRecord(t->start));
}
static double timer_stop(Timer *t) {
    float ms;
    CHECK(cudaGetLastError());            /* reports a failed kernel launch */
    CHECK(cudaEventRecord(t->stop));
    CHECK(cudaEventSynchronize(t->stop));
    CHECK(cudaEventElapsedTime(&ms, t->start, t->stop));
    return ms / 1000.0;
}

/* GPU memory used by this program, printed to stderr for the report */
static void report_memory(size_t bytes) {
    fprintf(stderr, "gpu_bytes=%zu\n", bytes);
}
#endif
