/* Part C.1 - naive CUDA: one kernel launch per anti-diagonal, one thread per cell
 * usage: ./sw_cuda_naive N M ID
 * Buffers are the same as in sw_omp_diag.c, but in global memory of the GPU. */
#include "cuda_common.h"

#define BLOCK 256

__global__ void diagonal(const char *A, const char *B, int d, int lo, int hi,
                         int *d0, const int *d1, const int *d2,
                         int match, int mismatch, int gap, GpuResult *res) {
    __shared__ uint32_t block_sum;
    __shared__ u64 block_key;
    if (threadIdx.x == 0) { block_sum = 0; block_key = 0; }
    __syncthreads();

    int i = lo + blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= hi) {
        int j = d - i;
        int h = cell(d2[i-1], d1[i-1], d1[i], A[i], B[j], match, mismatch, gap);
        d0[i] = h;
        if (h > 0) {
            atomicAdd(&block_sum, (uint32_t)h);          /* block-level reduction */
            atomicMax(&block_key, make_key(h, i, j));
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {                              /* one global update per block */
        if (block_sum) atomicAdd(&res->checksum, block_sum);
        if (block_key > res->key) atomicMax(&res->key, block_key);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        d0[0] = 0;                                       /* border cell H[0][d] */
        if (hi == d - 1) d0[d] = 0;                      /* border cell H[d][0] */
    }
}

int main(int argc, char **argv) {
    Params p = parse_args(argc, argv);
    int N = p.N, M = p.M;
    check_limits(p);
    char *A = gpu_sequence(2 * p.seed, N, N);
    char *B = gpu_sequence(2 * p.seed + 1, M, M);
    int *d0 = gpu_zeros(N + 2), *d1 = gpu_zeros(N + 2), *d2 = gpu_zeros(N + 2);
    GpuResult *res = gpu_result();
    report_memory((size_t)N + M + 2 + 3 * (N + 2) * sizeof(int) + sizeof(GpuResult));

    Timer t;
    timer_start(&t);
    for (int d = 2; d <= N + M; d++) {                   /* N + M - 1 launches */
        int lo = d - M > 1 ? d - M : 1;
        int hi = d - 1 < N ? d - 1 : N;
        diagonal<<<(hi - lo) / BLOCK + 1, BLOCK>>>(A, B, d, lo, hi, d0, d1, d2,
                                                  p.match, p.mismatch, p.gap, res);
        int *tmp = d2; d2 = d1; d1 = d0; d0 = tmp;
    }
    double sec = timer_stop(&t);
    print_result(read_result(res), sec);
    return 0;
}
