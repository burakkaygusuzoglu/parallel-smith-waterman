/* Part C.3 - optimized CUDA
 * usage: ./sw_cuda_opt N M ID [threads] [W]     (tile = threads*K rows x W columns)
 *
 * Changes compared with sw_cuda_tiled.cu:
 *   1. every thread computes K rows, so one __syncthreads() pays for K times more cells
 *   2. left and diagonal neighbours stay in registers; shared memory only passes the
 *      bottom value of a thread to the thread below it
 *   3. the tile can be wider than the number of threads, so a smaller part of the steps
 *      is the start and end of the wavefront, when some threads have no work
 *   4. top edge and characters are copied to shared memory once per tile */
#include "cuda_common.h"

#ifndef K
#define K 8                               /* rows per thread */
#endif
#define MAXTHREADS 512
#define MAXW 2048

__global__ void tile_diagonal(const char *A, const char *B, int td, int lo, int W,
                              int N, int M, int *row, int *col, int *corner_of,
                              int match, int mismatch, int gap, GpuResult *res) {
    __shared__ int  pass[2][MAXTHREADS];  /* pass[s % 2][t] = bottom value of thread t in step s */
    __shared__ int  top[MAXW];            /* bottom edge of the tile above */
    __shared__ char bs[MAXW];             /* characters of B for this tile */
    __shared__ uint32_t block_sum;
    const int t = threadIdx.x, threads = blockDim.x;
    const int ti = lo + blockIdx.x, tj = td - ti;
    const int j0 = tj * W + 1;
    const int i0 = ti * threads * K + 1 + t * K;     /* first row of this thread */

    for (int c = t; c < W; c += threads) { top[c] = row[j0 + c]; bs[c] = B[j0 + c]; }

    int  left[K];                         /* values of the previous column (registers) */
    char a[K];
    for (int k = 0; k < K; k++) { left[k] = col[i0 + k]; a[k] = A[i0 + k]; }
    int dg0 = t == 0 ? corner_of[ti] : col[i0 - 1];  /* H[i0-1][j-1] */

    uint32_t sum = 0;
    u64 key = res->key;
    int bv = (int)(key >> 44);
    if (t == 0) block_sum = 0;
    __syncthreads();                      /* all borders are read before any is written */
    if (t == 0) corner_of[ti] = top[W - 1];

    const int steps = W + threads - 1;
    for (int s = 0; s < steps; s++) {
        int c = s - t;
        if (c >= 0 && c < W) {
            int j  = j0 + c;
            char b = bs[c];
            int up = t == 0 ? top[c] : pass[(s + 1) & 1][t - 1];   /* written in step s-1 */
            int dg = dg0;
            dg0 = up;                     /* the diagonal neighbour of the next column */
            for (int k = 0; k < K; k++) {
                int old = left[k];
                int h = cell(dg, up, old, a[k], b, match, mismatch, gap);
                dg = old;
                up = h;
                left[k] = h;
                if (i0 + k <= N && j <= M) {
                    sum += h;
                    if (h >= bv) {
                        u64 q = make_key(h, i0 + k, j);
                        if (q > key) { key = q; bv = h; }
                    }
                }
            }
            pass[s & 1][t] = up;
            if (t == threads - 1) row[j] = up;       /* bottom edge */
        }
        __syncthreads();
    }
    for (int k = 0; k < K; k++) col[i0 + k] = left[k];   /* right edge */

    atomicAdd(&block_sum, sum);
    if (key > res->key) atomicMax(&res->key, key);
    __syncthreads();
    if (t == 0) atomicAdd(&res->checksum, block_sum);
}

int main(int argc, char **argv) {
    Params p = parse_args(argc, argv);
    int threads = int_arg(argc, argv, 4, 64);
    int W       = int_arg(argc, argv, 5, 512);
    if (threads > MAXTHREADS || W > MAXW) {
        fprintf(stderr, "threads <= %d and W <= %d\n", MAXTHREADS, MAXW);
        return 1;
    }
    check_limits(p);
    int H = threads * K;                                        /* tile height */
    int rows = (p.N + H - 1) / H, cols = (p.M + W - 1) / W;     /* tiles */
    int PN = rows * H, PM = cols * W;                           /* padded sizes */

    char *A = gpu_sequence(2 * p.seed, p.N, PN);
    char *B = gpu_sequence(2 * p.seed + 1, p.M, PM);
    int *row = gpu_zeros(PM + 1), *col = gpu_zeros(PN + 1), *corner_of = gpu_zeros(rows);
    GpuResult *res = gpu_result();
    report_memory((size_t)PN + PM + 2 + (PM + PN + 2 + rows) * sizeof(int) + sizeof(GpuResult));

    Timer t;
    timer_start(&t);
    for (int td = 0; td <= rows + cols - 2; td++) {
        int lo = td - cols + 1 > 0 ? td - cols + 1 : 0;
        int hi = td < rows - 1 ? td : rows - 1;
        tile_diagonal<<<hi - lo + 1, threads>>>(A, B, td, lo, W, p.N, p.M, row, col, corner_of,
                                                p.match, p.mismatch, p.gap, res);
    }
    double sec = timer_stop(&t);
    print_result(read_result(res), sec);
    return 0;
}
