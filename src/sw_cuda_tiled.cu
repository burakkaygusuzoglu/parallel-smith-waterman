/* Part C.2 - tiled CUDA: one block per T x T tile, one launch per tile diagonal
 * usage: ./sw_cuda_tiled N M ID [T]      (T = threads per block, 2..1024)
 *
 * Inside the tile, thread t computes row t. In step s it computes column s - t, so
 * all threads are on one anti-diagonal. Three diagonals are kept in shared memory;
 * only the tile borders (row, col, corner_of) are in global memory. */
#include "cuda_common.h"

#define MAXT 1024

__global__ void tile_diagonal(const char *A, const char *B, int td, int lo, int T,
                              int N, int M, int *row, int *col, int *corner_of,
                              int match, int mismatch, int gap, GpuResult *res) {
    __shared__ int diag[3][MAXT];         /* diag[s % 3][t] = value of thread t in step s */
    __shared__ uint32_t block_sum;
    int t  = threadIdx.x;
    int ti = lo + blockIdx.x, tj = td - ti;
    int i0 = ti * T + 1, j0 = tj * T + 1; /* first row and column of the tile */
    int i  = i0 + t;                      /* the row of this thread */

    int left_edge   = col[i];                                   /* H[i][j0-1]   */
    int corner_edge = t == 0 ? corner_of[ti] : col[i - 1];      /* H[i-1][j0-1] */
    uint32_t sum = 0;
    u64 key = res->key;                   /* only better values are interesting */
    int bv = (int)(key >> 44);
    int old_corner = 0;
    if (t == 0) { block_sum = 0; old_corner = row[j0 + T - 1]; }
    __syncthreads();                      /* all borders are read before any is written */
    if (t == 0) corner_of[ti] = old_corner;   /* corner of the tile to the right */

    int last = left_edge;                 /* newest value of this row */
    for (int s = 0; s < 2 * T - 1; s++) {
        int c = s - t;                    /* column inside the tile */
        if (c >= 0 && c < T) {
            int j = j0 + c;
            int left = c == 0 ? left_edge : diag[(s + 2) % 3][t];
            int up, dg;
            if (t == 0) {                 /* top edge: from the tile above */
                up = row[j];
                dg = c == 0 ? corner_edge : row[j - 1];
            } else {
                up = diag[(s + 2) % 3][t - 1];
                dg = c == 0 ? corner_edge : diag[(s + 1) % 3][t - 1];
            }
            int h = cell(dg, up, left, A[i], B[j], match, mismatch, gap);
            diag[s % 3][t] = h;
            last = h;
            if (i <= N && j <= M) {       /* tiles at the border can be partly outside */
                sum += h;
                if (h >= bv) {
                    u64 k = make_key(h, i, j);
                    if (k > key) { key = k; bv = h; }
                }
            }
        }
        __syncthreads();
        /* The last thread stores the bottom edge, thread 0 reads the top edge in the
         * same row[] array. Column c is written in step c + T - 1, long after thread 0
         * needed it for the last time (step c + 1), except for T = 1. */
        if (t == T - 1 && c >= 0 && c < T) row[j0 + c] = last;
    }
    col[i] = last;                        /* right edge */

    atomicAdd(&block_sum, sum);           /* block-level reduction */
    if (key > res->key) atomicMax(&res->key, key);
    __syncthreads();
    if (t == 0) atomicAdd(&res->checksum, block_sum);
}

int main(int argc, char **argv) {
    Params p = parse_args(argc, argv);
    int T = int_arg(argc, argv, 4, 256);
    if (T < 2 || T > MAXT) { fprintf(stderr, "T must be 2..%d\n", MAXT); return 1; }
    check_limits(p);
    int rows = (p.N + T - 1) / T, cols = (p.M + T - 1) / T;     /* tiles */
    int PN = rows * T, PM = cols * T;                           /* padded sizes */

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
        tile_diagonal<<<hi - lo + 1, T>>>(A, B, td, lo, T, p.N, p.M, row, col, corner_of,
                                          p.match, p.mismatch, p.gap, res);
    }
    double sec = timer_stop(&t);
    print_result(read_result(res), sec);
    return 0;
}
