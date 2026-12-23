/* Part A.1 - sequential Smith-Waterman, row by row, two row buffers: O(M) memory
 * usage: ./sw_seq N M ID
 *
 * A row is computed in simple passes, so that the compiler can use SIMD instructions:
 *   1. diagonal and upper neighbour: both are in the finished row above, so many cells
 *      are computed by one instruction
 *   2. left neighbour: every cell waits for the previous one, so this pass is serial
 *   3. checksum and maximum of the row (SIMD again) */
#include <omp.h>
#include "common.h"

int main(int argc, char **argv) {
    Params p = parse_args(argc, argv);
    int N = p.N, M = p.M;
    const int match = p.match, mismatch = p.mismatch, gap = p.gap;

    char *A = xmalloc(N + 1), *B = xmalloc(M + 1);
    for (int k = 1; k <= N; k++) A[k] = seq_char(2 * p.seed, k);
    for (int k = 1; k <= M; k++) B[k] = seq_char(2 * p.seed + 1, k);

    int *prev = xmalloc((M + 1) * sizeof(int));  /* row i-1 */
    int *cur  = xmalloc((M + 1) * sizeof(int));  /* row i   */
    Result r = empty_result();

    double t0 = omp_get_wtime();
    for (int i = 1; i <= N; i++) {
        const char a = A[i];
        for (int j = 1; j <= M; j++) {
            int h = prev[j-1] + (a == B[j] ? match : mismatch);
            int up = prev[j] + gap;
            h = h > up ? h : up;
            cur[j] = h > 0 ? h : 0;
        }
        int left = 0;                            /* H[i][0] */
        for (int j = 1; j <= M; j++) {
            left = left + gap > cur[j] ? left + gap : cur[j];
            cur[j] = left;
        }
        uint32_t sum = 0;
        int max = 0;
        #pragma omp simd reduction(+:sum) reduction(max:max)
        for (int j = 1; j <= M; j++) {
            sum += (uint32_t)cur[j];
            max = cur[j] > max ? cur[j] : max;
        }
        r.checksum += sum;
        if (max > r.best) {                      /* ">" keeps the first row, */
            int j = 1;
            while (cur[j] != max) j++;           /* and this finds the first column */
            r.best = max; r.i = i; r.j = j;
        }
        int *tmp = prev; prev = cur; cur = tmp;
    }
    double t1 = omp_get_wtime();

    print_result(r, t1 - t0);
    free(A); free(B); free(prev); free(cur);
    return 0;
}
