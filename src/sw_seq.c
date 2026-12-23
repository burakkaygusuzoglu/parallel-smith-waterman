/* Part A.1 - sequential Smith-Waterman, row by row, two row buffers: O(M) memory
 * usage: ./sw_seq N M ID */
#include <omp.h>
#include "common.h"

int main(int argc, char **argv) {
    Params p = parse_args(argc, argv);
    int N = p.N, M = p.M;

    char *A = xmalloc(N + 1), *B = xmalloc(M + 1);
    for (int k = 1; k <= N; k++) A[k] = seq_char(2 * p.seed, k);
    for (int k = 1; k <= M; k++) B[k] = seq_char(2 * p.seed + 1, k);

    int *prev = xmalloc((M + 1) * sizeof(int));  /* row i-1 */
    int *cur  = xmalloc((M + 1) * sizeof(int));  /* row i   */
    Result r = empty_result();

    double t0 = omp_get_wtime();
    for (int i = 1; i <= N; i++) {
        for (int j = 1; j <= M; j++) {
            int h = cell(prev[j-1], prev[j], cur[j-1], A[i], B[j],
                         p.match, p.mismatch, p.gap);
            cur[j] = h;
            r.checksum += (uint32_t)h;
            /* we visit cells in row-major order, so ">" keeps the first maximum */
            if (h > r.best) { r.best = h; r.i = i; r.j = j; }
        }
        int *tmp = prev; prev = cur; cur = tmp;
    }
    double t1 = omp_get_wtime();

    print_result(r, t1 - t0);
    free(A); free(B); free(prev); free(cur);
    return 0;
}
