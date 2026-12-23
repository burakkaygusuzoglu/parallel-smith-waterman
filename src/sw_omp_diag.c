/* Part A.2 - OpenMP over anti-diagonals, three diagonal buffers: O(N) memory
 * usage: OMP_NUM_THREADS=8 ./sw_omp_diag N M ID
 *
 * Diagonal d holds the cells with i + j = d. A buffer is indexed by the row i:
 *   left  H[i][j-1]   is on diagonal d-1, index i
 *   up    H[i-1][j]   is on diagonal d-1, index i-1
 *   diag  H[i-1][j-1] is on diagonal d-2, index i-1 */
#include <omp.h>
#include "common.h"

int main(int argc, char **argv) {
    Params p = parse_args(argc, argv);
    int N = p.N, M = p.M;

    char *A = xmalloc(N + 1), *B = xmalloc(M + 1);
    for (int k = 1; k <= N; k++) A[k] = seq_char(2 * p.seed, k);
    for (int k = 1; k <= M; k++) B[k] = seq_char(2 * p.seed + 1, k);

    int *d0 = xmalloc((N + 2) * sizeof(int));  /* diagonal d   */
    int *d1 = xmalloc((N + 2) * sizeof(int));  /* diagonal d-1 */
    int *d2 = xmalloc((N + 2) * sizeof(int));  /* diagonal d-2 */
    Result total = empty_result();

    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        Result r = empty_result();              /* private to each thread */
        for (int d = 2; d <= N + M; d++) {
            int lo = d - M > 1 ? d - M : 1;     /* max(1, d-M) */
            int hi = d - 1 < N ? d - 1 : N;     /* min(N, d-1) */

            #pragma omp for schedule(static)
            for (int i = lo; i <= hi; i++) {
                int j = d - i;
                int h = cell(d2[i-1], d1[i-1], d1[i], A[i], B[j],
                             p.match, p.mismatch, p.gap);
                d0[i] = h;
                r.checksum += (uint32_t)h;
                if (h >= r.best && better(h, i, j, r.best, r.i, r.j)) {
                    r.best = h; r.i = i; r.j = j;
                }
            }   /* implicit barrier: the whole diagonal is finished */

            #pragma omp single
            {
                d0[0] = 0;                      /* border cell H[0][d] */
                if (d <= N) d0[d] = 0;          /* border cell H[d][0] */
                int *tmp = d2; d2 = d1; d1 = d0; d0 = tmp;
            }   /* implicit barrier: every thread sees the new buffers */
        }
        #pragma omp critical
        merge(&total, &r);
    }
    double t1 = omp_get_wtime();

    print_result(total, t1 - t0);
    free(A); free(B); free(d0); free(d1); free(d2);
    return 0;
}
