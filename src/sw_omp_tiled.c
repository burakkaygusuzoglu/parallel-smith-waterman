/* Part A.3 - OpenMP wavefront over T x T tiles: O(N + M) memory
 * usage: OMP_NUM_THREADS=8 ./sw_omp_tiled N M ID [T] */
#include <omp.h>
#include "tile.h"

int main(int argc, char **argv) {
    Params p = parse_args(argc, argv);
    int N = p.N, M = p.M;
    int T = int_arg(argc, argv, 4, 512);

    char *A = xmalloc(N + 1), *B = xmalloc(M + 1);
    for (int k = 1; k <= N; k++) A[k] = seq_char(2 * p.seed, k);
    for (int k = 1; k <= M; k++) B[k] = seq_char(2 * p.seed + 1, k);

    int *row = xmalloc((M + 1) * sizeof(int));        /* starts as H[0][j] = 0 */
    int *col = xmalloc((N + 1) * sizeof(int));        /* starts as H[i][0] = 0 */
    int *corner_of = xmalloc((N / T + 1) * sizeof(int));
    Result total = empty_result();

    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        Result r = empty_result();
        tile_wavefront(&p, A, B, 1, N, 1, M, T, row, col, 0, 0, corner_of, &r);
        #pragma omp critical
        merge(&total, &r);
    }
    double t1 = omp_get_wtime();

    print_result(total, t1 - t0);
    free(A); free(B); free(row); free(col); free(corner_of);
    return 0;
}
