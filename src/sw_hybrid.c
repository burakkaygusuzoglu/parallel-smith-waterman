/* Part D2 - MPI + OpenMP hybrid: the pipeline of sw_mpi.c, but every block is
 * computed by the threads of the rank: tiles are tasks (tile_tasks), or with a 6th
 * argument the wavefront with barriers of Part A (tile_wavefront)
 * usage: OMP_NUM_THREADS=t mpirun -np P ./sw_hybrid N M ID [Bh] [T] [barriers]
 *
 * Rank r owns a strip of columns. For every block of Bh rows it receives the last
 * column of rank r-1, computes its block, and sends its own last column to r+1.
 * Message: Bh + 1 integers = the corner H[i0-1][first-1] and then Bh values. */
#include "mpi_common.h"
#include "tile.h"

int main(int argc, char **argv) {
    int rank, P;
    int provided;
    /* FUNNELED: only the main thread calls MPI, outside the parallel region */
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    Params p = parse_args(argc, argv);
    int N = p.N;
    int Bh = int_arg(argc, argv, 4, 4096);
    int T  = int_arg(argc, argv, 5, 512);
    int barriers = argc > 6;                        /* first version, kept for comparison */
    if (Bh > N) Bh = N;

    int first, last;
    my_columns(p.M, P, rank, &first, &last);
    int W = last - first + 1;                       /* columns of this rank */

    /* only the needed part of B; B[j] and row[j] use the local column j = 1..W */
    char *A = xmalloc(N + 1), *B = xmalloc(W + 1);
    for (int k = 1; k <= N; k++) A[k] = seq_char(2 * p.seed, k);
    for (int k = 1; k <= W; k++) B[k] = seq_char(2 * p.seed + 1, first + k - 1);
    int *row = xmalloc((W + 1) * sizeof(int));
    int *msg = xmalloc((Bh + 1) * sizeof(int));     /* msg[0] = corner, msg[1..] = column */
    int *corner_of = xmalloc((Bh / T + 1) * sizeof(int));
    int threads = omp_get_max_threads();
    ThreadResult *results = xmalloc(threads * sizeof(ThreadResult));
    for (int t = 0; t < threads; t++) results[t].r = empty_result();

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int i0 = 1; i0 <= N; i0 += Bh) {
        int h = N - i0 + 1 < Bh ? N - i0 + 1 : Bh;  /* the last block can be shorter */

        if (rank > 0)
            MPI_Recv(msg, h + 1, MPI_INT, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        else
            for (int k = 0; k <= h; k++) msg[k] = 0;   /* column 0 of the table */

        int corner = msg[0];
        if (W > 0) msg[0] = row[W];                 /* corner for rank r+1, before row[] changes */
        /* inside the block rows are 1..h, so msg[i] is col[i] and A is shifted */
        if (W > 0 && barriers) {
            #pragma omp parallel
            tile_wavefront(&p, A + i0 - 1, B, 1, h, 1, W, T, row, msg, corner,
                           i0 - 1, corner_of, &results[omp_get_thread_num()].r);
        } else if (W > 0) {
            #pragma omp parallel
            #pragma omp single
            tile_tasks(&p, A + i0 - 1, B, 1, h, 1, W, T, row, msg, corner,
                       i0 - 1, corner_of, results);
        }

        if (rank < P - 1)
            MPI_Send(msg, h + 1, MPI_INT, rank + 1, 0, MPI_COMM_WORLD);
    }
    Result mine = empty_result();
    for (int t = 0; t < threads; t++) merge(&mine, &results[t].r);
    if (mine.best > 0) mine.j += first - 1;         /* local -> global column */
    Result total = reduce_result(mine);
    double t1 = MPI_Wtime();

    double t = t1 - t0, tmax;                       /* the slowest rank counts */
    MPI_Reduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) print_result(total, tmax);

    free(A); free(B); free(row); free(msg); free(corner_of); free(results);
    MPI_Finalize();
    return 0;
}
