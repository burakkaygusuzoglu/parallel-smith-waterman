/* tile.h - the building block of the OpenMP-tiled, MPI and hybrid versions
 *
 * Only the borders between tiles are stored:
 *   row[j] = last computed value in column j (bottom edge of the tile above)
 *   col[i] = last computed value in row i    (right edge of the tile on the left) */
#ifndef TILE_H
#define TILE_H
#include "common.h"

/* Compute rows i0..i1, columns j0..j1. The best position is reported as (i + ioff, j).
 *   before: row[j] = H[i0-1][j],  col[i] = H[i][j0-1],  corner = H[i0-1][j0-1]
 *   after:  row[j] = H[i1][j],    col[i] = H[i][j1]
 *
 * Same three passes per row as in sw_seq.c, but row i overwrites row i-1 in row[].
 * Pass 1 goes from right to left because cell j still needs the OLD value row[j-1]. */
static void compute_tile(const Params *p, const char *A, const char *B,
                         int i0, int i1, int j0, int j1,
                         int *row, int *col, int corner, int ioff, Result *r) {
    const int match = p->match, mismatch = p->mismatch, gap = p->gap;
    if (j0 > j1) return;                 /* an MPI rank without columns */
    for (int i = i0; i <= i1; i++) {
        const char a = A[i];
        int left = col[i];               /* H[i][j0-1] */

        /* pass 1: diagonal and upper neighbour (SIMD) */
        for (int j = j1; j > j0; j--) {
            int h = row[j-1] + (a == B[j] ? match : mismatch);
            int up = row[j] + gap;
            h = h > up ? h : up;
            row[j] = h > 0 ? h : 0;
        }
        row[j0] = cell(corner, row[j0], left, a, B[j0], match, mismatch, gap);
        corner = left;                   /* corner of the next row */

        /* pass 2: left neighbour (serial) */
        for (int j = j0; j <= j1; j++) {
            left = left + gap > row[j] ? left + gap : row[j];
            row[j] = left;
        }
        col[i] = left;

        /* pass 3: checksum and maximum (SIMD) */
        uint32_t sum = 0;
        int max = 0;
        #pragma omp simd reduction(+:sum) reduction(max:max)
        for (int j = j0; j <= j1; j++) {
            sum += (uint32_t)row[j];
            max = row[j] > max ? row[j] : max;
        }
        r->checksum += sum;
        if (max > 0 && max >= r->best) {
            int j = j0;
            while (row[j] != max) j++;   /* first column with the maximum */
            if (better(max, i + ioff, j, r->best, r->i, r->j)) {
                r->best = max; r->i = i + ioff; r->j = j;
            }
        }
    }
}

/* Wavefront over T x T tiles of the region i0..i1, j0..j1. Must be called by all
 * threads of a parallel region; r is private to each thread.
 *
 * corner_of[ti] (shared) is the corner of the next tile in tile row ti. It must be
 * saved separately because row[] and col[] are overwritten by neighbour tiles. Each
 * tile row has one active tile at a time, so there is no race on corner_of[ti]. */
MAYBE_UNUSED static void tile_wavefront(const Params *p, const char *A, const char *B,
                           int i0, int i1, int j0, int j1, int T,
                           int *row, int *col, int corner, int ioff, int *corner_of,
                           Result *r) {
    int rows = (i1 - i0 + T) / T;        /* number of tile rows, rounded up */
    int cols = (j1 - j0 + T) / T;

    #pragma omp for schedule(static)
    for (int ti = 0; ti < rows; ti++)
        corner_of[ti] = ti == 0 ? corner : col[i0 + ti * T - 1];

    for (int td = 0; td <= rows + cols - 2; td++) {      /* tile diagonal ti + tj = td */
        int lo = td - cols + 1 > 0 ? td - cols + 1 : 0;
        int hi = td < rows - 1 ? td : rows - 1;
        #pragma omp for schedule(dynamic, 1)
        for (int ti = lo; ti <= hi; ti++) {
            int tj = td - ti;
            int a0 = i0 + ti * T, a1 = i1 - a0 < T ? i1 : a0 + T - 1;
            int b0 = j0 + tj * T, b1 = j1 - b0 < T ? j1 : b0 + T - 1;
            int my_corner = corner_of[ti];
            corner_of[ti] = row[b1];     /* H[a0-1][b1]: corner of the tile to the right */
            compute_tile(p, A, B, a0, a1, b0, b1, row, col, my_corner, ioff, r);
        }   /* implicit barrier between tile diagonals */
    }
}
#ifdef _OPENMP
#include <omp.h>
typedef struct { Result r; char pad[64]; } ThreadResult;   /* padding: no false sharing */

/* The same wavefront without barriers: every tile is an OpenMP task that waits only for
 * the tile above and the tile on the left. A fast core does not have to wait for the
 * slowest tile of the diagonal. Must be called by one thread of a parallel region;
 * results[] has one entry per thread. */
MAYBE_UNUSED static void tile_tasks(const Params *p, const char *A, const char *B,
                                    int i0, int i1, int j0, int j1, int T,
                                    int *row, int *col, int corner, int ioff,
                                    int *corner_of, ThreadResult *results) {
    int rows = (i1 - i0 + T) / T;
    int cols = (j1 - j0 + T) / T;
    char *done = xmalloc((size_t)(rows + 1) * (cols + 1));   /* only used as addresses */
    #define DONE(ti, tj) done[(size_t)((ti) + 1) * (cols + 1) + (tj) + 1]

    for (int ti = 0; ti < rows; ti++)
        corner_of[ti] = ti == 0 ? corner : col[i0 + ti * T - 1];

    for (int ti = 0; ti < rows; ti++)
        for (int tj = 0; tj < cols; tj++) {
            #pragma omp task firstprivate(ti, tj) \
                    depend(in: DONE(ti-1, tj), DONE(ti, tj-1)) depend(out: DONE(ti, tj))
            {
                int a0 = i0 + ti * T, a1 = i1 - a0 < T ? i1 : a0 + T - 1;
                int b0 = j0 + tj * T, b1 = j1 - b0 < T ? j1 : b0 + T - 1;
                int my_corner = corner_of[ti];
                corner_of[ti] = row[b1];
                compute_tile(p, A, B, a0, a1, b0, b1, row, col, my_corner, ioff,
                             &results[omp_get_thread_num()].r);
            }
        }
    #pragma omp taskwait
    #undef DONE
    free(done);
}
#endif
#endif
