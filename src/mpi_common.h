/* mpi_common.h - decomposition and global result, used by the MPI and hybrid versions */
#ifndef MPI_COMMON_H
#define MPI_COMMON_H
#include <mpi.h>
#include "common.h"

/* Columns first..last of rank r. Works when M is not divisible by P: the first
 * M % P ranks get one extra column. If M < P some ranks own no column. */
static void my_columns(int M, int P, int r, int *first, int *last) {
    int base = M / P, extra = M % P;
    *first = r * base + (r < extra ? r : extra) + 1;
    *last  = *first + base + (r < extra ? 1 : 0) - 1;
}

/* Reduction operator on triples (best, i, j). MPI_MAXLOC keeps only one index and
 * breaks ties by the smallest index, so it cannot compare (i, j) in row-major order.
 * better() is a total order, so this operator is associative and commutative. */
static void best_op(void *in, void *inout, int *len, MPI_Datatype *type) {
    int *a = (int *)in, *b = (int *)inout;
    (void)type;
    for (int k = 0; k < *len; k++, a += 3, b += 3)
        if (better(a[0], a[1], a[2], b[0], b[1], b[2])) {
            b[0] = a[0]; b[1] = a[1]; b[2] = a[2];
        }
}

/* Combine the results of all ranks on rank 0 */
static Result reduce_result(Result mine) {
    Result total = empty_result();
    int in[3] = {mine.best, mine.i, mine.j}, out[3] = {0, 1, 1};
    MPI_Datatype triple;
    MPI_Op op;
    MPI_Type_contiguous(3, MPI_INT, &triple);
    MPI_Type_commit(&triple);
    MPI_Op_create(best_op, 1, &op);
    MPI_Reduce(in, out, 1, triple, op, 0, MPI_COMM_WORLD);
    MPI_Reduce(&mine.checksum, &total.checksum, 1, MPI_UINT32_T, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Op_free(&op);
    MPI_Type_free(&triple);
    total.best = out[0]; total.i = out[1]; total.j = out[2];
    return total;
}
#endif
