/* Part B.1 - ping-pong: time T(n) to send n bytes from rank 0 to rank 1
 * usage: mpirun -np 2 ./pingpong
 * T(n) is half of a round trip; 'reps' round trips are timed together. */
#include <mpi.h>
#include "common.h"

int main(int argc, char **argv) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 2) {
        if (rank == 0) fprintf(stderr, "run with exactly 2 ranks\n");
        MPI_Finalize();
        return 1;
    }
    const int max = 16 * 1024 * 1024;
    char *buf = xmalloc(max);

    for (int n = 1; n <= max; n *= 2) {
        int reps = n <= 4096 ? 5000 : (n <= 262144 ? 500 : 30);
        double t0 = 0;
        MPI_Barrier(MPI_COMM_WORLD);
        for (int k = -reps / 10; k < reps; k++) {     /* k < 0: warm-up, not timed */
            if (k == 0) t0 = MPI_Wtime();
            if (rank == 0) {
                MPI_Send(buf, n, MPI_BYTE, 1, 0, MPI_COMM_WORLD);
                MPI_Recv(buf, n, MPI_BYTE, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            } else {
                MPI_Recv(buf, n, MPI_BYTE, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Send(buf, n, MPI_BYTE, 0, 0, MPI_COMM_WORLD);
            }
        }
        double t = (MPI_Wtime() - t0) / (2.0 * reps);
        if (rank == 0) printf("n=%d t_oneway=%.9f\n", n, t);
    }
    free(buf);
    MPI_Finalize();
    return 0;
}
