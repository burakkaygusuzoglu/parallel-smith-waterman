/* Reference for small sizes: stores the whole table and scans it in row-major order */
#include "../src/common.h"
int main(int argc, char **argv) {
    Params p = parse_args(argc, argv);
    long W = p.M + 1;
    int *H = xmalloc((p.N + 1) * W * sizeof(int));
    Result r = empty_result();
    for (long i = 1; i <= p.N; i++)
        for (long j = 1; j <= p.M; j++) {
            int s = seq_char(2*p.seed, i) == seq_char(2*p.seed+1, j) ? p.match : p.mismatch;
            int h = 0, v;
            v = H[(i-1)*W + j-1] + s;     if (v > h) h = v;
            v = H[(i-1)*W + j] + p.gap;   if (v > h) h = v;
            v = H[i*W + j-1] + p.gap;     if (v > h) h = v;
            H[i*W + j] = h;
            r.checksum += (uint32_t)h;
            if (h > r.best) { r.best = h; r.i = i; r.j = j; }
        }
    print_result(r, 0.0);
    free(H);
    return 0;
}
