/* common.h - code shared by every version (sequential, OpenMP, MPI, CUDA) */
#ifndef COMMON_H
#define COMMON_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* nvcc needs these marks to call a function from CPU and GPU; gcc ignores them */
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
#ifdef __GNUC__
#define MAYBE_UNUSED __attribute__((unused))
#else
#define MAYBE_UNUSED
#endif

/* ---------- Sequence generator, exactly as given in the assignment ---------- */
MAYBE_UNUSED HD static uint32_t fmix32(uint32_t x) { /* MurmurHash3 finalizer */
    x ^= x >> 16; x *= 0x85EBCA6Bu;
    x ^= x >> 13; x *= 0xC2B2AE35u;
    x ^= x >> 16; return x;
}
/* k-th character (k = 1, 2, ...) of the sequence with stream id sid */
MAYBE_UNUSED HD static char seq_char(uint32_t sid, uint32_t k) {
    return "ACGT"[fmix32(sid ^ (k * 0x9E3779B9u)) >> 30];
}

/* ---------- Personal parameters (Section 3) ---------- */
typedef struct {
    int N, M;
    int match, mismatch, gap;
    uint32_t seed;
} Params;

/* Every program starts with:  ./prog N M ID ... */
MAYBE_UNUSED static Params parse_args(int argc, char **argv) {
    static const int MATCH[8]    = { 2,  3,  2,  3,  2,  3,  2,  3};
    static const int MISMATCH[8] = {-3, -3, -2, -4, -4, -3, -3, -4};
    static const int GAP[8]      = {-4, -5, -4, -5, -3, -6, -5, -6};
    Params p;
    int id;
    if (argc < 4) { fprintf(stderr, "usage: %s N M ID [options]\n", argv[0]); exit(1); }
    p.N = atoi(argv[1]);
    p.M = atoi(argv[2]);
    id  = atoi(argv[3]);
    if (p.N < 1 || p.M < 1 || id < 0) { fprintf(stderr, "need N, M >= 1 and ID >= 0\n"); exit(1); }
    p.seed     = 1000u * (uint32_t)id + 17u;
    p.match    = MATCH[id % 8];
    p.mismatch = MISMATCH[id % 8];
    p.gap      = GAP[id % 8];
    return p;
}

/* Optional integer argument number k, or a default value */
MAYBE_UNUSED static int int_arg(int argc, char **argv, int k, int def) {
    int v = argc > k ? atoi(argv[k]) : def;
    if (v < 1) { fprintf(stderr, "argument %d must be >= 1\n", k); exit(1); }
    return v;
}

/* ---------- The recurrence for one cell (Section 2.2) ---------- */
HD static inline int cell(int diag, int up, int left, char a, char b,
                          int match, int mismatch, int gap) {
    int h = diag + (a == b ? match : mismatch);
    if (h < 0) h = 0;
    if (up   + gap > h) h = up   + gap;
    if (left + gap > h) h = left + gap;
    return h;
}

/* ---------- Result and tie-break (Section 2.3) ---------- */
typedef struct {
    int best, i, j;
    uint32_t checksum;
} Result;

/* If every cell is 0, the first cell in row-major order, (1,1), is the answer */
MAYBE_UNUSED static Result empty_result(void) {
    Result r = {0, 1, 1, 0};
    return r;
}

/* Is (v,i,j) a better answer than (bv,bi,bj)? Larger value first, then smaller
 * row, then smaller column. This never depends on the order of the calls, so
 * threads and ranks can merge their results in any order. */
MAYBE_UNUSED HD static int better(int v, int i, int j, int bv, int bi, int bj) {
    if (v != bv) return v > bv;
    if (i != bi) return i < bi;
    return j < bj;
}

MAYBE_UNUSED static void merge(Result *a, const Result *b) {
    a->checksum += b->checksum;
    if (better(b->best, b->i, b->j, a->best, a->i, a->j)) {
        a->best = b->best; a->i = b->i; a->j = b->j;
    }
}

MAYBE_UNUSED static void print_result(Result r, double t) {
    printf("best=%d i=%d j=%d checksum=%u time=%.6f\n", r.best, r.i, r.j, r.checksum, t);
}

MAYBE_UNUSED static void *xmalloc(size_t bytes) {
    void *q = calloc(bytes ? bytes : 1, 1);
    if (!q) { fprintf(stderr, "out of memory\n"); exit(1); }
    return q;
}
#endif
