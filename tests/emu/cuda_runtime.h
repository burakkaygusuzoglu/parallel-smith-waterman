/* Tiny CPU emulator for the few CUDA features used here, to check the LOGIC of the
 * kernels on a machine without a GPU. It is slow and says nothing about speed.
 * Threads of a block are fibers; __syncthreads() switches to the next fiber.
 * EMU_REVERSE=1 runs threads and blocks in the opposite order: a missing barrier
 * then gives a different result. */
#pragma once
#include <ucontext.h>
#include <string.h>
#include <stdlib.h>
#include <functional>
#include <vector>
#define __global__ static
#define __shared__ static
#define __host__
#define __device__
struct dim1 { int x; };
static dim1 threadIdx, blockIdx, blockDim;
static ucontext_t emu_main;
static std::vector<ucontext_t> emu_ctx;
static std::vector<char> emu_done;
static std::function<void()> emu_body;
static int emu_cur;
static void __syncthreads() { swapcontext(&emu_ctx[emu_cur], &emu_main); }
static void emu_entry() { emu_body(); emu_done[emu_cur] = 1; swapcontext(&emu_ctx[emu_cur], &emu_main); }
static void emu_launch(int grid, int block, std::function<void()> f) {
    static std::vector<std::vector<char>> stacks;
    static bool rev = getenv("EMU_REVERSE") != nullptr;
    if ((int)stacks.size() < block) stacks.resize(block, std::vector<char>(32768));
    emu_body = f; blockDim.x = block;
    for (int b = 0; b < grid; b++) {
        blockIdx.x = rev ? grid - 1 - b : b;
        emu_ctx.assign(block, ucontext_t()); emu_done.assign(block, 0);
        for (int t = 0; t < block; t++) {
            getcontext(&emu_ctx[t]);
            emu_ctx[t].uc_stack.ss_sp = stacks[t].data();
            emu_ctx[t].uc_stack.ss_size = stacks[t].size();
            emu_ctx[t].uc_link = &emu_main;
            makecontext(&emu_ctx[t], emu_entry, 0);
        }
        for (bool alive = true; alive; ) {
            alive = false;
            for (int k = 0; k < block; k++) {
                emu_cur = rev ? block - 1 - k : k;
                if (emu_done[emu_cur]) continue;
                threadIdx.x = emu_cur;
                swapcontext(&emu_main, &emu_ctx[emu_cur]);
                if (!emu_done[emu_cur]) alive = true;
            }
        }
    }
}
template <class A, class B> void atomicAdd(A *p, B v) { *p += v; }
template <class A, class B> void atomicMax(A *p, B v) { if (v > *p) *p = v; }
typedef int cudaError_t; typedef int cudaEvent_t;
enum { cudaSuccess = 0, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
static const char *cudaGetErrorString(int) { return "error"; }
static int cudaMalloc(void **p, size_t n) { *p = malloc(n); return 0; }
static int cudaMemset(void *p, int v, size_t n) { memset(p, v, n); return 0; }
static int cudaMemcpy(void *d, const void *s, size_t n, int) { memcpy(d, s, n); return 0; }
static int cudaGetLastError() { return 0; }
static int cudaEventCreate(int *) { return 0; }
static int cudaDeviceSynchronize() { return 0; }
static int cudaEventRecord(int) { return 0; }
static int cudaEventSynchronize(int) { return 0; }
static int cudaEventElapsedTime(float *ms, int, int) { *ms = 0; return 0; }
