// CUDA back end of match_sim.h. Build: nvcc -O3 -std=c++20 -Iinclude -c scenes/match_sim.cu
// Link the object into the renderer and match.cpp picks it up; without it the same solver runs on CPU threads.
#include <utility>
#include "match_sim.h"
#include <cuda_runtime.h>
namespace {
void ok(cudaError_t e, const char* what) { if (e != cudaSuccess) { std::fprintf(stderr, "match_sim: %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); } }
template <class F> __global__ void kern(F f, size_t n) { size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i < n) f(i); }
struct Cuda {
    std::vector<void*> mem;
    static const char* label() { return "CUDA"; }
    template <class T> T* alloc(size_t n) { void* p = nullptr; ok(cudaMalloc(&p, n * sizeof(T)), "alloc"); ok(cudaMemset(p, 0, n * sizeof(T)), "clear"); mem.push_back(p); return (T*)p; }
    void release() { cudaDeviceSynchronize(); for (void* p : mem) cudaFree(p); mem.clear(); }
    template <class T> void toDev(T* d, const T* s, size_t n) { if (n) ok(cudaMemcpy(d, s, n * sizeof(T), cudaMemcpyHostToDevice), "upload"); }
    template <class T> void toHost(T* d, const T* s, size_t n) { if (n) ok(cudaMemcpy(d, s, n * sizeof(T), cudaMemcpyDeviceToHost), "download"); }
    template <class F> void run(size_t n, F f) { if (!n) return; kern<F><<<(unsigned)((n + 255) / 256), 256>>>(f, n); ok(cudaGetLastError(), "launch"); }
    template <class F> void scatter(size_t n, F f) { run(n, f); }
    MHD static void add(float* p, float v) {
#ifdef __CUDA_ARCH__
        atomicAdd(p, v);
#else
        *p += v;
#endif
    }
    MHD static void raise(float* p, float v) { // non-negative floats keep their order as integers
#ifdef __CUDA_ARCH__
        atomicMax((int*)p, __float_as_int(v));
#else
        if (v > *p) *p = v;
#endif
    }
};
}  // namespace
m06::FlameSolver* m06::makeGpuFlame(int nx, int ny, int nz) {
    int n = 0; if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) return nullptr;
    return new m06::flame::Solver<Cuda>(nx, ny, nz);
}
