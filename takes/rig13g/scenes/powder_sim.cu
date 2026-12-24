// CUDA back end of powder_sim.h. Build: nvcc -O3 -std=c++20 --extended-lambda -Iinclude -c scenes/powder_sim.cu
// Link the object into the renderer and powder.cpp picks it up; without it the same solver runs on CPU threads.
#include "powder_sim.h"
#include <cuda_runtime.h>
#include <utility>
namespace powder { bool gpuDustReady(); DustSolver* makeGpuDust(const std::vector<Grain>&, const DustGrid&, const std::vector<V3>&); LatexSolver* makeGpuLatex(const LatexModel&); }
namespace {
void ok(cudaError_t e, const char* what) { if (e != cudaSuccess) { std::fprintf(stderr, "powder_sim: %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); } }
template <class F> __global__ void kern(F f, size_t n) { size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i < n) f(i); }
struct Cuda {
  std::vector<void*> mem;
  static const char* label() { return "CUDA"; }
  template <class T> T* alloc(size_t n) { void* p = nullptr; ok(cudaMalloc(&p, n * sizeof(T)), "alloc"); ok(cudaMemset(p, 0, n * sizeof(T)), "clear"); mem.push_back(p); return (T*)p; }
  void release() { cudaDeviceSynchronize(); for (void* p : mem) cudaFree(p); mem.clear(); }
  template <class T> void toDev(T* d, const T* s, size_t n) { ok(cudaMemcpy(d, s, n * sizeof(T), cudaMemcpyHostToDevice), "upload"); }
  template <class T> void toHost(T* d, const T* s, size_t n) { ok(cudaMemcpy(d, s, n * sizeof(T), cudaMemcpyDeviceToHost), "download"); }
  template <class F> void run(size_t n, F f) { if (!n) return; kern<F><<<(unsigned)((n + 255) / 256), 256>>>(f, n); ok(cudaGetLastError(), "launch"); }
  __device__ static void add(float* p, float v) { atomicAdd(p, v); }
};
}  // namespace
bool powder::gpuDustReady() { int n = 0; return cudaGetDeviceCount(&n) == cudaSuccess && n > 0; }
powder::DustSolver* powder::makeGpuDust(const std::vector<Grain>& g, const DustGrid& grid, const std::vector<V3>& noise) {
  return gpuDustReady() ? new dustsim::Solver<Cuda>(g, grid, noise) : nullptr;
}
powder::LatexSolver* powder::makeGpuLatex(const LatexModel& m) { return gpuDustReady() ? new dustsim::LatexRun<Cuda>(m) : nullptr; }
