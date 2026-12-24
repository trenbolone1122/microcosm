// micro - Microcosm offline path tracer. Builder thread -> GPU thread -> writer threads.
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <optix_stubs.h>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <optional>
#include <set>
#include "image_io.h"
#include "launch.h"
#include "pack.h"
#include "post.h"

using SceneFn = void (*)(Scene&, float);
struct SceneEntry { const char* name; SceneFn fn; };
#include "scenes_gen.h"  // written by build.sh: kScenes[], kNumScenes
extern "C" const unsigned char kDeviceCode[]; extern "C" const unsigned long long kDeviceCodeSize;

[[noreturn]] static void die(const std::string& m) { std::fprintf(stderr, "micro: %s\n", m.c_str()); std::fflush(nullptr); std::_Exit(1); }
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) die(std::string(#x) + ": " + cudaGetErrorString(e_)); } while (0)
#define OX(x) do { OptixResult r_ = (x); if (r_ != OPTIX_SUCCESS) die(std::string(#x) + ": " + optixGetErrorName(r_)); } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Options {
  std::string scene, out = "out"; std::vector<int> frames; float fps = 60, shutter = .5f, noise = -1, denoise = 0, maxSeconds = 0; int w = 2560, h = 1440, spp = 0, maxSpp = 0, quality = 1, depth = 12, bits = 0, sub = 1, writers = 3;
  bool exr = true, ppm = true, varyNoise = false, dry = false, selftest = false, skip = false, reorder = true;
};
template <class T> class Queue {  // bounded, closable
  std::mutex m; std::condition_variable a, b; std::deque<T> q; size_t cap; bool closed = false;
 public:
  explicit Queue(size_t c) : cap(c) {}
  void push(T v) { std::unique_lock l(m); a.wait(l, [&] { return q.size() < cap; }); q.push_back(std::move(v)); b.notify_one(); }
  std::optional<T> pop() { std::unique_lock l(m); b.wait(l, [&] { return !q.empty() || closed; }); if (q.empty()) return {}; T v = std::move(q.front()); q.pop_front(); a.notify_one(); return v; }
  void close() { std::lock_guard l(m); closed = true; b.notify_all(); }
};
struct Buf {  // grow-only device memory
  void* p = nullptr; size_t cap = 0; Buf() = default; Buf(const Buf&) = delete; Buf(Buf&& o) noexcept : p(o.p), cap(o.cap) { o.p = nullptr; o.cap = 0; } ~Buf() { if (p) cudaFree(p); }
  void* need(size_t n, bool exact = false) { if (n > cap) { if (p) CU(cudaFree(p)); p = nullptr; cap = exact ? n : n + n / 8 + 256; if (cudaMalloc(&p, cap) != cudaSuccess) { size_t f = 0, t = 0; cudaMemGetInfo(&f, &t); die("out of GPU memory asking for " + std::to_string(cap >> 20) + " MB, " + std::to_string(f >> 20) + " MB free"); } } return p; }
  template <class T> T* as() const { return static_cast<T*>(p); }
  template <class T> const T* put(const T* d, size_t n) { need(std::max<size_t>(n, 1) * sizeof(T)); if (n) CU(cudaMemcpy(p, d, n * sizeof(T), cudaMemcpyHostToDevice)); return as<T>(); }
  template <class T> const T* put(const std::vector<T>& v) { return put(v.data(), v.size()); }
  CUdeviceptr d() const { return reinterpret_cast<CUdeviceptr>(p); }
};
struct Job { Flat F; int frame = 0, sub = 0, nsub = 1; float t = 0; double build = 0; };
struct Image { std::vector<float> rgba; Post post; int frame = 0; };

struct GpuMesh { std::shared_ptr<const Mesh> keep; Buf pos, tri, attr, gas; OptixTraversableHandle h = 0; int last = 0; };
struct GpuTex { std::shared_ptr<const Texture> keep; Buf data; int last = 0; };
class Renderer {
  const Options& O; OptixDeviceContext ctx = nullptr; OptixPipeline pipe = nullptr; OptixShaderBindingTable sbt{}; Buf sbtBuf, param, temp; Launch L{}; bool motionPipe;
  Buf bScene, bMat, bDet, bLut, bBb, bE, bTri, bTriMat, bP0, bP1, bAttr, bBall, bRound, bInst, bMesh, bVol[2][7], bMaj[2], bIas, bIasIn, bXf, gasBuf[6], aabb[6][2];
  Buf fbList, fbCount, fbBucket, fbAl, fbNr, fbHdr, fbGA, fbGN, fbDen, fbOut, fbErr, fbMask, fbCheck, dState, dScratch; OptixDenoiser den = nullptr; OptixDenoiserSizes dSize{};
  std::map<const Mesh*, GpuMesh> meshes; std::map<const Texture*, GpuTex> texs; int tick = 0; std::vector<uint32_t> tiles, list; std::vector<uint8_t> mask;
  static constexpr size_t REC = OPTIX_SBT_RECORD_ALIGNMENT * 2;

  OptixTraversableHandle build(const OptixBuildInput& in, bool motion, Buf& out, bool compact) {
    OptixAccelBuildOptions o{}; o.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | (compact ? OPTIX_BUILD_FLAG_ALLOW_COMPACTION : 0); o.operation = OPTIX_BUILD_OPERATION_BUILD; o.motionOptions.numKeys = motion ? 2 : 1; o.motionOptions.timeBegin = 0; o.motionOptions.timeEnd = 1;
    OptixAccelBufferSizes s{}; OX(optixAccelComputeMemoryUsage(ctx, &o, &in, 1, &s)); temp.need(std::max(s.tempSizeInBytes, size_t(256))); OptixTraversableHandle h = 0;
    if (!compact) { out.need(s.outputSizeInBytes); OX(optixAccelBuild(ctx, 0, &o, &in, 1, temp.d(), temp.cap, out.d(), out.cap, &h, nullptr, 0)); return h; }
    Buf full, sz; full.need(s.outputSizeInBytes, true); sz.need(8); OptixAccelEmitDesc e{sz.d(), OPTIX_PROPERTY_TYPE_COMPACTED_SIZE}; OX(optixAccelBuild(ctx, 0, &o, &in, 1, temp.d(), temp.cap, full.d(), full.cap, &h, &e, 1));
    size_t n = 0; CU(cudaMemcpy(&n, sz.p, 8, cudaMemcpyDeviceToHost)); out.need(n, true); OX(optixAccelCompact(ctx, 0, h, out.d(), out.cap, &h)); CU(cudaDeviceSynchronize()); return h;
  }
  OptixTraversableHandle triGas(CUdeviceptr p0, CUdeviceptr p1, size_t nv, CUdeviceptr idx, size_t nt, Buf& out, bool compact) {
    CUdeviceptr v[2] = {p0, p1}; unsigned fl = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT; OptixBuildInput in{}; in.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES; auto& a = in.triangleArray; a.vertexBuffers = v; a.numVertices = unsigned(nv); a.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3; a.vertexStrideInBytes = sizeof(V3); a.indexBuffer = idx; a.numIndexTriplets = unsigned(nt); a.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3; a.indexStrideInBytes = sizeof(ITri); a.flags = &fl; a.numSbtRecords = 1;
    return build(in, p1 != 0, out, compact);
  }
  template <class F> OptixTraversableHandle boxGas(size_t n, bool motion, int slot, F bounds) {
    std::vector<OptixAabb> b(n); CUdeviceptr v[2] = {0, 0};
    for (int k = 0; k < (motion ? 2 : 1); k++) { parallelFor(int(n), [&](int i) { V3 lo, hi; bounds(size_t(i), k, lo, hi); auto pad = [](float x) { return 2e-6f + 3e-7f * std::fabs(x); }; b[i] = {lo.x - pad(lo.x), lo.y - pad(lo.y), lo.z - pad(lo.z), hi.x + pad(hi.x), hi.y + pad(hi.y), hi.z + pad(hi.z)}; }, 8192); aabb[slot][k].put(b); v[k] = aabb[slot][k].d(); }
    unsigned fl = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT; OptixBuildInput in{}; in.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES; auto& a = in.customPrimitiveArray; a.aabbBuffers = v; a.numPrimitives = unsigned(n); a.strideInBytes = sizeof(OptixAabb); a.flags = &fl; a.numSbtRecords = 1; return build(in, motion, gasBuf[slot], false);
  }
  void launch(int rg, int w, int h) { param.put(&L, 1); OptixShaderBindingTable s = sbt; s.raygenRecord = sbtBuf.d() + REC * rg; OX(optixLaunch(pipe, 0, param.d(), sizeof(Launch), &s, unsigned(w), unsigned(h), 1)); }

 public:
  Renderer(const Options& o) : O(o), motionPipe(o.shutter > 0) {
    CU(cudaSetDevice(0)); CU(cudaFree(nullptr)); OX(optixInit()); OptixDeviceContextOptions co{}; co.logCallbackLevel = 3; co.logCallbackFunction = [](unsigned l, const char* tag, const char* m, void*) { std::fprintf(stderr, "[optix %u %s] %s\n", l, tag, m); };
    if (std::getenv("MICRO_VALIDATE")) co.validationMode = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL;
    OX(optixDeviceContextCreate(nullptr, &co, &ctx)); double t0 = now();
    OptixModuleCompileOptions mo{}; mo.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT; mo.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
    OptixPipelineCompileOptions po{}; po.usesMotionBlur = motionPipe; po.traversableGraphFlags = motionPipe ? OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY : OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING; po.numPayloadValues = 0; po.numAttributeValues = 2; po.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE; po.pipelineLaunchParamsVariableName = "P"; po.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE | OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;
    std::vector<char> log(1 << 16); size_t ls = log.size(); OptixModule mod = nullptr; OptixResult r = optixModuleCreate(ctx, &mo, &po, reinterpret_cast<const char*>(kDeviceCode), size_t(kDeviceCodeSize), log.data(), &ls, &mod); if (r != OPTIX_SUCCESS) die(std::string("device module: ") + optixGetErrorName(r) + "\n" + log.data());
    const char* rn[RG_COUNT] = {"__raygen__path", "__raygen__resolve", "__raygen__mask", "__raygen__blend", "__raygen__check"}; OptixProgramGroup pg[RG_COUNT + 3]; OptixProgramGroupOptions go{};
    for (int i = 0; i < RG_COUNT + 3; i++) { OptixProgramGroupDesc d{}; if (i < RG_COUNT) { d.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN; d.raygen = {mod, rn[i]}; } else if (i == RG_COUNT) d.kind = OPTIX_PROGRAM_GROUP_KIND_MISS; else { d.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP; if (i == RG_COUNT + 2) { d.hitgroup.moduleIS = mod; d.hitgroup.entryFunctionNameIS = "__intersection__round"; } }
      ls = log.size(); r = optixProgramGroupCreate(ctx, &d, 1, &go, log.data(), &ls, &pg[i]); if (r != OPTIX_SUCCESS) die(std::string("program group: ") + log.data()); }
    OptixPipelineLinkOptions lo{}; lo.maxTraceDepth = 1; ls = log.size(); r = optixPipelineCreate(ctx, &po, &lo, pg, RG_COUNT + 3, log.data(), &ls, &pipe); if (r != OPTIX_SUCCESS) die(std::string("pipeline: ") + log.data());
    OptixStackSizes ss{}; for (auto g : pg) OX(optixUtilAccumulateStackSizes(g, &ss, pipe)); unsigned a, b, c; OX(optixUtilComputeStackSizes(&ss, 1, 0, 0, &a, &b, &c)); OX(optixPipelineSetStackSize(pipe, a, b, c, motionPipe ? 3 : 2));
    std::vector<char> rec(REC * (RG_COUNT + 3)); for (int i = 0; i < RG_COUNT + 3; i++) OX(optixSbtRecordPackHeader(pg[i], rec.data() + REC * i)); sbtBuf.put(rec); sbt.missRecordBase = sbtBuf.d() + REC * RG_COUNT; sbt.missRecordStrideInBytes = unsigned(REC); sbt.missRecordCount = 1; sbt.hitgroupRecordBase = sbtBuf.d() + REC * (RG_COUNT + 1); sbt.hitgroupRecordStrideInBytes = unsigned(REC); sbt.hitgroupRecordCount = 2;
    size_t N = size_t(O.w) * O.h; L.width = O.w; L.height = O.h; L.reorder = O.reorder; L.maxSpp = O.maxSpp; L.threshold = O.noise; L.denoise = O.denoise;
    fbList.need(N * 4, true); L.count = static_cast<uint32_t*>(fbCount.need(N * 4, true)); L.bucket = static_cast<F4*>(fbBucket.need(N * sizeof(F4) * kBuckets, true)); L.albedo = static_cast<F4*>(fbAl.need(N * 16, true)); L.normal = static_cast<F4*>(fbNr.need(N * 16, true)); L.hdr = static_cast<F4*>(fbHdr.need(N * 16, true)); L.gAlbedo = static_cast<F4*>(fbGA.need(N * 16, true)); L.gNormal = static_cast<F4*>(fbGN.need(N * 16, true)); L.err = static_cast<float*>(fbErr.need(N * 4, true)); L.mask = static_cast<uint8_t*>(fbMask.need(N, true)); L.list = fbList.as<uint32_t>();
    if (O.selftest) L.check = static_cast<F4*>(fbCheck.need(N * 16, true));
    tiles.reserve(N); for (int y = 0; y < O.h; y += 8) for (int x = 0; x < O.w; x += 8) for (int j = y; j < std::min(y + 8, O.h); j++) for (int i = x; i < std::min(x + 8, O.w); i++) tiles.push_back(uint32_t(j) * O.w + i);
    mask.resize(N); bE.put(bakeGgx());
    if (O.denoise > 0) { L.den = static_cast<F4*>(fbDen.need(N * 16, true)); L.out = static_cast<F4*>(fbOut.need(N * 16, true)); OptixDenoiserOptions d{}; d.guideAlbedo = d.guideNormal = 1; d.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY; OX(optixDenoiserCreate(ctx, OPTIX_DENOISER_MODEL_KIND_AOV, &d, &den)); OX(optixDenoiserComputeMemoryResources(den, unsigned(O.w), unsigned(O.h), &dSize)); dState.need(dSize.stateSizeInBytes, true); dScratch.need(dSize.withoutOverlapScratchSizeInBytes, true); OX(optixDenoiserSetup(den, 0, unsigned(O.w), unsigned(O.h), dState.d(), dState.cap, dScratch.d(), dScratch.cap)); }
    cudaDeviceProp pr{}; CU(cudaGetDeviceProperties(&pr, 0)); size_t f = 0, t = 0; CU(cudaMemGetInfo(&f, &t)); std::printf("GPU %s, %.1f of %.1f GiB free, pipeline ready in %.1f s\n", pr.name, f / 1073741824., t / 1073741824., now() - t0); std::fflush(stdout);
  }

  void upload(Flat& F) {
    tick++; GScene& g = F.g; bool mo = g.motion && motionPipe; g.motion = mo; std::vector<OptixInstance> in; in.reserve(F.inst.size() + 6);
    auto fixed = [&](int id, OptixTraversableHandle h) { OptixInstance i{}; i.transform[0] = i.transform[5] = i.transform[10] = 1; i.instanceId = unsigned(id); i.sbtOffset = id >= ID_BALL; i.visibilityMask = (id & 1) ? 2 : 1; i.traversableHandle = h; in.push_back(i); };
    // per-frame triangles
    g.pos0 = bP0.put(F.pos0); if (mo) g.pos1 = bP1.put(F.pos1); g.attr = bAttr.put(F.attr); g.tri = bTri.put(F.tri); g.triMat = bTriMat.put(F.triMat); size_t nt = F.tri.size(); L.base[ID_TRI] = 0; L.base[ID_TRI_PASS] = int(F.dynO); CUdeviceptr p1 = mo ? bP1.d() : 0;
    if (F.dynO) fixed(ID_TRI, triGas(bP0.d(), p1, F.pos0.size(), bTri.d(), F.dynO, gasBuf[0], false)); if (nt > F.dynO) fixed(ID_TRI_PASS, triGas(bP0.d(), p1, F.pos0.size(), bTri.d() + F.dynO * sizeof(ITri), nt - F.dynO, gasBuf[1], false));
    // spheres and fibres
    g.ball = bBall.put(F.balls); g.round = bRound.put(F.rounds); L.base[ID_BALL] = L.base[ID_ROUND] = 0; L.base[ID_BALL_PASS] = int(F.ballO); L.base[ID_ROUND_PASS] = int(F.roundO);
    auto bb = [&](size_t i, int k, V3& lo, V3& hi) { const GBall& b = F.balls[i]; V3 c = k ? b.c1 : b.c; lo = c - b.r; hi = c + b.r; }; auto rb = [&](size_t i, int k, V3& lo, V3& hi) { const GRound& r = F.rounds[i]; V3 a = k ? r.a1 : r.a, b = k ? r.b1 : r.b; lo = minv(a - r.ra, b - r.rb); hi = maxv(a + r.ra, b + r.rb); };
    if (F.ballO) fixed(ID_BALL, boxGas(F.ballO, mo, 2, bb)); if (F.balls.size() > F.ballO) fixed(ID_BALL_PASS, boxGas(F.balls.size() - F.ballO, mo, 3, [&](size_t i, int k, V3& lo, V3& hi) { bb(i + F.ballO, k, lo, hi); }));
    if (F.roundO) fixed(ID_ROUND, boxGas(F.roundO, mo, 4, rb)); if (F.rounds.size() > F.roundO) fixed(ID_ROUND_PASS, boxGas(F.rounds.size() - F.roundO, mo, 5, [&](size_t i, int k, V3& lo, V3& hi) { rb(i + F.roundO, k, lo, hi); }));
    // shared meshes: one GAS each, kept while in use
    std::vector<GMesh> gm; std::vector<OptixTraversableHandle> mh;
    for (auto& m : F.mesh) {
      auto [it, fresh] = meshes.try_emplace(m.get()); GpuMesh& q = it->second; q.last = tick;
      if (fresh) { q.keep = m; q.pos.need(m->pos.size() * sizeof(V3), true); q.pos.put(m->pos); q.tri.need(m->tri.size() * sizeof(Tri), true); q.tri.put(m->tri); auto a = meshAttr(*m); q.attr.need(a.size() * sizeof(VAttr), true); q.attr.put(a); q.h = triGas(q.pos.d(), 0, m->pos.size(), q.tri.d(), m->tri.size(), q.gas, true); }
      gm.push_back({q.tri.as<ITri>(), q.pos.as<V3>(), q.attr.as<VAttr>(), m->flat, int(m->tri.size())}); mh.push_back(q.h);
    }
    std::erase_if(meshes, [&](auto& e) { return e.second.last < tick - 12; }); g.mesh = bMesh.put(gm); g.inst = bInst.put(F.inst);
    size_t nm = 0; if (mo) for (auto& i : F.inst) nm += i.moving; std::vector<OptixMatrixMotionTransform> mt; mt.reserve(nm); CUdeviceptr mb = 0; if (nm) mb = (reinterpret_cast<CUdeviceptr>(bXf.need(nm * sizeof(OptixMatrixMotionTransform) + 64)) + 63) / 64 * 64;
    auto mat34 = [](const GXf& x, float* m) { float v[12] = {x.x.x, x.y.x, x.z.x, x.o.x, x.x.y, x.y.y, x.z.y, x.o.y, x.x.z, x.y.z, x.z.z, x.o.z}; std::copy(v, v + 12, m); };
    for (size_t k = 0; k < F.inst.size(); k++) {
      const GInst& q = F.inst[k]; fixed(0, mh[q.mesh]); OptixInstance& i = in.back(); i.instanceId = unsigned(ID_INST + k); i.visibilityMask = q.pass ? 2 : 1;
      if (mo && q.moving) { OptixMatrixMotionTransform x{}; x.child = mh[q.mesh]; x.motionOptions = {2, 0, 0, 1}; mat34(q.a, x.transform[0]); mat34(q.b, x.transform[1]); OX(optixConvertPointerToTraversableHandle(ctx, mb + mt.size() * sizeof(x), OPTIX_TRAVERSABLE_TYPE_MATRIX_MOTION_TRANSFORM, &i.traversableHandle)); mt.push_back(x); }
      else { mat34(q.a, i.transform); }
    }
    if (!mt.empty()) CU(cudaMemcpy(reinterpret_cast<void*>(mb), mt.data(), mt.size() * sizeof(mt[0]), cudaMemcpyHostToDevice));
    if (in.empty()) { V3 v[3] = {{1e6f, 1e6f, 1e6f}, {1.00001e6f, 1e6f, 1e6f}, {1e6f, 1.00001e6f, 1e6f}}; ITri t{0, 1, 2}; bP0.put(v, 3); bTri.put(&t, 1); g.pos0 = bP0.as<V3>(); fixed(ID_TRI, triGas(bP0.d(), 0, 3, bTri.d(), 1, gasBuf[0], false)); in.back().visibilityMask = 4; }  // empty scene
    bIasIn.need(in.size() * sizeof(OptixInstance) + 64); CUdeviceptr ip = (bIasIn.d() + 15) / 16 * 16; CU(cudaMemcpy(reinterpret_cast<void*>(ip), in.data(), in.size() * sizeof(OptixInstance), cudaMemcpyHostToDevice));
    OptixBuildInput bi{}; bi.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES; bi.instanceArray.instances = ip; bi.instanceArray.numInstances = unsigned(in.size()); L.world = build(bi, mo, bIas, false);
    // shading data
    g.mat = bMat.put(F.mats); g.det = bDet.put(F.dets); g.filmLut = bLut.put(F.filmLut); g.bbLut = bBb.put(F.bb); g.ggxE = bE.as<V2>();
    for (int i = 0; i < g.ntex; i++) { auto [it, fresh] = texs.try_emplace(F.tex[i].get()); it->second.last = tick; if (fresh) { it->second.keep = F.tex[i]; it->second.data.put(F.tex[i]->data); } g.tex[i].data = it->second.data.as<float>(); }
    std::erase_if(texs, [&](auto& e) { return e.second.last < tick - 12; });
    for (int i = 0; i < g.nvol; i++) { Volume& v = F.vol[i]; auto up = [&](int c, const std::vector<float>& x) -> const float* { return x.empty() ? nullptr : bVol[i][c].put(x); }; g.vol[i].scatter = up(0, v.scatter); g.vol[i].absorb = up(1, v.absorb); g.vol[i].kelvin = up(2, v.kelvin); g.vol[i].glow = up(3, v.glow); g.vol[i].tint = v.tint.empty() ? nullptr : bVol[i][4].put(v.tint); g.vol[i].fire = v.fire.empty() ? nullptr : bVol[i][5].put(v.fire); g.vol[i].fireVel = v.fireVel.empty() ? nullptr : bVol[i][6].put(v.fireVel); g.vol[i].maj = bMaj[i].put(F.maj[i]); }
    L.scene = bScene.put(&g, 1); L.exposure = std::exp2(F.post.exposure);
  }

  bool selftest() {
    launch(RG_CHECK, O.w, O.h); size_t N = size_t(O.w) * O.h; std::vector<F4> c(N); CU(cudaMemcpy(c.data(), fbCheck.p, N * 16, cudaMemcpyDeviceToHost)); size_t hit = 0, bad = 0, badN = 0, badS = 0, kind[8] = {}; float worst = 0;
    for (auto& q : c) { if (q.y <= 0) continue; hit++; kind[std::min(7, int(q.y))]++; worst = std::max(worst, q.x); bad += !(q.x < 1); badN += !(q.z > .9f); badS += q.w == 0; }
    std::printf("selftest: %zu of %zu camera rays hit. mesh %zu, sphere %zu, fibre %zu, instance %zu\n  position mismatch %zu (worst %.2f of tolerance), bad normals %zu, shadow ray disagreements %zu\n", hit, N, kind[1], kind[2], kind[3], kind[4], bad, worst, badN, badS); return hit > 0 && bad * 10000 < hit && badN * 10000 < hit && badS * 10000 < hit;
  }

  // Returns true with an image after the last sub-frame.
  bool render(Job& j, Image& out) {
    double t0 = now(); upload(j.F); CU(cudaDeviceSynchronize()); double t1 = now(); size_t N = size_t(O.w) * O.h;
    if (j.sub == 0) { CU(cudaMemset(fbCount.p, 0, N * 4)); CU(cudaMemset(fbBucket.p, 0, N * sizeof(F4) * kBuckets)); CU(cudaMemset(fbAl.p, 0, N * 16)); CU(cudaMemset(fbNr.p, 0, N * 16)); samples = 0; }
    auto sample = [&](const std::vector<uint32_t>& px, int spp) { fbList.put(px); samples += double(px.size()) * spp; for (int s = 0; s < spp;) { L.spp = std::min(32, spp - s); launch(RG_PATH, int(px.size()), 1); s += L.spp; } CU(cudaDeviceSynchronize()); };
    int spp = std::max(1, O.spp / j.nsub); sample(tiles, spp); if (j.sub + 1 < j.nsub) return false;
    int have = spp, rounds = 0; size_t left = 0, capped = 0; launch(RG_RESOLVE, O.w, O.h);
    if (O.noise > 0 && j.nsub == 1) for (;;) {
      launch(RG_MASK, O.w, O.h); CU(cudaMemcpy(mask.data(), fbMask.p, N, cudaMemcpyDeviceToHost)); list.clear(); left = capped = 0; for (uint32_t p : tiles) { if (mask[p] == 1) list.push_back(p); left += mask[p] != 0; capped += mask[p] == 2; }
      if (list.empty() || have >= O.maxSpp || (O.maxSeconds > 0 && now() - t1 > O.maxSeconds)) break;
      // The error estimate needs four independent blocks.
      int add = std::min(have < 4 * kBlock ? 4 * kBlock - have : (have / 2 + kBlock - 1) / kBlock * kBlock, O.maxSpp - have);
      sample(list, add); have += add; rounds++; launch(RG_RESOLVE, O.w, O.h);
    }
    Buf* src = &fbHdr;
    if (den) {
      auto img = [&](Buf& b) { return OptixImage2D{b.d(), unsigned(O.w), unsigned(O.h), unsigned(O.w) * 16, 16, OPTIX_PIXEL_FORMAT_FLOAT4}; }; OptixDenoiserGuideLayer gl{}; gl.albedo = img(fbGA); gl.normal = img(fbGN); OptixDenoiserLayer la{}; la.input = img(fbHdr); la.output = img(fbDen); OptixDenoiserParams dp{};
      OX(optixDenoiserInvoke(den, 0, &dp, dState.d(), dState.cap, &gl, &la, 1, 0, 0, dScratch.d(), dScratch.cap)); launch(RG_BLEND, O.w, O.h); src = &fbOut;
    }
    out.rgba.resize(N * 4); out.post = j.F.post; out.frame = j.frame; CU(cudaMemcpy(out.rgba.data(), src->p, N * 16, cudaMemcpyDeviceToHost)); double t2 = now();
    std::printf("%s %05d t=%.4f  build %.2fs  upload+bvh %.2fs  render %.2fs  avg %.0f spp in %d rounds, %.2f%% above noise target (%.2f%% at the sample cap)  (%zu tris, %zu spheres, %zu fibres, %zu instances of %zu meshes)\n", O.scene.c_str(), j.frame, j.t, j.build, t1 - t0, t2 - t1, samples / double(N), rounds + 1, 100. * double(left) / double(N), 100. * double(capped) / double(N), j.F.tri.size(), j.F.balls.size(), j.F.rounds.size(), j.F.inst.size(), j.F.mesh.size()); std::fflush(stdout); return true;
  }
  double samples = 0;
};

static void validate(const Flat& F) {  // bad geometry would crash the driver, so stop with a clear message instead
  auto mesh = [](const char* what, size_t nv, const auto& tri, const std::vector<V3>& p) { std::atomic<bool> bi{false}, bp{false}; parallelFor(int(tri.size()), [&](int i) { auto& t = tri[i]; if (size_t(unsigned(t.a)) >= nv || size_t(unsigned(t.b)) >= nv || size_t(unsigned(t.c)) >= nv) bi = true; }, 65536); parallelFor(int(p.size()), [&](int i) { if (!(length2(p[i]) < 1e20f)) bp = true; }, 65536); if (bi) die(std::string(what) + " has triangle indices out of range"); if (bp) die(std::string(what) + " has NaN or infinite vertices"); };
  mesh("a per-frame mesh", F.pos0.size(), F.tri, F.pos0); mesh("a per-frame mesh at t+shutter", F.pos1.size(), F.tri, F.pos1); static std::set<std::shared_ptr<const Mesh>> ok; for (auto& m : F.mesh) if (ok.insert(m).second) mesh("a shared mesh", m->pos.size(), m->tri, m->pos);
  if (ok.size() > 4096) ok.clear(); for (auto& b : F.balls) if (!(length2(b.c) + length2(b.c1) + b.r < 1e20f)) die("a sphere has NaN or infinite values"); for (auto& r : F.rounds) if (!(length2(r.a) + length2(r.b) + length2(r.a1) + length2(r.b1) + r.ra + r.rb < 1e20f)) die("a fibre has NaN or infinite values");
}
static std::vector<int> parseFrames(const std::string& s, int step) {
  std::set<int> f; size_t p = 0; while (p <= s.size()) { size_t e = s.find(',', p); if (e == std::string::npos) e = s.size(); std::string k = s.substr(p, e - p); int a, b, c, n = 0; if (std::sscanf(k.c_str(), "%d:%d:%d%n", &a, &b, &c, &n) == 3 && n == int(k.size())) {} else if (n = 0, std::sscanf(k.c_str(), "%d:%d%n", &a, &b, &n) == 2 && n == int(k.size())) c = step; else if (n = 0, std::sscanf(k.c_str(), "%d%n", &a, &n) == 1 && n == int(k.size())) { b = a + 1; c = 1; } else die("bad --frames item '" + k + "'"); if (c < 1 || a < 0 || b <= a) die("bad --frames range '" + k + "'"); for (int i = a; i < b; i += c) f.insert(i); p = e + 1; }
  return {f.begin(), f.end()};
}
static const char* kHelp = R"(micro --scene NAME --frames LIST [options]
  --frames LIST     comma list of frames and half-open ranges a:b or a:b:step, e.g. 0:480 or 0,120,240:300:10
  --step N          step for ranges without their own      --fps F       default 60 (t = frame / fps)
  --width W --height H   default 2560 1440                 --out DIR     default out
  --quality draft|preview|final    presets for --spp / --max-spp / --noise: 16/64/.03, 64/512/.012, 256/4096/.005
  --spp N           samples every pixel gets               --max-spp N   ceiling for noisy pixels
  --noise T         keep sampling pixels above this display-referred noise (.004 = one 8-bit level); 0 = off
  --max-seconds S   stop refining a frame after S seconds of rendering
  --denoise [K]     guided OptiX denoiser, strength 0..1, applied only where noise remains (default off)
  --vary-noise      new sampling pattern each frame (default: fixed, so still areas cannot flicker)
  --shutter F       fraction of the frame interval, default .5, 0 = no motion blur    --subframes N  curved motion blur
  --depth N         bounces, default 12                    --bits 8|16   PPM depth (default 16 for final, else 8)
  --no-exr --no-ppm --skip-existing --no-reorder
  --dry             build scenes and print sizes only, no GPU       --selftest    check GPU ray hits on the first frame
)";

int main(int argc, char** argv) {
  Options O; std::string frames = "0"; int step = 1; auto val = [&](int& i) -> std::string { if (++i >= argc) die(std::string("missing value after ") + argv[i - 1]); return argv[i]; }; auto num = [&](int& i) { std::string v = val(i); char* e; float x = std::strtof(v.c_str(), &e); if (*e || e == v.c_str()) die("not a number: " + v); return x; };
  for (int i = 1; i < argc; i++) { std::string a = argv[i];
    if (a == "--scene") O.scene = val(i); else if (a == "--frames") frames = val(i); else if (a == "--step") step = int(num(i)); else if (a == "--fps") O.fps = num(i); else if (a == "--width") O.w = int(num(i)); else if (a == "--height") O.h = int(num(i)); else if (a == "--out") O.out = val(i); else if (a == "--spp") O.spp = int(num(i)); else if (a == "--max-spp") O.maxSpp = int(num(i)); else if (a == "--noise") O.noise = num(i); else if (a == "--max-seconds") O.maxSeconds = num(i);
    else if (a == "--quality") { std::string q = val(i); O.quality = q == "draft" ? 0 : q == "preview" ? 1 : q == "final" ? 2 : -1; if (O.quality < 0) die("--quality draft|preview|final"); }
    else if (a == "--denoise") { O.denoise = 1; if (i + 1 < argc && argv[i + 1][0] != '-') O.denoise = clampf(num(i)); } else if (a == "--vary-noise") O.varyNoise = true; else if (a == "--shutter") O.shutter = num(i); else if (a == "--subframes") O.sub = std::max(1, int(num(i))); else if (a == "--depth") O.depth = int(num(i)); else if (a == "--bits") O.bits = int(num(i));
    else if (a == "--no-exr") O.exr = false; else if (a == "--no-ppm") O.ppm = false; else if (a == "--skip-existing") O.skip = true; else if (a == "--no-reorder") O.reorder = false; else if (a == "--dry") O.dry = true; else if (a == "--selftest") O.selftest = true; else if (a == "--help" || a == "-h") { std::fputs(kHelp, stdout); std::printf("scenes:"); for (int k = 0; k < kNumScenes; k++) std::printf(" %s", kScenes[k].name); std::puts(""); return 0; } else die("unknown option " + a + " (see --help)"); }
  SceneFn fn = nullptr; for (int k = 0; k < kNumScenes; k++) if (O.scene == kScenes[k].name) fn = kScenes[k].fn; if (!fn) die("scene '" + O.scene + "' is not in this build (see --help)");
  if (O.w < 8 || O.h < 8 || O.w > 16384 || O.h > 16384 || O.fps <= 0 || O.shutter < 0 || O.shutter > 1 || (O.bits && O.bits != 8 && O.bits != 16)) die("option out of range"); int ps[3] = {16, 64, 256}, pm[3] = {64, 512, 4096}; float pn[3] = {.03f, .012f, .005f};
  if (O.spp <= 0) O.spp = ps[O.quality]; else if (O.maxSpp <= 0) O.maxSpp = O.spp * 8; if (O.maxSpp <= 0) O.maxSpp = pm[O.quality]; O.maxSpp = std::max(O.maxSpp, O.spp); if (O.noise < 0) O.noise = pn[O.quality]; if (!O.bits) O.bits = O.quality == 2 ? 16 : 8; O.frames = parseFrames(frames, std::max(1, step)); std::filesystem::create_directories(O.out);
  auto path = [&](int f, const char* ext) { char b[32]; std::snprintf(b, sizeof b, "_%05d.%s", f, ext); return O.out + "/" + O.scene + b; };
  if (O.skip) std::erase_if(O.frames, [&](int f) { return (!O.exr || std::filesystem::exists(path(f, "exr"))) && (!O.ppm || std::filesystem::exists(path(f, "ppm"))); }); if (O.frames.empty()) { std::puts("nothing to do"); return 0; } if (O.selftest) O.frames.resize(1);

  Queue<std::unique_ptr<Job>> jobs(1); Queue<Image> images(2); std::atomic<bool> failed{false};
  std::thread builder([&] { try {
    float dt = O.shutter / O.fps / O.sub; RenderOpts ro; ro.width = O.w; ro.height = O.h; ro.spp = O.spp; ro.depth = O.depth; ro.quality = O.quality;
    for (int f : O.frames) for (int k = 0; k < O.sub; k++) { double t0 = now(); auto j = std::make_unique<Job>(); j->frame = f; j->sub = k; j->nsub = O.sub; j->t = float(double(f) / O.fps + double(dt) * k); Scene a, b; auto cfg = [&](Scene& s) { s.width = O.w; s.height = O.h; s.quality = O.quality; s.shutter = dt; }; cfg(a); cfg(b); fn(a, j->t);
      bool two = dt > 0 && !a.selfMotion; if (two) { b.shutterPass = true; fn(b, float(double(f) / O.fps + double(dt) * (k + 1))); } j->F = packScene(a, two ? &b : nullptr, dt, ro, O.varyNoise ? f : 0); validate(j->F); j->build = now() - t0; jobs.push(std::move(j)); } }
    catch (const std::exception& e) { die(std::string("scene build failed: ") + e.what()); } jobs.close(); });
  if (O.dry) { while (auto j = jobs.pop()) { Flat& F = (*j)->F; size_t mt = 0; double it = 0; for (auto& m : F.mesh) mt += m->tri.size(); size_t mov = 0; for (auto& i : F.inst) { it += double(F.mesh[i.mesh]->tri.size()); mov += i.moving; } std::printf("%s %05d build %.2fs: %zu tris, %zu spheres, %zu fibres, %zu instances (%zu moving) of %zu meshes = %zu unique, %.1fM instanced tris; %zu materials, %d lights, %d volumes, motion %d\n", O.scene.c_str(), (*j)->frame, (*j)->build, F.tri.size(), F.balls.size(), F.rounds.size(), F.inst.size(), mov, F.mesh.size(), mt, it * 1e-6, F.mats.size(), F.g.nlight, F.g.nvol, F.g.motion); std::fflush(stdout); } builder.join(); return 0; }
  std::vector<std::thread> wr; if (!O.selftest) for (int k = 0; k < O.writers; k++) wr.emplace_back([&] { while (auto m = images.pop()) { if (O.exr && !writeExr(path(m->frame, "exr"), O.w, O.h, m->rgba.data())) { std::fprintf(stderr, "micro: cannot write EXR for frame %d\n", m->frame); failed = true; } if (O.ppm) { std::vector<uint16_t> px(size_t(O.w) * O.h * 3); develop(m->post, O.w, O.h, m->rgba.data(), px.data(), uint32_t(m->frame)); if (!writePpm(path(m->frame, "ppm"), O.w, O.h, px.data(), O.bits)) { std::fprintf(stderr, "micro: cannot write PPM for frame %d\n", m->frame); failed = true; } } } });
  int rc = 0; double t0 = now(); { Renderer R(O); while (auto j = jobs.pop()) { if (O.selftest) { R.upload((*j)->F); rc = R.selftest() ? 0 : 2; continue; } Image im; if (R.render(**j, im)) images.push(std::move(im)); } }
  builder.join(); images.close(); for (auto& t : wr) t.join(); std::printf("%s: %zu frame%s in %.1f s\n", failed ? "FAILED WRITES" : "done", O.frames.size(), O.frames.size() == 1 ? "" : "s", now() - t0); return failed ? 1 : rc;
}
