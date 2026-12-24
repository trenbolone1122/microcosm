// OptiX device program. All shading runs in the ray generation program (path.h); traversal only finds hits.
#include "launch.h"
#include "path.h"
extern "C" { __constant__ Launch P; }
static __forceinline__ __device__ float3 f3(V3 v) { return make_float3(v.x, v.y, v.z); }
static __forceinline__ __device__ V3 v3(float3 v) { return V3(v.x, v.y, v.z); }

struct Rt {
  __forceinline__ __device__ Hit closest(V3 o, V3 d, float tmax, float time, bool passOnly) {
    optixTraverse(P.world, f3(o), f3(d), 0.f, tmax, time, OptixVisibilityMask(passOnly ? 2 : 3), OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0);
    Hit h; h.t = tmax; h.kind = h.prim = 0; h.u = h.v = 0; h.inst = -1; if (!optixHitObjectIsHit()) return h;
    int id = int(optixHitObjectGetInstanceId()); h.t = optixHitObjectGetRayTmax(); h.prim = int(optixHitObjectGetPrimitiveIndex());
    if (id < ID_BALL || id >= ID_INST) { h.kind = 1; h.u = __uint_as_float(optixHitObjectGetAttribute_0()); h.v = __uint_as_float(optixHitObjectGetAttribute_1()); } else h.kind = id < ID_ROUND ? 2 : 3;
    if (id >= ID_INST) h.inst = id - ID_INST; else h.prim += P.base[id];
    return h;
  }
  __forceinline__ __device__ bool occluded(V3 o, V3 d, float tmax, float time) {
    optixTraverse(P.world, f3(o), f3(d), 0.f, tmax, time, OptixVisibilityMask(1), OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0, 1, 0);
    return optixHitObjectIsHit();
  }
  __forceinline__ __device__ void reorder(const GScene& S, const Hit& h) { if (P.reorder) optixReorder(h.kind ? unsigned(hitMat(S, h) & 31) + 1u : 0u, 6u); }
};

extern "C" __global__ void __intersection__round() {
  const GScene& S = *P.scene; int id = int(optixGetInstanceId()), i = int(optixGetPrimitiveIndex()) + P.base[id]; float time = S.motion ? optixGetRayTime() : 0.f;
  V3 a, b; float ra, rb;
  if (id < ID_ROUND) { const GBall& q = S.ball[i]; a = b = S.motion ? mix(q.c, q.c1, time) : q.c; ra = rb = q.r; }
  else { const GRound& q = S.round[i]; a = q.a; b = q.b; ra = q.ra; rb = q.rb; if (S.motion) { a = mix(a, q.a1, time); b = mix(b, q.b1, time); } }
  float t = hitRound(v3(optixGetObjectRayOrigin()), v3(optixGetObjectRayDirection()), a, ra, b, rb, optixGetRayTmin(), optixGetRayTmax()); if (t > 0) optixReportIntersection(t, 0);
}

extern "C" __global__ void __raygen__path() {
  uint32_t px = P.list[optixGetLaunchIndex().x], n0 = P.count[px]; int x = int(px % uint32_t(P.width)), y = int(px / uint32_t(P.width)); size_t N = size_t(P.width) * P.height;
  const GScene& S = *P.scene; Rt rt; V3 sum(0.f), al(0.f), nr(0.f); float gw = 0; int got = 0;
  for (int k = 0; k < P.spp; k++) {
    uint32_t i = n0 + uint32_t(k); Aov a; Path<Rt> p(S, rt, Sampler(px, i, S.seed)); sum += p.run(float(x), float(y), a); got++; al += a.albedo * a.w; nr += a.normal * a.w; gw += a.w;
    if ((i + 1) % kBlock == 0 || k + 1 == P.spp) { F4& b = P.bucket[size_t(i / kBlock % kBuckets) * N + px]; b.x += sum.x; b.y += sum.y; b.z += sum.z; b.w += float(got); sum = V3(0.f); got = 0; }
  }
  F4 &A = P.albedo[px], &B = P.normal[px]; A.x += al.x; A.y += al.y; A.z += al.z; A.w += gw; B.x += nr.x; B.y += nr.y; B.z += nr.z; P.count[px] = n0 + uint32_t(P.spp);
}

// Buckets -> pixel. Outlier buckets are trimmed in proportion to their inequality (Gini), so a converged pixel keeps the plain
// mean and a firefly is dropped (Buisine et al. 2021). Also gives the error estimate in display units.
extern "C" __global__ void __raygen__resolve() {
  uint3 ix = optixGetLaunchIndex(); size_t N = size_t(P.width) * P.height, px = size_t(ix.y) * P.width + ix.x; V3 m[kBuckets]; float l[kBuckets], w[kBuckets]; int n = 0;
  for (int k = 0; k < kBuckets; k++) { F4 b = P.bucket[k * N + px]; if (b.w <= 0) continue; V3 c = V3(b.x, b.y, b.z) / b.w; float y = luma(c); int j = n++; for (; j > 0 && l[j - 1] > y; j--) { l[j] = l[j - 1]; m[j] = m[j - 1]; w[j] = w[j - 1]; } l[j] = y; m[j] = c; w[j] = b.w; }
  V3 c(0.f); float e = 1e3f;
  if (n > 0) {
    float s = 0, g = 0; for (int k = 0; k < n; k++) { s += l[k]; g += (k + 1) * l[k]; } float G = s > 1e-12f ? clampf(2 * g / (n * s) - (n + 1.f) / n) : 0.f;
    int cut = n >= 4 ? int(mn(G * n * .5f + .25f, (n - 1) / 2.f)) : 0; float W = 0; for (int k = cut; k < n - cut; k++) { c += m[k] * w[k]; W += w[k]; } c /= W;
    if (n >= 4) {
      V3 av(0.f), v(0.f); for (int k = 0; k < n; k++) av += m[k] / float(n); for (int k = 0; k < n; k++) v += (m[k] - av) * (m[k] - av); v = v / float(n * (n - 1));
      V3 x = c * P.exposure; float sd = 0; for (int i = 0; i < 3; i++) { float d = .4545f * powf(mx(x[i], 0.f) + .004f, -.545f) / sq(1 + .15f * mx(x[i], 0.f)); sd += (i == 1 ? .5f : .25f) * v[i] * sq(P.exposure * d); } e = sqrtf(sd);
    }
  }
  F4 A = P.albedo[px], B = P.normal[px]; float k = 1.f / mx(A.w, 1e-6f); V3 nn = V3(B.x, B.y, B.z) * k;  // world space, as the AOV denoiser expects
  P.gAlbedo[px] = {clampf(A.x * k), clampf(A.y * k), clampf(A.z * k), 1}; P.gNormal[px] = {nn.x, nn.y, nn.z, 0}; P.hdr[px] = {c.x, c.y, c.z, 1}; P.err[px] = e;
}
extern "C" __global__ void __raygen__mask() {
  uint3 ix = optixGetLaunchIndex(); int x = int(ix.x), y = int(ix.y); size_t px = size_t(y) * P.width + x; float s = 0, w = 0;
  for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) { int a = x + i, b = y + j; if (a < 0 || b < 0 || a >= P.width || b >= P.height) continue; float k = 1.f / (1 + i * i + j * j); s += k * sq(P.err[size_t(b) * P.width + a]); w += k; }
  float e = mx(sqrtf(s / w), .5f * P.err[px]); P.mask[px] = e > P.threshold ? (int(P.count[px]) < P.maxSpp ? 1 : 2) : 0;  // 1: sample again, 2: still noisy at the sample cap
}
// Denoised result only where noise is left: converged texture stays exactly as rendered.
extern "C" __global__ void __raygen__blend() {
  uint3 ix = optixGetLaunchIndex(); size_t px = size_t(ix.y) * P.width + ix.x; F4 a = P.hdr[px], b = P.den[px]; float s = 0, w = 0; int x = int(ix.x), y = int(ix.y);
  for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) { int c = x + i, r = y + j; if (c < 0 || r < 0 || c >= P.width || r >= P.height) continue; s += sq(P.err[size_t(r) * P.width + c]); w += 1; }
  float k = P.denoise * smoothstep(.0008f, .003f, sqrtf(s / w)); auto f = [&](float p, float q) { return q == q ? p + (mx(q, 0.f) - p) * k : p; }; P.out[px] = {f(a.x, b.x), f(a.y, b.y), f(a.z, b.z), 1};
}
// Traversal self-test: hit data must agree with the ray. x = position error relative to offset size, y = kind, z = |normal|, w = shadow/closest agreement.
extern "C" __global__ void __raygen__check() {
  uint3 ix = optixGetLaunchIndex(); uint32_t px = ix.y * uint32_t(P.width) + ix.x; const GScene& S = *P.scene; Rt rt; Sampler q(px, 0, 77u); const GCam& c = S.cam0; V2 u = q.v2(); float time = S.motion ? q.r() : 0.f;
  V3 o = c.pos, d = normalize(c.f + c.r * (2 * (ix.x + u.x) / P.width - 1) + c.u * (1 - 2 * (ix.y + u.y) / P.height)); F4 r{0, 0, 1, 1};
  for (int k = 0; k < 2; k++) {
    Hit h = rt.closest(o, d, 1e16f, time, false); if (!h.kind) break; Surf s = fetchHit(S, h, o, d, time); V3 e = s.p - (o + d * h.t); float sc = 2e-5f + 4e-6f * (length(o) + h.t); r.x = mx(r.x, length(e) / sc); r.y = float(h.kind + (h.inst >= 0 ? 3 : 0)); r.z = mn(r.z, length(s.ns));
    bool opaque = !(S.mat[s.mat].flags & F_PASS); if (opaque && !rt.occluded(o, d, h.t * 1.001f + 1e-4f, time)) r.w = 0; V3 n = dot(d, s.ng) < 0 ? s.ng : -s.ng; o = offsetRay(s.p, n); d = cosineDir(n, q.v2());
  }
  P.check[px] = r;
}
