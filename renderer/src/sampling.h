// Owen-scrambled Sobol pairs (Burley 2020) for early dimensions, hashed PCG after that.
#pragma once
#include "micro_math.h"
MHD uint32_t revbits(uint32_t x) {
#if defined(__CUDA_ARCH__)
  return __brev(x);
#else
  x = (x << 16) | (x >> 16); x = ((x & 0x00ff00ffu) << 8) | ((x & 0xff00ff00u) >> 8); x = ((x & 0x0f0f0f0fu) << 4) | ((x & 0xf0f0f0f0u) >> 4);
  x = ((x & 0x33333333u) << 2) | ((x & 0xccccccccu) >> 2); return ((x & 0x55555555u) << 1) | ((x & 0xaaaaaaaau) >> 1);
#endif
}
MHD uint32_t lkPermute(uint32_t x, uint32_t s) { x += s; x ^= x * 0x6c50b47cu; x ^= x * 0xb82f1e52u; x ^= x * 0xc7afe638u; x ^= x * 0x8d22f6e6u; return x; }
MHD uint32_t owen(uint32_t x, uint32_t s) { return revbits(lkPermute(revbits(x), s)); }
MHD uint32_t sobolY(uint32_t i) {  // second Sobol dimension (Pascal matrix), closed form: subset-XOR transform
  i ^= i >> 16; i ^= (i & 0xff00ff00u) >> 8; i ^= (i & 0xf0f0f0f0u) >> 4; i ^= (i & 0xccccccccu) >> 2; i ^= (i & 0xaaaaaaaau) >> 1;
  return revbits(i);
}
struct Sampler {
  uint32_t idx, seed, dim, rng;
  MHD Sampler(uint32_t pixel, uint32_t sample, uint32_t frame) : idx(sample), seed(hashu(pixel, frame * 0x9e3779b9u + 7u)), dim(0), rng(0) { rng = hashu(seed, sample + 0x1234567u); }
  MHD float r() { rng = rng * 747796405u + 2891336453u; uint32_t w = ((rng >> ((rng >> 28u) + 4u)) ^ rng) * 277803737u; return u01((w >> 22u) ^ w); }  // cheap, unstratified
  MHD V2 v2() {
    if (dim >= 20u) return {r(), r()};
    uint32_t h = hashu(seed, 0xa511e9b3u + dim++), i = owen(idx, h);
    return {u01(owen(revbits(i), h * 0x2c1b3c6du + 1u)), u01(owen(sobolY(i), h * 0x297a2d39u + 3u))};
  }
  MHD float f() { return v2().x; }
};
MHD V2 disk(V2 u) {  // concentric
  float a = 2 * u.x - 1, b = 2 * u.y - 1; if (a == 0 && b == 0) return {0, 0};
  float r, p; if (fabsf(a) > fabsf(b)) { r = a; p = (kPi / 4) * (b / a); } else { r = b; p = kPi / 2 - (kPi / 4) * (a / b); }
  return {r * cosf(p), r * sinf(p)};
}
MHD V3 cosineDir(V3 n, V2 u) { V2 d = disk(u); V3 t, b; onb(n, t, b); return normalize(t * d.x + b * d.y + n * sqrtf(mx(0.f, 1 - d.x * d.x - d.y * d.y))); }
MHD V3 sphereDir(V2 u) { float z = 1 - 2 * u.x, r = sqrtf(mx(0.f, 1 - z * z)), p = kTau * u.y; return {r * cosf(p), r * sinf(p), z}; }
MHD float hgPhase(float c, float g) { float d = 1 + g * g - 2 * g * c; return (1 - g * g) / (4 * kPi * mx(d * sqrtf(mx(d, 0.f)), 1e-7f)); }  // c = dot(wi_travel, wo_travel)
MHD V3 hgSample(V3 d, float g, V2 u) {
  float c = fabsf(g) < 1e-3f ? 1 - 2 * u.x : (1 + g * g - sq((1 - g * g) / (1 + g - 2 * g * u.x))) / (2 * g);
  c = clampf(c, -1, 1); float s = sqrtf(mx(0.f, 1 - c * c)), p = kTau * u.y; V3 t, b; onb(d, t, b);
  return normalize(t * (s * cosf(p)) + b * (s * sinf(p)) + d * c);
}
// wavelength in nm -> linear RGB weight whose mean over 400..700 is (1,1,1)
MHD V3 lambdaWeight(float l) {
  auto G = [&](float c, float s) { float x = (l - c) / s; return expf(-.5f * x * x); };
  return {3.00466f * G(605, 36) + 0.75729f * G(436, 16), 3.41969f * G(545, 35), 4.85493f * G(455, 25)};
}
MHD float cauchy(float ior, float disp, float l) { float il = 1e6f / (l * l); return ior + disp * (il - 3.3058f) / 1.9103f; }  // disp = nF - nC, 550 nm reference
