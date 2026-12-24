// Microcosm - math + procedural noise shared by host scenes, the CPU checker and OptiX device code.
#pragma once
#include <cmath>
#include <cstdint>
#if defined(__CUDACC__)
#define MHD __host__ __device__ __forceinline__
#else
#define MHD inline
#endif

constexpr float kPi = 3.14159265358979f, kTau = 6.28318530717959f, kInvPi = 0.318309886183791f;

struct V2 { float x = 0, y = 0; };
struct V3 {
  float x, y, z;
  constexpr V3() = default;
  MHD constexpr explicit V3(float s) : x(s), y(s), z(s) {}
  MHD constexpr V3(float a, float b, float c) : x(a), y(b), z(c) {}
  MHD float& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
  MHD float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};
MHD constexpr V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
MHD constexpr V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
MHD constexpr V3 operator*(V3 a, V3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
MHD constexpr V3 operator/(V3 a, V3 b) { return {a.x / b.x, a.y / b.y, a.z / b.z}; }
MHD constexpr V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
MHD constexpr V3 operator*(float s, V3 a) { return a * s; }
MHD constexpr V3 operator/(V3 a, float s) { return a * (1.f / s); }
MHD constexpr V3 operator+(V3 a, float s) { return {a.x + s, a.y + s, a.z + s}; }
MHD constexpr V3 operator-(V3 a, float s) { return {a.x - s, a.y - s, a.z - s}; }
MHD constexpr V3 operator-(V3 a) { return {-a.x, -a.y, -a.z}; }
MHD V3& operator+=(V3& a, V3 b) { a = a + b; return a; }
MHD V3& operator-=(V3& a, V3 b) { a = a - b; return a; }
MHD V3& operator*=(V3& a, V3 b) { a = a * b; return a; }
MHD V3& operator*=(V3& a, float s) { a = a * s; return a; }
MHD V3& operator/=(V3& a, float s) { a = a / s; return a; }

MHD float mn(float a, float b) { return a < b ? a : b; }
MHD float mx(float a, float b) { return a > b ? a : b; }
MHD float sq(float x) { return x * x; }
MHD float clampf(float x, float a = 0.f, float b = 1.f) { return x < a ? a : (x > b ? b : x); }
MHD float mix(float a, float b, float t) { return a + (b - a) * t; }
MHD V3 mix(V3 a, V3 b, float t) { return a + (b - a) * t; }
MHD float smoothstep(float a, float b, float x) { float t = clampf((x - a) / (b - a)); return t * t * (3.f - 2.f * t); }
MHD float smootherstep(float a, float b, float x) { float t = clampf((x - a) / (b - a)); return t * t * t * (t * (t * 6.f - 15.f) + 10.f); }
MHD float remap(float x, float a, float b, float c, float d) { return c + (d - c) * clampf((x - a) / (b - a)); }
MHD float fractf(float x) { return x - floorf(x); }
MHD float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
MHD V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
MHD float length(V3 a) { return sqrtf(dot(a, a)); }
MHD float length2(V3 a) { return dot(a, a); }
MHD V3 normalize(V3 a) { float l = dot(a, a); return l > 1e-30f ? a * (1.f / sqrtf(l)) : V3(0, 1, 0); }
MHD V3 absv(V3 a) { return {fabsf(a.x), fabsf(a.y), fabsf(a.z)}; }
MHD V3 minv(V3 a, V3 b) { return {mn(a.x, b.x), mn(a.y, b.y), mn(a.z, b.z)}; }
MHD V3 maxv(V3 a, V3 b) { return {mx(a.x, b.x), mx(a.y, b.y), mx(a.z, b.z)}; }
MHD V3 expv(V3 a) { return {expf(a.x), expf(a.y), expf(a.z)}; }
MHD V3 powv(V3 a, float p) { return {powf(a.x, p), powf(a.y, p), powf(a.z, p)}; }
MHD float maxc(V3 a) { return mx(a.x, mx(a.y, a.z)); }
MHD float luma(V3 a) { return 0.2126f * a.x + 0.7152f * a.y + 0.0722f * a.z; }
MHD V3 reflect(V3 d, V3 n) { return d - n * (2.f * dot(d, n)); }
MHD void onb(V3 n, V3& t, V3& b) {  // Duff et al. 2017
  float s = n.z >= 0.f ? 1.f : -1.f, a = -1.f / (s + n.z), c = n.x * n.y * a;
  t = {1.f + s * n.x * n.x * a, s * c, -s * n.x};
  b = {c, s + n.y * n.y * a, -n.y};
}
MHD V3 rotateAxis(V3 v, V3 axis, float ang) {
  float c = cosf(ang), s = sinf(ang);
  return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1.f - c));
}
MHD V3 srgb(float r, float g, float b) {  // display sRGB 0..1 -> linear albedo
  auto f = [](float c) { return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f); };
  return {f(r), f(g), f(b)};
}
MHD V3 hex(uint32_t h) { return srgb(((h >> 16) & 255) / 255.f, ((h >> 8) & 255) / 255.f, (h & 255) / 255.f); }

// ---- hashing and noise ------------------------------------------------------------------------
MHD uint32_t hashu(uint32_t x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
MHD uint32_t hashu(uint32_t a, uint32_t b) { return hashu(a ^ (hashu(b) + 0x9e3779b9U + (a << 6) + (a >> 2))); }
MHD uint32_t hash3i(int x, int y, int z, uint32_t seed = 0) {
  uint32_t h = uint32_t(x) * 0x8da6b343U ^ uint32_t(y) * 0xd8163841U ^ uint32_t(z) * 0xcb1ab31fU ^ seed * 0x9e3779b9U;
  return hashu(h);
}
MHD float u01(uint32_t h) { return float(h >> 8) * (1.f / 16777216.f); }
MHD float hash1(uint32_t i, uint32_t seed = 0) { return u01(hashu(i, seed)); }  // deterministic per-index random 0..1
MHD V3 hash3(uint32_t i, uint32_t seed = 0) {
  uint32_t h = hashu(i, seed), g = hashu(h + 1u), k = hashu(g + 1u);
  return {u01(h), u01(g), u01(k)};
}
MHD float gradDot(uint32_t h, float x, float y, float z) {
  h &= 15u;
  float u = h < 8u ? x : y, v = h < 4u ? y : ((h == 12u || h == 14u) ? x : z);
  return ((h & 1u) ? -u : u) + ((h & 2u) ? -v : v);
}
MHD float noise(V3 p, uint32_t seed = 0) {  // gradient noise, about -1..1
  float fx = floorf(p.x), fy = floorf(p.y), fz = floorf(p.z);
  int X = int(fx), Y = int(fy), Z = int(fz);
  float x = p.x - fx, y = p.y - fy, z = p.z - fz;
  auto q = [](float t) { return t * t * t * (t * (t * 6.f - 15.f) + 10.f); };
  float u = q(x), v = q(y), w = q(z);
  auto g = [&](int i, int j, int k) { return gradDot(hash3i(X + i, Y + j, Z + k, seed), x - i, y - j, z - k); };
  return mix(mix(mix(g(0, 0, 0), g(1, 0, 0), u), mix(g(0, 1, 0), g(1, 1, 0), u), v),
             mix(mix(g(0, 0, 1), g(1, 0, 1), u), mix(g(0, 1, 1), g(1, 1, 1), u), v), w);
}
MHD float fbm(V3 p, int oct = 5, float gain = 0.5f, float lac = 2.03f, uint32_t seed = 0) {  // about -1..1
  float a = 1.f, s = 0.f, n = 0.f;
  for (int i = 0; i < oct; i++) { s += a * noise(p, seed + uint32_t(i) * 17u); n += a; a *= gain; p = p * lac + 11.7f; }
  return s / n;
}
MHD float ridged(V3 p, int oct = 5, float gain = 0.5f, float lac = 2.03f, uint32_t seed = 0) {  // 0..1, crests at 1
  float a = 1.f, s = 0.f, n = 0.f;
  for (int i = 0; i < oct; i++) { float r = 1.f - fabsf(noise(p, seed + uint32_t(i) * 17u)); s += a * r * r; n += a; a *= gain; p = p * lac + 11.7f; }
  return s / n;
}
struct Cell { float f1, f2; uint32_t id; };  // nearest, second-nearest distance, stable cell id
MHD Cell voronoi(V3 p, float jitter = 1.f, uint32_t seed = 0) {
  int X = int(floorf(p.x)), Y = int(floorf(p.y)), Z = int(floorf(p.z));
  Cell c{1e9f, 1e9f, 0};
  for (int k = -1; k <= 1; k++) for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
    uint32_t h = hash3i(X + i, Y + j, Z + k, seed), g = hashu(h + 1u), l = hashu(g + 1u);
    V3 q{X + i + .5f + jitter * (u01(h) - .5f), Y + j + .5f + jitter * (u01(g) - .5f), Z + k + .5f + jitter * (u01(l) - .5f)};
    float d = length2(q - p);
    if (d < c.f1) { c.f2 = c.f1; c.f1 = d; c.id = h; } else if (d < c.f2) c.f2 = d;
  }
  c.f1 = sqrtf(c.f1); c.f2 = sqrtf(c.f2);
  return c;
}
