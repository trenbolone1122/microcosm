// Out-of-focus room behind the balloon, fully procedural: no photograph and no stored image.
// The smooth steel intake cowl of a wind tunnel, its dark mouth behind the balloon, a column and one soft band of light. They are ray-marched once
// in code under a diffused area light broken up organically, defocused, and shown on a plane that follows the camera.
// Emission only: no lights, no textures, nothing depends on t. No noise or dither is added.
#pragma once
#include "scene_api.h"
namespace labplate {
constexpr float kGain = 1.f;                       // overall brightness of the room
constexpr float kBack = 1000.f, kOver = 1.12f;     // mm behind the camera target, size relative to the frame
constexpr float kSoft = .0135f;                    // defocus, gaussian sigma in frame heights
constexpr int kW = 640, kH = 360;
namespace room {  // metres, camera at the origin looking along -Z
struct Hit { float d; int id; };                   // 0 cowl, 1 column, 2 inside of the tunnel
inline V3 axisO() { return {1.42f, .10f, -12.2f}; }  // centre of the mouth
inline V3 axisD() { static const V3 d = normalize(V3(-.78f, .02f, -.62f)); return d; }
inline float tor(float q, float s, float R, float r) { return std::hypot(q - R, s) - r; }
inline Hit map(V3 p) {
  const V3 a = p - axisO(); const float s = dot(a, axisD()), q = length(a - axisD() * s);
  const float R = 3.10f - .16f * smoothstep(.2f, 3.3f, s);                                    // spun cowl, barely tapered
  float cowl = std::max({std::fabs(q - R) - .05f, -s, s - 3.4f}) * .9f; cowl = smin(cowl, tor(q, s - .02f, 3.04f, .17f), .12f);  // rolled intake lip
  float duct = std::max({std::fabs(q - 2.45f) - .05f, 3.1f - s, s - 14.f}) * .95f; duct = smin(duct, tor(q, s - 3.72f, 2.50f, .11f), .05f); duct = std::min(duct, tor(q, s - 7.2f, 2.50f, .10f));  // tunnel body and its flanges
  cowl = std::min(cowl, duct);
  const float col = std::hypot(p.x + 3.02f, p.z + 10.2f) - .17f;
  Hit h{cowl, q < R - .02f && s > .02f && s < 3.3f ? 2 : 0}; if (col < h.d) h = {col, 1}; return h;
}
inline V3 normalAt(V3 p) { const float e = .004f; const V3 a{e, -e, -e}, b{-e, -e, e}, c{-e, e, -e}, d{e, e, e}; return normalize(a * map(p + a).d + b * map(p + b).d + c * map(p + c).d + d * map(p + d).d); }
inline float open(V3 p, V3 to) {  // soft shadow towards an area light
  const V3 v = to - p; const float L = length(v); const V3 d = v / L; float t = .08f, k = 1; for (int i = 0; i < 40 && t < L; i++) { const float h = map(p + d * t).d; k = std::min(k, .5f + .5f * h / (.12f * t)); if (k <= 0) return 0; t += std::clamp(h, .04f, .8f); } return k * k * (3 - 2 * k);
}
inline float gloss(V3 n, V3 v, V3 l, float a) {  // GGX lobe times cosine, height-correlated masking
  const float nl = dot(n, l), nv = std::max(dot(n, v), .03f); if (nl <= 0) return 0; const V3 h = normalize(v + l); const float nh = dot(n, h), a2 = a * a, k = nh * nh * (a2 - 1) + 1;
  return a2 / (kPi * k * k) * .5f / (nl * std::sqrt(nv * nv * (1 - a2) + a2) + nv * std::sqrt(nl * nl * (1 - a2) + a2)) * nl;
}
inline float cloud(V3 p, uint32_t k) { const V3 o(k * 7.3f, k * 3.1f, k * 5.7f); const V3 w{fbm(p * .7f + o, 2), fbm(p * .7f + o + V3(9.2f, 1.7f, 4.4f), 2), fbm(p * .7f + o + V3(3.3f, 8.1f, 2.6f), 2)}; return fbm(p + o + w * 1.1f, 3); }  // slow, folded variation
inline float breakup(V3 p) {  // the key passes hanging diffusion: uneven, leaning bands with no edges and no repeat
  const float u = p.x * .86f + p.y * .50f, v = -p.x * .50f + p.y * .86f, n = cloud(V3(u * .22f, v * .62f, p.z * .2f), 1), m = cloud(V3(u * .5f, v * .5f, p.z * .3f), 2);
  return std::max(.10f, 1.f + -1.4f * n + -.9f * m);
}
inline V3 streak(V3 d) {  // one broad, leaning, uneven band of diffused light, high on the right
  const float x = d.x / -d.z, y = d.y / -d.z, c = std::cos(.40f), s = std::sin(.40f), n = cloud(V3(x * 4.5f, y * 7, 0), 3), u = (x - .205f) * c + (y - .118f) * s, v = -(x - .205f) * s + (y - .118f) * c + .022f * n;
  return V3(.040f, .040f * 1.27f, .040f * 1.60f) * (std::exp(-sq(v / .040f) - sq(u / .13f)) * std::max(.15f, 1 + 1.1f * n));
}
inline V3 wall(V3 d) { return V3(.0010f, .0012f, .0015f) + V3(.0035f, .0044f, .0055f) * std::exp(-sq((d.x / -d.z + .30f) / .12f) - sq((d.y / -d.z - .16f) / .10f)) + streak(d); }  // far wall, almost black
inline V3 shade(V3 d) {
  float t = 7; Hit h{1, 0}; for (int i = 0; i < 140 && t < 28; i++) { h = map(d * t); if (h.d < .0004f * t) break; t += h.d; }
  if (t >= 28 || h.d > .02f) return wall(d);
  const V3 p = d * t, v = -d; V3 n = normalAt(p); const float rough = h.id == 1 ? .42f : .47f, a = rough * rough; V3 L(0.f);
  if (h.id == 0) { const float e = .15f; auto f = [&](V3 q) { return cloud(q * .75f, 5); }; const V3 g{f(p + V3(e, 0, 0)) - f(p - V3(e, 0, 0)), f(p + V3(0, e, 0)) - f(p - V3(0, e, 0)), f(p + V3(0, 0, e)) - f(p - V3(0, 0, e))}; n = normalize(n - (g - n * dot(g, n)) * (.07f / (2 * e))); }  // hand-rolled sheet is never perfectly true
  struct Card { V3 c, u, w, e; }; static const Card K[2] = {{{-7.4f, 4.3f, -8.6f}, {.9f, 0, -1.5f}, {.5f, 2.1f, .3f}, {.80f, .95f, 1.13f}}, {{5.8f, 6.8f, -13.f}, {.9f, 0, .9f}, {-.5f, .8f, .5f}, {.30f, .36f, .44f}}};
  const V3 f0 = h.id == 2 ? V3(.032f, .034f, .037f) : V3(.50f, .515f, .53f);
  for (const Card& c : K) { V3 s(0.f); for (int j = 0; j < 5; j++) for (int i = 0; i < 5; i++) { const V3 l = c.c + c.u * (i * .5f - 1) + c.w * (j * .5f - 1) - p; const float r2 = dot(l, l); const V3 w = l / std::sqrt(r2); s += c.e * ((gloss(n, v, w, a) + .16f * std::max(0.f, dot(n, w)) / kPi) * 60.f / (25 * r2)); } if (maxc(s) > 1e-6f) L += s * (open(p + n * .03f, c.c) * (&c == K ? breakup(p) : 1.f)); }
  L += V3(.010f, .012f, .015f) * (h.id == 2 ? .1f : .5f + .5f * n.y) + V3(.020f, .013f, .008f) * (h.id == 2 ? 0.f : sq(std::max(0.f, .3f - .7f * n.y)));  // cool room fill, a trace of warm bounce from below
  L = L * f0 * std::exp(-.07f * std::max(0.f, t - 11.f)); if (h.id == 2) L += streak(d); return L;
}
inline const std::vector<V3>& plate() {  // top row first, linear radiance
  static const std::vector<V3> P = [] {
    std::vector<V3> a(size_t(kW) * kH), b(a.size()); const float th = std::tan(9.5f * kPi / 180) * kOver;
    parallelFor(kH, [&](int j) { for (int i = 0; i < kW; i++) { const float x = 2 * (i + .5f) / kW - 1, y = 1 - 2 * (j + .5f) / kH, X = x * kOver * 16 / 9, Y = y * kOver; V3 c = shade(normalize(V3(x * th * 16 / 9, y * th, -1)));
      c = c * (.24f * mix(1.f, .42f, smoothstep(-.25f, .75f, X)) * mix(.35f, 1.f, smoothstep(-1.05f, .25f, Y))); a[size_t(j) * kW + i] = c / (1 + maxc(c) / .16f); } }, 4);  // flagged off behind the needle drive and towards the floor; a soft shoulder tames glints
    const float sg = kSoft * kH / kOver; const int r = int(3.5f * sg) + 1; std::vector<float> g(2 * r + 1); float sum = 0; for (int k = -r; k <= r; k++) sum += g[k + r] = std::exp(-.5f * sq(k / sg)); for (float& x : g) x /= sum;
    parallelFor(kH, [&](int j) { for (int i = 0; i < kW; i++) { V3 s(0.f); for (int k = -r; k <= r; k++) s += a[size_t(j) * kW + std::clamp(i + k, 0, kW - 1)] * g[k + r]; b[size_t(j) * kW + i] = s; } }, 8);
    parallelFor(kH, [&](int j) { for (int i = 0; i < kW; i++) { V3 s(0.f); for (int k = -r; k <= r; k++) s += b[size_t(std::clamp(j + k, 0, kH - 1)) * kW + i] * g[k + r]; a[size_t(j) * kW + i] = s; } }, 8);
    return a; }();
  return P;
}
}  // namespace room
inline V3 look(float x, float y) {  // x, y in 0..1 from the top left; smooth cubic, so no grid can show
  static const std::vector<V3>& P = room::plate(); x = x * kW - .5f; y = y * kH - .5f; const float fx = std::floor(x), fy = std::floor(y), u = x - fx, v = y - fy; V3 s(0.f);
  auto w = [](float t, float* k) { const float q = 1 - t; k[0] = q * q * q / 6; k[1] = (3 * t * t * t - 6 * t * t + 4) / 6; k[2] = (3 * q * q * q - 6 * q * q + 4) / 6; k[3] = t * t * t / 6; };
  float a[4], b[4]; w(u, a); w(v, b); for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) s += P[size_t(std::clamp(int(fy) + j - 1, 0, kH - 1)) * kW + std::clamp(int(fx) + i - 1, 0, kW - 1)] * (a[i] * b[j]); return s;
}
inline void add(Scene& s, float) {
  Mat m = diffuseMat(V3(0.f), 1.f); m.name = "room, out of focus"; m.spec = 0; m.emit = V3(kGain); m.emitCol = true; const int id = s.mat(m);
  static const Mesh unit = [] { constexpr int nx = 800, ny = 450; Mesh q;  // colours never change; positions follow the camera below
    for (int j = 0; j <= ny; j++) for (int i = 0; i <= nx; i++) { const float x = float(i) / nx, y = float(j) / ny; q.pos.push_back({2 * x - 1, 2 * y - 1, 0}); q.col.push_back(look(x, 1 - y)); }
    for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) { const int a = j * (nx + 1) + i, b = a + 1, c = a + nx + 1; q.tri.push_back({a, b, c + 1}); q.tri.push_back({a, c + 1, c}); }
    return q; }();
  const Camera& c = s.cam; const V3 v = normalize(c.pos - c.target), r = normalize(cross(c.up, v)), u = cross(v, r), o = c.target - v * kBack;
  const float h = length(o - c.pos) * std::tan(c.vfov * kPi / 360) * kOver, w = h * (s.width > 0 && s.height > 0 ? float(s.width) / s.height : 16.f / 9);
  Mesh p = unit; p.nrm.assign(p.pos.size(), v); p.vel.assign(p.pos.size(), V3(0.f)); for (V3& q : p.pos) q = o + r * (q.x * w) + u * (q.y * h);
  s.add(std::move(p), id);
}
}  // namespace labplate
