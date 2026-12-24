// Host side of fire_shader.h: turns the flame solver output into a Volume and into matching light power. Include after scene_api.h.
#pragma once
#include "scene_api.h"
#include "fire_shader.h"

struct FireLook {
  float soot = .08f, emit = 3.2f, blue = .015f;  // see FireParams
  float smoke = .03f;                       // smoke scattering per mm where K = 1
  V3 smokeColor{.74f, .86f, 1.f};           // fine particles scatter short wavelengths more
  float fade = 7;                           // cells over which the flame fades out at the box faces
  float smokeFade = .30f;                   // same for the smoke, as a fraction of the grid width: a cut plume shows as a box
  bool legacy = false;                      // also fill absorb / kelvin / glow for tools that read those
};
// RGB radiance gained per mm by an optically thin parcel. Use it for the sampled lights, so they always match the visible flame.
inline V3 fireEmission(const FireParams& p, float Z, float B, float S) {
  float a = p.soot * fireSoot(p, Z, S), T = fireKelvin(p, Z, B); return a > 0 && T > 900 ? p.band * blackbodyColor(T) * (a * p.emit * blackbodyPower(T)) : V3(0.f);
}
// Fl = m06::FlameOut: nx ny nz h lo Z B S K solid, optional U ux uy uz (mm per screen second)
template <class Fl> void fireFill(const Fl& f, const FireLook& k, Volume& v) {
  const int nx = f.nx, ny = f.ny, nz = f.nz; const size_t N = size_t(nx) * ny * nz, Y = nx, P = size_t(nx) * ny;
  v.nx = nx; v.ny = ny; v.nz = nz; v.lo = f.lo; v.hi = f.lo + V3(nx * f.h, ny * f.h, nz * f.h);
  v.fireP.soot = k.soot; v.fireP.emit = v.emitScale = k.emit; v.fireP.blue = k.blue; v.albedo = k.smokeColor; v.lightsSurfaces = false;
  auto fade = [&](int i, int j, int l, float w) { return smoothstep(0.f, w, float(std::min({i, nx - 1 - i, j, ny - 1 - j, l, nz - 1 - l}))); };
  auto side = [&](int i, int j, int l) { float w = k.smokeFade * nx; return smoothstep(0.f, w, float(std::min({i, nx - 1 - i, ny - 1 - j, l, nz - 1 - l}))) * smoothstep(0.f, k.fade, float(j)); };
  // Cells inside the match hold boundary data, not gas. Carry the surrounding gas two cells inwards instead, so the spline
  // does not see a false flame sheet on the surface.
  std::vector<V3> a(N); std::vector<uint8_t> ok(N);
  parallelFor(nz, [&](int l) { for (size_t c = l * P; c < (l + 1) * P; c++) { ok[c] = !f.solid[c]; a[c] = ok[c] ? V3(f.Z[c], f.B[c], f.S[c]) : V3(0.f); } }, 4);
  for (int it = 0; it < 2; it++) {
    std::vector<uint8_t> was = ok; const std::vector<V3> b = a;
    parallelFor(nz, [&](int l) { for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
      size_t c = l * P + j * Y + i; if (was[c]) continue; V3 s(0.f); float w = 0; auto nb = [&](bool in, size_t e) { if (in && was[e]) { s += b[e]; w += 1; } };
      nb(i > 0, c - 1); nb(i + 1 < nx, c + 1); nb(j > 0, c - Y); nb(j + 1 < ny, c + Y); nb(l > 0, c - P); nb(l + 1 < nz, c + P); if (w > 0) { a[c] = s / w; ok[c] = 1; } } }, 4);
  }
  // Undo the softening of the quadratic B-spline (first-order inverse), then fade the box faces.
  v.fire.resize(N); v.scatter.resize(N);
  parallelFor(nz, [&](int l) { for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
    size_t c = l * P + j * Y + i; float e = fade(i, j, l, k.fade); V3 q = a[c];
    if (i > 0 && j > 0 && l > 0 && i + 1 < nx && j + 1 < ny && l + 1 < nz) q += (q * 6.f - a[c - 1] - a[c + 1] - a[c - Y] - a[c + Y] - a[c - P] - a[c + P]) * .125f;
    q = maxv(q, V3(0.f)); v.fire[c] = {mn(q.x, 1.f), mn(q.y, 1.f) * e, q.z < 1e-3f ? 0.f : q.z * e};
    float T = fireKelvin(v.fireP, f.Z[c], f.B[c]); v.scatter[c] = f.solid[c] ? 0.f : f.K[c] * k.smoke * side(i, j, l) * (1 - smoothstep(900.f, 1500.f, T)); } }, 4);
  if (f.U.size() == size_t(f.ux) * f.uy * f.uz && !f.U.empty()) { v.fireVel = f.U; v.vx = f.ux; v.vy = f.uy; v.vz = f.uz; }
  if (!k.legacy) return;
  v.absorb.resize(N); v.kelvin.resize(N); v.glow.assign(N, 0.f);
  parallelFor(nz, [&](int l) { for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
    size_t c = l * P + j * Y + i; const V3 q = v.fire[c]; const FireParams& p = v.fireP; float T = v.kelvin[c] = fireKelvin(p, q.x, q.y); v.absorb[c] = k.soot * fireSoot(p, q.x, q.z);
    if (i > 0 && j > 0 && l > 0 && i + 1 < nx && j + 1 < ny && l + 1 < nz) {
      V3 g = V3(v.fire[c + 1].x - v.fire[c - 1].x, v.fire[c + Y].x - v.fire[c - Y].x, v.fire[c + P].x - v.fire[c - P].x) / (2 * f.h); float u = std::tanh((q.x - p.zblue) / p.wblue);
      v.glow[c] = k.blue * dot(g, g) * (1 - u * u) / (2 * p.wblue) * smoothstep(1300.f, 1900.f, T); } } }, 4);
  v.glowColor = v.fireP.blueColor;
}
