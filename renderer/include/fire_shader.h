// Shot 06 flame optics, shared by host scenes, the CPU checker and OptiX device code.
//
// The solver's smooth state (Z mixture fraction, B burn progress, S soot) is reconstructed with a C1 spline and only THEN
// turned into temperature, soot and blue emission. Those laws are sharply peaked in Z, so the luminous sheets come out finer
// than a voxel while every shape, motion and flicker still belongs to the simulation. There is no noise texture and no random
// number anywhere in this file: the same ray always returns the same value.
//
//   soot      absorption k(lambda) = soot * S / lambda (Rayleigh limit), emission = k * Planck(T) (Kirchhoff)
//   blue zone CH*/C2* bands follow the fuel burning rate: per sheet area ~ |grad Z|, so bright at the anchored base, gone at the tip
//   motion    the state is carried along the gas velocity inside the shutter
#pragma once
#include "micro_math.h"

struct FireParams {
  float soot = .08f;               // absorption per mm at 550 nm where S = 1
  float emit = 3.2f;               // radiance of an opaque 1800 K body
  float blue = .015f;              // radiance of a blue sheet seen face on, per unit |grad Z| (1/mm)
  float shutter = 0;               // seconds, set by the packer
  V3 band{.881f, 1.018f, 1.21f};     // 550 nm / effective wavelength of linear R, G, B
  V3 blueColor{.03f, .42f, 1.f};   // CH* 431 nm + C2* Swan bands (473, 516 nm): red kept low, or the rim turns lavender against the soot
  float zst = .22f, heat = 1850, rich = .62f, round = .03f;  // T = 300 + B * adiabatic(Z), same law as match_sim.h
  float zblue = .20f, wblue = .022f, quench = .5f;  // position and width of the blue sheet in Z; |grad Z| (1/mm) where stretch starts to put it out
};

MHD float fireHeat(const FireParams& p, float Z) {  // K above ambient at B = 1
  float a = Z / p.zst, b = 1 - p.rich * (Z - p.zst) / (1 - p.zst), c = a - b;
  return p.heat * mx(0.f, a + b - sqrtf(c * c + p.round)) * .5f;
}
MHD float fireKelvin(const FireParams& p, float Z, float B) { return 300 + B * fireHeat(p, Z); }
// Soot does not survive on the air side of the sheet. The grid smears that burnout over a cell or two; this restores it.
MHD float fireSoot(const FireParams& p, float Z, float S) { return S > 0 ? S * smoothstep(.35f * p.zst, .90f * p.zst, Z) : 0.f; }
MHD V3 firePlanck(const V3* lut, float T) {  // 512 entries, 500 K + 8 K each, luminance relative to 1800 K
  float x = (T - 500.f) * .125f; if (!(x > 0)) return V3(0.f); x = mn(x, 510.f); int i = int(x); return mix(lut[i], lut[i + 1], x - i);
}

// ---- state reconstruction. q = position in voxel units, voxel i has its centre at i + .5
struct FireState { V3 s, dx, dy, dz; };  // each V3 holds (Z, B, S); d* = derivative per voxel
MHD int fireClampI(int i, int n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); }
template <class Vol> MHD FireState fireSpline(const Vol& v, V3 q) {  // 27-tap quadratic B-spline with gradient
  float w[3][3], g[3][3]; int id[3][3]; const int n[3] = {v.nx, v.ny, v.nz};
  for (int a = 0; a < 3; a++) {
    float f = floorf(q[a]), u = q[a] - f - .5f, l = .5f - u, r = .5f + u; int i = int(f);
    w[a][0] = .5f * l * l; w[a][1] = .75f - u * u; w[a][2] = .5f * r * r; g[a][0] = -l; g[a][1] = -2 * u; g[a][2] = r;
    for (int k = 0; k < 3; k++) id[a][k] = fireClampI(i + k - 1, n[a]);
  }
  FireState o{V3(0.f), V3(0.f), V3(0.f), V3(0.f)};
  for (int k = 0; k < 3; k++) {
    V3 s(0.f), dx(0.f), dy(0.f);
    for (int j = 0; j < 3; j++) {
      const V3* p = v.fire + (size_t(id[2][k]) * v.ny + id[1][j]) * v.nx; V3 a = p[id[0][0]], b = p[id[0][1]], c = p[id[0][2]];
      V3 m = a * w[0][0] + b * w[0][1] + c * w[0][2]; s += m * w[1][j]; dy += m * g[1][j]; dx += (a * g[0][0] + b * g[0][1] + c * g[0][2]) * w[1][j];
    }
    o.s += s * w[2][k]; o.dx += dx * w[2][k]; o.dy += dy * w[2][k]; o.dz += s * g[2][k];
  }
  return o;
}
MHD V3 fireLinear(const V3* f, int nx, int ny, int nz, V3 q) {  // 8 taps
  float x = clampf(q.x - .5f, 0, nx - 1.f), y = clampf(q.y - .5f, 0, ny - 1.f), z = clampf(q.z - .5f, 0, nz - 1.f);
  int i = int(x), j = int(y), k = int(z); x -= i; y -= j; z -= k; int I = i + 1 < nx ? 1 : 0; size_t Y = j + 1 < ny ? nx : 0, Z = k + 1 < nz ? size_t(nx) * ny : 0;
  const V3* p = f + (size_t(k) * ny + j) * nx + i;
  return mix(mix(mix(p[0], p[I], x), mix(p[Y], p[Y + I], x), y), mix(mix(p[Z], p[Z + I], x), mix(p[Z + Y], p[Z + Y + I], x), y), z);
}
template <class Vol> MHD V3 fireBack(const Vol& v, V3 q, float time) {  // where the gas now at q was when the shutter opened
  if (!v.fireVel || !(time > 0) || !(v.fp.shutter > 0)) return q;
  V3 u = fireLinear(v.fireVel, v.vx, v.vy, v.vz, q * V3(float(v.vx) / v.nx, float(v.vy) / v.ny, float(v.vz) / v.nz));
  return q - u * v.inv * (time * v.fp.shutter);
}

// ---- block walker over v.maj (8^3 voxels per block, y > 0 where there is fire), near to far. o, d in voxel units, t in mm.
template <class Vol, class F> MHD void fireWalk(const Vol& v, V3 o, V3 d, float t0, float t1, F f) {  // f(ta, tb, block) -> true to stop
  const int n[3] = {v.mx, v.my, v.mz}; int c[3], st[3]; float tn[3], dt[3], t = t0;
  for (int i = 0; i < 3; i++) {
    float p = (o[i] + d[i] * t0) * .125f, e = d[i] * .125f; c[i] = fireClampI(int(floorf(p)), n[i]); st[i] = e > 0 ? 1 : -1;
    if (fabsf(e) < 1e-12f) { tn[i] = dt[i] = 1e30f; } else { dt[i] = fabsf(1 / e); tn[i] = t0 + ((e > 0 ? c[i] + 1.f : float(c[i])) - p) / e; }
  }
  for (int it = 0; it < 1024; it++) {
    int a = tn[0] < tn[1] ? (tn[0] < tn[2] ? 0 : 2) : (tn[1] < tn[2] ? 1 : 2); float e = mn(tn[a], t1);
    if (e > t) { V2 m = v.maj[(size_t(c[2]) * v.my + c[1]) * v.mx + c[0]]; if ((m.x > 0 || m.y > 0) && f(t, e, m)) return; t = e; }
    if (tn[a] >= t1) return; c[a] += st[a]; if (c[a] < 0 || c[a] >= n[a]) return; tn[a] += dt[a];
  }
}

// ---- radiance along a ray, Tr = transmittance per channel. o, d in world mm, t0..t1 already clipped to the box, time 0..1
// across the shutter. The state is read about once per voxel, joined by cubics that respect its gradient, and the optics are
// integrated on that curve with as many substeps as the flame sheet needs. No start offset is needed: see check/fire_test.cpp.
template <class Vol> MHD V3 fireEmit(const Vol& v, const V3* bbLut, V3 o, V3 d, float t0, float t1, float time, V3& Tr) {
  const FireParams& p = v.fp; V3 L(0.f), T(1.f); o = (o - v.lo) * v.inv; d = d * v.inv;
  float vox = 1 / mx(length(d), 1e-12f), last = -1e30f; V3 qa(0.f); FireState A{V3(0.f), V3(0.f), V3(0.f), V3(0.f)};
  fireWalk(v, o, d, t0, t1, [&](float ta, float tb, V2 m) {
    if (m.y <= 0) return false;
    int n = int(ceilf((tb - ta) / vox - .05f)); n = n < 1 ? 1 : n; float h = (tb - ta) / n;
    if (fabsf(ta - last) > 1e-4f * vox) { qa = fireBack(v, o + d * ta, time); A = fireSpline(v, qa); }
    for (int i = 1; i <= n; i++) {
      V3 qb = fireBack(v, o + d * (ta + h * i), time); FireState B = fireSpline(v, qb); V3 e = qb - qa;  // e also carries the shutter shear
      if (A.s.z > 1e-4f || B.s.z > 1e-4f || (mx(A.s.y, B.s.y) > .1f && mx(A.s.x, B.s.x) > .1f)) {
        V3 ma = A.dx * e.x + A.dy * e.y + A.dz * e.z, mb = B.dx * e.x + B.dy * e.y + B.dz * e.z, D = B.s - A.s;
        V3 c2 = D * 3.f - ma * 2.f - mb, c3 = ma + mb - D * 2.f;
        int k = 1 + int(mn(7.f, (fabsf(ma.x) + fabsf(mb.x) + fabsf(D.x)) * 14.f + fabsf(D.y) * 5.f)); float u = 1.f / k, l = h * u;
        V3 gz = (V3(A.dx.x, A.dy.x, A.dz.x) + V3(B.dx.x, B.dy.x, B.dz.x)) * .5f * v.inv; float g2 = dot(gz, gz); g2 /= 1 + sqrtf(g2) / p.quench;
        float z0 = A.s.x, h0 = tanhf((z0 - p.zblue) / p.wblue);
        for (int j = 0; j < k; j++) {
          float x = (j + .5f) * u, x1 = (j + 1) * u; V3 s = A.s + (ma + (c2 + c3 * x) * x) * x; float z1 = A.s.x + (ma.x + (c2.x + c3.x * x1) * x1) * x1;
          float Z = mx(s.x, 0.f), K = fireKelvin(p, Z, clampf(s.y)), h1 = tanhf((z1 - p.zblue) / p.wblue), dz = z1 - z0;
          // blue sheet: exact integral of the sech^2 profile over the substep, so a sheet thinner than a step is never missed
          if (p.blue > 0 && K > 1300) { float b = fabsf(dz) > 1e-4f ? (h1 - h0) / (2 * dz) : (1 - h0 * h0) / (2 * p.wblue); L += T * p.blueColor * (p.blue * g2 * b * l * smoothstep(1300, 1900, K)); }
          float a = p.soot * fireSoot(p, Z, s.z);
          if (a > 1e-7f) { V3 r = expv(p.band * (-a * l)); if (K > 900) L += T * (V3(1.f) - r) * firePlanck(bbLut, K) * p.emit; T *= r; }
          z0 = z1; h0 = h1;
        }
      }
      A = B; qa = qb;
    }
    last = tb; return T.x < 1e-4f;
  });
  Tr = T; return L;
}
// ---- transmittance only, for shadow rays and for paths that must not see the emission: linear filter, two-voxel steps.
// Smoke scattered out of the beam is included, scaled by simil (0 leaves it out, for callers that track scattering themselves).
template <class Vol> MHD V3 fireShadow(const Vol& v, V3 o, V3 d, float t0, float t1, float time, float simil = 1) {
  const FireParams& p = v.fp; o = (o - v.lo) * v.inv; d = d * v.inv; float vox = 2 / mx(length(d), 1e-12f), a = 0, b = 0, ks = v.scatter ? v.ss * simil : 0.f;
  fireWalk(v, o, d, t0, t1, [&](float ta, float tb, V2 m) {
    bool soot = m.y > 1e-5f, smoke = ks > 0 && m.x > 0; if (!soot && !smoke) return false;
    int n = int(ceilf((tb - ta) / vox - .05f)); n = n < 1 ? 1 : n; float h = (tb - ta) / n;
    for (int i = 0; i < n; i++) {
      V3 q = o + d * (ta + (i + .5f) * h);
      if (soot) { V3 s = fireLinear(v.fire, v.nx, v.ny, v.nz, fireBack(v, q, time)); a += fireSoot(p, s.x, s.z) * h; }
      if (smoke) {
        float x = clampf(q.x - .5f, 0, v.nx - 1.01f), y = clampf(q.y - .5f, 0, v.ny - 1.01f), z = clampf(q.z - .5f, 0, v.nz - 1.01f); int X = int(x), Y = int(y), Z = int(z); x -= X; y -= Y; z -= Z;
        const float* f = v.scatter + (size_t(Z) * v.ny + Y) * v.nx + X; size_t r = v.nx, l = size_t(v.nx) * v.ny;
        b += h * mix(mix(mix(f[0], f[1], x), mix(f[r], f[r + 1], x), y), mix(mix(f[l], f[l + 1], x), mix(f[l + r], f[l + r + 1], x), y), z);
      }
    }
    return a * p.soot + b * ks > 12.f;
  });
  return expv(p.band * (-a * p.soot) - V3(b * ks));
}
// ---- packer: bound for maj.y of block (X, Y, Z) = first voxel of the block, apron included. 0 = nothing to integrate.
MHD float fireBlockMax(const FireParams& p, const V3* fire, int nx, int ny, int nz, V3 inv, const V3* vel, int vx, int vy, int vz, int X, int Y, int Z) {
  float zLo = 1e9f, zHi = 0, b = 0, s = 0; int g[3] = {1, 1, 1};
  if (vel && p.shutter > 0) {  // gas can arrive from further away while the shutter is open
    const int V[3] = {vx, vy, vz}, N[3] = {nx, ny, nz}, C[3] = {X, Y, Z}; int a[3], e[3]; V3 m(0.f);
    for (int i = 0; i < 3; i++) { a[i] = fireClampI(C[i] * V[i] / N[i] - 1, V[i]); e[i] = fireClampI((C[i] + 8) * V[i] / N[i] + 1, V[i]); }
    for (int k = a[2]; k <= e[2]; k++) for (int j = a[1]; j <= e[1]; j++) for (int i = a[0]; i <= e[0]; i++) m = maxv(m, absv(vel[(size_t(k) * vy + j) * vx + i]));
    for (int i = 0; i < 3; i++) g[i] += int(ceilf(mn(m[i] * inv[i] * p.shutter, 24.f)));
  }
  for (int k = fireClampI(Z - g[2], nz); k <= fireClampI(Z + 7 + g[2], nz); k++) for (int j = fireClampI(Y - g[1], ny); j <= fireClampI(Y + 7 + g[1], ny); j++) for (int i = fireClampI(X - g[0], nx); i <= fireClampI(X + 7 + g[0], nx); i++) {
    V3 q = fire[(size_t(k) * ny + j) * nx + i]; zLo = mn(zLo, q.x); zHi = mx(zHi, q.x); b = mx(b, q.y); s = mx(s, q.z);
  }
  if (s > 1e-3f && zHi > .35f * p.zst) return mx(p.soot * s * maxc(p.band), 2e-5f);
  return p.blue > 0 && b > .3f && zLo < p.zblue + 4 * p.wblue && zHi > p.zblue - 4 * p.wblue ? 1e-6f : 0.f;
}
