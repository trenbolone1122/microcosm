// Dense grids: majorant-block DDA, delta tracking (scatter), smooth march (absorb + emit), ratio-tracked shadows.
#pragma once
#include "surface.h"
struct GridRay { V3 o, d; float t0, t1; };  // o,d in voxel units
MHD bool gridClip(const GVol& v, V3 o, V3 d, float tmax, GridRay& r) {
  r.t0 = 0; r.t1 = tmax;
  for (int i = 0; i < 3; i++) { if (fabsf(d[i]) < 1e-12f) { if (o[i] < v.lo[i] || o[i] > v.hi[i]) return false; continue; } float k = 1 / d[i], a = (v.lo[i] - o[i]) * k, b = (v.hi[i] - o[i]) * k; r.t0 = mx(r.t0, mn(a, b)); r.t1 = mn(r.t1, mx(a, b)); }
  r.o = (o - v.lo) * v.inv; r.d = d * v.inv; return r.t0 < r.t1;
}
template <class F> MHD void gridWalk(const GVol& v, const GridRay& r, F f) {  // f(ta, tb, majorants) -> true to stop
  V3 p = (r.o + r.d * r.t0) * .125f, d = r.d * .125f; int n[3] = {v.mx, v.my, v.mz}, c[3], st[3]; float tn[3], dt[3];
  for (int i = 0; i < 3; i++) { c[i] = int(clampf(floorf(p[i]), 0, n[i] - 1.f)); st[i] = d[i] > 0 ? 1 : -1; if (fabsf(d[i]) < 1e-12f) { tn[i] = 1e30f; dt[i] = 1e30f; } else { dt[i] = fabsf(1 / d[i]); tn[i] = r.t0 + ((d[i] > 0 ? c[i] + 1.f : float(c[i])) - p[i]) / d[i]; } }
  float t = r.t0;
  for (int it = 0; it < 1024; it++) {
    int a = tn[0] < tn[1] ? (tn[0] < tn[2] ? 0 : 2) : (tn[1] < tn[2] ? 1 : 2); float e = mn(tn[a], r.t1);
    if (e > t) { V2 m = v.maj[(size_t(c[2]) * v.my + c[1]) * v.mx + c[0]]; if ((m.x > 0 || m.y > 0) && f(t, e, m)) return; t = e; }
    if (tn[a] >= r.t1) return; c[a] += st[a]; if (c[a] < 0 || c[a] >= n[a]) return; tn[a] += dt[a];
  }
}
MHD size_t voxelAt(const GVol& v, V3 q, Sampler& s, bool& in) {  // stochastic trilinear: unbiased, one fetch
  int x = int(floorf(q.x - .5f + s.r())), y = int(floorf(q.y - .5f + s.r())), z = int(floorf(q.z - .5f + s.r()));
  in = x >= 0 && y >= 0 && z >= 0 && x < v.nx && y < v.ny && z < v.nz; return in ? (size_t(z) * v.ny + y) * v.nx + x : 0;
}
MHD float gridScatter(const GVol& v, V3 o, V3 d, float tmax, Sampler& s, float simil) {  // free-flight distance, or tmax
  GridRay r; if (!v.scatter || !gridClip(v, o, d, tmax, r)) return tmax; float hit = tmax, k = v.ss * simil;
  gridWalk(v, r, [&](float a, float b, V2 m) { float M = m.x * simil; if (M <= 0) return false;
    for (float t = a;;) { t -= logf(1 - s.r()) / M; if (t >= b) return false; bool in; size_t i = voxelAt(v, r.o + r.d * t, s, in); if (in && s.r() * M < v.scatter[i] * k) { hit = t; return true; } } });
  return hit;
}
MHD V3 gridAlbedo(const GVol& v, V3 p, Sampler& s) {
  if (!v.tint) return v.albedo; V3 q = (p - v.lo) / (v.hi - v.lo) * V3(float(v.tx), float(v.ty), float(v.tz)); auto C = [](float a, int n) { int i = int(floorf(a)); return i < 0 ? 0 : (i >= n ? n - 1 : i); };
  return v.albedo * v.tint[(size_t(C(q.z - .5f + s.r(), v.tz)) * v.ty + C(q.y - .5f + s.r(), v.ty)) * v.tx + C(q.x - .5f + s.r(), v.tx)];
}
MHD V3 gridEmit(const GScene& S, const GVol& v, V3 o, V3 d, float tmax, Sampler& s, float time, bool want, V3& Trgb) {  // integrates emission (when wanted), returns absorption in Trgb
  V3 L(0.f); float Tr = 1; Trgb = V3(1.f); GridRay r; if ((!v.fire && !v.absorb && !v.glow) || !gridClip(v, o, d, tmax, r)) return L;
  if (v.fire) { if (want) return fireEmit(v, S.bbLut, o, d, r.t0, r.t1, time, Trgb); Trgb = fireShadow(v, o, d, r.t0, r.t1, time, 0.f); return L; }
  gridWalk(v, r, [&](float a, float b, V2 m) { if (m.y <= 0) return false; int n = int(ceilf((b - a) / v.step)); n = n < 1 ? 1 : n; float h = (b - a) / n;
    for (int i = 0; i < n; i++) { bool in; size_t k = voxelAt(v, r.o + r.d * (a + (i + s.r()) * h), s, in); if (!in) continue;
      float A = v.absorb ? v.absorb[k] * v.as : 0.f, e = expf(-A * h); V3 j(0.f);
      if (v.kelvin && A > 0) { float x = (v.kelvin[k] - 500.f) * .125f; if (x > 0) { x = mn(x, 510.f); int q = int(x); j = mix(S.bbLut[q], S.bbLut[q + 1], x - q) * (v.es * (1 - e)); } }
      if (v.glow) j += v.glowColor * (v.glow[k] * h); L += j * Tr; Tr *= e; if (Tr < 1e-4f) return true; }
    return false; });
  Trgb = V3(Tr); return L;
}
MHD V3 gridShadow(const GVol& v, V3 o, V3 d, float tmax, Sampler& s, float simil, float time) {
  GridRay r; if (!gridClip(v, o, d, tmax, r)) return V3(1.f); float T = 1, ks = v.ss * simil;
  if (v.fire) return fireShadow(v, o, d, r.t0, r.t1, time, simil);
  gridWalk(v, r, [&](float a, float b, V2 m) { float M = m.x * simil + (v.absorb ? m.y : 0.f); if (M <= 0) return false;
    for (float t = a;;) { t -= logf(1 - s.r()) / M; if (t >= b) return false; bool in; size_t i = voxelAt(v, r.o + r.d * t, s, in); if (in) T *= 1 - ((v.scatter ? v.scatter[i] * ks : 0.f) + (v.absorb ? v.absorb[i] * v.as : 0.f)) / M;
      if (T < .1f) { if (s.r() > T * 5) { T = 0; return true; } T = mx(T, .2f); } } });
  return V3(T);
}
