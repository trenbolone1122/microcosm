// Dust-laden air for shot 05. One source, two back ends: powder_sim.cu builds it for CUDA, powder.cpp for CPU threads.
// Particles carry the powder. A MAC grid holds the air. Each step: grains -> grid (mass, momentum), mixture velocity,
// vorticity confinement, variable-density projection with a gas-release source (multigrid), grid -> grains with drag
// and sub-grid turbulence, MacCormack self-advection of the air. Units mm, ms; density 1 = packed powder.
#pragma once
#include "micro_math.h"
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace powder {
struct Grain {
  V3 x; float m; V3 v; float tau; V3 kickV; float kick;  // tau: drag time; kick: time the escaping gas throws it (<0 none)
  float r, q, depth; uint32_t id; float open;             // q: gas release factor; depth below the skin at rest; open: time the pressure drop reaches it, held still before
};
struct DustGrid { int nx = 0, ny = 0, nz = 0; float h = 1; V3 org{0, 0, 0}; size_t cells() const { return size_t(nx) * ny * nz; } };
struct DustStep { float dt, tau, gas, gasT, confine, grip, turb, drag; int cycles; float tol; };
struct WallSample { V3 x, v; float w; };  // sliding latex near the powder surface
struct DustSolver {
  virtual ~DustSolver() = default;
  virtual void step(const DustStep& s, const std::vector<WallSample>& wall) = 0;
  virtual void grains(std::vector<Grain>& out) = 0;
  virtual void save(std::vector<char>& state) = 0;
  virtual bool load(const std::vector<char>& state, size_t nGrains) = 0;
  virtual const char* name() const = 0;
  float lastRes = 0; int its = 0;  // relative residual of the latest pressure solve, total solver iterations
};

// ---- latex: explicit neo-Hookean membrane on structured panels, gathered per vertex (no atomics, repeatable)
struct ShapeTab {  // signed distance of the lathe-shaped powder body in (radius, y)
  static constexpr float cell = .5f, yMin = -62; const float* sd; int gr, gy;
  MHD float dist(V3 q, V3* n) const {
    float r = sqrtf(q.x * q.x + q.z * q.z), a = clampf(r / cell, 0, gr - 1.01f), b = clampf((q.y - yMin) / cell, 0, gy - 1.01f); int i = int(a), j = int(b); a -= i; b -= j;
    const float* g = &sd[j * gr + i]; float d00 = g[0], d10 = g[1], d01 = g[gr], d11 = g[gr + 1];
    if (n) { float dr = mix(d10 - d00, d11 - d01, b) / cell, dy = mix(d01 - d00, d11 - d10, a) / cell, ir = 1.f / mx(r, 1e-5f); *n = normalize(V3(q.x * ir * dr, dy, q.z * ir * dr)); }
    return mix(mix(d00, d10, a), mix(d01, d11, a), b);
  }
};
MHD float dentShape(float r) { const float r0 = .10f, b = 8.f; return logf(1 + b / (r + r0 * expf(-r / r0))) * .22756f * expf(-sq(r / 17.f)); }
MHD float needleRadius(float z) { return z < 0 ? 0 : .012f + .62f * powf(clampf(z / 15.f), .82f); }
struct LatexCfg { V3 punct, punctN, needle, tip; float dentPop, sFix, dt, mu, rho, gc; int coarse; };  // gc: tearing energy, uJ/mm^2 = J/m^2
MHD float coreDist(const ShapeTab& T, const LatexCfg& C, V3 p, float tau, V3* n) {  // packed powder as the latex feels it: it sags, spreads and fills the dent
  V3 q = p; q.y += .5f * 9.81e-3f * tau * tau; float d = T.dist(q, n) - .10f * smoothstep(0.f, .05f, tau) - .02f * tau * tau - .1f * mx(0.f, tau - 1.f); V3 e = p - C.punct; float l2 = dot(e, e);
  if (l2 < 900) { V3 ep = e - C.needle * dot(e, C.needle), eq = ep - C.needle * (dot(ep, C.punctN) / dot(C.needle, C.punctN)); d += C.dentPop * dentShape(mx(length(ep), length(eq) * .8f)) * (1 - smoothstep(.02f, .6f, tau)) * -dot(C.needle, C.punctN); }
  return d;
}
struct LTri { int a, b, c; float i00, i01, i11, A; };
struct LVert { int adj[8]; int nc; int has; float m, s, curl, kbu, kbv; int openL, openR; };  // adj = 3*tri+corner or -1; has bits: 1 left, 2 right, 4 row before, 8 row after
struct LWeld { int a, b, id; };  // id: entry in the table of opening times
// Tearing. The skin can part along given lines; when and how fast is worked out from the strain energy stored ahead of each tip:
// G = 2 K W a (Rivlin-Thomas, K = pi / sqrt(stretch)), a = crack length at rest, limited by the half width of the strip it relaxes;
// it runs only while G > Gc, at v = c_R (1 - Gc / G) (Freund), c_R = .93 of the shear wave speed in the stretched rubber.
struct CrackNode { float ds, cap; int id; int tri[4]; };
struct CrackPath { int first, n, needA, needB; float tough, a0; };  // starts once needA and needB have opened (-1: at once)
struct CrackTip { int i; float adv, a, v, G, vmax, t0, t1; };
struct LatexModel { std::vector<V3> x; std::vector<LTri> tris; std::vector<LVert> verts; std::vector<std::vector<LWeld>> welds; std::vector<CrackNode> nodes; std::vector<CrackPath> paths; int nOpen; std::vector<float> sd; int gr, gy; LatexCfg cfg; };  // each weld list touches a vertex once
struct LatexSolver { virtual ~LatexSolver() = default; virtual void advance(double target) = 0; virtual void positions(std::vector<V3>& x) = 0; virtual void cracks(std::vector<float>& open, std::vector<CrackTip>& tips) = 0; double now = 0; long steps = 0; };

#if defined(__CUDACC__)
#define DUST_FN [=] __device__
#define MHD_LAMBDA __device__
#else
#define DUST_FN [=]
#define MHD_LAMBDA
#endif

namespace dustsim {
constexpr float kAir = .004f, kCap = .02f;  // air/powder density ratio; contrast limit inside the pressure solve
constexpr int kTile = 48;

struct Lv { int nx, ny, nz; float *x, *b, *m, *r; MHD size_t at(int i, int j, int k) const { return i + size_t(nx) * (j + size_t(ny) * k); } };
MHD float faceBeta(float a, float b) { return 1.f / (.5f * (a + b) + kCap); }
MHD void stencil(const Lv& l, int i, int j, int k, float& sum, float& diag) {  // zero pressure on the faces of the box, so every level sees the same box
  size_t o = l.at(i, j, k), Y = l.nx, Z = size_t(l.nx) * l.ny; float m = l.m[o]; sum = 0; diag = 0;
  auto f = [&](bool in, size_t n) { float b = faceBeta(m, in ? l.m[n] : 0.f); diag += in ? b : 2 * b; if (in) sum += b * l.x[n]; };
  f(i > 0, o - 1); f(i < l.nx - 1, o + 1); f(j > 0, o - Y); f(j < l.ny - 1, o + Y); f(k > 0, o - Z); f(k < l.nz - 1, o + Z);
}
struct G {  // plain view handed to kernels
  int nx, ny, nz; float h; V3 org;
  MHD size_t at(int i, int j, int k) const { return i + size_t(nx) * (j + size_t(ny) * k); }
  MHD float tri(const float* u, float a, float b, float c) const {
    a = clampf(a, 0, nx - 1.01f); b = clampf(b, 0, ny - 1.01f); c = clampf(c, 0, nz - 1.01f); int i = int(a), j = int(b), k = int(c); a -= i; b -= j; c -= k;
    const float* g = u + at(i, j, k); size_t Y = nx, Z = size_t(nx) * ny;
    return mix(mix(mix(g[0], g[1], a), mix(g[Y], g[Y + 1], a), b), mix(mix(g[Z], g[Z + 1], a), mix(g[Z + Y], g[Z + Y + 1], a), b), c);
  }
  MHD float face(const float* u, int c, V3 x) const { V3 q = (x - org) * (1 / h); return tri(u, q.x - (c == 0 ? 0.f : .5f), q.y - (c == 1 ? 0.f : .5f), q.z - (c == 2 ? 0.f : .5f)); }
  MHD V3 vel(const float* a, const float* b, const float* c, V3 x) const { return {face(a, 0, x), face(b, 1, x), face(c, 2, x)}; }
  MHD float cen(const float* u, V3 x) const { V3 q = (x - org) * (1 / h); return tri(u, q.x - .5f, q.y - .5f, q.z - .5f); }
  MHD void clampRange(const float* u, int c, V3 x, float& lo, float& hi) const {
    V3 q = (x - org) * (1 / h); int i = int(clampf(q.x - (c == 0 ? 0.f : .5f), 0, nx - 1.01f)), j = int(clampf(q.y - (c == 1 ? 0.f : .5f), 0, ny - 1.01f)), k = int(clampf(q.z - (c == 2 ? 0.f : .5f), 0, nz - 1.01f));
    lo = 1e30f; hi = -1e30f; for (int e = 0; e < 8; e++) { float v = u[at(i + (e & 1), j + (e >> 1 & 1), k + (e >> 2))]; lo = mn(lo, v); hi = mx(hi, v); }
  }
};
MHD V3 tile(const V3* t, V3 p) {
  const int N = kTile; float x = fractf(p.x) * N, y = fractf(p.y) * N, z = fractf(p.z) * N; int i = int(x) % N, j = int(y) % N, k = int(z) % N; x -= int(x); y -= int(y); z -= int(z);
  int i1 = (i + 1) % N, j1 = (j + 1) % N, k1 = (k + 1) % N; auto g = [&](int a, int b, int c) { return t[a + N * (b + N * c)]; };
  return mix(mix(mix(g(i, j, k), g(i1, j, k), x), mix(g(i, j1, k), g(i1, j1, k), x), y), mix(mix(g(i, j, k1), g(i1, j, k1), x), mix(g(i, j1, k1), g(i1, j1, k1), x), y), z);
}

// Dev supplies: float* alloc<T>(n) zeroed, free, toDev, toHost, run(n, f(size_t)), and static add(float*, float)
template <class Dev> struct Solver final : DustSolver {
  Dev dev; DustGrid gr; size_t n = 0, N = 0; Grain* p; V3* noiseT; WallSample* wbuf = nullptr; size_t wcap = 0; std::vector<Lv> lv;
  float *U[3], *S[3], *A[3], *mom[3], *qg, *wall[4], *vort[4], *X, *rows;
  Solver(const std::vector<Grain>& g, const DustGrid& grid, const std::vector<V3>& noise) : gr(grid), n(grid.cells()), N(g.size()) {
    p = dev.template alloc<Grain>(N); dev.toDev(p, g.data(), N); noiseT = dev.template alloc<V3>(noise.size()); dev.toDev(noiseT, noise.data(), noise.size());
    for (auto* a : {U, S, A, mom}) for (int c = 0; c < 3; c++) a[c] = dev.template alloc<float>(n); qg = dev.template alloc<float>(n);
    for (auto& w : wall) w = dev.template alloc<float>(n); for (auto& w : vort) w = dev.template alloc<float>(n);
    X = dev.template alloc<float>(n); rows = dev.template alloc<float>(size_t(gr.ny) * gr.nz);
    int a = gr.nx, b = gr.ny, c = gr.nz; for (;;) { size_t k = size_t(a) * b * c; lv.push_back({a, b, c, dev.template alloc<float>(k), dev.template alloc<float>(k), dev.template alloc<float>(k), dev.template alloc<float>(k)}); if (std::min(a, std::min(b, c)) <= 6) break; a = (a + 1) / 2; b = (b + 1) / 2; c = (c + 1) / 2; }
  }
  ~Solver() override { dev.release(); }
  const char* name() const override { return Dev::label(); }
  void grains(std::vector<Grain>& o) override { o.resize(N); dev.toHost(o.data(), p, N); }
  void save(std::vector<char>& s) override {
    s.resize(N * sizeof(Grain) + 4 * n * 4); char* d = s.data(); dev.toHost((Grain*)d, p, N); d += N * sizeof(Grain); for (float* a : {U[0], U[1], U[2], X}) { dev.toHost((float*)d, a, n); d += n * 4; }
  }
  bool load(const std::vector<char>& s, size_t ng) override {
    if (ng != N || s.size() != N * sizeof(Grain) + 4 * n * 4) return false; const char* d = s.data(); dev.toDev(p, (const Grain*)d, N); d += N * sizeof(Grain); for (float* a : {U[0], U[1], U[2], X}) { dev.toDev(a, (const float*)d, n); d += n * 4; } return true;
  }
  void smooth(const Lv& l, int its, float om) {
    for (int c = 0; c < its * 2; c++) { int col = c & 1; dev.run(size_t(l.ny) * l.nz, DUST_FN(size_t jk) { int j = int(jk % l.ny), k = int(jk / l.ny); for (int i = (j + k + col) & 1; i < l.nx; i += 2) { float s, d; stencil(l, i, j, k, s, d); size_t o = l.at(i, j, k); l.x[o] += om * ((s - l.b[o]) / d - l.x[o]); } }); }
  }
  void cycle(size_t i) {
    const Lv f = lv[i]; if (i + 1 == lv.size()) { smooth(f, 40, 1.3f); return; } smooth(f, 3, 1.15f);
    dev.run(size_t(f.ny) * f.nz, DUST_FN(size_t jk) { int j = int(jk % f.ny), k = int(jk / f.ny); for (int a = 0; a < f.nx; a++) { float s, d; stencil(f, a, j, k, s, d); size_t o = f.at(a, j, k); f.r[o] = f.b[o] - (s - d * f.x[o]); } });
    const Lv c = lv[i + 1];
    dev.run(size_t(c.nx) * c.ny * c.nz, DUST_FN(size_t o) { int a = int(o % c.nx), b = int(o / c.nx % c.ny), k = int(o / c.nx / c.ny); float s = 0; for (int e = 0; e < 8; e++) { int x = 2 * a + (e & 1), y = 2 * b + (e >> 1 & 1), z = 2 * k + (e >> 2); if (x < f.nx && y < f.ny && z < f.nz) s += f.r[f.at(x, y, z)]; } c.b[o] = s * .5f; c.x[o] = 0; });
    cycle(i + 1);
    dev.run(size_t(f.nx) * f.ny * f.nz, DUST_FN(size_t o) {
      int a = int(o % f.nx), b = int(o / f.nx % f.ny), k = int(o / f.nx / f.ny); float s = 0, w = 0;
      for (int e = 0; e < 8; e++) { int x = a / 2 + ((e & 1) ? ((a & 1) ? 1 : -1) : 0), y = b / 2 + ((e & 2) ? ((b & 1) ? 1 : -1) : 0), z = k / 2 + ((e & 4) ? ((k & 1) ? 1 : -1) : 0); float g = ((e & 1) ? .25f : .75f) * ((e & 2) ? .25f : .75f) * ((e & 4) ? .25f : .75f); w += g; if (x < 0 || y < 0 || z < 0 || x >= c.nx || y >= c.ny || z >= c.nz) continue; s += g * c.x[c.at(x, y, z)]; }
      f.x[o] += s; });
    smooth(f, 3, 1.15f);
  }
  double sumDot(const float* a, const float* b) {
    float* w = rows; const int nx = gr.nx; const size_t m = size_t(gr.ny) * gr.nz; dev.run(m, DUST_FN(size_t r) { float t = 0; const float *p = a + r * nx, *q = b + r * nx; for (int i = 0; i < nx; i++) t += p[i] * q[i]; w[r] = t; });
    std::vector<float> h(m); dev.toHost(h.data(), w, m); double t = 0; for (float v : h) t += v; return t;
  }
  void mul(float* out, float* in) { Lv f = lv[0]; f.x = in; dev.run(size_t(f.ny) * f.nz, DUST_FN(size_t jk) { int j = int(jk % f.ny), k = int(jk / f.ny); for (int a = 0; a < f.nx; a++) { float s, d; stencil(f, a, j, k, s, d); size_t o = f.at(a, j, k); out[o] = d * in[o] - s; } }); }
  void coarseMass() {
    for (size_t i = 0; i + 1 < lv.size(); i++) { const Lv f = lv[i], c = lv[i + 1]; dev.run(size_t(c.nx) * c.ny * c.nz, DUST_FN(size_t o) { int a = int(o % c.nx), b = int(o / c.nx % c.ny), k = int(o / c.nx / c.ny); float t = 0; for (int e = 0; e < 8; e++) { int x = 2 * a + (e & 1), y = 2 * b + (e >> 1 & 1), z = 2 * k + (e >> 2); if (x < f.nx && y < f.ny && z < f.nz) t += f.m[f.at(x, y, z)]; } c.m[o] = t * .125f; }); }
  }
  // conjugate gradient, one V-cycle as preconditioner, warm start in X. In: lv[0].b (overwritten). The V-cycle solves sum - diag x = b, hence the signs.
  float solve(int maxIt, float tol) {
    coarseMass(); float *r = lv[0].b, *z = lv[0].x, *P = vort[0], *Q = vort[1], *x = X; const double b2 = sumDot(r, r); mul(Q, x);
    dev.run(n, DUST_FN(size_t o) { r[o] += Q[o]; }); double rz = 0, rr = sumDot(r, r), beta = 0; if (b2 <= 0) return 0;  // r = b - A x with A = sum - diag
    if (rr > b2) { mul(Q, x); dev.run(n, DUST_FN(size_t o) { r[o] -= Q[o]; x[o] = 0; }); rr = b2; }
    for (int it = 0; it < maxIt && rr > double(tol) * tol * b2; it++) {
      dev.run(n, DUST_FN(size_t o) { z[o] = 0; }); cycle(0); double zr = sumDot(z, r); beta = it ? -lastA * sumDot(z, Q) / rz : 0; if (it == 0) beta = 0; rz = zr; const float be = float(beta);
      dev.run(n, DUST_FN(size_t o) { P[o] = z[o] + be * P[o]; }); mul(Q, P); dev.run(n, DUST_FN(size_t o) { Q[o] = -Q[o]; }); const double pq = sumDot(P, Q); if (std::fabs(pq) < 1e-30) break; lastA = zr / pq; const float al = float(lastA);
      dev.run(n, DUST_FN(size_t o) { x[o] += al * P[o]; r[o] -= al * Q[o]; }); rr = sumDot(r, r); its++;
    }
    return lastRes = float(std::sqrt(rr / b2));
  }
  double lastA = 0;
  void step(const DustStep& s, const std::vector<WallSample>& ws) override {
    const G g{gr.nx, gr.ny, gr.nz, gr.h, gr.org}; const float h = g.h, dt = s.dt, tau = s.tau, ih3 = 1 / (h * h * h); const size_t Y = g.nx, Z = size_t(g.nx) * g.ny; Grain* P = p; const Lv l0 = lv[0]; float* mass = l0.m;
    float *u0 = U[0], *u1 = U[1], *u2 = U[2], *s0 = S[0], *s1 = S[1], *s2 = S[2], *a0 = A[0], *a1 = A[1], *a2 = A[2], *m0 = mom[0], *m1 = mom[1], *m2 = mom[2], *q = qg, *w0 = wall[0], *w1 = wall[1], *w2 = wall[2], *w3 = wall[3], *v0 = vort[0], *v1 = vort[1], *v2 = vort[2], *v3 = vort[3];
    const float gasT = s.gasT;
    // gravity, gas kicks, grains to grid
    dev.run(n, DUST_FN(size_t o) { mass[o] = q[o] = m0[o] = m1[o] = m2[o] = w0[o] = w1[o] = w2[o] = w3[o] = 0; });
    dev.run(N, DUST_FN(size_t i) {
      Grain& c = P[i]; const float age = tau + dt - c.open; float rel = 0; if (age > 0) { c.v.y -= 9.81e-3f * dt; if (c.kick >= 0 && c.kick <= tau + dt) { c.v += c.kickV; c.kick = -2; } rel = c.q * smoothstep(0.f, .3f, age) * expf(-age / gasT); }
      if (c.m <= 0) return; V3 t = (c.x - g.org) * (1 / h) - .5f; int a = int(floorf(t.x)), b = int(floorf(t.y)), k = int(floorf(t.z)); if (a < 0 || b < 0 || k < 0 || a > g.nx - 2 || b > g.ny - 2 || k > g.nz - 2) return; t = t - V3(float(a), float(b), float(k)); size_t o = g.at(a, b, k); float m = c.m * ih3;
      for (int e = 0; e < 8; e++) { float w = m * ((e & 1) ? t.x : 1 - t.x) * ((e & 2) ? t.y : 1 - t.y) * ((e & 4) ? t.z : 1 - t.z); size_t z = o + (e & 1) + ((e & 2) ? Y : 0) + ((e & 4) ? Z : 0); Dev::add(mass + z, w); Dev::add(q + z, w * rel); Dev::add(m0 + z, w * c.v.x); Dev::add(m1 + z, w * c.v.y); Dev::add(m2 + z, w * c.v.z); } });
    if (!ws.empty()) {
      if (ws.size() > wcap) { wcap = ws.size() * 3 / 2; wbuf = dev.template alloc<WallSample>(wcap); } dev.toDev(wbuf, ws.data(), ws.size()); const WallSample* W = wbuf;
      dev.run(ws.size(), DUST_FN(size_t i) { V3 t = (W[i].x - g.org) * (1 / h); int a = int(t.x), b = int(t.y), k = int(t.z); if (t.x < 1 || t.y < 1 || t.z < 1 || a > g.nx - 2 || b > g.ny - 2 || k > g.nz - 2) return;
        for (int e = 0; e < 7; e++) { int x = a + (e == 1) - (e == 2), y = b + (e == 3) - (e == 4), z = k + (e == 5) - (e == 6); size_t o = g.at(x, y, z); float w = W[i].w * (e ? .4f : 1.f); Dev::add(w0 + o, W[i].v.x * w); Dev::add(w1 + o, W[i].v.y * w); Dev::add(w2 + o, W[i].v.z * w); Dev::add(w3 + o, w); } });
    }
    // mixture velocity: grains and air share momentum
    dev.run(n, DUST_FN(size_t o) { int i = int(o % g.nx), j = int(o / g.nx % g.ny), k = int(o / Z);
      if (i) { float m = .5f * (mass[o] + mass[o - 1]); s0[o] = (.5f * (m0[o] + m0[o - 1]) + kAir * u0[o]) / (m + kAir); } else s0[o] = 0;
      if (j) { float m = .5f * (mass[o] + mass[o - Y]); s1[o] = (.5f * (m1[o] + m1[o - Y]) + kAir * u1[o]) / (m + kAir); } else s1[o] = 0;
      if (k) { float m = .5f * (mass[o] + mass[o - Z]); s2[o] = (.5f * (m2[o] + m2[o - Z]) + kAir * u2[o]) / (m + kAir); } else s2[o] = 0; });
    if (s.confine > 0) {
      dev.run(n, DUST_FN(size_t o) { int i = int(o % g.nx), j = int(o / g.nx % g.ny), k = int(o / Z); if (!i || !j || !k || i > g.nx - 2 || j > g.ny - 2 || k > g.nz - 2) { v0[o] = v1[o] = v2[o] = v3[o] = 0; return; } float c = .5f / h;
        V3 w{(s2[o + Y] - s2[o - Y]) - (s1[o + Z] - s1[o - Z]), (s0[o + Z] - s0[o - Z]) - (s2[o + 1] - s2[o - 1]), (s1[o + 1] - s1[o - 1]) - (s0[o + Y] - s0[o - Y])}; w = w * c; v0[o] = w.x; v1[o] = w.y; v2[o] = w.z; v3[o] = length(w); });
      const float eps = s.confine * h * dt;
      dev.run(n, DUST_FN(size_t o) { a0[o] = a1[o] = a2[o] = 0; int i = int(o % g.nx), j = int(o / g.nx % g.ny), k = int(o / Z); if (i < 2 || j < 2 || k < 2 || i > g.nx - 3 || j > g.ny - 3 || k > g.nz - 3 || mass[o] < 1e-5f) return;
        V3 e{v3[o + 1] - v3[o - 1], v3[o + Y] - v3[o - Y], v3[o + Z] - v3[o - Z]}; float l = length(e); if (l < 1e-7f) return; V3 f = cross(e * (1 / l), V3(v0[o], v1[o], v2[o])) * (eps * smoothstep(1e-4f, 5e-3f, mass[o])); a0[o] = f.x; a1[o] = f.y; a2[o] = f.z; });
      dev.run(n, DUST_FN(size_t o) { int i = int(o % g.nx), j = int(o / g.nx % g.ny), k = int(o / Z); if (i) s0[o] += .5f * (a0[o] + a0[o - 1]); if (j) s1[o] += .5f * (a1[o] + a1[o - Y]); if (k) s2[o] += .5f * (a2[o] + a2[o - Z]); });
    }
    // projection with expansion of the released gas
    { float* b = l0.b; const float gas = s.gas; dev.run(n, DUST_FN(size_t o) { int i = int(o % g.nx), j = int(o / g.nx % g.ny), k = int(o / Z); if (i > g.nx - 2 || j > g.ny - 2 || k > g.nz - 2) { b[o] = 0; return; }
        float dv = s0[o + 1] - s0[o] + s1[o + Y] - s1[o] + s2[o + Z] - s2[o], D = mass[o] > 1e-4f ? gas * mx(-.25f, q[o] / mass[o]) * smoothstep(.004f, .10f, mass[o]) : 0.f; b[o] = (dv - D * h) * h / dt; }); }
    solve(s.cycles, s.tol);
    { const float* x = X; const float k_ = dt / h; dev.run(n, DUST_FN(size_t o) { int i = int(o % g.nx), j = int(o / g.nx % g.ny), k = int(o / Z); float d0 = i ? -k_ * (x[o] - x[o - 1]) * faceBeta(mass[o], mass[o - 1]) : 0.f, d1 = j ? -k_ * (x[o] - x[o - Y]) * faceBeta(mass[o], mass[o - Y]) : 0.f, d2 = k ? -k_ * (x[o] - x[o - Z]) * faceBeta(mass[o], mass[o - Z]) : 0.f;
        u0[o] = s0[o] + d0; u1[o] = s1[o] + d1; u2[o] = s2[o] + d2; s0[o] = d0; s1[o] = d1; s2[o] = d2; }); }
    // grid to grains
    const V3* nt = noiseT; const float slow = expf(-dt * s.drag), grip = s.grip, t1 = tau * .02f, turbOn = s.turb;
    dev.run(N, DUST_FN(size_t i) {
      Grain& c = P[i]; if (tau + dt <= c.open) { c.v = V3(0.f); return; } float d = g.cen(mass, c.x); const V3 at = c.x + (hash3(c.id, 77) - V3(.5f)) * (h * (1 - mn(1.f, d * 25.f)));  // thin dust reads the air a little to one side, or its rows would copy the grid
      V3 u = g.vel(u0, u1, u2, at), du = g.vel(s0, s1, s2, at);
      c.v += du * mn(1.f, d * 40.f); c.v += (u - c.v) * (1 - expf(-dt / c.tau * (1 + (c.kick < -1.5f ? 0.f : 6 * mn(1.f, d)))));  // thrown grains leave with the escaping gas instead of sticking to the bed
      if (grip > 0 && c.depth < 1.4f) { V3 t = (c.x - g.org) * (1 / h); int a = int(clampf(t.x, 0, g.nx - 1.f)), b = int(clampf(t.y, 0, g.ny - 1.f)), k = int(clampf(t.z, 0, g.nz - 1.f)); size_t o = g.at(a, b, k); if (w3[o] > 0) c.v += (V3(w0[o], w1[o], w2[o]) * (1 / w3[o]) - c.v) * (1 - expf(-dt * grip * expf(-c.depth / .45f))); }
      c.v *= slow; V3 w = c.v;
      if (turbOn > 0) { float e = .5f * h, ie = 1 / h; V3 x = c.x, dx = (g.vel(u0, u1, u2, x + V3(e, 0, 0)) - g.vel(u0, u1, u2, x - V3(e, 0, 0))) * ie, dy = (g.vel(u0, u1, u2, x + V3(0, e, 0)) - g.vel(u0, u1, u2, x - V3(0, e, 0))) * ie, dz = (g.vel(u0, u1, u2, x + V3(0, 0, e)) - g.vel(u0, u1, u2, x - V3(0, 0, e))) * ie;
        float r = length(V3(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x)), a = mn(2.6f, r * h * .85f) * turbOn * mn(1.f, 5.f / c.tau); if (a > .003f) { V3 y = x * (.25f / h); w += (tile(nt, y * .5f + V3(t1, .3f, -t1)) + tile(nt, y * 1.1f + V3(.7f, -t1 * 1.7f, .1f)) * .62f + tile(nt, y * 2.3f + V3(.2f, t1 * 2, .9f)) * .38f) * a; } }
      c.x += w * dt; });
    // MacCormack self-advection
    for (int c = 0; c < 3; c++) {
      const float* f = U[c]; float *fw = S[c]; const V3 off(c == 0 ? 0.f : .5f, c == 1 ? 0.f : .5f, c == 2 ? 0.f : .5f);
      auto back = [=] MHD_LAMBDA (V3 x, float t) { V3 a = g.vel(u0, u1, u2, x); return x - g.vel(u0, u1, u2, x - a * (.5f * t)) * t; };
      dev.run(n, DUST_FN(size_t o) { V3 x = g.org + (V3(float(o % g.nx), float(o / g.nx % g.ny), float(o / Z)) + off) * h; fw[o] = g.face(f, c, back(x, dt)); });
      float* out = A[c]; const float keep = 1 - .008f * dt;
      dev.run(n, DUST_FN(size_t o) { V3 x = g.org + (V3(float(o % g.nx), float(o / g.nx % g.ny), float(o / Z)) + off) * h; float r = g.face(fw, c, back(x, -dt)), v = fw[o] + .5f * (f[o] - r), lo, hi; g.clampRange(f, c, back(x, dt), lo, hi); out[o] = clampf(v, lo, hi) * keep; });
    }
    for (int c = 0; c < 3; c++) std::swap(U[c], A[c]);
  }
};

template <class Dev> struct LatexRun final : LatexSolver {
  Dev dev; size_t N, NT; V3 *x, *x0, *v, *w, *qu, *qv, *tf; LTri* T; LVert* V; std::vector<LWeld*> W; std::vector<size_t> nW; ShapeTab tab; LatexCfg C; float* op; CrackNode* cn; CrackPath* cp; CrackTip* ct; size_t nO, nP;
  explicit LatexRun(const LatexModel& M) : N(M.x.size()), NT(M.tris.size()), C(M.cfg) {
    x = dev.template alloc<V3>(N); x0 = dev.template alloc<V3>(N); dev.toDev(x, M.x.data(), N); dev.toDev(x0, M.x.data(), N); for (V3** a : {&v, &w, &qu, &qv}) *a = dev.template alloc<V3>(N); tf = dev.template alloc<V3>(2 * NT);
    T = dev.template alloc<LTri>(NT); dev.toDev(T, M.tris.data(), NT); V = dev.template alloc<LVert>(N); dev.toDev(V, M.verts.data(), N); float* sd = dev.template alloc<float>(M.sd.size()); dev.toDev(sd, M.sd.data(), M.sd.size()); tab = {sd, M.gr, M.gy};
    for (auto& l : M.welds) { LWeld* p = dev.template alloc<LWeld>(l.size()); dev.toDev(p, l.data(), l.size()); W.push_back(p); nW.push_back(l.size()); }
    nO = M.nOpen; nP = M.paths.size(); op = dev.template alloc<float>(nO); std::vector<float> never(nO, 1e9f); dev.toDev(op, never.data(), nO); cn = dev.template alloc<CrackNode>(M.nodes.size()); dev.toDev(cn, M.nodes.data(), M.nodes.size());
    cp = dev.template alloc<CrackPath>(nP); dev.toDev(cp, M.paths.data(), nP); ct = dev.template alloc<CrackTip>(nP);
  }
  ~LatexRun() override { dev.release(); }
  void positions(std::vector<V3>& o) override { o.resize(N); dev.toHost(o.data(), x, N); }
  void cracks(std::vector<float>& o, std::vector<CrackTip>& t) override { o.resize(nO); dev.toHost(o.data(), op, nO); t.resize(nP); dev.toHost(t.data(), ct, nP); }
  void advance(double target) override { while (now < target) step(); }
  void step() {
    const bool late = C.coarse && now > 4.6; const float soft = late ? 1.f / 64 : 1.f, dt = late ? C.dt * 8 : C.dt, mu = C.mu * soft, tau = float(now), damp = expf(-dt * (late ? .035f : .05f)); const LatexCfg c = C; const ShapeTab S = tab; float* OP = op; V3 *X = x, *X0 = x0, *VV = v, *V2_ = w, *QU = qu, *QV = qv, *F = tf; const LTri* TT = T; const LVert* L = V;
    dev.run(NT, DUST_FN(size_t k) { const LTri t = TT[k]; V3 e1 = X[t.b] - X[t.a], e2 = X[t.c] - X[t.a], F0 = e1 * t.i00, F1 = e1 * t.i01 + e2 * t.i11; float c00 = dot(F0, F0), c01 = dot(F0, F1), c11 = dot(F1, F1), det = mx(.35f, c00 * c11 - c01 * c01), id2 = 1.f / (det * det);
      float s00 = mu * (1 - c11 * id2), s11 = mu * (1 - c00 * id2), s01 = mu * c01 * id2; V3 P0 = (F0 * s00 + F1 * s01) * t.A, P1 = (F0 * s01 + F1 * s11) * t.A; F[2 * k] = P0 * t.i00 + P1 * t.i01; F[2 * k + 1] = P1 * t.i11; });
    // bending along rows (u) and columns (v): free edges have a natural outward curl
    dev.run(N, DUST_FN(size_t a) { const LVert& l = L[a]; V3 u(0.f), q(0.f); if ((l.has & 12) == 12) { q = (X[a - l.nc] + X[a + l.nc] - X[a] * 2.f) * (l.kbv * soft); if ((l.has & 3) == 3) { V3 d = X[a - 1] + X[a + 1] - X[a] * 2.f; if (l.curl > 0 && mn(OP[l.openL], OP[l.openR]) < tau) d -= normalize(cross(X[a + 1] - X[a - 1], X[a + l.nc] - X[a - l.nc])) * l.curl; u = d * (l.kbu * soft); } } QU[a] = u; QV[a] = q; });
    dev.run(N, DUST_FN(size_t a) { const LVert& l = L[a]; V3 f = (QU[a] + QV[a]) * 2.f; if (l.has & 1) f -= QU[a - 1]; if (l.has & 2) f -= QU[a + 1]; if (l.has & 4) f -= QV[a - l.nc]; if (l.has & 8) f -= QV[a + l.nc];
      for (int e = 0; e < 8 && l.adj[e] >= 0; e++) { int k = l.adj[e] / 3, r = l.adj[e] % 3; if (r == 0) f += F[2 * k] + F[2 * k + 1]; else f -= F[2 * k + r - 1]; } V3 q = (VV[a] + f * (dt / l.m)) * damp; q.y -= 9.81e-3f * dt; VV[a] = q; });
    dev.run(N, DUST_FN(size_t a) { const LVert& l = L[a]; V2_[a] = (l.has & 11) == 11 ? VV[a] + (VV[a - 1] + VV[a + 1] - VV[a] * 2.f) * .04f : VV[a]; });  // internal viscosity along rows
    for (int it = 0; it < 2; it++) for (size_t g = 0; g < W.size(); g++) { const LWeld* Q = W[g]; dev.run(nW[g], DUST_FN(size_t i) { const LWeld q = Q[i]; if (OP[q.id] <= tau) return; float ma = L[q.a].m, mb = L[q.b].m, im = 1 / (ma + mb); V2_[q.a] = V2_[q.b] = (V2_[q.a] * ma + V2_[q.b] * mb) * im; X[q.a] = X[q.b] = (X[q.a] * ma + X[q.b] * mb) * im; }); }
    const V3 nb = c.tip - c.needle * 60.f;
    dev.run(N, DUST_FN(size_t i) { V3 u = V2_[i]; if (L[i].s > c.sFix) { V2_[i] = V3(0.f); X[i] = X0[i]; return; } float sp = length(u); if (sp > .01f) u *= 1.f / (1.f + dt * .0045f * sp + (late ? dt * .02f : 0.f)); V3 p = X[i] + u * dt, n;
      if (tau < 9.f) { float d = coreDist(S, c, p, tau, &n); if (d < 0) { p -= n * d; float vn = dot(u, n); if (vn < 0) { u -= n * vn; float vt = length(u); u *= mx(0.f, 1 - .22f * -vn / mx(1e-6f, vt)); } } }
      if (tau < 5.f && length2(p - c.punct) < 1200) { V3 ax = nb - c.tip; float h = clampf(dot(p - c.tip, ax) / dot(ax, ax)), r = needleRadius(h * 60.f) + .03f; V3 e = p - (c.tip + ax * h); float l = length(e); if (l < r && l > 1e-6f && h > 0) { e = e / l; p += e * (r - l); float vn = dot(u, e); if (vn < 0) u -= e * vn; } }
      X[i] = p; V2_[i] = u; });
    { const CrackNode* CN = cn; const CrackPath* CP = cp; CrackTip* CT = ct;
      dev.run(nP, DUST_FN(size_t i) { const CrackPath P = CP[i]; CrackTip t = CT[i]; if (t.i >= P.n) return; if ((P.needA >= 0 && OP[P.needA] > tau) || (P.needB >= 0 && OP[P.needB] > tau)) return; if (t.a <= 0) { t.a = P.a0; t.t0 = tau; }
        const CrackNode& N0 = CN[P.first + t.i]; float w = 0, l2 = 0; for (int e = 0; e < 4; e++) { const LTri k = TT[N0.tri[e]]; V3 e1 = X[k.b] - X[k.a], e2 = X[k.c] - X[k.a], F0 = e1 * k.i00, F1 = e1 * k.i01 + e2 * k.i11; float c00 = dot(F0, F0), c01 = dot(F0, F1), c11 = dot(F1, F1), det = mx(.35f, c00 * c11 - c01 * c01); w += .125f * c.mu * mx(0.f, c00 + c11 + 1 / det - 3); l2 += .125f * (c00 + c11); }
        l2 = mn(9.f, mx(1.f, l2)); const float lam = sqrtf(l2); t.G = 2 * 3.14159f / sqrtf(lam) * w * mn(t.a / lam, N0.cap); t.v = .93f * sqrtf(c.mu * l2 / c.rho) * mx(0.f, 1 - c.gc * P.tough / mx(1e-6f, t.G)); t.vmax = mx(t.vmax, t.v);
        t.adv += t.v * dt; t.a += t.v * dt; while (t.i < P.n && t.adv >= CN[P.first + t.i].ds) { t.adv -= CN[P.first + t.i].ds; OP[CN[P.first + t.i].id] = tau; t.t1 = tau; t.i++; } CT[i] = t; }); }
    std::swap(v, w); now += dt; steps++;
  }
};
}  // namespace dustsim
}  // namespace powder
