// Flame solver for shot 06. One source, two back ends: match_sim.cu builds it for CUDA, match.cpp for CPU threads.
// Low-Mach buoyant diffusion flame on a MAC grid that follows and grows with the fire. Units mm, screen seconds, K.
//   Z mixture fraction (1 = pyrolysis gas)   B burn progress   S soot   K smoke
#pragma once
#include <initializer_list>
#include "micro_math.h"
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace m06 {
MHD float sat(float x) { return x < 0 ? 0 : x > 1 ? 1 : x; }
MHD float sm(float a, float b, float x) { x = sat((x - a) / (b - a)); return x * x * (3 - 2 * x); }
MHD V3 unit(V3 a) { return a * (1.f / sqrtf(dot(a, a) + 1e-30f)); }

struct Rot { // columns are the images of the local axes: world = X*l.x + Y*l.y + A*l.z
    V3 X, Y, A;
    MHD V3 out(V3 l) const { return X * l.x + Y * l.y + A * l.z; }
    MHD V3 in(V3 w) const { return {dot(w, X), dot(w, Y), dot(w, A)}; }
};
struct Pose {
    Rot r; V3 o;  // world = o + r.out(local); local z runs from the tip up the stick
    V3 contact; float wear;
    MHD V3 out(V3 l) const { return o + r.out(l); }
    MHD V3 in(V3 w) const { return r.in(w - o); }
};
// ---- match solids in local coordinates, < 0 inside
constexpr float S1 = 1.9f, RM = 1.55f, HEAD_END = 5.35f, STICK = 46.f;
MHD float edgeLine(float phi) { float c = cosf(phi), s = sinf(phi); return 4.72f + .20f * noise({2.2f * c, 2.2f * s, 0}, 61) + .13f * noise({6 * c, 6 * s, 4}, 62); }
MHD float headF(V3 l) {
    float r = sqrtf(l.x * l.x + l.y * l.y);
    if (l.z < S1) { float a = r / RM, b = (S1 - l.z) / S1; return (sqrtf(a * a + b * b) - 1) * RM; }
    float n = 2 + 3.2f * sm(2.6f, 4.9f, l.z);
    float q = powf(powf(fabsf(l.x) + 1e-7f, n) + powf(fabsf(l.y) + 1e-7f, n), 1 / n);
    float R = mix(RM, 1.14f, sm(1.7f, 5.f, l.z)), e = edgeLine(atan2f(l.y, l.x));
    R -= sm(e - .22f, e + .02f, l.z) * (R - .90f);
    return q - R;
}
MHD float woodF(V3 l) { // rounded square
    float ax = fabsf(l.x) - .92f, ay = fabsf(l.y) - .92f, x = mx(ax, 0.f), y = mx(ay, 0.f);
    float d = sqrtf(x * x + y * y) + mn(mx(ax, ay), 0.f) - .08f;
    return mx(d, mx(1.2f - l.z, l.z - STICK));
}
// ---- thermochemistry
constexpr float ZST = .22f;
MHD float adiabatic(float Z) { // smooth-topped flame sheet, K above ambient at B = 1
    float lean = Z / ZST, rich = 1 - .62f * (Z - ZST) / (1 - ZST);
    return 1850 * mx(0.f, lean + rich - sqrtf((lean - rich) * (lean - rich) + .03f)) * .5f;
}

struct FlameSrc { V3 q; float vol, m, T, smoke; };           // one gas-emitting surface sample
// Room air: one slow sideways gust that climbs the plume at `rise`, so the flame leans and its tip follows late. mm per screen second.
MHD float gustAt(float t, float y, float rise) {
    t -= mx(0.f, y) / rise; auto hump = [](float x, float c, float w) { x = (x - c) / w; return expf(-x * x); };
    return 30 * hump(t, 6.28f, .26f) - 21 * hump(t, 6.92f, .26f) + 17 * hump(t, 7.60f, .30f);
}
struct FlameStep { float t, dt, slow, D, soot, burn, stir, gust, base, h; V3 lo; Pose now, next; int sweeps; };
struct FlameOut { int nx, ny, nz; float h; V3 lo; std::vector<float> Z, B, S, K; std::vector<uint8_t> solid;
    std::vector<V3> U; int ux = 0, uy = 0, uz = 0; // gas velocity, half resolution, cell-centred, world mm per screen second, 0 in solids
    size_t id(int i, int j, int k) const { return size_t(i) + size_t(nx) * (j + size_t(ny) * k); } };
struct FlameSolver {
    virtual ~FlameSolver() = default;
    virtual void step(const FlameStep& s, const std::vector<FlameSrc>& src) = 0;
    virtual void read(FlameOut& o) = 0;
    virtual const char* name() const = 0;
};

namespace flame {
struct G { // grid view
    int nx, ny, nz; float h; V3 lo;
    MHD size_t id(int i, int j, int k) const { return size_t(i) + size_t(nx) * (j + size_t(ny) * k); }
    MHD void at(size_t c, int& i, int& j, int& k) const { unsigned a = unsigned(c), q = a / unsigned(nx), r = q / unsigned(ny); i = int(a - q * nx); j = int(q - r * ny); k = int(r); }
    MHD V3 pos(float i, float j, float k) const { return {lo.x + i * h, lo.y + j * h, lo.z + k * h}; }
    // (ox,oy,oz) = staggering in cells
    MHD float look(const float* f, V3 q, float ox, float oy, float oz) const {
        float x = (q.x - lo.x) / h - ox, y = (q.y - lo.y) / h - oy, z = (q.z - lo.z) / h - oz;
        if (x < -.5f || y < -.5f || z < -.5f || x > nx - .5f || y > ny - .5f || z > nz - .5f) return 0;
        x = clampf(x, 0, nx - 1.01f); y = clampf(y, 0, ny - 1.01f); z = clampf(z, 0, nz - 1.01f);
        int i = int(x), j = int(y), k = int(z); x -= i; y -= j; z -= k;
        const float* d = f + id(i, j, k); size_t Y = nx, Z = size_t(nx) * ny;
        return mix(mix(mix(d[0], d[1], x), mix(d[Y], d[Y + 1], x), y), mix(mix(d[Z], d[Z + 1], x), mix(d[Z + Y], d[Z + Y + 1], x), y), z);
    }
    MHD static void cubic(float t, float* w) { float a = t * t, b = a * t; w[0] = .5f * (-b + 2 * a - t); w[1] = .5f * (3 * b - 5 * a + 2); w[2] = .5f * (-3 * b + 4 * a + t); w[3] = .5f * (b - a); }
    MHD float sharp(const float* f, V3 q, float ox, float oy, float oz) const { // Catmull-Rom, limited to the surrounding cell: keeps thin sheets thin
        float x = (q.x - lo.x) / h - ox, y = (q.y - lo.y) / h - oy, z = (q.z - lo.z) / h - oz;
        if (!(x >= 1 && y >= 1 && z >= 1 && x < nx - 2.01f && y < ny - 2.01f && z < nz - 2.01f)) return look(f, q, ox, oy, oz);
        int i = int(x), j = int(y), k = int(z); float X[4], Y[4], W[4], s = 0, lo8 = 1e30f, hi8 = -1e30f; cubic(x - i, X); cubic(y - j, Y); cubic(z - k, W);
        for (int c = 0; c < 4; c++) for (int b = 0; b < 4; b++) {
            const float* d = f + id(i - 1, j - 1 + b, k - 1 + c); s += (d[0] * X[0] + d[1] * X[1] + d[2] * X[2] + d[3] * X[3]) * (Y[b] * W[c]);
            if ((b == 1 || b == 2) && (c == 1 || c == 2)) { lo8 = mn(lo8, mn(d[1], d[2])); hi8 = mx(hi8, mx(d[1], d[2])); }
        }
        return clampf(s, lo8, hi8);
    }
    MHD V3 vel(const float* u, const float* v, const float* w, V3 q) const { return {look(u, q, 0, .5f, .5f), look(v, q, .5f, 0, .5f), look(w, q, .5f, .5f, 0)}; }
};
struct Clear { float *vol, *mass, *hot, *smoke; MHD void operator()(size_t c) const { vol[c] = mass[c] = hot[c] = smoke[c] = 0; } };
struct Solid {
    G g; Pose p; float* s;
    MHD void operator()(size_t c) const {
        int i, j, k; g.at(c, i, j, k); V3 q = g.pos(i + .5f, j + .5f, k + .5f), l = p.in(q);
        bool in = q.y < 0;
        if (l.z > -.3f && l.z < STICK && fabsf(l.x) < 1.8f && fabsf(l.y) < 1.8f) in = in || (l.z < 5.2f && headF(l) < 0) || woodF(l) < 0;
        s[c] = in ? 1.f : 0.f;
    }
};
template <class Dev> struct Splat {
    G g; const FlameSrc* s; float *vol, *mass, *hot, *smoke;
    MHD void operator()(size_t n) const {
        const FlameSrc& e = s[n]; V3 q = (e.q - g.lo) / g.h; int i = int(q.x), j = int(q.y), k = int(q.z);
        if (i < 1 || j < 1 || k < 1 || i >= g.nx - 1 || j >= g.ny - 1 || k >= g.nz - 1) return;
        size_t c = g.id(i, j, k); Dev::add(vol + c, e.vol); Dev::raise(mass + c, e.m); Dev::raise(hot + c, e.T); Dev::raise(smoke + c, e.smoke);
    }
};
struct Advect { // semi-Lagrangian in world space: `o` is the old box, `g` the new one, so moving and rescaling come for free
    G g, o; const float *u, *v, *w, *f; float* d; float ox, oy, oz, dt;
    MHD void operator()(size_t c) const {
        int i, j, k; g.at(c, i, j, k); V3 q = g.pos(i + ox, j + oy, k + oz);
        V3 m = q - o.vel(u, v, w, q) * (.5f * dt); d[c] = dt > 0 ? o.sharp(f, q - o.vel(u, v, w, m) * dt, ox, oy, oz) : o.look(f, q, ox, oy, oz);
    }
};
struct Copy { const float* a; float* b; MHD void operator()(size_t c) const { b[c] = a[c]; } };
struct Blur { // one axis of the exact diffusion kernel. A few sweeps of an implicit solve spread heat in diamonds, which showed as straight-sided flames
    G g; const float* a; float* f; const float* w; int r, axis;
    const float *s = nullptr, *m = nullptr; // s: read only cells outside the match (a = null blurs that mask itself). m: divide by the blurred mask, so nothing leaks into the wood
    MHD float get(size_t e) const { return !s ? a[e] : s[e] > .5f ? 0.f : a ? a[e] : 1.f; }
    MHD void operator()(size_t c) const {
        int p[3]; g.at(c, p[0], p[1], p[2]); const int n = axis == 0 ? g.nx : axis == 1 ? g.ny : g.nz, x = p[axis];
        const long long d = axis == 0 ? 1 : axis == 1 ? g.nx : (long long)(g.nx) * g.ny; float q = get(c) * w[0];
        for (int k = 1; k <= r; k++) q += w[k] * (get(c - d * (k < x ? k : x)) + get(c + d * (k < n - 1 - x ? k : n - 1 - x)));
        if (!m) f[c] = q; else if (m[c] > 1e-3f) f[c] = q / m[c];
    }
};
struct Burn { // sources, ignition, soot growth and burnout. Rates are real 1/s divided by the camera speed ramp
    const float *solid, *vol, *mass, *hot, *smoke; float *Z, *B, *S, *K, *div; float cell, dt, slow, grow, out;
    MHD void operator()(size_t c) const {
        if (solid[c] > .5f) { Z[c] = mass[c]; B[c] = hot[c] > 1000 ? .75f : 0; S[c] = 0; K[c] = smoke[c]; div[c] = 0; return; }
        float q = mn(vol[c] / cell, 400.f), add = 1 - expf(-q * dt), z = Z[c] + (1 - Z[c]) * add, b = B[c], s = S[c], k = K[c];
        if (smoke[c] > k) k += (smoke[c] - k) * mn(1.f, add * 3 + .05f);
        if (hot[c] > 1150) b = mx(b, .85f);
        float T = 300 + b * adiabatic(z);
        if (b > .28f && z > .03f) b += (1 - b) * (1 - expf(-1100 / slow * b * dt));
        b *= expf(-5.f / slow * (1 + 2 * s) * dt);
        float form = grow / slow * sm(.24f, .36f, z) * (1 - sm(.80f, 1.f, z)) * sm(1150, 1650, T);
        float burn = out / slow * sm(ZST * 1.12f, ZST * .55f, z) * sm(900, 1500, T);
        s = mx(0.f, (s + form * dt * (1.15f - s)) * expf(-burn * dt));
        K[c] = (k + .035f * burn * s * dt) * expf(-.12f * dt); Z[c] = z; B[c] = b; S[c] = s; div[c] = q;
    }
};
struct Buoy {
    G g; const float *Z, *B; float* v; float a;
    MHD void operator()(size_t c) const {
        int i, j, k; g.at(c, i, j, k); if (!j) return; size_t e = c - g.nx;
        v[c] += a * mn(3.2f, (B[c] * adiabatic(Z[c]) + B[e] * adiabatic(Z[e])) / 600);
    }
};
struct Stir { // room air is never still: divergence is removed by the projection that follows
    G g; const float *Z, *B; float *u, *w; float a, t, k;
    MHD void operator()(size_t c) const {
        int i, j, l; g.at(c, i, j, l); float hot = B[c] * adiabatic(Z[c]) / 1700; if (hot < .02f) return;
        V3 q = g.pos(i + .5f, j + .5f, l + .5f) * k; q.y -= t; hot = a * mn(hot, 1.f);
        u[c] += hot * (noise(q, 181) + .6f * noise(q * 2.3f, 182)); w[c] += hot * (noise(q, 183) + .6f * noise(q * 2.3f, 184));
    }
};
struct Gust { // uniform in x and z, so it adds no turbulence of its own; the side walls of the box feed it in
    G g; float t, dt, base, k;
    float* u;
    MHD void operator()(size_t c) const {
        int i, j, l; g.at(c, i, j, l); const float y = g.lo.y + (j + .5f) * g.h - base, now = k * gustAt(t, y, 110), was = k * gustAt(t - dt, y, 110);
        u[c] += now - was; if (i < 5 || i > g.nx - 6 || l < 5 || l > g.nz - 6) u[c] += (now - u[c]) * .5f;
    }
};
struct Walls { // faces touching a solid move with it
    G g; Pose p, n; const float* s; float *u, *v, *w; float dt;
    MHD V3 vel(V3 q) const { if (q.y < 0) return {0, 0, 0}; return (n.out(p.in(q)) - q) / dt; }
    MHD void operator()(size_t c) const {
        int i, j, k; g.at(c, i, j, k); size_t Y = g.nx, Z = size_t(g.nx) * g.ny; bool in = s[c] > .5f;
        if (i && (in || s[c - 1] > .5f)) u[c] = vel(g.pos(i, j + .5f, k + .5f)).x;
        if (j && (in || s[c - Y] > .5f)) v[c] = vel(g.pos(i + .5f, j, k + .5f)).y;
        if (k && (in || s[c - Z] > .5f)) w[c] = vel(g.pos(i + .5f, j + .5f, k)).z;
    }
};
struct Rhs {
    G g; const float *s, *u, *v, *w, *div; float* r;
    MHD void operator()(size_t c) const {
        int i, j, k; g.at(c, i, j, k); size_t Y = g.nx, Z = size_t(g.nx) * g.ny;
        r[c] = s[c] > .5f ? 0 : (i + 1 < g.nx ? u[c + 1] - u[c] : 0) + (j + 1 < g.ny ? v[c + Y] - v[c] : 0) + (k + 1 < g.nz ? w[c + Z] - w[c] : 0) - div[c] * g.h;
    }
};
struct Press { // red-black SOR, p = 0 outside the box
    G g; const float *s, *r; float* p; int col; float om;
    MHD void operator()(size_t c) const {
        int i, j, k; g.at(c, i, j, k); if (((i + j + k) & 1) != col || s[c] > .5f) return;
        const size_t Y = g.nx, Z = size_t(g.nx) * g.ny; float a = 0; int m = 0;
        auto nb = [&](bool in, size_t e) { if (!in) m++; else if (s[e] < .5f) { a += p[e]; m++; } };
        nb(i > 0, c - 1); nb(i + 1 < g.nx, c + 1); nb(j > 0, c - Y); nb(j + 1 < g.ny, c + Y); nb(k > 0, c - Z); nb(k + 1 < g.nz, c + Z);
        if (m) p[c] += om * ((a - r[c]) / m - p[c]);
    }
};
struct Project {
    G g; const float *s, *p; float *u, *v, *w;
    MHD void operator()(size_t c) const {
        if (s[c] > .5f) return;
        int i, j, k; g.at(c, i, j, k); size_t Y = g.nx, Z = size_t(g.nx) * g.ny;
        if (i && s[c - 1] < .5f) u[c] -= p[c] - p[c - 1];
        if (j && s[c - Y] < .5f) v[c] -= p[c] - p[c - Y];
        if (k && s[c - Z] < .5f) w[c] -= p[c] - p[c - Z];
    }
};
struct HalfVel { // mean over the open cells of each 2x2x2 block
    G g; const float *s, *u, *v, *w; V3* out; int ux, uy;
    MHD void operator()(size_t c) const {
        unsigned a = unsigned(c), q = a / unsigned(ux), z = q / unsigned(uy); int i = int(a - q * ux) * 2, j = int(q - z * uy) * 2, k = int(z) * 2;
        V3 m(0.f); int n = 0;
        for (int o = 0; o < 8; o++) {
            size_t e = g.id(i + (o & 1), j + (o >> 1 & 1), k + (o >> 2)); if (s[e] > .5f) continue;
            m += g.vel(u, v, w, g.pos(i + (o & 1) + .5f, j + (o >> 1 & 1) + .5f, k + (o >> 2) + .5f)); n++;
        }
        out[c] = n ? m / float(n) : V3(0.f);
    }
};
// Dev supplies: alloc<T>(n) zeroed, release, toDev, toHost, run(n, functor), scatter(n, functor), static add / raise on float
template <class Dev> struct Solver final : FlameSolver {
    Dev dev; G g; size_t n; bool first = true; FlameSrc* src = nullptr; size_t cap = 0; V3* half = nullptr; float* taps = nullptr; static constexpr int TAPS = 48;
    float *u, *v, *w, *p, *Z, *B, *S, *K, *div, *a, *b, *c, *solid, *vol, *mass, *hot, *smoke;
    Solver(int nx, int ny, int nz) : g{nx, ny, nz, 1, {0, 0, 0}}, n(size_t(nx) * ny * nz) {
        for (float** f : {&u, &v, &w, &p, &Z, &B, &S, &K, &div, &a, &b, &c, &solid, &vol, &mass, &hot, &smoke}) *f = dev.template alloc<float>(n);
        half = dev.template alloc<V3>(n / 8); taps = dev.template alloc<float>(TAPS); // nx, ny, nz are even
    }
    ~Solver() override { dev.release(); }
    const char* name() const override { return Dev::label(); }
    void diffuse(std::initializer_list<float*> fs, float D, float dt, bool walls) { // f convolved with the Green's function of dt seconds of diffusion: isotropic, same on every grid
        const float sd = sqrtf(2 * D * dt) / g.h; if (sd < .15f) return;
        float w[TAPS]; int r = int(ceilf(2.8f * sd)); r = r < 1 ? 1 : r > TAPS - 1 ? TAPS - 1 : r; float sum = 0;
        for (int k = 0; k <= r; k++) { w[k] = .5f * (erff((k + .5f) / (sd * 1.41421356f)) - erff((k - .5f) / (sd * 1.41421356f))); sum += k ? 2 * w[k] : w[k]; }
        for (int k = 0; k <= r; k++) w[k] /= sum;
        dev.toDev(taps, w, r + 1);
        auto blur = [&](const float* in, float* out, const float* s, const float* m) { dev.run(n, Blur{g, in, a, taps, r, 0, s}); dev.run(n, Blur{g, a, b, taps, r, 1}); dev.run(n, Blur{g, b, out, taps, r, 2, nullptr, m}); };
        if (walls) blur(nullptr, c, solid, nullptr);
        for (float* f : fs) blur(f, f, walls ? solid : nullptr, walls ? c : nullptr);
    }
    void step(const FlameStep& s, const std::vector<FlameSrc>& list) override {
        G o = g; g.h = s.h; g.lo = s.lo; if (first) { o = g; first = false; }
        dev.run(n, Clear{vol, mass, hot, smoke}); dev.run(n, Solid{g, s.now, solid});
        if (list.size() > cap) { cap = list.size() * 3 / 2 + 1024; src = dev.template alloc<FlameSrc>(cap); }
        dev.toDev(src, list.data(), list.size()); dev.scatter(list.size(), Splat<Dev>{g, src, vol, mass, hot, smoke});
        for (float** f : {&Z, &B, &S, &K}) { dev.run(n, Advect{g, o, u, v, w, *f, a, .5f, .5f, .5f, s.dt}); float* q = *f; *f = a; a = q; }
        dev.run(n, Advect{g, o, u, v, w, p, a, .5f, .5f, .5f, 0}); { float* q = p; p = a; a = q; }
        dev.run(n, Advect{g, o, u, v, w, u, a, 0, .5f, .5f, s.dt}); dev.run(n, Advect{g, o, u, v, w, v, b, .5f, 0, .5f, s.dt}); dev.run(n, Advect{g, o, u, v, w, w, c, .5f, .5f, 0, s.dt});
        { float* q = u; u = a; a = q; q = v; v = b; b = q; q = w; w = c; c = q; }
        float D = s.D / s.slow; // mm^2 per screen second
        diffuse({Z, B}, D, s.dt, true); diffuse({K}, D * .1f, s.dt, true); diffuse({u, v, w}, D * .8f, s.dt, false);
        dev.run(n, Burn{solid, vol, mass, hot, smoke, Z, B, S, K, div, g.h * g.h * g.h, s.dt, s.slow, s.soot, s.burn});
        dev.run(n, Buoy{g, Z, B, v, 9800 / (s.slow * s.slow) * .62f * s.dt});
        dev.run(n, Stir{g, Z, B, u, w, s.stir * s.dt, s.t * 5.f, 3.f / (g.ny * g.h * .30f)});
        if (s.gust > 0) dev.run(n, Gust{g, s.t, s.dt, s.base, s.gust, u});
        dev.run(n, Walls{g, s.now, s.next, solid, u, v, w, s.dt}); dev.run(n, Rhs{g, solid, u, v, w, div, a});
        for (int k = 0; k < 2 * s.sweeps; k++) dev.run(n, Press{g, solid, a, p, k & 1, 1.75f});
        dev.run(n, Project{g, solid, p, u, v, w});
    }
    void read(FlameOut& o) override {
        o.nx = g.nx; o.ny = g.ny; o.nz = g.nz; o.h = g.h; o.lo = g.lo;
        std::vector<float> t(n); for (auto f : {std::make_pair(Z, &o.Z), std::make_pair(B, &o.B), std::make_pair(S, &o.S), std::make_pair(K, &o.K)}) { f.second->resize(n); dev.toHost(f.second->data(), f.first, n); }
        dev.toHost(t.data(), solid, n); o.solid.resize(n); for (size_t i = 0; i < n; i++) o.solid[i] = t[i] > .5f;
        o.ux = g.nx / 2; o.uy = g.ny / 2; o.uz = g.nz / 2; size_t m = size_t(o.ux) * o.uy * o.uz; o.U.resize(m);
        dev.run(m, HalfVel{g, solid, u, v, w, half, o.ux, o.uy}); dev.toHost(o.U.data(), half, m);
    }
};
}  // namespace flame
FlameSolver* makeGpuFlame(int nx, int ny, int nz); // nullptr when no device
}  // namespace m06
