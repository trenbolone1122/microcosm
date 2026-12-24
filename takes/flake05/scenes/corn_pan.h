// Shot 04 - popcorn: frying pan, rim, handle and hot oil (owner: ballpoint_artist).
// World: mm, +Y up, metal of the floor at y = 0, kernel lands at the origin. The pan never moves; only the oil does.
//   addPan(s, p)       pan and oil with their own materials
//   oilHeight(p, at)   height of the oil surface at x, z
#pragma once
#include "corn_types.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace corn {
namespace pan {

// ---------------------------------------------------------------- dimensions
constexpr V3 CENTRE{0, 0, 65};              // axis of the pan
constexpr float R_IN = 105.f;               // inside radius at the rim
constexpr float R_FLOOR = 79.5f;             // the floor is flat up to here
constexpr float WALL_H = 32.f;              // height of the rim above the floor
constexpr float WALL = 2.1f;                // thickness of the side
constexpr float BASE = 3.4f;                // thickness of the floor
constexpr float OIL = 1.00f;                // depth of the oil film
constexpr float HANDLE = 1.98f;             // where the handle leaves the rim, radians from +x towards -z

// hot oil: gravity, surface tension / density, kinematic viscosity, in mm and s
constexpr float G = 9810.f, SIG = 29400.f, NU = 4.7f;

inline float ease(float a, float b, float x) { x = clampf((x - a) / (b - a)); return x * x * (3 - 2 * x); }
inline float n2(float x, float z, uint32_t seed) { return noise(V3{x, 0.37f, z}, seed); }                       // -1..1
inline float f2(float x, float z, int oct, uint32_t seed) { return fbm(V3{x, 0.61f, z}, oct, .5f, 2.03f, seed); }

// ---------------------------------------------------------------- pan: spun steel sheet, ground lip, copper-washed outside
// inner profile by arc length: flat floor, 16 mm fillet, side leaning out, small flare under the lip
struct Profile {
    std::vector<V2> p; std::vector<float> s;
    Profile() {
        const float lean = 1.12f, fil = 16.f;                                    // slope of the side, radius of the fillet
        p.push_back({0.02f, 0});
        for (float r = 0.5f; r < R_FLOOR; r += 0.5f) p.push_back({r, 0});
        for (int k = 0; k <= 60; k++) { float a = lean * k / 60; p.push_back({R_FLOOR + fil * std::sin(a), fil * (1 - std::cos(a))}); }
        const V2 q = p.back(); const float h = WALL_H - q.y, w = R_IN - q.x;
        for (int k = 1; k <= 70; k++) {                                          // straight side easing into the flare
            float u = k / 70.f; p.push_back({q.x + h * u / std::tan(lean) + (w - h / std::tan(lean)) * u * u * u, q.y + h * u});
        }
        s.assign(p.size(), 0);
        for (size_t k = 1; k < p.size(); k++) s[k] = s[k - 1] + std::hypot(p[k].x - p[k - 1].x, p[k].y - p[k - 1].y);
    }
    V2 at(float a) const {
        size_t k = std::min(size_t(std::upper_bound(s.begin(), s.end(), a) - s.begin()), s.size() - 1); k = std::max<size_t>(k, 1);
        float u = clampf((a - s[k - 1]) / std::max(s[k] - s[k - 1], 1e-6f)); return {mix(p[k - 1].x, p[k].x, u), mix(p[k - 1].y, p[k].y, u)};
    }
    float len() const { return s.back(); }
};
inline const Profile& profile() { static const Profile P; return P; }

// a real pan is not perfectly round or flat: spinning and use leave dents of a few hundredths
inline float trueness(float th, float y) { return 0.10f * std::sin(2 * th + 0.7f) * y / WALL_H + 0.05f * n2(std::cos(th) * 2.3f, std::sin(th) * 2.3f + y * 0.03f, 911) * ease(4, 20, y); }

// angle of column j; more of them in the part of the pan behind the kernel
inline float angleAt(float u) { return kPi * 0.5f + kTau * (u - 0.115f * std::sin(kTau * u)); }  // u = 0 faces +z, u = .5 faces -z

inline V2 wearUv(float a, float th);
template <class F> std::shared_ptr<const Mesh> revolve(int rows, int cols, const F& f) {
    Mesh m; const size_t n = size_t(rows) * (cols + 1);
    m.pos.resize(n); m.tex.resize(n); m.col.resize(n); m.rough.resize(n); m.nrm.assign(n, V3(0.f)); m.w.assign(n, 1.f); m.uv.resize(n);
    parallelFor(rows, [&](int r) {
        for (int c = 0; c <= cols; c++) {
            const size_t k = size_t(r) * (cols + 1) + c; const float u = float(c) / cols, th = c == cols ? angleAt(0) + kTau : angleAt(u);
            f(r, th, m.pos[k], m.tex[k], m.col[k], m.rough[k], m.w[k]);
            m.uv[k] = wearUv(m.tex[k].x, th);
        }
    }, 4);
    for (int r = 0; r + 1 < rows; r++) for (int c = 0; c < cols; c++) {
        const int a = r * (cols + 1) + c, b = a + 1, d = a + cols + 1, e = d + 1;
        m.tri.push_back({a, b, e}); m.tri.push_back({a, e, d});
    }
    for (auto& t : m.tri) { V3 g = cross(m.pos[t.b] - m.pos[t.a], m.pos[t.c] - m.pos[t.a]); m.nrm[t.a] += g; m.nrm[t.b] += g; m.nrm[t.c] += g; }
    for (int r = 0; r < rows; r++) { V3 &a = m.nrm[size_t(r) * (cols + 1)], &b = m.nrm[size_t(r) * (cols + 1) + cols]; a = b = a + b; }   // no seam in the shading
    for (auto& v : m.nrm) v = length2(v) > 0 ? normalize(v) : V3{0, 1, 0};
    return std::make_shared<const Mesh>(std::move(m));
}

// oxide colours of heated steel, from bare through straw and bronze to a trace of violet; multiplies the metal
inline V3 temper(float x) {
    constexpr V3 c[5] = {{1.f, 1.f, 1.f}, {1.05f, 0.95f, 0.77f}, {0.98f, 0.76f, 0.51f}, {0.74f, 0.57f, 0.53f}, {0.60f, 0.62f, 0.76f}};
    x = clampf(x, 0, 0.999f) * 4; int k = int(x); return mix(c[k], c[k + 1], x - k);
}

inline float poolEdge(float th) {           // distance of the oil's edge from the axis of the pan
    const float x = std::cos(th), z = std::sin(th);
    return 74.4f + 2.3f * n2(x * 2.6f, z * 2.6f, 921) + 1.2f * n2(x * 7.f, z * 7.f, 923) + 0.45f * n2(x * 21.f, z * 21.f, 925);
}

inline V3 insidePoint(float a, float th) { V2 q = profile().at(a); q.x += trueness(th, q.y); return CENTRE + V3{q.x * std::cos(th), q.y, q.x * std::sin(th)}; }
inline Surf insideAt(float a, float th) {   // point on the metal and its normal, towards the inside
    const float e = 0.05f; const V3 p = insidePoint(a, th), u = insidePoint(a + e, th) - insidePoint(a - e, th), v = insidePoint(a, th + e * 0.02f) - insidePoint(a, th - e * 0.02f);
    V3 n = normalize(cross(v, u)); if (n.y < 0) n = -n; return {p, n};
}

// ---------------------------------------------------------------- wear: scratches, dried oil and stains, painted once into maps.
// The maps cover the part of the pan behind and around the kernel, in arc length up the profile and angle.
constexpr float A0 = 24.f, TH0 = 1.5f * kPi - 1.22f, TH1 = 1.5f * kPi + 1.22f;
struct Dice { uint32_t s; float operator()() { s = hashu(s + 0x9e3779b9u); return u01(s); } float operator()(float a, float b) { return a + (b - a) * (*this)(); } };
constexpr bool WEAR = false;                                                  // painted wear is not looked at yet
struct Wear { std::shared_ptr<const Texture> height, tint, gloss; };
inline V2 wearUv(float a, float th) { return {(a - A0) / (profile().len() - A0), (th - TH0) / (TH1 - TH0)}; }

inline const Wear& wear() {
    static const Wear W = [] {
        const Profile& P = profile(); const float LEN = P.len();
        constexpr int HW = 3072, HH = 4096, CW = 1536, CH = 2048;
        Texture h, c, g; h.w = HW; h.h = HH; h.channels = 1; h.repeat = false; h.data.assign(size_t(HW) * HH, 0.5f);
        c.w = CW; c.h = CH; c.channels = 3; c.repeat = false; c.data.assign(size_t(CW) * CH * 3, 1.f); g.w = CW; g.h = CH; g.channels = 1; g.repeat = false; g.data.assign(size_t(CW) * CH, 1.f);
        const auto fadeAt = [&](float a, float th) { return ease(A0, A0 + 4, a) * ease(0, 0.05f, th - TH0) * ease(0, 0.05f, TH1 - th); };
        // visit the texels of a map within `reach` mm of (a, th); f gets the texel and its distance along a and along the angle, in mm
        const auto around = [&](int w, int H, float a, float th, float reach, const auto& f) {
            const float R = std::max(P.at(a).x, 1.f), da = (LEN - A0) / w, dt = (TH1 - TH0) / H; const float x = (a - A0) / da - 0.5f, y = (th - TH0) / dt - 0.5f;
            const int x0 = std::max(0, int(x - reach / da)), x1 = std::min(w - 1, int(x + reach / da) + 1), y0 = std::max(0, int(y - reach / (dt * R))), y1 = std::min(H - 1, int(y + reach / (dt * R)) + 1);
            for (int j = y0; j <= y1; j++) for (int i = x0; i <= x1; i++) f(size_t(j) * w + i, (i - x) * da, (j - y) * dt * R);
        };
        Dice d{4711};
        // one scratch: starts at (a, th), heads `dir` radians away from the direction of the lathe marks, bends slowly
        const auto scratch = [&](float a, float th, float dir, float bend, float len, float wd, float depth, float shine) {
            const float n0 = d(0, 900); const int N = int(len / 0.016f);
            for (int k = 0; k < N; k++) {
                const float u = float(k) / N, s = k * 0.016f, R = std::max(P.at(a).x, 1.f), v = dir + bend * s; a += std::sin(v) * 0.016f; th += std::cos(v) * 0.016f / R; if (a > LEN - 0.3f || a < A0) break;
                const float skip = ease(-0.45f, 0.1f, n2(s * 0.45f, n0, 1001)), m = std::sin(kPi * std::min(u * 1.6f, 0.5f)) * ease(0, 0.45f, 1 - u) * skip * (0.75f + 0.35f * n2(s * 2.1f, n0, 1003)); if (m < 0.03f) continue;
                around(HW, HH, a, th, 2.3f * wd, [&](size_t i, float x, float y) {
                    const float q = std::fabs(x * std::cos(v) - y * std::sin(v)) / wd, l = std::fabs(x * std::sin(v) + y * std::cos(v)); if (l > 0.05f) return;
                    const float z = 0.5f - m * depth * std::exp(-2.2f * q * q) + 0.28f * m * depth * std::exp(-sq((q - 1.35f) / 0.42f)); float& o = h.data[i]; if (std::fabs(z - 0.5f) > std::fabs(o - 0.5f)) o = z;
                });
                if (k % 3 == 0) around(CW, CH, a, th, std::max(1.6f * wd, 0.09f), [&](size_t i, float x, float y) {
                    const float q = std::fabs(x * std::cos(v) - y * std::sin(v)), l = std::fabs(x * std::sin(v) + y * std::cos(v)); if (l > 0.09f) return;
                    const float w = m * shine * std::exp(-sq(q / std::max(wd, 0.045f))); for (int e = 0; e < 3; e++) c.data[i * 3 + e] = std::max(c.data[i * 3 + e], 1 + w); g.data[i] = std::max(g.data[i], 1 + 0.35f * w);
                });
            }
        };
        const auto anyTh = [&] { return d(TH0, TH1); };
        for (int k = 0; k < 64; k++) {                                              // passes of a spatula edge: a few hairlines side by side, mostly round the pan
            const float a = d(A0 + 6, LEN - 6), th = anyTh(), dir = d(-0.42f, 0.42f) + (d() < 0.5f ? kPi : 0), bend = d(-0.012f, 0.012f), len = 9 + 62 * sq(d()), gap = d(0.10f, 0.55f), dep = d(0.10f, 0.42f); const int n = 2 + int(7 * sq(d()));
            for (int j = 0; j < n; j++) scratch(a + (j + d(-0.3f, 0.3f)) * gap, th + d(-1, 1) * 0.02f, dir + d(-0.012f, 0.012f), bend, len * d(0.45f, 1.f), d(0.020f, 0.042f), dep * d(0.5f, 1.f), d(0.10f, 0.45f));
        }
        for (int k = 0; k < 340; k++) scratch(d(A0 + 4, LEN - 3), anyTh(), d(-kPi, kPi) * (d() < 0.55f ? 0.18f : 1.f), d(-0.05f, 0.05f), 1.5f + 19 * std::pow(d(), 2.4f), d(0.018f, 0.036f), d(0.08f, 0.34f), d(0.05f, 0.40f));
        for (int k = 0; k < 15; k++) scratch(d(A0 + 10, LEN - 6), anyTh(), d(-0.9f, 0.9f), d(-0.03f, 0.03f), d(4, 17), d(0.045f, 0.075f), d(0.6f, 1.f), d(0.3f, 0.7f));
        for (int k = 0; k < 46; k++) scratch(LEN - 0.4f - 3.4f * sq(d()), anyTh(), -kPi * 0.5f + d(-0.6f, 0.6f), 0, d(0.5f, 2.2f), d(0.04f, 0.09f), d(0.4f, 1.f), d(0.2f, 0.9f));   // knocks below the lip

        // cooked-on oil: an amber film above the pool, dried rings where drops landed, a few runs down the side
        std::vector<float> film(size_t(CW) * CH, 0.f);
        parallelFor(CH, [&](int j) {
            const float th = TH0 + (TH1 - TH0) * (j + 0.5f) / CH, C = std::cos(th), S = std::sin(th), e0 = poolEdge(th);
            for (int i = 0; i < CW; i++) {
                const float a = A0 + (LEN - A0) * (i + 0.5f) / CW, r = P.at(a).x, x = C * r, z = S * r, e = a - e0; float f = 0;
                const float wob = 0.9f * f2(x * 0.20f, z * 0.20f, 4, 1011) + 0.25f * f2(x * 1.1f, z * 1.1f, 3, 1013);
                for (int k = 0; k < 4; k++) {                                       // tide lines left as the level sank
                    const float at = 0.9f + 1.55f * k + (1.3f + 0.7f * k) * wob, q = e - at, on = clampf(0.55f + 1.5f * n2(th * (5 + 2 * k), 3.f * k, 1015));
                    f += on * (0.55f - 0.09f * k) * std::exp(-sq(q / (q < 0 ? 0.40f : 0.07f)));
                }
                f += 0.30f * ease(-1, 1, e) * (1 - ease(2, 13 + 9 * wob, e)) * clampf(0.5f + 0.8f * f2(x * 0.45f, z * 0.45f, 5, 1017));
                film[size_t(j) * CW + i] = f;
            }
        }, 16);
        for (int k = 0; k < 330; k++) {                                             // dried drops: thin inside, a darker rim
            const float a = R_FLOOR - 5 + (LEN - R_FLOOR) * std::pow(d(), 1.55f), th = anyTh(), r = 0.07f + 1.15f * std::pow(d(), 4.2f), s = d(0.25f, 0.95f), n0 = d(0, 900), sag = d(0, 0.35f);
            around(CW, CH, a, th, 1.6f * r + 0.15f, [&](size_t i, float x, float y) {
                const float an = std::atan2(y, x), q = std::hypot(x * (x < 0 ? 1 - sag * 0.6f : 1.f), y) / (r * (1 + 0.16f * n2(std::cos(an) * 1.7f + n0, std::sin(an) * 1.7f, 1021))), soft = 0.05f / r;
                film[i] = std::max(film[i], s * (0.36f * (1 - ease(1 - soft, 1 + soft, q)) + 0.55f * std::exp(-sq((q - 0.93f) / std::max(0.10f, soft)))));
            });
        }
        for (int k = 0; k < 7; k++) {                                               // runs
            float a = d(R_FLOOR + 14, LEN - 5), th = anyTh(); const float w = d(0.22f, 0.5f), s = d(0.25f, 0.6f), n0 = d(0, 900), end = R_FLOOR - d(0, 8); 
            for (; a > end; a -= 0.03f) { th += 0.0004f * n2(a * 0.35f, n0, 1023); const float ww = w * (1 + 0.25f * n2(a * 0.6f, n0, 1025));
                around(CW, CH, a, th, 1.5f * ww, [&](size_t i, float x, float y) { if (std::fabs(x) > 0.08f) return; const float q = std::fabs(y) / ww; film[i] = std::max(film[i], s * (0.30f * (1 - ease(0.9f, 1.1f, q)) + 0.55f * std::exp(-sq((q - 0.95f) / 0.16f)))); }); }
        }
        parallelFor(CH, [&](int j) {
            const float th = TH0 + (TH1 - TH0) * (j + 0.5f) / CH, C = std::cos(th), S = std::sin(th);
            for (int i = 0; i < CW; i++) {
                const float a = A0 + (LEN - A0) * (i + 0.5f) / CW, r = P.at(a).x, m = fadeAt(a, th); const size_t o = size_t(j) * CW + i; const float f = clampf(film[o]) * m;
                const float wipe = f2(a * 0.9f, th * 5.f, 4, 1031), haze = f2(C * r * 0.09f, S * r * 0.09f, 4, 1033);        // old wiping marks, uneven bloom
                const V3 t = mix(V3(1.f), V3{0.50f, 0.30f, 0.15f}, f) * (1 + m * (0.09f * wipe + 0.10f * haze));
                for (int e = 0; e < 3; e++) c.data[o * 3 + e] = mix(1.f, c.data[o * 3 + e], m) * t[e];
                g.data[o] = mix(1.f, g.data[o], m) * (1 + m * (0.10f * wipe + 0.13f * haze)) * mix(1.f, 0.78f, f);
            }
        }, 16);
        parallelFor(HH, [&](int j) { for (int i = 0; i < HW; i++) { float& v = h.data[size_t(j) * HW + i]; const float m = fadeAt(A0 + (LEN - A0) * (i + 0.5f) / HW, TH0 + (TH1 - TH0) * (j + 0.5f) / HH); v = mix(0.5f, v, m) + 0.10f * m * clampf(film[size_t(j / 2) * CW + i / 2]); } }, 16);
        return Wear{std::make_shared<const Texture>(std::move(h)), std::make_shared<const Texture>(std::move(c)), std::make_shared<const Texture>(std::move(g))};
    }();
    return W;
}

inline const std::shared_ptr<const Mesh>& inside() {
    static const auto m = [] {
        constexpr int ROWS = 210, COLS = 720; const Profile& P = profile();
        return revolve(ROWS, COLS, [&](int r, float th, V3& pos, V3& tex, V3& col, float& rough, float& w) {
            const float a = P.len() * std::pow(float(r) / (ROWS - 1), 0.86f); const V2 q = P.at(a);
            pos = insidePoint(a, th); tex = {a, th * 60.f, 0};                       // y runs along the marks of the lathe
            const V3 p = pos - CENTRE; const float big = f2(p.x * 0.028f, p.z * 0.028f, 4, 931), fine = f2(p.x * 0.16f, p.z * 0.16f, 4, 933);
            const float up = ease(R_FLOOR - 6, R_FLOOR + 34, a);
            // heat has coloured the floor over the burner and a band at the foot of the side
            const float ring = std::exp(-sq((q.x - 58 - 7 * big) / 17)), foot = std::exp(-sq((a - R_FLOOR - 9 - 5 * big) / 9));
            const float heat = clampf(0.10f + 0.30f * ring + 0.34f * foot + 0.20f * big + 0.07f * fine - 0.10f * up);
            col = temper(heat) * (1.f - 0.13f * clampf(0.5f + fine) - 0.12f * foot);
            // oil baked on just above the pool, thin and uneven
            const float e = poolEdge(th), bake = ease(e - 2, e + 1.5f, q.x) * (1 - ease(e + 4, e + 15 + 7 * big, a)) * clampf(0.35f + 1.3f * fine);
            col = mix(col, col * V3{0.60f, 0.42f, 0.26f}, 0.55f * bake);
            w = bake;                                                                                // burnt specks sit only in that band
            rough = clampf(0.265f + 0.05f * fine + 0.05f * big + 0.07f * bake + 0.03f * up, 0.17f, 0.5f);
        });
    }();
    return m;
}
// spatter that still clings to the side: shallow beads of oil, each following the metal under it
inline const std::shared_ptr<const Mesh>& beads() {
    static const auto m = [] {
        constexpr int RA = 11, SE = 34; Mesh m; Dice d{90210}; const float L = profile().len(); std::vector<V3> done;
        for (int k = 0; k < 74; k++) {
            const float a = R_FLOOR + 1.5f + (L - R_FLOOR - 8) * std::pow(d(), 1.25f), th = 1.5f * kPi + d(-1.05f, 1.05f), r = 0.10f + 1.05f * std::pow(d(), 3.6f), n0 = d(0, 900), sag = d(0.05f, 0.45f) * ease(0.2f, 0.9f, r), flat = d(0.19f, 0.30f);
            bool clash = false; for (auto& q : done) clash |= std::hypot(q.x - a, (q.y - th) * 95) < 1.3f * (r + q.z); if (clash) continue; done.push_back({a, th, r});
            const float R = std::max(profile().at(a).x, 1.f); const int o = int(m.pos.size());
            const auto put = [&](float x, float y, float h) { const Surf q = insideAt(std::clamp(a + x, 1.f, L - 0.2f), th + y / R); m.pos.push_back(q.p + q.n * h); };
            put(-0.1f * sag * r, 0, r * flat);
            for (int i = 1; i <= RA; i++) for (int j = 0; j < SE; j++) {
                const float u = float(i) / RA, an = kTau * j / SE, c = std::cos(an), s = std::sin(an), rr = r * u * (1 + 0.13f * u * n2(c * 1.5f + n0, s * 1.5f, 1041)) * (1 + sag * 0.7f * sq(std::max(0.f, -c)));
                put(rr * c, rr * s, i == RA ? -0.03f : r * flat * (1 - u * u) * (1 + 0.35f * sag * -c * u));
            }
            for (int j = 0; j < SE; j++) {
                const int j1 = (j + 1) % SE; m.tri.push_back({o, o + 1 + j1, o + 1 + j});
                for (int i = 0; i + 1 < RA; i++) { const int p = o + 1 + i * SE + j, q = o + 1 + i * SE + j1; m.tri.push_back({p, q, q + SE}); m.tri.push_back({p, q + SE, p + SE}); }
            }
            const int e = int(m.pos.size()); put(0, 0, -0.10f); for (int j = 0; j < SE; j++) { const int b = o + 1 + (RA - 1) * SE; m.tri.push_back({e, b + j, b + (j + 1) % SE}); }
        }
        double vol = 0; for (auto& t : m.tri) vol += dot(m.pos[t.a] - CENTRE, cross(m.pos[t.b] - CENTRE, m.pos[t.c] - CENTRE)); if (vol < 0) for (auto& t : m.tri) std::swap(t.b, t.c);
        m.computeNormals(); return std::make_shared<const Mesh>(std::move(m));
    }();
    return m;
}
// rounded lip, ground bright by years of lids and spoons
inline const std::shared_ptr<const Mesh>& lip() {
    static const auto m = [] {
        constexpr int ROWS = 26, COLS = 900;
        return revolve(ROWS, COLS, [&](int r, float th, V3& pos, V3& tex, V3& col, float& rough, float& w) {
            const float a = kPi * (1.10f - 1.20f * float(r) / (ROWS - 1)), h = WALL * 0.5f, wear = 0.5f + 0.5f * n2(std::cos(th) * 9, std::sin(th) * 9, 941);
            const float flat = 0.20f * h * std::pow(std::max(0.f, std::sin(a)), 6.f) * (0.6f + 0.4f * wear), R = R_IN + trueness(th, WALL_H) + h + h * std::cos(a);
            pos = CENTRE + V3{R * std::cos(th), WALL_H + h * std::sin(a) - flat - 0.06f, R * std::sin(th)}; tex = {(a + 4) * h, th * R_IN, 3.7f};
            w = 1; col = V3(0.90f + 0.10f * wear); rough = 0.20f + 0.07f * wear;
        });
    }();
    return m;
}
inline const std::shared_ptr<const Mesh>& outside() {
    static const auto m = [] {
        constexpr int ROWS = 64, COLS = 400; const Profile& P = profile();
        return revolve(ROWS, COLS, [&](int r, float th, V3& pos, V3& tex, V3& col, float& rough, float& w) {
            const float a = P.len() * (1 - float(r) / (ROWS - 1)); V2 q = P.at(a), q1 = P.at(std::min(a + 0.4f, P.len())), q0 = P.at(std::max(a - 0.4f, 0.f));
            V2 d{q1.x - q0.x, q1.y - q0.y}; float l = std::max(std::hypot(d.x, d.y), 1e-6f), thick = mix(BASE, WALL, ease(R_FLOOR - 4, R_FLOOR + 24, a));
            q.x = std::max(0.02f, q.x + trueness(th, q.y) + d.y / l * thick); q.y -= d.x / l * thick;
            pos = CENTRE + V3{q.x * std::cos(th), q.y, q.x * std::sin(th)}; tex = {a, th * R_IN, 11.3f};
            const float big = f2(pos.x * 0.03f, pos.z * 0.03f + pos.y * 0.03f, 4, 951), low = 1 - ease(2, 24, q.y + BASE);
            col = mix(V3{1, 1, 1}, V3{0.46f, 0.36f, 0.33f}, clampf(0.75f * low + 0.35f * big)); rough = 0.27f + 0.06f * big + 0.12f * low; w = 1;
        });
    }();
    return m;
}

// flat bar handle, bent up from a plate that is riveted to the side
inline Xf handleFrame() { Xf x; const float a = -HANDLE; x.x = {std::cos(a), 0, std::sin(a)}; x.y = {0, 1, 0}; x.z = cross(x.x, x.y); x.o = CENTRE; return x; }
inline const std::shared_ptr<const Mesh>& handle() {
    static const auto m = [] {
        std::vector<V3> path; const auto add = [&](float x, float y) { path.push_back({x, y, 0}); };
        const auto wall = [](float y) { const Profile& P = profile(); float lo = R_FLOOR, hi = P.len(); for (int k = 0; k < 30; k++) { float m = 0.5f * (lo + hi); (P.at(m).y < y ? lo : hi) = m; } return P.at(lo).x + WALL * 1.12f + 1.2f; };
        const std::vector<V2> key = {{wall(9.5f), 9.5f}, {wall(15), 15.f}, {wall(20.5f), 20.5f}, {wall(26), 26.f}, {111.5f, 32.5f}, {119.f, 38.5f}, {135.f, 44.5f}, {165.f, 52.f}, {202.f, 60.f}, {245.f, 68.f}};
        const int n = int(key.size());
        for (int k = 0; k + 1 < n; k++) for (int j = 0; j < 14; j++) {
            const float u = j / 14.f; auto g = [&](auto c) { float a = c(key[std::max(k - 1, 0)]), b = c(key[k]), d = c(key[k + 1]), e = c(key[std::min(k + 2, n - 1)]); return b + 0.5f * u * (d - a + u * (2 * a - 5 * b + 4 * d - e + u * (3 * (b - d) + e - a))); };
            add(g([](V2 v) { return v.x; }), g([](V2 v) { return v.y; }));
        }
        add(key.back().x, key.back().y);
        Mesh m; constexpr int AR = 56; const int N = int(path.size()); float s = 0;
        for (int k = 0; k < N; k++) {
            const V3 t = normalize(path[std::min(k + 1, N - 1)] - path[std::max(k - 1, 0)]), nn{-t.y, t.x, 0}; if (k) s += length(path[k] - path[k - 1]);
            const float f = float(k) / (N - 1), half = mix(15.f, 9.2f, ease(0.02f, 0.34f, f)) + 1.8f * ease(0.5f, 1.f, f), th = mix(1.25f, 2.6f, ease(0.12f, 0.42f, f)), cap = ease(0, 0.045f, f) * (1 - ease(0.985f, 1.f, f));
            for (int j = 0; j < AR; j++) {                                                          // rounded bar section
                const float a = kTau * j / AR, c = std::cos(a), si = std::sin(a), e = 0.24f;
                const float z = half * std::copysign(std::pow(std::fabs(c), e), c) * std::sqrt(std::max(cap, 0.02f)), y = th * std::copysign(std::pow(std::fabs(si), 0.55f), si);
                m.pos.push_back(path[k] + nn * y + V3{0, 0, z}); m.tex.push_back({z, s, y}); m.col.push_back(V3(0.94f + 0.06f * n2(s * 0.05f, z * 0.1f, 961))); m.rough.push_back(0.24f + 0.05f * n2(s * 0.11f, z * 0.2f, 963));
            }
        }
        for (int k = 0; k + 1 < N; k++) for (int j = 0; j < AR; j++) { int a = k * AR + j, b = k * AR + (j + 1) % AR; m.tri.push_back({a, a + AR, b + AR}); m.tri.push_back({a, b + AR, b}); }
        for (int e = 0; e < 2; e++) { const int o = e ? (N - 1) * AR : 0; for (int j = 1; j + 1 < AR; j++) m.tri.push_back(e ? Tri{o, o + j, o + j + 1} : Tri{o, o + j + 1, o + j}); }
        double vol = 0; for (auto& t : m.tri) vol += dot(m.pos[t.a], cross(m.pos[t.b], m.pos[t.c])); if (vol < 0) for (auto& t : m.tri) std::swap(t.b, t.c);
        m.w.assign(m.pos.size(), 1.f); m.computeNormals(); return std::make_shared<const Mesh>(std::move(m));
    }();
    return m;
}
inline const std::shared_ptr<const Mesh>& rivet() {   // head of a hammered rivet, +y out of the wall
    static const auto m = [] {
        std::vector<V2> p; p.push_back({4.35f, -0.4f}); p.push_back({4.35f, 0.02f});
        for (int k = 0; k <= 26; k++) { float a = k / 26.f * kPi * 0.5f; p.push_back({std::max(4.3f * std::cos(a), k == 26 ? 0.f : 0.01f), 0.05f + 1.55f * std::pow(std::sin(a), 0.82f)}); }
        Mesh q = makeLathe(p, 96);
        for (auto& v : q.pos) { const float d = std::hypot(v.x, v.z); v.y += (0.035f * n2(v.x * 0.9f, v.z * 0.9f, 971) - 0.05f * std::exp(-sq(d / 1.1f))) * ease(0, 0.6f, v.y); }
        q.tex = q.pos; q.computeNormals(); return std::make_shared<const Mesh>(std::move(q));
    }();
    return m;
}

// ---------------------------------------------------------------- oil
// Small waves on a thin film: exact linear solution for a disturbance that starts round,
//   h(r, t) = integral of A(k) J0(k r) cos(w t) exp(-g t) k dk,   w^2 = (G k + SIG k^3) tanh(k H),
// damped in the bulk and, mostly, by friction at the metal. Tabulated once for a source of a given size.
struct Waves {
    static constexpr int NR = 520, NT = 96; static constexpr float RMAX = 52.f, TMAX = 0.30f;
    std::vector<float> h;
    explicit Waves(float a) : h(size_t(NR) * NT) {
        constexpr int NK = 260; const float kmax = 9.f / a, dk = kmax / NK;
        std::vector<float> A(NK), w(NK), g(NK), k(NK);
        std::vector<double> J(6000); for (int i = 0; i < 6000; i++) J[i] = std::cyl_bessel_j(0, i * 0.1);
        auto j0 = [&](float x) { x *= 10; int i = std::min(int(x), 5998); return float(J[i] + (J[i + 1] - J[i]) * std::min(x - i, 1.f)); };
        for (int i = 0; i < NK; i++) {
            k[i] = (i + 0.5f) * dk; A[i] = -sq(k[i] * a) * std::exp(-0.25f * sq(k[i] * a)) * a * a * 0.25f;      // pushed down in the middle, raised around it, no net volume
            const float kh = k[i] * OIL, w0 = std::sqrt((G * k[i] + SIG * k[i] * sq(k[i])) * std::tanh(kh));
            g[i] = 2 * NU * sq(k[i]) + k[i] * std::sqrt(0.5f * NU * w0) / std::sinh(std::min(2 * kh, 20.f)); w[i] = std::sqrt(std::max(0.f, sq(w0) - 0.25f * sq(g[i])));
        }
        parallelFor(NT, [&](int t) {
            const float T = TMAX * sq(float(t) / (NT - 1));
            for (int r = 0; r < NR; r++) {
                const float R = RMAX * r / (NR - 1); double s = 0;
                for (int i = 0; i < NK; i++) { const float e = g[i] * T; if (e < 14) s += A[i] * j0(std::min(k[i] * R, 599.f)) * std::cos(w[i] * T) * std::exp(-e) * k[i] * dk; }
                h[size_t(t) * NR + r] = float(s);
            }
        }, 1);
    }
    float at(float r, float t) const {
        if (t <= 0 || t >= TMAX || r >= RMAX) return 0;
        const float a = std::sqrt(t / TMAX) * (NT - 1), b = r / RMAX * (NR - 1); const int i = std::min(int(a), NT - 2), j = std::min(int(b), NR - 2); const float u = a - i, v = b - j; const float* q = h.data() + size_t(i) * NR + j;
        return mix(mix(q[0], q[1], v), mix(q[NR], q[NR + 1], v), u) * (1 - ease(TMAX * 0.7f, TMAX, t)) * (1 - ease(RMAX * 0.75f, RMAX, r));
    }
};
inline const Waves& bigWaves() { static const Waves w(2.7f); return w; }
inline const Waves& smallWaves() { static const Waves w(0.85f); return w; }
constexpr float BIG_T = 0.30f, SMALL_T = 0.06f;

// ---- the splash of one strike: a thin crown pulled up from the film, fingers on its rim, drops thrown off the fingers
constexpr int DROPS = 30; constexpr bool CROWN = true;                     // false: ripples and bubbles only
struct Drop { V3 o, v; float r = 0, leave = 0, land = 0, th = 0; };        // starts at o when the kernel strikes, is on its own from `leave`, back in the oil at `land`
inline V3 dropAt(const Drop& d, float t) {
    if (t <= 0) return d.o;
    const float a = std::min(t, d.land); V3 p = d.o + d.v * a; p.y -= 0.5f * G * a * a;
    if (t > d.land) p.y = std::max(p.y + (d.v.y - G * d.land) * (t - d.land), -d.r - 0.2f);   // sinks into the film and out of sight
    return p;
}
inline float poolReach(V3 from, float th) {                               // distance from a point to the edge of the oil
    float lo = 0, hi = 170; const float c = std::cos(th), s = std::sin(th);
    for (int k = 0; k < 22; k++) { const float m = 0.5f * (lo + hi), x = from.x + c * m - CENTRE.x, z = from.z + s * m - CENTRE.z; (std::hypot(x, z) < poolEdge(std::atan2(z, x)) ? lo : hi) = m; }
    return lo;
}
struct Splash {
    Hit h; float power = 0; std::vector<Drop> d; uint32_t seed = 0;
    static constexpr float R0 = 1.9f;
    float base(float t) const { return R0 + 3.7f * (1 - std::exp(-std::max(t, 0.f) / 0.0060f)); }              // foot of the crown runs outwards
    float life() const { return 0.0125f + 0.0065f * power; }
    float wall(float th, float t) const {                                                                        // height of the sheet above the film
        const float x = t / life(); if (x <= 0 || x >= 1) return 0; const float c = std::cos(th), s = std::sin(th);
        const float tear = 0.42f + 0.58f * ease(-0.42f, 0.10f, n2(c * 1.6f, s * 1.6f, seed + 2)); float lobe = 0;       // low places where the sheet has already fallen back
        for (auto& q : d) if (q.r > 0) { float a = std::fabs(th - q.th); a = std::min(a, kTau - a) * base(t); const float w = 0.22f + 1.1f * q.r; if (a < 3 * w) lobe = std::max(lobe, (0.45f + 1.4f * q.r) * std::exp(-a / w)); }
        return 2.7f * power * std::pow(4 * x * (1 - x), 0.8f) * tear * (0.50f + 0.62f * lobe + 0.22f * n2(c * 1.3f, s * 1.3f, seed) + 0.12f * n2(c * 5.3f, s * 5.3f, seed + 1)) * (1 - 0.25f * c);
    }
};
inline Splash splashOf(const Hit& h, int index) {
    Splash S; S.h = h; S.seed = 1100u + 17u * uint32_t(index); S.power = clampf((h.speed - 330) / 850, 0, 1.15f); const float any = clampf((h.speed - 140) / 500);
    if (!CROWN) S.power = 0;
    if (!CROWN || any <= 0) return S;
    Dice d{S.seed * 7919u}; const float vs = std::sqrt(std::min(h.speed, 1400.f) / 1200);
    for (int k = 0; k < DROPS; k++) {
        Drop q; q.th = kTau * (k + 0.5f + d(-0.38f, 0.38f)) / DROPS; const float s = std::pow(d(), 2.1f), lift = d(), out = d(), late = d(), take = d();
        q.r = 0.055f + 0.33f * s; if (take > 0.25f + 0.75f * any) q.r = 0; const float c = std::cos(q.th), si = std::sin(q.th);
        q.o = h.pos + V3{Splash::R0 * c, 0, Splash::R0 * si}; q.o.y = OIL * 0.9f;
        const float up = vs * mix(720, 235, std::pow(lift, 0.8f)) * (1 - 0.25f * s); float side = up * mix(0.38f, 1.05f, out); q.land = 2 * up / G;
        side = std::min(side, 0.86f * std::max(poolReach(h.pos, q.th) - Splash::R0, 1.f) / q.land); q.v = {side * c, up, side * si}; q.leave = mix(0.0022f, 0.0075f, late) * (0.7f + 0.6f * s);
        S.d.push_back(q);
    }
    return S;
}
struct Dent { float x, z, r, up; };                                       // small raised or sunken place in the surface

// distance from the middle of a footprint to the skin of the kernel, along the surface of the oil
template <class T> float footAt(const T& q, float dx, float dz) {
    if constexpr (requires { q.rim.size(); }) if (q.rim[0] > 0) {
        const int n = int(q.rim.size()); float a = std::atan2(dz, dx) / kTau * n; if (a < 0) a += n; const int i = int(a) % n; return mix(q.rim[i], q.rim[(i + 1) % n], a - std::floor(a));
    }
    return q.radius;
}
struct Site { float from, to; Touch at; };                                // a stay of the kernel in the oil; its bubbles belong to the place, not to the body
template <class P> std::vector<Site> sites(const P& p) {
    std::vector<Site> v;
    if constexpr (requires { p.stands.size(); }) for (auto& q : p.stands) v.push_back({q.from, q.to, q.at});
    if (v.empty()) {
        float first = 1e9f; for (auto& h : p.hits) if (h.speed > 0) first = std::min(first, h.now);
        Touch t{}; t.pos = {0, 0, 0}; t.radius = p.c.close ? 3.2f : 0.f; v.push_back({-1, first, t});
        t.radius = 3.2f; if (first < 1e8f) for (auto& h : p.hits) if (h.now == first) t.pos = h.pos;
        v.push_back({first, 1e9f, t});
    }
    return v;
}

struct Bubble { V3 c; float r, skin; };                                   // r: the air; skin: thickness of the oil over it
struct Oil {
    const PanState& p;
    std::vector<float> climb;                                                    // how far the oil has crept up at each touch, 0..1
    std::vector<Splash> splash;
    std::vector<Bubble> air;                                                     // always the same number of them
    std::vector<Dent> dents; static constexpr int GN = 96; static constexpr float GS = 0.75f; std::vector<std::vector<int>> grid;

    explicit Oil(const PanState& s, bool all = true) : p(s) {
        bigWaves(); smallWaves();
        for (auto& c : p.touch) {
            float t = 1;                                                         // standing since before the shot began
            const Hit* last = nullptr; for (auto& h : p.hits) if (h.speed > 0 && h.now <= p.c.now && (!last || h.now > last->now)) last = &h;
            if (last) t = 1 - std::exp(-(p.c.now - last->now) / 0.016f);
            if constexpr (requires { p.stands.size(); }) if (!p.stands.empty()) { float from = -1; for (auto& q : p.stands) if (q.from <= p.c.now) from = std::max(from, q.from); t = from < 0 ? 1.f : 1 - std::exp(-(p.c.now - from) / 0.016f); }   // since it came down, not since the last knock
            climb.push_back(t * ease(0.f, 2.4f, c.radius) * (p.c.close ? 1 - 0.45f * ease(0.026f, 0.034f, p.c.now) : 1.f));
        }
        for (size_t k = 0; k < p.hits.size(); k++) { Hit q = p.hits[k]; if (p.c.close) q.speed = std::min(q.speed, 139.f); splash.push_back(splashOf(q, int(k))); splash.back().h = p.hits[k]; }   // the light flake makes ripples, no drops
        if (!all) return;
        bubbles(); grid.resize(size_t(GN) * GN);
        for (size_t k = 0; k < dents.size(); k++) {
            const Dent& d = dents[k]; const float w = 2.6f * d.r + 0.1f; const int x0 = std::max(0, cell(d.x - w)), x1 = std::min(GN - 1, cell(d.x + w)), z0 = std::max(0, cell(d.z - w)), z1 = std::min(GN - 1, cell(d.z + w));
            for (int j = z0; j <= z1; j++) for (int i = x0; i <= x1; i++) grid[size_t(j) * GN + i].push_back(int(k));
        }
    }
    static int cell(float x) { return int(std::floor(x / GS)) + GN / 2; }

    // everything but the bubbles' own menisci
    float calm(float x, float z) const {
        const float now = p.c.now, dx = x - CENTRE.x, dz = z - CENTRE.z, d = std::hypot(dx, dz), e = poolEdge(std::atan2(dz, dx)) - d; if (e <= 0) return -0.02f;
        // the edge lies on the metal at a few degrees; just inside it the oil is slightly thicker
        const float edge = 1 - std::exp(-e / 2.3f); float h = OIL * edge * (1 + 0.16f * std::exp(-sq((e - 5) / 3.5f)));
        // convection: slow cells a few mm wide, some microns high
        const float a = p.heat * edge, T = now * 5.5f;
        h += a * 0.011f * (noise(V3{x * 0.23f, T, z * 0.23f}, 981) + 0.45f * noise(V3{x * 0.55f + 7, T * 1.9f, z * 0.55f}, 983)) + 0.004f * n2(x * 0.07f, z * 0.07f, 985) * edge;
        float wave = 0, foot = 0;
        for (auto& S : splash) {
            const Hit& q = S.h; const float t = now - q.now; if (t <= 0) continue; const float r = std::hypot(x - q.pos.x, z - q.pos.z);
            if (t < BIG_T) wave += bigWaves().at(r, t) * 1.15f * std::min(std::fabs(q.speed) / 900.f, 1.25f) * (q.speed < 0 ? -0.6f : 1.f) * ease(0, clampf(1.3f / std::max(std::fabs(q.speed), 1.f), 0.0012f, 0.010f), t);   // the body needs time to push the film aside
            if (S.power > 0 && t < S.life()) { const float x1 = t / S.life(); foot = std::max(foot, 0.42f * S.power * 4 * x1 * (1 - x1) * std::exp(-sq((r - S.base(t)) / 0.62f))); }
            for (auto& f : S.d) if (f.r > 0.10f && t > f.land && t < f.land + SMALL_T) { const V3 o = f.o + f.v * f.land; const float rr = std::hypot(x - o.x, z - o.z); if (rr < 14) wave += smallWaves().at(rr, t - f.land) * 1.5f * sq(f.r / 0.38f) * (1 - ease(9, 14, rr)); }
        }
        h += edge * (foot + (wave > 0 ? wave : -0.8f * OIL * std::tanh(-wave / (0.8f * OIL))));                  // a trough cannot go through the metal
        // meniscus: climbs the skin of the kernel, fed by the film around it, which thins there
        for (size_t k = 0; k < p.touch.size(); k++) {
            const float ax = x - p.touch[k].pos.x, az = z - p.touch[k].pos.z, D = std::hypot(ax, az); if (D > 14) continue;
            const float r = D - footAt(p.touch[k], ax, az), uneven = 1 + 0.22f * n2(ax * 0.55f + 3, az * 0.55f, 987) + 0.10f * n2(ax * 1.7f, az * 1.7f, 989), up = sq(1 - clampf(r / 2.f)); h += climb[k] * edge * 0.30f * uneven * up;                 // never steeper than ~22 degrees: steeper oil mirrors the key light as a white patch
        }
        return std::max(h, 0.012f * edge);
    }
    float at(float x, float z) const {
        float h = calm(x, z); if (grid.empty()) return h; const int i = cell(x), j = cell(z); if (i < 0 || j < 0 || i >= GN || j >= GN) return h;
        float up = 0, down = 0;
        for (int k : grid[size_t(j) * GN + i]) { const Dent& d = dents[k]; const float q = std::hypot(x - d.x, z - d.z) / d.r; if (q > 2.6f) continue; const float w = d.up * (q < 0.8f ? 1.f : std::exp(-sq((q - 0.8f) / 0.62f))); if (w > 0) up = std::max(up, w); else down = std::min(down, w); }
        return h + up + down;
    }

    // Steam leaves the wet skin of the kernel as small bubbles. They sit along the contact line, grow with the square root of time,
    // some join, the film on top drains and breaks, and the next one starts in the same place. Others start on the hot metal and drift up.
    void bubbles() {
        const bool hot = p.c.close; const int LINE = hot ? 250 : 176, N1 = hot ? 134 : 84; constexpr int BED = 70, N0 = 46; const float now = p.c.now, heat = clampf(p.heat);
        // a film breaks in far less than one frame, so bubbles start, burst and restart between frames and never while the shutter is open
        const float frame = p.c.rate / 60, tick = std::floor(now / frame + 0.25f) * frame;
        const auto put = [&](V3 c, float r, float skin) { air.push_back({c, r, skin}); };
        const std::vector<Site> S = sites(p);
        for (size_t s = 0; s < S.size(); s++) {
            const Site& q = S[s]; const bool any = q.at.radius > 0.3f;
            for (int k = 0; k < LINE; k++) {
                const uint32_t id = hashu(uint32_t(k) * 7u + 1u, uint32_t(s) + 31u); const int tier = k < N0 ? 0 : k < N0 + N1 ? 1 : 2; const int n = tier == 0 ? N0 : tier == 1 ? N1 : LINE - N0 - N1, slot = tier == 0 ? k : tier == 1 ? k - N0 : k - N0 - N1;
                const bool big = hot && tier == 0 && slot % 6 == 3;                                                 // a few large domes
                const float L0 = u01(hashu(id, 1u)), quick = hot ? 0.32f : 1.f, P0 = big ? 0.030f + 0.012f * L0 : quick * (tier == 0 ? 0.075f + 0.16f * L0 : tier == 1 ? 0.040f + 0.10f * L0 : 0.016f + 0.05f * L0), gap = 0.004f + (hot ? 0.006f : 0.02f) * u01(hashu(id, 2u)), per = P0 + gap;
                const float start = (3.f + mix(-0.012f, 0.012f, u01(hashu(id, 7u)))) / per, phase = big ? 1 - (start - std::floor(start)) : u01(hashu(id, 3u));   // the large ones begin during the build and grow through it
                const float x = (tick + 3.f) / per + phase; const int turn = int(std::floor(x)); const float born = tick - (x - turn) * per, age = std::max(now - born, 0.f); const bool whole = tick - born < P0; const uint32_t c = hashu(id, uint32_t(turn) + 77u);
                const auto u = [&](uint32_t j) { return u01(hashu(c, j)); };
                const float t0 = kTau * (slot + 0.5f + 0.55f * (u(2) - 0.5f) + 0.3f * u01(hashu(id, 4u))) / n, th = t0 - 0.075f * std::sin(7 * t0 + 1.1f) - 0.03f * std::sin(13 * t0 + 4.f), dirx = std::cos(th), dirz = std::sin(th);
                // the pressure build of the close shot: more and larger bubbles up to the break, in uneven clusters, then calmer
                const float build = hot ? ease(-0.014f, 0.022f, born) : 1.f, calmer = hot ? 1 - 0.62f * ease(0.027f, 0.038f, born) : 1.f, thick = hot ? ease(-0.30f, 0.18f, n2(dirx * 1.9f + 5.f * s, dirz * 1.9f, 991)) : 1.f;
                const float R0 = big ? 0.52f + 0.20f * u(1) : (tier == 0 ? (hot ? 0.25f : 0.20f) + 0.22f * sq(u(1)) : tier == 1 ? (hot ? 0.125f : 0.10f) + 0.09f * u(1) : 0.062f + 0.03f * u(1)) * (hot ? mix(0.70f, 1.25f, build) : 1.f), lit = hot ? 1 - 0.36f * ease(0.15f, 0.75f, -dirx) : 1.f;   // on the side the key light reaches, smaller domes keep the glints small
                const float R = R0 * lit, share = !hot ? 0.10f + 0.90f * heat : big ? (born < -0.013f ? 0.f : 0.95f * calmer) : 0.10f + 0.90f * heat * mix(0.30f, 1.f, build) * calmer * mix(0.34f, 1.f, thick);
                const bool on = any && u(3) < share && born > q.from + 0.002f * u(4) && born < q.to + 0.001f;
                const float r = on && whole ? R * std::sqrt(clampf(age / P0)) : 0.f;
                const float out = u(5), off = !hot ? (tier == 0 ? 0.70f * R + 0.55f * sq(out) : 0.8f * R + (tier == 1 ? 1.15f : 1.3f) * sq(out))
                                             : big ? 0.75f * R + 0.7f * out : tier == 0 ? 0.75f * R + (0.6f + 1.3f * thick) * out * std::sqrt(out) : 0.8f * R + (0.7f + 1.9f * thick) * out * std::sqrt(out);   // hot: a loose raft, out of the shade of the hull
                const float D = footAt(q.at, dirx, dirz) + off, X = q.at.pos.x + dirx * D, Z = q.at.pos.z + dirz * D, H = calm(X, Z);
                const float y = std::max(H - r * (tier == 0 ? 0.42f : 0.55f), r + 0.02f); put({X, y, Z}, r, 0.010f + 0.035f * r);
                if (tier < 2 && r > 0.045f) dents.push_back({X, Z, r, 0.20f * r});
                if (on && tier == 0 && !whole) {
                    const float since = std::max(age - P0, 0.f), late = hot ? ease(0.040f, 0.0455f, born + P0) : 0.f;      // well after the break the hole eases in and stays shallow: a deep one focuses the light into a flash
                    const float early = -0.45f * R * std::exp(-since / 0.0022f) * std::cos(since * 1500), soft = -0.12f * R * ease(0.f, 0.0021f, since) * std::exp(-since / 0.0026f);
                    dents.push_back({X, Z, 1.25f * R, late <= 0 ? early : mix(early, soft, late)});
                }   // the hole it leaves closes with a wobble
            }
        }
        for (int k = 0; k < BED; k++) {
            const uint32_t id = hashu(uint32_t(k) + 5000u, 9u); const float P0 = 0.05f + 0.22f * u01(hashu(id, 1u)), per = P0 + 0.004f, x = (tick + 3.f) / per + u01(hashu(id, 3u)); const int turn = int(std::floor(x)); const float born = tick - (x - turn) * per, age = std::max(now - born, 0.f); const bool whole = tick - born < P0;
            const float rad = 2.f + 15.f * std::pow(u01(hashu(id, 5u)), 1.25f), th = kTau * u01(hashu(id, 6u)), X = rad * std::cos(th), Z = rad * std::sin(th) * 0.8f; const uint32_t c = hashu(id, uint32_t(turn) + 77u);   // the same pits in the metal every time
            const float R = 0.05f + 0.06f * sq(u01(hashu(c, 1u))); const bool on = u01(hashu(c, 2u)) < 0.9f * sq(heat); const float r = on && whole ? R * std::sqrt(clampf(age / P0)) : 0.f; const float H = calm(X, Z);
            const float w = R * std::sqrt(clampf(age / P0)), rise = 464 * w * w * std::max(0.f, std::min(age, P0) - 0.45f * P0); put({X, std::min(w * 0.92f + rise, H - w * 0.9f), Z}, H > 4 * r ? r : 0.f, 0.f);   // stays put as it bursts, or the shutter would smear it
        }
    }
};

// crown of one strike as a closed skin: up the outside, round the thick rim, down the inside, feet in the film
inline Mesh crownMesh(const Oil& O, const Splash& S) {
    constexpr int SEC = 720, UP = 18, CAP = 9, N = 2 * UP + CAP; const float t = O.p.c.now - S.h.now, rb = S.base(t); const bool live = t > 0 && t < S.life() * 1.6f;
    Mesh m; m.pos.resize(size_t(SEC) * N);
    static const std::vector<Tri> tri = [] { std::vector<Tri> v; for (int j = 0; j < SEC; j++) for (int i = 0; i < N; i++) { const int a = j * N + i, b = j * N + (i + 1) % N, c = (j + 1) % SEC * N + i, d = (j + 1) % SEC * N + (i + 1) % N; v.push_back({a, b, d}); v.push_back({a, d, c}); } return v; }();
    m.tri = tri;
    parallelFor(SEC, [&](int j) {
        const float th = kTau * j / SEC, c = std::cos(th), s = std::sin(th), film = std::max(O.calm(S.h.pos.x + c * rb, S.h.pos.z + s * rb), 0.1f), H = live ? S.wall(th, t) : 0.f; const float yb = 0.35f * std::min(film, OIL);
        V2 rim{rb + 0.52f * H, live && H > 0 ? mix(yb, film + H, ease(0, 0.25f, H)) : yb}; float knob = 0;
        if (live) for (auto& d : S.d) if (d.r > 0) {                                                             // fingers follow the drop they feed, then fall back
            float a = std::fabs(th - d.th); a = std::min(a, kTau - a) * rb; const float wd = 0.10f + 0.55f * d.r; if (a > 3.2f * wd) continue;
            const float tt = std::min(t, d.leave), back = t > d.leave ? std::exp(-(t - d.leave) / 0.0040f) * (1 - ease(S.life(), S.life() * 1.55f, t)) : 1.f, w = std::exp(-sq(a / wd)) * back;
            const V3 q = dropAt(d, tt); const float qr = std::hypot(q.x - S.h.pos.x, q.z - S.h.pos.z); const V2 tip{std::max(qr, rim.x), std::max(q.y, rim.y)}; rim = {mix(rim.x, tip.x, w), mix(rim.y, tip.y, w)}; knob = std::max(knob, w * 0.75f * d.r);
        }
        const float len = std::hypot(rim.x - rb, rim.y - yb), full = ease(0.0f, 0.5f, len), bead = full * (0.085f + knob); 
        const auto mid = [&](float u) { return V2{mix(rb, rim.x, std::pow(u, 1.45f)), mix(yb, rim.y, u)}; };
        const auto half = [&](float u) { return full * (mix(0.20f, 0.055f, ease(0, 0.6f, u)) + 0.16f * std::exp(-u * len / 0.22f)) + std::max(0.f, bead - 0.055f * full) * std::exp(-sq((1 - u) * len / (1.6f * bead + 1e-4f))) + 0.004f; };
        for (int i = 0; i < N; i++) {
            V2 q; if (i < UP || i >= UP + CAP) {
                const bool in = i >= UP; const float u = std::pow(in ? float(N - 1 - i) / (UP - 1) : float(i) / (UP - 1), 0.8f), e = 0.02f; const V2 a = mid(std::max(u - e, 0.f)), b = mid(std::min(u + e, 1.f)); const float l = std::max(std::hypot(b.x - a.x, b.y - a.y), 1e-5f), w = half(u) * (in ? -1 : 1); q = mid(u); q.x += (b.y - a.y) / l * w; q.y -= (b.x - a.x) / l * w;
            } else {
                const V2 a = mid(0.98f), b = mid(1); const float l = std::max(std::hypot(b.x - a.x, b.y - a.y), 1e-5f), w = half(1), an = kPi * (i - UP + 1) / (CAP + 1); const V2 T{(b.x - a.x) / l, (b.y - a.y) / l}; q = {b.x + w * (T.y * std::cos(an) + T.x * std::sin(an)), b.y + w * (-T.x * std::cos(an) + T.y * std::sin(an))};
            }
            m.pos[size_t(j) * N + i] = {S.h.pos.x + c * q.x, q.y, S.h.pos.z + s * q.x};
        }
    }, 16);
    m.computeNormals(); return m;
}

inline Mesh oilMesh(const Oil& O) {
    // polar grid around the landing point, dense there, ending on the edge of the pool in every direction
    constexpr int ROWS = 300, COLS = 640; constexpr float S = 6.f;
    static const std::vector<V2> xz = [] {
        std::vector<V2> v(size_t(ROWS) * COLS);
        for (int c = 0; c < COLS; c++) {
            const float th = kTau * c / COLS, x = std::cos(th), z = std::sin(th); float lo = 0, hi = 160;
            for (int k = 0; k < 30; k++) { const float m = 0.5f * (lo + hi), dx = x * m - CENTRE.x, dz = z * m - CENTRE.z; (std::hypot(dx, dz) < poolEdge(std::atan2(dz, dx)) ? lo : hi) = m; }
            const float D = lo + 0.02f, k = std::asinh(D / S);
            for (int r = 0; r < ROWS; r++) { const float q = r == 0 ? 0.003f : S * std::sinh(k * std::pow(float(r) / (ROWS - 1), 1.05f)); v[size_t(r) * COLS + c] = {x * q, z * q}; }
        }
        return v;
    }();
    static const std::vector<Tri> tri = [] {
        std::vector<Tri> t; const int n = ROWS * COLS;
        for (int r = 0; r + 1 < ROWS; r++) for (int c = 0; c < COLS; c++) { const int a = r * COLS + c, b = r * COLS + (c + 1) % COLS; t.push_back({a, b, b + COLS}); t.push_back({a, b + COLS, a + COLS}); }
        for (int c = 0; c < COLS; c++) {
            const int c1 = (c + 1) % COLS, e = (ROWS - 1) * COLS;
            t.push_back({n, c1, c}); t.push_back({e + c, e + c1, n + 1 + c1}); t.push_back({e + c, n + 1 + c1, n + 1 + c}); t.push_back({n + 1 + COLS, n + 1 + c, n + 1 + c1});
        }
        return t;
    }();
    Mesh m; const size_t n = size_t(ROWS) * COLS; m.pos.resize(n + COLS + 2); m.tri = tri;
    parallelFor(ROWS, [&](int r) { for (int c = 0; c < COLS; c++) { const V2 q = xz[size_t(r) * COLS + c]; m.pos[size_t(r) * COLS + c] = {q.x, r == ROWS - 1 ? -0.02f : O.at(q.x, q.y), q.y}; } }, 4);
    m.pos[n] = {0, O.at(0, 0), 0};
    for (int c = 0; c < COLS; c++) { const V2 q = xz[n - COLS + c]; m.pos[n + 1 + c] = {q.x, -0.12f, q.y}; }
    m.pos[n + 1 + COLS] = {0, -0.12f, 40}; m.tex = m.pos; m.computeNormals();
    return m;
}

// ---------------------------------------------------------------- materials
struct Mats { int inside, lip, outside, handle, oil, air; };
inline Detail layer(Pat p, V3 size, float bump, float rough, V3 col, float cm, uint32_t seed, float lo = 0, float hi = 1, int oct = 4, float warp = 0) {
    Detail d; d.pat = p; d.size = size; d.bump = bump; d.rough = rough; d.color = col; d.colorMix = cm; d.seed = seed; d.lo = lo; d.hi = hi; d.octaves = oct; d.warp = warp; return d;
}
inline Mats materials(Scene& s) {
    Mats M; const V3 bright{0.42f, 0.405f, 0.385f}, dark{0.075f, 0.066f, 0.058f};
    Mat in = metalMat({0.205f, 0.194f, 0.183f}, 0.27f); in.name = "used dark steel"; in.aniso = 0.72f; in.anisoAxis = {0, 1, 0};
    in.add(layer(Pat::Brushed, {0.055f, 0.42f, 1}, 0.00055f, 0.10f, dark, 0.20f, 11, 0.30f, 0.85f, 3))              // marks of the lathe
      .add(layer(Pat::Brushed, {0.42f, 0.75f, 1}, 0.0016f, 0.05f, bright, 0.22f, 13, 0.50f, 0.95f, 3))              // broader turns
      .add(layer(Pat::Fbm, {2.6f, 1.7f, 2.6f}, 0, 0.05f, {0.125f, 0.092f, 0.064f}, 0.15f, 23, 0.52f, 0.90f, 5, 0.4f))   // seasoning
      ;
    { Detail d = layer(Pat::Speckle, {0.8f, 0.8f, 0.8f}, 0.004f, 0.16f, {0.045f, 0.031f, 0.021f}, 0.32f, 29, 0.35f, 1.f, 3, 0.7f); d.useW = true; in.add(d); }   // burnt specks
    if (WEAR) { const Wear& W = wear(); in.bumpTex = s.texture(W.height); in.bumpScale = 0.0052f; in.colorTex = s.texture(W.tint); in.roughTex = s.texture(W.gloss); }
    M.inside = s.mat(in);
    Mat lp = metalMat({0.50f, 0.49f, 0.475f}, 0.22f); lp.name = "ground steel lip"; lp.aniso = 0.6f; lp.anisoAxis = {0, 1, 0};
    lp.add(layer(Pat::Brushed, {0.05f, 0.5f, 1}, 0.0008f, 0.10f, dark, 0.22f, 31, 0.3f, 0.9f, 3)).add(layer(Pat::Scratches, {1.4f, 1.4f, 1.4f}, -0.0016f, 0.08f, dark, 0.25f, 37))
      .add(layer(Pat::Fbm, {7, 7, 7}, 0, 0.10f, {0.22f, 0.16f, 0.11f}, 0.35f, 41, 0.55f, 0.9f, 5, 0.6f));
    M.lip = s.mat(lp);
    Mat out = metalMat({0.47f, 0.235f, 0.130f}, 0.29f); out.name = "brushed copper brown"; out.aniso = 0.80f; out.anisoAxis = {0, 1, 0};
    out.add(layer(Pat::Brushed, {0.07f, 0.8f, 1}, 0.0012f, 0.12f, {0.13f, 0.055f, 0.030f}, 0.38f, 43, 0.25f, 0.9f, 4)).add(layer(Pat::Brushed, {0.6f, 1.2f, 1}, 0.0015f, 0.05f, {0.62f, 0.36f, 0.22f}, 0.25f, 47, 0.5f, 0.95f, 3))
       .add(layer(Pat::Scratches, {3, 3, 3}, -0.0016f, 0.08f, {0.60f, 0.42f, 0.30f}, 0.35f, 53)).add(layer(Pat::Fbm, {11, 11, 11}, 0, 0.12f, {0.07f, 0.035f, 0.024f}, 0.45f, 59, 0.5f, 0.9f, 5, 0.8f));
    M.outside = s.mat(out);
    Mat ha = metalMat({0.46f, 0.455f, 0.445f}, 0.24f); ha.name = "brushed steel handle"; ha.aniso = 0.65f; ha.anisoAxis = {0, 1, 0};
    ha.add(layer(Pat::Brushed, {0.07f, 0.7f, 1}, 0.0010f, 0.10f, dark, 0.22f, 61, 0.3f, 0.9f, 3)).add(layer(Pat::Scratches, {2, 2, 2}, -0.0015f, 0.06f, dark, 0.22f, 67));
    M.handle = s.mat(ha);
    Mat oil = glassMat(1.468f, 0.f, tintAt({0.955f, 0.74f, 0.265f}, 1.5f)); oil.name = "hot oil"; oil.priority = 1;
    M.oil = s.mat(oil); M.air = s.mat(airMat());
    return M;
}

inline void build(Scene& s, const PanState& p) {
    const Mats M = materials(s);
    s.instance(inside(), M.inside); if (WEAR) s.instance(beads(), M.oil); s.instance(lip(), M.lip); s.instance(outside(), M.outside);
    const Xf H = handleFrame(); s.instance(handle(), M.handle, H);
    for (int k = 0; k < 2; k++) {                                                // two heads on the inside, where the plate is fixed
        const float th = HANDLE + (k ? 0.088f : -0.088f); const V2 a = profile().at(profile().len() * 0.845f), b = profile().at(profile().len() * 0.865f);
        const V3 rad{std::cos(th), 0, -std::sin(th)}; const V3 t = normalize(rad * (b.x - a.x) + V3{0, b.y - a.y, 0}), side = normalize(cross(t, rad)); V3 n = normalize(cross(side, t)); if (dot(n, rad) > 0) n = -n;
        Xf x; x.y = n; x.x = t; x.z = cross(x.x, x.y); x.o = CENTRE + rad * a.x + V3{0, a.y, 0} - n * 0.12f; s.instance(rivet(), M.handle, x); s.insts.back().id = uint32_t(k + 1);
    }
    const Oil O(p);
    s.add(oilMesh(O), M.oil);
    for (auto& S : O.splash) {
        if (S.power > 0) s.add(crownMesh(O, S), M.oil);
        for (auto& d : S.d) { const float t = p.c.now - S.h.now; s.sphere(dropAt(d, t), d.r > 0 && t > 0 ? d.r * mix(0.35f, 1.f, ease(0, d.leave * 1.1f, t)) : 1e-5f, M.oil); }
    }
    for (auto& b : O.air) {                                                      // a bubble is air inside a skin of oil that joins the film
        s.sphere(b.c, b.r > 0 && b.skin > 0 ? b.r + b.skin : 1e-5f, M.oil); s.sphere(b.c, std::max(b.r, 1e-5f), M.air);
    }
}
}  // namespace pan

// ---------------------------------------------------------------- public
inline float oilHeight(const PanState& p, V3 at) { return pan::Oil(p, false).calm(at.x, at.z); }
inline void addPan(Scene& s, const PanState& p) { pan::build(s, p); }
}  // namespace corn
