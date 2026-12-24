// Shot 06 - MATCH STRIKING. Extreme macro ignition of a wooden safety match.
// Units: mm, screen seconds, kelvin. World: +y up, strike strip top is y ~ 0, camera looks toward -z.
//
// What is simulated here:
//   * thermal front   - arrival times on the head surface from a shortest-path (eikonal) solve with
//                       heterogeneous burn speed, seeded at frictional hot spots on the contact rim
//   * debris          - cohesive granular particles sheared from the contact, colliding with the
//                       strip height field, the moving head and each other
//   * flame           - incompressible buoyant flow on a moving, growing MAC grid with a mixture
//                       fraction flame sheet, soot growth / oxidation and smoke
//   * wear            - the head is planed off by the strip along the contact plane
#include "scene_api.h"
#include "match_sim.h"
#include "fire_fill.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <queue>
#include <unordered_map>
#include <vector>

namespace m06 {
// ------------------------------------------------------------------------------------------ math
static inline float len(V3 a) { return length(a); }
static inline float smm(float a, float b, float x) { x = sat((x - a) / (b - a)); return x * x * x * (x * (6 * x - 15) + 10); }
static const float PI = kPi;

// ----------------------------------------------------------------------------------------- noise
static inline uint32_t hsh(uint32_t x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; return x ^ (x >> 16); }
static inline uint32_t h3(int x, int y, int z, uint32_t s) { return hsh(uint32_t(x) * 73856093u ^ hsh(uint32_t(y) * 19349663u ^ hsh(uint32_t(z) * 83492791u + s))); }
static inline float uf(uint32_t h) { return (h >> 8) * (1.f / 16777216.f); }
struct Rng {
    uint32_t s;
    explicit Rng(uint32_t k) : s(hsh(k + 77)) {}
    float u() { s = s * 747796405u + 2891336453u; return uf(hsh(s)); }
    float r(float a, float b) { return a + (b - a) * u(); }
    float g() { float a = std::max(1e-7f, u()); return std::sqrt(-2 * std::log(a)) * std::cos(2 * PI * u()); }
    V3 dir() { float z = r(-1, 1), p = r(0, 2 * PI), q = std::sqrt(1 - z * z); return {q * std::cos(p), q * std::sin(p), z}; }
};
static float fb(V3 p, int oct, uint32_t s = 0, float gain = .5f) { // unnormalised octaves
    float a = 1, r = 0;
    for (int i = 0; i < oct; i++) { r += a * noise(p, s + i * 131); p = p * 2.03f + V3{3.1f, 7.7f, 1.3f}; a *= gain; }
    return r;
}
static Cell worley(V3 p, uint32_t s) {
    int X = int(std::floor(p.x)), Y = int(std::floor(p.y)), Z = int(std::floor(p.z));
    Cell c{9, 9, 0};
    for (int k = -1; k < 2; k++) for (int j = -1; j < 2; j++) for (int i = -1; i < 2; i++) {
        uint32_t h = h3(X + i, Y + j, Z + k, s);
        V3 d = V3{float(X + i) + uf(h), float(Y + j) + uf(hsh(h + 1)), float(Z + k) + uf(hsh(h + 2))} - p;
        float q = dot(d, d);
        if (q < c.f1) { c.f2 = c.f1; c.f1 = q; c.id = h; } else if (q < c.f2) c.f2 = q;
    }
    c.f1 = std::sqrt(c.f1); c.f2 = std::sqrt(c.f2);
    return c;
}

// -------------------------------------------------------------------------------------- geometry
struct Chip { V3 p; Rot r; V3 s; V3 color; float rough; int shape; }; // small static solid
typedef std::shared_ptr<const Mesh> MeshP;
// Convex fragments: a finely tessellated sphere cut by random cleavage planes, edges slightly chipped.
static MeshP cleaved(Rng& g, int planes, V3 stretch, bool monoclinic, int sub) {
    Mesh s = makeSphere(1, sub);
    std::vector<std::pair<V3, float>> pl;
    if (monoclinic) {
        V3 a[3] = {unit({1, .19f, .06f}), unit({-.12f, 1, 0}), {0, 0, 1}};
        for (V3 n : a) { pl.push_back({n, g.r(.55f, .72f)}); pl.push_back({-n, g.r(.55f, .72f)}); }
    }
    for (int i = 0; i < planes; i++) pl.push_back({g.dir(), g.r(.5f, .82f)});
    uint32_t sd = g.s;
    for (auto& p : s.pos) {
        V3 q0 = p; float k = 1, k2 = 1; int who = 0;
        for (size_t i = 0; i < pl.size(); i++) {
            float d = dot(q0, pl[i].first); if (d < 1e-4f) continue;
            float z = pl[i].second / d;
            if (z < k) { k2 = k; k = z; who = int(i); } else if (z < k2) k2 = z;
        }
        float edge = std::exp(-(k2 - k) * 26);                       // near a second plane
        k -= edge * (.018f + .05f * sat(noise(q0 * 7.f, sd)));       // rounded, nicked edges
        k += .010f * std::sin(26 * dot(q0, pl[(who + 1) % pl.size()].first) + 3 * noise(q0 * 3.f, sd + 1)) * (1 - edge); // conchoidal / growth steps
        k += .006f * noise(q0 * 16.f, sd + 2);
        p = q0 * k * stretch;
    }
    s.tex = s.pos; s.computeNormals();
    return std::make_shared<const Mesh>(std::move(s));
}
static MeshP clump(uint32_t seed, int sub, float rough) { // crushed crumb: a broken chunk with torn faces and open pores
    Mesh s = makeSphere(1, sub);
    V3 st = V3{1, .72f + .3f * uf(hsh(seed)), .70f + .3f * uf(hsh(seed + 1))};
    for (auto& p : s.pos) {
        V3 q = p * 1.5f + V3{seed * 3.7f, seed * 1.9f, 0};
        Cell c = worley(q, seed), e = worley(q * 2.4f, seed + 1), f = worley(q * 5.6f, seed + 2);
        float r = .66f + rough * (.20f * (.62f - c.f1) + .11f * (.55f - e.f1) + .06f * (.5f - f.f1) + .16f * noise(q * 1.1f, seed + 3) + .040f * fb(q * 9.f, 3, seed + 4));
        if (rough > .3f) for (int k = 0; k < 7; k++) { // fracture planes, each a little uneven
            uint32_t a = hsh(seed * 131 + k); float z = 2 * uf(a) - 1, ph = 6.2832f * uf(hsh(a + 1)), w = std::sqrt(1 - z * z);
            float d = dot(p, V3{w * std::cos(ph), w * std::sin(ph), z}), lim = .36f + .26f * uf(hsh(a + 2)) + .035f * noise(q * 4.f, a);
            if (d > .05f) r = std::min(r, lim / d);
        }
        if (uf(hsh(e.id + 1)) < .22f) r -= .16f * rough * sm(.42f, .1f, e.f1);
        p = p * std::max(.25f, r) * st;
    }
    s.tex = s.pos; s.computeNormals();
    return std::make_shared<const Mesh>(std::move(s));
}
enum ShapeId { S_KCL0 = 0, S_GLASS0 = 6, S_CLUMP0 = 12, S_BEAD0 = 20, S_SPARK = 23 };
static bool g_draft = false; // coarse shapes for the desktop preview only
static float g_px = 1; // pixels per mm at the focal plane, for shape level of detail
static const std::vector<MeshP>& shapes(float r) { // the same solids at three tessellations; picked so facets stay below a pixel or two
    static std::vector<MeshP> lod[3];
    int L = g_draft ? 0 : r * g_px < 5 ? 0 : r * g_px < 22 ? 1 : 2;
    auto& v = lod[L];
    if (v.empty()) {
        Rng g(11); int f = L == 0 ? (g_draft ? 2 : 3) : L == 1 ? 4 : 5;
        for (int i = 0; i < 6; i++) v.push_back(cleaved(g, 2 + i / 2, {1, g.r(.7f, .95f), g.r(.4f, .8f)}, true, f));
        for (int i = 0; i < 6; i++) v.push_back(cleaved(g, 8, {1, g.r(.55f, .9f), g.r(.35f, .7f)}, false, f));
        for (int i = 0; i < 8; i++) v.push_back(clump(40 + i, f, 1.f));
        for (int i = 0; i < 3; i++) v.push_back(clump(70 + i, f, .16f));
        v.push_back(clump(91, std::min(f, 3), .7f));
    }
    return v;
}

// ------------------------------------------------------------------------------------ screenplay
// 0.0-1.1  iconic head glides down and is drawn onto the strip
// 1.1-2.4  dive to 1.4 mm wide frame at the contact
// 2.4-3.2  friction: crystals shear out, debris piles up
// 3.1-4.6  hot spots ignite, front creeps through the paste, first gas flame
// 4.6-6.2  the head flares, the match lifts off
// 6.2-8.0  pull back to the burning silhouette
static const float T_TOUCH = .95f, T_IGN = 3.02f, T_LIFT = 4.72f;

struct Key { float t, v; };
static float curve(const std::vector<Key>& k, float t) { // monotone cubic
    int n = int(k.size());
    if (t <= k[0].t) return k[0].v;
    if (t >= k[n - 1].t) return k[n - 1].v;
    int i = 0;
    while (t > k[i + 1].t) i++;
    auto sl = [&](int a) { return (k[a + 1].v - k[a].v) / (k[a + 1].t - k[a].t); };
    auto tan = [&](int a) {
        if (a == 0 || a == n - 1) return 0.f;
        float p = sl(a - 1), q = sl(a);
        return p * q <= 0 ? 0.f : 2 * p * q / (p + q);
    };
    float h = k[i + 1].t - k[i].t, u = (t - k[i].t) / h, u2 = u * u, u3 = u2 * u;
    return k[i].v * (2 * u3 - 3 * u2 + 1) + h * tan(i) * (u3 - 2 * u2 + u) + k[i + 1].v * (3 * u2 - 2 * u3) + h * tan(i + 1) * (u3 - u2);
}
static Rot frameFrom(V3 a) {
    Rot r; r.A = unit(a);
    r.X = unit(cross({0, 0, 1}, r.A)); // square stick shows one flat face to the lens, slightly rolled
    r.Y = cross(r.A, r.X);
    float c = std::cos(.42f), s = std::sin(.42f);
    V3 x = r.X * c + r.Y * s; r.Y = r.Y * c - r.X * s; r.X = x;
    return r;
}
static V3 axisAt(float t) {
    float th = curve({{0, 56}, {.9f, 54}, {T_LIFT, 54}, {5.3f, 40}, {6.7f, -7}, {8, -11}}, t) * PI / 180;
    float yaw = .30f;
    return {std::cos(th) * std::cos(yaw), std::sin(th), -std::cos(th) * std::sin(yaw)};
}
static float dragX(float t) { return curve({{0, -3.7f}, {T_TOUCH, -2.0f}, {2.2f, -.35f}, {3.2f, .12f}, {4.6f, .75f}, {5.2f, 1.9f}, {6.4f, 7.f}, {8, 9.f}}, t); }
static float wearAt(float t) { return .050f * sm(T_TOUCH, 2.6f, t) + .012f * sm(2.6f, T_LIFT, t); }
static float liftAt(float t) {
    if (t < T_TOUCH) { float u = 1 - t / T_TOUCH; return .95f * u * u * (1 + .4f * u); }
    return curve({{T_LIFT, 0}, {5.2f, 1.6f}, {6.1f, 17}, {7.0f, 33}, {8, 35.5f}}, t);
}
static V3 supportLocal(V3 n) { // ellipsoidal tip point with outward normal n (local)
    V3 A{RM * RM * n.x, RM * RM * n.y, S1 * S1 * n.z};
    float d = std::sqrt(dot(A, n));
    return V3{0, 0, S1} + A * (1 / d);
}
static Pose poseAt(float t) {
    Pose p;
    p.r = frameFrom(axisAt(t));
    p.wear = wearAt(t);
    V3 sl = supportLocal(p.r.in({0, -1, 0}));
    p.contact = {dragX(t), liftAt(t), 0};
    if (t < T_TOUCH) { float u = 1 - t / T_TOUCH; p.contact += V3{-4.2f, 3.4f, 0} * (u * u); } // comes in from above the left end of the striker
    // stick-slip chatter while rubbing
    float rub = sm(T_TOUCH, T_TOUCH + .2f, t) * (1 - sm(T_LIFT - .1f, T_LIFT + .1f, t));
    p.contact.x += rub * .012f * noise({t * 6.5f, 3, 0}, 5);
    p.contact.y += rub * .0025f * noise({t * 9.f, 8, 0}, 6);
    p.o = p.contact - V3{0, p.wear, 0} - p.r.out(sl);
    return p;
}

// ------------------------------------------------------------------------------------ strip field
// Crushed-mineral layer: every cell holds one polygonal grain with a tilted, bevelled top.
static float grit(float x, float z, float f, float fill, uint32_t sd, float* tone = nullptr) {
    x *= f; z *= f; int X = int(std::floor(x)), Z = int(std::floor(z)); float best = 0;
    for (int j = -1; j < 2; j++) for (int i = -1; i < 2; i++) {
        uint32_t q = h3(X + i, 7, Z + j, sd);
        if (uf(hsh(q + 9)) > fill) continue;
        float dx = x - (X + i + uf(hsh(q + 1))), dz = z - (Z + j + uf(hsh(q + 2))), R = .30f + .42f * uf(hsh(q + 3)), e = 0, a0 = 6.283f * uf(hsh(q + 4));
        for (int k = 0; k < 6; k++) {
            float a = a0 + k * 1.047f + .55f * (uf(hsh(q + 10 + k)) - .5f), rr = R * (.72f + .5f * uf(hsh(q + 20 + k)));
            e = std::max(e, (dx * std::cos(a) + dz * std::sin(a)) / rr);
        }
        if (e >= 1) continue;
        float tx = uf(hsh(q + 5)) - .5f, tz = uf(hsh(q + 6)) - .5f, top = (.35f + .65f * uf(hsh(q + 7))) * (1 + 1.1f * (tx * dx + tz * dz) / R);
        float y = top * sm(1.0f, .62f, e);
        if (y > best) { best = y; if (tone) *tone = uf(hsh(q + 8)); }
    }
    return best;
}
static float stripH(float x, float z, bool fine = true) {
    V3 p{x, 0, z};
    float h = .018f * noise(p * 1.7f, 21) + .010f * noise(p * 6.3f, 22);
    float wx = x + .012f * noise(p * 17.f, 27), wz = z + .012f * noise(p * 17.f, 28);
    float a = grit(wx, wz, 8.5f, .62f, 23), b = grit(wx, wz, 21.f, .72f, 24);
    h += .040f * a + .017f * b * (1 - .5f * a) - .010f * sm(.1f, .45f, noise(p * 13.f, 26)) * (1 - a);
    if (fine) h += .0065f * grit(x, z, 52.f, .8f, 25) + .0035f * fb(p * 70.f, 3, 29);
    return h - .026f;
}
static std::vector<float> graded(float lo, float hi, float a, float b, float fine, float grow, float cap) {
    std::vector<float> l, r;
    int n = int((b - a) / fine);
    for (int i = 0; i <= n; i++) r.push_back(a + (b - a) * i / n);
    float x = b, d = fine;
    while (x < hi) { d = std::min(cap, d * grow); x = std::min(hi, x + d); r.push_back(x); }
    x = a; d = fine;
    while (x > lo) { d = std::min(cap, d * grow); x = std::max(lo, x - d); l.push_back(x); }
    std::reverse(l.begin(), l.end());
    l.insert(l.end(), r.begin(), r.end());
    return l;
}
constexpr float BOX_Y = -.075f; // cardboard surface under the striker coating
static float stripIn(float x, float z) { // mm inside the printed edge of the striker band
    float n = .10f * noise({x * .9f, z * .9f, 0}, 201) + .07f * noise({x * 4.f, z * 4.f, 0}, 202) + .05f * noise({x * 15.f, z * 15.f, 0}, 203);
    return std::min(std::min(x + 25.7f, 25.7f - x), std::min(z + 5.25f, 5.05f - z)) + n;
}
struct Strip { MeshP m; std::vector<Chip> grains; };
static const Strip& strip() {
    static Strip s;
    if (s.m) return s;
    Mesh m;
    auto X = graded(-25.9f, 25.9f, -1.45f, 1.55f, g_draft ? .0085f : .0060f, 1.030f, .16f);
    auto Z = graded(-5.5f, 5.3f, -.50f, 1.10f, g_draft ? .0085f : .0060f, 1.032f, .16f);
    int nx = int(X.size()), nz = int(Z.size());
    m.pos.resize(size_t(nx) * nz); m.col = m.pos; m.rough.resize(m.pos.size());
#pragma omp parallel for schedule(dynamic, 8)
    for (int j = 0; j < nz; j++) for (int i = 0; i < nx; i++) {
        int k = j * nx + i;
        m.pos[k] = {X[i], mix(stripH(X[i], Z[j]), BOX_Y - .05f, sm(.10f, -.06f, stripIn(X[i], Z[j]))), Z[j]}; // feathers out into the board
    }
    for (int j = 0; j + 1 < nz; j++) for (int i = 0; i + 1 < nx; i++) {
        int a = j * nx + i, b = a + 1, c = a + nx, d = c + 1;
        if ((i + j) & 1) { m.tri.push_back({a, c, b}); m.tri.push_back({b, c, d}); }
        else { m.tri.push_back({a, c, d}); m.tri.push_back({a, d, b}); }
    }
    m.computeNormals();
#pragma omp parallel for
    for (int k = 0; k < nx * nz; k++) {
        V3 p = m.pos[k], q{p.x, 0, p.z};
        float v = .5f + .5f * noise(q * 3.1f, 31), w = .3f, w2 = .3f;
        float ga = grit(p.x + .012f * noise(q * 17.f, 27), p.z + .012f * noise(q * 17.f, 28), 8.5f, .62f, 23, &w), gb = grit(p.x + .012f * noise(q * 17.f, 27), p.z + .012f * noise(q * 17.f, 28), 21.f, .72f, 24, &w2);
        V3 c = mix(V3{.055f, .020f, .013f}, V3{.150f, .058f, .034f}, sat(v * .6f + .4f * w2));      // phosphorus red-brown binder
        if (ga > .3f && w > .70f) c = mix(c, V3{.30f, .235f, .175f}, .75f * sm(.3f, .55f, ga));       // bare filler grains rubbed clean
        if (gb > .3f && w2 > .80f) c = mix(c, V3{.36f, .30f, .23f}, .7f * sm(.3f, .55f, gb));
        c = c * mix(.30f, 1.20f, sm(-.036f, .016f, p.y));                                            // dirt in the lows
        w = mix(w, w2, .5f);
        m.col[k] = c;
        m.rough[k] = mix(.32f, .62f, w);
    }
    s.m = std::make_shared<const Mesh>(std::move(m));
    // embedded powdered glass, sticking out of the binder
    Rng g(5);
    for (int i = 0; i < 5200; i++) {
        bool near = i < 1500;
        float x = near ? g.r(-1.5f, 2.f) : g.g() * 7.f, z = near ? g.r(-.8f, 1.3f) : g.g() * 3.f;
        if (stripIn(x, z) < .25f) continue;
        float r = .0105f * std::exp(.55f * g.g()) + .005f;
        if (!near) r *= 1.6f;
        r = std::min(r, .055f);
        Chip q;
        q.r.A = g.dir(); q.r.X = unit(cross(q.r.A, g.dir())); q.r.Y = cross(q.r.A, q.r.X);
        q.p = {x, stripH(x, z) + r * g.r(-.25f, .35f), z};
        q.s = {r, r, r};
        q.shape = S_GLASS0 + (g.s >> 9) % 6;
        q.color = mix(V3{.86f, .93f, .90f}, V3{.95f, .86f, .72f}, g.u());
        q.rough = g.r(0, .30f);
        s.grains.push_back(q);
    }
    return s;
}

// ------------------------------------------------------------------------------------------- box
// A plain matchbox standing on its side, striker up: a printed sleeve wrapped from one sheet and a raw board drawer pushed
// a few millimetres out of its left end. Panels are swept sheets with real thickness, bow, soft folds and scuffed edges.
constexpr float BX = 27.f, BZ0 = -8.35f, BZ1 = 8.15f, BH = 36.f, BT = .42f;
static std::vector<float> ticks(float a, float b, float step, std::vector<float> marks) { // even spacing plus tight pairs, so printed edges stay crisp
    std::vector<float> v; int n = int((b - a) / step) + 1; for (int i = 0; i <= n; i++) v.push_back(a + (b - a) * i / n);
    for (float m : marks) for (float e : {-.05f, -.012f, .012f, .05f}) if (m + e > a && m + e < b) v.push_back(m + e);
    std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end(), [](float x, float y) { return y - x < .004f; }), v.end()); return v;
}
struct Loop { V3 p, n; float s, edge; };  // cross-section point (y, z plane), outward normal, distance along the sheet, distance to a fold
static std::vector<Loop> ring(float y0, float y1, float z0, float z1, float R, float step, const std::vector<float>& marks) { // from the top fold down the front
    std::vector<Loop> o; const V3 c[4] = {{0, y1 - R, z1 - R}, {0, y0 + R, z1 - R}, {0, y0 + R, z0 + R}, {0, y1 - R, z0 + R}}, n[4] = {{0, 0, 1}, {0, -1, 0}, {0, 0, -1}, {0, 1, 0}}; float at = 0;
    for (int k = 0; k < 4; k++) {
        V3 a = c[k] + n[k] * R, b = c[(k + 1) % 4] + n[k] * R; float L = len(b - a);
        for (float u : ticks(0, L, step, k == 0 ? marks : std::vector<float>{})) o.push_back({mix(a, b, u / L), n[k], at + u, std::min(u, L - u)});
        at += L; const int A = 7; for (int i = 1; i < A; i++) { float g = .5f * PI * i / A; V3 d = n[k] * std::cos(g) + n[(k + 1) % 4] * std::sin(g); o.push_back({c[(k + 1) % 4] + d * R, d, at + R * g, 0}); } at += R * .5f * PI;
    }
    return o;
}
struct BoxParts { MeshP sleeve, drawer; };
static const BoxParts& matchbox() {
    static BoxParts B; if (B.sleeve) return B;
    auto grid = [](Mesh& m, int nu, int nv, bool wrap, auto&& f) { // f(i, j) -> position, colour, roughness
        int b = int(m.pos.size()), N = nu * nv; m.pos.resize(b + N); m.col.resize(b + N); m.rough.resize(b + N);
        parallelFor(nv, [&](int j) { for (int i = 0; i < nu; i++) f(i, j, m.pos[b + j * nu + i], m.col[b + j * nu + i], m.rough[b + j * nu + i]); }, 4);
        for (int j = 0; j < (wrap ? nv : nv - 1); j++) for (int i = 0; i + 1 < nu; i++) { int a = b + j * nu + i, c = b + (j + 1) % nv * nu + i; m.tri.push_back({a, c, a + 1}); m.tri.push_back({a + 1, c, c + 1}); }
    };
    const V3 raw{.40f, .325f, .235f}, paper{.60f, .50f, .345f}, ink{.215f, .030f, .020f};
    auto fibre = [](V3 p) { return .55f * noise(p * 1.3f, 211) + .45f * noise({p.x * 7, p.y * 2.2f, p.z * 7}, 212); };
    { // sleeve
        Mesh m; const float R = .55f; std::vector<float> xs = ticks(-BX, BX, .30f, {-BX + 2.2f, -BX + 2.9f, -BX + 3.5f, -BX + 3.75f, BX - 2.2f, BX - 2.9f, BX - 3.5f, BX - 3.75f});
        const float H = BH - 2 * R; std::vector<Loop> out = ring(BOX_Y - BH, BOX_Y, BZ0, BZ1, R, .30f, {1.7f, 2.4f, 3.0f, 3.25f, H - 1.7f, H - 2.4f, H - 3.0f, H - 3.25f});
        auto bow = [&](float x, const Loop& l) { // sheet tension: panels are never flat, cut ends flare a little
            float k = sm(0, 6, l.edge), e = sm(5, 0, BX - std::fabs(x)); bool top = l.n.y > .5f;
            return (top ? 0.f : k * (.16f * std::cos(x * .055f) + .05f * noise({x * .12f, l.s * .12f, 0}, 213)) - .10f * e * k) + (top ? .3f : 1.f) * .012f * noise({x * .8f, l.s * .8f, 0}, 214);
        };
        for (int inner = 0; inner < 2; inner++) grid(m, int(xs.size()), int(out.size()), true, [&](int i, int j, V3& p, V3& c, float& ro) {
            const Loop& l = out[j]; float x = xs[inner ? int(xs.size()) - 1 - i : i]; float cut = .05f * noise({l.s * 2.1f, x > 0 ? 3.f : 7.f, 0}, 215); // torn, slightly uneven cut
            float X = x * (1 + cut / BX * sm(BX - 1, BX, std::fabs(x)));
            p = V3{X, l.p.y, l.p.z} + l.n * (bow(x, l) - (inner ? BT : 0.f));
            float f = fibre(p), rag = .05f * noise({x * 6, l.s * 6, 0}, 216) + .03f * noise({x * 19, l.s * 19, 0}, 217);
            if (inner) { c = raw * (.72f + .18f * f); ro = .8f; return; }
            c = paper * (1 + .10f * f);
            const float dx = BX - std::fabs(x), v = l.s, dv = std::min(v, H - v); // printed frame on the front panel: one band, one hairline
            if (l.n.z > .9f) {
                float d = std::min(dx - 2.2f, dv - 1.7f), band = sm(-.02f, .02f, d) * sm(.72f, .68f, d), hair = sm(1.28f, 1.32f, d) * sm(1.57f, 1.53f, d), field = sm(2.6f, 2.64f, d);
                float wornInk = sm(.62f, .30f, .5f + .5f * noise({x * 3.3f, l.s * 3.3f, 0}, 218) + .25f * noise({x * 14, l.s * 14, 0}, 219));
                c = mix(c, ink * (1 + .25f * f), std::max(std::max(band, hair), .0f * field) * (.72f + .28f * wornInk));
            }
            // folds and cut ends rub through to grey-brown board first; corners go darker with handling
            float scuff = sm(.55f, 0, std::min(l.edge, 9.f) + rag * 4 + .25f * noise({x * 1.1f, l.s * .3f, 0}, 220)) * (.35f + .65f * sm(-.2f, .5f, noise({x * .7f, l.n.y * 3, 1}, 221)));
            float end = sm(.45f, 0, dx + rag * 3), grime = sm(4, 0, dx) * .22f + .12f * sm(.1f, .6f, noise({x * .35f, l.s * .35f, 0}, 222));
            c = mix(mix(c, V3{.66f, .57f, .43f}, .75f * scuff), raw, .8f * end) * (1 - grime);
            if (l.n.y > .5f) c = c * mix(.62f, 1.f, sm(-.1f, 1.4f, -stripIn(x, l.p.z))); // striker dust smeared onto the border
            ro = mix(.46f, .72f, std::max(scuff, end));
        });
        // cut edges of the sheet
        for (int side = 0; side < 2; side++) { int nu = int(xs.size()), N = nu * int(out.size()); 
            grid(m, 4, int(out.size()), true, [&](int i, int j, V3& p, V3& c, float& ro) { int o = side ? nu - 1 : 0; V3 a = m.pos[j * nu + o], b = m.pos[N + j * nu + (nu - 1 - o)]; float u = (side ? i : 3 - i) / 3.f;
                p = mix(a, b, u); p.x += (side ? 1 : -1) * .05f * std::sin(PI * u); c = raw * (.9f + .25f * noise({out[j].s * 6, u * 5, 0}, 223)) * mix(1.f, .8f, float(u > .5f)); ro = .85f; }); }
        m.computeNormals(); B.sleeve = std::make_shared<const Mesh>(std::move(m));
    }
    { // drawer: end wall and rim of the tray, pushed out to the left; its open side faces the lens
        Mesh m; const float x0 = -BX - 4.6f, x1 = BX - 5.2f, y0 = BOX_Y - BH + BT + .28f, y1 = BOX_Y - BT - .28f, z0 = BZ0 + BT + .25f, z1 = BZ1 - BT - .30f, T = .50f;
        auto slab = [&](V3 lo, V3 hi, uint32_t seed) { // rounded board, thin axis picked automatically
            V3 d = hi - lo, c = (lo + hi) * .5f; int ax = d.x < d.y ? (d.x < d.z ? 0 : 2) : (d.y < d.z ? 1 : 2), u = (ax + 1) % 3, v = (ax + 2) % 3; float t = .5f * d[ax], r = t * .8f;
            for (int sgn = -1; sgn < 2; sgn += 2) { auto U = ticks(0, d[u], .32f, {.04f, d[u] - .04f, .14f, d[u] - .14f}), V = ticks(0, d[v], .32f, {.04f, d[v] - .04f, .14f, d[v] - .14f}); int nu = int(U.size());
                grid(m, nu, int(V.size()), false, [&](int i, int j, V3& p, V3& col, float& ro) { float a = U[sgn > 0 ? i : nu - 1 - i], b = V[j], e = std::min(std::min(a, d[u] - a), std::min(b, d[v] - b)), k = e < r ? std::sqrt(std::max(0.f, 1 - sq(1 - e / r))) : 1; // half-round edge, both faces meet at mid thickness
                    p = c; p[u] = lo[u] + a; p[v] = lo[v] + b; p[ax] = c[ax] + sgn * t * k; float w = .03f * noise(p * .35f, seed) + .006f * noise(p * 2.7f, seed + 1); p[ax] += w;
                    col = raw * (.95f + .16f * fibre(p)) * mix(.82f, 1.f, sm(0, .5f, e)); ro = .82f; }); }
        };
        slab({x0, y0, z0}, {x0 + T, y1, z1}, 231); slab({x0 + T * .6f, y1 - T, z0}, {x1, y1, z1 - .05f}, 233); slab({x0 + T * .6f, y0, z0}, {x1, y0 + T, z1 - .05f}, 235); slab({x0 + T * .6f, y0 + T * .6f, z0}, {x1, y1 - T * .6f, z0 + T}, 237);
        m.computeNormals(); B.drawer = std::make_shared<const Mesh>(std::move(m));
    }
    return B;
}

// ------------------------------------------------------------------------------------------ head
struct Hole { V3 p; float r, d; V3 ax; float el, fill; uint32_t id; };
struct Holes { // gas pinholes with a uniform hash grid
    static constexpr float CS = .13f;
    std::unordered_map<uint64_t, std::vector<Hole>> g;
    static uint64_t key(int x, int y, int z) { return uint64_t(x + 512) << 40 | uint64_t(y + 512) << 20 | uint64_t(z + 512); }
    void put(Hole h) { g[key(int(std::floor(h.p.x / CS)), int(std::floor(h.p.y / CS)), int(std::floor(h.p.z / CS)))].push_back(h); }
    template <class Fn> void near(V3 p, const Fn& f) const {
        int X = int(std::floor(p.x / CS)), Y = int(std::floor(p.y / CS)), Z = int(std::floor(p.z / CS));
        for (int i = -1; i < 2; i++) for (int j = -1; j < 2; j++) for (int k = -1; k < 2; k++) { auto it = g.find(key(X + i, Y + j, Z + k)); if (it != g.end()) for (auto& h : it->second) f(h); }
    }
};
constexpr int EM_R = 3, EM_S = 5; // spacing of the gas sources on the head mesh
struct Head {
    int rings, segs;
    std::vector<V3> P, N;                      // undisplaced
    std::vector<float> relief, ash, tone, arr; // static relief, foam height, colour variation, front arrival distance
    std::vector<Tri> I;
    std::vector<Chip> crystals; std::vector<int> crystalAt;
    struct Bead { int v; float r, h; };
    std::vector<Bead> beads;
    std::vector<int> emitters;
    struct Crumb { float a, out, up, r, when; Rot q; int shape; float tint; };
    std::vector<Crumb> rimCrumbs;
    int at(int r, int s) const { return r * segs + (s % segs + segs) % segs; }
};
static const Head& head() {
    static Head h;
    if (!h.P.empty()) return h;
    Pose ps = poseAt(2.f);
    V3 C{0, 0, S1}, down = unit(supportLocal(ps.r.in({0, -1, 0})) - C);
    V3 toCam = ps.r.in({0, 0, 1});
    V3 u = unit(toCam - down * dot(toCam, down)), v = cross(down, u); // azimuth 0 faces the lens
    h.segs = g_draft ? 700 : 1000;
    std::vector<float> rad; // arc distance / RM
    float x = 0, d = .014f;
    while (x < .24f) { rad.push_back(x); x += d; }
    d = .0046f;
    while (x < 1.05f) { rad.push_back(x); x += d; }
    float fineEnd = x;
    std::vector<float> tail; // normalised remainder
    { float y = 0, e = .0046f; while (y < 4.6f) { tail.push_back(y); e = std::min(g_draft ? .026f : .0145f, e * 1.03f); y += e; } for (auto& q : tail) q /= tail.back(); }
    h.rings = int(rad.size() + tail.size());
    h.P.resize(size_t(h.rings) * h.segs);
    h.N = h.P; h.relief.resize(h.P.size()); h.ash = h.tone = h.arr = h.relief;
    auto dirAt = [&](float al, float be) { return unit(down * std::cos(al) + (u * std::cos(be) + v * std::sin(be)) * std::sin(al)); };
    auto hit = [&](V3 dr) { float a = .6f, b = 5.6f; for (int i = 0; i < 26; i++) { float m = .5f * (a + b); (headF(C + dr * m) < 0 ? a : b) = m; } return .5f * (a + b); };
#pragma omp parallel for schedule(dynamic, 4)
    for (int s = 0; s < h.segs; s++) {
        float q = float(s) / h.segs * 2 - 1;                              // -1..1, dense near 0 (lens side)
        float be = PI * (q * .62f + .38f * q * q * q);
        float a = .3f, b = PI - .02f; // last polar angle still on the paste
        for (float al = .3f; al < PI; al += .01f) { V3 dr = dirAt(al, be); if (C.z + dr.z * hit(dr) > HEAD_END - .15f) { b = al; break; } a = al; }
        for (int r = 0; r < h.rings; r++) {
            float al = r < int(rad.size()) ? rad[r] / RM : mix(fineEnd / RM, b, tail[r - rad.size()]);
            V3 dr = dirAt(al, be);
            h.P[r * h.segs + s] = C + dr * hit(dr);
        }
        (void)a;
    }
    Holes holes;
    {
        Rng g(29);
        auto scatter = [&](int count, float r0, float r1, float pw, float depth, bool lens) { // rejection keeps the areal density even
            for (int i = 0; i < count;) {
                V3 l{g.r(-1.7f, 1.7f), g.r(-1.7f, 1.7f), g.r(0, 5)};
                float f = headF(l); if (std::fabs(f) > .05f) continue;
                if (lens && length(l - (C + down * 1.6f)) > 1.35f) continue;
                V3 o = l.z < S1 ? unit(l - C) : unit({l.x, l.y, 0});
                for (int k = 0; k < 4; k++) l = l - o * headF(l);
                float R = mix(r0, r1, std::pow(g.u(), pw));
                float clus = noise(l * 1.6f, 80); if (clus < -.12f && g.u() < .75f) { i++; continue; } // pores gather in patches
                V3 tg = unit(cross(o, g.dir())); float fl = g.u() < .52f ? g.r(.45f, .95f) : g.r(0, .35f);
                holes.put({l, R, R * depth * g.r(.5f, 1.25f), tg, 1 + .9f * sq(g.u()), fl, g.s}); i++;
            }
        };
        scatter(300, .014f, .068f, 2.3f, 1.1f, false);
        scatter(2300, .006f, .021f, 2.0f, 1.1f, false);
        scatter(3000, .0035f, .010f, 1.6f, 1.1f, true);
    }
#pragma omp parallel for schedule(dynamic, 2048)
    for (int k = 0; k < int(h.P.size()); k++) {
        V3 p = h.P[k];
        const float e = .004f;
        V3 n = unit({headF(p + V3{e, 0, 0}) - headF(p - V3{e, 0, 0}), headF(p + V3{0, e, 0}) - headF(p - V3{0, e, 0}), headF(p + V3{0, 0, e}) - headF(p - V3{0, 0, e})});
        h.N[k] = n;
        // cured paste: slumped lumps, gas pinholes of several sizes, grain just under the skin
        float r = .040f * noise(p * .9f, 71) + .017f * noise(p * 2.7f, 72) + .0065f * noise(p * 8.5f, 73);
        float swarm = sm(-.15f, .45f, noise(p * 2.2f, 65));                                           // where the filler sits near the skin
        Cell bl = worley(p * 5.2f, 66); if (uf(hsh(bl.id + 1)) < .20f) r += .016f * sm(.42f, .08f, bl.f1); // blisters
        float ck = std::fabs(noise(p * 3.4f + V3{0, 0, .5f * noise(p * 9.f, 68)}, 67)), hair = sm(.022f, .0f, ck) * sm(.1f, .4f, noise(p * 1.3f, 69));
        r -= .0055f * hair;
        V3 w = p + V3{noise(p * 26.f, 74), noise(p * 26.f, 75), noise(p * 26.f, 76)} * .009f + V3{noise(p * 90.f, 77), noise(p * 90.f, 78), noise(p * 90.f, 79)} * .0022f;
        float pit = 0;
        holes.near(p, [&](const Hole& c) {
            V3 d = w - c.p; d = d - n * dot(d, n);
            float al = dot(d, c.ax); d = d - c.ax * (al * (1 - 1 / c.el));  // stretched by the slump of the wet paste
            float z = len(d) / c.r; if (z > 2.1f) return;
            V3 u = d * (1 / (c.r + 1e-9f));
            z *= 1 + .34f * noise(u * 1.1f + V3{float(c.id % 97), float(c.id % 89), 0}, 180) + .16f * noise(u * 2.6f + V3{0, float(c.id % 83), 5}, 181);
            float soft = .30f + .35f * c.fill;
            float bowl = sm(1.06f, 1.06f - soft - .22f, z), lip = std::exp(-sq((z - 1.18f) / .26f)) * (.06f + .10f * uf(hsh(c.id + 4)));
            float floor = 1 - c.fill * (.55f + .35f * noise(u * 1.8f, c.id % 1000));
            r += (lip * (1 - pit) - bowl * floor) * c.d;
            bowl *= 1 - .85f * c.fill;                                            // shallow dimples keep the paste colour
            pit = std::max(pit, bowl);
        });
        Cell gr = worley(p * 34.f, 84); // buried grains, 30 um
        r += .0075f * swarm * sq(uf(hsh(gr.id + 2))) * sm(.65f, .1f, gr.f1) * (1 - pit);
        Cell g2 = worley(p * 15.f, 90); r += .0085f * swarm * sq(uf(hsh(g2.id + 2))) * sm(.55f, .1f, g2.f1) * (1 - pit); // coarse 70 um grains
        r += .0026f * fb(p * 70.f, 3, 85);
        h.relief[k] = r;
        h.tone[k] = sat(.66f + .16f * noise(p * 2.3f, 86) + .22f * noise(p * 13.f, 88) + .30f * noise(p * 37.f, 87)) * (1 - .80f * pit) * (1 - .35f * hair) + .16f * swarm * (uf(hsh(g2.id + 7)) - .4f) * sm(.6f, .3f, g2.f1);
        // reaction foam: big swollen nodules, open cells, crumbs
        V3 q = p + V3{noise(p * 4.f, 91), noise(p * 4.f, 92), noise(p * 4.f, 93)} * .09f;
        Cell A = worley(q * 2.5f, 94), B = worley(q * 7.5f, 95), D = worley(q * 21.f, 96);
        float big = sm(.72f, .10f, A.f1) * uf(hsh(A.id + 1)), midf = sm(.66f, .08f, B.f1) * uf(hsh(B.id + 1));
        float f = .19f * big + .075f * midf + .022f * sm(.62f, .1f, D.f1) + .010f * fb(p * 48.f, 3, 97);
        float hole = sm(.02f, .24f, noise(q * 5.5f, 98) + .20f);
        h.ash[k] = std::max(-.012f, f * hole + .012f * (hole - .6f));
    }
    for (int r = 0; r + 1 < h.rings; r++) for (int s = 0; s < h.segs; s++) {
        int a = h.at(r, s), b = h.at(r, s + 1), c = h.at(r + 1, s), e = h.at(r + 1, s + 1);
        h.I.push_back({a, c, b}); h.I.push_back({b, c, e});
    }
    { // orientation check on one triangle
        Tri k = h.I[h.rings / 2 * h.segs * 2];
        if (dot(cross(h.P[k.b] - h.P[k.a], h.P[k.c] - h.P[k.a]), h.N[k.a]) < 0) for (auto& f : h.I) std::swap(f.b, f.c);
    }
    // Burn front: Dijkstra over the surface graph. Oxidiser-rich pockets burn fast, binder-rich ones slow.
    std::fill(h.arr.begin(), h.arr.end(), 1e9f);
    std::vector<float> slow(h.P.size());
#pragma omp parallel for
    for (int k = 0; k < int(h.P.size()); k++) {
        V3 p = h.P[k];
        slow[k] = std::exp(.55f * noise(p * 2.1f, 101) + .60f * noise(p * 8.f, 102) + .35f * noise(p * 24.f, 103));
    }
    typedef std::pair<float, int> Q;
    std::priority_queue<Q, std::vector<Q>, std::greater<Q>> pq;
    // hot spots sit on the rim of the worn facet, mostly at the trailing, lens-facing side
    Rng g(17);
    int ringRim = 0;
    while (rad[ringRim] < .43f) ringRim++;
    float seeds[7][2] = {{0.02f, 0}, {-.10f, .05f}, {.13f, .10f}, {-.22f, .19f}, {.27f, .26f}, {-.36f, .34f}, {.45f, .45f}};
    for (auto& sd : seeds) {
        int k = h.at(ringRim + int(g.r(-9, 9)), int((sd[0] * .8f + 1) * .5f * h.segs));
        h.arr[k] = sd[1]; pq.push({sd[1], k});
    }
    while (!pq.empty()) {
        Q q = pq.top(); pq.pop();
        if (q.first > h.arr[q.second]) continue;
        int r = q.second / h.segs, s = q.second % h.segs;
        for (int i = -1; i < 2; i++) for (int j = -1; j < 2; j++) {
            if ((!i && !j) || r + i < 0 || r + i >= h.rings) continue;
            int m = h.at(r + i, s + j);
            float c = q.first + len(h.P[m] - h.P[q.second]) * .5f * (slow[m] + slow[q.second]);
            if (c < h.arr[m]) { h.arr[m] = c; pq.push({c, m}); }
        }
    }
    // potassium chlorate crystals breaking the skin
    for (int i = 0; i < 620; i++) {
        bool near = i < 330;
        int r = near ? int(g.r(float(ringRim - 14), float(rad.size()))) : int(g.r(float(rad.size()), h.rings - 30.f)), s = int((g.r(-1, 1) * (near ? .62f : .8f) + 1) * .5f * h.segs);
        int k = h.at(r, s);
        float sz = near ? .0085f * std::exp(.55f * g.g()) + .004f : .009f * std::exp(.5f * g.g()) + .005f;
        sz = std::min(sz, .042f);
        Chip c;
        V3 n = h.N[k];
        c.r.A = unit(n + g.dir() * .9f); c.r.X = unit(cross(c.r.A, g.dir())); c.r.Y = cross(c.r.A, c.r.X);
        c.p = h.P[k] + n * (h.relief[k] + sz * g.r(-.35f, .2f));
        c.s = {sz, sz, sz};
        c.shape = S_KCL0 + (g.s >> 9) % 6;
        c.color = mix(V3{.96f, .95f, .93f}, V3{.95f, .72f, .62f}, g.u() * .8f); // tinted by surrounding paste
        c.rough = g.r(.05f, .35f);
        h.crystals.push_back(c); h.crystalAt.push_back(k);
    }
    // molten KCl beads that sweat out along the front
    for (int i = 0; i < 2600; i++) {
        bool near = i < 1500;
        int r = near ? int(g.r(float(ringRim - 4), float(rad.size()))) : int(g.r(float(rad.size()), h.rings - 30.f)), s = int((g.r(-1, 1) * (near ? .6f : .85f) + 1) * .5f * h.segs);
        float R = near ? .0065f * std::exp(.6f * g.g()) : .016f * std::exp(.55f * g.g());
        h.beads.push_back({h.at(r, s), std::min(R, .07f), g.u()});
    }
    // crushed cream-coloured product that packs around the planed facet and travels with the head
    for (int i = 0; i < 3600; i++) {
        Head::Crumb c;
        c.a = g.u() < .8f ? g.r(-1.7f, 1.7f) : g.r(-PI, PI);
        float bunch = sat(.5f + .9f * noise({c.a * 2.4f, 4, 0}, 133) + .5f * noise({c.a * 7.f, 9, 0}, 134));
        if (g.u() > .15f + bunch) continue;
        c.r = std::min(.036f, .0026f / std::pow(1 - .985f * g.u(), .58f) * (.75f + .6f * bunch));
        c.out = g.g() * .022f + .018f + c.r * .5f; c.up = std::fabs(g.g()) * .020f * (.4f + bunch); c.when = mix(1.25f, 3.1f, std::pow(g.u(), 1.3f));
        c.q.A = g.dir(); c.q.X = unit(cross(c.q.A, g.dir())); c.q.Y = cross(c.q.A, c.q.X);
        c.shape = S_CLUMP0 + (g.s >> 9) % 8; c.tint = g.u();
        h.rimCrumbs.push_back(c);
    }
    for (int r = 6; r < h.rings; r += EM_R) for (int s = 0; s < h.segs; s += EM_S) h.emitters.push_back(h.at(r, s));
    return h;
}
// Front position (in slowness-weighted mm) against screen time, and its inverse.
static const std::vector<Key>& frontKeys() {
    static std::vector<Key> k{{T_IGN, 0}, {3.3f, .10f}, {3.6f, .34f}, {4.0f, .72f}, {4.5f, 1.35f}, {5.1f, 2.7f}, {5.8f, 5.3f}, {6.5f, 8.5f}, {8, 12}};
    return k;
}
static float ageAt(float arr, float t) { // seconds since the front passed, negative before
    static std::vector<float> inv;
    const int N = 1200; const float amax = 12;
    if (inv.empty()) {
        std::vector<float> v(N + 1);
        float q = T_IGN;
        for (int i = 0; i <= N; i++) { float a = amax * i / N; while (q < 8 && curve(frontKeys(), q) < a) q += .0005f; v[i] = q; }
        inv = v;
    }
    if (arr >= amax) return -9;
    float f = std::max(0.f, arr) / amax * N; int i = std::min(N - 1, int(f));
    return t - mix(inv[i], inv[i + 1], f - i);
}
struct Heat { float c, T, soot; }; // conversion, surface temperature, blackening
static Heat burnAt(float arr, float t, float jitter) {
    float a = ageAt(arr, t);
    Heat b;
    b.c = sm(-.02f, .34f, a);
    float peak = 1780 + 260 * jitter;
    if (a < 0) b.T = 300 + 800 * std::exp(a / .055f);
    else {
        float up = sm(0, .035f, a);
        float cool = 520 + (peak - 520) * std::exp(-a / (.17f + .22f * jitter));
        float ember = 880 + 230 * jitter + 90 * std::sin(t * 7 + jitter * 40);
        b.T = mix(1100, std::max(cool, ember * (1 - .25f * sm(.8f, 3.f, a))), up);
    }
    b.soot = sm(.55f, 1.7f, a + .35f * (jitter - .5f));
    return b;
}

// ------------------------------------------------------------------------------------------ wood
typedef Mesh Wood;
static float woodChar(float s, float phi, float t) { // 0 fresh, 1 fully charred
    float edge = 4.7f + curve({{5.3f, -1.2f}, {6.2f, .9f}, {7.f, 2.9f}, {8, 4.9f}}, t) + .55f * noise({3 * std::cos(phi), 3 * std::sin(phi), s * .25f}, 121);
    return sm(edge + .15f, edge - .7f, s);
}
static const Wood& wood() {
    static Wood w;
    if (!w.pos.empty()) return w;
    auto S = graded(4.05f, STICK, 4.1f, 10.4f, .022f, 1.025f, .5f);
    int ns = int(S.size()), np = 208;
    w.pos.resize(size_t(ns) * np); w.col = w.tex = w.pos;
#pragma omp parallel for
    for (int j = 0; j < ns; j++) for (int i = 0; i < np; i++) {
        float a = 2 * PI * i / np, ca = std::cos(a), sa = std::sin(a);
        float n = 9, q = std::pow(std::pow(std::fabs(ca), n) + std::pow(std::fabs(sa), n), -1 / n);
        V3 b{ca * q, sa * q, S[j]};
        // rotary-cut aspen: long fibre grooves, torn tracheids, vessel pits
        V3 f{b.x * 9, b.y * 9, S[j] * .30f};
        float g = .020f * noise(f, 111) + .013f * noise(f * 2.3f, 112) + .008f * noise({f.x * 5, f.y * 5, f.z * 4}, 113) + .012f * noise({b.x, b.y, S[j] * .35f}, 114);
        Cell v = worley({b.x * 8, b.y * 8, S[j] * 1.1f}, 115);
        if (uf(hsh(v.id + 1)) < .33f) g -= .035f * sm(.30f, .08f, v.f1);
        int k = j * np + i;
        w.pos[k] = {b.x * (1 + g), b.y * (1 + g), S[j]};
        float tone = sat(.55f + .5f * noise({f.x * 1.4f, f.y * 1.4f, f.z}, 116) + .25f * noise({f.x * 6, f.y * 6, f.z * 3}, 117) + 9 * g);
        w.col[k] = mix(mix(V3{.17f, .075f, .026f}, V3{.45f, .25f, .105f}, sm(0, .45f, tone)), V3{.70f, .49f, .27f}, sm(.35f, .95f, tone));
    }
    for (int j = 0; j + 1 < ns; j++) for (int i = 0; i < np; i++) {
        int a = j * np + i, b = j * np + (i + 1) % np, c = a + np, d = b + np;
        w.tri.push_back({a, b, c}); w.tri.push_back({b, d, c});
    }
    w.tex = w.pos;
    return w;
}

// ---------------------------------------------------------------------------------------- debris
struct Grain { V3 p, v; Rot r; float rad, birth, heat, life; int kind, shape; bool rest; };
struct Debris {
    static constexpr float DT = 1.f / 240;
    int step = 0; std::vector<Grain> g; Rng rng{901}; float owe = 0, oweHot = 0;
    void reset() { step = 0; g.clear(); rng = Rng(901); owe = oweHot = 0; }
    void spawn(float t, const Pose& ps, V3 vm, bool hot) {
        Grain q;
        float R = std::sqrt(2 * 1.62f * ps.wear);
        float a = rng.u() < .72f ? rng.g() * .95f + .75f : rng.r(-PI, PI); // mostly lens side, leaning into the travel direction
        V3 o{std::cos(PI / 2 - a), 0, std::sin(PI / 2 - a)};
        float rr = R * rng.r(.90f, 1.10f);
        q.p = {ps.contact.x + o.x * rr, 0, o.z * rr};
        float kd = rng.u(); q.kind = hot ? 3 : kd < .42f ? 0 : kd < .47f ? 1 : kd < .74f ? 2 : 4; // paste, chlorate, strip grit, spark, cream product
        q.rad = hot ? .0011f * std::exp(.35f * rng.g()) : .0019f / std::pow(1 - .985f * rng.u(), .62f); // fragmentation power law: mostly dust
        q.rad = std::min(q.rad, .034f);
        q.p.y = stripH(q.p.x, q.p.z, false) + q.rad * rng.r(.8f, 2.4f);
        float e = hot ? rng.r(1.6f, 5.5f) : (rng.u() < .07f ? rng.r(.8f, 2.2f) : rng.r(.05f, .45f));
        q.v = vm * rng.r(.2f, .9f) + o * e + V3{0, e * rng.r(.25f, hot ? 1.3f : .8f), 0} + rng.dir() * (.25f * e);
        q.r.A = rng.dir(); q.r.X = unit(cross(q.r.A, rng.dir())); q.r.Y = cross(q.r.A, q.r.X);
        q.shape = (q.kind == 1 ? S_KCL0 : q.kind == 2 ? S_GLASS0 : S_CLUMP0) + int(rng.u() * 5.999f);
        if (hot) q.shape = S_SPARK;
        q.birth = t; q.heat = hot ? rng.r(1750, 2350) : 300; q.life = hot ? .09f - .11f * std::log(1 - .97f * rng.u()) : 99; q.rest = false;
        g.push_back(q);
    }
    void advance(float t) {
        int want = int(t / DT + .5f);
        if (want < step) reset();
        while (step < want) tick();
    }
    void tick() {
        float t = step * DT; step++;
        Pose ps = poseAt(t), p2 = poseAt(t + DT);
        V3 vm = (p2.contact - ps.contact) * (1 / DT);
        if (t > T_TOUCH && t < T_LIFT) {
            owe += (420 * std::min(1.8f, std::fabs(dragX(t + .01f) - dragX(t)) * 100) + 420 * sm(1.9f, 2.4f, t)) * DT;
            while (owe > 1) { owe -= 1; if (g.size() < 3000) spawn(t, ps, vm, false); }
        }
        if (t > 2.55f && t < 5.0f) {
            oweHot += (10 * sm(2.55f, 3.f, t) + 55 * sm(3.05f, 4.3f, t) * (1 - sm(4.6f, 5.f, t))) * (.4f + 1.2f * sat(.5f + noise({t * 5, 0, 0}, 44))) * DT;
            while (oweHot > 1) { oweHot -= 1; spawn(t, ps, vm, true); }
        }
        for (size_t i = 0; i < g.size();) { if (g[i].kind == 3 && t - g[i].birth > g[i].life) { g[i] = g.back(); g.pop_back(); } else i++; }
        // linked cells in the strip plane; grains far from the rubbing zone go to sleep
        const float cs = .085f; const int GX = 240, GZ = 96;
        static std::vector<int> cell(GX * GZ), next; std::fill(cell.begin(), cell.end(), -1); next.assign(g.size(), -1);
        auto cx = [&](float x) { return std::clamp(int((x + 6) / cs), 0, GX - 1); };
        auto cz = [&](float z) { return std::clamp(int((z + 4) / cs), 0, GZ - 1); };
        for (int i = 0; i < int(g.size()); i++) if (g[i].kind != 3) { int c = cx(g[i].p.x) + GX * cz(g[i].p.z); next[i] = cell[c]; cell[c] = i; }
        for (int i = 0; i < int(g.size()); i++) {
            Grain& a = g[i];
            if (a.rest && std::fabs(a.p.x - ps.contact.x) > .75f) { a.v = V3(0.f); continue; }
            float tau = a.kind == 3 ? .30f : .10f + a.rad * 9; // Stokes-like: fines stop almost at once
            a.v = a.v * std::exp(-DT / tau);
            a.v.y -= 3.2f * DT;
            V3 old = a.p; a.p += a.v * DT;
            if (a.kind != 3) { // grain-grain contacts with a little cohesion
                int X = cx(a.p.x), Z = cz(a.p.z);
                for (int x = std::max(0, X - 1); x < std::min(GX, X + 2); x++) for (int z = std::max(0, Z - 1); z < std::min(GZ, Z + 2); z++) {
                    for (int j = cell[x + GX * z]; j >= 0; j = next[j]) if (j != i) {
                        Grain& b = g[j];
                        V3 d = a.p - b.p; float l = len(d), R = (a.rad + b.rad) * .86f;
                        if (l > R * 1.12f || l < 1e-6f) continue;
                        V3 n = d * (1 / l);
                        float wa = b.rad * b.rad * b.rad / (a.rad * a.rad * a.rad + b.rad * b.rad * b.rad);
                        if (l < R) { a.p += n * ((R - l) * wa * .7f); b.p += n * (-(R - l) * (1 - wa) * .7f); }
                        V3 rel = b.v - a.v; a.v += rel * (.18f * wa); // cohesive drag
                    }
                }
            }
            bool on = false; a.rest = false;
            float fl = stripH(a.p.x, a.p.z, false) + a.rad * .62f;
            if (a.p.y < fl) { a.p.y = fl; on = true; }
            V3 l = ps.in(a.p); // moving head
            float f = headF(l) - a.rad * .6f;
            if (l.z < 4.5f && f < 0) {
                const float e = .004f; float f0 = headF(l);
                V3 n = ps.r.out(unit({headF(l + V3{e, 0, 0}) - f0, headF(l + V3{0, e, 0}) - f0, headF(l + V3{0, 0, e}) - f0}));
                if (on) n = unit(V3{n.x, 0, n.z} + V3{0, .02f, 0}); // squeezed in the wedge: only way is out
                a.p += n * std::min(-f, .02f);
                a.p += vm * (.55f * DT); // paste drags its own crumbs
                a.p.y = std::max(a.p.y, fl);
            }
            a.v = (a.p - old) * (1 / DT);
            float sp = len(a.v);
            if (sp > 7) a.v = a.v * (7 / sp);
            if (on) { // Coulomb friction with the strip
                V3 vt{a.v.x, 0, a.v.z}; float s = len(vt), dv = 9.f * DT;
                a.v = s < dv ? V3{} : vt * (1 - dv / s); a.rest = s < .05f;
            }
            V3 w = cross({0, 1, 0}, a.v) * ((on ? 1.f : .35f) / a.rad); // roll
            float an = len(w) * DT;
            if (an > 1e-4f) {
                an = std::min(an, .5f); V3 k = unit(w); float c = std::cos(an), s = std::sin(an);
                auto R = [&](V3 q) { return q * c + cross(k, q) * s + k * (dot(k, q) * (1 - c)); };
                a.r.X = unit(R(a.r.X)); a.r.Y = unit(R(a.r.Y)); a.r.A = cross(a.r.X, a.r.Y);
            }
        }
    }
};

// ----------------------------------------------------------------------------------------- flame
// Incompressible (constant density, Boussinesq buoyancy; no heat-release expansion) buoyant diffusion flame. Z = mixture fraction (1 = pyrolysis gas), B = burn progress, S = soot,
// K = smoke. Temperature follows a Burke-Schumann style T(Z) scaled by B. The grid follows the head and
// grows from 2.6 mm to 40 mm as the fire does; semi-Lagrangian lookups are done in world space, so
// moving and rescaling the box needs no extra treatment.
static float slowmo(float t) { return curve({{T_IGN, 44}, {3.9f, 30}, {4.5f, 15}, {5.1f, 8.5f}, {6.2f, 7}, {8, 6.5f}}, t); } // camera speed ramp
static float boxH(float t) { return std::exp(curve({{T_IGN, std::log(2.6f)}, {3.7f, std::log(3.4f)}, {4.5f, std::log(7.5f)}, {5.3f, std::log(21.f)}, {6.3f, std::log(36.f)}, {8, std::log(40.f)}}, t)); }
struct HostDev {
    std::vector<std::unique_ptr<char[]>> mem;
    static const char* label() { return "CPU"; }
    template <class T> T* alloc(size_t n) { mem.emplace_back(new char[n * sizeof(T)]()); return (T*)mem.back().get(); }
    void release() { mem.clear(); }
    template <class T> void toDev(T* d, const T* s, size_t n) { std::copy(s, s + n, d); }
    template <class T> void toHost(T* d, const T* s, size_t n) { std::copy(s, s + n, d); }
    template <class F> void run(size_t n, const F& f) { const size_t B = 16384; parallelFor(int((n + B - 1) / B), [&](int b) { for (size_t c = b * B, e = std::min(n, c + B); c < e; c++) f(c); }, 1); }
    template <class F> void scatter(size_t n, const F& f) { for (size_t c = 0; c < n; c++) f(c); }
    static void add(float* p, float v) { *p += v; }
    static void raise(float* p, float v) { *p = std::max(*p, v); }
};
__attribute__((weak)) FlameSolver* makeGpuFlame(int nx, int ny, int nz);
struct Flame {
    static constexpr float DT = 1.f / 120;
    int nx = 0, ny = 0, step = -1, quality = -1;
    std::unique_ptr<FlameSolver> sol; FlameOut o;
    void place(float t, V3& lo, float& h) const {
        Pose ps = poseAt(t);
        float L = boxH(t); h = L / ny;
        V3 c = mix(ps.contact + V3{0, .1f, .2f}, ps.out({0, 0, 2.2f}), sm(3.9f, 5.f, t));
        lo = {c.x - .5f * nx * h, c.y - .24f * L, c.z - .5f * nx * h};
        lo.y = -h * std::round(-lo.y / h); // keep the strip surface (y = 0) on a cell face, so the floor never jumps by a cell as the box moves
    }
    void reset(int q) {
        static const int cpu[3][2] = {{44, 80}, {72, 132}, {104, 190}}, gpu[3][2] = {{72, 132}, {104, 190}, {144, 264}};
        bool g = makeGpuFlame && !std::getenv("MATCH_CPU"); sol.reset();
        if (g) { nx = gpu[q][0]; ny = gpu[q][1]; sol.reset(makeGpuFlame(nx, ny, nx)); }
        if (!sol) { nx = cpu[q][0]; ny = cpu[q][1]; sol = std::make_unique<flame::Solver<HostDev>>(nx, ny, nx); }
        step = int(T_IGN / DT) - 2; quality = q;
    }
    void tick() {
        step++;
        FlameStep s; float t = step * DT; s.t = t; s.dt = DT; s.slow = slowmo(t); s.now = poseAt(t); s.next = poseAt(t + DT); s.sweeps = 40; place(t, s.lo, s.h);
        // The first fire is a set of sub-millimetre jets: chlorate paste vents several times faster than wood gas, and
        // the sheet between jet and air is thinner than a cell, so the resolved mixing is kept low until the head flares.
        const float jet = 1 - sm(4.3f, 5.3f, t); s.D = mix(23.f, 3.f, jet); s.soot = mix(130.f, 260.f, jet); s.burn = 1100;
        s.stir = .30f * 9800 / (s.slow * s.slow);
        s.gust = 1.05f * sm(5.5f, 5.9f, t); s.base = s.now.out({0, 0, S1}).y;
        static std::vector<FlameSrc> src; src.clear();
        // gas leaves through a layer of fixed physical depth, so the flame has the same size on every grid
        const Pose& ps = s.now; const float h = s.h, layer = std::max(h, boxH(t) / 132);
        const float inj = std::min(mix(curve({{5.4f, 300}, {6.3f, 62}, {7.2f, 50}, {8, 42}}, t), 1000.f, jet) / s.slow, 80.f * boxH(t) / 132 * mix(1.f, .55f, sm(4.6f, 5.2f, t))); // mm/s
        const Head& H = head();
        for (int e : H.emitters) {
            float age = ageAt(H.arr[e], t);
            if (age < -.05f) continue;
            float fire = sm(-.02f, .05f, age), m = fire * (.75f * std::exp(-age / .40f) + .42f - .25f * sm(.7f, 2.2f, age));
            int r = e / H.segs, k = e % H.segs;
            float dA = r + EM_R < H.rings ? len(H.P[H.at(r + EM_R, k)] - H.P[e]) * len(H.P[H.at(r, k + EM_S)] - H.P[e]) : 0;
            { // patchy pyrolysis: pockets vent, choke and vent again
                V3 c = H.P[e]; float puff = noise(c * 1.1f + V3{0, 0, t * 1.7f}, 173) + .8f * noise(c * 4.f + V3{0, 0, t * 2.2f}, 171) + .5f * noise(c * 13.f + V3{t * 3.1f, 0, 0}, 172);
                m *= sm(-.45f, .55f, puff) * 1.7f;
            }
            V3 n = ps.r.out(H.N[e]), q = ps.out(H.P[e] + H.N[e] * std::max(0.f, H.ash[e] * .7f));
            { uint32_t a = h3(e, step, 0, 77); q += V3{uf(a) - .5f, uf(hsh(a + 1)) - .5f, uf(hsh(a + 2)) - .5f} * (1.6f * layer); }
            float T = burnAt(H.arr[e], t, H.tone[e]).T, smk = .7f * sm(0, .12f, age) * std::exp(-age / .5f) + .06f;
            if (t > 6.1f) { // a spent head smoulders: thin smoke from a few drifting vents. Smoke is carried by the gas and does not act on it
                const V3 c = H.P[e]; smk += 2.4f * sm(6.1f, 7.f, t) * sm(1.f, 2.f, age) * sm(.16f, .58f, noise(c * .9f + V3{0, 0, t * .35f}, 176) + .4f * noise(c * 3.2f + V3{t * .8f, 0, 0}, 177));
            }
            for (int d = 0; d < 3; d++) src.push_back({q + n * (d == 1 ? .4f * layer : h * (d - .6f)), d == 1 ? m * inj * dA : 0, sat(m * 1.3f), d ? T : T * .8f, smk});
        }
        if (t > 5.3f) { // pyrolysing wood behind the head
            const Wood& W = wood();
            for (size_t i = 0; i < W.pos.size(); i += 5) {
                V3 q = W.pos[i];
                if (q.z > 10.5f || q.z < 4.4f) continue;
                float c = woodChar(q.z, std::atan2(q.y, q.x), t), m = .34f * sm(.02f, .4f, c);
                // resin pockets: the grain vents from a few places, more from one flank, so a second tongue climbs beside the main one
                float pk = noise(q * .62f + V3{0, 0, t * .55f}, 174) + .6f * noise(q * 1.9f + V3{0, 0, t * 1.3f}, 175);
                m *= mix(1.f, 4 * sm(-.10f, .55f, pk) * (1 + .7f * q.x / std::max(.2f, std::sqrt(q.x * q.x + q.y * q.y))), sm(5.6f, 6.4f, t));
                if (m < .02f) continue;
                V3 n = unit({q.x, q.y, 0});
                for (int d = 0; d < 2; d++) src.push_back({ps.out(q + n * (h * (d + .3f))), d ? 0 : m * inj * .012f, m, 900, .02f});
            }
        }
        sol->step(s, src);
    }
    const FlameOut& advance(float t, int q) {
        int want = int(t / DT + .5f); bool fresh = false;
        if (step < 0 || want < step || q != quality) { reset(q); fresh = true; }
        bool moved = step < want; while (step < want) tick();
        if (moved || fresh) sol->read(o);
        return o;
    }
};

// ----------------------------------------------------------------------------------------- build
static const float FIRE_KEY = 1.7f; // light thrown on surfaces over the visible flame; 1 = exact, above 1 stands in for the highlight range the tone curve removes
static const float E_FIRE = 3.2f; // radiance of an opaque 1800 K flame

static void camera(Scene& s, float t, const Pose& ps) {
    float W = std::exp(curve({{0, std::log(80.f)}, {.95f, std::log(72.f)}, {2.35f, std::log(1.62f)}, {3.5f, std::log(1.45f)}, {4.4f, std::log(2.9f)}, {5.25f, std::log(17.f)}, {5.75f, std::log(38.f)}, {6.4f, std::log(49.f)}, {8, std::log(53.f)}}, t));
    const float half = std::tan(10.f * PI / 180);
    float D = W * .5f / half;
    float az = curve({{0, -27}, {.95f, -23}, {2.4f, 7}, {4.2f, 12}, {6.4f, -2}, {8, -5}}, t) * PI / 180;
    float el = curve({{0, 25}, {.95f, 23.5f}, {2.5f, 17}, {4.2f, 13}, {6.2f, 3}, {8, 2}}, t) * PI / 180;
    V3 dir{std::sin(az) * std::cos(el), std::sin(el), std::cos(az) * std::cos(el)};
    float rim = std::sqrt(2 * 1.62f * std::max(ps.wear, .002f));
    V3 hd = ps.out({0, 0, 2.3f}), rimPt = ps.contact + V3{.02f, .015f, rim};
    float macro = sm(.9f, 2.2f, t) * (1 - sm(4.3f, 5.5f, t)), ctx = t < 3 ? sm(8.f, 60.f, W) : 0.f;
    // establishing shot: head and striker sit low left of centre, the stick runs out of the top right of the frame
    V3 wide = t < 3 ? V3{0, 0, 0} + V3{W * .055f, W * .125f, 0} : hd + V3{W * mix(.10f, .235f, sm(5.5f, 6.6f, t)), W * .118f, 0};
    V3 look = mix(wide, rimPt + V3{.02f, .085f, 0}, macro);
    s.cam.target = look;
    s.cam.pos = look + dir * D;
    s.cam.vfov = 2 * std::atan(half * 9 / 16) * 180 / PI;
    V3 front = hd + dir * (RM * .82f);
    s.cam.focusOn(mix(front, rimPt + V3{0, .05f, .13f}, macro));
    s.cam.aperture = D * mix(t < 3 ? mix(.022f, .010f, ctx) : mix(.022f, .009f, sm(4.8f, 6.f, t)), .0105f, macro);
    s.cam.blades = 9;
    s.cam.fringe = .002f;
}
static Xf xf(const Pose& ps) { Xf x; x.x = ps.r.X; x.y = ps.r.Y; x.z = ps.r.A; x.o = ps.o; return x; }
static Xf chipXf(const Chip& c) { Xf x; x.x = c.r.X * c.s.x; x.y = c.r.Y * c.s.y; x.z = c.r.A * c.s.z; x.o = c.p; return x; }

static void build(Scene& s, float t) {
    g_draft = s.quality == 0;
    const Pose ps = poseAt(t);
    const Head& H = head();
    camera(s, t, ps);
    { float D = length(s.cam.pos - s.cam.target); g_px = std::max(s.height, 720) * .5f / (D * std::tan(s.cam.vfov * PI / 360)); }
    float fire = sm(3.3f, 5.2f, t);

    // ---- materials
    Mat mh; mh.name = "paste"; mh.rough = .46f; mh.spec = .9f; mh.coat = .10f; mh.coatRough = .22f;
    mh.sss = .30f; mh.sssRadius = {.045f, .012f, .008f};
    mh.emit = V3(E_FIRE); mh.emitCol = true;
    { Detail d; d.pat = Pat::Fbm; d.size = V3(.0085f); d.octaves = 5; d.bump = .0017f; d.rough = .12f; mh.add(d); }
    { Detail d; d.pat = Pat::Cells; d.size = V3(.013f); d.lo = .78f; d.hi = .95f; d.color = {.72f, .42f, .33f}; d.colorMix = .35f; d.rough = -.18f; mh.add(d); }
    { Detail d; d.pat = Pat::Speckle; d.size = V3(.045f); d.color = {.03f, .012f, .010f}; d.colorMix = .6f; d.seed = 3; mh.add(d); }
    int M_HEAD = s.mat(mh);
    Mat ms; ms.name = "strike strip"; ms.rough = .45f; ms.spec = 1;
    { Detail d; d.pat = Pat::Fbm; d.size = V3(.012f); d.octaves = 5; d.bump = .0022f; d.rough = .15f; ms.add(d); }
    { Detail d; d.pat = Pat::Cells; d.size = V3(.010f); d.lo = .82f; d.hi = .98f; d.color = {.22f, .10f, .07f}; d.colorMix = .5f; d.rough = -.25f; ms.add(d); }
    int M_STRIP = s.mat(ms);
    Mat mx1; mx1.name = "printed board"; mx1.rough = .55f; mx1.spec = .8f; mx1.sheen = .08f; // vertex colour carries the print
    { Detail d; d.pat = Pat::Fbm; d.size = {.16f, .045f, .05f}; d.octaves = 5; d.bump = .010f; d.rough = .16f; d.color = {.36f, .27f, .17f}; d.colorMix = .20f; mx1.add(d); }
    { Detail d; d.pat = Pat::Speckle; d.size = V3(.42f); d.color = {.20f, .13f, .07f}; d.colorMix = .45f; d.seed = 9; mx1.add(d); }
    { Detail d; d.pat = Pat::Fbm; d.size = V3(1.9f); d.octaves = 4; d.lo = .35f; d.hi = .8f; d.rough = -.12f; d.bump = .014f; d.seed = 4; mx1.add(d); }
    int M_BOARD = s.mat(mx1);
    Mat mw; mw.name = "aspen"; mw.rough = .55f; mw.spec = .7f; mw.sss = .25f; mw.sssRadius = {.22f, .14f, .07f};
    mw.emit = V3(E_FIRE); mw.emitCol = true;
    { Detail d; d.pat = Pat::Fbm; d.size = {.018f, .018f, .42f}; d.octaves = 4; d.bump = .0045f; d.color = {.50f, .31f, .15f}; d.colorMix = .30f; mw.add(d); }
    { Detail d; d.pat = Pat::Speckle; d.size = {.05f, .05f, .5f}; d.color = {.20f, .10f, .045f}; d.colorMix = .5f; d.bump = -.006f; mw.add(d); }
    int M_WOOD = s.mat(mw);
    Mat mk = glassMat(1.42f, .32f, tintAt({.93f, .90f, .86f}, .05f)); mk.trans = .5f; mk.color = {.70f, .58f, .50f}; mk.spec = .6f; mk.name = "chlorate"; mk.scatter = V3(5.f); mk.fastShadow = true; mk.priority = 4;
    { Detail d; d.pat = Pat::Fbm; d.size = V3(.35f); d.bump = .03f; d.rough = .15f; mk.add(d); }
    int M_KCL = s.mat(mk);
    Mat mg = glassMat(1.50f, .24f, tintAt({.78f, .86f, .78f}, .06f)); mg.trans = .55f; mg.color = {.46f, .42f, .36f}; mg.spec = .7f; mg.name = "glass grit"; mg.fastShadow = true; mg.priority = 5;
    int M_GLASS = s.mat(mg);
    Mat mb = glassMat(1.46f, .16f, tintAt({.95f, .90f, .66f}, .03f)); mb.name = "melt bead"; mb.scatter = V3(42.f); mb.g = .4f; mb.fastShadow = true; mb.priority = 3;
    int M_BEAD = s.mat(mb);
    Mat md = diffuseMat(V3(1.f), .55f); md.name = "crumb"; md.spec = .8f; md.emit = V3(E_FIRE); md.emitCol = true;
    { Detail d; d.pat = Pat::Fbm; d.size = V3(.4f); d.bump = .05f; md.add(d); }
    int M_CRUMB = s.mat(md);
    Mat mc = diffuseMat(V3(1.f), .62f); mc.name = "cream crumb"; mc.spec = .7f; mc.emit = V3(E_FIRE); mc.emitCol = true; mc.sheen = .15f;
    { Detail d; d.pat = Pat::Fbm; d.size = V3(.22f); d.octaves = 5; d.bump = .045f; d.color = {.42f, .30f, .12f}; d.colorMix = .35f; mc.add(d); }
    { Detail d; d.pat = Pat::Speckle; d.size = V3(.30f); d.color = {.20f, .13f, .06f}; d.colorMix = .6f; d.bump = -.05f; mc.add(d); }
    int M_CREAM = s.mat(mc);
    Mat me = diffuseMat(V3(.05f), .7f); me.name = "ember"; me.emit = V3(E_FIRE); me.emitCol = true;
    int M_EMBER = s.mat(me);

    // ---- strike strip (static, uploaded once)
    const Strip& st = strip();
    s.instance(st.m, M_STRIP);
    s.instance(matchbox().sleeve, M_BOARD); s.instance(matchbox().drawer, M_BOARD);
    for (size_t i = 0; i < st.grains.size(); i++) {
        const Chip& c = st.grains[i];
        Inst q; q.mesh = shapes(c.s.x)[c.shape]; q.mat = M_GLASS; q.xf = chipXf(c); q.col = c.color; q.roughAdd = c.rough; q.id = uint32_t(i); q.vel = V3(0.f);
        s.insts.push_back(q);
    }

    // ---- head: wear, burn front, foam, char
    const int n = int(H.P.size());
    static std::vector<V3> hotP; static std::vector<float> hotW, lamp; hotP.clear(); hotW.clear(); lamp.resize(n);
    {
        Mesh m; m.pos.resize(n); m.tri = H.I; m.tex = H.P; m.col.resize(n); m.rough.resize(n); m.w.resize(n);
        V3 down = ps.r.in({0, -1, 0});
        static const V3 down0 = poseAt(2.f).r.in({0, -1, 0});
        float plane = dot(supportLocal(down0), down0) - ps.wear + .004f;
        (void)down;
        parallelFor(n, [&](int i) {
            V3 N = H.N[i], P = H.P[i];
            Heat b = burnAt(H.arr[i], t, H.tone[i]);
            float age = ageAt(H.arr[i], t);
            float swell = std::exp(-sq((age - .02f) / .05f)) * .010f; // blistering lip that runs ahead of the foam
            float shrink = sm(.9f, 2.6f, age);
            float d = mix(H.relief[i], H.relief[i] * .5f + H.ash[i] * (1 - .35f * shrink), b.c) + swell;
            V3 q = P + N * d;
            // planed facet: torn, slightly ragged
            float over = dot(q, down0) - plane + .006f * noise(P * 21.f, 141) + .004f * noise(P * 60.f, 142);
            float cut = sm(-.002f, .004f, over) * (1 - b.c);
            if (over > 0) q = q - down0 * (over * (1 - .8f * b.c));
            m.pos[i] = q;
            float tn = H.tone[i];
            V3 red = mix(V3{.105f, .010f, .006f}, V3{.60f, .072f, .030f}, sm(.02f, .75f, tn));
            red = mix(red, V3{.52f, .17f, .115f}, cut * .55f);
            float foam = sat(H.ash[i] * 9);
            V3 ash = mix(V3{.26f, .085f, .035f}, mix(V3{.60f, .47f, .15f}, V3{.66f, .62f, .46f}, sat(tn * 1.3f - .2f)), sm(.02f, .35f, foam));
            V3 soot = mix(V3{.012f, .011f, .011f}, V3{.085f, .080f, .078f}, sq(tn) * foam);
            V3 c = mix(red, ash, sm(.05f, .55f, b.c));
            c = c * mix(1.f, .35f, std::exp(-sq((age + .015f) / .03f))); // scorched rim just before ignition
            c = mix(c, soot, b.soot);
            c = mix(c, V3{.20f, .19f, .185f}, .65f * b.soot * sm(1.2f, 3.f, age) * sm(.012f, .09f, H.ash[i]) * sat(.45f + .9f * noise(P * 5.f, 179))); // ridges burn out to grey ash
            float crack = sm(.30f, .02f, foam); // deep cells stay hot longest
            float T = b.T * mix(.88f, 1.06f, crack), pw = std::min(blackbodyPower(T), 3.f);
            if (age < -.4f) pw = 0;
            V3 hot = blackbodyColor(T); float mxv = maxc(hot); hot = hot / mxv;
            float k = sm(.002f, .03f, pw);
            m.col[i] = mix(c, hot, k); m.w[i] = lamp[i] = pw * mxv * .8f;
            if (b.soot > 0 && t > 5.5f) { // dying embers: only the deep cells between the ridges still glow, in slow patches, longest where the front passed last
                float heat = sm(.016f, -.012f, H.ash[i]) * sm(.02f, .62f, noise(P * 1.15f + V3{0, 0, t * .4f}, 180) + .5f * noise(P * 4.5f + V3{t * 1.2f, 0, 0}, 181)) * sat(.62f + .75f * noise(P * 17.f, 182)) * std::exp(-std::max(0.f, age - .7f) / 3);
                float Te = 1000 + 560 * std::pow(heat, .42f); V3 he = blackbodyColor(Te); float em = maxc(he), we = blackbodyPower(Te) * em * .8f * b.soot * sm(5.5f, 6.2f, t);
                const float dark = .10f; // the coal keeps a dark albedo, so the flame does not light it orange
                m.col[i] = mix(m.col[i], he * (dark / em), sm(.0004f, .004f, we) * (1 - k)); m.w[i] += we / dark * (1 - k);
            }
            m.rough[i] = mix(mix(.40f, .58f, tn), .85f, b.c);
        }, 2048);
        // close the open neck inside the wood so that subsurface walks stay in
        V3 cc(0.f); int last = (H.rings - 1) * H.segs;
        for (int k = 0; k < H.segs; k++) cc += m.pos[last + k] * (1.f / H.segs);
        int cap = int(m.pos.size()); bool flip;
        { Tri f = H.I[(H.rings - 2) * H.segs * 2]; flip = f.b == H.at(H.rings - 2, 1); }
        m.pos.push_back(cc); m.tex.push_back(cc); m.col.push_back({.4f, .05f, .02f}); m.rough.push_back(.6f); m.w.push_back(0);
        for (int k = 0; k < H.segs; k++) { int a = last + k, b = last + (k + 1) % H.segs; m.tri.push_back(flip ? Tri{a, b, cap} : Tri{a, cap, b}); }
        for (int e : H.emitters) if (lamp[e] > .15f) { hotP.push_back(ps.out(m.pos[e] + H.N[e] * .03f)); hotW.push_back(lamp[e]); }
        m.computeNormals();
        s.add(std::move(m), M_HEAD, xf(ps));
    }
    // crystals in the skin, melting as the front arrives; beads that replace them
    for (size_t i = 0; i < H.crystals.size(); i++) {
        const Chip& c = H.crystals[i]; int k = H.crystalAt[i];
        float melt = sm(-.03f, .06f, ageAt(H.arr[k], t));
        V3 w = ps.out(c.p);
        Xf x = xf(ps) * chipXf(c);
        float keep = std::max(1e-3f, 1 - melt);
        if (dot(c.p, poseAt(2.f).r.in({0, -1, 0})) > 1e9f) continue;
        x.x = x.x * keep; x.y = x.y * keep; x.z = x.z * keep;
        if (w.y < .012f && t > T_TOUCH && t < T_LIFT) x.o.y += .010f; // ride on the strip instead of inside it
        Inst q; q.mesh = shapes(c.s.x)[c.shape]; q.mat = M_KCL; q.xf = x; q.col = c.color; q.roughAdd = c.rough; q.id = uint32_t(9000 + i);
        s.insts.push_back(q);
    }
    for (size_t i = 0; i < H.beads.size(); i++) {
        auto& b = H.beads[i];
        float a = ageAt(H.arr[b.v], t), g = sm(-.01f, .16f, a) * (1 - sm(.9f, 1.8f, a + b.h * .5f));
        float r = b.r * g, up = H.relief[b.v] + (H.ash[b.v] - H.relief[b.v]) * sm(-.02f, .34f, a) + .6f * r;
        V3 col = mix(V3{.97f, .95f, .90f}, V3{.95f, .80f, .38f}, b.h);
        r = std::max(r, 1e-4f);
        Rot q = frameFrom(V3{std::sin(i * 1.7f), std::cos(i * 2.3f), std::sin(i * .7f + 1)});
        Xf x; x.x = q.X * r; x.y = q.Y * r; x.z = q.A * r; x.o = ps.out(H.P[b.v] + H.N[b.v] * up);
        Inst z; z.mesh = shapes(b.r)[S_BEAD0 + i % 3]; z.mat = M_BEAD; z.xf = x; z.col = col; z.id = uint32_t(12000 + i);
        s.insts.push_back(z);
    }

    { // crumbs packed around the facet rim
        static const Rot r0 = poseAt(2.f).r; static const V3 sup = supportLocal(r0.in({0, -1, 0}));
        float R = std::sqrt(2 * 1.62f * ps.wear);
        for (size_t i = 0; i < H.rimCrumbs.size(); i++) {
            auto& c = H.rimCrumbs[i];
            float g = sm(c.when, c.when + .22f, t), rr = R + c.out;
            V3 o{std::sin(c.a) * rr, ps.wear * 0 + c.up + .35f * c.r - .002f, std::cos(c.a) * rr}; // relative to the facet centre, contact frame
            V3 l = sup + r0.in(o + V3{0, ps.wear, 0});
            float f = headF(l); if (f < -.2f * c.r) { V3 n = r0.in({std::sin(c.a), .15f, std::cos(c.a)}); l += n * (-f - .2f * c.r); }
            float r = std::max(1e-4f, c.r * g);
            Xf x; x.x = ps.r.out(c.q.X) * r; x.y = ps.r.out(c.q.Y) * r; x.z = ps.r.out(c.q.A) * r; x.o = ps.out(l);
            float hot = t > T_IGN ? sm(.25f, .95f, t - T_IGN - .5f * std::fabs(c.a)) : 0;
            Inst q; q.mesh = shapes(c.r)[c.shape]; q.mat = M_CREAM; q.xf = x; q.id = uint32_t(16000 + i); q.w = 0;
            q.col = mix(mix(V3{.70f, .62f, .43f}, V3{.55f, .39f, .16f}, c.tint), V3{.33f, .12f, .08f}, sm(.62f, .9f, uf(hsh(uint32_t(i) + 5))) * .85f);
            if (hot > 0) {
                float T = 700 + 1050 * hot * std::exp(-2.2f * sat(t - T_IGN - .9f)) * (.7f + .5f * c.tint), pw = blackbodyPower(T);
                V3 h = blackbodyColor(T); float mxv = maxc(h), k = sm(.002f, .03f, pw);
                q.col = mix(mix(q.col, V3{.10f, .09f, .085f}, .7f * sm(1.4f, 2.6f, t - T_IGN)), h / mxv, k); q.w = pw * mxv;
            }
            s.insts.push_back(q);
        }
    }

    // ---- stick
    {
        static const std::shared_ptr<const Mesh> fresh = [] { Mesh m = wood(); m.computeNormals(); return std::make_shared<const Mesh>(std::move(m)); }();
        if (t < 5.25f) s.instance(fresh, M_WOOD, xf(ps), V3(1.f), 0);
        else {
            Mesh m = *fresh;
            m.w.resize(m.pos.size()); m.rough.assign(m.pos.size(), .55f);
            parallelFor(int(m.pos.size()), [&](int i) {
                V3 q = m.tex[i]; float phi = std::atan2(q.y, q.x), c = woodChar(q.z, phi, t), rim = c * (1 - c) * 4;
                float cr = noise({q.x * 7, q.y * 7, q.z * 2.2f}, 151), ck = sm(.10f, .0f, std::fabs(cr));
                // charring shrinks the wood: a waist behind the head, raised fibre bundles, checks across the grain
                float waist = .24f * std::exp(-sq((q.z - 6.1f) / 1.15f)) * (1 + .35f * noise({q.x * 1.3f, q.y * 1.3f, q.z * .5f}, 153));
                float fibre = .034f * noise({q.x * 5.5f, q.y * 5.5f, q.z * .55f}, 154) + .020f * noise({q.x * 11, q.y * 11, q.z * .9f}, 155);
                m.pos[i] += m.nrm[i] * (c * (-.055f - waist + fibre) - .05f * c * ck);
                V3 brown = mix(mix(m.col[i], V3{.30f, .125f, .038f}, sm(.004f, .10f, c)), V3{.060f, .020f, .008f}, sm(.08f, .45f, c)); // scorch line
                m.col[i] = mix(brown, V3{.013f, .013f, .017f} * (1 + .8f * noise({q.x * 9, q.y * 9, q.z * .7f}, 156)), sm(.35f, .85f, c));
                float T = 780 + 330 * rim + 160 * noise({q.x * 5, q.y * 5, q.z * 5 + t}, 152) + 130 * ck * c, pw = c > .02f ? blackbodyPower(T) : 0;
                V3 hot = blackbodyColor(T); float mxv = maxc(hot), k = sm(.002f, .03f, pw);
                m.col[i] = mix(m.col[i], hot / mxv, k); m.w[i] = pw * mxv;
                m.rough[i] = mix(.55f, .38f, sm(.5f, 1.f, c)); // char has a graphitic sheen
            }, 1024);
            m.nrm.clear(); m.computeNormals();
            s.add(std::move(m), M_WOOD, xf(ps));
        }
    }

    // ---- debris
    static Debris deb;
    deb.advance(t);
    for (size_t i = 0; i < deb.g.size(); i++) {
        const Grain& g = deb.g[i];
        Xf x; x.x = g.r.X * g.rad; x.y = g.r.Y * g.rad; x.z = g.r.A * g.rad; x.o = g.p;
        Inst q; q.mesh = shapes(g.rad)[g.shape]; q.xf = x; q.id = uint32_t(20000 + i); q.vel = g.v; q.w = 0;
        float v = uf(hsh(uint32_t(g.birth * 7919) + g.shape * 77));
        if (g.kind == 0) { q.mat = M_CRUMB; q.col = mix(V3{.19f, .040f, .024f}, V3{.37f, .15f, .10f}, v); }
        else if (g.kind == 4) { q.mat = M_CREAM; q.col = mix(V3{.56f, .47f, .32f}, V3{.40f, .27f, .13f}, v); }
        else if (g.kind == 1) { q.mat = M_KCL; q.col = {.95f, .92f, .90f}; q.roughAdd = .08f; }
        else if (g.kind == 2) { if (v < .5f) { q.mat = M_GLASS; q.col = {.9f, .93f, .9f}; } else { q.mat = M_CRUMB; q.col = {.07f, .03f, .02f}; } }
        else {
            float a = (t - g.birth) / g.life, T = mix(g.heat, 950, a * a);
            V3 hot = blackbodyColor(T); float mxv = maxc(hot);
            q.mat = M_EMBER; q.col = hot / mxv; q.w = std::min(4.f, blackbodyPower(T)) * mxv;
        }
        s.insts.push_back(q);
    }

    // ---- light: dark studio, one big soft key, hard low rims that rake the grit
    float dim = 1 - .62f * fire;
    V3 foc = s.cam.target;
    const float far = t < 3 ? 1 + 1.3f * sm(8.f, 60.f, length(s.cam.pos - foc) * 2 * std::tan(10.f * PI / 180)) : 1; // cards back off and grow together in the establishing shot: same light, never in frame
    float mac = sm(1.1f, 2.3f, t) * (1 - sm(4.4f, 5.4f, t));
    s.softbox(foc + V3{-34, 44, 38} * far, foc, 30 * far, 22 * far, V3{1.f, .93f, .84f} * (8.5f * dim), .35f);                    // key, upper left
    s.softbox(foc + V3{44, mix(20.f, 9.5f, mac), 30} * far, foc, 10 * far, mix(22.f, 9.f, mac) * far, V3{1.f, .90f, .76f} * (mix(13.f, 46.f, mac) * dim), .3f); // raking strip light, camera right
    s.softbox(foc + V3{46, 17, -34} * far, foc, 8 * far, 26 * far, V3{.74f, .87f, 1.f} * (20.f * dim), .3f);                      // cool rim, back right
    s.softbox(foc + V3{-44, 11, -24} * far, foc, 7 * far, 18 * far, V3{1.f, .82f, .62f} * (17.f * dim), .3f);                     // warm rim, back left
    s.softbox(foc + V3{-30, 7, 44} * far, foc, 26 * far, 10 * far, V3{1.f, .88f, .78f} * (mix(1.2f, 4.2f, mac) * dim), .4f);       // bounce card, low front left
    if (float edge = sm(5.6f, 6.8f, t); edge > 0) { // small neutral card close behind the head: draws the char off the black and back-lights its smoke
        V3 hd = ps.out({0, 0, 2.3f}); s.softbox(hd + V3{-12, 10, -13}, hd, 8, 5, V3{1.f, .94f, .82f} * (27.f * edge), .4f);
    }
    s.env.top = V3{.055f, .060f, .070f} * dim; s.env.horizon = V3{.030f, .029f, .030f} * dim; s.env.bottom = V3{.012f, .011f, .010f};
    s.env.bgCenter = mix(V3{.020f, .016f, .014f}, V3{.010f, .0055f, .0035f}, fire); s.env.bgEdge = V3{.0012f, .0011f, .0012f};
    s.env.bgPos = {.45f, .45f}; s.env.bgRadius = .85f;
    if (!hotP.empty()) { // glowing paste as sampled light, two clusters left / right of the contact
        for (int side = 0; side < 2; side++) {
            V3 c(0.f), v(0.f); float w = 0, mid = 0, all = 0;
            for (size_t i = 0; i < hotP.size(); i++) { mid += hotP[i].x * hotW[i]; all += hotW[i]; }
            mid /= all;
            for (size_t i = 0; i < hotP.size(); i++) if ((hotP[i].x > mid) == (side == 1)) { c += hotP[i] * hotW[i]; w += hotW[i]; }
            if (w <= 0) continue;
            c = c / w;
            float sp = 0; for (size_t i = 0; i < hotP.size(); i++) if ((hotP[i].x > mid) == (side == 1)) sp += length2(hotP[i] - c) * hotW[i];
            sp = std::sqrt(sp / w);
            V3 out = unit(ps.r.out(unit(ps.in(c) - V3{0, 0, S1})) + V3{0, .1f, .5f});
            float r = std::max(.02f, .35f * sp);
            s.sphereLight(c + out * (r * 1.3f + .03f), r, V3{1.f, .42f, .10f} * (E_FIRE * .55f * (1 - .8f * sm(4.6f, 5.6f, t))));
        }
    }

    // ---- flame
    static Flame sim;
    if (!s.shutterPass && t > T_IGN) {
        const FlameOut& fl = sim.advance(t, std::clamp(s.quality, 0, 2));
        // flame optics live in include/fire_shader.h; early flames are thin and carry proportionally denser luminous particulate
        FireLook look; float small = std::pow(std::min(1.f, boxH(t) / 21), .9f), scaleUp = boxH(t) / 40;
        look.soot = .08f / small; look.emit = E_FIRE; look.blue = .015f; look.smoke = mix(.0055f, .048f, sm(6.1f, 7.f, t)) / std::pow(scaleUp, .9f);
        look.legacy = std::getenv("MATCH_LEGACY") != nullptr; // only check/match_look.cpp reads the old channels
        Volume V; fireFill(fl, look, V); V.g = .35f;
        // the same emission as sampled lights: fixed sectors around the head, slabs above it
        struct Acc { V3 c{0, 0, 0}, e{0, 0, 0}; float w = 0, r2 = 0; };
        const int NS = 14; Acc acc[NS];
        V3 hc = ps.out({0, 0, 2.2f});
        float vol = fl.h * fl.h * fl.h, top = hc.y + 3.2f, hi = V.hi.y;
        auto slot = [&](V3 q) {
            if (q.y > top) return 8 + std::min(5, int(6 * (q.y - top) / std::max(.01f, hi - top)));
            return (q.x > hc.x) + 2 * (q.z > hc.z) + 4 * (q.y > hc.y);
        };
        for (int pass = 0; pass < 2; pass++) for (int k = 0; k < fl.nz; k++) for (int j = 0; j < fl.ny; j++) for (int i = 0; i < fl.nx; i++) {
            size_t c = fl.id(i, j, k);
            if (fl.solid[c] || V.fire[c].z <= 0) continue;
            V3 em = fireEmission(V.fireP, V.fire[c].x, V.fire[c].y, V.fire[c].z); if (maxc(em) <= 0) continue;
            V3 q = fl.lo + V3{i + .5f, j + .5f, k + .5f} * fl.h;
            Acc& a = acc[slot(q)];
            float p = luma(em) * vol;
            if (!pass) { a.c += q * p; a.w += p; a.e += em * vol; }
            else a.r2 += length2(q - a.c / a.w) * p;
        }
        for (Acc& a : acc) if (a.w > 1e-6f) {
            V3 c = a.c / a.w; float r = std::max(.6f * std::sqrt(a.r2 / a.w), 1.5f * fl.h);
            auto gap = [&](V3 q) { V3 l = ps.in(q); return std::min(headF(l), woodF(l)); };
            for (int k = 0; k < 24; k++) { // keep the whole lamp out of the solids: a surface inside it would stay dark with a bright ring round it
                if (gap(c) > r * 1.25f) break;
                V3 l = ps.in(c);
                V3 o = l.z < 4 ? unit(l - V3{0, 0, S1}) : unit({l.x, l.y, 0});
                c += ps.r.out(o) * (.25f * r);
            }
            c.y = std::max(c.y, std::min(r * 1.2f, .5f * std::max(.1f, hc.y - RM)));
            r = std::max(std::min({r, gap(c) * .8f, c.y * .85f}), .5f * fl.h);
            s.sphereLight(c, r, a.e * (FIRE_KEY / (PI * r * r)));
        }
        if (float late = sm(6.1f, 7.f, t); late > 0) {
            // Head smoke is so thin that only a few samples per pixel would scatter in it, and the pixel filter then drops the brightest of them, which
            // costs green and turns it violet. So its single scattering is worked out here, from the same lights, and added as a smooth glow.
            Volume W; W.nx = V.nx; W.ny = V.ny; W.nz = V.nz; W.lo = V.lo; W.hi = V.hi; W.lightsSurfaces = false;
            const int M = 20; std::vector<V3> lit(M * M * M); const V3 ext = V.hi - V.lo;
            auto phase = [&](float c) { const float g = V.g; return (1 - g * g) / (4 * PI * std::pow(1 + g * g - 2 * g * c, 1.5f)); };
            parallelFor(M * M * M, [&](int i) {
                const V3 q = V.lo + ext * (V3{float(i % M), float(i / M % M), float(i / (M * M))} / float(M - 1)), eye = unit(q - s.cam.pos); V3 e(0.f);
                for (const Light& l : s.lights) {
                    if (l.type == Light::Sphere) { const V3 w = l.pos - q; const float d2 = std::max(length2(w), l.radius * l.radius); e += l.radiance * (PI * l.radius * l.radius / d2 * phase(dot(eye, unit(w)))); continue; }
                    const V3 nl = unit(cross(l.u, l.v)); const int R = 6; const float dA = 4 * length(l.u) * length(l.v) / (R * R), ed = std::max(l.soft * .8f, .001f);
                    for (int y = 0; y < R; y++) for (int x = 0; x < R; x++) {
                        const float a = (x + .5f) / R * 2 - 1, b = (y + .5f) / R * 2 - 1; const V3 w = l.pos + l.u * a + l.v * b - q; const float d2 = length2(w), c = -dot(w, nl) / std::sqrt(d2); if (c <= 0) continue;
                        const float k = mix(1.f, std::exp(-1.6f * (a * a + b * b)), .6f * l.soft) * sm(1.f, 1.f - ed, std::fabs(a)) * sm(1.f, 1.f - ed, std::fabs(b));
                        e += l.radiance * (k * c * dA / d2 * phase(dot(eye, unit(w))));
                    }
                }
                lit[i] = e * V.albedo;
            }, 64);
            auto light = [&](int i, int j, int k) {
                const V3 q = V3{(i + .5f) / V.nx, (j + .5f) / V.ny, (k + .5f) / V.nz} * float(M - 1); const int a = std::min(int(q.x), M - 2), b = std::min(int(q.y), M - 2), c = std::min(int(q.z), M - 2); const V3 f = q - V3{float(a), float(b), float(c)};
                auto L = [&](int x, int y, int z) { return lit[(a + x) + M * ((b + y) + M * (c + z))]; };
                return mix(mix(mix(L(0, 0, 0), L(1, 0, 0), f.x), mix(L(0, 1, 0), L(1, 1, 0), f.x), f.y), mix(mix(L(0, 0, 1), L(1, 0, 1), f.x), mix(L(0, 1, 1), L(1, 1, 1), f.x), f.y), f.z);
            };
            const float keep = .0055f * (1 - late) / mix(.0055f, .048f, late); // the faint traced smoke of the earlier phases hands over to the glow
            W.glow.assign(V.scatter.size(), 0.f); std::vector<V3> sum(V.nz, V3(0.f));
            parallelFor(V.nz, [&](int k) { for (int j = 0; j < V.ny; j++) for (int i = 0; i < V.nx; i++) {
                const size_t c = fl.id(i, j, k); const float d = V.scatter[c] * (1 - keep); V.scatter[c] *= keep; if (d < 2e-6f) continue;
                const V3 e = light(i, j, k) * d; sum[k] += e; W.glow[c] = luma(e);
            } }, 4);
            V3 hue(0.f); for (V3 e : sum) hue += e;
            if (maxc(hue) > 0) { W.glowColor = hue / luma(hue); s.volumes.push_back(std::move(W)); }
        }
        s.volumes.push_back(std::move(V));
    }

    s.post.exposure = curve({{0, .25f}, {2.4f, .55f}, {3.6f, .35f}, {5.f, -.35f}, {6.f, -.25f}, {8, -.15f}}, t);
    s.post.contrast = 1.06f; s.post.saturation = 1.04f;
    s.post.bloom = mix(.035f, .075f, fire); s.post.bloomSize = .022f; s.post.vignette = .22f;
}
} // namespace m06

void build_match(Scene& s, float t) { m06::build(s, t); }
