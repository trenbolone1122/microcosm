// Shot 02, opening - THE CLICK.  120 frames at 60 fps, then a hard cut to build_pen at its frame 60.  Units: mm, seconds, y up.
//
//   0-59    top of the pen in a bench fixture: a guided steel plunger presses the end button, backs off, the button follows and latches
//   60-119  the other end over the sheet: the same stroke, seen at the nose. The refill runs out, draws back onto its latch, the pen comes down
//
// Both halves read one motion: a small spring-mass integration of plunger, button, return spring and latch. The second half starts
// that motion again shortly before contact, so the cut overlaps the action; nothing at the nose is animated separately.
//
// pen_ink08.h is review/ink08/pen.cpp, byte for byte. Its namespace and entry point are renamed here so both scenes can be linked together.
#define penshot penintro_ref
#define build_pen penintro_ref_build_pen
#include "pen_ink08.h"
#undef penshot
#undef build_pen

namespace penintro_ref { namespace intro {

// ---------------------------------------------------------------- the stroke
constexpr float FPS = 60.f, T_CUT = 1.f, T_END = 2.f;
constexpr float LOCK = 4.4f, FULL = 6.0f;               // button travel: latched, and pressed home
constexpr float GAP = 2.2f, BACK = 1.7f;                // plunger: clearance before the stroke, travel at which it comes to rest after it
constexpr float REPLAY = 10.f / FPS;                    // where the stroke is picked up again after the cut

inline float quintic(float a, float b, float t) { return smootherstep(a, b, t); }
inline float plungerAt(float t) {                       // position of the pressing face, measured from the untouched button
    return mix(-GAP, FULL, quintic(7 / FPS, 34 / FPS, t)) + (BACK - FULL) * quintic(39 / FPS, 55 / FPS, t);
}
struct Stroke {                                         // button + refill carried between plunger, return spring and latch
    static constexpr int N = 2400; static constexpr float STEP = 1.f / 2000.f;
    float d[N], f[N];
    Stroke() {
        const double m = 2.6e-3, k = 350, pre = 2.0, c = 1.3, kc = 3.5e5, cc = 14, dt = 5e-6;   // kg, N/m, N, N s/m; contact stiffness and loss
        double x = 0, v = 0; bool latched = false; const int sub = int(STEP / dt + 0.5);
        for (int i = 0; i < N; i++) {
            double fs = 0;
            for (int j = 0; j < sub; j++) {
                const double t = (i * double(sub) + j) * dt, p = plungerAt(float(t)) * 1e-3, vp = (plungerAt(float(t + 1e-4)) - plungerAt(float(t - 1e-4))) * 5.0;
                if (x > (FULL - 0.25) * 1e-3) latched = true;                                       // the cam drops over
                const double stop = latched ? LOCK * 1e-3 : 0;
                double push = p > x ? std::max(0.0, kc * (p - x) + cc * (vp - v)) : 0, seat = x < stop ? std::max(0.0, kc * (stop - x) - cc * v) : 0;
                if (latched && x > stop + 1e-4) seat = 0;
                v += (push + seat - pre - k * x - c * v) / m * dt; x += v * dt; fs += push;
            }
            d[i] = float(x * 1e3); f[i] = float(fs / sub);
        }
    }
    static float look(const float* a, float t) { float u = clampf(t / STEP, 0, N - 1.001f); int i = int(u); return mix(a[i], a[i + 1], u - i); }
};
const Stroke& stroke() { static const Stroke S; return S; }
inline float buttonAt(float t) { return Stroke::look(stroke().d, t); }
inline float forceAt(float t) { return Stroke::look(stroke().f, t); }
inline float strokeClock(float t) { return t < T_CUT ? t : t - T_CUT + REPLAY; }

constexpr float HOVER = 7.0f;                           // ball seat above its writing height while the fixture waits
inline float stageAt(float t) { return HOVER * (1 - quintic(T_CUT + 35 / FPS, T_CUT + 67 / FPS, t)); }   // still settling at the cut
struct Pose {
    V3 o, x, y, z; float d;                             // pen frame with the refill latched; button travel
    explicit Pose(float t) {
        const State S(1.f);                             // the pen as build_pen holds it at the frame we cut to
        const float q = strokeClock(t); d = buttonAt(q);
        x = S.px; y = S.py; z = S.pz; o = S.c; o.y += stageAt(t); o -= y * (forceAt(q) / 45.f);   // the rubber-lined jaws give a little: 45 N/mm
    }
    Xf at(float along = 0) const { Xf m; m.x = x; m.y = y; m.z = z; m.o = o + y * along; return m; }
};

// ---------------------------------------------------------------- mesh helpers
MeshPtr share(Mesh m) { return std::make_shared<const Mesh>(std::move(m)); }
// resample a profile so every arc and bevel is smooth, with the given spacing; corners are rounded by radius `rd`
std::vector<V2> profile(const std::vector<V2>& p, float rd, float step) {
    auto sub = [](V2 a, V2 b) { return V2{a.x - b.x, a.y - b.y}; }; auto len = [](V2 a) { return std::hypot(a.x, a.y); };
    std::vector<V2> q; const int n = int(p.size());
    auto line = [&](V2 a, V2 b) { int k = std::max(1, int(len(sub(b, a)) / step)); for (int i = q.empty() ? 0 : 1; i <= k; i++) q.push_back({mix(a.x, b.x, float(i) / k), mix(a.y, b.y, float(i) / k)}); };
    V2 from = p[0];
    for (int i = 1; i + 1 < n; i++) {
        V2 a = sub(p[i - 1], p[i]), b = sub(p[i + 1], p[i]); float la = len(a), lb = len(b), r = std::min(rd, 0.45f * std::min(la, lb));
        V2 s{p[i].x + a.x / la * r, p[i].y + a.y / la * r}, e{p[i].x + b.x / lb * r, p[i].y + b.y / lb * r}; line(from, s);
        for (int k = 1; k <= 8; k++) { float u = k / 8.f, w = 1 - u; q.push_back({s.x * w * w + 2 * p[i].x * u * w + e.x * u * u, s.y * w * w + 2 * p[i].y * u * w + e.y * u * u}); }
        from = e;
    }
    line(from, p[n - 1]); return q;
}
MeshPtr turnedPart(const std::vector<V2>& pr, int cols, float ref, float rough, float out, uint32_t seed) {   // out: run-out and unevenness in mm
    return turned(int(pr.size()), cols, ref, [&](int r, float phi, float& ro, float& w) {
        ro = rough * (0.80f + 0.5f * ringNoise(phi, 3, pr[r].y * 0.9f + pr[r].x, seed)); w = 0;
        return V2{pr[r].x + out * (ringNoise(phi, 2, pr[r].y * 0.4f, seed + 3) - 0.5f) * smoothstep(0, 0.5f, pr[r].x), pr[r].y};
    });
}
float knurl(float phi, float h, int n, float pitch, uint32_t seed) {   // 0 in the grooves, 1 on the slightly worn points of the diamonds
    auto tri = [](float u) { u -= std::floor(u); return 1 - std::fabs(2 * u - 1); };
    const float a = tri(n * phi / (2 * PI) + h / pitch), b = tri(n * phi / (2 * PI) - h / pitch);
    return smin(1.6f * smin(a, b, 0.10f), 0.92f - 0.10f * ringNoise(phi, 7, h * 1.7f, seed), 0.10f);
}
// knurled band between plain, bevelled ends; axis is y
MeshPtr knurled(float rad, float h0, float h1, int starts, float pitch, float depth, uint32_t seed) {
    const float e = 0.75f; const int cols = starts * 22, rows = int((h1 - h0) / 0.045f);
    return turned(rows + 24, cols, rad, [&](int i, float phi, float& ro, float& w) {
        if (i < 12) { float u = i / 12.f; ro = 0.24f; w = 0; return V2{mix(0.f, rad - 0.42f, std::sqrt(u)), h0}; }
        if (i >= rows + 12) { float u = 1 - (i - rows - 11) / 12.f; ro = 0.24f; w = 0; return V2{std::max(0.f, mix(0.f, rad - 0.42f, std::sqrt(u))), h1}; }
        const float h = mix(h0, h1, (i - 12) / float(rows - 1)), ed = std::min(h - h0, h1 - h), k = knurl(phi, h, starts, pitch, seed), in = smoothstep(e - 0.12f, e + 0.10f, ed);
        ro = mix(0.20f, 0.36f - 0.16f * k, in); w = in * (1 - k);
        return V2{rad - 0.42f * std::pow(1 - clampf(ed / 0.42f), 1.6f) - in * depth * (1 - k) + 0.02f * (ringNoise(phi, 2, h * 0.5f, seed + 1) - 0.5f), h};
    });
}
// flat bar bent along a path in the (radius, height) plane: rounded edges, crowned face, two rolled lines
MeshPtr clipBar() {
    const std::vector<V2> key = {{4.9f, 146.9f}, {5.9f, 147.75f}, {7.0f, 147.85f}, {7.85f, 147.05f}, {8.15f, 145.2f}, {8.10f, 141.f}, {7.85f, 135.f}, {7.50f, 128.f}, {7.05f, 121.f}, {6.55f, 115.5f}, {6.10f, 112.6f}, {6.00f, 111.2f}, {6.35f, 109.7f}, {7.10f, 108.5f}};
    std::vector<V2> path; const int sub = 34;
    for (size_t i = 0; i + 1 < key.size(); i++) for (int k = 0; k < sub; k++) {
        const V2 a = key[i ? i - 1 : 0], b = key[i], c = key[i + 1], d = key[std::min(i + 2, key.size() - 1)]; const float u = float(k) / sub, u2 = u * u, u3 = u2 * u;
        auto cr = [&](float p0, float p1, float p2, float p3) { return 0.5f * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 + (3 * p1 - p0 - 3 * p2 + p3) * u3); };
        path.push_back({cr(a.x, b.x, c.x, d.x), cr(a.y, b.y, c.y, d.y)});
    }
    path.push_back(key.back());
    Mesh m; const int rows = int(path.size()), cols = 160; float run = 0; std::vector<float> at(rows, 0.f);
    for (int r = 1; r < rows; r++) at[r] = run += std::hypot(path[r].x - path[r - 1].x, path[r].y - path[r - 1].y);
    for (int r = 0; r < rows; r++) {
        const V2 a = path[std::max(0, r - 1)], b = path[std::min(rows - 1, r + 1)]; const float l = std::hypot(b.x - a.x, b.y - a.y), tx = (b.x - a.x) / l, ty = (b.y - a.y) / l, u = at[r] / run;
        const float end = std::sqrt(std::max(0.02f, 1 - sq(1 - clampf((run - at[r]) / 1.5f))));                // round nose at the free end
        const float hw = mix(2.35f, 1.55f, smoothstep(0.15f, 0.95f, u)) * end, ht = 0.40f * mix(1.f, end, 0.6f);
        for (int c = 0; c < cols; c++) {
            const float q = 2 * PI * c / cols, ca = std::cos(q), sa = std::sin(q), ex = 0.30f;
            float s = std::copysign(std::pow(std::fabs(ca), ex), ca) * hw, n = std::copysign(std::pow(std::fabs(sa), ex + 0.25f), sa) * ht;
            if (n > 0) n += 0.16f * (1 - sq(s / hw)) - 0.055f * std::exp(-sq((std::fabs(s) - 0.62f * hw) / 0.07f)) * smoothstep(3.f, 5.f, at[r]) * smoothstep(3.f, 5.f, run - at[r]);
            n += 0.006f * (noise2(s * 0.7f, at[r] * 0.22f, 911) - 0.5f);
            m.pos.push_back({s, path[r].y + tx * n, path[r].x - ty * n}); m.tex.push_back({s + (n > 0 ? 0 : 9), at[r], n}); m.rough.push_back(0.10f + 0.07f * noise2(s * 0.9f, at[r] * 0.3f, 913)); m.w.push_back(0);
        }
    }
    gridTris(m, rows, cols, true);
    const int base = int(m.pos.size()); m.pos.push_back({0, path[0].y, path[0].x}); m.pos.push_back({0, path.back().y, path.back().x});
    for (int k = 0; k < 2; k++) { m.tex.push_back({0, k ? run : 0, 0}); m.rough.push_back(0.12f); m.w.push_back(0); }
    for (int c = 0; c < cols; c++) { const int c1 = (c + 1) % cols, z = (rows - 1) * cols; m.tri.push_back({c1, c, base}); m.tri.push_back({z + c, z + c1, base + 1}); }
    finishClosed(m); return share(std::move(m));
}
// extruded profile with four T-slots; axis is y, centred on the origin
MeshPtr rail(float half, float h0, float h1) {
    const float a = half, s = 3.1f, l = 1.9f, w = 5.6f, d = 6.0f; std::vector<V2> q = {{a, -a}, {a, -s}, {a - 0.9f, -s + 0.55f}, {a - l, -s + 0.55f}, {a - l, -w}, {a - l - 1.5f, -w}, {a - d, -s}, {a - d, s}, {a - l - 1.5f, w}, {a - l, w}, {a - l, s - 0.55f}, {a - 0.9f, s - 0.55f}, {a, s}};
    std::vector<V2> p; for (int k = 0; k < 4; k++) for (V2 v : q) { for (int j = 0; j < k; j++) v = {-v.y, v.x}; p.push_back(v); }
    std::vector<V2> o; const int n = int(p.size());
    for (int i = 0; i < n; i++) {
        V2 b = p[i], u = p[(i + n - 1) % n], v = p[(i + 1) % n]; float lu = std::hypot(u.x - b.x, u.y - b.y), lv = std::hypot(v.x - b.x, v.y - b.y), r = std::min(i % 13 == 0 ? 1.1f : 0.22f, 0.4f * std::min(lu, lv));
        V2 e{b.x + (u.x - b.x) / lu * r, b.y + (u.y - b.y) / lu * r}, f{b.x + (v.x - b.x) / lv * r, b.y + (v.y - b.y) / lv * r};
        for (int k = 0; k <= 10; k++) { float t = k / 10.f, c = 1 - t; o.push_back({e.x * c * c + 2 * b.x * t * c + f.x * t * t, e.y * c * c + 2 * b.y * t * c + f.y * t * t}); }
    }
    Mesh m; const int cols = int(o.size()), rows = 60; for (int r = 0; r < rows; r++) for (auto& v : o) m.pos.push_back({v.x, mix(h0, h1, float(r) / (rows - 1)), v.y});
    gridTris(m, rows, cols, true, true); closeLoop(m, ringLoop(0, cols), {0, h0, 0}); closeLoop(m, ringLoop((rows - 1) * cols, cols, true), {0, h1, 0}); finishClosed(m); return share(std::move(m));
}
MeshPtr capScrew(float r, float h) {                    // socket head cap screw: straight-knurled rim, hexagonal socket; top face at y = 0
    return share(makeSdf([=](V3 p) {
        const float phi = std::atan2(p.z, p.x), rr = std::hypot(p.x, p.z), side = 0.05f * smoothstep(-0.55f, -0.75f, p.y) * (0.5f + 0.5f * std::cos(phi * 40));
        float body = sdCylY({p.x, p.y + 0.5f * h, p.z}, r - side, 0.5f * h, 0.16f);
        float hex = -1e9f; for (int k = 0; k < 3; k++) hex = std::max(hex, std::fabs(p.x * std::cos(k * PI / 3) + p.z * std::sin(k * PI / 3)) - 0.50f * r);
        hex = std::max(hex, -p.y - 0.62f * h); hex = std::min(hex, std::max(rr - 0.60f * r + 0.9f * -p.y, p.y - 1.f));
        return smax(body, -hex, 0.05f);
    }, {-r - 0.1f, -h - 0.1f, -r - 0.1f}, {r + 0.1f, 0.1f, r + 0.1f}, 0.030f, 1.3f));
}

// ---------------------------------------------------------------- parts of the pen that build_pen never needed
constexpr float NOSE = 3.6f, HEAD = 158.9f;             // mouth of the nose; top of the untouched button
float noseBore(float h) { return mix(1.060f, 1.150f, smoothstep(NOSE + 0.2f, NOSE + 2.6f, h)); }
MeshPtr makeNose() {                                    // turned steel cone, screwed into the mouth of the barrel; ends flush where the barrel begins
    std::vector<V2> k = {{1.15f, 9.0f}, {1.15f, NOSE + 2.6f}, {1.060f, NOSE + 0.2f}, {1.075f, NOSE + 0.02f}, {1.13f, NOSE - 0.02f}, {1.24f, NOSE}, {1.315f, NOSE + 0.09f}};
    auto outer = [](float h) { const float u = (h - NOSE - 0.09f) / (7.19f - NOSE - 0.09f); return mix(1.315f, 2.015f, std::pow(u, 0.86f)); };
    std::vector<V2> pr = profile(k, 0.02f, 0.05f); const size_t inside = pr.size();
    for (int i = 1; i <= 420; i++) {
        const float h = mix(NOSE + 0.09f, 7.19f, i / 420.f); float r = outer(h);
        r -= 0.050f * std::exp(-sq((h - 6.42f) / 0.040f)) + 0.050f * std::exp(-sq((h - 6.70f) / 0.040f)) + 0.07f * std::pow(clampf((h - 7.10f) / 0.09f), 2.f);
        pr.push_back({r, h});
    }
    pr.push_back({1.60f, 7.195f}); pr.push_back({1.225f, 7.197f}); pr.push_back({1.225f, 9.0f});
    return turned(int(pr.size()), 512, 1.7f, [&](int r, float phi, float& ro, float& w) {
        const V2 p = pr[r]; const bool skin = size_t(r) >= inside && p.y < 7.19f && p.x > 1.3f; w = 0;
        ro = 0.13f + 0.09f * ringNoise(phi, 4, p.y * 5, 1001);
        const float feed = skin ? 1.6f * UM * (std::sin(p.y * 105 + 1.2f * ringNoise(phi, 2, p.y * 2, 1003)) + 0.8f * (noise2(p.y * 34, 3, 1005) - 0.5f)) : 0;
        return V2{p.x + feed + (skin ? 4 * UM * (ringNoise(phi, 2, p.y * 0.8f, 1007) - 0.5f) : 0), p.y};
    });
}
MeshPtr makeFerrule() {                                 // plated collar that guides the button
    const std::vector<V2> k = {{5.305f, 142.40f}, {5.56f, 142.40f}, {5.66f, 142.60f}, {5.66f, 143.55f}, {5.50f, 143.72f}, {5.50f, 144.02f}, {5.66f, 144.20f}, {5.66f, 147.9f}, {5.50f, 148.75f}, {5.05f, 149.45f}, {4.35f, 149.95f}, {4.15f, 150.02f}, {4.05f, 150.42f}, {3.52f, 150.42f}, {3.44f, 150.20f}, {3.44f, 145.0f}};
    return turnedPart(profile(k, 0.16f, 0.06f), 512, 5.6f, 0.11f, 0.010f, 1011);
}
MeshPtr makeButton() {                                  // plunger with a fluted, dished cap
    std::vector<V2> k = {{2.2f, 131.0f}, {3.10f, 131.0f}, {3.10f, 137.4f}, {2.75f, 137.6f}, {2.75f, 139.0f}, {3.22f, 139.3f}, {3.22f, 153.9f}, {3.02f, 154.05f}, {3.02f, 154.45f}, {3.22f, 154.6f}, {3.22f, 156.0f}, {3.42f, 156.28f}, {3.74f, 156.42f}, {3.84f, 156.62f}, {3.84f, 158.10f}, {3.72f, 158.45f}, {3.35f, 158.76f}, {2.75f, 158.90f}, {2.35f, 158.86f}, {1.6f, 158.70f}, {0.8f, 158.62f}, {0.0f, 158.60f}};
    const std::vector<V2> pr = profile(k, 0.20f, 0.045f);
    return turned(int(pr.size()), 1152, 3.4f, [&](int r, float phi, float& ro, float& w) {
        const V2 p = pr[r]; ro = 0.12f + 0.07f * ringNoise(phi, 3, p.y * 0.8f + p.x, 1021); w = 0; float q = p.x;
        const float band = smoothstep(156.62f, 156.80f, p.y) * (1 - smoothstep(157.95f, 158.12f, p.y)) * smoothstep(3.7f, 3.8f, p.x);
        q -= band * 0.12f * std::pow(0.5f - 0.5f * std::cos(phi * 64), 1.5f) * (0.9f + 0.2f * ringNoise(phi, 5, 2, 1023));     // coined flutes
        const float dish = (1 - smoothstep(2.2f, 2.6f, p.x)) * (p.y > 158 ? 1.f : 0.f);
        return V2{q, p.y + dish * 2.2f * UM * std::sin(p.x * 62) + (p.y > 158 ? 5 * UM * (ringNoise(phi, 1.6f, p.x * 0.8f, 1027) - 0.5f) : 0)};
    });
}
MeshPtr makeCam() {                                     // moulded cam under the button, seen through the barrel: its teeth ride on the latch
    std::vector<V2> pr = profile({{1.7f, 122.0f}, {3.45f, 122.0f}, {3.45f, 126.5f}, {3.05f, 127.0f}, {3.05f, 131.2f}, {1.7f, 131.2f}}, 0.12f, 0.12f);
    return turned(int(pr.size()), 480, 3.4f, [&](int r, float phi, float& ro, float& w) {
        ro = 0.3f; w = 0; const float a = phi * 4 / PI, saw = a - std::floor(a);
        return V2{pr[r].x - (pr[r].x > 3.3f ? 0.35f * smoothstep(0.80f, 0.86f, saw) * (1 - smoothstep(0.94f, 1.f, saw)) : 0), pr[r].y + (pr[r].y < 123 ? 1.1f * saw * (1 - smoothstep(0.93f, 1.f, saw)) : 0)};
    });
}

// ---------------------------------------------------------------- bench fixture, in the frame of the pen (z towards the lens)
constexpr float GRIP_Y = 129.2f, BLOCK_Y = 170.6f, RAIL_X = 30.f, RAIL_Z = -27.f;
float rbox(V3 p, V3 lo, V3 hi, float r) { return sdBox(p - (lo + hi) * 0.5f, (hi - lo) * 0.5f, r); }
MeshPtr makeJaw(float sx) {                             // sx = +1 the fixed jaw on the rail side, -1 the sliding one
    const float far = sx > 0 ? 17.5f : 13.5f;
    return share(makeSdf([=](V3 p) {
        V3 q{p.x * sx, p.y - GRIP_Y, p.z}; float d = rbox(q, {1.75f, -4.6f, -12.f}, {far, 4.6f, 6.35f}, 0.35f);
        d = smax(d, (q.x * 0.62f + q.z * 0.785f - (sx > 0 ? 13.1f : 11.0f)), 0.30f);                                    // chamfer milled off the outer front corner
        d = smax(d, -(std::hypot(q.x, q.z) - 5.78f), 0.22f);                                                          // seat for the liner
        d = smax(d, -rbox(q, {9.3f, -0.55f, 5.6f}, {far + 2, 0.55f, 9.f}, 0.12f), 0.12f);                              // index line
        for (float s : {-1.f, 1.f}) d = smax(d, -std::max(std::hypot(q.x - 7.6f, q.y - s * 2.75f) - 1.62f, 4.55f - q.z), 0.14f);   // counterbores
        for (float s : {-1.f, 1.f}) d = smax(d, -(std::hypot(q.y - s * 2.5f, q.z + 9.0f) - 1.54f), 0.14f);              // guide rods
        return d;
    }, {sx > 0 ? 1.5f : -far - 0.3f, GRIP_Y - 4.9f, -12.3f}, {sx > 0 ? far + 0.3f : -1.5f, GRIP_Y + 4.9f, 6.65f}, 0.075f, 1.4f));
}
MeshPtr makeLiner(float sx) {                           // rubber between jaw and barrel
    return share(makeSdf([=](V3 p) {
        const float r = std::hypot(p.x, p.z), a = 1.45f - p.x * sx; float d = std::max(std::fabs(r - 5.56f) - 0.26f, std::fabs(p.y - GRIP_Y) - 4.85f + 0.05f * (0.5f + 0.5f * std::cos(p.y * 9)));
        return smax(d, a, 0.08f);
    }, {sx > 0 ? 1.2f : -6.f, GRIP_Y - 5.f, -6.f}, {sx > 0 ? 6.f : -1.2f, GRIP_Y + 5.f, 6.f}, 0.055f, 1.4f));
}
MeshPtr makeCarriage() {
    return share(makeSdf([](V3 p) {
        V3 q{p.x, p.y - GRIP_Y, p.z}; float d = rbox(q, {21.f, -7.5f, RAIL_Z + 10.2f}, {39.f, 7.5f, -4.4f}, 0.45f);
        for (float s : {-1.f, 1.f}) d = smax(d, -std::max(std::hypot(q.x - 30, q.y - s * 4.2f) - 2.05f, -6.6f - q.z), 0.16f);
        return smax(d, (q.x * -0.7071f + q.z * 0.7071f + 18.9f), 0.3f);
    }, {20.6f, GRIP_Y - 8, RAIL_Z + 9.9f}, {39.4f, GRIP_Y + 8, -4.f}, 0.11f, 1.4f));
}
MeshPtr makeGuide() {                                   // arm from the rail over the pen, bored for the bushing
    return share(makeSdf([](V3 p) {
        V3 q{p.x, p.y - BLOCK_Y, p.z}; float d = smin(rbox(q, {-8.6f, 0, -8.8f}, {40.f, 13.f, 8.6f}, 0.45f), rbox(q, {21.f, 0, RAIL_Z + 10.2f}, {40.f, 13.f, 0}, 0.45f), 0.8f);
        d = smax(d, -(std::hypot(q.x, q.z) - 4.72f), 0.18f);
        d = smax(d, -std::max(std::hypot(q.x, q.y - 6.5f) - 1.45f, 5.6f - q.z), 0.14f);
        for (float s : {13.f, 31.f}) d = smax(d, -std::max(std::hypot(q.x - s, q.y - 6.5f) - 2.05f, 6.2f - q.z), 0.16f);
        return smax(d, -q.x * 0.7071f + q.z * 0.7071f - 10.4f, 0.3f);
    }, {-9.f, BLOCK_Y - 0.4f, RAIL_Z + 9.9f}, {40.4f, BLOCK_Y + 13.4f, 9.f}, 0.12f, 1.4f));
}
MeshPtr makeBushing() {
    return turnedPart(profile({{2.56f, BLOCK_Y + 6}, {2.56f, BLOCK_Y - 1.3f}, {2.72f, BLOCK_Y - 1.5f}, {5.55f, BLOCK_Y - 1.5f}, {5.75f, BLOCK_Y - 1.3f}, {5.75f, BLOCK_Y - 0.02f}, {4.7f, BLOCK_Y - 0.02f}, {4.7f, BLOCK_Y + 6}}, 0.12f, 0.08f), 384, 5, 0.30f, 0.012f, 1041);
}
constexpr float PRESS_H = 5.4f;                         // plunger head: pressing face at y = 0
MeshPtr makePlungerHead() { return knurled(4.75f, 0.f, PRESS_H, 44, 1.02f, 0.27f, 1051); }
MeshPtr makePlungerRod() {                              // ground rod with a shouldered root, wrench flats and a reference groove
    const std::vector<V2> k = {{4.1f, PRESS_H - 0.1f}, {4.1f, PRESS_H + 0.45f}, {3.9f, PRESS_H + 0.65f}, {3.15f, PRESS_H + 0.75f}, {3.0f, PRESS_H + 1.0f}, {3.0f, PRESS_H + 1.9f}, {2.5f, PRESS_H + 2.3f}, {2.5f, 13.2f}, {2.36f, 13.35f}, {2.36f, 13.6f}, {2.5f, 13.75f}, {2.5f, 46.f}};
    return turnedPart(profile(k, 0.12f, 0.08f), 384, 2.6f, 0.13f, 0.006f, 1061);
}
struct Fixture { MeshPtr jawR, jawL, linerR, linerL, carriage, guide, bushing, head, rod, rail, slide, knob, knobStem, m3, m4; };
const Fixture& fixture() {
    static const Fixture F = {makeJaw(1), makeJaw(-1), makeLiner(1), makeLiner(-1), makeCarriage(), makeGuide(), makeBushing(), makePlungerHead(), makePlungerRod(), rail(10, 40, 236),
        turnedPart(profile({{0.f, 0.f}, {1.25f, 0.f}, {1.5f, 0.25f}, {1.5f, 37.f}}, 0.10f, 0.12f), 192, 1.5f, 0.10f, 0.003f, 1071),
        knurled(4.1f, 0.f, 4.6f, 36, 1.0f, 0.24f, 1081), turnedPart(profile({{1.9f, 4.4f}, {1.9f, 7.5f}, {1.35f, 7.7f}, {1.35f, 12.f}}, 0.12f, 0.08f), 192, 1.7f, 0.2f, 0.004f, 1083), capScrew(1.5f, 1.7f), capScrew(1.95f, 2.3f)};
    return F;
}

// ---------------------------------------------------------------- look
struct FixMats { int alu, steel, knurl, bronze, oxide, cam; };
FixMats fixtureMaterials(Scene& sc) {
    auto layer = [](Pat pat, V3 size, float bump, float rough, float lo = 0, float hi = 1, uint32_t seed = 0) { Detail d; d.pat = pat; d.size = size; d.bump = bump; d.rough = rough; d.lo = lo; d.hi = hi; d.seed = seed; return d; };
    auto tint = [](Detail d, V3 c, float k) { d.color = c; d.colorMix = k; return d; };
    FixMats F{};
    // milled and bead-blasted aluminium with a clear anodic skin: cutter passes, blast pits, handling haze, a few dings
    Mat alu = metalMat({0.600f, 0.585f, 0.560f}, 0.30f); alu.name = "milled aluminium"; alu.aniso = 0.35f; alu.anisoAxis = {1, 0, 0}; alu.coat = 0.10f; alu.coatRough = 0.22f;
    alu.add(layer(Pat::Fbm, {4.5f, 0.045f, 0.10f}, 0.0011f, 0.07f, 0, 1, 1101)).add(layer(Pat::Bumps, V3(0.085f), 0.0026f, 0.07f, 0.1f, 1, 1103))
       .add(layer(Pat::Scratches, V3(1.3f), -0.0020f, -0.08f, 0, 1, 1105)).add(layer(Pat::Speckle, V3(0.32f), -0.0050f, 0.12f, 0, 1, 1107))
       .add(tint(layer(Pat::Fbm, {5, 3.5f, 5}, 0, 0.10f, 0.45f, 0.85f, 1109), {0.50f, 0.480f, 0.450f}, 0.45f));
    F.alu = sc.mat(alu);
    // ground tool steel. tex.x runs around the part, tex.y along it
    Mat steel = metalMat({0.500f, 0.488f, 0.470f}, 0.14f); steel.name = "ground steel"; steel.aniso = 0.65f; steel.anisoAxis = {1, 0, 0};
    steel.add(layer(Pat::Fbm, {1.4f, 0.012f, 1}, 0.00060f, 0.07f, 0, 1, 1111)).add(layer(Pat::Scratches, V3(0.55f), -0.0014f, 0.13f, 0, 1, 1113))
         .add(layer(Pat::Speckle, V3(0.09f), -0.0016f, 0.18f, 0, 1, 1115)).add(tint(layer(Pat::Fbm, {1.8f, 1.1f, 1}, 0, 0.12f, 0.5f, 0.85f, 1117), {0.47f, 0.450f, 0.425f}, 0.40f));
    F.steel = sc.mat(steel);
    // rolled knurl: smeared crests, dark oiled grooves
    Mat kn = metalMat({0.470f, 0.455f, 0.435f}, 0.26f); kn.name = "knurled steel";
    { Detail g = tint(layer(Pat::Fbm, V3(1), 0, 0.16f, -1, -0.5f), {0.110f, 0.095f, 0.080f}, 0.80f); g.useW = true; kn.add(g); }
    kn.add(layer(Pat::Fbm, V3(0.05f), 0.0022f, 0.10f, 0, 1, 1121)).add(layer(Pat::Speckle, V3(0.07f), -0.0025f, 0.15f, 0, 1, 1123)).add(layer(Pat::Scratches, V3(0.4f), -0.0018f, 0.08f, 0, 1, 1125));
    F.knurl = sc.mat(kn);
    Mat br = metalMat({0.560f, 0.375f, 0.200f}, 0.32f); br.name = "sintered bronze"; br.aniso = 0.3f; br.anisoAxis = {1, 0, 0};
    br.add(tint(layer(Pat::Speckle, V3(0.075f), -0.0050f, 0.20f, 0, 1, 1131), {0.16f, 0.10f, 0.055f}, 0.7f)).add(layer(Pat::Fbm, {1.2f, 0.02f, 1}, 0.0012f, 0.08f, 0, 1, 1133)).add(tint(layer(Pat::Fbm, V3(1.7f), 0, 0.12f, 0.45f, 0.85f, 1135), {0.42f, 0.26f, 0.13f}, 0.5f));
    F.bronze = sc.mat(br);
    Mat ox = metalMat({0.070f, 0.064f, 0.060f}, 0.30f); ox.name = "black oxide"; ox.coat = 0.35f; ox.coatRough = 0.30f;
    ox.add(layer(Pat::Fbm, V3(0.12f), 0.0018f, 0.12f, 0, 1, 1141)).add(tint(layer(Pat::Ridged, V3(0.9f), 0, 0, 0.72f, 1, 1143), {0.24f, 0.225f, 0.21f}, 0.6f)).add(layer(Pat::Scratches, V3(0.5f), -0.0015f, -0.08f, 0, 1, 1145));
    F.oxide = sc.mat(ox);
    Mat cam = diffuseMat({0.62f, 0.59f, 0.54f}, 0.34f); cam.name = "acetal"; cam.sss = 0.5f; cam.sssRadius = {0.8f, 0.6f, 0.5f}; cam.add(layer(Pat::Fbm, V3(0.6f), 0.002f, 0.08f, 0, 1, 1151)); F.cam = sc.mat(cam);
    return F;
}

struct ExtraParts { MeshPtr nose, ferrule, button, cam, clip; };
void buildClickPen(Scene& sc, const Mats& M, const FixMats& F, const Pose& P, const State& S, bool upper) {
    static const PenParts R = {
        makeLip(), makeCone(), makeBody(),
        lathe({{0.95f, 12.3f}, {1.42f, 12.3f}, {1.5f, 12.5f}, {1.5f, 13}, {1.5f, 40}, {1.5f, 90}, {1.5f, 147}}, 96),
        makeFlecks(), makeBarrel(), nullptr, makeGrip(), makeRing()};
    static const ExtraParts E = {makeNose(), makeFerrule(), makeButton(), makeCam(), clipBar()};
    const float out = P.d - LOCK; const Xf fixed = P.at(), moving = P.at(-out);                 // everything on the refill rides with the button
    sc.instance(R.barrel, M.plastic, fixed); sc.instance(R.grip, M.grip, fixed); sc.instance(R.ring, M.body, fixed); sc.instance(E.nose, M.cone, fixed);
    sc.instance(R.lip, M.lip, moving); sc.instance(R.cone, M.cone, moving); sc.instance(R.body, M.body, moving); sc.instance(R.refill, M.refill, moving); sc.instance(R.fleck, M.dried, moving);
    {   // return spring: seated on the barrel's shoulder, its upper end carried by the refill
        std::vector<V3> p; const float len = 21.42f - out, turns = 21; const int n = int(turns) * 40;
        for (int k = 0; k <= n; k++) { const float u = float(k) / n; p.push_back(cyl(1.95f, 2 * PI * turns * u, 13.4f + len * u)); }
        Mesh m = makeTube(p, {0.17f}, 12); m.tex = m.pos; sc.add(std::move(m), M.spring, fixed);
    }
    sc.instance(E.ferrule, M.body, fixed); sc.instance(E.button, M.body, P.at(-P.d)); sc.instance(E.cam, F.cam, P.at(-P.d));
    sc.instance(E.clip, M.body, fixed);
    if (!upper) { buildCollar(sc, M, S); buildBall(sc, M, S); }
}
void buildFixture(Scene& sc, const Mats& M, const FixMats& F, const Pose& P, float t) {
    const Fixture& X = fixture(); Pose H = P; H.o += H.y * (forceAt(strokeClock(t)) / 45.f); const Xf f = H.at();   // the fixture itself does not give
    sc.instance(X.jawR, F.alu, f); sc.instance(X.jawL, F.alu, f); sc.instance(X.linerR, M.grip, f); sc.instance(X.linerL, M.grip, f);
    sc.instance(X.carriage, F.alu, f); sc.instance(X.guide, F.alu, f); sc.instance(X.bushing, F.bronze, f); sc.instance(X.rail, F.alu, f * move({RAIL_X, 0, RAIL_Z}));
    const Xf press = f * move({0, HEAD - plungerAt(strokeClock(t)), 0}); sc.instance(X.head, F.knurl, press); sc.instance(X.rod, F.steel, press);
    for (float s : {-1.f, 1.f}) sc.instance(X.slide, F.steel, f * move({-15.2f, GRIP_Y + s * 2.5f, -9.f}) * rotate({0, 0, 1}, -0.5f * PI));
    const Xf kn = f * move({-22.4f, GRIP_Y, -3.2f}) * rotate({0, 0, 1}, -0.5f * PI); sc.instance(X.knob, F.knurl, kn); sc.instance(X.knobStem, F.steel, kn);
    auto screw = [&](MeshPtr m, V3 at, float turn) { sc.instance(m, F.oxide, f * move(at) * rotate({1, 0, 0}, 0.5f * PI) * rotate({0, 1, 0}, turn)); };
    for (float sx : {-1.f, 1.f}) for (float s : {-1.f, 1.f}) screw(X.m3, {sx * 7.6f, GRIP_Y + s * 2.75f, 6.25f}, 0.7f * sx + 0.45f * s);
    for (float s : {-1.f, 1.f}) screw(X.m4, {30, GRIP_Y + s * 4.2f, -4.5f}, 0.3f + s);
    for (float s : {13.f, 31.f}) screw(X.m4, {s, BLOCK_Y + 6.5f, 8.5f}, 0.2f * s);
}

// ---------------------------------------------------------------- light and lens
constexpr float LOOK_AZ = -0.46f, LOOK_EL = 0.215f;
void buildBenchLight(Scene& sc, V3 at, V3 view) {
    buildLights(sc);                                                                          // same sources as the writing shot, carried up to the button
    for (Light& l : sc.lights) l.pos += at;
    sc.env.top = {0.075f, 0.071f, 0.066f}; sc.env.horizon = {0.105f, 0.097f, 0.088f}; sc.env.bottom = {0.115f, 0.107f, 0.096f};   // room and sheet bounce
    sc.softbox(at + V3{-120, 210, 330}, at, 330, 170, V3{1.f, 0.955f, 0.90f} * 2.1f, 0.55f);     // broad front fill, so the metal carries a gradient
    sc.softbox(at + V3{172, 8, 378}, at, 150, 330, V3{1.f, 0.965f, 0.92f} * 1.5f, 0.75f);         // tall card where the face of the clip looks: a soft edge down the chrome
    // the room behind: a warm wall over a bench, far outside the depth of field
    static const auto room = [] {
        auto t = std::make_shared<Texture>(); t->w = 320; t->h = 200; t->channels = 3; t->repeat = false; t->data.resize(size_t(320) * 200 * 3);
        for (int y = 0; y < 200; y++) for (int x = 0; x < 320; x++) {
            const float u = x / 319.f, v = 1 - y / 199.f; float wall = 0.50f + 0.62f * std::exp(-sq((u - 0.36f) / 0.30f) - sq((v - 0.66f) / 0.40f));
            V3 c = V3{1.f, 0.925f, 0.825f} * wall;
            auto post = [&](float a, float w, V3 k, float s) { c = mix(c, k, s * smoothstep(w + 0.012f, w - 0.004f, std::fabs(u - a))); };
            post(0.155f, 0.020f, {0.30f, 0.27f, 0.24f}, 0.65f); post(0.149f, 0.004f, {1.35f, 1.27f, 1.15f}, 0.6f); post(0.83f, 0.045f, {0.34f, 0.31f, 0.27f}, 0.55f);
            c = mix(c, V3{0.36f, 0.30f, 0.245f} * (0.8f + 0.5f * u), 0.80f * smoothstep(0.30f, 0.26f, v + 0.03f * u));                      // bench
            float* q = &t->data[size_t(y * 320 + x) * 3]; q[0] = c.x; q[1] = c.y; q[2] = c.z;
        }
        return t;
    }();
    Light wall; wall.type = Light::Quad; wall.pos = at + view * 430.f; const V3 r = normalize(cross(view, V3{0, 1, 0})), u = cross(r, view);
    wall.u = r * 300.f; wall.v = u * -190.f; if (dot(cross(wall.u, wall.v), view) > 0) wall.u = wall.u * -1.f;
    wall.radiance = V3(0.50f); wall.soft = 0; wall.visible = true; wall.tex = sc.texture(room); sc.light(wall);
}
void aim(Scene& sc, V3 at, V3 focus, float az, float el, float frame, float lens) {        // frame: mm of subject over the picture height
    Camera& c = sc.cam; c.vfov = 11.5f; const V3 d{std::sin(az) * std::cos(el), std::sin(el), std::cos(az) * std::cos(el)};
    c.target = at; c.pos = at + d * (0.5f * frame / std::tan(0.5f * c.vfov * PI / 180)); c.aperture = lens; c.focusOn(focus + d * 0.f);
}

}}  // namespace penintro_ref::intro

void build_penintro(Scene& s, float t) {
    using namespace penintro_ref; using namespace penintro_ref::intro;
    // The camera never crosses the cut inside one exposure: the second half begins exactly on frame 60.
    const bool top = t < T_CUT - (s.shutterPass ? 0.f : 1e-4f) || (s.shutterPass && t < T_CUT + 0.5f / FPS && t - s.shutter < T_CUT - 1e-4f);
    const float q = clampf(t, 0.f, T_END + 0.1f); const Pose P(q);
    const Mats M = buildMaterials(s); const FixMats F = fixtureMaterials(s);
    State S(1.f); S.c = P.o - P.y * (P.d - LOCK); S.omega = 0; S.lift = 2.f;                    // the ball rides at the tip of the refill and does not roll
    { const float e = 5e-4f; const Pose a(q - e), b(q + e); S.vel = ((b.o - b.y * b.d) - (a.o - a.y * a.d)) / (2 * e); }
    if (top) {
        const V3 view = Pose(0).o; const V3 at = view + P.y * 148.9f;
        buildClickPen(s, M, F, P, S, true); buildFixture(s, M, F, P, q);
        const V3 d{std::sin(LOOK_AZ) * std::cos(LOOK_EL), std::sin(LOOK_EL), std::cos(LOOK_AZ) * std::cos(LOOK_EL)};
        buildBenchLight(s, at, d * -1.f);
        aim(s, at + V3{2.4f, 0, 0}, view + P.y * 152.f + d * 3.6f, LOOK_AZ, LOOK_EL, 46.f, 2.6f);
        s.cam.fringe = 0;
    } else {
        State away(-30.f);                                                                     // the sheet before anything is written on it
        buildPaper(s, M, away); buildClickPen(s, M, F, P, S, false);
        buildLights(s);
        const V3 rest = State(1.f).c; const float az = -0.62f, el = 0.30f; const V3 d{std::sin(az) * std::cos(el), std::sin(el), std::cos(az) * std::cos(el)};
        aim(s, rest + V3{2.3f, 7.2f, -0.6f}, P.o + P.y * 2.6f + d * 1.0f, az, el, 20.f, 1.25f);
    }
}
