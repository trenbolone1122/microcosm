// Shot 04 - POPCORN: the starch that bursts out of the kernel and sets into a flake. Kernel frame, mm.
//   Mats addMats(Scene&);                      once per build
//   void add(Scene&, const Starch&, const Mats&);
//   Surf surface(const Starch&, V3 dir);       where the starch that began at kernel direction `dir` is now, on the outside of the flake
// The flake is a hand-laid set of folds: domes, a hanging roll, petals with rolled rims, and clusters of nubs. Each is a closed bent
// and dented skin that grows out of the sealed kernel starch. Where two meet, both skins are drawn together into a crease. Folds,
// wrinkles, billows and burst cells are worked out once on the finished flake and stay pinned to the material, so the vertex count
// and order never change. Folds overlap inside; the renderer merges solids of one material.
#pragma once
#include "corn_hull.h"
#include <mutex>
#include <unordered_map>
namespace corn {
struct Starch { float grow = 0, t = 0; Xf body; };
struct Mats { int starch; };
namespace starch {
inline int gFolded = 0;                       // visible triangles still folded over after the build, for checks
inline float gDetail = 1;                     // edge length factor, 1 = final
constexpr float kInset = .12f, kCupY = -1.3f;  // starch starts this far under the hull; below kCupY the hull stays whole

struct Crease { V3 a, b; float depth, width; };  // a soft one-sided fold on a dome, from a to b on its unit sphere
struct Lobe {
  V3 c0, c, r; float tilt = 0, lean = 0, turn = 0;   // start, finish, half sizes; turn about Y, lean about X, tilt about Z
  float bend = 0, twist = 0, taper = 0;             // radians over half the length; taper widens the top
  float hollow = 0, side = 1, cup = 0, ruff = 0, dent = .08f, rag = 0;  // petals (thin along local z): scooped face, its side, wavy rim. rag: share of burst, lumpy skin
  bool soft = false;                               // runs into its neighbours without a crease
  float s0 = .16f, t0 = 0, t1 = 1, toast = 0, unfold = 0;              // size at the start (share), when it starts and is done, how browned, how far it is folded over at the start
  V3 seed{0, 0, 0}, face{0, 0, 1}; float spread = 2;  // kernel direction it grew from, and where that lies on its unit sphere
  int par = -1; uint32_t id = 0; bool flat = false; float size = 1; std::vector<Crease> folds;
};
struct Now { V3 c, ax, ay, az, r, ir; float k, a, kap, tw, R, size, young = 0; };  // one lobe at some growth

inline V3 anyPerp(V3 n) { V3 a, b; onb(n, a, b); return a; }
inline V3 cr3(float x, float y, float z) { return {x, y, z}; }
inline const std::vector<Lobe>& lobes() {
  static const std::vector<Lobe> all = [] {
    std::vector<Lobe> v; auto put = [&](Lobe l) -> Lobe& { l.id = uint32_t(v.size()); l.flat = l.r.z < .6f * std::min(l.r.x, l.r.y); l.size = std::min(l.r.x, std::min(l.r.y, l.r.z)); if (length(l.seed) > 0) l.seed = normalize(l.seed); l.face = normalize(l.face); v.push_back(l); return v.back(); };
    // 0: the starch still sealed in the kernel; shape comes from kernelRadius
    put({.c0 = {0, 0, 0}, .c = {0, 0, 0}, .r = {3.35f, 3.9f, 2.2f}, .dent = 0, .toast = .10f});
    // 1 front dome, the large quiet surface
    put({.c0 = {-.2f, 1.7f, .7f}, .c = {-.9f, 5.9f, 2.7f}, .r = {6.0f, 5.1f, 4.3f}, .tilt = .22f, .lean = -.12f, .twist = .12f, .taper = -.10f, .dent = .16f, .s0 = .24f, .t0 = 0, .t1 = .78f, .seed = {-.1f, .62f, .78f}, .face = {0, .1f, 1}, .spread = 1.9f}).folds =
        {{{-.95f, .34f, .30f}, {-.10f, .42f, .90f}, .50f, .12f}, {{-.86f, -.30f, .50f}, {-.25f, .10f, .96f}, .27f, .14f}, {{.30f, .93f, .20f}, {.42f, .30f, .86f}, .22f, .14f}, {{.98f, .12f, .30f}, {.45f, .22f, .86f}, .20f, .13f}, {{-.42f, .90f, .25f}, {-.12f, .48f, .86f}, .11f, .13f}};
    // 2 lower front roll, ending at the torn rim of the cup: the long crease runs between it and the dome
    put({.c0 = {.2f, .7f, .9f}, .c = {.8f, 2.05f, 3.75f}, .r = {6.0f, 2.55f, 3.3f}, .tilt = .21f, .lean = -.10f, .bend = -.12f, .dent = .12f, .t0 = .10f, .t1 = .86f, .toast = .05f, .unfold = -.9f, .seed = {.15f, .05f, 1}, .face = {0, .1f, 1}, .spread = 2.1f}).folds =
        {{{-.60f, -.76f, .25f}, {-.40f, .25f, .88f}, .24f, .13f}, {{.40f, -.90f, .2f}, {.52f, .05f, .85f}, .20f, .12f}, {{.95f, -.2f, .3f}, {.62f, .25f, .74f}, .12f, .13f}};
    // 3 the ear: an upright petal, flat hull face to the front, thick rolled border
    put({.c0 = {-.5f, 2.6f, .1f}, .c = {-1.5f, 12.4f, .4f}, .r = {3.3f, 4.6f, 1.75f}, .tilt = -.20f, .lean = -.10f, .turn = -.18f, .bend = -.42f, .twist = .38f, .taper = .04f, .hollow = .80f, .side = 1, .cup = .62f, .ruff = .22f, .dent = .08f, .rag = .10f, .t0 = .20f, .toast = .10f, .unfold = 1.5f, .seed = {-.22f, .96f, .12f}, .face = {0, .05f, 1}, .spread = 1.7f});
    // 4 right petal, curled outward with its hollow to the side
    put({.c0 = {1.4f, 1.4f, .2f}, .c = {7.6f, 5.9f, 1.4f}, .r = {3.1f, 4.0f, 1.55f}, .tilt = -.34f, .lean = .0f, .turn = 1.0f, .bend = 1.25f, .twist = -.45f, .taper = .16f, .hollow = .74f, .side = 1, .cup = .5f, .ruff = .34f, .dent = .13f, .rag = .22f, .t0 = .24f, .toast = .18f, .unfold = -1.3f, .seed = {.90f, .42f, .10f}, .face = {0, .1f, 1}, .spread = 1.9f});
    // 5 left shoulder
    put({.c0 = {-1.3f, 1.4f, .1f}, .c = {-6.1f, 5.0f, 1.0f}, .r = {3.3f, 3.5f, 3.1f}, .tilt = .35f, .taper = .12f, .dent = .16f, .rag = .22f, .soft = true, .t0 = .12f, .t1 = .92f, .toast = .05f, .seed = {-.93f, .32f, .18f}, .face = {-1, .1f, .3f}, .spread = 1.9f}).folds =
        {{{-.2f, .9f, .35f}, {-.75f, .2f, .6f}, .17f, .15f}, {{-.3f, -.75f, .6f}, {-.85f, -.05f, .5f}, .14f, .15f}};
    // 6, 7 back domes
    put({.c0 = {-.6f, 1.6f, -.5f}, .c = {-2.5f, 5.0f, -3.5f}, .r = {5.0f, 4.7f, 3.7f}, .tilt = -.2f, .lean = .15f, .dent = .12f, .t0 = .05f, .t1 = .82f, .toast = .05f, .seed = {-.45f, .55f, -.70f}, .face = {-.15f, .1f, -1}, .spread = 1.9f}).folds =
        {{{-.7f, .65f, -.3f}, {-.1f, .25f, -.97f}, .19f, .15f}, {{.2f, -.8f, -.55f}, {-.15f, -.05f, -.98f}, .16f, .15f}, {{-.95f, -.1f, -.3f}, {-.55f, -.2f, -.8f}, .13f, .15f}};
    put({.c0 = {.9f, 1.3f, -.5f}, .c = {3.7f, 3.0f, -3.0f}, .r = {4.3f, 4.2f, 3.6f}, .tilt = .45f, .dent = .14f, .t0 = .09f, .t1 = .88f, .toast = .08f, .seed = {.55f, .35f, -.76f}, .face = {.2f, 0, -1}, .spread = 1.9f}).folds =
        {{{.9f, .4f, -.2f}, {.25f, .1f, -.96f}, .18f, .15f}, {{-.3f, -.75f, -.6f}, {.2f, -.3f, -.93f}, .13f, .15f}};
    // 8 lower left fold
    put({.c0 = {-1.2f, .4f, .5f}, .c = {-5.3f, .5f, 2.4f}, .r = {2.7f, 1.9f, 2.1f}, .tilt = .5f, .taper = -.15f, .dent = .18f, .rag = .40f, .t0 = .22f, .toast = .15f, .seed = {-.75f, 0, .66f}, .face = {-.6f, -.1f, .8f}, .spread = 1.8f});
    // 9 upper right fold between dome, petal and ear
    put({.c0 = {.7f, 2.2f, .1f}, .c = {4.2f, 8.4f, .4f}, .r = {2.9f, 2.1f, 2.5f}, .tilt = -.55f, .dent = .16f, .rag = .20f, .t0 = .18f, .seed = {.45f, .86f, .22f}, .face = {.4f, .8f, .4f}, .spread = 1.8f}).folds = {{{-.5f, .6f, .6f}, {.3f, .85f, .4f}, .13f, .15f}};
    // 10 left petal, thick, folded back; 11, 12 back petals with their hull side out
    put({.c0 = {-1.4f, 1.9f, -.2f}, .c = {-6.2f, 8.3f, -1.0f}, .r = {2.7f, 3.0f, 1.75f}, .tilt = .55f, .lean = -.1f, .turn = -.75f, .bend = -.70f, .twist = .3f, .taper = .2f, .hollow = .62f, .side = 1, .cup = .45f, .ruff = .34f, .dent = .16f, .rag = .30f, .t0 = .28f, .toast = .2f, .unfold = 1.2f, .seed = {-.70f, .70f, -.02f}, .face = {0, 0, 1}, .spread = 1.7f});
    put({.c0 = {.4f, 2.2f, -.6f}, .c = {1.8f, 8.4f, -4.3f}, .r = {3.6f, 3.4f, 1.9f}, .tilt = -.25f, .lean = -.65f, .turn = .15f, .bend = -.75f, .twist = -.25f, .taper = .12f, .hollow = .70f, .side = -1, .cup = .45f, .ruff = .32f, .dent = .10f, .rag = .20f, .t0 = .25f, .toast = .15f, .unfold = 1.2f, .seed = {.12f, .80f, -.60f}, .face = {0, .1f, -1}, .spread = 1.8f});
    put({.c0 = {.5f, .2f, -.7f}, .c = {-.4f, .4f, -5.0f}, .r = {4.0f, 2.9f, 1.9f}, .tilt = .2f, .lean = .95f, .turn = -.1f, .bend = .55f, .twist = .25f, .hollow = .60f, .side = -1, .cup = .45f, .ruff = .34f, .dent = .12f, .rag = .28f, .t0 = .27f, .toast = .22f, .unfold = -1.0f, .seed = {-.05f, -.02f, -1}, .face = {0, 0, -1}, .spread = 1.8f});
    // 13 low right fold, 14 filler that ties the folds together inside
    put({.c0 = {1.4f, .3f, -.1f}, .c = {5.9f, .7f, .2f}, .r = {2.3f, 2.0f, 2.3f}, .tilt = -.3f, .dent = .18f, .rag = .35f, .t0 = .22f, .toast = .2f, .seed = {.92f, .02f, -.20f}, .face = {1, 0, .1f}, .spread = 1.8f});
    put({.c0 = {0, 1.25f, 0}, .c = {.2f, 3.6f, -.1f}, .r = {5.2f, 5.2f, 3.9f}, .dent = .12f, .s0 = .44f, .t0 = 0, .t1 = .72f, .toast = .05f});
    // 15, 16 broad folds that run off the dome to the left; 17 fold that closes the hollow beside the right petal. They carry no hull
    put({.c0 = {-.8f, 1.9f, .5f}, .c = {-4.9f, 7.0f, 2.2f}, .r = {3.2f, 1.75f, 2.0f}, .tilt = -.42f, .turn = -.35f, .twist = .25f, .taper = -.1f, .dent = .20f, .rag = .10f, .soft = true, .t0 = .10f});
    put({.c0 = {-.9f, 1.2f, .6f}, .c = {-5.4f, 3.0f, 3.0f}, .r = {3.0f, 1.65f, 2.0f}, .tilt = .22f, .turn = -.40f, .twist = -.2f, .taper = .1f, .dent = .20f, .rag = .14f, .soft = true, .t0 = .12f});
    put({.c0 = {1.1f, 1.2f, .3f}, .c = {5.7f, 3.9f, 1.3f}, .r = {2.3f, 3.0f, 2.3f}, .tilt = -.2f, .dent = .17f, .rag = .10f, .t0 = .07f}).folds = {{{.3f, .8f, .5f}, {.2f, -.2f, .95f}, .14f, .14f}};
    // 18 second front dome behind the first, so the front is not one egg; 19 thick fold low on the left
    put({.c0 = {.5f, 2.0f, .6f}, .c = {2.9f, 7.9f, 2.2f}, .r = {4.1f, 3.1f, 3.5f}, .tilt = -.45f, .lean = -.2f, .twist = .2f, .dent = .17f, .t0 = .04f, .t1 = .84f}).folds = {{{-.6f, .6f, .5f}, {.3f, .35f, .88f}, .17f, .14f}};
    put({.c0 = {-1.0f, .5f, .4f}, .c = {-4.4f, -.2f, 1.6f}, .r = {2.9f, 1.9f, 2.4f}, .tilt = .75f, .lean = .3f, .twist = .3f, .dent = .2f, .rag = .2f, .t0 = .17f});
    // nubs: uneven clusters, nothing on the quiet domes. host, direction on the host, cluster radius, count, size range
    struct Cl { int host; V3 d; float rad; int n; float s0, s1; }; static const Cl cl[] = {
        {5, {-.9f, .2f, .45f}, .55f, 5, .75f, 1.65f}, {5, {-.6f, -.7f, .3f}, .45f, 3, .65f, 1.3f}, {8, {-.75f, -.3f, .55f}, .6f, 5, .65f, 1.35f}, {4, {.2f, -.8f, .3f}, .5f, 3, .6f, 1.2f}, {13, {.8f, -.3f, .4f}, .6f, 5, .65f, 1.4f}, {3, {-.75f, -.62f, .1f}, .4f, 3, .55f, 1.0f}, {9, {.6f, .7f, .1f}, .6f, 3, .7f, 1.3f},
        {10, {-.3f, -.6f, -.5f}, .5f, 3, .6f, 1.3f}, {6, {-.9f, .1f, -.35f}, .40f, 4, .8f, 1.7f}, {6, {-.35f, -.85f, -.4f}, .40f, 4, .7f, 1.5f}, {7, {.9f, .1f, -.35f}, .42f, 4, .8f, 1.7f}, {7, {.5f, -.8f, -.3f}, .4f, 3, .7f, 1.3f}, {11, {.7f, -.6f, .2f}, .4f, 2, .6f, 1.1f}, {12, {.8f, .3f, .2f}, .5f, 3, .6f, 1.2f}};
    int k = 0; for (const Cl& c : cl) for (int i = 0; i < c.n; i++, k++) {
      const Lobe H = v[c.host]; V3 h = hash3(k, 71), g = hash3(k, 72), w = hash3(k, 73) * 2.f - V3(1.f); V3 u = normalize(normalize(c.d) + w * c.rad); float s = mix(c.s0, c.s1, h.x * h.x);
      Lobe n; n.par = c.host; n.c0 = u; n.r = V3(s * mix(.80f, 1.25f, h.y), s * mix(.85f, 1.30f, h.z), s * mix(.75f, 1.05f, g.x)); if (g.y < .45f) { n.r.z *= .58f; n.r.x *= 1.35f; n.hollow = .5f; n.cup = .3f; n.side = g.z < .5f ? -1.f : 1.f; n.ruff = .3f; }
      n.bend = (g.z - .5f) * 1.3f; n.twist = (h.y - .5f) * .9f; n.taper = (h.z - .35f) * .5f; n.tilt = (w.x) * .55f; n.lean = w.y * .55f; n.turn = w.z * 3.1f; n.dent = .15f; n.rag = mix(.12f, .50f, g.x); n.t0 = H.t0 + .10f + .16f * h.x; n.t1 = 1; n.toast = H.toast + .35f * g.y * g.y; put(n); }
    return v;
  }();
  return all;
}

// ---- one fold: unit sphere -> kernel frame and back ----------------------------------------------------------------------
inline V3 rotY(V3 v, float a) { float c = cosf(a), s = sinf(a); return {c * v.x + s * v.z, v.y, -s * v.x + c * v.z}; }
inline V3 rotX(V3 v, float a) { float c = cosf(a), s = sinf(a); return {v.x, c * v.y - s * v.z, s * v.y + c * v.z}; }
inline V3 rotZ(V3 v, float a) { float c = cosf(a), s = sinf(a); return {c * v.x - s * v.y, s * v.x + c * v.y, v.z}; }
inline float unitR(const Lobe& L, V3 u, float young) {  // young: starch that has just come out is lumpier; gone by grow .6
  V3 o(L.id * 3.7f, L.id * 1.3f, 0); if (L.id == 14) young *= smoothstep(-.55f, .05f, u.y); else if (L.flat) young *= .35f;  // the filler stays inside the cup
  return L.dent > 0 ? 1 + young * (.16f * noise(u * 1.6f + o, 504) + .42f * (sqrtf(sq(noise(u * 2.3f + o, 505)) + .0016f) - .22f) + .13f * (sqrtf(sq(noise(u * 5.2f + o, 506)) + .0016f) - .22f)) + L.dent * (1.25f * noise(u * 1.25f + o, 501) + .55f * noise(u * 2.7f + o, 502) + (L.rag > .15f ? .30f * noise(u * 5.6f + o, 503) : 0.f)) : 1.f; }
struct Col { float add, mul; };                       // petals: a column at (x, y) is shifted by add, and its scooped half thinned by mul
inline Col column(const Lobe& L, float x, float y) {
  float rho = sqrtf(x * x + y * y), ir = 1 / std::max(rho, .15f), o = L.id * .73f; V3 q(x * ir * 1.35f, y * ir * 1.35f, o);
  float rim = smoothstep(.25f, 1.05f, rho), wave = 1.25f * noise(q, 511) + .42f * noise(q * 2.3f, 512);
  return {L.ruff * wave * rim * 2.1f + L.cup * L.side * smoothstep(.42f, 1.0f, rho), 1 - L.hollow * (1 - smoothstep(.36f, .84f, rho + .12f * noise(V3(x * 2.2f, y * 2.2f, o), 514)))};
}
inline float thick(const Lobe& L, float x, float y) {  // puffy at the root, thinning towards an uneven, rolled lip
  float r2 = x * x + y * y, o = L.id * .91f, v = noise(V3(x * 1.7f, y * 1.7f, o), 515); return (1.45f - .62f * smoothstep(-.9f, .75f, y + .5f * v)) * (.86f + (.55f + .8f * v) * smoothstep(.30f, .90f, r2));
}
// distance to the axis of a bend, as a share of its radius: skin that would reach past the axis is squeezed towards it, never through it
inline float squeeze(float t) { return t > .3f ? t : .3f * expf((t - .3f) / .3f); }
inline float unsqueeze(float t) { return t > .3f ? t : .3f + .3f * logf(std::max(t, 1e-6f) / .3f); }
inline V3 fwd(const Lobe& L, const Now& N, V3 u) {
  V3 s = u * unitR(L, u, N.young); if (L.flat) { Col c = column(L, s.x, s.y); s.z *= thick(L, s.x, s.y); if (s.z * L.side > 0) s.z *= c.mul; s.z += c.add; }
  V3 p = s * N.r; float k = std::max(.3f, 1 + L.taper * s.y); p.x *= k; p.z *= k; if (N.tw != 0) p = rotY(p, N.tw * s.y);
  if (fabsf(N.kap) > 1e-4f) { float R = 1 / N.kap, a = p.y * N.kap, d = R * squeeze(1 - p.z * N.kap); p.y = d * sinf(a); p.z = R - d * cosf(a); }
  return N.c + N.ax * p.x + N.ay * p.y + N.az * p.z;
}
inline V3 inv(const Lobe& L, const Now& N, V3 w) {  // unit-sphere space, length 1 = skin
  V3 d = w - N.c, p(dot(d, N.ax), dot(d, N.ay), dot(d, N.az));
  if (fabsf(N.kap) > 1e-4f) { float R = 1 / N.kap, sg = R > 0 ? 1.f : -1.f, y = p.y * sg, z = (R - p.z) * sg, a = atan2f(y, z); p.y = a * R; p.z = R * (1 - unsqueeze(sqrtf(y * y + z * z) * sg / R)); }
  float sy = p.y * N.ir.y; if (N.tw != 0) p = rotY(p, -N.tw * sy); float k = std::max(.3f, 1 + L.taper * sy); p.x /= k; p.z /= k; V3 s = p * N.ir;
  if (L.flat) { Col c = column(L, s.x, s.y); s.z -= c.add; if (s.z * L.side > 0) s.z /= c.mul; s.z /= thick(L, s.x, s.y); }
  return s;
}
inline float sealedRadius(V3 d) {  // kernelRadius minus the gap to the hull, from a table: it is asked for very often
  constexpr int W = 384, H = 192; static const std::vector<float> T = [] { std::vector<float> t(size_t(W) * (H + 1)); parallelFor(H + 1, [&](int y) { float th = kPi * y / H; for (int x = 0; x < W; x++) { float a = kTau * x / W; t[size_t(y) * W + x] = kernelRadius(V3(sinf(th) * cosf(a), cosf(th), sinf(th) * sinf(a))) - kInset; } }, 4); return t; }();
  float y = acosf(clampf(d.y, -1, 1)) * (H / kPi), x = atan2f(d.z, d.x) * (W / kTau); if (x < 0) x += W; int iy = std::min(int(y), H - 1), ix = int(x) % W, jx = (ix + 1) % W; float fy = y - iy, fx = x - floorf(x);
  return mix(mix(T[size_t(iy) * W + ix], T[size_t(iy) * W + jx], fx), mix(T[size_t(iy + 1) * W + ix], T[size_t(iy + 1) * W + jx], fx), fy);
}
inline float swell(V3 d, float young) {  // the starch left in the cup heaves up in creased lumps above the rim
  if (young <= 0) return 0; float y = smoothstep(-.32f, .10f, d.y); if (y <= 0) return 0; V3 q = d * 3.4f; return young * y * (.06f + .75f * std::max(0.f, noise(d * 1.35f + V3(.7f, 2.1f, .3f), 509) + .05f) + .95f * (sqrtf(sq(noise(q / 1.25f, 507)) + .0016f) - .06f) + .30f * (sqrtf(sq(noise(q / .55f, 508)) + .0016f) - .10f)); }
inline float dist(const Lobe& L, const Now& N, V3 p) {  // about mm to the skin of one fold, negative inside
  if (L.id == 0) { float l = length(p); return l < 1e-4f ? -2.f : (l - sealedRadius(p / l) - swell(p / l, N.young)) * .85f; }
  V3 s = inv(L, N, p); float k0 = length(s); if (k0 < 1e-3f) return -N.size; float k1 = length(s * N.ir); return (k0 - unitR(L, s / k0, N.young)) * (k0 / k1) * (L.flat ? .8f : 1.f);
}

inline std::vector<Now> pose(float g) {
  const auto& V = lobes(); std::vector<Now> P(V.size()); g = clampf(g);
  for (size_t i = 0; i < V.size(); i++) { const Lobe& L = V[i]; Now& n = P[i]; float early = 1 - smoothstep(.28f, .60f, g), t0 = L.t0 * (L.par >= 0 ? .42f : L.flat ? .60f : .28f), x = mix(clampf((g - L.t0) / (L.t1 - L.t0)), clampf((g - t0) / (L.t1 - t0)), early), a = x * x * (3 - 2 * x) * .45f + (1 - sq(1 - x)) * .55f, rest = 1 - a, go = 1 - powf(1 - x, 2.4f), w = i ? early * smoothstep(.015f, .11f, g) : 0.f; go += (i == 14 ? .06f : .22f) * w * (1 - go);
    if (i == 0) a = go = 1, rest = 0;
    float s0 = L.par < 0 ? L.s0 : .06f; n.a = a; n.k = i == 0 ? 1.f : (s0 + (1 - s0) * a) * (1 + w * (L.par >= 0 ? .5f : .55f * (hash1(uint32_t(i), 77u) - .42f))); n.young = i ? w : early * smoothstep(.015f, .11f, g); n.r = L.r * n.k; n.ir = V3(1.f) / n.r; n.size = std::min(2.6f, L.size * n.k);
    n.kap = L.bend * (1 + 1.1f * sq(rest) * (L.par < 0 ? 1 : .4f)) / n.r.y; n.tw = L.twist * (1 + rest);
    auto turn = [&](V3 v) { return rotY(rotX(rotZ(v, L.tilt), L.lean + L.unfold * rest * rest), L.turn); };
    if (L.par < 0) { n.c = mix(L.c0, L.c, go); n.ax = turn(cr3(1, 0, 0)); n.ay = turn(cr3(0, 1, 0)); n.az = turn(cr3(0, 0, 1)); }
    else { const Lobe& H = V[L.par]; const Now& h = P[L.par]; V3 b = fwd(H, h, L.c0), e1 = normalize(anyPerp(L.c0)), f1 = fwd(H, h, normalize(L.c0 + e1 * .06f)), f2 = fwd(H, h, normalize(L.c0 + cross(L.c0, e1) * .06f)), up = normalize(cross(f1 - b, f2 - b)); if (dot(up, b - h.c) < 0) up = -up;
      V3 X = normalize(f1 - b), Z = normalize(cross(X, up)); auto w = [&](V3 v) { v = turn(v); return X * v.x + up * v.y + Z * v.z; }; n.ax = w(cr3(1, 0, 0)); n.ay = w(cr3(0, 1, 0)); n.az = w(cr3(0, 0, 1)); n.c = b + up * (n.r.y * mix(-1.1f, L.flat ? .10f : .08f, a)); }
    n.R = length(n.r) * 1.30f * (1 + .3f * fabsf(L.taper)) + (L.flat ? L.ruff * n.r.z * 2.4f : 0.f);
  }
  return P;
}

// How a skin point meets its neighbours. e = gap to the nearest other fold (negative = buried in it).
struct Meet { float e = 1e9f, lift = 0, pinch = 0, m = 1; int j = -1; };
inline Meet meet(const std::vector<Now>& P, int i, V3 p, float crease) {
  const auto& V = lobes(); Meet o; float l4 = 0; const Now& A = P[i];
  for (int j = 0; j < int(V.size()); j++) { if (j == i) continue; const Now& B = P[j]; float m = std::min(A.size, B.size), reach = 1.1f * m + .1f; V3 d = p - (j ? B.c : V3(0.f)); if (dot(d, d) > sq((j ? B.R : 4.3f) + reach)) continue;
    float e = dist(V[j], B, p); if (e < o.e) { o.e = e; o.m = m; o.j = j; } if (e > reach) continue;
    bool nub = V[i].par >= 0 || V[j].par >= 0, big = i && j && !nub && !V[i].flat && !V[j].flat, sig = (i == 1 && j == 2) || (i == 2 && j == 1), soft = big && (V[i].soft || V[j].soft); float set = mix(smoothstep(.10f, .55f, std::min(A.a, B.a)), 1.f, std::max(A.young, B.young)), c = (sig ? .85f + .15f * crease : nub ? .35f * crease + .1f : soft ? .55f * crease : crease) * set, k = m * mix(big ? 1.5f : nub ? 1.45f : 1.05f, sig ? .22f : .34f, c), h = clampf((k - std::max(e, 0.f)) / k);
    l4 += sq(sq(k * h * h * h / 6 * smoothstep(0.f, .08f, std::min(A.a, B.a)))); o.pinch = std::max(o.pinch, c * m * .17f * expf(-std::max(e, 0.f) / (.03f + .045f * m))); }
  o.lift = sqrtf(sqrtf(l4)); return o;
}

// ---- relief of the finished flake, pinned to the material -----------------------------------------------------------------
// Slabs of skin that dried at slightly different tilts: planar faces, with a step or a cleft where two of them meet.
struct Slab { float h, cleft; };
inline Slab slabs(V3 p, float slope, float soft, uint32_t seed) {
  int X = int(floorf(p.x)), Y = int(floorf(p.y)), Z = int(floorf(p.z)); float d[27], h[27], best = 1e9f, next = 1e9f; int n = 0;
  for (int k = -1; k <= 1; k++) for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++, n++) { uint32_t id = hashu(hashu(uint32_t(X + i) * 73856093u ^ uint32_t(Y + j) * 19349663u, seed), uint32_t(Z + k)); V3 o = hash3(id, seed), t = hash3(id, seed + 1) * 2.f - V3(1.f), c(X + i + .1f + .8f * o.x, Y + j + .1f + .8f * o.y, Z + k + .1f + .8f * o.z), v = p - c; d[n] = length(v); h[n] = slope * dot(t, v) + .16f * slope * (hash1(id, seed + 2) - .5f); if (d[n] < best) next = best, best = d[n]; else next = std::min(next, d[n]); }
  float s = 0, w = 0; for (int i = 0; i < 27; i++) { float a = expf(-(d[i] - best) / soft); s += a * h[i]; w += a; } return {s / w, expf(-(next - best) / (1.5f * soft))};
}
struct Pin { V3 q; float room = 9, h = 0, crease = .6f, warm = 0, open = 0, ease = 1; };  // finished position, height (mm outwards), crease strength, cream, burst foam, share of the pinch that fits
inline float creaseAt(V3 q) { return clampf(.62f + .95f * noise(q / 2.7f, 521)); }
inline Pin relief(const std::vector<Now>& F, int i, V3 u, V3 q) {  // F = pose(1)
  const Lobe& L = lobes()[i]; Pin o; o.q = q; o.crease = creaseAt(q); Meet m = meet(F, i, q, o.crease); float H = 0, e = std::max(m.e, 0.f);
  // ragged skin: nubs, rims of petals, and drifting patches near creases. The domes stay taut
  float rim = L.flat ? smoothstep(.66f, .98f, sqrtf(u.x * u.x + u.y * u.y)) * .75f : 0.f, patch = noise(q / 3.1f, 531) + .5f * noise(q / 1.25f, 532), rag = clampf(std::max(L.rag * (.55f + .9f * smoothstep(-.3f, .4f, patch)), rim * (.35f + L.rag)) + .5f * L.rag * smoothstep(.2f, .6f, patch));
  // billows of three sizes: round crowns, drawn-in seams, never evenly spaced
  V3 w = q + V3(noise(q / .95f, 533), noise(q / .95f, 534), noise(q / .95f, 535)) * .42f; Cell c1 = voronoi(w / 1.45f, 1.f, 536), c2 = voronoi((w + V3(3.1f)) / .62f, 1.f, 537); float vary = u01(hashu(c1.id, 5u));
  if (rag > .01f) H += rag * (.19f * (.25f + 1.1f * vary * vary) * (powf(clampf((c1.f2 - c1.f1) * 1.25f + .02f), .62f) - .62f) + .050f * (.3f + .9f * u01(hashu(c2.id, 6u))) * (powf(clampf((c2.f2 - c2.f1) * 1.3f + .02f), .62f) - .62f));
  if (i) { float quiet = i == 1 ? .80f : i == 2 ? .90f : 1.f, S = L.par >= 0 ? .85f : L.flat ? 2.3f : 3.1f; V3 v = q + V3(noise(q / 2.1f, 591), noise(q / 2.1f, 592), noise(q / 2.1f, 593)) * .75f + V3(noise(q / .7f, 594), noise(q / .7f, 595), noise(q / .7f, 596)) * .16f;
    Slab a = slabs(v / S, 1, .060f, 597), b = slabs(v / (S * .46f), 1, .09f, 598); if (L.par < 0 && !L.flat) H += .75f * slabs(v / 6.4f + V3(.4f), 1, .07f, 589).h; float on = clampf(.55f + 1.3f * noise(q / 2.6f, 599)), on2 = smoothstep(-.05f, .45f, noise(q / 2.2f, 600)); H += quiet * S * (.20f * a.h - .050f * on * a.cleft) + quiet * S * .46f * on2 * (.17f * b.h - .035f * b.cleft); o.warm += .30f * quiet * on * a.cleft; }
  // hand-laid folds: one skin slides a little over the other, sharp on one side, falling away softly on the other
  for (const Crease& f : L.folds) { V3 a = normalize(f.a), b = normalize(f.b), n = normalize(cross(a, b)); float A = acosf(clampf(dot(a, b), -1, 1)); V3 t = cross(n, a); float x = atan2f(dot(u, t), dot(u, a)) / A, wob = .07f * noise(V3(x * 3.2f, L.id * 1.7f, f.depth * 40), 541) + .022f * noise(V3(x * 11.f, L.id * 1.7f, f.depth * 40), 542);
    float y = (asinf(clampf(dot(u, n), -1, 1)) + wob) * (L.size + .8f), env = smoothstep(-.10f, .22f, x) * smoothstep(1.06f, .45f, x); if (env <= 0 || fabsf(y) > 3) continue;
    H += f.depth * env * (y > 0 ? .50f * expf(-y / .75f) * smoothstep(0.f, 2.2f * f.width, y) - .85f / (1 + sq(y / f.width)) : -.85f / (1 + sq(y / (2.6f * f.width))) ); o.warm += .55f * env / (1 + sq(y / (2.4f * f.width))); }
  // puckers: short wrinkles that run into a crease at right angles, fading out over the dome
  if (m.j >= 0 && e < 3.2f && L.par < 0 && i) { const Lobe& J = lobes()[m.j]; const Now& N = F[m.j]; float d = .05f; V3 g(dist(J, N, q + V3(d, 0, 0)) - m.e, dist(J, N, q + V3(0, d, 0)) - m.e, dist(J, N, q + V3(0, 0, d)) - m.e), nn = normalize(q - F[i].c), T = cross(nn, g); if (length(T) > 1e-6f) { T = normalize(T);
      float s = dot(q, T), r1 = noise(V3(s / .62f, e * .30f, m.j * 2.7f), 551), r2 = noise(V3(s / .27f, e * .55f, m.j * 2.7f), 552), big = noise(V3(s / 1.9f, e * .2f, m.j * 1.3f), 553); float fade = expf(-e / (.75f + .5f * big)); H += (J.par < 0 ? 1.f : .45f) * (.085f * r1 * fade + .028f * r2 * expf(-e / .4f) + .10f * big * expf(-e / 1.5f)); } }
  // stretch marks along the way the fold grew, and the slight unevenness of a dried skin
  if (i) { float rr = sqrtf(u.x * u.x + u.z * u.z) + 1e-3f, R = std::max(L.r.x, .6f); V3 k(u.x / rr * R, u.y * L.r.y * .22f, u.z / rr * R); H += (.022f * noise(k / .50f, 561 + L.id) + .009f * noise(k / .19f, 562 + L.id)) * smoothstep(.15f, .6f, rr) * (1 - .6f * rag); }
  // fibrous veins: thin raised threads drawn out along the growth, splitting and fading, with finer ones between them
  if (i) { V3 g = normalize(F[i].ay * .9f + normalize(q - F[i].c) * .35f + V3(noise(q / 3.3f, 601), noise(q / 3.3f, 602), noise(q / 3.3f, 603)) * 1.1f), v = q + V3(noise(q / 1.3f, 604), noise(q / 1.3f, 605), noise(q / 1.3f, 606)) * .38f; float al = dot(v, g); V3 k = v - g * (al * .80f);
    float a = 1 - fabsf(noise(k / .92f, 607)) * 7.f, b = 1 - fabsf(noise(k / .40f, 608)) * 5.f, on = smoothstep(-.25f, .35f, noise(q / 1.9f, 609)), on2 = smoothstep(-.15f, .45f, noise(q / 1.4f, 610)); a = std::max(a, 0.f), b = std::max(b, 0.f); H += (1 - .5f * rag) * (.060f * on * a * a * (3 - 2 * a) + .022f * on2 * b * b * (3 - 2 * b)); }
  H += (L.par < 0 && !L.flat ? .13f : .04f) * noise(q / 3.1f, 566) + .050f * noise(q / 1.55f, 563) + .016f * noise(q / .62f, 564) + .006f * noise(q / .24f, 565);
  // burst cells: open bowls with thin walls between, in ragged skin and a few rare spots
  float sp = noise(q / 1.6f, 571) + .5f * noise(q / .55f, 572); o.open = clampf(smoothstep(.50f, .85f, sp + .62f * rag)); if (o.open > 0) { V3 v = q + V3(noise(q / .3f, 573), noise(q / .3f, 574), noise(q / .3f, 575)) * .07f; Cell p = voronoi(v / .27f, 1.f, 576); float pick = u01(hashu(p.id, 3u)); if (pick < .62f) H -= o.open * (.05f + .10f * pick) * smoothstep(.05f, .42f, p.f2 - p.f1); }
  if (i) {  // relief may never turn the skin inside out: it stays within the largest ball that fits under the skin here (thin walls, sharp crests)
    V3 e1 = normalize(anyPerp(u)), e2 = cross(u, e1), n = normalize(cross(fwd(L, F[i], normalize(u + e1 * .01f)) - q, fwd(L, F[i], normalize(u + e2 * .01f)) - q)); float ball = 9; auto see = [&](V3 x) { V3 d = q - x; float a = dot(d, n), l = dot(d, d); if (a > .02f * sqrtf(l) && l > 1e-6f) ball = std::min(ball, l / (2 * a)); return l; };
    for (float d = .014f; d < .6f; d *= 1.9f) for (int j = 0; j < 8; j++) { float a = (j + d) * kTau / 8; see(fwd(L, F[i], normalize(u + e1 * (d * cosf(a)) + e2 * (d * sinf(a))))); }
    V3 s = normalize(V3(u.x, u.y, -u.z)), X = normalize(anyPerp(s)), Y = cross(s, X); float full = sqrtf(see(fwd(L, F[i], s))), far = full * full, sg = u.z < 0 ? 1.f : -1.f;
    for (float d = .22f; d > .02f; d *= .5f) { V3 at = s; for (int j = 0; j < 8; j++) { float a = j * kTau / 8; V3 t = normalize(s + X * (d * cosf(a)) + Y * (d * sinf(a))); if (t.z * sg < 0) t.z = 0, t = normalize(t); float l = see(fwd(L, F[i], t)); if (l < far) far = l, at = t; } s = at; }
    float r = std::min((i == 4 ? .16f : .30f) * full + .02f, (i == 4 ? .20f : .58f) * ball + .003f); o.room = L.flat ? r : std::min(9.f, .58f * ball) / std::max(1 - smoothstep(.6f, 1.4f, .58f * ball), std::min(1.f, ball * .083f)); }
  o.h = H * (i == 0 ? .4f : L.par >= 0 ? std::min(1.f, .45f + L.size * .7f) : 1.f); float hull = std::max(0.f, dist(lobes()[0], F[0], q)); o.warm += .55f * (i ? expf(-hull / 1.6f) : smoothstep(1.5f, -1.5f, q.y)) + L.toast * (.6f + .8f * smoothstep(-.3f, .5f, noise(q / 1.1f, 581))) + .06f * smoothstep(0.f, .6f, noise(q / 2.4f, 582)) + .10f * o.open; if (L.flat && u.z * L.side > 0) o.warm += .22f * (1 - smoothstep(.5f, .85f, sqrtf(u.x * u.x + u.y * u.y)));
  return o;
}
inline const std::vector<Now>& finished() { static const std::vector<Now> F = pose(1); return F; }
inline V3 plain(const std::vector<Now>& P, int i, V3 u) { return i ? fwd(lobes()[i], P[i], u) : u * (sealedRadius(u) + swell(u, P[0].young)); }
inline float height(const Now& N, const Pin& s, const Meet& m) { float open = mix(smoothstep(.05f, .75f, N.a), .36f, N.young); float h = s.h * open - s.ease * m.pinch / std::max(N.k, .05f); if (h < 0) h = -s.room * tanhf(-h / s.room); else if (s.room < 1) h = s.room * tanhf(h / s.room); return m.lift + h * N.k; }

// ---- the skin: built once, moved every frame ------------------------------------------------------------------------------
struct Skin { std::vector<V3> u; std::vector<uint16_t> lobe; std::vector<Pin> pin; std::vector<Tri> tri; std::vector<int> first, calm, ring, ringAt; };  // calm: points whose height is evened out with their ring each frame
inline void refine(int i, std::vector<V3>& U, std::vector<Tri>& T) {  // splits edges until each is short enough where the skin can be seen
  const auto& F = finished(); const Lobe& L = lobes()[i]; Mesh b = makeSphere(1, L.par < 0 ? 3 : 2); U = b.pos; T = b.tri; std::vector<V3> P(U.size()); std::vector<float> want(U.size());
  auto eval = [&](size_t k) { U[k] = normalize(U[k]); P[k] = plain(F, i, U[k]); float e = meet(F, i, P[k], .6f).e, len = i == 0 ? .10f : mix(.068f, .047f, clampf(L.rag * 1.4f + (L.flat ? .4f : 0.f))); want[k] = gDetail * mix(len, i == 0 ? .12f : i == 14 ? .11f : L.par < 0 ? .20f : .50f, smoothstep(-.12f, -.8f, e)); };
  for (size_t k = 0; k < U.size(); k++) eval(k);
  for (int pass = 0; pass < 10; pass++) {
    std::unordered_map<uint64_t, int> mid; mid.reserve(T.size()); size_t n0 = U.size(); auto edge = [&](int a, int c) { uint64_t k = (uint64_t(std::min(a, c)) << 32) | uint32_t(std::max(a, c)); auto it = mid.find(k); if (it != mid.end()) return it->second; int r = -1; if (length(P[a] - P[c]) > 1.35f * std::min(want[a], want[c])) { r = int(U.size()); U.push_back(U[a] + U[c]); P.push_back(V3(0.f)); want.push_back(0); } mid.emplace(k, r); return r; };
    std::vector<Tri> N; N.reserve(T.size() * 2);
    for (Tri t : T) { int e[3] = {edge(t.a, t.b), edge(t.b, t.c), edge(t.c, t.a)}, v[3] = {t.a, t.b, t.c}, c = (e[0] >= 0) + (e[1] >= 0) + (e[2] >= 0);
      if (c == 0) N.push_back(t); else if (c == 3) { N.push_back({v[0], e[0], e[2]}); N.push_back({e[0], v[1], e[1]}); N.push_back({e[2], e[1], v[2]}); N.push_back({e[0], e[1], e[2]}); }
      else if (c == 1) { int k = e[0] >= 0 ? 0 : e[1] >= 0 ? 1 : 2; int A = v[k], B = v[(k + 1) % 3], C = v[(k + 2) % 3]; N.push_back({A, e[k], C}); N.push_back({e[k], B, C}); }
      else { int k = e[0] < 0 ? 0 : e[1] < 0 ? 1 : 2; int A = v[k], B = v[(k + 1) % 3], C = v[(k + 2) % 3], x = e[(k + 1) % 3], y = e[(k + 2) % 3]; N.push_back({y, x, C}); N.push_back({A, B, x}); N.push_back({A, x, y}); } }
    T.swap(N); if (U.size() == n0) break; for (size_t k = n0; k < U.size(); k++) eval(k);
  }
}
inline const Skin& skin() {
  static const Skin S = [] {
    Skin s; int n = int(lobes().size()); std::vector<std::vector<V3>> U(n); std::vector<std::vector<Tri>> T(n); sealedRadius(V3(0, 1, 0)); finished(); parallelFor(n, [&](int i) { refine(i, U[i], T[i]); }, 1);
    for (int i = 0; i < n; i++) { int o = int(s.u.size()); s.first.push_back(o); s.u.insert(s.u.end(), U[i].begin(), U[i].end()); s.lobe.insert(s.lobe.end(), U[i].size(), uint16_t(i)); for (Tri t : T[i]) s.tri.push_back({t.a + o, t.b + o, t.c + o}); }
    s.first.push_back(int(s.u.size())); s.pin.resize(s.u.size()); parallelFor(int(s.u.size()), [&](int k) { int i = s.lobe[k]; s.pin[k] = relief(finished(), i, s.u[k], plain(finished(), i, s.u[k])); }, 512);
    // where a steep step would fold the mesh over itself, ease the relief until every triangle faces outwards again
    const int N = int(s.u.size()); std::vector<V3> P(N), Q(N), O(N, V3(0.f)); parallelFor(N, [&](int k) { P[k] = plain(finished(), s.lobe[k], s.u[k]); }, 1024); for (Tri t : s.tri) { V3 n = cross(P[t.b] - P[t.a], P[t.c] - P[t.a]); O[t.a] += n; O[t.b] += n; O[t.c] += n; } for (V3& n : O) n = normalize(n);
    std::vector<Meet> M(N); parallelFor(N, [&](int k) { M[k] = meet(finished(), s.lobe[k], P[k], s.pin[k].crease); }, 512); std::vector<float> sum(N), cnt(N);
    for (int it = 0; it < 26; it++) { parallelFor(N, [&](int k) { Q[k] = P[k] + O[k] * height(finished()[s.lobe[k]], s.pin[k], M[k]); }, 4096); std::vector<char> bad(N, 0); int nb = 0; for (Tri t : s.tri) if (dot(normalize(cross(Q[t.b] - Q[t.a], Q[t.c] - Q[t.a])), normalize(O[t.a] + O[t.b] + O[t.c])) < .12f) bad[t.a] = bad[t.b] = bad[t.c] = 1, nb += std::min(M[t.a].e, std::min(M[t.b].e, M[t.c].e)) > .03f;
      gFolded = nb; if (it == 25) { std::vector<char> grow = bad; for (Tri t : s.tri) if (bad[t.a] || bad[t.b] || bad[t.c]) grow[t.a] = grow[t.b] = grow[t.c] = 1; std::vector<int> at(N, -1); for (int k = 0; k < N; k++) if (grow[k]) at[k] = int(s.calm.size()), s.calm.push_back(k); std::vector<std::vector<int>> R(s.calm.size()); for (Tri t : s.tri) { int v[3] = {t.a, t.b, t.c}; for (int j = 0; j < 3; j++) if (at[v[j]] >= 0) R[at[v[j]]].push_back(v[(j + 1) % 3]); } for (auto& q : R) { s.ringAt.push_back(int(s.ring.size())); s.ring.insert(s.ring.end(), q.begin(), q.end()); } s.ringAt.push_back(int(s.ring.size())); }
      if (!nb) break; if (it >= 5) { std::vector<char> g = bad; for (Tri t : s.tri) if (bad[t.a] || bad[t.b] || bad[t.c]) g[t.a] = g[t.b] = g[t.c] = 1; bad.swap(g); }
      std::fill(sum.begin(), sum.end(), 0.f); std::fill(cnt.begin(), cnt.end(), 0.f); for (Tri t : s.tri) { float h[3] = {s.pin[t.a].h, s.pin[t.b].h, s.pin[t.c].h}; int v[3] = {t.a, t.b, t.c}; for (int j = 0; j < 3; j++) sum[v[j]] += h[(j + 1) % 3] + h[(j + 2) % 3], cnt[v[j]] += 2; } for (int k = 0; k < N; k++) if (bad[k]) s.pin[k].h = (it < 5 ? 1.f : .80f) * (.3f * s.pin[k].h + .7f * sum[k] / cnt[k]), s.pin[k].ease *= it < 5 ? 1.f : .85f; }  // first even it out, then let it sink back to the smooth fold
    return s;
  }(); return S;
}
}  // namespace starch

inline Mats addMats(Scene& s) {
  Mat m; m.name = "popped starch"; m.color = V3(.955f, .940f, .905f); m.rough = .52f; m.ior = 1.42f; m.spec = .55f; m.sss = .85f; m.sssRadius = V3(.29f, .235f, .165f); m.sheen = .05f; m.sheenColor = V3(1.f, .98f, .94f);
  Detail a; a.pat = Pat::Bumps; a.size = V3(.075f); a.warp = .35f; a.bump = .0045f; a.seed = 11; m.add(a);                                        // closed foam cells under the skin
  Detail b; b.pat = Pat::Bumps; b.size = V3(.115f, .10f, .115f); b.warp = .5f; b.lo = .35f; b.hi = 1; b.bump = -.020f; b.rough = .15f; b.useW = true; b.seed = 12; m.add(b);  // broken ones
  Detail c; c.pat = Pat::Fbm; c.size = V3(.22f); c.octaves = 4; c.bump = .010f; c.rough = .12f; c.seed = 13; m.add(c);                             // leathery micro-crumple
  Detail d; d.pat = Pat::Ridged; d.size = V3(.24f, .70f, .24f); d.octaves = 3; d.warp = .7f; d.lo = .60f; d.hi = 1; d.bump = .015f; d.seed = 14; m.add(d);     // drawn threads of dried starch
  Detail e; e.pat = Pat::Fbm; e.size = V3(.85f); e.octaves = 2; e.warp = .5f; e.bump = .035f; e.seed = 15; m.add(e);                              // broad soft puckers
  return {s.mat(m)};
}
inline Mesh starchMesh(const Starch& st) {
  using namespace starch; const Skin& S = skin(); const std::vector<Now> P = pose(st.grow); const int n = int(S.u.size()); Mesh m; m.pos.resize(n); m.tri = S.tri; m.tex.resize(n); m.col.resize(n); m.w.resize(n);
  parallelFor(n, [&](int k) { m.pos[k] = plain(P, S.lobe[k], S.u[k]); }, 1024); m.computeNormals(); std::vector<float> H(n);
  parallelFor(n, [&](int k) { int i = S.lobe[k]; const Pin& s = S.pin[k]; Meet q = meet(P, i, m.pos[k], s.crease); H[k] = height(P[i], s, q); m.tex[k] = s.q; m.w[k] = s.open;
    float pin = expf(-std::max(q.e, 0.f) / (.07f + .13f * q.m)) * smoothstep(.1f, .8f, q.m); m.col[k] = mix(V3(1.f), V3(.985f, .850f, .54f), clampf(.60f * pin + s.warm)); }, 512);
  std::vector<float> E(S.calm.size()); for (int it = 0; it < 10; it++) { for (size_t c = 0; c < S.calm.size(); c++) { float a = 0; int b = S.ringAt[c], e = S.ringAt[c + 1]; for (int j = b; j < e; j++) a += H[S.ring[j]]; E[c] = mix(H[S.calm[c]], a / std::max(1, e - b), .8f); } for (size_t c = 0; c < S.calm.size(); c++) H[S.calm[c]] = E[c]; }
  parallelFor(n, [&](int k) { m.pos[k] += m.nrm[k] * H[k]; }, 4096); m.computeNormals(); return m;
}
inline void add(Scene& s, const Starch& st, const Mats& m) { s.add(starchMesh(st), m.starch, st.body); }

// Each kernel direction belongs to one point of one fold for good, so the result is continuous in grow. It starts on the sealed kernel
// starch, slides over to its fold as that comes out, and rides just above a neighbour that presses over its edge. A point that ends up
// deep between two folds stays there: a hull shard is swallowed, never thrown to another fold.
inline Surf surface(const Starch& st, V3 dir) {
  using namespace starch; const auto& V = lobes(); static thread_local float key = -1; static thread_local std::vector<Now> P; if (key != st.grow || P.empty()) { P = pose(st.grow); key = st.grow; }
  dir = normalize(dir); auto skinAt = [&](int i, V3 u, V3& q, V3& n) { V3 e1 = normalize(anyPerp(u)), e2 = cross(u, e1); const float h = .02f; V3 a = plain(P, i, u); n = normalize(cross(plain(P, i, normalize(u + e1 * h)) - a, plain(P, i, normalize(u + e2 * h)) - a)); Pin s = relief(finished(), i, u, plain(finished(), i, u)); Meet m = meet(P, i, a, s.crease); q = a + n * height(P[i], s, m); return m.e; };
  V3 k, kn; skinAt(0, dir, k, kn); const float g = clampf(st.grow), up = smoothstep(-1.0f, -.2f, k.y) * smoothstep(0.f, .06f, g); if (up <= 0) return {st.body.point(k), st.body.normal(kn)};
  int b = -1; float best = 1e9f, ang = 0; for (int i = 1; i < int(V.size()); i++) if (V[i].par < 0 && length(V[i].seed) > 0) { float a = acosf(clampf(dot(dir, V[i].seed), -1, 1)), w = a / (V[i].flat ? .8f : 1.f); if (w < best) best = w, b = i, ang = a; }
  const Lobe& L = V[b]; const Now& F = finished()[b]; V3 t = dir - L.seed * dot(dir, L.seed), f = L.face, x(dot(t, F.ax), dot(t, F.ay), dot(t, F.az)); x = x - f * dot(x, f); x = length(x) > 1e-5f ? normalize(x) : anyPerp(f); float psi = std::min(ang * L.spread, 2.3f);
  V3 q, n; float e = skinAt(b, normalize(f * cosf(psi) + x * sinf(psi)), q, n), out = smoothstep(-1.3f, .05f, dist(V[0], P[0], q)) * up, sunk = std::max(-e, 0.f); q += n * (sunk * smoothstep(1.3f, .45f, sunk));
  return {st.body.point(mix(k, q, out)), st.body.normal(normalize(mix(kn, n, out) + n * 1e-3f))};
}
}  // namespace corn
