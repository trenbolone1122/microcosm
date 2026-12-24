// Shot 04 - POPCORN.  One kernel falls into hot oil and settles; one hard cut; the same kernel heats, tears at the crown and pops.
//   f0-119   shot A, 4x slow : drop, splash, bounce, settle              (locked camera)
//   f120-182 shot B, 40x slow: hot, trembling, pressure                  (locked camera, no zoom)
//   f183-569                 : crown tears, starch folds out, the flake kicks off the pan, tumbles, lands, settles
// What is physics and what is not: the kernel / flake is a rigid body whose shape grows. Gravity, inertia from its current shape,
// contact, friction and restitution are integrated in real seconds; growth moves its surface against the pan. The push of the first
// starch lobe ("leg") is a set impulse, sized after the few-mm hops seen in high-speed footage. How the starch unfolds is directed
// from reference footage (corn_starch.h), not a foam simulation.
#include "corn_types.h"
#if __has_include("corn_pan.h")
#include "corn_pan.h"
#define HAVE_PAN 1
#endif
#if __has_include("corn_hull.h")
#include "corn_hull.h"
#define HAVE_HULL 1
#endif
#if __has_include("corn_starch.h")
#include "corn_starch.h"
#define HAVE_STARCH 1
#endif

#if !defined(CORN_BAKE) && __has_include("popcorn_track.h")
#include "popcorn_track.h"      // the simulated motion, stored so that every build plays the same throw (written by micro/tools/bake_popcorn.cpp)
#define HAVE_TRACK 1
#endif

namespace corn {
// ---- stand-ins until the real parts are in ------------------------------------------------------
#ifndef HAVE_HULL
inline float kernelRadius(V3 d) { return 1.f / std::sqrt(sq(d.x / 3.5f) + sq(d.y / 4.1f) + sq(d.z / 2.3f)); }
inline void addHull(Scene& s, const Xf& body, const HullState&, const SurfFn&, float = -1) {
  Mat m; m.name = "stand-in kernel"; m.color = srgb(.86f, .55f, .16f); m.rough = .3f; m.coat = .5f;
  Mesh k = makeSphere(1, 5); for (V3& p : k.pos) p = p * kernelRadius(p); k.nrm.clear(); s.add(std::move(k), s.mat(m), body);
}
#endif
#ifndef HAVE_STARCH
struct Starch { float grow = 0, t = 0; Xf body; };
struct Mats { int starch; };
inline Mats addMats(Scene& s) { Mat m; m.name = "stand-in starch"; m.color = srgb(.95f, .93f, .86f); m.rough = .6f; return {s.mat(m)}; }
inline Surf surface(const Starch& p, V3 d) {
  float up = smoothstep(-.35f, .25f, d.y), b = noise(d * 2.1f + 3.f, 5u), R = mix(3.6f, 10.5f + 3.f * b, up * p.grow);
  R = std::max(R * up * smoothstep(0.f, .06f, p.grow), kernelRadius(d) - .12f);
  return {p.body.point(d * R + V3(0, 3.5f, 0) * (p.grow * up)), p.body.normal(d)};
}
inline void add(Scene& s, const Starch& p, const Mats& m) {
  Mesh k = makeSphere(1, 6); parallelFor(int(k.pos.size()), [&](int i) { k.pos[i] = surface(p, normalize(k.pos[i])).p; }); k.nrm.clear(); s.add(std::move(k), m.starch);
}
#endif
#ifndef HAVE_PAN
inline void addPan(Scene& s, const PanState&) { Mat m = metalMat(V3(.30f, .29f, .28f), .28f); s.add(makeFrustum(105, 105, 1.f, 256), s.mat(m), move(V3(0, -1, 65))); }
#endif

namespace {
// ---- time ---------------------------------------------------------------------------------------
constexpr float T_CUT = 2.f, T_POP = 183.f / 60.f, T_OPEN = 9.2f, RATE_A = .25f, RATE_B = .025f;
Clock clockAt(float t) { return t < T_CUT ? Clock{t, t * RATE_A, RATE_A, false} : Clock{t, (t - T_CUT) * RATE_B, RATE_B, true}; }
float growAt(float t) {                                          // fast break, then a long unfolding that is still visible late in the shot
  float u = clampf((t - T_POP) / (T_OPEN - T_POP)), a = .012f;
  float v = clampf((u < a ? u * u / (2 * a) : u - .5f * a) / (1.f - .5f * a));   // starts from rest within ~4 frames
  return clampf(1.f - .78f * std::pow(1.f - v, 3.4f) - .22f * std::pow(1.f - v, 1.7f));
}
float heatAt(float t) { return t < T_CUT ? 0.f : .72f + .28f * smoothstep(T_CUT, T_POP, t); }

// ---- rigid body ---------------------------------------------------------------------------------
struct Quat { float w = 1, x = 0, y = 0, z = 0; };
Quat mul(Quat a, Quat b) { return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w}; }
Quat norm(Quat q) { float l = 1.f / std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z); return {q.w * l, q.x * l, q.y * l, q.z * l}; }
Quat about(V3 ax, float a) { ax = normalize(ax); float s = std::sin(a / 2); return {std::cos(a / 2), ax.x * s, ax.y * s, ax.z * s}; }
Xf toXf(Quat q, V3 o) {
  Xf m; m.o = o;
  m.x = {1 - 2 * (q.y * q.y + q.z * q.z), 2 * (q.x * q.y + q.w * q.z), 2 * (q.x * q.z - q.w * q.y)};
  m.y = {2 * (q.x * q.y - q.w * q.z), 1 - 2 * (q.x * q.x + q.z * q.z), 2 * (q.y * q.z + q.w * q.x)};
  m.z = {2 * (q.x * q.z + q.w * q.y), 2 * (q.y * q.z - q.w * q.x), 1 - 2 * (q.x * q.x + q.y * q.y)};
  return m;
}
Quat slerp(Quat a, Quat b, float t) { float d = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z, s = d < 0 ? -1.f : 1.f; return norm({mix(a.w, s * b.w, t), mix(a.x, s * b.x, t), mix(a.y, s * b.y, t), mix(a.z, s * b.z, t)}); }
V3 back(const Xf& R, V3 v) { return {dot(R.x, v), dot(R.y, v), dot(R.z, v)}; }                // world -> body, rotation only

V3 fibDir(int i, int n) { float z = 1 - 2 * (i + .5f) / n, a = i * 2.39996323f, r = std::sqrt(1 - z * z); return {r * std::cos(a), z, r * std::sin(a)}; }

// The body's outline over its growth: contact points, centre of mass and inertia per unit mass, in the kernel frame.
struct Shape {
  static constexpr int KN = 700, SN = 2000, G = 72;
  std::vector<V3> hull;                                   // closed kernel
  std::vector<uint8_t> cup;                               // hull points that never leave the body
  std::vector<std::vector<V3>> st;                        // starch at grow = g/G
  std::vector<V3> cm, in;                                 // centre of mass, diagonal inertia / mass
  Shape() {
    for (int i = 0; i < KN; i++) { V3 d = fibDir(i, KN), p = d * kernelRadius(d); hull.push_back(p); cup.push_back(p.y < -1.3f); }
    V3 c0(0.f), q0(0.f); { double vol = 0; for (V3 p : hull) { float l = length(p), w = l * l * l; vol += w; c0 += p * (.75f * w); q0 += p * p * (.6f * w); } c0 = c0 * float(1 / vol); q0 = q0 * float(1 / vol) - c0 * c0; }
    st.resize(G + 1); cm.resize(G + 1); in.resize(G + 1);
    parallelFor(G + 1, [&](int g) {
      Starch S; S.grow = float(g) / G; S.t = T_POP + S.grow * (T_OPEN - T_POP);
      st[g].resize(SN); for (int i = 0; i < SN; i++) st[g][i] = surface(S, fibDir(i, SN)).p;
      V3 c(0.f), q(0.f); double vol = 0;                  // volume moments from cones over the sample directions
      V3 o(0.f); for (V3 p : st[g]) o += p * (1.f / SN);
      for (V3 p : st[g]) { V3 r = p - o; float l = length(r), w = l * l * l; vol += w; c += r * (.75f * w); q += r * r * (.6f * w); }
      c = c * float(1 / vol); q = q * float(1 / vol) - c * c; const float b = clampf(g / 6.f);            // closed: the kernel itself, whatever the starch file does
      cm[g] = mix(c0, o + c, b); q = mix(q0, q, b); in[g] = {q.y + q.z, q.x + q.z, q.x + q.y};
    }, 1);
  }
  V3 lerp(const std::vector<V3>& v, float g) const { float x = clampf(g) * G; int i = std::min(int(x), G - 1); return mix(v[i], v[i + 1], x - i); }
};
const Shape& shape() { static const Shape s; return s; }

struct Pose { V3 com, v, w; Quat q; };
struct Track { std::vector<Pose> p; std::vector<Hit> hits; float dt = 1e-4f;
  Pose at(float now) const { float x = clampf(now / dt, 0.f, float(p.size() - 1)); int i = std::min(int(x), int(p.size()) - 2); float f = x - i; const Pose &a = p[i], &b = p[i + 1]; return {mix(a.com, b.com, f), mix(a.v, b.v, f), mix(a.w, b.w, f), slerp(a.q, b.q, f)}; } };

constexpr float GRAV = 9810.f, OIL = 1.f;                  // mm/s^2, mm
struct Kick { float v = 173.0f, ox = -0.293f, oz = 0.407f, g = 0.1002f; };  // mm/s the first lobe gives the flake, where it pushes, when it lets go

// Integrate real seconds [0, T]. `t0` maps to screen time for growth; popB: this is the pop shot.
Track simulate(Pose s, float T, bool popB, Kick K0 = {}) {
  const Shape& S = shape(); Track tr; const float h = 2e-5f; const int keep = int(tr.dt / h + .5f); float air = 1; bool kicked = false;
  bool dipped = false;
  for (int k = 0; k * h <= T + tr.dt * 2; k++) {
    if (k % keep == 0) tr.p.push_back(s);
    const float now = k * h, t = popB ? T_CUT + now / RATE_B : 0, g = popB ? growAt(t) : 0.f, g1 = popB ? growAt(t + h / RATE_B) : 0.f;
    const V3 cm = S.lerp(S.cm, g), I = S.lerp(S.in, g); const Xf R = toXf(s.q, V3(0.f));
    s.v.y -= GRAV * h;
    { V3 L = back(R, s.w); V3 a = cross(L, I * L) / I; s.w -= R.vec(a) * h; }                                    // gyroscopic term
    if (popB && t < T_POP) {                                                                                     // vapour bubbles leaving from under the hull
      int b = int(now / .0021f); float ph = now / .0021f - b; V3 j = hash3(b, 411) - .5f;
      float a = 5.5f * smoothstep(T_CUT, T_POP, t) * std::sin(kPi * ph); s.w += V3(j.x, .15f * j.y, j.z) * (a * h / .0021f * 40.f);
    }
    // contact points: position and velocity relative to the centre of mass, growth included
    struct P { V3 r, u; float y; }; P c[24]; int n = 0; float low = 1e9f; int wet = 0;
    auto feed = [&](V3 local, V3 next, float pad) {
      V3 r = R.vec(local - cm); float y = s.com.y + r.y - pad; if (y < OIL) wet++; low = std::min(low, y); if (y > .02f) return;
      V3 u = R.vec(next - local - (S.lerp(S.cm, g1) - cm)) / h; P q{r - V3(0, pad, 0), u, y};
      if (n < 24) c[n++] = q; else { int m = 0; for (int i = 1; i < 24; i++) if (c[i].y > c[m].y) m = i; if (q.y < c[m].y) c[m] = q; }
    };
    for (int i = 0; i < S.KN; i++) if (g < .02f || S.cup[i]) feed(S.hull[i], S.hull[i], 0.f);
    if (g > 0) { float x = g * S.G, x1 = g1 * S.G; int a = std::min(int(x), S.G - 1), b = std::min(int(x1), S.G - 1);
      for (int i = 0; i < S.SN; i++) feed(mix(S.st[a][i], S.st[a + 1][i], x - a), mix(S.st[b][i], S.st[b + 1][i], x1 - b), .06f); }
    auto invI = [&](V3 v) { return R.vec(back(R, v) / I); };
    if (n && air > .003f) { float dn = -s.v.y; if (dn > 25.f) tr.hits.push_back({now, V3(s.com.x, 0, s.com.z), dn}); }
    if (dipped && !wet && s.v.y > 25.f) tr.hits.push_back({now, V3(s.com.x, 0, s.com.z), -s.v.y});          // leaves the oil: pulls it up
    dipped = wet > 0;
    const float e0 = popB && g > .05f ? .12f : .32f, mu = .14f; float bounce[24];
    for (int i = 0; i < n; i++) { float vn = (s.v + cross(s.w, c[i].r) + c[i].u).y; bounce[i] = vn < -60.f ? -e0 * vn : 0.f; }
    float acc[24] = {}; V3 at[24]; for (V3& a : at) a = V3(0.f);
    for (int it = 0; it < 12 && n; it++) for (int i = 0; i < n; i++) {
      V3 r = c[i].r, vv = s.v + cross(s.w, r) + c[i].u; const V3 up(0, 1, 0);
      float want = bounce[i] + std::min(std::max(0.f, -c[i].y - .01f) * 400.f, 60.f), K = 1.f + dot(cross(invI(cross(r, up)), r), up);
      float j = (want - vv.y) / K, old = acc[i]; acc[i] = std::max(0.f, old + j); j = acc[i] - old; s.v += up * j; s.w += invI(cross(r, up)) * j;
      vv = s.v + cross(s.w, r) + c[i].u; V3 vt(vv.x, 0, vv.z); float l = length(vt); if (l < 1e-4f) continue; V3 d = vt / l;
      float Kt = 1.f + dot(cross(invI(cross(r, d)), r), d); V3 o = at[i], nw = o - d * (l / Kt); float m = length(nw), mx_ = mu * acc[i]; if (m > mx_) nw = nw * (mx_ / std::max(m, 1e-9f));
      at[i] = nw; V3 dj = nw - o; s.v += dj; s.w += invI(cross(r, dj));
    }
    if (popB && !kicked && g > K0.g && low < .3f) {                                                             // the starch leg lets go of the pan
      kicked = true; V3 foot(0.f); float ws = 0; for (int i = 0; i < n; i++) { foot += c[i].r; ws++; } foot = ws ? foot / ws : V3(0, -s.com.y, 0);
      V3 J = V3(.10f, 1.f, .05f) * K0.v; s.v += J; s.w += invI(cross(foot + V3(K0.ox, 0, K0.oz), J));
    }
    if (wet) { float f = std::min(1.f, wet / 60.f), d = popB ? 9.f : 14.f; s.v = s.v * (1.f - d * .5f * f * h); s.w = s.w * (1.f - d * 1.6f * f * h); }   // oil drag
    air = n ? 0.f : air + h;
    if (g1 > g) s.w = R.vec(back(R, s.w) * I / S.lerp(S.in, g1));                                                // angular momentum is kept while the flake opens
    s.com += s.v * h; { float a = length(s.w); if (a > 1e-5f) s.q = norm(mul(about(s.w, a * h), s.q)); }
  }
  return tr;
}

// Shot A starts at the top of the frame and is turned about the vertical so the settled crown points right and slightly to camera.
struct Story { Track a, b;
#ifdef HAVE_TRACK
  template <size_t N, size_t H> static void load(Track& t, float dt, const float (&v)[N][7], const float (&h)[H][5]) {
    t.dt = dt; for (auto& r : v) { Pose p; p.com = {r[0], r[1], r[2]}; p.v = p.w = V3(0.f); p.q = {r[3], r[4], r[5], r[6]}; t.p.push_back(p); }
    for (auto& r : h) if (r[4] != 0) t.hits.push_back({r[0], V3(r[1], r[2], r[3]), r[4]});
  }
  Story() { load(a, track::DT, track::A, track::HA); load(b, track::DT, track::B, track::HB); }
#else
  Story() {
    const Shape& S = shape(); Pose p; p.com = V3(0, 42.5f, 0); p.v = V3(5.89f, -60.f, 5.23f); p.w = V3(-9.983f, -3.570f, -6.903f);      // picked from 420 throws: strikes, turns over in a 7 mm bounce, lies down
    p.q = norm(Quat{.49725f, -.84147f, .18197f, .10753f});
    a = simulate(p, T_CUT * RATE_A, false);
    const Pose& e = a.p.back(); V3 y = toXf(e.q, V3(0.f)).y; float turn = std::atan2(-y.z, y.x) - std::atan2(-.70f, .71f); Quat Q = about(V3(0, 1, 0), -turn);
    V3 end = e.com; Xf RQ = toXf(Q, V3(0.f));
    auto fix = [&](V3 x) { return RQ.vec(x - V3(end.x, 0, end.z)); };                                           // and slid so it ends at the origin
    for (Pose& k : a.p) { k.com = fix(k.com); k.v = RQ.vec(k.v); k.w = RQ.vec(k.w); k.q = norm(mul(Q, k.q)); }
    for (Hit& x : a.hits) x.pos = fix(x.pos);
    Pose st = a.at(T_CUT * RATE_A); st.v = V3(0.f); st.w = V3(0.f); (void)S;
    b = simulate(st, (9.6f - T_CUT) * RATE_B, true);
  }
#endif
};
const Story& story() { static const Story s; return s; }

Xf bodyAt(float t) {
  const Clock c = clockAt(t); const Pose p = (c.close ? story().b : story().a).at(c.now); Xf R = toXf(p.q, V3(0.f));
  R.o = p.com - R.vec(shape().lerp(shape().cm, c.close ? growAt(t) : 0.f)); return R;
}
std::vector<Touch> touchAt(float t, const Xf& B) {
  const Shape& S = shape(); const float g = t < T_CUT ? 0.f : growAt(t); V3 c(0.f); int n = 0; std::vector<V3> w;
  auto in = [&](V3 l) { V3 p = B.point(l); if (p.y < OIL) { w.push_back(p); c += p; n++; } };
  for (int i = 0; i < S.KN; i++) if (g < .02f || S.cup[i]) in(S.hull[i]);
  if (g > 0) for (int i = 0; i < S.SN; i++) in(S.lerp({S.st[std::min(int(g * S.G), S.G - 1)][i], S.st[std::min(int(g * S.G), S.G - 1) + 1][i]}, 0.f));
  if (!n) return {}; c = c / float(n); c.y = 0; float low = OIL; for (V3 p : w) low = std::min(low, p.y);
  Touch T; T.pos = c; const float hold = smoothstep(0.f, .4f, OIL - low); T.radius = 0;                  // lets go smoothly as the body lifts out
  for (int k = 0; k < 48; k++) {                                                                          // where the skin cuts the oil surface
    const float a = k * kTau / 48; const V3 d(std::cos(a), 0, std::sin(a)); float r = 0;
    for (float x = 7.f; x > 0; x -= .1f) if (kernelSdf(back(B, V3(c.x, OIL, c.z) + d * x - B.o)) < 0) { r = x; break; }
    if (g > 0) for (V3 p : w) { V3 q(p.x - c.x, 0, p.z - c.z); float l = length(q), al = dot(q, d) / std::max(l, 1e-4f); if (al > .96f) r = std::max(r, l * smoothstep(.96f, .99f, al)); }
    T.rim[k] = std::max(r, .05f);
  }
  for (int it = 0; it < 2; it++) { auto q = T.rim; for (int k = 0; k < 48; k++) T.rim[k] = .5f * q[k] + .25f * (q[(k + 1) % 48] + q[(k + 47) % 48]); }
  for (float& r : T.rim) { r *= hold; T.radius += r / 48; }
  return {T};
}
// every period the body stands in the oil, for bubbles that stay where they formed
std::vector<Stand> findStands(bool close) {
  std::vector<Stand> o; const float t0 = close ? T_CUT : 0.f, t1 = close ? 9.55f : T_CUT - 1e-3f, rate = close ? RATE_B : RATE_A; float from = -1; bool in = false;
  auto shut = [&](float to) { const float m = .5f * (std::max(from, 0.f) + to) / rate + t0; auto q = touchAt(m, bodyAt(m)); if (!q.empty() && to - from > .002f) o.push_back({from, to, q[0]}); };
  for (float t = t0; t < t1; t += 1.f / 60) { const bool w = !touchAt(t, bodyAt(t)).empty(); const float now = (t - t0) * rate; if (w && !in) from = t == t0 ? -1.f : now; if (!w && in) shut(now); in = w; }
  if (in) shut((t1 - t0) * rate);
  return o;
}
const std::vector<Stand>& stands(bool close) { static const std::vector<Stand> A = findStands(false), B = findStands(true); return close ? B : A; }

// ---- steam: puffs of condensing vapour. Real speeds: a jet that air stops within ~1 cm, then slow buoyant wisps ---------------
void addSteam(Scene& s, float t) {
  if (t < T_CUT || s.shutterPass) return;
  struct Puff { V3 c; float r, d; }; std::vector<Puff> pf; const Clock c = clockAt(t);
  const int N = 420, J = 360;                                                                                 // J: the jet through the tear; the rest: wisps off the hot skin
  for (int i = 0; i < N; i++) {
    const V3 h = hash3(i, 611), j = hash3(i, 612); const bool jet = i < J; const float u = h.x * h.x, tb = jet ? T_POP - .02f + 3.8f * u : T_CUT - 3.f + 10.f * h.x, age = (t - tb) * RATE_B; if (age <= 0) continue;
    const Xf B = bodyAt(std::max(tb, T_CUT)); const float gb = tb > T_CUT ? growAt(tb) : 0.f;
    const V3 o = jet ? B.point(V3((j.x - .5f) * 2.6f, 3.5f + 7.f * gb, (j.z - .35f) * 1.4f)) : V3((j.x - .5f) * 7.f, 1.2f, (j.z - .5f) * 5.f);
    const float fan = jet ? std::floor(h.y * 5) / 5 : 0;                                                      // a torn edge splits the jet into a few narrow streams
    const V3 dir = jet ? normalize(B.vec(V3((fan - .4f) * 1.5f + (j.y - .5f) * .16f, 1.f, .15f + .75f * std::sin(fan * 23.f) + (h.z - .5f) * .16f))) : V3(0, 1, 0);
    const float v0 = jet ? mix(1900.f, 260.f, std::sqrt(u)) * mix(.35f, 1.15f, sq(h.z)) * (.45f + .75f * std::fabs(std::sin(fan * 31.f + 1.f))) : 0.f, k = 120.f, go = v0 / k * (1.f - std::exp(-k * age));      // air stops a small parcel of vapour within ~1 cm
    V3 p = o + dir * go + V3(0, 1, 0) * (330.f * age * (1.f - std::exp(-age / .012f)));                          // then it rises
    p += V3(noise(p * .22f + 3.f, 71u), .3f * noise(p * .22f + 9.f, 72u), noise(p * .22f + 20.f, 73u)) * std::min(2.6f, 60.f * age);
    const float r = (jet ? .16f + .085f * go : .7f) + std::sqrt(2.f * (jet ? 22.f : 35.f) * age), m = jet ? .055f * (1.f - .4f * u) : .16f;
    pf.push_back({p, r, m / (r * r * r) * std::exp(-age / (jet ? .026f : .06f)) * smoothstep(0.f, .0012f, age) * 1.5f});
  }
  if (pf.empty()) return;
  Volume v; v.nx = 168; v.ny = 116; v.nz = 100; v.lo = V3(-28, 1.1f, -20); v.hi = V3(28, 38, 14); v.albedo = V3(.995f); v.g = .55f; v.scatter.assign(size_t(v.nx) * v.ny * v.nz, 0.f);
  const V3 st = (v.hi - v.lo) / V3(float(v.nx), float(v.ny), float(v.nz)); const float up = 170.f * c.now;               // the pattern climbs with the vapour
  parallelFor(v.nz, [&](int z) { for (const Puff& q : pf) { const float wz = v.lo.z + (z + .5f) * st.z - q.c.z, R = 2.3f * q.r; if (std::fabs(wz) > R) continue;
    int y0 = std::max(0, int((q.c.y - R - v.lo.y) / st.y)), y1 = std::min(v.ny - 1, int((q.c.y + R - v.lo.y) / st.y)), x0 = std::max(0, int((q.c.x - R - v.lo.x) / st.x)), x1 = std::min(v.nx - 1, int((q.c.x + R - v.lo.x) / st.x));
    for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++) { V3 d(v.lo.x + (x + .5f) * st.x - q.c.x, v.lo.y + (y + .5f) * st.y - q.c.y, wz); v.scatter[x + size_t(v.nx) * (y + size_t(v.ny) * z)] += q.d * std::exp(-length2(d) / (q.r * q.r) * 1.2f); } } }, 1);
  parallelFor(v.nz, [&](int z) { for (int y = 0; y < v.ny; y++) for (int x = 0; x < v.nx; x++) { float& d = v.scatter[x + size_t(v.nx) * (y + size_t(v.ny) * z)]; if (d < 2e-5f) { d = 0; continue; }
    V3 p = v.lo + st * V3(x + .5f, y + .5f, z + .5f); V3 q = p * V3(.20f, .10f, .20f) - V3(0, up * .10f, 0);               // threads: thin curved sheets, drawn out upwards, clear air between
    q += V3(noise(q * 1.7f + 5.f, 82u), .5f * noise(q * 1.7f + 11.f, 83u), noise(q * 1.7f + 17.f, 84u)) * .75f;
    const float r1 = 1.f - std::fabs(noise(q * 1.5f, 85u)) * 2.2f, r2 = 1.f - std::fabs(noise(q * 3.3f + 7.f, 86u)) * 2.0f, w = sq(clampf(r1)) * .75f + sq(clampf(r2)) * .35f;
    const float ed = std::min({float(x), float(v.nx - 1 - x), float(y) + 6.f, float(v.ny - 1 - y), float(z), float(v.nz - 1 - z)}) / 14.f;
    d = .05f * (1.f - std::exp(-d / .05f)) * mix(.06f, 1.9f, w) * smoothstep(0.f, 1.f, ed); } }, 1);
  s.volumes.push_back(std::move(v));
}

void look(Scene& s, float t) {
  Camera& c = s.cam; const bool close = t >= T_CUT; const float el = (close ? 18.f : 14.f) * kPi / 180, d = close ? 110.f : 200.f;
  c.target = V3(0, close ? 7.4f : 17.f, 0); c.pos = c.target + V3(0, std::sin(el), std::cos(el)) * d; c.vfov = 2 * std::atan((close ? 15.f : 24.f) / d) * 180 / kPi;
  c.focusOn(V3(0, close ? 5.f : 3.f, close ? 2.f : 1.f)); c.aperture = close ? 1.3f : 2.2f;
  s.softbox(V3(-95, 150, -95), V3(0, 6, 0), 130, 90, V3(15.f, 14.4f, 13.6f), .35f);       // key, high back left
  s.softbox(V3(25, 150, 175), V3(0, 14, -30), 210, 80, V3(3.4f, 3.25f, 3.05f), .7f);      // overhead front: gives the wall of the pan its sheen
  s.softbox(V3(120, 80, 110), V3(0, 6, 0), 110, 110, V3(2.6f, 2.2f, 1.8f), .5f);          // warm fill, front right
  s.softbox(V3(-130, 60, 90), V3(0, 6, 0), 60, 120, V3(1.2f, 1.35f, 1.6f), .5f);          // faint cool side
  s.env.top = V3(.20f, .20f, .21f); s.env.horizon = V3(.10f, .09f, .085f); s.env.bottom = V3(.03f, .027f, .024f);
  s.env.bgCenter = V3(.075f, .060f, .050f); s.env.bgEdge = V3(.012f, .010f, .009f); s.env.bgRadius = .9f;
  s.post.contrast = 1.04f; s.post.bloom = .03f; s.post.vignette = .18f;
}
}  // namespace
}  // namespace corn

void build_popcorn(Scene& s, float t) {
  using namespace corn;
  look(s, t);
  const Clock c = clockAt(t); const Xf B = bodyAt(t); const float g = c.close ? growAt(t) : 0.f;
  PanState p; p.c = c; p.heat = c.close ? 1.f : .15f; p.hits = (c.close ? story().b : story().a).hits; p.touch = touchAt(t, B); p.stands = stands(c.close);
  addPan(s, p);
  Starch S; S.grow = g; S.t = t; S.body = B;
  HullState h; h.heat = heatAt(t); h.swell = c.close ? smootherstep(2.35f, T_POP, t) : 0.f; h.crack = smoothstep(T_POP - 2.f / 60, T_POP + 9.f / 60, t); h.open = g;
  addHull(s, B, h, t > T_POP - 4.f / 60 ? SurfFn([S](V3 d) { return surface(S, d); }) : SurfFn(), c.close ? std::max(0.f, (t - T_POP) * RATE_B) : -1.f);
  const Mats m = addMats(s);
  if (t > T_POP - 2.f / 60 - 1e-3f) add(s, S, m);             // sealed inside until the first cracks
  addSteam(s, t);
}
