// Shot 01 - pencil graphite.  Sculpted cedar/graphite pencil writing on a draped cotton-fibre mat.
// Time is slowed ~60x in the hero section, so real writing speed reads as 0.8 mm/s, gravity as 2.7 mm/s^2
// and air drag dominates the flakes.  Everything is a pure function of t; World is a constant precompute.
#include "scene_api.h"
#include <array>
#include <numeric>

namespace {

// ------------------------------------------------------------------------------------------------
// timing, stroke path
// ------------------------------------------------------------------------------------------------
constexpr float kFps = 60.f, kTimeEnd = 8.2f;
constexpr float kLift0 = 6.92f;  // tip leaves the paper

struct Key { float t, v; };
float keyed(const Key* k, int n, float t) {  // monotone cubic
  if (t <= k[0].t) return k[0].v;
  if (t >= k[n - 1].t) return k[n - 1].v;
  int i = 0;
  while (t > k[i + 1].t) i++;
  auto sec = [&](int j) { return (k[j + 1].v - k[j].v) / (k[j + 1].t - k[j].t); };
  auto tan = [&](int j) {
    if (j == 0 || j == n - 1) return 0.f;
    float a = sec(j - 1), b = sec(j);
    return a * b <= 0 ? 0.f : 2 * a * b / (a + b);
  };
  float h = k[i + 1].t - k[i].t, x = (t - k[i].t) / h, m0 = tan(i) * h, m1 = tan(i + 1) * h;
  float x2 = x * x, x3 = x2 * x;
  return (2 * x3 - 3 * x2 + 1) * k[i].v + (x3 - 2 * x2 + x) * m0 + (3 * x2 - 2 * x3) * k[i + 1].v + (x3 - x2) * m1;
}
template <int N> float keyed(const Key (&k)[N], float t) { return keyed(k, N, t); }

float penSpeed(float t) {
  float v = .80f + 10.5f * (1 - smootherstep(.10f, 2.15f, t));
  v *= 1 + .16f * sinf(t * 5.1f + .7f) * smoothstep(2.f, 3.f, t);  // hand is never a motor
  return v * (1 - smoothstep(6.45f, 6.98f, t));
}

// ------------------------------------------------------------------------------------------------
// pencil proportions (tip-local frame: origin = centre of the worn contact facet, y = 0 on the facet)
// ------------------------------------------------------------------------------------------------
constexpr float kHalfAngle = .185f, kBlunt = .235f, kWear = .115f, kLeadR = 1.06f, kLeadLen = 5.05f, kFlat = 3.5f;
struct Axes { V3 a, u, v; };
const Axes& axes() {
  static const Axes A = [] {
    float el = .93f, az = -.50f;
    Axes x;
    x.a = V3(cosf(el) * cosf(az), sinf(el), cosf(el) * sinf(az));
    x.u = normalize(cross(x.a, V3(0, 1, 0)));  // roughly towards the lens
    if (x.u.z < 0) x.u = -x.u;
    x.v = cross(x.a, x.u);
    return x;
  }();
  return A;
}
inline V3 bluntCentre() { return V3(0, kBlunt - kWear, 0); }
inline V3 radial(float th) { return axes().u * cosf(th) + axes().v * sinf(th); }
inline float coneR(float s) {
  float st = kBlunt * (1 - sinf(kHalfAngle)), rt = kBlunt * cosf(kHalfAngle);
  if (s < st) return sqrtf(std::max(0.f, 2 * kBlunt * s - s * s));
  return rt + (s - st) * tanf(kHalfAngle);
}
inline V3 axisPoint(float s) { return bluntCentre() + axes().a * (s - kBlunt); }

// lamellar terraces: each cell is a tilted platelet with its own height, so borders become real steps
float terrace(float a, float b, uint32_t seed, float tilt) {
  Cell c = voronoi(V3(a, b, .5f), .95f, seed);
  V3 r = hash3(c.id, seed + 5);
  float edge = smoothstep(0.f, .10f, c.f2 - c.f1);
  return (r.x - .5f) + tilt * (r.y - .5f) * c.f1 * 2 + (edge - 1) * .35f;
}

V3 leadPoint(float th, float s, float* burnish = nullptr, float* cavity = nullptr) {
  const Axes& A = axes();
  float st = kBlunt * (1 - sinf(kHalfAngle));
  V3 rad = radial(th), n;
  if (s < st) {
    float c = (kBlunt - s) / kBlunt;
    n = A.a * -c + rad * sqrtf(std::max(0.f, 1 - c * c));
  } else n = rad * cosf(kHalfAngle) - A.a * sinf(kHalfAngle);
  float r = coneR(s);
  V3 p = axisPoint(s) + rad * r;
  float arc = th * .52f;  // generatrix coordinate, features converge towards the point
  float wearZone = 1 - smoothstep(.03f, .30f, p.y);
  // sharpener blade: long drag streaks and a slightly polygonal cut
  float d = .0045f * noise(V3(arc / .060f, s / 1.3f, 3.1f), 11) + .0030f * noise(V3(arc / .024f, s / .55f, 9.f), 12);
  d += .010f * noise(V3(th * 1.1f, s * .35f, 2.f), 13);
  d += .0022f * noise(V3(arc / .55f, (s + .11f * th) / .050f, 0.f), 14) * smoothstep(-.1f, .5f, noise(V3(arc / .3f, s / .4f, 4.f), 15)) * (1 - wearZone);
  // graphite platelets laid over one another, coarser and more broken towards the contact
  constexpr float q = .034f;
  d += mix(.0016f, .0050f, wearZone) * terrace(arc * r / .52f / q, s / (q * 2.3f), 21, .9f);
  d += mix(.0012f, .0036f, wearZone) * terrace(arc * r / .52f / .013f + 7, s / .019f, 22, 1.1f);
  // sintering pores
  Cell pc = voronoi(V3(p.x / .085f, p.y / .085f, p.z / .085f), 1.f, 23);
  float pr = .10f + .22f * u01(pc.id);
  float pore = u01(hashu(pc.id, 3)) < .42f ? 1 - smoothstep(pr * .45f, pr, pc.f1) : 0.f;
  d -= .0060f * pore;
  p += n * d;
  // worn facet: crushed flat against the sheet, burnished along the stroke, with a broken lip
  float lip = .006f * fbm(V3(p.x / .035f, 1.f, p.z / .035f), 3, .55f, 2.03f, 31);
  float yf = .13f * (p.x * p.x + p.z * p.z) + lip * .55f + .0014f * noise(V3(p.x / .16f, 0.f, p.z / .006f), 32);
  float below = yf - p.y;
  p.y = smax(p.y, yf, .022f);
  if (burnish) *burnish = smoothstep(-.012f, .010f, below);
  if (cavity) *cavity = pore;
  return p;
}

// ------------------------------------------------------------------------------------------------
// paper relief
// ------------------------------------------------------------------------------------------------
float toothH(float x, float z) {  // the felt side of a cotton sheet
  return .030f * fbm(V3(x / .85f, 0.f, z / .72f), 3, .5f, 2.1f, 41) + .017f * noise(V3(x / .24f, 4.f, z / .21f), 42) +
         .045f * noise(V3(x / 4.6f, 2.f, z / 4.1f), 43);
}

struct Fib { int first = 0, n = 0, a = 0, b = 0; float lift = 0; float w = .022f, th = .009f, phase = 0, twist = 0; float pri = 0; uint32_t seed = 0; V3 tint{1, 1, 1}; int sim = -1; V3 c{0, 0, 0}; float rad = 0; };
struct SimTrack { float t0 = 0; int frames = 0, n = 0; size_t ofs = 0; };
struct Shard { V3 p, u, v, n; float size = .01f, aspect = 1, thick = .001f, curl = 0; uint32_t seed = 0; };
struct Deposit { Shard s; int fib = -1, node = 0; float born = 0; float bright = 1; };
struct Flyer { float tPeel, tFree; V3 anchor, nrm, hinge; float size, aspect, thick, curl, tau; uint32_t seed; V3 v0, spinAxis; float spin; };
struct Book { float t0, t1; V3 anchor, nrm; float size, aspect, turn; int sheets; uint32_t seed; };  // cleaved stack that slips off the rim
struct Crumb { float t0, t1; float a0, a1, r0, h; float size; uint32_t seed; };
struct Fuzz { std::vector<V3> p; float r; float mid; V3 c; float ell; };

constexpr float NX0 = -4.6f, NX1 = 7.4f, NZ0 = -5.6f, NZ1 = 4.0f, NC = .008f;
constexpr float kFibDens = 155.f, kNode = .030f, kSimHz = 120.f;
constexpr float UX0 = -.8f, UX1 = 1.2f, UZ0 = -.8f, UZ1 = .8f, UC = .006f;
constexpr float PX0 = -52.f, PX1 = 9.f, PZ0 = -9.f, PZ1 = 3.5f, PC = .045f;

struct World {
  std::vector<float> trav;             // stroke arclength against time, 0 at t = 2.5
  std::vector<V2> back;                // stroke before arclength 0, every .02 mm backwards
  std::vector<float> pd, pl;           // raster: distance to stroke, arclength there
  int pw = 0, ph = 0;
  std::vector<float> H;                // top surface of the fibre mat
  std::vector<int> owner;              // node on top of each raster cell
  std::vector<float> fill;             // fines and buried fibres: the continuous sheet between the top ribbons
  int nw = 0, nh = 0;
  std::vector<V3> node; std::vector<int> nodeFib; std::vector<Fib> fib;
  std::vector<int> cellStart, cellFib; int cw = 0, ch = 0;
  std::vector<float> facet;            // facet height along the stroke
  std::vector<float> under; int uw = 0, uh = 0;
  std::vector<SimTrack> tracks; std::vector<int16_t> disp;
  std::vector<Shard> plates;           // broken platelets still attached to the lead (tip-local)
  std::vector<Deposit> dep; std::vector<Flyer> fly; std::vector<Book> book; std::vector<Crumb> crumb; std::vector<Fuzz> fuzz;

  // ---- stroke
  float travel(float t) const { float f = clampf(t, 0.f, kTimeEnd) * 960.f; int i = std::min(int(f), int(trav.size()) - 2); return mix(trav[i], trav[i + 1], f - i); }
  float timeAt(float l) const { auto it = std::lower_bound(trav.begin(), trav.end(), l); return float(it - trav.begin()) / 960.f; }
  V3 path(float l) const {
    if (l >= 0) return {l, 0, 0};
    float f = std::min(-l / .02f, float(back.size() - 2)); int i = int(f);
    return {mix(back[i].x, back[i + 1].x, f - i), 0, mix(back[i].y, back[i + 1].y, f - i)};
  }
  float facetAt(float l) const { float f = clampf((l + 14.f) / .05f, 0.f, float(facet.size() - 2)); int i = int(f); return mix(facet[i], facet[i + 1], f - i); }
  V3 liftAt(float t) const {
    float k = std::max(0.f, t - kLift0), e = k * k / (k + .22f);
    return V3(.95f, 1.35f, -.35f) * (e * 3.1f);
  }
  V3 tip(float t) const {  // world position of the contact facet centre
    float l = travel(t); V3 p = path(l);
    float chatter = .0011f * sinf(t * 47.f) + .0008f * sinf(t * 83.f + 1.f);
    p.y = facetAt(l) + chatter * (1 - smoothstep(kLift0 - .15f, kLift0, t));
    return p + liftAt(t);
  }
  // distance to the stroke and arclength of the nearest point
  bool stroke(float x, float z, float& d, float& l) const {
    float fx = (x - PX0) / PC - .5f, fz = (z - PZ0) / PC - .5f; int i = int(floorf(fx)), j = int(floorf(fz));
    if (i < 0 || j < 0 || i + 1 >= pw || j + 1 >= ph) return false;
    fx -= i; fz -= j; const float* q = &pd[j * pw + i];
    d = mix(mix(q[0], q[1], fx), mix(q[pw], q[pw + 1], fx), fz);
    l = pl[(j + (fz > .5f)) * pw + i + (fx > .5f)];
    return d < .8f;
  }
  // 0..1 graphite band coverage, independent of paper height
  float band(float x, float z, float trv) const {
    float d, l;
    if (!stroke(x, z, d, l) || l > trv) return 0;
    float hw = .205f * (1 + .16f * noise(V3(l * 1.3f, 5.f, 0.f), 51));
    d += .030f * noise(V3(x / .045f, 1.f, z / .045f), 52);
    return 1 - smoothstep(hw * .66f, hw * 1.12f, d);
  }
  // ---- fibre mat raster
  float top(float x, float z, int* own = nullptr) const {
    int i = int((x - NX0) / NC), j = int((z - NZ0) / NC);
    if (i < 0 || j < 0 || i >= nw || j >= nh) { if (own) *own = -1; return toothH(x, z) + .02f; }
    if (own) *own = owner[j * nw + i];
    return H[j * nw + i];
  }
  // fibre tops averaged over a fixed lattice, so things sliding across the mat ride smoothly; t >= 0 adds the fibres' own motion
  V3 rideOn(float x, float z, float t = -1) const {
    constexpr float D = .008f, R = .036f; int i0 = int(ceilf((x - R) / D)), i1 = int(floorf((x + R) / D)), j0 = int(ceilf((z - R) / D)), j1 = int(floorf((z + R) / D)); V3 a(0.f); float sw = 0;
    for (int j = j0; j <= j1; j++) for (int i = i0; i <= i1; i++) {
      float q = 1 - (sq(i * D - x) + sq(j * D - z)) / (R * R); if (q <= 0) continue; float w = q * q; int own; V3 h(0, top(i * D, j * D, &own), 0);
      if (t >= 0 && own >= 0) { const Fib& f = fib[nodeFib[own]]; h += fibDisp(f, own - f.first, t); } a += h * w; sw += w;
    }
    return a * (1 / sw);
  }
  // underside of the pencil relative to the facet plane; large when nothing is overhead
  float underside(float x, float z) const {
    float fx = (x - UX0) / UC, fz = (z - UZ0) / UC; int i = int(fx), j = int(fz);
    if (fx < 0 || fz < 0 || i + 1 >= uw || j + 1 >= uh) return 9;
    fx -= i; fz -= j; const float* q = &under[j * uw + i];
    return mix(mix(q[0], q[1], fx), mix(q[uw], q[uw + 1], fx), fz);
  }
  V3 fibDisp(const Fib& f, int k, float t) const {
    if (f.sim < 0) return V3(0.f);
    const SimTrack& s = tracks[f.sim];
    float x = (t - s.t0) * kSimHz;
    if (x <= 0) return V3(0.f);
    int i = std::min(int(x), s.frames - 2); float w = std::min(x - i, 1.f);
    const int16_t* a = &disp[s.ofs + size_t(i) * s.n * 3 + k * 3]; const int16_t* b = a + s.n * 3;
    constexpr float q = 1.f / 60000.f;  // +-0.55 mm
    return V3(mix(a[0], b[0], w), mix(a[1], b[1], w), mix(a[2], b[2], w)) * q;
  }

  void buildStroke() {
    int n = int(kTimeEnd * 960) + 2; trav.resize(n);
    double s = 0;
    for (int i = 0; i < n; i++) { trav[i] = float(s); s += penSpeed((i + .5f) / 960.f) / 960.0; }
    float z = trav[int(2.5f * 960)]; for (float& v : trav) v -= z;
    // cursive loops that run out into the straight hero stroke
    auto cur = [](float q) { float a = 1.12f, b = 1.95f, zz = -b * 1.25f * (1 - cosf(q)); return V2{a * q + b * sinf(q) - .34f * zz, zz}; };
    float acc = 0, next = 0; V2 p = cur(0);
    for (float q = 0; q > -6.6f * kTau; q -= .0005f) {
      V2 c = cur(q); float dl = std::hypot(c.x - p.x, c.y - p.y);
      while (acc + dl >= next && dl > 0) { float k = (next - acc) / dl; back.push_back({mix(p.x, c.x, k), mix(p.y, c.y, k)}); next += .02f; }
      if (back.empty()) { back.push_back(p); next = .02f; }
      acc += dl; p = c;
    }
    pw = int((PX1 - PX0) / PC); ph = int((PZ1 - PZ0) / PC);
    pd.assign(size_t(pw) * ph, 9.f); pl.assign(size_t(pw) * ph, 99.f);
    float lend = trav.back(), lbeg = -.02f * (back.size() - 2);
    for (float l = lbeg; l <= lend; l += .02f) {
      V3 c = path(l); int ci = int((c.x - PX0) / PC), cj = int((c.z - PZ0) / PC), R = 18;
      for (int j = std::max(0, cj - R); j <= std::min(ph - 1, cj + R); j++) for (int i = std::max(0, ci - R); i <= std::min(pw - 1, ci + R); i++) {
        float d = std::hypot(PX0 + (i + .5f) * PC - c.x, PZ0 + (j + .5f) * PC - c.z); size_t id = size_t(j) * pw + i;
        if (d < pd[id]) { pd[id] = d; pl[id] = l; }
      }
    }
  }

  // Fibres are laid down one after another; each drapes over what is already there.
  void buildMat() {
    nw = int((NX1 - NX0) / NC); nh = int((NZ1 - NZ0) / NC); H.resize(size_t(nw) * nh); owner.assign(H.size(), -1);
    parallelFor(nh, [&](int j) { for (int i = 0; i < nw; i++) H[size_t(j) * nw + i] = toothH(NX0 + (i + .5f) * NC, NZ0 + (j + .5f) * NC); }, 8);
    int N = int((NX1 - NX0) * (NZ1 - NZ0) * kFibDens);
    fib.reserve(N);
    std::vector<V3> c; std::vector<float> h, y;
    for (int k = 0; k < N; k++) {
      Rng r(9000 + k); Fib f; f.seed = hashu(k, 77); f.pri = (k + .5f) / N;
      float len = clampf(.62f * expf(.60f * r.gauss()), .18f, 2.1f), ang = r.f(0, kTau); ang += .22f * sinf(2 * ang);
      f.w = clampf(.0195f * expf(.36f * r.gauss()), .0085f, .037f); f.th = clampf(f.w * r.f(.18f, .38f), .0032f, .0085f);
      f.phase = .10f * r.gauss(); f.twist = r.f() < .10f ? r.f(-5.f, 5.f) : 0.f;
      float g = r.f(.95f, 1.02f); f.tint = V3(g, g * r.f(.985f, 1.f), g * r.f(.955f, .995f));
      V3 p(r.f(NX0, NX1), 0, r.f(NZ0, NZ1)); int n = std::max(8, int(len / kNode));
      c.clear(); float wob = r.f(0, 99), bend = r.gauss() * 1.5f, curl = r.f(5.f, 12.f);
      for (int i = 0; i < n; i++) {
        c.push_back(p); float kap = bend + curl * noise(V3(i * kNode / .27f, wob, .3f), 61) + 5.f * noise(V3(i * kNode / .10f, wob, 7.f), 62) + (r.f() < .014f ? r.gauss() * 16.f : 0.f);
        ang += kap * kNode; p += V3(cosf(ang), 0, sinf(ang)) * kNode;
      }
      h.assign(n, -1); y.assign(n, 0);
      for (int i = 0; i < n; i++) {
        V3 tn = normalize(c[std::min(i + 1, n - 1)] - c[std::max(i - 1, 0)]), sd(-tn.z, 0, tn.x); float m = -1, a = 0;
        for (int q = -1; q <= 1; q++) { float v = top(c[i].x + sd.x * f.w * .4f * q, c[i].z + sd.z * f.w * .4f * q); m = std::max(m, v); a += v / 3; }
        h[i] = mix(a, m, .35f) + f.th * .10f;
      }
      // finite bending stiffness: bridge between supports instead of following every step
      y = h; float slope = .75f * kNode;
      for (int i = 1; i < n; i++) y[i] = std::max(y[i], y[i - 1] - slope);
      for (int i = n - 2; i >= 0; i--) y[i] = std::max(y[i], y[i + 1] - slope);
      for (int it = 0; it < 3; it++) { float pv = y[0]; for (int i = 1; i + 1 < n; i++) { float o = y[i]; y[i] = .25f * pv + .5f * o + .25f * y[i + 1]; pv = o; } }
      if (r.f() < .045f) { f.lift = 1; int m = 3 + int(r.f() * 4); float up = r.f(.012f, .05f); for (int i = 0; i < m; i++) y[i] += up * sq(1 - i / float(m)); }  // lifted end
      f.first = int(node.size()); f.n = n;
      V3 lo(1e9f), hi(-1e9f);
      for (int i = 0; i < n; i++) { c[i].y = y[i]; node.push_back(c[i]); nodeFib.push_back(k); lo = minv(lo, c[i]); hi = maxv(hi, c[i]); }
      f.c = (lo + hi) * .5f; f.rad = length(hi - lo) * .5f + .03f;
      for (int i = 0; i + 1 < n; i++) {  // stamp into the height raster
        V3 a = c[i], b = c[i + 1]; float hw = f.w * .5f;
        int i0 = int((std::min(a.x, b.x) - hw - NX0) / NC), i1 = int((std::max(a.x, b.x) + hw - NX0) / NC), j0 = int((std::min(a.z, b.z) - hw - NZ0) / NC), j1 = int((std::max(a.z, b.z) + hw - NZ0) / NC);
        for (int j = std::max(0, j0); j <= std::min(nh - 1, j1); j++) for (int q = std::max(0, i0); q <= std::min(nw - 1, i1); q++) {
          float x = NX0 + (q + .5f) * NC - a.x, z = NZ0 + (j + .5f) * NC - a.z, dx = b.x - a.x, dz = b.z - a.z;
          float u = clampf((x * dx + z * dz) / (dx * dx + dz * dz)), dd = std::hypot(x - dx * u, z - dz * u) / hw;
          if (dd >= 1) continue;
          float v = mix(a.y, b.y, u) + f.th * .5f * sqrtf(1 - dd * dd); size_t id = size_t(j) * nw + q;
          if (v > H[id]) { H[id] = v; owner[id] = f.first + i + (u > .5f); }
        }
      }
      fib.push_back(f);
    }
    cw = int(ceilf(NX1 - NX0)) + 8; ch = int(ceilf(NZ1 - NZ0)) + 8;
  }

  // Everything below the topmost ribbons reads as one bonded sheet: a softened copy of the relief that
  // closes the gaps between fibres, so only their upper few microns stand free.
  void buildFill() {
    std::vector<float> a = H, b(H.size()); const int R = 3; const float g[4] = {1.f, .80f, .42f, .14f};
    for (int pass = 0; pass < 2; pass++) {
      parallelFor(nh, [&](int j) { for (int i = 0; i < nw; i++) { float v = 0, w = 0; for (int k = -R; k <= R; k++) { int q = std::clamp(i + k, 0, nw - 1); v += g[abs(k)] * a[size_t(j) * nw + q]; w += g[abs(k)]; } b[size_t(j) * nw + i] = v / w; } }, 8);
      parallelFor(nh, [&](int j) { for (int i = 0; i < nw; i++) { float v = 0, w = 0; for (int k = -R; k <= R; k++) { int q = std::clamp(j + k, 0, nh - 1); v += g[abs(k)] * b[size_t(q) * nw + i]; w += g[abs(k)]; } a[size_t(j) * nw + i] = v / w; } }, 8);
    }
    double mean = 0; for (size_t i = 0; i < H.size(); i += 97) mean += a[i] - toothH(NX0 + (i % nw + .5f) * NC, NZ0 + (i / nw + .5f) * NC); sheet = float(mean / (H.size() / 97 + 1)) - .0015f;
    fill.resize(H.size());
    parallelFor(nh, [&](int j) { for (int i = 0; i < nw; i++) {
      size_t k = size_t(j) * nw + i; float x = NX0 + (i + .5f) * NC, z = NZ0 + (j + .5f) * NC, e = std::min(std::min(x - NX0, NX1 - x), std::min(z - NZ0, NZ1 - z));
      fill[k] = mix(toothH(x, z) + sheet, std::max(a[k] - .0012f, H[k] - .0075f), smoothstep(.02f, .5f, e)); } }, 8);
    parallelFor(int(fib.size()), [&](int k) {
      Fib& f = fib[k]; int a0 = f.n, a1 = -1;
      for (int i = 0; i < f.n; i++) { V3 p = node[f.first + i]; if (p.y + f.th * .5f > sheetH(p.x, p.z) - .0002f) { a0 = std::min(a0, i); a1 = i; } }
      f.a = std::max(0, a0 - 2); f.b = std::min(f.n - 1, a1 + 2); if (a1 < 0 || f.b - f.a < 3) f.a = f.b = 0;
    }, 64);
  }
  float sheet = 0;
  float sheetH(float x, float z) const {
    float fx = (x - NX0) / NC - .5f, fz = (z - NZ0) / NC - .5f; int i = int(floorf(fx)), j = int(floorf(fz));
    if (i < 0 || j < 0 || i + 1 >= nw || j + 1 >= nh) return toothH(x, z) + sheet;
    fx -= i; fz -= j; const float* q = &fill[size_t(j) * nw + i]; return mix(mix(q[0], q[1], fx), mix(q[nw], q[nw + 1], fx), fz);
  }
  // how far the sheet has been calendered at (x,z): ceiling left by the facet, relaxing slowly
  float pressed(float x, float z, float trv, float t) const {
    float d, l; if (!stroke(x, z, d, l) || l > trv + .02f || d > .34f) return 9;
    float rec = l > -6 ? .0075f * (1 - expf(-std::max(0.f, t - timeAt(l) - .25f) * 1.5f)) : .0075f; return facetAt(l) - .0045f + rec + .06f * sq(std::max(0.f, d - .13f) / .2f);
  }

  void buildFacet() {
    int n = int(20.f / .05f); std::vector<float> raw(n);
    parallelFor(n, [&](int i) {
      V3 c = path(-14.f + i * .05f); std::vector<float> v;
      for (int a = -9; a <= 9; a++) for (int b = -9; b <= 9; b++) if (a * a + b * b <= 81) v.push_back(top(c.x + a * .02f, c.z + b * .02f));
      std::nth_element(v.begin(), v.begin() + int(v.size() * .62f), v.end()); raw[i] = v[int(v.size() * .62f)] - .010f;
    }, 8);
    facet.resize(n);
    for (int i = 0; i < n; i++) { float a = 0, w = 0; for (int k = -8; k <= 8; k++) { float g = expf(-k * k / 18.f); a += g * raw[std::clamp(i + k, 0, n - 1)]; w += g; } facet[i] = a / w; }
  }

  void buildUnderside() {
    uw = int((UX1 - UX0) / UC); uh = int((UZ1 - UZ0) / UC); under.assign(size_t(uw) * uh, 9.f);
    for (int a = 0; a < 900; a++) for (int b = 1; b < 520; b++) {
      V3 p = leadPoint(a * kTau / 900, 1.9f * powf(b / 520.f, 1.3f)); int i = int((p.x - UX0) / UC + .5f), j = int((p.z - UZ0) / UC + .5f);
      for (int q = 0; q < 4; q++) { int x = i + (q & 1), y = j + (q >> 1); if (x >= 0 && y >= 0 && x < uw && y < uh) { float& u = under[size_t(y) * uw + x]; u = std::min(u, p.y); } }
    }
  }

  // Damped elastic fibres under a moving frictional indenter, with creep (paper keeps part of the dent).
  void simulate() {
    struct Job { int f; float t0, t1; }; std::vector<Job> jobs;
    float tb = timeAt(-3.2f); int S = int((kTimeEnd - tb) * 60); std::vector<V3> tp(S + 1); for (int i = 0; i <= S; i++) tp[i] = tip(tb + i / 60.f);
    for (int k = 0; k < int(fib.size()); k++) {
      const Fib& f = fib[k]; float t0 = 99, t1 = -1; if (f.b <= f.a) continue;
      for (int i = 0; i <= S; i += 2) {
        if (length(V3(tp[i].x - f.c.x, 0, tp[i].z - f.c.z)) > f.rad + .6f) continue;
        for (int q = 0; q < f.n; q += 2) { V3 p = node[f.first + q]; if (sq(p.x - tp[i].x) + sq(p.z - tp[i].z) < sq(.42f) && p.y > tp[i].y - .03f) { t0 = std::min(t0, tb + i / 60.f); t1 = std::max(t1, tb + i / 60.f); break; } }
      }
      if (t1 > 0) jobs.push_back({k, std::max(0.f, t0 - .12f), std::min(kTimeEnd, t1 + 2.7f)});
    }
    size_t ofs = 0;
    for (auto& j : jobs) { SimTrack s; s.t0 = j.t0; s.n = fib[j.f].n; s.frames = std::max(3, int((j.t1 - j.t0) * kSimHz) + 2); s.ofs = ofs; ofs += size_t(s.n) * s.frames * 3; fib[j.f].sim = int(tracks.size()); tracks.push_back(s); }
    disp.assign(ofs, 0);
    int steps = int(kTimeEnd * 480) + 8; std::vector<V3> tips(steps); for (int i = 0; i < steps; i++) tips[i] = tip(i / 480.f);
    parallelFor(int(jobs.size()), [&](int jn) {
      const Fib& f = fib[jobs[jn].f]; const SimTrack& s = tracks[jn]; int n = f.n; Rng r(f.seed);
      std::vector<V3> u(n, V3(0.f)), v(n, V3(0.f)), up(n, V3(0.f)), acc(n);
      std::vector<float> fl(n); for (int i = 0; i < n; i++) fl[i] = sheetH(node[f.first + i].x, node[f.first + i].z) - .024f;
      float om = kTau * r.f(1.7f, 3.0f), ka = om * om, ks = ka * 2.6f, c = 2 * r.f(.20f, .34f) * om, dt = 1 / 480.f;
      int i0 = int(s.t0 * 480);
      for (int fr = 0; fr < s.frames; fr++) {
        int16_t* o = &disp[s.ofs + size_t(fr) * n * 3];
        for (int i = 0; i < n; i++) for (int q = 0; q < 3; q++) o[i * 3 + q] = int16_t(clampf(u[i][q] * 60000.f, -32000.f, 32000.f));
        for (int sub = 0; sub < 4; sub++) {
          int st = std::min(i0 + fr * 4 + sub, steps - 2); V3 T = tips[st], tv = (tips[st + 1] - tips[st]) * 480.f;
          for (int i = 0; i < n; i++) { V3 l = (i ? u[i - 1] : u[i]) + (i + 1 < n ? u[i + 1] : u[i]) - u[i] * 2.f; acc[i] = (up[i] - u[i]) * ka + l * ks - v[i] * c; }
          for (int i = 0; i < n; i++) {
            v[i] += acc[i] * dt; u[i] += v[i] * dt; V3 rest = node[f.first + i], p = rest + u[i];
            float ceil = T.y + underside(p.x - T.x, p.z - T.z) - f.th * .5f, pen = p.y - ceil;
            if (pen > 0) {
              float y = std::max(ceil, std::min(rest.y, fl[i])); u[i].y = y - rest.y; v[i].y = std::min(v[i].y, 0.f);
              float grip = std::min(1.f, dt * (9.f + 420.f * std::min(pen * 12, .06f)));
              v[i].x += (tv.x - v[i].x) * grip; v[i].z += (tv.z - v[i].z) * grip;
              up[i] += (u[i] * V3(.35f, .62f, .35f) - up[i]) * (dt * 2.4f);
            } else up[i] += up[i] * V3(-.10f, -.28f, -.10f) * dt;
          }
        }
      }
    }, 4);
  }

  void buildPlates() {
    Rng r(4242);
    for (int k = 0; k < 9000; k++) {
      float s = .02f + 2.6f * powf(r.f(), 1.9f), th = r.f(-2.3f, 2.3f); V3 p = leadPoint(th, s), a = leadPoint(th + .012f, s), b = leadPoint(th, s + .006f);
      V3 n = normalize(cross(b - p, a - p)), out = normalize(p - axisPoint(s)); if (dot(n, out) < 0) n = -n;
      float near = 1 - smoothstep(.015f, .22f, p.y); if (p.y < .004f || r.f() > .30f + .70f * near) continue;
      Shard q; q.seed = r.s; float tilt = mix(.10f, .42f, near) * fabsf(r.gauss());
      V3 t0 = normalize(cross(n, axes().a)), h = normalize(t0 * r.gauss() + axes().a * r.gauss() * .6f);
      n = normalize(rotateAxis(n, h, clampf(tilt, 0.f, 1.05f))); q.n = n; q.u = normalize(cross(h, n)); q.v = cross(n, q.u);
      q.size = clampf(mix(.0052f, .0082f, near) * expf(.55f * r.gauss()), .0022f, .027f); q.aspect = r.f(.45f, 1.f); q.thick = q.size * r.f(.07f, .2f); q.curl = r.f(-.25f, .5f);
      q.p = p + n * (q.size * tilt * .25f); plates.push_back(q);
    }
  }

  void buildDeposits() {
    Rng r(777); float l0 = -5.2f, l1 = trav.back();
    int N = int((l1 - l0) * 5200);
    for (int k = 0; k < N; k++) {
      float l = r.f(l0, l1), off = clampf(r.gauss() * .115f, -.3f, .3f); V3 c = path(l), e = path(l + .02f) - c; e = normalize(e); V3 sd(-e.z, 0, e.x);
      float x = c.x + sd.x * off, z = c.z + sd.z * off, fy = facetAt(l); if (band(x, z, 99) < r.f() * .8f) continue;
      int own; float h = top(x, z, &own); bool loose = r.f() < .05f;
      if (own < 0 || (h < fy - .010f && !loose)) continue;  // only what the facet touched, plus rubble in the valleys
      float hx = top(x + .012f, z) - top(x - .012f, z), hz = top(x, z + .012f) - top(x, z - .012f);
      V3 n = normalize(V3(-clampf(hx, -.012f, .012f) * .7f, .024f, -clampf(hz, -.012f, .012f) * .7f)); n = normalize(n + V3(r.gauss(), 0, r.gauss()) * (loose ? .5f : .13f));
      Deposit d; d.fib = nodeFib[own]; d.node = own - fib[d.fib].first; d.born = l;
      Shard& s = d.s; s.seed = r.s; s.n = n; float a = r.gauss() * .8f; s.u = normalize(cross(n, V3(sinf(a), 0, cosf(a)))); s.v = cross(n, s.u);
      s.size = clampf((loose ? .0045f : .0072f) * expf(.58f * r.gauss()), .0020f, .026f); s.aspect = r.f(.35f, .8f); s.thick = std::min(.0016f, s.size * r.f(.05f, .13f)); s.curl = r.f(-.30f, .22f);
      s.p = V3(x, h + s.thick * .5f + .0004f, z); d.bright = r.f(.7f, 1.25f); dep.push_back(d);
    }
  }

  void buildFlyers() {
    Rng r(31337);
    float t = 1.55f;
    while (t < 6.95f) {
      t += -logf(std::max(1e-4f, r.f())) / 21.f;
      Flyer f; f.tFree = t; f.seed = r.s; f.size = clampf(.0150f * expf(.55f * r.gauss()), .006f, .044f); f.aspect = r.f(.4f, .9f); f.thick = f.size * r.f(.05f, .13f); f.curl = r.f(.1f, .9f);
      f.tPeel = t - r.f(.35f, .95f) * mix(.7f, 1.3f, clampf(f.size / .02f)); f.tau = .16f + 7.f * f.size * r.f(.6f, 1.3f);
      // leave from the trailing and lens-side edge of the facet, where the lead is being sheared
      V3 p, n; bool ok = false;
      for (int tr = 0; tr < 60 && !ok; tr++) {
        float th = r.f(-2.6f, 2.6f), s = r.f(.03f, .5f); p = leadPoint(th, s); if (p.y < .006f || p.y > .012f + .11f * sq(r.f())) continue;
        n = normalize(p - V3(.03f, .13f, -.02f)); ok = n.x * -.75f + n.z * .65f > r.f(-.15f, .75f);
      }
      if (!ok) continue;
      f.anchor = p; f.nrm = n; f.hinge = normalize(cross(n, V3(r.gauss() * .4f, 1, r.gauss() * .4f)));
      float sp = .52f + .80f * r.f() * r.f() + (r.f() < .1f ? .6f : 0.f);
      f.v0 = normalize(n + V3(-.35f, .55f + .5f * r.f(), .15f) + r.dir() * .45f) * sp; f.spinAxis = normalize(f.hinge + r.dir() * .5f); f.spin = r.f(2.f, 10.f) * (r.f() < .5f ? -1 : 1);
      fly.push_back(f);
    }
    for (int k = 0; k < 210; k++) {  // rubble that rides round the facet edge and is left behind
      Crumb c; c.t0 = r.f(1.4f, 6.7f); c.t1 = c.t0 + r.f(.6f, 2.2f); c.a0 = r.f(-1.2f, 1.2f); c.a1 = (c.a0 > -.15f ? 1 : -1) * r.f(2.0f, 2.9f); c.r0 = r.f(.205f, .275f); c.h = r.f(0.f, .012f);
      c.size = clampf(.0062f * expf(.5f * r.gauss()), .003f, .018f); c.seed = r.s; if (c.t1 < 7.f) crumb.push_back(c);
    }
    for (int k = 0; k < 15000; k++) {  // fibrils: bonded webbing between ribbons, some of it fraying from their ends
      Fuzz z; const bool fray = k % 5 < 2; V3 p; float a, L, hgt; Rng q(50000 + k);
      if (fray) {
        const Fib& f = fib[int(q.f() * (fib.size() - 1))]; if (f.b <= f.a || f.n < 8) continue; bool e = q.f() < .5f; V3 A = node[f.first + (e ? f.n - 2 : 1)], B = node[f.first + (e ? f.n - 5 : 4)];
        a = atan2f(A.z - B.z, A.x - B.x) + q.gauss() * .35f; p = A + V3(-sinf(a), 0, cosf(a)) * (f.w * q.f(-.4f, .4f)); L = q.f(.05f, .17f); hgt = L * q.f(.0f, .16f); z.r = q.f(.0008f, .0024f);
      } else { p = V3(q.f(NX0 + .3f, NX1 - .3f), 0, q.f(NZ0 + .3f, NZ1 - .3f)); a = q.f(0, kTau); L = q.f(.05f, .24f); hgt = L * q.f(0.f, .11f); z.r = q.f(.0005f, .0014f); }
      float b = q.gauss() * 10; int n = 7;
      for (int i = 0; i < n; i++) { float w = i / float(n - 1); z.p.push_back(V3(p.x, std::max(top(p.x, p.z), sheetH(p.x, p.z)) + z.r * .6f + hgt * (w * w * .7f + 1.2f * w * (1 - w)), p.z)); p += V3(cosf(a), 0, sinf(a)) * (L / n); a += b * L / n; b += q.gauss() * 1.5f; }
      for (int it = 0; it < 2; it++) for (int i = 1; i + 1 < n; i++) z.p[i].y = std::max(z.p[i].y - .002f, (z.p[i - 1].y + z.p[i + 1].y) * .5f);
      z.c = z.p[n / 2]; float d, l; z.ell = stroke(z.c.x, z.c.z, d, l) && d < .26f ? l : 99.f; fuzz.push_back(z);
    }
  }
  // Graphite cleaves along its basal planes.  Every few tenths of a second a small stack on the trailing rim keys into
  // the paper, its sheets slide over one another, the lead walks away from under it and it lies down in the mark.
  void buildBooks() {
    Rng r(90210);
    for (float t = 2.45f; t < 6.6f; t += r.f(.26f, .46f)) {
      Book b; b.t0 = t; b.t1 = t + r.f(.62f, .95f); b.seed = r.s; b.size = r.f(.024f, .043f); b.aspect = r.f(.62f, .9f); b.sheets = 3 + int(r.f() * 2.99f); b.turn = r.f(-.5f, .5f);
      bool ok = false; for (int k = 0; k < 400 && !ok; k++) {
        float th = r.f(-2.6f, 2.6f), s = r.f(.05f, .42f); V3 p = leadPoint(th, s); if (p.y < .020f || p.y > .075f) continue;
        V3 q = leadPoint(th + .05f, s), w = leadPoint(th, s + .02f), n = normalize(cross(w - p, q - p)); if (dot(n, p - bluntCentre()) < 0) n = -n;
        float side = n.x * -.72f + n.z * .69f; if (side < .72f) continue; b.anchor = p; b.nrm = n; ok = true;
      }
      if (ok) book.push_back(b);
    }
  }
  World() { buildStroke(); buildMat(); buildFill(); buildFacet(); buildUnderside(); simulate(); buildPlates(); buildDeposits(); buildFlyers(); buildBooks(); }
};
const World& world() { static const World w; return w; }

// ------------------------------------------------------------------------------------------------
// camera
// ------------------------------------------------------------------------------------------------
constexpr Key kWidth[] = {{0, 4.72f}, {.80f, 4.65f}, {1.20f, 4.03f}, {1.60f, 2.96f}, {2.02f, 1.72f}, {2.45f, .86f}, {2.85f, .62f}, {4.6f, .53f}, {6.8f, .40f}, {7.4f, .47f}, {8.1f, .56f}};  // ln frame width
constexpr Key kAlong[] = {{2.2f, 1.1f}, {2.40f, .74f}, {2.85f, .22f}, {4.6f, .19f}, {6.8f, .16f}, {7.5f, .02f}, {8.1f, 0.f}};
constexpr Key kRise[] = {{0, .150f}, {.80f, .155f}, {1.3f, .215f}, {1.8f, .245f}, {2.3f, .235f}, {2.8f, .12f}};  // same, as a share of the frame width: keeps the point in frame on the way in
constexpr Key kElev[] = {{0, .66f}, {1.0f, .56f}, {2.2f, .36f}, {2.9f, .315f}, {6.8f, .29f}, {8.1f, .40f}};
constexpr Key kAzim[] = {{0, -.34f}, {1.3f, -.22f}, {2.7f, .17f}, {6.9f, .25f}, {8.1f, .33f}};

Camera cameraAt(float t) {
  const World& W = world(); const Axes& A = axes(); Camera c;
  float wd = expf(keyed(kWidth, t)), s = mix(wd * keyed(kRise, t), keyed(kAlong, t), smootherstep(2.2f, 2.75f, t)), el = keyed(kElev, t), az = keyed(kAzim, t);
  V3 tp = W.path(W.travel(t)); tp.y = W.facetAt(W.travel(t));
  if (t > 2.2f) { float a = 0; for (int i = -6; i <= 6; i++) a += W.facetAt(W.travel(t) + i * .1f); tp.y = mix(tp.y, a / 13, smoothstep(2.2f, 2.6f, t)); }
  V3 anchor = mix(V3(-10.5f, 0, -2.6f), tp, smootherstep(.35f, 1.75f, t));
  V3 dir(sinf(az) * cosf(el), sinf(el), cosf(az) * cosf(el));
  c.vfov = 20; float dist = wd / (2 * tanf(kPi / 18) * 16 / 9.f);
  float hero = smoothstep(2.1f, 2.9f, t), after = smoothstep(6.75f, 7.7f, t);
  V3 on = A.a * s + bluntCentre() * hero * .45f + V3(-.17f, .02f, .05f) * hero + V3(-.42f, -.10f, .02f) * after;
  c.target = anchor + on; c.pos = c.target + dir * dist;
  float sf = s / (1 + s / 14); V3 foc = tp + A.a * sf + dir * (coneR(sf + .1f) * .80f);
  foc = mix(foc, anchor + V3(-.05f, .035f, .17f), hero); foc = mix(foc, anchor + V3(-.38f, .012f, .03f), after);
  c.focusOn(foc); c.aperture = dist * mix(.0150f, .0135f, hero);
  return c;
}

struct View {
  Camera c; V3 f, r, u; float k, ky, wd;
  explicit View(const Camera& cam) : c(cam) { f = normalize(c.target - c.pos); r = normalize(cross(f, c.up)); u = cross(r, f); ky = tanf(c.vfov * kPi / 360); k = ky * 16 / 9.f; wd = 2 * k * length(c.target - c.pos); }
  bool sees(V3 p, float rad) const { V3 d = p - c.pos; float z = dot(d, f); if (z < -rad) return false; float m = rad * 1.15f + fabsf(z - c.focusDistance) / c.focusDistance * c.aperture; z = std::max(z, .01f); return fabsf(dot(d, r)) < z * k * 1.05f + m && fabsf(dot(d, u)) < z * ky * 1.06f + m; }
  float res(V3 p) const {  // finest resolvable size in mm: pixel footprint or part of the blur disc
    float z = std::max(.05f, dot(p - c.pos, f)); return std::max(z * 2 * ky / 1440, .42f * c.aperture * fabsf(z - c.focusDistance) / c.focusDistance);
  }
};

// ------------------------------------------------------------------------------------------------
// mesh emitters
// ------------------------------------------------------------------------------------------------
void grid(Mesh& m, int base, int rows, int cols, bool wrap) {
  for (int i = 0; i + 1 < rows; i++) for (int j = 0; j < (wrap ? cols : cols - 1); j++) {
    int a = base + i * cols + j, b = base + i * cols + (j + 1) % cols, c = a + cols, d = b + cols;
    m.tri.push_back({a, b, d}); m.tri.push_back({a, d, c});
  }
}
// angular samples: most columns on the lens side (theta 0 faces the lens)
std::vector<float> columns(int n, float frontShare = .80f, float front = 1.95f) {
  std::vector<float> t(n); int a = int(n * frontShare);
  for (int i = 0; i < n; i++) t[i] = i < a ? mix(-front, front, i / float(a)) : mix(front, kTau - front, (i - a) / float(n - a));
  return t;
}
Mesh surf(int rows, const std::vector<float>& th, const std::function<void(int, float, V3&, V3&, V3&, float&)>& fn) {
  Mesh m; int cols = int(th.size()); size_t n = size_t(rows) * cols; m.pos.resize(n); m.tex.resize(n); m.col.resize(n); m.w.resize(n);
  parallelFor(rows, [&](int i) { for (int j = 0; j < cols; j++) { size_t k = size_t(i) * cols + j; m.col[k] = V3(1.f); m.w[k] = 0; fn(i, th[j], m.pos[k], m.tex[k], m.col[k], m.w[k]); } }, 4);
  m.tri.reserve(n * 2); grid(m, 0, rows, cols, true);
  // rows advance along +axis and columns run u->v, so flip if normals point inwards
  V3 p = m.pos[size_t(rows / 2) * cols], a = m.pos[size_t(rows / 2) * cols + 1], b = m.pos[size_t(rows / 2 + 1) * cols];
  if (dot(cross(a - p, b - p), radial(th[0])) < 0) for (Tri& q : m.tri) std::swap(q.b, q.c);
  m.computeNormals(); return m;
}

// Level-of-detail morph: `fine` keeps its topology and slides from the coarser level's surface (k = 0) to its own (k = 1).
struct Morph { Mesh fine; std::vector<V3> pos, nrm, col; std::vector<float> w; };
Morph morphOf(const Mesh& hi, const std::vector<float>& s0, const std::vector<float>& t0, const Mesh& lo, const std::vector<float>& s1, const std::vector<float>& t1) {
  Morph o; o.fine = hi; size_t n = hi.pos.size(); o.pos.resize(n); o.nrm.resize(n); o.col.resize(n); o.w.resize(n); int C0 = int(t0.size()), C1 = int(t1.size()), R1 = int(s1.size());
  parallelFor(int(s0.size()), [&](int i) {
    int a = std::clamp(int(std::upper_bound(s1.begin(), s1.end(), s0[i]) - s1.begin()) - 1, 0, R1 - 2); float fa = clampf((s0[i] - s1[a]) / (s1[a + 1] - s1[a]));
    for (int j = 0; j < C0; j++) {
      int b = std::clamp(int(std::upper_bound(t1.begin(), t1.end(), t0[j]) - t1.begin()) - 1, 0, C1 - 1); float tb = b + 1 < C1 ? t1[b + 1] : t1[0] + kTau, fb = clampf((t0[j] - t1[b]) / (tb - t1[b])); int c = (b + 1) % C1;
      size_t k = size_t(i) * C0 + j, p = size_t(a) * C1; auto at = [&](const auto& v) { return mix(mix(v[p + b], v[p + c], fb), mix(v[p + C1 + b], v[p + C1 + c], fb), fa); };
      o.pos[k] = at(lo.pos); o.nrm[k] = at(lo.nrm); o.col[k] = at(lo.col); o.w[k] = at(lo.w);
    }
  }, 4);
  return o;
}
Mesh morphed(const Morph& m, float k) {
  Mesh o = m.fine; if (k >= 1) return o;
  parallelFor(int(o.pos.size() / 256 + 1), [&](int b) { for (size_t i = size_t(b) * 256, e = std::min(o.pos.size(), i + 256); i < e; i++) { o.pos[i] = mix(m.pos[i], o.pos[i], k); o.nrm[i] = normalize(mix(m.nrm[i], o.nrm[i], k)); o.col[i] = mix(m.col[i], o.col[i], k); o.w[i] = mix(m.w[i], o.w[i], k); } }, 16);
  return o;
}
// 0 while the frame is wide, 1 once the hero trail, flakes and pressed sheet have fully taken over
float heroBlend(float wd) { return 1 - smoothstep(logf(4.3f), logf(9.f), logf(wd)); }
float growIn(float hb, uint32_t seed) { return clampf((hb * 1.25f - hash1(seed, 90)) / .25f); }

std::vector<float> leadCols(int lod) { return columns(lod == 0 ? 350 : lod == 1 ? 400 : 180); }
std::vector<float> leadRows(int lod) {
  std::vector<float> s{0.f}; float d0 = lod == 0 ? .0046f : lod == 1 ? .0125f : .04f, fine = lod == 0 ? 2.3f : lod == 1 ? 6.f : 9.f, grow = lod == 0 ? 1.035f : 1.02f;
  for (float x = .0004f, d = std::min(d0, .004f); x < kLeadLen + 1.5f; x += d) { s.push_back(x); if (x < .1f) d = std::min(d * 1.12f, d0); else if (x > fine) d = std::min(d * grow, .09f); else d = d0; }
  return s;
}
Mesh leadMesh(int lod) {
  auto s = leadRows(lod), th = leadCols(lod);
  return surf(int(s.size()), th, [&](int i, float a, V3& p, V3& tx, V3& c, float& w) {
    float b, pore; p = leadPoint(a, s[i], &b, &pore); if (s[i] > kLeadLen + .15f) p -= radial(a) * (coneR(s[i]) - coneR(kLeadLen + .15f)); float arc = a * coneR(std::max(s[i], .1f));
    tx = V3(arc, s[i], .3f); w = b; float g = 1 + .20f * noise(V3(a * 3, s[i] * 2.1f, 1.f), 71) - .5f * pore; c = V3(g, g, g * 1.02f);
  });
}

float leadEdge(float th) {  // torn cedar over the lead
  float c = fractf(th / kTau + 1.f) * 26.f, j = 0;
  for (int k = -2; k <= 2; k++) { int i = (int(floorf(c)) + k + 26) % 26; V3 h = hash3(i, 91); float d = fabsf(c - (floorf(c) + k + .2f + .6f * h.x)); j = std::max(j, (.10f + .95f * h.y * h.y * h.y) * (1 - d / (.45f + .8f * h.z))); }
  float e = th * 1.1f;
  return kLeadLen + .12f - j + .05f * noise(V3(e / .05f, 1.f, 0.f), 92) + .022f * noise(V3(e / .016f, 1.f, 0.f), 93);
}
float hexR(float th) {
  float s = 0; for (int k = 0; k < 6; k++) { float c = cosf(th - k * kTau / 6 - .16f); if (c > 0) s += powf(c, 26.f); }
  return (kFlat + .06f) * powf(s, -1 / 26.f) * 1.0f;
}
float paintEdge(float th) {
  float r = hexR(th) - .06f, st = kBlunt * (1 - sinf(kHalfAngle)), s = st + (r - kBlunt * cosf(kHalfAngle)) / tanf(kHalfAngle);
  Cell c = voronoi(V3(th * 6.5f, .5f, .5f), .95f, 96); float chip = u01(hashu(c.id, 5)) < .34f ? .10f + .42f * sq(u01(hashu(c.id, 6))) : 0.f;  // lacquer that flaked off at the cut
  chip *= smoothstep(.02f, .16f, c.f2 - c.f1) * (1 + .5f * noise(V3(th * 60, 1.f, 3.f), 97));
  return s + .17f * noise(V3(th * 5, 0.f, 3.f), 94) + .07f * noise(V3(th * 24, 0.f, 3.f), 95) + .028f * noise(V3(th * 90, 0.f, 3.f), 98) + chip;
}
V3 woodPoint(float th, float s, float q, V3* col = nullptr) {
  float u = th * 2.1f, r = coneR(s); V3 rad = radial(th), n = normalize(rad - axes().a * kHalfAngle);
  float gouge = ridged(V3(u / .30f, s / 2.6f, 1.f), 3, .55f, 2.1f, 101), strand = noise(V3(u / .040f, s / 1.05f, 2.f), 102), hair = noise(V3(u / .016f, s / .42f, 5.f), 103);
  Cell sc = voronoi(V3(u / .17f + .25f * noise(V3(u / .4f, s / .5f, 0.f), 105), s / 1.25f, .5f), .9f, 104); V3 h = hash3(sc.id, 9);
  float torn = (h.x - .45f) + (h.y > .62f ? 1.1f * clampf(.5f - sc.f1) : 0.f); torn *= smoothstep(0.f, .10f, sc.f2 - sc.f1);
  float d = -.050f * sq(gouge) + .013f * strand + .0055f * hair + .026f * torn + .012f * noise(V3(u / .8f, s / 1.6f, 3.f), 106);
  d *= .55f + .45f * smoothstep(0.f, .4f, q);
  float over = .085f * (1 - expf(-std::max(q, 0.f) / .045f)) - .022f;  // the cedar sits proud of the lead at its torn edge
  over *= mix(1.f, .35f, smoothstep(.3f, 3.f, q));
  V3 p = axisPoint(s) + rad * r + n * (d + over);
  if (col) {
    float X = rad.x * r, Z = dot(rad, axes().v) * r, ring = fractf(X / .92f + Z * .16f + .22f * noise(V3(X, Z, s / 5), 107) + .3f);
    float late = smoothstep(.55f, .92f, ring) * (1 - smoothstep(.94f, 1.f, ring));
    V3 pale = hex(0xF0C6AC), mid = hex(0xDDA287), dark = hex(0xB87460);
    V3 c = mix(mid, pale, clampf(.50f + .55f * strand + .35f * torn)); c = mix(c, dark, clampf(.34f * late + .42f * smoothstep(.72f, .98f, gouge)));
    c = c * (1 + .13f * hair);
    float smut = (1 - smoothstep(0.f, .55f, q)) * smoothstep(-.35f, .5f, fbm(V3(u / .07f, s / .2f, 0.f), 3, .5f, 2.f, 108)); c = mix(c, V3(.055f, .05f, .05f), .62f * smut);
    *col = c;
  }
  return p;
}
std::vector<float> woodCols(int lod) { return columns(lod == 0 ? 90 : lod == 1 ? 600 : 640); }
std::vector<float> woodRows(int lod) {
  std::vector<float> q; float d = lod == 0 ? .3f : lod == 1 ? .010f : .045f;
  for (float x = 0; x < 1; ) { q.push_back(x); float mm = x * 14; float st = lod == 1 ? (mm < 1.8f ? d : std::min(.15f, d + (mm - 1.8f) * .025f)) : d; x += st / 14; } if (q.back() < 1) q.push_back(1.f);
  return q;
}
Mesh woodMesh(int lod) {
  auto q = woodRows(lod), th = woodCols(lod);
  return surf(int(q.size()), th, [&](int i, float a, V3& p, V3& tx, V3& c, float& w) {
    float e = leadEdge(a), pe = paintEdge(a), s = mix(e, pe + .5f, q[i]); p = woodPoint(a, s, s - e, &c); if (s > pe) { float over = dot(p - axisPoint(s), radial(a)) - (hexR(a) - .055f); if (over > 0) p -= radial(a) * over; } tx = V3(a * 2.1f, s, 0); w = 1;
  });
}
Mesh paintMesh(int lod) {
  std::vector<float> q; float d = lod ? .028f : .4f; for (float x = 0; x < 92; x += d) { q.push_back(x); d = x < .60f ? d : std::min(d * 1.14f, x < 26 ? .40f : 2.5f); }
  auto th = columns(lod ? 460 : 72, .75f);
  return surf(int(q.size()), th, [&](int i, float a, V3& p, V3& tx, V3& c, float& w) {
    float x = q[i], s = paintEdge(a) + x, r = hexR(a), chip = .035f * std::max(0.f, noise(V3(a * 19, 1.f, 0.f), 111));
    float up = 1 - expf(-std::max(0.f, x) / (.030f + chip)); r += -.13f + .13f * up + .0045f * noise(V3(a * 5, s / 2.1f, 0.f), 112);
    { Cell dn = voronoi(V3(a * 3.5f / 2.6f, s / 3.4f, .5f), 1.f, 115); float rr = .10f + .16f * u01(hashu(dn.id, 2)); if (u01(hashu(dn.id, 3)) < .40f) r -= .030f * (1 - smoothstep(rr * .2f, rr, dn.f1)); }  // dents from the desk drawer
    p = axisPoint(s) + radial(a) * r; tx = V3(a * 3.6f, s, 0);
    float pw = .085f + .075f * noise(V3(a * 9, 3.f, 0.f), 114), prim = 1 - smoothstep(pw - .02f, pw + .02f, x + .035f * noise(V3(a * 46, x / .06f, 0.f), 113)); c = mix(V3(1.f), hex(0xEFE3BE) / hex(0xF4AE12), prim); w = 1 - prim;
  });
}

// irregular broken platelet: jagged outline, curled, with thickness and a delaminated second sheet
void addShard(Mesh& m, const Shard& s, float bright, int detail) {
  int n = detail > 1 ? 20 : detail ? 13 : 6, base = int(m.pos.size()); V3 h0 = hash3(s.seed, 1);
  auto put = [&](float x, float y, float z) {
    float cz = s.curl * x * x / std::max(s.size, 1e-5f) * .55f; V3 p = s.p + s.u * x + s.v * y + s.n * (z + cz);
    m.pos.push_back(p); m.tex.push_back(V3(x + h0.x, z * 3 + h0.y * 3, y + h0.z)); m.col.push_back(V3(bright)); m.w.push_back(h0.x);
  };
  std::array<V2, 20> o; float ph = h0.y * kTau;
  if (detail) {
    V2 c[7]; int nc = 5 + int(h0.z * 2.99f); for (int i = 0; i < nc; i++) { V3 h = hash3(s.seed, 10 + i); float a = ph + (i + .8f * (h.x - .5f)) * kTau / nc, r = s.size * (.72f + .42f * h.y); c[i] = {cosf(a) * r, sinf(a) * r * s.aspect}; }
    for (int i = 0; i < n; i++) { float x = i * nc / float(n); int k = int(x); x -= k; V2 a = c[k % nc], b = c[(k + 1) % nc]; V3 h = hash3(s.seed, 80 + i); float j = 1 + .13f * (h.x - .55f); x = clampf(x + .25f * (h.y - .5f) / nc); o[i] = {mix(a.x, b.x, x) * j, mix(a.y, b.y, x) * j}; }
  } else for (int i = 0; i < n; i++) { V3 h = hash3(s.seed, 10 + i); float a = ph + (i + .75f * (h.x - .5f)) * kTau / n, r = s.size * (.74f + .36f * h.y); o[i] = {cosf(a) * r, sinf(a) * r * s.aspect}; }
  auto layer = [&](float sc, float ox, float oy, float z0, float z1, bool mid) {
    int b = int(m.pos.size()); float jig = s.thick * .8f;
    put(ox, oy, z1);
    if (mid) for (int i = 0; i < n; i++) { V3 h = hash3(s.seed, 40 + i); put(ox + o[i].x * sc * .55f, oy + o[i].y * sc * .55f, z1 + jig * (h.x - .5f)); }
    int r1 = int(m.pos.size()); for (int i = 0; i < n; i++) put(ox + o[i].x * sc, oy + o[i].y * sc, z1 + jig * (hash1(s.seed, 60 + i) - .6f));
    for (int i = 0; i < n; i++) { int j = (i + 1) % n; if (mid) { m.tri.push_back({b, b + 1 + i, b + 1 + j}); m.tri.push_back({b + 1 + i, r1 + i, r1 + j}); m.tri.push_back({b + 1 + i, r1 + j, b + 1 + j}); } else m.tri.push_back({b, r1 + i, r1 + j}); }
    int e0 = int(m.pos.size()); for (int i = 0; i < n; i++) { V3 t = m.pos[r1 + i]; put(ox + o[i].x * sc, oy + o[i].y * sc, z1); m.pos.back() = t; } for (int i = 0; i < n; i++) put(ox + o[i].x * sc * .94f, oy + o[i].y * sc * .94f, z0);
    for (int i = 0; i < n; i++) { int j = (i + 1) % n; m.tri.push_back({e0 + i, e0 + n + i, e0 + n + j}); m.tri.push_back({e0 + i, e0 + n + j, e0 + j}); }
    if (detail) { int u0 = int(m.pos.size()); put(ox, oy, z0); for (int i = 0; i < n; i++) put(ox + o[i].x * sc * .94f, oy + o[i].y * sc * .94f, z0); for (int i = 0; i < n; i++) m.tri.push_back({u0, u0 + 1 + (i + 1) % n, u0 + 1 + i}); }
  };
  layer(1.f, 0, 0, -s.thick * .5f, s.thick * .5f, detail > 0);
  if (detail > 1) layer(.62f, s.size * .18f * (h0.x - .5f), s.size * .15f * (h0.z - .5f), s.thick * .4f, s.thick * 1.15f, false);
  // u,v,n may be left handed; make the winding agree with n
  if (dot(cross(s.u, s.v), s.n) < 0) { static thread_local int dummy; (void)dummy; for (size_t i = m.tri.size(); i-- > 0 && m.tri[i].a >= base;) std::swap(m.tri[i].b, m.tri[i].c); }
}
void addCrumb(Mesh& m, V3 c, float size, uint32_t seed, float ang) {  // angular lump, faceted
  static const V3 v[14] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}, {.58f, .58f, .58f}, {-.58f, .58f, .58f}, {.58f, -.58f, .58f}, {.58f, .58f, -.58f}, {-.58f, -.58f, .58f}, {-.58f, .58f, -.58f}, {.58f, -.58f, -.58f}, {-.58f, -.58f, -.58f}};
  static const int f[24][3] = {{0, 6, 8}, {0, 8, 12}, {0, 12, 9}, {0, 9, 6}, {1, 10, 7}, {1, 13, 10}, {1, 11, 13}, {1, 7, 11}, {2, 7, 6}, {2, 11, 7}, {2, 9, 11}, {2, 6, 9}, {3, 8, 10}, {3, 12, 8}, {3, 13, 12}, {3, 10, 13}, {4, 6, 7}, {4, 8, 6}, {4, 10, 8}, {4, 7, 10}, {5, 11, 9}, {5, 13, 11}, {5, 12, 13}, {5, 9, 12}};
  int b = int(m.pos.size()); Rng r(seed); V3 ax = r.dir(), sq3(r.f(.6f, 1.2f), r.f(.4f, .8f), r.f(.6f, 1.2f));
  for (int i = 0; i < 14; i++) { V3 p = v[i] * sq3 * (size * r.f(.62f, 1.2f)); p = rotateAxis(p, ax, ang + 6 * hash1(seed, 3)); m.pos.push_back(c + p); m.tex.push_back(p + hash3(seed, 4)); m.col.push_back(V3(.8f + .4f * hash1(seed, 5))); m.w.push_back(.3f); }
  for (auto& q : f) m.tri.push_back({b + q[0], b + q[1], b + q[2]});
}

struct FibLod { int sides, sub, skip; };
constexpr FibLod kLod[] = {{8, 2, 1}, {6, 1, 1}, {5, 1, 1}, {4, 1, 2}, {3, 1, 5}};  // points across, steps per node, node stride

struct FibJob { const Fib* f; const V3* p; const World* w; int lod; float fade; int v0, t0, rings; };
// collapsed cellulose ribbon: wide, thin, edges tucked into the sheet, uneven width, pinches and folds
void emitFibre(Mesh& m, const FibJob& J, float t, float trv) {
  const Fib& f = *J.f; const FibLod& L = kLod[J.lod]; const World& W = *J.w; int rings = J.rings, sd = L.sides;
  std::vector<V3> P, D; P.reserve(f.n); D.reserve(f.n);
  for (int i = f.a; i <= f.b; i += L.skip) { V3 d = W.fibDisp(f, i, t); D.push_back(d); P.push_back(J.p[i] + d); }
  int np = int(P.size()); float s = f.a * kNode, id = f.seed % 977 * .37f; V3 last = P[0];
  for (int r = 0; r < rings; r++) {
    int i = std::min(r / L.sub, np - 2); float x = (r - i * L.sub) / float(L.sub); V3 a = P[std::max(i - 1, 0)], b = P[i], c = P[i + 1], d = P[std::min(i + 2, np - 1)];
    float x2 = x * x, x3 = x2 * x; V3 p = (b * 2.f + (c - a) * x + (a * 2.f - b * 5.f + c * 4.f - d) * x2 + (b * 3.f - a - c * 3.f + d) * x3) * .5f;
    V3 T = normalize((c - a) + (a * 2.f - b * 5.f + c * 4.f - d) * (2 * x) + (b * 3.f - a - c * 3.f + d) * (3 * x2)); s += length(p - last); last = p;
    V3 S = normalize(cross(T, V3(0, 1, 0))), N = cross(S, T); float yRest = p.y - mix(D[i].y, D[i + 1].y, x), u = r / float(rings - 1);
    float endf = smoothstep(0.f, .09f, u) * smoothstep(0.f, .09f, 1 - u), wv = 1 + .42f * noise(V3(s / .13f, id, 2.f), 122) + .14f * noise(V3(s / .035f, id, 5.f), 125), sc = J.fade * mix(.18f, 1.f, endf) * wv;
    float cl = .11f + .19f * hash1(f.seed, 31), cv = (.35f + .65f * hash1(f.seed, 32)) * powf(fabsf(sinf(kPi * (s / cl + .35f * noise(V3(s / .21f, id, 4.f), 129) + id))), 7.f);  // cotton convolutions: the flat tube pinches as it turns
    sc *= 1 - .52f * cv; float puff = 1 + .85f * cv;
    float ph = (hash1(f.seed, 33) < .5f ? -.55f : .55f) * cv + f.phase + .42f * sinf(f.twist * s + f.seed % 7) * (f.twist != 0) + .13f * noise(V3(s / .3f, id, 0.f), 121), cp = cosf(ph), sp = sinf(ph), dd = 9, ll = 99, rut = .5f + .5f * noise(V3(s / .22f, id, 8.f), 126);
    bool mark = W.stroke(p.x, p.z, dd, ll) && dd < .34f && ll < trv; float fy = mark ? W.facetAt(ll) : 0;
    for (int j = 0; j < sd; j++) {
      float v = -1 + 2.f * j / (sd - 1), av = fabsf(v), dome = sqrtf(std::max(0.f, 1 - powf(av, 3.2f))) - .30f * rut * expf(-sq(v / .38f));
      float slope = -v * av * av * 2.0f + .30f * rut * 2 * v / sq(.38f) * expf(-sq(v / .38f)), jag = 1 + .16f * av * noise(V3(s / .028f, id, v > 0 ? 3.f : 9.f), 127);
      float X = f.w * .5f * v * jag, Y = f.th * (dome - .45f); if (J.lod < 2) Y += .0009f * noise(V3(v * 2.6f, s / .030f, id), 123);
      float A = (X * cp - Y * sp) * sc, B = X * sp * sc + Y * cp * puff * mix(.5f, 1.f, endf); V3 q = p + S * A + N * B; int k = J.v0 + r * sd + j;
      if (!f.lift && J.lod < 3 && (j == 0 || j == sd - 1)) q.y = std::min(q.y, p.y - f.th * .6f);
      V3 n = normalize(N - S * (slope * f.th / (f.w * .5f)) * .9f); if (sp != 0) n = rotateAxis(n, T, -ph);
      m.pos[k] = q; m.nrm[k] = n; m.tex[k] = V3(v * f.w * .5f, s, id);
      float g = 0; if (mark) g = W.band(q.x, q.z, trv) * smoothstep(fy - .013f, fy - .002f, yRest + B);
      float bite = smoothstep(.22f, .62f, g + .38f * noise(V3(q.x / .021f, 2.f, q.z / .013f), 128)) * (g > 0);  // graphite keys on to the high spots
      m.w[k] = std::max(bite, g * .55f); m.col[k] = mix(f.tint, V3(.085f, .087f, .098f), bite * .82f);
    }
  }
  int o = J.t0;
  for (int r = 0; r + 1 < rings; r++) for (int j = 0; j + 1 < sd; j++) { int a = J.v0 + r * sd + j, b = a + 1; m.tri[o++] = {a, a + sd, b + sd}; m.tri[o++] = {a, b + sd, b}; }
}

void addPaper(Scene& s, const View& V, float t, float trv, int matBase, int matFibre) {
  const World& W = world();
  const float hb = heroBlend(V.wd);
  // footprint of the frustum on the sheet
  float x0 = 1e9f, x1 = -1e9f, z0 = 1e9f, z1 = -1e9f;
  for (int i = 0; i < 4; i++) { V3 d = V.f + V.r * ((i & 1 ? 1.f : -1.f) * V.k * 1.08f) + V.u * ((i & 2 ? 1.f : -1.f) * V.ky * 1.08f); float l = d.y < -.02f ? V.c.pos.y / -d.y : 400; V3 p = V.c.pos + d * std::min(l, 400.f); x0 = std::min(x0, p.x); x1 = std::max(x1, p.x); z0 = std::min(z0, p.z); z1 = std::max(z1, p.z); }
  // --- continuous felt underneath: quadtree of tiles
  struct Tile { float x, z, s; }; std::vector<Tile> tiles, st{{-256, -256, 512}}; constexpr int Q = 20;
  while (!st.empty()) {
    Tile a = st.back(); st.pop_back(); V3 c(a.x + a.s / 2, 0, a.z + a.s / 2); float rad = a.s * .72f; bool see = V.sees(c, rad + .1f); V3 cp = V.c.pos; V3 near(clampf(cp.x, a.x, a.x + a.s), 0, clampf(cp.z, a.z, a.z + a.s));
    bool foc = false; { V3 q = V.c.pos + V.f * V.c.focusDistance; foc = q.x > a.x - a.s * .3f && q.x < a.x + a.s * 1.3f && q.z > a.z - a.s * .3f && q.z < a.z + a.s * 1.3f; }
    float want = std::max(.0092f, mix(6.2f, 5.4f, hb) * std::max(length(near - cp) * 2 * V.ky / 1440, foc ? 0.f : V.res(c)));
    if (see && V.wd > 4.3f) { float d, l; bool on = false; for (int i = 0; i < 81 && !on && a.s < 6; i++) on = W.stroke(a.x + (i % 9) * a.s / 8, a.z + (i / 9) * a.s / 8, d, l) && d < .35f; if (on) want = std::min(want, .055f); }
    if (see && a.s / Q > want && a.s > .2f) { float h = a.s / 2; for (int i = 0; i < 4; i++) st.push_back({a.x + (i & 1) * h, a.z + (i >> 1) * h, h}); } else tiles.push_back(a);
  }
  Mesh b; constexpr int R = Q + 3; int nt = int(tiles.size()); b.pos.resize(size_t(nt) * R * R); b.col.resize(b.pos.size()); b.w.resize(b.pos.size()); b.tri.resize(size_t(nt) * (R - 1) * (R - 1) * 2);
  V3 tp = W.tip(t);
  bool hero = hb > 0;
  b.nrm.resize(b.pos.size());
  parallelFor(nt, [&](int k) {
    const Tile& a = tiles[k]; size_t v = size_t(k) * R * R, q = size_t(k) * (R - 1) * (R - 1) * 2; float d = a.s / Q;
    for (int j = 0; j < R; j++) for (int i = 0; i < R; i++) {  // the outer ring is a real sample for normals first, a skirt afterwards
      float x = a.x + (i - 1) * d, z = a.z + (j - 1) * d, h = W.sheetH(x, z), g = W.band(x, z, trv), dd, ll; size_t id = v + j * R + i;
      float fines = noise(V3(x / .034f, 0.f, z / .034f), 131); h += .0022f * fines * clampf(.05f / d);
      float tooth = smoothstep(-.40f, .30f, noise(V3(x / .10f, 3.f, z / .09f), 132) + 6 * (h - W.sheet - .004f));
      if (hero) {
        const float h0 = h, tooth0 = tooth; h = std::min(h, W.pressed(x, z, trv, t)); float un = tp.y + W.underside(x - tp.x, z - tp.z) - .0035f; h = std::min(h, std::max(un, h - .05f));
        if (W.stroke(x, z, dd, ll) && g > 0) tooth = smoothstep(.20f, .62f, smoothstep(W.facetAt(ll) - .017f, W.facetAt(ll) - .003f, W.sheetH(x, z)) + .40f * noise(V3(x / .023f, 5.f, z / .014f), 134));
        h = mix(h0, h, hb); tooth = mix(tooth0, tooth, hb);
      }
      b.pos[id] = V3(x, h, z); float c = 1 + .035f * noise(V3(x / 1.9f, 1.f, z / 1.7f), 133) + .03f * fines, gg = g * tooth; b.w[id] = g * mix(.25f, 1.f, tooth); b.col[id] = mix(V3(c, c, c * .995f), V3(.095f, .097f, .108f), gg * .80f);
    }
    auto at = [&](int i, int j) -> V3& { return b.pos[v + j * R + i]; };
    for (int j = 1; j < R - 1; j++) for (int i = 1; i < R - 1; i++) b.nrm[v + j * R + i] = normalize(V3(at(i - 1, j).y - at(i + 1, j).y, 2 * d, at(i, j - 1).y - at(i, j + 1).y));
    for (int j = 0; j < R; j++) for (int i = 0; i < R; i++) if (i == 0 || j == 0 || i == R - 1 || j == R - 1) { int I = std::clamp(i, 1, R - 2), J = std::clamp(j, 1, R - 2); size_t id = v + j * R + i, in = v + J * R + I; b.pos[id] = b.pos[in] - V3(0, d * .6f + .003f, 0); b.nrm[id] = b.nrm[in]; b.col[id] = b.col[in]; b.w[id] = b.w[in]; }
    for (int j = 0; j + 1 < R; j++) for (int i = 0; i + 1 < R; i++) { int A = int(v) + j * R + i; b.tri[q++] = {A, A + R, A + R + 1}; b.tri[q++] = {A, A + R + 1, A + 1}; }
  }, 8);
  b.tex = b.pos; s.add(std::move(b), matBase);

  // --- fibres
  std::vector<FibJob> jobs; std::vector<std::vector<V3>> loose; std::vector<Fib> lf; std::vector<std::pair<int, int>> lk; auto lodOf = [](float r) { return r < .0021f ? 0 : r < .0042f ? 1 : r < .0095f ? 2 : r < .022f ? 3 : 4; };
  auto keep = [](float pri, float r, float& fade) { float D = std::min(1.f, sq(.0046f / std::max(r, 1e-5f))); float k = (pri - (1 - D)) / std::max(.04f * D, 1e-4f); fade = clampf(k); return k > 0; };
  for (const Fib& f : W.fib) {
    if (f.b <= f.a || !V.sees(f.c, f.rad)) continue;
    float r = 1e9f, fade; for (int i = 0; i < f.n; i += 4) r = std::min(r, V.res(W.node[f.first + i])); if (!keep(f.pri, r, fade)) continue;
    jobs.push_back({&f, &W.node[f.first], &W, lodOf(r), fade * std::max(1.f, std::min(1.6f, r / .014f)), 0, 0, 0});
  }
  x0 = std::max(x0 - 1.5f, -110.f); x1 = std::min(x1 + 1.5f, 110.f); z0 = std::max(z0 - 1.5f, -160.f); z1 = std::min(z1 + 1.5f, 60.f);
  for (int cz = int(floorf(z0)); cz < z1; cz++) for (int cx = int(floorf(x0)); cx < x1; cx++) {
    V3 c(cx + .5f, 0, cz + .5f); if (cx + .5f > NX0 && cx + .5f < NX1 && cz + .5f > NZ0 && cz + .5f < NZ1) continue; if (!V.sees(c, 1.2f)) continue; float r = V.res(c);
    for (int k = 0; k < int(kFibDens); k++) {
      float fade, pri = 1 - (k + .5f) / kFibDens; if (!keep(pri, r, fade)) break;
      Rng g(hash3i(cx, k, cz, 555)); Fib f; f.seed = g.s; f.w = clampf(.0195f * expf(.36f * g.gauss()), .010f, .037f); f.th = .006f; float br = g.f(.95f, 1.02f); f.tint = V3(br, br * .99f, br * .965f); f.pri = pri;
      float len = clampf(.70f * expf(.60f * g.gauss()), .3f, 2.2f), a = g.f(0, kTau), up = W.sheet + g.f(.001f, .007f), wob = g.f(0, 99), bend = g.gauss() * .9f; f.n = std::max(6, int(len / .09f)); f.a = 0; f.b = f.n - 1; std::vector<V3> p; V3 q(cx + g.f(), 0, cz + g.f());
      for (int i = 0; i < f.n; i++) { q.y = toothH(q.x, q.z) + up + .008f * noise(V3(i * .25f, wob, 0.f), 141); p.push_back(q); a += (bend * 1.4f + 5.5f * noise(V3(i * .33f, wob, 5.f), 142)) * .09f; q += V3(cosf(a), 0, sinf(a)) * .09f; }
      lk.push_back({int(lf.size()), std::max(3, lodOf(r))}); lf.push_back(f); loose.push_back(std::move(p)); f.pri = fade; lf.back().pri = fade * std::max(1.f, std::min(1.6f, r / .014f));
    }
  }
  for (auto [i, l] : lk) jobs.push_back({&lf[i], loose[i].data(), &W, l, lf[i].pri, 0, 0, 0});
  int nv = 0, nq = 0; for (FibJob& j : jobs) { const FibLod& L = kLod[j.lod]; int len = j.f->b - j.f->a, np = len / L.skip + 1; if (np < 3) { j.lod = std::min(j.lod, 2); np = len + 1; } const FibLod& M = kLod[j.lod]; j.rings = (np - 1) * M.sub + 1; j.v0 = nv; j.t0 = nq; nv += j.rings * M.sides; nq += (j.rings - 1) * (M.sides - 1) * 2; }
  Mesh m; m.pos.resize(nv); m.nrm.resize(nv); m.tex.resize(nv); m.col.resize(nv); m.w.resize(nv); m.tri.resize(nq);
  parallelFor(int(jobs.size()), [&](int i) { emitFibre(m, jobs[i], t, trv); }, 16);
  if (nq) s.add(std::move(m), matFibre);
  if (hb > 0) for (const Fuzz& z : W.fuzz) {
    const float gk = growIn(hb, uint32_t(&z - W.fuzz.data())); if (gk <= 0) continue;
    if (!V.sees(z.c, .25f) || V.res(z.c) > .006f) continue; std::vector<V3> p = z.p; float pressed = z.ell < 90 ? smoothstep(-.22f, .04f, trv - z.ell) : 0.f, back = z.ell < 90 ? .45f * (1 - expf(-std::max(0.f, t - W.timeAt(z.ell) - .3f) * 1.6f)) : 0.f;
    float base = std::min(p.front().y, p.back().y); for (V3& q : p) { q.y = mix(q.y, std::min(q.y, W.facetAt(std::min(z.ell, trv)) - .002f), pressed * (1 - back)); q.x += pressed * (1 - back) * .02f; }
    const float zr = z.r * gk; s.curve(p, {zr, zr * .9f, zr * .8f, zr * .8f, zr * .7f, zr * .55f, zr * .3f}, matFibre, 2, V3(1.f, .99f, .97f), 0.f);
  }
}

// flake released from the lead: elastic snap, air drag, slow tumble, then rest on the fibres
struct Pose { V3 p, u, v, n; float curl; };
bool flyerPose(const Flyer& f, float t, Pose& o) {
  const World& W = world(); if (t < f.tPeel) return false;
  auto frame = [&](float open, V3& u, V3& v, V3& n) { V3 tang = normalize(cross(f.hinge, f.nrm)); n = rotateAxis(f.nrm, f.hinge, -open); u = rotateAxis(tang, f.hinge, -open); v = f.hinge; };
  float g = clampf((t - f.tPeel) / (f.tFree - f.tPeel)), open = .08f + 1.25f * g * g * (.35f + .65f * g); V3 off = f.nrm * (f.size * .10f);
  if (t <= f.tFree) { frame(open, o.u, o.v, o.n); o.p = W.tip(t) + f.anchor + off + o.u * (f.size * .75f * g) - f.nrm * (f.size * .25f * (1 - g)); o.curl = f.curl * (1 + .9f * g); return true; }
  frame(1.33f, o.u, o.v, o.n); V3 p = W.tip(f.tFree) + f.anchor + off + o.u * (f.size * .75f), v = f.v0 + V3(penSpeed(f.tFree) * .55f, 0, 0); float age = t - f.tFree, ang = 0, spin = f.spin; constexpr float dt = 1 / 240.f; float rest = -1; int own = -1;
  for (float x = 0; x < age; x += dt) {
    float h = std::min(dt, age - x); V3 wind = V3(noise(p * 1.4f + V3(0, x * .5f, 0), 151), .5f * noise(p * 1.4f + V3(7, x * .5f, 0), 152), noise(p * 1.4f + V3(0, x * .5f, 9), 153)) * .22f; V3 a = (wind - v) * (1 / f.tau) + V3(0, -2.7f, 0); v += a * h; p += v * h; ang += spin * h; spin *= 1 - h * .55f;
    float gy = W.top(p.x, p.z, &own) + f.thick + .001f + f.size * .35f; if (p.y < gy) { p.y = gy; rest = x; break; }
  }
  o.curl = f.curl * 1.9f; auto rot = [&](V3 q) { return rotateAxis(q, f.spinAxis, ang); }; o.u = rot(o.u); o.v = rot(o.v); o.n = rot(o.n);
  if (rest >= 0) {  // topple flat over a few frames, then move with the fibre that caught it
    V3 want = normalize(V3(.25f * (hash1(f.seed, 7) - .5f), 1, .25f * (hash1(f.seed, 8) - .5f))); if (dot(o.n, want) < 0) want = -want; float k = 1 - expf(-(age - rest) * 9.f); V3 n = normalize(mix(o.n, want, k * .92f)); V3 u = normalize(o.u - n * dot(o.u, n)); o.v = normalize(cross(n, u)) * (dot(cross(n, u), o.v) < 0 ? -1.f : 1.f); o.n = n; o.u = u;
    p.y -= f.size * .35f * k; if (own >= 0) { const Fib& fb = W.fib[W.nodeFib[own]]; int kf = own - fb.first; p += W.fibDisp(fb, kf, t) - W.fibDisp(fb, kf, f.tFree + rest); }
  }
  o.p = p; return true;
}

// one sheet of a book at time t.  j = 0 is the sheet that touches the paper first
void bookSheet(const Book& b, int j, float t, Shard& o) {
  const World& W = world(); const float g = clampf((t - b.t0) / (b.t1 - b.t0)), slipEnd = .62f;
  auto hold = [&](float x) { return 1 - smoothstep(0.f, slipEnd, clampf((x - b.t0) / (b.t1 - b.t0))); };  // share of the pencil's motion still followed
  V3 base = W.tip(std::min(t, b.t0)) + b.anchor;
  if (t > b.t0) for (float x = b.t0, e = std::min(t, b.t1); x < e; x += 1 / 240.f) { float h = std::min(1 / 240.f, e - x); base += (W.tip(x + h) - W.tip(x)) * hold(x + h * .5f); }
  V3 n0 = b.nrm, down = normalize(V3(0, -1, 0) + n0 * n0.y), side = normalize(cross(n0, down)); down = rotateAxis(down, n0, b.turn * .4f); side = rotateAxis(side, n0, b.turn * .4f);
  float fall = smoothstep(.22f, .90f, g); fall = mix(fall, fall * fall, .55f);                 // topples slowly, then quickly
  float wob = g >= .90f || t > b.t1 ? 1.f : 0.f, age = t - mix(b.t0, b.t1, .90f); wob *= .16f * expf(-age * 7.f) * sinf(age * 30.f);
  V3 flat = normalize(V3(.10f * (hash1(b.seed, 4) - .5f), 1, .16f * hash1(b.seed, 5))), hinge = cross(n0, flat); float full = atan2f(length(hinge), dot(n0, flat)); hinge = normalize(hinge); float an = full * fall + wob * (fall > 0 ? 1.f : 0.f);
  V3 n = rotateAxis(n0, hinge, an), u = rotateAxis(down, hinge, an), v = rotateAxis(side, hinge, an);
  float lay = smoothstep(.02f + .05f * j, .55f + .05f * j, g), th = b.size * .040f + .0007f; 
  int own = -1; V3 rest = base + V3(-b.size * .15f, 0, b.size * .25f); W.top(rest.x, rest.z, &own); float ground = W.rideOn(rest.x, rest.z).y + .0040f;
  V3 p = mix(base + n0 * (.0015f + b.size * .06f), V3(rest.x, ground, rest.z), 0.f); p.x = mix(p.x, rest.x, fall); p.z = mix(p.z, rest.z + .004f, fall);
  float lowest = b.size * (.80f * fabsf(u.y) + .55f * b.aspect * fabsf(v.y)); p.y = mix(p.y, ground + lowest, smoothstep(.10f, .55f, g)); p.y = std::max(p.y, mix(p.y, ground + lowest, fall));
  float k = j - .5f * (b.sheets - 1); V3 h = hash3(b.seed, 20 + j);
  p += n * (th * k * (1.f + .5f * lay) + (fall > 0 ? th * .5f * b.sheets * fall : 0.f)) - u * (b.size * .30f * k * lay) + v * (b.size * .16f * (h.x - .5f) * lay);
  if (g >= 1 && own >= 0) { const Fib& f = W.fib[W.nodeFib[own]]; int kf = own - f.first; p += W.fibDisp(f, kf, t) - W.fibDisp(f, kf, b.t1); }
  float yaw = (h.y - .5f) * .35f * lay; o.p = p; o.n = n; o.u = u * cosf(yaw) + v * sinf(yaw); o.v = v * cosf(yaw) - u * sinf(yaw);
  o.size = b.size * (1.f - .10f * fabsf(k)) * (.92f + .16f * h.z); o.aspect = b.aspect; o.thick = th * .62f; o.curl = (.10f + .32f * h.x) * lay; o.seed = b.seed + 977 * j;
}

void addGraphite(Scene& s, const View& V, float t, float tq, float trv, int mFlake) {
  const World& W = world(); V3 tp = W.tip(t); const float hb = heroBlend(V.wd); if (hb <= 0) return;
  Mesh a; for (const Shard& q : W.plates) { Shard c = q; if (!V.sees(W.tip(tq) + q.p, .03f) || dot(q.n, V.f) > .55f) continue; float r = V.res(W.tip(tq) + q.p); if (r > q.size * .7f) continue; const float gk = growIn(hb, q.seed); if (gk <= 0) continue; c.size *= gk; c.p += tp; addShard(a, c, .75f + .5f * hash1(q.seed, 2), r < .0016f && q.size > .008f ? 1 : 0); }
  if (!a.tri.empty()) { a.computeNormals(); s.add(std::move(a), mFlake); }
  Mesh d; float tr0 = W.travel(tq); for (const Deposit& q : W.dep) {
    if (q.born > tr0 + .06f || !V.sees(q.s.p, .03f)) continue; float r = V.res(q.s.p); if (r > q.s.size * .8f) continue; const float gk = growIn(hb, q.s.seed); if (gk <= 0) continue; Shard c = q.s; c.size *= gk; const Fib& f = W.fib[q.fib]; V3 u = W.fibDisp(f, q.node, t);
    c.p += u; float cap = tp.y + W.underside(c.p.x - tp.x, c.p.z - tp.z) - c.thick; if (c.p.y > cap) c.p.y = cap; addShard(d, c, q.bright, r < .0016f && c.size > .009f ? 1 : 0);
  }
  if (!d.tri.empty()) { d.computeNormals(); s.add(std::move(d), mFlake); }
  Mesh f; for (const Flyer& q : W.fly) { Pose p0, p; if (!flyerPose(q, tq, p0) || !V.sees(p0.p, .05f)) continue; const float gk = growIn(hb, q.seed); if (gk <= 0) continue; flyerPose(q, std::max(t, q.tPeel), p); Shard c; c.p = p.p; c.u = p.u; c.v = p.v; c.n = p.n; c.size = q.size * gk; c.aspect = q.aspect; c.thick = q.thick; c.curl = p.curl; c.seed = q.seed; addShard(f, c, 1.1f, 2); }
  if (!f.tri.empty()) { f.computeNormals(); s.add(std::move(f), mFlake); }
  Mesh bk; for (const Book& q : W.book) {
    if (!V.sees(W.tip(std::min(tq, q.t1)) + q.anchor, .1f)) { Shard at; bookSheet(q, 0, tq, at); if (!V.sees(at.p, .1f) && (tq < q.t1 || !V.sees(W.tip(q.t0) + q.anchor, .8f))) continue; }
    for (int j = 0; j < q.sheets; j++) { Shard c; bookSheet(q, j, t, c); addShard(bk, c, 1.12f + .2f * hash1(q.seed, 50 + j), 2); }
  }
  if (!bk.tri.empty()) { bk.computeNormals(); s.add(std::move(bk), mFlake); }
  Mesh c; c.flat = true; for (const Crumb& q : W.crumb) {
    if (tq < q.t0) continue; auto slip = [&](float x) { constexpr float w = .09f; return x < q.t1 - w ? x : x < q.t1 + w ? q.t1 - sq(q.t1 + w - x) / (4 * w) : q.t1; };  // pushed grains drop behind over a few frames
    auto at = [&](float tt) { float g = clampf((tt - q.t0) / (q.t1 - q.t0)), an = mix(q.a0, q.a1, g * g * (3 - 2 * g)); V3 b = W.tip(slip(tt)); return V3(b.x + cosf(an) * q.r0 + .02f, 0, b.z + sinf(an) * q.r0); };
    V3 p = at(t); p += W.rideOn(p.x, p.z, t); p.y += q.size * .55f + .002f + q.h * (1 - smoothstep(q.t1 - .3f, q.t1, t));
    if (!V.sees(at(tq), .1f)) continue; const float gk = growIn(hb, q.seed); if (gk <= 0) continue; addCrumb(c, p, gk * q.size * smoothstep(q.t0, q.t0 + .2f, t + 1e-3f), q.seed, 5.f * slip(t));
  }
  if (!c.tri.empty()) { for (V3& x : c.tex) (void)x; s.add(std::move(c), mFlake); }
}

}  // namespace

void build_pencil(Scene& s, float t) {
  const World& W = world();
  t = clampf(t, 0.f, 8.1f); float tq = floorf(t * kFps + .02f) / kFps, trv = W.travel(t);  // every selection uses the frame start, so shutter pairs match
  s.cam = cameraAt(t); View V(cameraAt(tq));

  // ---- materials
  Mat g; g.name = "graphite"; g.color = V3(.150f, .152f, .158f); g.metal = .84f; g.ior = 2.0f; g.rough = .43f; g.aniso = .35f; g.anisoAxis = V3(0, 1, 0);
  { Detail d; d.pat = Pat::Fbm; d.size = V3(.011f); d.octaves = 4; d.bump = .0016f; g.add(d); }
  { Detail d; d.pat = Pat::Cells; d.size = V3(.0085f, .014f, .0085f); d.lo = .80f; d.hi = .92f; d.rough = -.20f; d.color = V3(.27f, .272f, .28f); d.colorMix = .55f; d.bump = .0007f; g.add(d); }
  { Detail d; d.pat = Pat::Brushed; d.size = V3(.007f, .012f, .007f); d.octaves = 3; d.bump = .0010f; d.rough = .08f; g.add(d); }
  { Detail d; d.pat = Pat::Fbm; d.size = V3(.05f, .004f, .05f); d.useW = true; d.rough = -.17f; d.color = V3(.22f, .222f, .23f); d.colorMix = .6f; g.add(d); }
  int mLead = s.mat(g);
  Mat k; k.name = "graphite flake"; k.color = V3(.170f, .172f, .180f); k.metal = .88f; k.ior = 2.f; k.rough = .36f;
  { Detail d; d.pat = Pat::Fbm; d.size = V3(.006f); d.octaves = 3; d.bump = .0006f; d.rough = .16f; k.add(d); }
  { Detail d; d.pat = Pat::Scratches; d.size = V3(.004f); d.bump = -.0003f; d.rough = .1f; k.add(d); }
  int mFlake = s.mat(k);
  Mat w; w.name = "cedar"; w.rough = .55f; w.spec = .8f; w.aniso = .6f; w.sheen = .12f; w.sheenColor = V3(1.f, .85f, .7f);
  { Detail d; d.pat = Pat::Brushed; d.size = V3(.013f, .020f, .013f); d.bump = .0040f; d.color = hex(0xC98A70); d.colorMix = .30f; w.add(d); }
  { Detail d; d.pat = Pat::Fbm; d.size = V3(.05f, .5f, .05f); d.bump = .006f; w.add(d); }
  int mWood = s.mat(w);
  Mat y; y.name = "yellow lacquer"; y.color = hex(0xF4AE12); y.rough = .42f; y.coat = 1; y.coatRough = .045f;
  { Detail d; d.pat = Pat::Fbm; d.size = V3(1.1f); d.octaves = 2; d.bump = .004f; y.add(d); }
  { Detail d; d.pat = Pat::Scratches; d.size = V3(.9f); d.bump = -.0012f; d.coat = -.15f; y.add(d); }
  { Detail d; d.pat = Pat::Speckle; d.size = V3(.35f); d.lo = .6f; d.color = V3(.75f, .62f, .4f); d.colorMix = .25f; y.add(d); }
  int mPaint = s.mat(y);
  V3 cotton = srgb(.945f, .922f, .872f), dark(.036f, .036f, .039f);
  Mat b; b.name = "cotton felt"; b.color = cotton * .93f; b.rough = .85f; b.spec = .4f;
  { Detail d; d.pat = Pat::Ridged; d.size = V3(.16f, .16f, .16f); d.octaves = 4; d.warp = .7f; d.bump = .012f; d.color = cotton * 1.02f; d.colorMix = .4f; b.add(d); }
  { Detail d; d.pat = Pat::Fbm; d.size = V3(.028f); d.octaves = 4; d.lo = .30f; d.hi = .52f; d.useW = true; d.color = dark; d.colorMix = .93f; d.rough = -.38f; b.add(d); }
  int mBase = s.mat(b);
  Mat f; f.name = "cotton fibre"; f.color = cotton; f.rough = .50f; f.spec = .75f; f.sheen = .15f; f.thin = true; f.diffTrans = .30f;
  { Detail d; d.pat = Pat::Brushed; d.size = V3(.0022f, .0016f, .0022f); d.octaves = 2; d.bump = .0005f; f.add(d); }
  { Detail d; d.pat = Pat::Fbm; d.size = V3(.0095f, .013f, .0095f); d.octaves = 4; d.lo = .26f; d.hi = .46f; d.useW = true; d.color = dark; d.colorMix = .95f; d.rough = -.18f; d.bump = .0008f; f.add(d); }
  int mFibre = s.mat(f);

  // ---- pencil
  V3 tp = W.tip(t); Xf X = move(tp); int lod = V.wd < 3.1f ? 0 : V.wd < 9 ? 1 : 2;
  static const std::array<Mesh, 9> parts = [] { std::array<Mesh, 9> m; for (int i = 0; i < 3; i++) { m[i] = leadMesh(i); m[3 + i] = woodMesh(i); m[6 + i] = paintMesh(i); } return m; }();
  static const std::array<Morph, 3> mor = {morphOf(parts[0], leadRows(0), leadCols(0), parts[1], leadRows(1), leadCols(1)), morphOf(parts[1], leadRows(1), leadCols(1), parts[2], leadRows(2), leadCols(2)), morphOf(parts[4], woodRows(1), woodCols(1), parts[5], woodRows(2), woodCols(2))};
  constexpr float kFar = 24.f, kMid = 12.f, kNear = 4.4f, kHero = 3.f;  // frame widths between which each level slides into the next
  auto slide = [&](float a, float b) { return 1 - smoothstep(logf(b), logf(a), logf(V.wd)); };
  s.add(V.wd < kNear ? morphed(mor[0], slide(kNear, kHero)) : V.wd < kFar ? morphed(mor[1], slide(kFar, kMid)) : parts[2], mLead, X);
  s.add(lod == 0 ? parts[3] : V.wd < kFar ? morphed(mor[2], slide(kFar, kMid)) : parts[5], mWood, X); s.add(parts[6 + (lod == 2)], mPaint, X);
  if (lod) {  // frayed cedar slivers along the torn edge and on the cone
    Rng r(606); for (int i = 0; i < 170; i++) {
      float th = r.f(-1.9f, 1.9f), e = leadEdge(th), q = i < 90 ? r.f(-.02f, .25f) : r.f(.3f, 9.f), len = r.f(.12f, .5f) * (i < 90 ? .8f : 1.3f), up = r.f(.01f, .07f) * (i < 90 ? 1.f : .8f), sw = r.gauss() * .05f, wd = r.f(.003f, .010f), tone = r.f(.75f, 1.1f); std::vector<V3> p; std::vector<float> rr;
      for (int j = 0; j < 7; j++) { float x = j / 6.f, ss = e + q + .10f - len * x; V3 c = woodPoint(th + sw * x * x, std::max(ss, e + .01f), std::max(ss - e, .06f)); if (ss < e + .01f) c = c + axes().a * (ss - e - .01f); p.push_back(tp + c + radial(th) * (up * x * x + .004f)); rr.push_back(wd * (1.05f - .85f * x)); }
      s.curve(p, rr, mWood, 3, hex(0xDCA583) * tone, 1);
    }
  }
  addPaper(s, V, t, trv, mBase, mFibre);
  addGraphite(s, V, t, tq, trv, mFlake);

  // ---- light: big warm window behind-left raking the fibres, cool strip for the graphite sheen, soft lens-side fill
  s.softbox(V3(-235, 135, -170), V3(0, 0, 0), 150, 120, V3(30.f, 27.0f, 22.8f), .35f);
  s.softbox(V3(-215, 105, 150), V3(0, 3, 0), 46, 170, V3(6.6f, 6.9f, 7.5f), .45f);
  s.softbox(V3(230, 130, -100), V3(0, 4, 0), 46, 170, V3(7.0f, 7.7f, 9.0f), .4f);
  s.env.top = V3(.21f, .215f, .23f); s.env.horizon = V3(.12f, .115f, .11f); s.env.bottom = V3(.07f, .06f, .05f); s.env.bgCenter = V3(.42f, .38f, .33f); s.env.bgEdge = V3(.16f, .14f, .12f);
  s.post.exposure = -.55f; s.post.contrast = 1.16f; s.post.saturation = 1.04f; s.post.bloom = .035f; s.post.vignette = .22f;
}
