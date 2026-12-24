// Shot 03 - a razor draw-cuts a three-ply nylon thread, filament by filament.
//
// Every filament is simulated (XPBD: stretch, bending, crimp, filament-filament contact with friction, wedge
// contact with the blade). Nothing about WHEN a filament fails is written down anywhere. The edge bites into each one
// by the work it does there (contact force times slip, against the specific cutting work of the polymer); what is left
// of the section carries the filament's tension and tears when its true stress says so. An overloaded strand yields
// and draws, though in this shot the notch lets go first. The blade sits in a sprung holder and is lifted by what it presses on; the grips pull with a spring and a
// hanging weight, so every failure loads the rest. Scripted are only the holder's path (approach, one steady
// feed, lift off) and the playback speed.
// The loose fuzz is simulated as well: several hundred fine hairs, loops and strands that span the cut, plus fibrils
// torn off every severed end. Each is an elastic rod rooted in a moving filament, with inertia, natural curl, air
// drag, contact with yarn and blade, and its own strain limit (one way: a hair is too light to move the yarn).
// The run is deterministic and cached on first use: build_nylon stays a pure function of t.
#include "scene_api.h"
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {
namespace ny {

// ---- thread ---------------------------------------------------------------------------------
constexpr int PLY = 3, FPP = 331, NF = PLY * FPP, SKIN = 217;  // from SKIN on: the two outer shells of a ply
constexpr float RF = .0092f;                 // filament radius
constexpr float RP = .205f, RC = .236f;      // ply radius, ply centre radius
constexpr float PITCH = 3.3f, FPITCH = 4.6f; // ply lay, filament lay (opposite hand)
constexpr float HL = 5.f;                    // simulated half length, grips at +-HL
// ---- time -----------------------------------------------------------------------------------
constexpr int FPS = 60, NFR = 8 * FPS + 4;
constexpr int SUB = 14;
constexpr float DT0 = 1.f / (FPS * SUB);
constexpr uint32_t SIMV = 38;                // bump when the physics changes: guards the optional disk cache
constexpr int WAKE = 126;                    // nothing touches the thread before this frame, so it rests
// ---- blade ----------------------------------------------------------------------------------
constexpr float BT = .11f, BH = .62f;        // half thickness, bevel height
constexpr float TILT = .30f;                 // edge obliqueness (rad): the near end rides higher
const V3 EDGE{0, sinf(TILT), cosf(TILT)};    // along the edge, towards camera
const V3 UP{0, cosf(TILT), -sinf(TILT)};     // up the blade face

// Persistent workers: the solver issues a few hundred thousand tiny parallel loops.
class Pool {
  std::vector<std::thread> th; std::mutex m; std::condition_variable go, done;
  const std::function<void(int)>* fn = nullptr; std::atomic<int> next{0}; int n = 0, grain = 1, busy = 0; uint64_t gen = 0; bool quit = false;
  void work() { for (int i; (i = next.fetch_add(grain)) < n;) for (int j = i, e = std::min(n, i + grain); j < e; j++) (*fn)(j); }
 public:
  Pool() {
    const char* e = getenv("MICRO_THREADS");
    int k = std::clamp(e ? atoi(e) : int(std::thread::hardware_concurrency()), 1, 16) - 1;
    for (int i = 0; i < k; i++) th.emplace_back([this] {
      uint64_t seen = 0;
      for (;;) {
        { std::unique_lock<std::mutex> l(m); go.wait(l, [&] { return quit || gen != seen; }); if (quit) return; seen = gen; }
        work();
        { std::lock_guard<std::mutex> l(m); if (--busy == 0) done.notify_one(); }
      }
    });
  }
  ~Pool() { { std::lock_guard<std::mutex> l(m); quit = true; } go.notify_all(); for (auto& t : th) t.join(); }
  void run(int count, const std::function<void(int)>& f, int g) {
    { std::lock_guard<std::mutex> l(m); fn = &f; n = count; grain = g; next = 0; busy = int(th.size()); gen++; }
    go.notify_all(); work();
    std::unique_lock<std::mutex> l(m); done.wait(l, [&] { return busy == 0; });
  }
};

struct Key { float t, v; };
template <int N> float track(const Key (&k)[N], float t) {  // monotone cubic
  if (t <= k[0].t) return k[0].v;
  if (t >= k[N - 1].t) return k[N - 1].v;
  int i = 0;
  while (t > k[i + 1].t) i++;
  auto d = [&](int a) { return (k[a + 1].v - k[a].v) / (k[a + 1].t - k[a].t); };
  auto m = [&](int a) {
    if (a == 0) return d(0) * .5f;
    if (a == N - 1) return d(N - 2) * .5f;
    float p = d(a - 1), q = d(a);
    return p * q <= 0 ? 0.f : 2 * p * q / (p + q);
  };
  float h = k[i + 1].t - k[i].t, u = (t - k[i].t) / h, u2 = u * u, u3 = u2 * u;
  return (2 * u3 - 3 * u2 + 1) * k[i].v + (u3 - 2 * u2 + u) * h * m(i) + (3 * u2 - 2 * u3) * k[i + 1].v + (u3 - u2) * h * m(i + 1);
}
// ---- mechanics --------------------------------------------------------------------------------
// Units: mm, s, N; stress over E and tension over E A have none.
// Material: high-tenacity PA 6.6 yarn (data sheet of Hailide PH25-6, 2800 dtex: 4.7 cN/dtex at 10.8 % elongation, breaks at
// 8.4 cN/dtex and 20.0 %). The 993 filaments of about 18 um at 1140 kg/m^3 make 2807 dtex, so the same yarn. In stress: 536 MPa
// at 10.8 %, 958 MPa at 20 %, i.e. E = 5.2 GPa and almost straight to the break. Such fibre hardly necks: it thins about 9 %.
//
//   stretch      e = l / L - 1,  tension T = E A e                      T below is carried as T / EA (= elastic strain)
//   bending      M = E I (k - k0),  I = pi r^4 / 4                      k0 = heat-set lay and crimp
//   true stress  s = T (1 + T) p / a                                    p = plastic stretch, a = share of the section left
//   yield        dp/dt = p * FLOW * (s / sy - 1),  sy = YIELD + HARD * (p - 1)
//   rupture      dD/dt = exp((s - S) / KIN) / KTAU, breaks at D = 1     Zhurkov kinetics; S per filament from a Weibull law
//   edge         G w dd = F dd + mu F ds                                Atkins: energy balance of a slicing cut, d = depth, w = chord
//                G = CUTWORK * (1 - (s / S)^2)                          a stressed section takes less work to part
//   tear         the cut ends at the depth where T / a(d) reaches the strength: what is left lets go at once
//   holder       m y'' = F - k y - c y'                                 blade on a sprung mount
//   grips        m g'' = W + (T0 - W) max(0, 1 - g / TRAVEL) - sum T - c g'
//   contact      Coulomb friction, .22 filament on filament, .18 on the flanks of the blade
//
// Fitted: STRENGTH, WEIBULL, YIELD and HARD, to the sheet. The straight, uncut yarn then takes 132 N at 10.8 % (sheet 132) and
// breaks at 228 N and 21.2 % (sheet 236 at 20.0 %). Chosen, not measured for this yarn: CUTWORK (tearing of PA 6.6 fibre is
// reported at 18 to 47 kJ/m^2; a sharp edge on a small section needs less), friction, KIN. Chosen for the picture: holder, grips,
// preload, the holder's path. NOT to scale: time. Sound runs at 160 mm/s here against 2.1 km/s, so inertia is that of a shot
// slowed some 13 000 times; forces and strains in balance do not depend on it, the pace of recoil does. Rates (FLOW, KTAU) are
// per second of this slowed time. One way: hairs feel yarn and blade but do not act back, nor on each other.
#ifdef NYLON_TUNE
inline float tune(const char* n, float d) { const char* e = getenv(n); return e ? float(atof(e)) : d; }
#define PARAM(name, v) const float name = tune(#name, v)
#else
#define PARAM(name, v) constexpr float name = v
#endif
constexpr float RHO = 1 / .036f, C2 = 160.f * 160.f, EA = RHO * C2;  // solver units: one mass unit per .036 mm of an 18.4 um filament
constexpr float NEWTON = 1.383f;  // E A of that filament, N
PARAM(PRE, .060f);        // mounting strain; two thirds of it goes into bedding the twist down
PARAM(STIFFB, .54f);      // E I / (rho A), mm^4/s^2 = C2 r^2 / 4
PARAM(CUTWORK, 12.f);     // specific cutting work, N/mm (= kJ/m^2)
PARAM(CUTMU, .45f);       // edge friction that does the slicing work
PARAM(YIELD, .0625f);     // flow stress / E at first yield
PARAM(HARD, 26.f);         // and its rise per unit of plastic stretch
PARAM(FLOW, 5.f);         // 1/s
PARAM(STRENGTH, .286f);   // true breaking stress / E, Weibull scale
PARAM(WEIBULL, 26.f);     // about 5 % scatter from filament to filament
PARAM(KIN, .005f);        // about 5 % of strength per decade of time
PARAM(KTAU, .05f);        // s
PARAM(HOLDK, 34.f);       // blade holder, N/mm
PARAM(HOLDW, 52.f);       // rad/s
PARAM(HOLDZ, .22f);       // damping ratio
PARAM(TRAVEL, .40f);      // the grip springs run out after this much travel, mm
PARAM(WEIGHT, 4.f);       // what still hangs on the grips then, N
PARAM(GRIPW, 13.f);
PARAM(GRIPZ, .26f);
#ifdef NYLON_TUNE
const bool BALD = getenv("NYLON_BALD") != nullptr;  // quick runs of the yarn alone: the hairs never act back on it
#else
constexpr bool BALD = false;
#endif
// ---- the hand on the holder ---- the only motion written down: approach, one steady feed with a steady draw, lift off
PARAM(DEEP, -.30f);       // how far the holder is fed down, mm
PARAM(FEED1, 7.05f);      // when it would get there, s
PARAM(LIFT, 6.06f);       // the hand lifts it off again, s; checked to be after the last strand has gone (.08 s)
PARAM(DRAW, .60f);        // draw speed along the edge while it cuts, mm/s
const Key kEdge[] = {{0, 1.55f}, {1.f, 1.12f}, {1.7f, .62f}, {2.05f, .38f}, {FEED1, DEEP}, {FEED1 + 1, DEEP}};
const Key kSlide[] = {{0, .0f}, {2.0f, .10f}, {2.5f, .10f + .3f * DRAW}, {FEED1, .10f + .3f * DRAW + (FEED1 - 2.5f) * DRAW}, {8.2f, .16f + .3f * DRAW + (FEED1 - 2.5f) * DRAW}};
// Playback: the camera overcranks as the thread gives way, so the last strands and their recoil can be read. The mechanics
// run on their own clock at a fixed step and the frames only sample them, so no choice made here can change what breaks or when.
constexpr Key kRate[] = {{0, 1.f}, {4.4f, 1.f}, {5.2f, .69f}, {6.4f, .49f}, {6.95f, .24f}, {7.2f, .24f}, {7.6f, .8f}, {8.f, 1.f}};
struct Playback {
  std::vector<float> at; Playback() : at(NFR * SUB + 2) { double s = 0; for (size_t i = 1; i < at.size(); i++) at[i] = float(s += DT0 * track(kRate, i * DT0)); }
  float operator()(float t) const { if (t <= 0) return t; float q = std::min(t / DT0, NFR * SUB + .5f); int i = int(q); return mix(at[i], at[i + 1], q - i); }
};
float simTime(float t) { static const Playback p; return p(t); }
// the holder's path, in simulated time
float edgeY(float q) { return track(kEdge, q) + 2.6f * smootherstep(LIFT, LIFT + .9f, q); }
V3 bladePath(float q) { return V3(0, edgeY(q), 0) - EDGE * track(kSlide, q); }
V3 bladeOrigin(float t) { return bladePath(simTime(t)); }

// The opening starts with the blade held well clear. Only what is seen: gone before the simulation wakes.
V3 bladeLead(float t) { return bladeOrigin(t) + UP * (5.4f * (1 - smootherstep(-.5f, 2.04f, t))); }

struct Fix {  // a recorded position: 21 bits an axis over 16 mm, 8 nm steps
  uint64_t q;
  static uint64_t e(float v) { return uint64_t(clampf((v + 8.f) / 16.f) * 2097151.f + .5f); }
  static float d(uint64_t v) { return float(v & 2097151u) * (16.f / 2097151.f) - 8.f; }
  static Fix of(V3 p) { return {e(p.x) | e(p.y) << 21 | e(p.z) << 42}; }
  V3 get() const { return {d(q), d(q >> 21), d(q >> 42)}; }
};
enum Fuzz { FLYAWAY, SPAN, LOOP, FIBRIL };
struct Root { int f = -1, j = 0; float u = 0, az = 0, lean = 0, sgn = 1; };  // on filament f, segment j; az in its material frame; lean = angle off the surface
struct Hair {
  int a = 0, n = 0, kind = FLYAWAY; Root r0, r1; float r = .002f, lim = .1f, bend = 1, h = .04f;
  int cut = -1, cutFrame = 1 << 20, born = 0, weak = 0; float dmg = 0, nick = 0; V3 ref{0, 1, 0};  // lim = breaking stress / E
};

struct Sim {
  Pool pool;
  float dt = DT0;                  // simulated time per substep
  int N = 0;                       // nodes per filament
  std::vector<float> A;            // rest axial coordinate
  std::vector<V3> X, P, V;
  std::vector<float> W, L, K1, K2; // inverse mass, rest length (node->next), crimp curvature in the carried frame
  std::vector<V3> KW;              // crimp in world space
  std::vector<float> Q;            // tension impulse of the running substep
  std::vector<float> RS;           // radius scale (necking)
  std::vector<float> R, AR;        // filament radius, never two alike, and its section relative to the nominal one
  std::vector<int> cut;            // -1 or segment index
  std::vector<int> cross, notch;   // segment under the edge; segment that carries the cut (stays with the material)
  std::vector<float> dmg, tough, load, wedge, slip, nick, thin, PS, TS;  // rupture damage, toughness factor, edge force, flank force, slip under the edge, cut depth, natural thickness, plastic stretch, smoothed tension
  struct Fail { int f, frame, sub, mode, j; float time, tension, stress, strength, depth, force, stretch, before; };  // mode 0 cut through, 1 torn at the cut, 2 broke in tension
  struct Load { float react, lift, grip, pull, meanT, maxT; int whole, touching; };
  std::vector<Fail> fails; std::vector<Load> loads; std::vector<int> mode;
  std::vector<V3> recBlade; V3 defl{0, 0, 0}, deflV{0, 0, 0}, deflP{0, 0, 0}, edgeAt{0, 9, 0}; float react = 0, clockS = 0, gripP = 0;
  std::vector<int> cutFrame;
  int whole = NF;
  float grip = 0, gripV = 0, rest = 1, pullNow = 0;
  // recording
  std::vector<Fix> rec;            // one entry per node, frames before WAKE stored once
  std::vector<float> recNick;      // NFR * NF : how far the edge has cut in, 0..1
  struct Pair { int i, j; };       // node i against segment (j, j+1)
  std::vector<V3> focus;           // smoothed contact point per frame
  std::vector<float> recGrip;
  std::vector<Pair> pairs;
  int id(int f, int j) const { return f * N + j; }
  static size_t slot(int fr) { return size_t(std::max(0, fr - WAKE)); }
  V3 at(int fr, int f, int j) const { return rec[slot(fr) * NF * N + f * N + j].get(); }
  V3 deflAt(float t) const {  // how far the holder has given way
    float q = clampf(t * FPS, 0.f, NFR - 2.f); int i = int(q); auto g = [&](int k) { return recBlade[std::clamp(k, 0, NFR - 1)]; };
    return catmull(g(i - 1), g(i), g(i + 1), g(i + 2), q - i);
  }
  // fuzz
  std::vector<Hair> hair;
  std::vector<V3> HX, HP, HV, HK, FR;     // FR = carried normal of every filament node
  std::vector<float> HW, HL0, HR, H1, H2; // inverse mass, first and present rest length, natural curl
  std::vector<Fix> hrec;                  // NFR * hair nodes
  std::vector<std::vector<Pair>> hpair;
  int fibril0 = 0; float clock = 0;
  static constexpr int FIB = 2, FIBN = 9; // fibrils per cut end, nodes each
  V3 hairAt(int fr, int k) const { return hrec[size_t(fr) * HL0.size() + k].get(); }

  static V3 filamentPoint(int f, float a, float strainScale = 1) {
    int p = f / FPP, k = f % FPP;
    float th = kTau * a / PITCH + kTau * p / PLY;
    V3 er{0, cosf(th), sinf(th)}, et{0, -sinf(th), cosf(th)};
    V3 tn = normalize(V3(1, 0, 0) + et * (kTau * RC / PITCH));
    V3 bn = normalize(cross3(tn, er));
    // hex shells 1, 6, 12 ... 60 = 331
    int ring = 0, first = 0;
    while (k >= first + std::max(1, 6 * ring)) { first += std::max(1, 6 * ring); ring++; }
    int inRing = std::max(1, 6 * ring);
    float q = float(k - first) / inRing;
    // hexagon rounded towards a circle
    float ang = q * kTau, sect = fractf(q * 6) * kTau / 6 - kTau / 12;
    float hexr = cosf(kTau / 12) / cosf(sect);
    float r = ring * (2.13f * RF) * mix(1.f, hexr, .55f);
    uint32_t h = uint32_t(f) * 7u;
    r += (hash1(h, 3) - .5f) * .25f * RF;
    ang += (hash1(h, 4) - .5f) * .02f;
    float ph = ang - kTau * a / FPITCH + p * 1.3f;
    V3 c = V3(a, 0, 0) + er * RC;
    return c + (er * cosf(ph) + bn * sinf(ph)) * r;
  }
  static V3 cross3(V3 a, V3 b) { return ::cross(a, b); }

  void init() {
    A.clear();
    for (float a = -HL; a < -1.6f - 1e-4f; a += .10f) A.push_back(a);
    for (float a = -1.6f; a < 1.6f - 1e-4f; a += .036f) A.push_back(a);
    for (float a = 1.6f + .02f; a < HL - 1e-4f; a += .10f) A.push_back(a);
    A.push_back(HL);
    N = int(A.size());
    int M = NF * N;
    X.assign(M, V3(0.f)); P = X; V = X; KW = X; FR = X;
    W.assign(M, 0); L.assign(M, 0); K1.assign(M, 0); K2.assign(M, 0); RS.assign(M, 1);
    cut.assign(NF, -1); R.assign(NF, RF); AR.assign(NF, 1); cross.assign(NF, 0); notch.assign(NF, -1); dmg.assign(NF, 0); tough.assign(NF, 1); load.assign(NF, 0); wedge = slip = nick = load; mode.assign(NF, 0); cutFrame.assign(NF, 1 << 20);
    Q.assign(M, 0); thin.assign(M, 1); PS.assign(M, 1); TS.assign(M, 0); fails.clear();
    for (int f = 0; f < NF; f++) {
      Rng rg(9000u + f);
      tough[f] = STRENGTH * powf(-logf(1 - .998f * rg.f() - .001f), 1 / WEIBULL);
      R[f] = RF * (.86f + .24f * powf(rg.f(), 1.4f));
      AR[f] = sq(R[f] / RF);
      float ph1 = rg.f(0, kTau), ph2 = rg.f(0, kTau), wl = rg.f(.9f, 2.4f), am = .14f + 1.0f * powf(rg.f(), 3.f), ph3 = rg.f(0, kTau);
      for (int j = 0; j < N; j++) X[id(f, j)] = filamentPoint(f, A[j]);
      for (int j = 0; j < N; j++) {
        float l = j + 1 < N ? length(X[id(f, j + 1)] - X[id(f, j)]) : 0;
        L[id(f, j)] = l * (1 - PRE);
        float lp = j ? length(X[id(f, j)] - X[id(f, j - 1)]) : 0;
        float ml = .5f * (l + lp);
        W[id(f, j)] = (j == 0 || j == N - 1) ? 0.f : .036f / (ml * AR[f]);
      }
      // crimp: 45% of the lay is heat-set, the rest is stored bending energy that opens the cut ends; plus a random wave
      V3 fr{0, 1, 0};
      auto store = [&](int j, V3 t) {
        fr = normalize(fr - t * dot(fr, t));
        V3 b = ::cross(t, fr), k = curvatureAt(f, j) * .45f;
        float s = A[j] * kTau / wl;
        K1[id(f, j)] = dot(k, fr) + am * sinf(s + ph1) + .5f * am * sinf(2.3f * s + ph3);
        K2[id(f, j)] = dot(k, b) + am * sinf(s + ph2);
      };
      int mid = N / 2;
      for (int j = 1; j < mid; j++) store(j, tangent(f, j));
      fr = V3(0, 1, 0);
      for (int j = N - 2; j >= mid; j--) store(j, tangent(f, j));
      cross[f] = mid;
    }
    for (int f = 0; f < NF; f++) for (int j = 0; j < N; j++)  // spun filament is never even: a few percent of section, slowly varying
      thin[id(f, j)] = 1 - .035f * (.5f + .5f * noise({A[j] * 1.3f, f * 2.9f, 21})) - .035f * sq(clampf(noise({A[j] * 3.1f, f * 2.9f, 27})));
  }
  int last = 0, dbg = 0;
  V3 tangent(int f, int j) const { return normalize(X[id(f, std::min(j + 1, N - 1))] - X[id(f, std::max(j - 1, 0))]); }
  V3 curvatureAt(int f, int j) const {
    V3 a = X[id(f, j - 1)], b = X[id(f, j)], c = X[id(f, j + 1)];
    float l1 = length(b - a), l2 = length(c - b);
    return ((c - b) / l2 - (b - a) / l1) * (2 / (l1 + l2));
  }

  void carryFrames() {  // twist-free frames carried from the grips turn the crimp into world space
    int mid = N / 2;
    pool.run(NF, [&](int f) {
      int c = cut[f] >= 0 ? cut[f] : mid - 1;
      V3 fr{0, 1, 0};
      auto put = [&](int j, V3 t) { fr = normalize(fr - t * dot(fr, t)); FR[id(f, j)] = fr; KW[id(f, j)] = fr * K1[id(f, j)] + ::cross(t, fr) * K2[id(f, j)]; };
      for (int j = 1; j <= c; j++) put(j, tangent(f, j));
      fr = V3(0, 1, 0);
      for (int j = N - 2; j > c; j--) put(j, tangent(f, j));
    }, 32);
  }

  // ---- contacts ----
  static constexpr float GC = .078f, GX0 = -7.4f, GY0 = -2.2f;
  static constexpr int GX = 192, GY = 57;
  std::vector<int> cellStart, cellItem, cellOf, cellFil;
  std::vector<float> mx, my, mz;
  void findPairs() {
    constexpr float C = GC, X0 = GX0, Y0 = GY0;
    constexpr int H = GX * GY * GY;  // rows run along the thread, so three cells are one range
    int M = NF * N;
    cellStart.assign(H + 1, 0); cellItem.resize(M); cellFil.resize(M); mx.resize(M); my.resize(M); mz.resize(M); cellOf.assign(M, -1);
    auto gx = [&](float v) { return std::clamp(int((v - X0) / C), 0, GX - 1); };
    auto gy = [&](float v) { return std::clamp(int((v - Y0) / C), 0, GY - 1); };
    for (int f = 0; f < NF; f++) for (int j = 0; j + 1 < N; j++) {
      if (j == cut[f]) continue;
      V3 m = (X[id(f, j)] + X[id(f, j + 1)]) * .5f;
      int k = (gy(m.y) * GY + gy(m.z)) * GX + gx(m.x);
      cellOf[id(f, j)] = k; cellStart[k + 1]++;
    }
    for (int i = 0; i < H; i++) cellStart[i + 1] += cellStart[i];
    std::vector<int> at(cellStart.begin(), cellStart.end() - 1);
    for (int i = 0; i < M; i++) if (cellOf[i] >= 0) {
      int q = at[cellOf[i]]++; V3 m = (X[i] + X[i + 1]) * .5f;
      cellItem[q] = i; cellFil[q] = i / N; mx[q] = m.x; my[q] = m.y; mz[q] = m.z;
    }
    std::vector<std::vector<Pair>> per(NF);
    pool.run(NF, [&](int f) {
      auto& out = per[f];
      out.reserve(1024);
      int slot[NF], used[64]; std::memset(slot, 0, sizeof slot);
      for (int j = 1; j + 1 < N; j++) {
        int i = id(f, j); V3 p = X[i];
        const float reach = .58f * .5f * (A[j + 1] - A[j - 1]) + 2 * RF + .018f, lim = sq(reach);
        int x0 = gx(p.x - reach), x1 = gx(p.x + reach), y0 = gy(p.y - reach), y1 = gy(p.y + reach), z0 = gy(p.z - reach), z1 = gy(p.z + reach);
        size_t base = out.size();
        float best[64];
        for (int y = y0; y <= y1; y++) for (int z = z0; z <= z1; z++) {
          int row = (y * GY + z) * GX, q0 = cellStart[row + x0], cnt = std::min(cellStart[row + x1 + 1] - q0, 512);
          uint8_t hit[512];
          const float *ax = mx.data() + q0, *ay = my.data() + q0, *az = mz.data() + q0; const int* af = cellFil.data() + q0;
          for (int k = 0; k < cnt; k++) { float ex = ax[k] - p.x, ey = ay[k] - p.y, ez = az[k] - p.z; hit[k] = uint8_t((ex * ex + ey * ey + ez * ez < lim) & (af[k] > f)); }
          for (int k = 0; k < cnt; k++) {
            if (!hit[k]) continue;
            int s = cellItem[q0 + k], g = af[k];
            V3 a = X[s], d = X[s + 1] - a;
            float u = clampf(dot(p - a, d) / std::max(dot(d, d), 1e-12f));
            float dd = length2(a + d * u - p);
            if (dd > sq(2 * RF + .016f)) continue;
            size_t n = out.size() - base;
            if (int w = slot[g]) { if (dd < best[w - 1]) { best[w - 1] = dd; out[base + w - 1].j = s; } }
            else if (n < 64) { best[n] = dd; used[n] = g; slot[g] = int(n) + 1; out.push_back({i, s}); }
          }
        }
        for (size_t n = out.size() - base; n > 0; n--) slot[used[n - 1]] = 0;
      }
    }, 16);
    pairs.clear();
    for (auto& v : per) pairs.insert(pairs.end(), v.begin(), v.end());
    sortPairs();
  }
  // Pairs are binned in slabs across the thread. Slabs two apart share no nodes, so even and odd slabs can each be
  // relaxed in parallel and the result does not depend on the number of threads.
  static constexpr int SLABS = 36;
  std::vector<int> slab;  // start offsets
  void sortPairs() {
    std::vector<int> n(SLABS + 1, 0);
    auto bin = [&](const Pair& c) { return std::clamp(int((X[c.i].x + 7.2f) * (SLABS / 14.4f)), 0, SLABS - 1); };
    for (auto& c : pairs) n[bin(c) + 1]++;
    for (int i = 0; i < SLABS; i++) n[i + 1] += n[i];
    slab = n;
    sorted.resize(pairs.size());
    for (auto& c : pairs) sorted[n[bin(c)]++] = c;
    pairs.swap(sorted);
  }
  std::vector<Pair> sorted;
  void solvePairs(float mu) {
    for (int odd = 0; odd < 2; odd++) pool.run(SLABS / 2, [&](int k) { solveSlab(2 * k + odd, mu); }, 1);
  }
  void solveSlab(int k, float mu) {
    for (int q = slab[k]; q < slab[k + 1]; q++) {
      const Pair c = pairs[q];
      const float D = R[c.i / N] + R[c.j / N];
      V3 &p = X[c.i], &a = X[c.j], &b = X[c.j + 1];
      V3 d = b - a;
      float u = clampf(dot(p - a, d) / std::max(dot(d, d), 1e-12f));
      V3 n = p - (a + d * u);
      float l2 = dot(n, n);
      if (l2 >= D * D || l2 < 1e-14f) continue;
      float l = sqrtf(l2); n = n / l;
      float wp = W[c.i], wa = W[c.j] * (1 - u), wb = W[c.j + 1] * u, w = wp + wa * (1 - u) + wb * u;
      if (w <= 0) continue;
      float pen = D - l, s = pen / w;
      V3 corr = n * s;
      // friction from the relative slip during this substep
      V3 sl = (p - P[c.i]) - ((a - P[c.j]) * (1 - u) + (b - P[c.j + 1]) * u);
      sl = sl - n * dot(sl, n);
      float m = length(sl);
      if (m > 1e-8f) corr = corr - sl * (std::min(mu * pen, m) / (m * w));
      p += corr * wp; a -= corr * wa; b -= corr * wb;
    }
  }

  // ---- elasticity ----
  // Tension along one filament, solved for all its links at once: (n W n^T + a) dq = C - a q, tridiagonal, with
  // a = L / (E A dt^2). Relaxing link by link never evens the tension out along so stiff a chain; this does, exactly.
  static void chain(int n, V3* x, const float* w, const float* L, float* q, int cut, float IDT2, float kS) {
    V3 d[256]; float up[256], g[256], lam[256];
    for (int j = 0; j + 1 < n; j++) { V3 e = x[j + 1] - x[j]; g[j] = length(e); d[j] = g[j] > 1e-9f ? e / g[j] : V3(1, 0, 0); }
    for (int j = 0; j + 1 < n; j++) {
      const bool open = cut == j || w[j] + w[j + 1] <= 0; const float c = g[j] - L[j], a = IDT2 * L[j] / (c < 0 ? .35f * kS : kS);  // slack filaments buckle rather than push
      float diag = open ? 1.f : w[j] + w[j + 1] + a, rhs = open ? 0.f : c - a * q[j];
      if (j) { const float lo = open || cut == j - 1 ? 0.f : -w[j] * dot(d[j - 1], d[j]); diag -= lo * up[j - 1]; rhs -= lo * g[j - 1]; }
      up[j] = j + 2 < n && !open && cut != j + 1 ? -w[j + 1] * dot(d[j], d[j + 1]) / diag : 0.f; g[j] = rhs / diag;
    }
    for (int j = n - 2; j >= 0; j--) lam[j] = g[j] - (j + 2 < n ? up[j] * lam[j + 1] : 0.f);
    for (int j = 0; j + 1 < n; j++) { q[j] += lam[j]; x[j] += d[j] * (lam[j] * w[j]); x[j + 1] -= d[j] * (lam[j] * w[j + 1]); }
  }
  void solveElastic(bool rev) {
    // XPBD compliances from wave speeds, with unit mass per .036 mm: EA = rho c^2, EI = rho B
    const float IDT2 = 1 / (dt * dt);
    pool.run(NF, [&](int f) {
      int b0 = f * N; const float kB = RHO * STIFFB * AR[f] * AR[f], kS = EA * AR[f];
      auto bend = [&](int j) {
        if (cut[f] == j || cut[f] == j - 1) return;
        int i = b0 + j;
        float l1 = std::max(L[i - 1], .012f), l2 = std::max(L[i], .012f), s = 2 / (l1 + l2);
        float ga = s / l1, gc = s / l2, gb = -(ga + gc);
        V3 C = X[i - 1] * ga + X[i] * gb + X[i + 1] * gc - KW[i];
        float w = W[i - 1] * ga * ga + W[i] * gb * gb + W[i + 1] * gc * gc;
        V3 lam = C * (-1 / (w + IDT2 / (kB * .5f * (l1 + l2))));
        X[i - 1] += lam * (W[i - 1] * ga); X[i] += lam * (W[i] * gb); X[i + 1] += lam * (W[i + 1] * gc);
      };
      if (rev) for (int j = N - 2; j >= 1; j--) bend(j); else for (int j = 1; j < N - 1; j++) bend(j);
      chain(N, &X[b0], &W[b0], &L[b0], &Q[b0], cut[f], IDT2, kS);
    }, 16);
  }

  // ---- blade ----
  void solveBlade(V3 o, V3 slide, bool measure) {
    const V3 nb = normalize(V3(BH, -BT, 0));
    pool.run(NF, [&](int f) {
      int c = cut[f];
      if (c < 0) {  // whole: must pass under the edge
        int j = cross[f];
        auto side = [&](int k) { return X[id(f, k)].x < 0; };
        for (int g = 0; g < 6 && j > 1 && !side(j); g++) j--;
        for (int g = 0; g < 6 && j < N - 3 && side(j + 1); g++) j++;
        cross[f] = j;
        V3 &a = X[id(f, j)], &b = X[id(f, j + 1)];
        float dx = b.x - a.x, u = fabsf(dx) > 1e-7f ? clampf(-a.x / dx) : .5f;
        V3 q = a + (b - a) * u;
        float h = dot(q - o, UP), need = -R[f] * RS[id(f, j)] - h + nick[f];  // it may ride as deep as it has cut
        if (need < 0) {
          float wa = W[id(f, j)] * (1 - u), wb = W[id(f, j + 1)] * u, w = wa * (1 - u) + wb * u;
          V3 cc = UP * (need / w);
          // the draw drags the filament sideways, limited by friction
          V3 rel = slide - EDGE * dot((a - P[id(f, j)]) * (1 - u) + (b - P[id(f, j + 1)]) * u, EDGE);
          float s = clampf(dot(rel, EDGE), .12f * need, -.12f * need);
          cc += EDGE * (s / w);
          a += cc * wa; b += cc * wb;
          if (measure) { load[f] += -need / (w * dt * dt); slip[f] = fabsf(dot(rel, EDGE) - s); }
        }
      }
      for (int j = 1; j + 1 < N; j++) {  // every node stays outside the wedge
        V3& p = X[id(f, j)];
        if (fabsf(p.x) > BT + .05f) continue;
        float h = dot(p - o, UP), r = R[f] * RS[id(f, j)] + .001f - (c < 0 ? nick[f] : 0.f), sx = p.x < 0 ? -1.f : 1.f, q = fabsf(p.x);
        if (h < -r) continue;
        if (c >= 0) sx = j <= c ? -1.f : 1.f, q = p.x * sx;  // a cut end belongs to its own side
        float d; V3 n;
        float along = q * BT + h * BH;  // position along the bevel
        if (along < 0) { d = sqrtf(q * q + h * h); if (d >= r) continue; n = d > 1e-6f ? (V3(sx, 0, 0) * q + UP * h) / d : -UP; }
        else {
          float e1 = q * nb.x + h * nb.y, e2 = q - BT;
          if (e1 > e2 || h < BH) { d = e1; n = V3(sx * nb.x, 0, 0) + UP * nb.y; } else { d = e2; n = V3(sx, 0, 0); }
          if (d >= r) continue;
        }
        float push = std::min(r - d, .02f);
        p += n * push; if (measure && W[id(f, j)] > 0) wedge[f] += push * dot(n, UP) / (W[id(f, j)] * dt * dt);
        V3 sl = (p - P[id(f, j)]) - slide; sl = sl - n * dot(sl, n);
        float m = length(sl);
        if (m > 1e-8f) p -= sl * (std::min(.18f * push, m) / m);
      }
    }, 16);
  }

  void sever(int f, int j, int how, int frame) {
    const bool held = how == 2;  // pulled apart, away from the steel
    int i = id(f, j); cross[f] = j; mode[f] = how;
    V3 a = X[i], b = X[i + 1];
    float dx = b.x - a.x, u = held ? .5f : clampf(fabsf(dx) > 1e-7f ? -a.x / dx : .5f, .02f, .98f);
    V3 q = a + (b - a) * u, va = V[i], vb = V[i + 1], vq = va + (vb - va) * u;
    float l = L[i];
    V3 dir = normalize(b - a);
    // slide the two nodes next to the edge along the filament to the cut, keeping its rest length
    X[i] = q - dir * (.35f * R[f]); X[i + 1] = q + dir * (.35f * R[f]);
    V[i] = V[i + 1] = vq;
    if (j > 0) L[i - 1] += u * l;
    if (j + 2 < N) L[i + 1] += (1 - u) * l;
    cut[f] = j; cutFrame[f] = frame; whole--;
    // steel drawn across a stretched filament curls it like a ribbon: the tighter it was, the more
    Rng rg(70000u + f);
    float taut = smoothstep(.03f, .15f, TS[i]), stray = rg.f(), curl = held ? rg.f(1.6f, 3.6f) : .35f + 1.6f * taut * rg.f() + 4.2f * powf(stray, 6.f);
    float ph = rg.f(0, kTau), reach = rg.f(.35f, .9f) + (held ? .4f : 0.f);
    for (int k = 1; k + 1 < N; k++) {
      float d = fabsf(A[k] - A[j]);
      float g = curl * smoothstep(reach, 0.f, d);
      K1[id(f, k)] += g * cosf(ph + d * 1.1f); K2[id(f, k)] += g * sinf(ph + d * 1.1f);
    }
    for (Hair& h : hair) for (Root* q : {&h.r0, &h.r1}) if (q->f == f && q->j == j) { if (q->u < u) q->j = j - 1, q->u = 1; else q->j = j + 1, q->u = 0; }
    shed(f, frame);
  }

  // ---- strength ----
  // One law for every way a filament can go. Its tension is spread over whatever section is left at each point: thinned
  // by drawing, or notched by the edge. Above yield the point flows; rupture is an activated process, so it is a rate.
  struct Broke { int f, j, how; };
  std::vector<Broke> broken;
  static float leftOver(float d) {  // share of a round section left when it is cut to d of its diameter
    float c = clampf(1 - 2 * d, -1.f, 1.f); return clampf(1 - (acosf(c) - c * sqrtf(std::max(0.f, 1 - c * c))) / kPi, 0.f, 1.f);
  }
  float sharpAt(float z) const { return 1 + .45f * noise({z * 21.f, 3.7f, 1}) + .30f * noise({z * 90.f, 9.1f, 2}); }  // honing teeth bite unevenly along the edge
  float tension(int f, int j) const { return Q[id(f, j)] / (dt * dt * EA * AR[f]); }  // T / (E A), from the solver's own force
  void strain(V3 o) {
#ifdef NYLON_TUNE
    if (getenv("NYLON_DBG") && whole && whole <= 4 && dbg++ % 14 == 0) for (int f = 0; f < NF; f++) if (cut[f] < 0) { int c = notch[f] >= 0 ? notch[f] : cross[f], i = id(f, c); std::fprintf(stderr, "dbg %d f%d notch %d cross %d T %.3f mid %.3f end %.3f depth %.2f left %.2f dmg %.3f S %.3f PS %.4f thin %.3f\n", dbg, f, notch[f], cross[f], TS[i], TS[id(f, N / 2)], TS[id(f, N - 5)], nick[f] / (2 * R[f] * RS[i]), leftOver(nick[f] / (2 * R[f] * RS[i])), dmg[f], tough[f], PS[i], thin[i]); }
#endif
    std::vector<int> at(NF, -1), how(NF, 0);
    pool.run(NF, [&](int f) {
      if (cut[f] >= 0) return;
      const int b = f * N; float e[256];
      for (int j = 0; j + 1 < N; j++) e[j] = tension(f, j);
      constexpr int H = 2; float run = 0; for (int j = 0; j < 2 * H + 1; j++) run += e[j];
      float worst = 0; int wj = -1; const int c = notch[f] >= 0 ? notch[f] : cross[f]; float whole = 1;
      for (int j = H; j + H + 1 < N; j++) {
        if (j > H) run += e[j + H] - e[j - H - 1];
        float T = std::max(0.f, run / (2 * H + 1)); TS[b + j] += (T - TS[b + j]) * .25f; T = TS[b + j];
        const float sec = thin[b + j] / (PS[b + j] * (1 + T)); float st = T / sec;
        const float fl = YIELD + HARD * (PS[b + j] - 1);
        if (st > fl) { float g = 1 + std::min(FLOW * (st / fl - 1) * dt, .5f * (st - fl) / HARD); PS[b + j] *= g; L[b + j] *= g; }
        RS[b + j] = 1 / sqrtf(PS[b + j] * (1 + T));  // constant volume
        if (j == c) { whole = st; if (nick[f] > 0) st /= std::max(leftOver(nick[f] / (2 * R[f] * RS[b + j])), 1e-3f); }
        if (st > worst) { worst = st; wj = j; }
      }
      // the edge: work done along it, F * mu * ds, opens new surface; a stressed section is that much easier to part
      if (load[f] > 0) {
        const float F = load[f] / EA * NEWTON, D2 = 2 * R[f] * RS[b + c], d = nick[f], wide = 2 * sqrtf(std::max(d * (D2 - d), sq(.16f * D2)));
        const V3 q = X[b + c]; const float bite = sharpAt(dot(q - o, EDGE)), G = CUTWORK * wide * std::max(.04f, 1 - sq(std::min(worst / tough[f], 1.f))) / bite;
        const float open = F < .98f * G ? CUTMU * F * slip[f] / (G - F) : 1.f;
        float to = std::min(d + std::min(open, 4.f * dt), D2);
        // the edge need not go all the way: as soon as what is left cannot hold the tension it tears, at that depth
        const float most = tough[f] + KIN * logf(1 + KTAU / dt);
        if (whole > most * std::max(leftOver(to / D2), 1e-3f)) { float a = d, z = to; for (int k = 0; k < 12; k++) { const float m = .5f * (a + z); (whole > most * leftOver(m / D2) ? z : a) = m; } to = z; if (z < .985f * D2) worst = most, wj = c, dmg[f] = 1; }
        nick[f] = to; if (notch[f] < 0 && to > .03f * D2) notch[f] = cross[f];
      }
      dmg[f] += expf(std::min((worst - tough[f]) / KIN, 8.f)) * dt / KTAU;
      const bool through = nick[f] >= .985f * 2 * R[f] * RS[b + c];
      if (through || dmg[f] >= 1) { at[f] = through ? c : wj; how[f] = through ? 0 : (wj == c && nick[f] > .08f * R[f]) ? 1 : 2; }
    }, 16);
    broken.clear(); for (int f = 0; f < NF; f++) if (at[f] >= 0) broken.push_back({f, std::clamp(at[f], 3, N - 5), how[f]});
  }
  V3 contact(V3 o, V3 prev) const {  // where the edge bears on the whole filaments, favouring the camera side
    V3 c(0.f); float w = 0;
    for (int f = 0; f < NF; f++) if (cut[f] < 0) {
      V3 a = X[id(f, cross[f])], b = X[id(f, cross[f] + 1)]; float dx = b.x - a.x, u = fabsf(dx) > 1e-7f ? clampf(-a.x / dx) : .5f;
      V3 q = a + (b - a) * u;
      float k = expf(3.f * q.z + 6.f * clampf(dot(q - o, UP) + .1f, -.5f, 0.f));
      c += q * k; w += k;
    }
    return w > 0 ? c / w : prev;
  }
  void smoothFocus() {
    std::vector<V3> in = focus;
    for (int i = 0; i < NFR; i++) {
      V3 s(0.f); float w = 0;
      for (int k = -40; k <= 40; k++) { float g = expf(-sq(k / 16.f)); s += in[std::clamp(i + k, 0, NFR - 1)] * g; w += g; }
      focus[i] = s / w;
    }
  }

  // ---- fuzz ----
  int newHair(int kind, int n) {
    Hair h; h.kind = kind; h.n = n; h.a = int(HX.size()); size_t m = HX.size() + n;
    HX.resize(m, V3(0.f)); HP.resize(m, V3(0.f)); HV.resize(m, V3(0.f)); HK.resize(m, V3(0.f));
    HW.resize(m, 0); HL0.resize(m, .04f); HR.resize(m, .04f); H1.resize(m, 0); H2.resize(m, 0);
    hair.push_back(h); return int(hair.size()) - 1;
  }
  void rootFrame(const Root& r, V3& p, V3& out, V3& dir, float rad) const {
    int i = id(r.f, r.j); V3 a = X[i], b = X[i + 1], t = normalize(b - a), fr = normalize(FR[i] - t * dot(FR[i], t)), bn = ::cross(t, fr);
    out = fr * cosf(r.az) + bn * sinf(r.az);
    p = a + (b - a) * r.u + out * (R[r.f] * RS[i] + .4f * rad); dir = t * (r.sgn * cosf(r.lean)) + out * sinf(r.lean);
  }
  Root rootNear(float x, float phi, float lean, float sgn) const {  // on the outermost filament in that direction
    int j = 1; while (j + 2 < N && A[j + 1] < x) j++;
    V3 c(0.f); for (int f = 0; f < NF; f++) c += X[id(f, j)] / float(NF);
    V3 d{0, cosf(phi), sinf(phi)}; float best = -1e9f; Root r; r.j = j; r.u = clampf((x - A[j]) / (A[j + 1] - A[j])); r.lean = lean; r.sgn = sgn;
    for (int f = 0; f < NF; f++) { V3 q = X[id(f, j)] - c; q.x = 0; float al = dot(q, d), s = al - 1.6f * length(q - d * al); if (s > best) { best = s; r.f = f; } }
    int i = id(r.f, j); V3 t = normalize(X[i + 1] - X[i]), fr = normalize(FR[i] - t * dot(FR[i], t));
    r.az = atan2f(dot(d, ::cross(t, fr)), dot(d, fr));
    return r;
  }
  // give a hair its natural shape: rest lengths and curl from the way it lies now, so it starts without stress
  void setRest(Hair& h, float keep, Rng& rg, float wild) {
    V3 p, out, dir; rootFrame(h.r0, p, out, dir, h.r); V3 fr = out;
    float p1 = rg.f(0, kTau), p2 = rg.f(0, kTau), w1 = rg.f(3.f, 9.f), w2 = rg.f(9.f, 22.f), s = 0;
    for (int k = 0; k < h.n; k++) {
      int i = h.a + k; float l = k + 1 < h.n ? length(HX[i + 1] - HX[i]) : HR[i - 1];
      HL0[i] = HR[i] = std::max(l, .008f); HW[i] = .036f / HR[i];
      if (k > 0 && k + 1 < h.n) {
        V3 a = HX[i] - HX[i - 1], b = HX[i + 1] - HX[i]; float l1 = std::max(length(a), 1e-5f), l2 = std::max(length(b), 1e-5f); V3 t = normalize(HX[i + 1] - HX[i - 1]);
        fr = normalize(fr - t * dot(fr, t)); V3 kv = (b / l2 - a / l1) * (2 / (l1 + l2));
        H1[i] = dot(kv, fr) * keep + wild * (sinf(w1 * s + p1) + .6f * sinf(w2 * s + p2)); H2[i] = dot(kv, ::cross(t, fr)) * keep + wild * (cosf(w1 * s + p2) + .6f * sinf(w2 * s + p1));
      }
      s += l;
    }
    HW[h.a] = HW[h.a + 1] = 0; if (h.r1.f >= 0) HW[h.a + h.n - 1] = HW[h.a + h.n - 2] = 0;
  }
  void growHair() {
    hair.clear(); HX.clear(); HP.clear(); HV.clear(); HK.clear(); HW.clear(); HL0.clear(); HR.clear(); H1.clear(); H2.clear();
    Rng rg(424243u);
    auto thick = [&](Hair& h, float lo, float hi) { h.r = mix(lo, hi, powf(rg.f(), 1.7f)); h.bend = STIFFB * sq(h.r / RF); h.lim = STRENGTH * powf(-logf(1 - .99f * rg.f() - .005f), 1 / 8.f); h.weak = int(h.n * rg.f(.22f, .78f)); };
    for (int k = 0; k < 300; k++) {  // broken filament ends that stand off the yarn
      const float x = k % 5 < 3 ? clampf(.62f * rg.gauss(), -2.4f, 2.4f) : rg.f(-4.6f, 4.6f), u = rg.f(), len = k % 29 == 0 ? rg.f(1.2f, 2.1f) : .11f + .85f * powf(u, 2.1f);
      const int n = std::clamp(int(len / .042f) + 3, 6, 44); int q = newHair(FLYAWAY, n); Hair& h = hair[q]; thick(h, .0013f, .0036f);
      h.r0 = rootNear(fabsf(x) < .13f ? (x < 0 ? -.13f : .13f) - x * .3f : x, rg.f(0, kTau), rg.f(.12f, 1.15f), rg.f() < .5f ? -1.f : 1.f);
      V3 p, o, d; rootFrame(h.r0, p, o, d, h.r); const float st = len / (n - 1); h.h = st;
      V3 ax = normalize(::cross(d, o) + rg.dir() * .9f); const float curl = rg.gauss() * 1.2f + (rg.f() < .08f ? rg.f(-8.f, 8.f) : 0.f), wob = rg.f(.2f, 1.1f);
      for (int i = 0; i < n; i++) { HX[h.a + i] = p; p += d * st; if (i > 0) d = normalize(rotateAxis(d, ax, curl * st) + rg.dir() * (wob * st)); }
      setRest(h, 1.f, rg, 0.f);
    }
    auto surface = [&](float x, float phi) {  // how far the yarn reaches there
      int j = 1; while (j + 2 < N && A[j + 1] < x) j++; V3 d{0, cosf(phi), sinf(phi)}; float m = 0;
      for (int f = 0; f < NF; f++) { V3 q = X[id(f, j)]; q.x = 0; float al = dot(q, d); if (al > m && length(q - d * al) < .03f) m = al; }
      return std::max(m, .16f) + RF;
    };
    for (int k = 0; k < 72; k++) {  // strands lying across the coming cut, and loops that stand out of the lay
      const bool span = k < 48, longOne = span && k % 5 == 0; const float side = rg.f() < .5f ? -1.f : 1.f;
      const float x0 = span ? -(longOne ? rg.f(.7f, 2.f) : .16f + .75f * powf(rg.f(), 1.3f)) : side * rg.f(.14f, 2.3f), x1 = span ? (longOne ? rg.f(.7f, 2.f) : .16f + .75f * powf(rg.f(), 1.3f)) : x0 + side * rg.f(.10f, .42f);
      // the edge comes from above, so what is to survive runs round the flanks and the underside
      const float mid = span ? kPi + rg.gauss() * .95f : rg.f(0, kTau), turn = span ? (longOne ? rg.f(-3.6f, 3.6f) : rg.f(-.9f, .9f)) : rg.f(-.5f, .5f);
      const float slack = span ? .010f + .11f * sq(rg.f()) : rg.f(.06f, .30f), p1 = rg.f(0, kTau), lat = rg.f(-.35f, .35f);
      std::vector<V3> path; const int F = 160; std::vector<float> sr(9); for (int i = 0; i < 9; i++) sr[i] = surface(mix(x0, x1, i / 8.f), mid + turn * (i / 8.f - .5f));
      for (int i = 0; i <= F; i++) {
        float u = float(i) / F, phi = mid + turn * (u - .5f) + lat * sinf(kPi * u) * (span ? 1.f : 2.f), z = u * 8; int c = std::min(int(z), 7);
        float rr = mix(sr[c], sr[c + 1], z - c) + .004f + slack * powf(std::max(0.f, sinf(kPi * u)), .8f) * (1 + .35f * sinf(9.f * u + p1)); path.push_back({mix(x0, x1, u) + (span ? 0.f : side * .10f * sinf(kTau * u)), rr * cosf(phi), rr * sinf(phi)});
      }
      std::vector<float> al(1, 0.f); for (int i = 1; i <= F; i++) al.push_back(al.back() + length(path[i] - path[i - 1]));
      const float len = al.back(); const int n = std::clamp(int(len / .042f) + 2, 9, 96); int q = newHair(span ? SPAN : LOOP, n); Hair& h = hair[q];
      thick(h, span ? .0017f : .0014f, span ? .0044f : .0034f); h.h = len / (n - 1);
      for (int i = 0, c = 0; i < n; i++) { float s = len * i / (n - 1); while (c + 1 < F && al[c + 1] < s) c++; HX[h.a + i] = mix(path[c], path[c + 1], clampf((s - al[c]) / std::max(al[c + 1] - al[c], 1e-6f))); }
      auto tie = [&](Root& r, V3 p, V3 d) {  // clamp the end in the direction it leaves
        r = rootNear(p.x, atan2f(p.z, p.y), 0, 1); int i = id(r.f, r.j); V3 t = normalize(X[i + 1] - X[i]), fr = normalize(FR[i] - t * dot(FR[i], t)), o = fr * cosf(r.az) + ::cross(t, fr) * sinf(r.az);
        d = normalize(d); r.sgn = dot(d, t) < 0 ? -1.f : 1.f; r.lean = std::clamp(atan2f(dot(d, o), fabsf(dot(d, t))), .06f, 1.2f);
      };
      tie(h.r0, HX[h.a], HX[h.a + 1] - HX[h.a]); tie(h.r1, HX[h.a + n - 1], HX[h.a + n - 2] - HX[h.a + n - 1]);
      pin(h); setRest(h, .72f, rg, span ? .9f : .7f);
    }
    // fibrils: a slot per cut end, filled when the filament parts
    fibril0 = int(hair.size());
    for (int k = 0; k < NF * 2 * FIB; k++) newHair(FIBRIL, FIBN), hair.back().born = 1 << 20;
    HP = HX; hpair.assign(hair.size(), {});
  }
  void pin(const Hair& h) {
    V3 p, o, d;
    if (h.r0.f >= 0) { rootFrame(h.r0, p, o, d, h.r); HX[h.a] = p; HX[h.a + 1] = p + d * h.h; }
    if (h.r1.f >= 0) { rootFrame(h.r1, p, o, d, h.r); HX[h.a + h.n - 1] = p; HX[h.a + h.n - 2] = p + d * h.h; }
  }
  V3 aside(V3 p, float sg, float rad) const {  // out of the wedge, to the side it belongs to
    const float hh = dot(p - edgeAt, UP) + rad; if (hh <= 0) return p;
    p.x = sg * std::max(sg * p.x, std::min(BT * hh / BH, BT) + rad + .001f); return p;
  }
  void shed(int f, int frame) {  // shearing tears skin off a cut end: fibrils that lay flush with the filament peel back from the tip
    if (hair.empty()) return;
    const bool held = mode[f] == 2;
    for (int sd = 0; sd < 2; sd++) for (int b = 0; b < FIB; b++) {
      const int q = fibril0 + (f * 2 + sd) * FIB + b; Rng rg(880000u + q); Hair& h = hair[q];
      if (rg.f() > (held ? .95f : b ? .30f : .72f)) continue;
      const float len = held ? rg.f(.12f, .42f) : .045f + .33f * powf(rg.f(), 2.4f), sg = sd ? 1.f : -1.f, over = rg.f(.02f, .30f) * len, az = rg.f(0, kTau); const int tip = sd ? cut[f] + 1 : cut[f], dj = sd ? 1 : -1;
      h.r = mix(.0010f, .0025f, sq(rg.f())); h.bend = STIFFB * sq(h.r / RF); h.h = len / (FIBN - 1); h.born = frame; h.lim = 9.f;
      std::vector<V3> P1, Fr; std::vector<float> al; float s = 0; std::vector<int> nj;
      for (int j = tip; j > 1 && j < N - 2 && s < len + .15f; j += dj) { P1.push_back(X[id(f, j)]); al.push_back(s); nj.push_back(j); s += length(X[id(f, j + dj)] - X[id(f, j)]); }
      if (P1.size() < 3) { h.born = 1 << 20; continue; }
      auto on = [&](float d, V3& p, V3& v, V3& o, int& j, float& u) {  // d = distance back from the cut, negative beyond it
        size_t c = 0; while (c + 2 < al.size() && al[c + 1] < d) c++; float w = (d - al[c]) / std::max(al[c + 1] - al[c], 1e-6f); V3 t = normalize(P1[c + 1] - P1[c]) * float(dj); int i = std::min(nj[c], nj[c + 1]);
        V3 fr = normalize(FR[id(f, i)] - t * dot(FR[id(f, i)], t)); o = fr * cosf(az) + ::cross(t, fr) * sinf(az); p = P1[c] + (P1[c + 1] - P1[c]) * w + o * (R[f] * RS[id(f, i)] * (d < 0 ? .75f : .98f)); v = mix(V[id(f, nj[c])], V[id(f, nj[c + 1])], clampf(w)); j = i; u = clampf(dj > 0 ? w : 1 - w);
      };
      V3 p, v, o; int j; float u;
      for (int k = 0; k < FIBN; k++) { on(len - over - k * h.h, p, v, o, j, u); p = aside(p, sg, h.r); HX[h.a + k] = HP[h.a + k] = p; HV[h.a + k] = v; if (k == 0) { h.r0.f = f; h.r0.j = j; h.r0.u = u; h.r0.az = az; h.r0.lean = .05f; h.r0.sgn = -sg; } }
      setRest(h, 1.f, rg, .5f);
      const float open = rg.f(1.2f, 9.f) * (len < .12f ? 1.6f : 1.f), sidew = rg.gauss() * 2.f;  // it wants to curl off the surface
      for (int k = 1; k + 1 < FIBN; k++) { H1[h.a + k] += open; H2[h.a + k] += sidew; }
    }
  }
  void partHair(Hair& h, int c, int frame) {
    h.cut = c; h.cutFrame = frame;
    // the far piece keeps its curl, now carried from its own root (or from nowhere: then it drifts off)
    int e = h.a + h.n - 1; V3 fr; V3 p, o, d;
    if (h.r1.f >= 0) { rootFrame(h.r1, p, o, d, h.r); fr = o; } else { V3 t = normalize(HX[e] - HX[e - 1]), b; onb(t, fr, b); h.ref = fr; }
    Rng rg(990000u + uint32_t(h.a)); const float g1 = rg.gauss() * 7.f, g2 = rg.gauss() * 7.f, rch = rg.f(.12f, .5f);
    for (int k = h.n - 2; k > c + 1; k--) { int i = h.a + k; V3 t = normalize(HX[i + 1] - HX[i - 1]); fr = normalize(fr - t * dot(fr, t)); H1[i] = dot(HK[i], fr); H2[i] = dot(HK[i], ::cross(t, fr)); }
    float s = 0; for (int k = c; k > 0; k--) { H1[h.a + k] += g1 * expf(-s / rch); H2[h.a + k] += g2 * expf(-s / rch); s += HR[h.a + k]; }
    s = 0; for (int k = c + 1; k + 1 < h.n; k++) { H1[h.a + k] += g2 * expf(-s / rch); H2[h.a + k] -= g1 * expf(-s / rch); s += HR[h.a + k]; }
  }
  void hairStep(int step, int fr, V3 o, V3 slide, bool cold) {
    clock += dt; const float now = clock, IDT2 = 1 / (dt * dt); const V3 nb = normalize(V3(BH, -BT, 0));
    pool.run(int(hair.size()), [&](int q) {
      Hair& h = hair[q]; if (fr + 1 < h.born) return;
      const int a = h.a, n = h.n; V3 *x = &HX[a], *v = &HV[a], *P0 = &HP[a]; const float* w = &HW[a]; float* L1 = &HR[a];
      // air: slow drift that differs from hair to hair, and drag that is heavy for something this fine
      const V3 m = x[n / 2]; const float drag = cold ? 60.f : 5.2f * sqrtf(.0024f / h.r), keep = expf(-drag * dt), damp = (cold ? .3f : .07f * dt / DT0);
      const V3 air = cold ? V3(0.f) : V3(noise({m.x * .8f, now * .55f, q * .37f}), noise({m.y * .8f + 9, now * .6f, q * .37f + 5}), noise({m.z * .8f + 4, now * .5f, q * .37f + 8})) * 1.5f;
      V3 prev = v[0];
      for (int k = 0; k < n; k++) {
        P0[k] = x[k]; if (w[k] <= 0) { prev = v[k]; continue; }
        V3 cur = v[k], lo = k == 0 || h.cut == k - 1 ? cur : prev, hi = k + 1 == n || h.cut == k ? cur : v[k + 1]; prev = cur;
        cur += ((lo + hi) * .5f - cur) * damp; const V3 wind = h.cut >= 0 && k > h.cut && h.r1.f < 0 ? air + V3(0, -2.4f, 0) : air;  // a piece cut loose sinks
        cur = wind + (cur - wind) * keep; float s = length(cur); if (s > 60.f) cur *= 60.f / s;
        v[k] = cur; x[k] += cur * dt;
      }
      pin(h);
      // natural curl, turned into world space by frames carried from the roots
      { V3 p, out, d; const int c = h.cut >= 0 ? h.cut : n - 1; rootFrame(h.r0, p, out, d, h.r);
        for (int k = 1; k < std::min(c, n - 1); k++) { V3 t = normalize(x[k + 1] - x[k - 1]); out = normalize(out - t * dot(out, t)); HK[a + k] = out * H1[a + k] + ::cross(t, out) * H2[a + k]; }
        if (h.cut >= 0) {
          if (h.r1.f >= 0) rootFrame(h.r1, p, out, d, h.r); else { V3 t = normalize(x[n - 1] - x[n - 2]); out = h.ref = normalize(h.ref - t * dot(h.ref, t)); }
          for (int k = n - 2; k > c + 1; k--) { V3 t = normalize(x[k + 1] - x[k - 1]); out = normalize(out - t * dot(out, t)); HK[a + k] = out * H1[a + k] + ::cross(t, out) * H2[a + k]; }
        } }
      auto bend = [&](int k) {
        if (h.cut == k || h.cut == k - 1) return; float l1 = std::max(L1[k - 1], .008f), l2 = std::max(L1[k], .008f), s = 2 / (l1 + l2), ga = s / l1, gc = s / l2, gb = -(ga + gc), W3 = w[k - 1] * ga * ga + w[k] * gb * gb + w[k + 1] * gc * gc; if (W3 <= 0) return;
        V3 lam = (x[k - 1] * ga + x[k] * gb + x[k + 1] * gc - HK[a + k]) * (-1 / (W3 + IDT2 / (RHO * h.bend * .5f * (l1 + l2)))); x[k - 1] += lam * (w[k - 1] * ga); x[k] += lam * (w[k] * gb); x[k + 1] += lam * (w[k + 1] * gc);
      };
      float ten[256] = {};  // same tension solve as the yarn, for a rod of its own section
      auto elastic = [&](bool rev) { if (rev) { for (int k = n - 2; k > 0; k--) bend(k); } else { for (int k = 1; k + 1 < n; k++) bend(k); } chain(n, x, w, L1, ten, h.cut, IDT2, EA); };
      auto rub = [&](int k, V3 nn, float push, V3 mv, float mu) { x[k] += nn * push; V3 sl = x[k] - P0[k] - mv; sl = sl - nn * dot(sl, nn); float g = length(sl); if (g > 1e-8f) x[k] -= sl * (std::min(mu * push, g) / g); };
      // yarn: a hair rests on the filaments and is carried by them
      if ((step + q) % 6 == 0) {
        auto& out = hpair[q]; out.clear(); auto gx = [&](float z) { return std::clamp(int((z - GX0) / GC), 0, GX - 1); }; auto gy = [&](float z) { return std::clamp(int((z - GY0) / GC), 0, GY - 1); };
        for (int k = 2; k < n; k++) {
          if (w[k] <= 0) continue; const V3 p = x[k]; const float rc = .055f; int got = 0;
          for (int y = gy(p.y - rc); y <= gy(p.y + rc); y++) for (int z = gy(p.z - rc); z <= gy(p.z + rc); z++) {
            int row = (y * GY + z) * GX; for (int c = cellStart[row + gx(p.x - rc)]; c < cellStart[row + gx(p.x + rc) + 1] && got < 12; c++) {
              int s = cellItem[c], f = cellFil[c]; if ((f == h.r0.f && k < 5) || (h.r1.f == f && k > n - 6)) continue;
              V3 d = X[s + 1] - X[s]; float u = clampf(dot(p - X[s], d) / std::max(dot(d, d), 1e-12f)); if (length2(X[s] + d * u - p) < sq(R[f] + h.r + .017f)) { out.push_back({k, s}); got++; }
            }
          }
        }
      }
      auto touch = [&] { for (const Pair& c : hpair[q]) {
        const int f = c.j / N; if (cut[f] >= 0 && c.j == id(f, cut[f])) continue; V3 d = X[c.j + 1] - X[c.j]; float u = clampf(dot(x[c.i] - X[c.j], d) / std::max(dot(d, d), 1e-12f)); V3 nn = x[c.i] - (X[c.j] + d * u); float l = length(nn), D = R[f] * RS[c.j] + h.r;
        if (l >= D || l < 1e-7f) continue; V3 mv = (X[c.j] - P[c.j]) * (1 - u) + (X[c.j + 1] - P[c.j + 1]) * u; rub(c.i, nn / l, std::min(D - l, .012f), mv, .25f); } };
      elastic(step & 1); touch(); elastic(!(step & 1)); touch(); pin(h);
      // blade: a hair cannot cross the steel. The edge pushes it along until it slips off or is cut
      float press = 0, slid = 0; int under = -1, shorn = -1;
      for (int k = 0; k + 1 < n; k++) {
        if (k == h.cut || (x[k].x < 0) == (x[k + 1].x < 0)) continue; float u = clampf(x[k].x / (x[k].x - x[k + 1].x)); V3 c = x[k] + (x[k + 1] - x[k]) * u; float hh = dot(c - o, UP), need = -h.r - hh + h.nick; if (need >= 0 || hh > .5f) continue;
        float wa = w[k] * (1 - u), wb = w[k + 1] * u, W2 = wa * (1 - u) + wb * u; if (W2 <= 0) { if (hh > h.r) shorn = k; continue; }
        // right beside a held root the free end has no lever: the push needed there would throw it across the frame, so it yields over several steps
        const float push = w[k] > 0 && w[k + 1] > 0 ? need / W2 : std::max(need / W2, -.02f / std::max(std::max(wa, wb), 1e-9f)); x[k] += UP * (push * wa); x[k + 1] += UP * (push * wb); press -= push; under = k;
        slid = fabsf(dot(slide - ((x[k] - P0[k]) * (1 - u) + (x[k + 1] - P0[k + 1]) * u), EDGE));
      }
      for (int k = 2; k < n; k++) {
        if (w[k] <= 0 || fabsf(x[k].x) > BT + .03f) continue; V3& p = x[k]; float hh = dot(p - o, UP), r = h.r + .001f, sx = p.x < 0 ? -1.f : 1.f, qx = fabsf(p.x); if (hh < -r) continue; float d; V3 nn;
        if (qx * BT + hh * BH < 0) { d = sqrtf(qx * qx + hh * hh); if (d >= r) continue; nn = d > 1e-6f ? (V3(sx, 0, 0) * qx + UP * hh) / d : -UP; }
        else { float e1 = qx * nb.x + hh * nb.y, e2 = qx - BT; if (e1 > e2 || hh < BH) { d = e1; nn = V3(sx * nb.x, 0, 0) + UP * nb.y; } else { d = e2; nn = V3(sx, 0, 0); } if (d >= r) continue; }
        rub(k, nn, std::min(r - d, .02f), slide, .2f);
      }
      for (int k = 0; k < n; k++) v[k] = (x[k] - P0[k]) / dt;
      if (cold || h.cut >= 0 || h.kind == FIBRIL) return;
      if (shorn >= 0) { partHair(h, 1, fr + 1); return; }  // its very root is across the steel: nothing there can give
      // strength: the laws of strain() above, on a thinner rod with one weak spot
      if (under >= 0) {
        const float F = press * IDT2 / EA * NEWTON * sq(h.r / RF), D2 = 2 * h.r, wide = 2 * sqrtf(std::max(h.nick * (D2 - h.nick), sq(.16f * D2))), G = CUTWORK * wide * std::max(.04f, 1 - sq(clampf(ten[under] * IDT2 / EA / h.lim)));
        h.nick = std::min(h.nick + std::min(F < .98f * G ? CUTMU * F * slid / (G - F) : 1.f, 4.f * dt), D2);
        if (h.nick >= .985f * D2) { partHair(h, std::clamp(under, 1, n - 2), fr + 1); return; }
      }
      float top = 0; int at = -1;
      for (int k = 0; k + 1 < n; k++) {
        const float T = std::max(0.f, ten[k] * IDT2 / EA), ps = L1[k] / HL0[a + k], soft = expf(-sq((k - h.weak) * h.h / .13f)); float st = T * ps * (1 + T) / (1 - .12f * soft);
        const float fl = YIELD + HARD * (ps - 1); if (st > fl && w[k] + w[k + 1] > 0) L1[k] *= 1 + std::min(FLOW * (st / fl - 1) * dt, .5f * (st - fl) / HARD);
        if (k == under) st /= std::max(leftOver(h.nick / (2 * h.r)), .02f);
        if (k > 1 && k < n - 3 && st > top) { top = st; at = k; }
      }
      h.dmg += expf(std::min((top - h.lim) / KIN, 8.f)) * dt / KTAU;
      if (at >= 0 && h.dmg >= 1) partHair(h, at, fr + 1);
    }, 6);
  }

  template <class F> bool each(F io) {  // everything build_nylon reads
    return io(A) && io(L) && io(R) && io(cut) && io(cross) && io(cutFrame) && io(mode) && io(fails) && io(loads) && io(rec) && io(recNick) && io(recGrip) && io(recBlade) && io(focus) && io(hair) && io(HL0) && io(hrec);
  }
  void store(const char* path) {
    FILE* f = std::fopen(path, "wb"); if (!f) return;
    uint32_t h[2] = {SIMV, uint32_t(last)}; std::fwrite(h, 4, 2, f);
    each([&](auto& v) { uint64_t n = v.size(); std::fwrite(&n, 8, 1, f); std::fwrite(v.data(), sizeof(v[0]), n, f); return true; });
    std::fclose(f);
  }
  bool restore(const char* path) {
    FILE* f = std::fopen(path, "rb"); if (!f) return false;
    uint32_t h[2] = {0, 0}; bool ok = std::fread(h, 4, 2, f) == 2 && h[0] == SIMV;
    ok = ok && each([&](auto& v) { uint64_t n = 0; if (std::fread(&n, 8, 1, f) != 1 || n > (1ull << 28)) return false; v.resize(n); return std::fread(v.data(), sizeof(v[0]), n, f) == n; });
    std::fclose(f);
    if (ok) { last = int(h[1]); N = int(A.size()); }
    return ok;
  }

  void run() {
    init();
    int M = NF * N;
    rec.resize((slot(NFR - 1) + 1) * M); recNick.assign(size_t(NFR) * NF, 0); recBlade.assign(NFR, V3(0.f)); loads.assign(NFR, {}); focus.assign(NFR, V3(0.f)); recGrip.assign(NFR, 0);
    const int warm = 40;  // frames of settling before the shot
    V3 oPrev = bladeOrigin(0);
    int step = 0, done = 0; float al = 1;  // substeps since the shot began; the frame lies this far between the last two
    for (int fr = -warm; fr < NFR; fr++) {
      if (fr >= 0) {
        if (fr == 0 || fr > WAKE) pool.run(NF, [&](int f) { for (int j = 0; j < N; j++) rec[slot(fr) * M + id(f, j)] = Fix::of(mix(P[id(f, j)], X[id(f, j)], al)); }, 32);
        if (fr == 0) hrec.resize(size_t(NFR) * HX.size());
        for (size_t k = 0; k < HX.size(); k++) hrec[size_t(fr) * HX.size() + k] = Fix::of(mix(HP[k], HX[k], al));
        for (int f = 0; f < NF; f++) recNick[size_t(fr) * NF + f] = clampf(nick[f] / (2 * R[f]));
        recBlade[fr] = mix(deflP, defl, al);
        focus[fr] = contact(oPrev, fr ? focus[fr - 1] : V3(0, 0, .25f));
        recGrip[fr] = mix(gripP, grip, al);
      }
      if (fr == -14) { carryFrames(); findPairs(); if (!BALD) growHair(); }
      if (fr >= 0 && fr < WAKE) {  // the yarn is at rest; only its fuzz stirs
        if (fr == 0) {  // by now the hairs have settled on the yarn: whatever pulled them taut meanwhile is no load
          P = X; for (const Hair& h : hair) if (h.kind != FIBRIL) for (int k = 0; k + 1 < h.n; k++) { const int i = h.a + k; HL0[i] = HR[i] = std::max(HR[i], length(HX[i + 1] - HX[i])); }
        }
        for (int s = 0; s < SUB; s++, step++, done++) { float t = (fr + float(s + 1) / SUB) / FPS; hairStep(step, fr, bladeLead(t), V3(0.f), false); }
        oPrev = bladePath(done * DT0); continue;
      }
      const bool cold = fr < 0; const float want = cold ? 0.f : simTime((fr + 1.f) / FPS) / DT0;
      for (int s = 0; cold ? s < SUB : done < want - .01f; s++, step++) {
        if (!cold) done++;
        deflP = defl; gripP = grip;
        V3 o = edgeAt = bladePath(done * DT0) + defl, slide = o - oPrev; oPrev = o; clockS += cold ? 0 : dt;
        float air = expf(-dt * (cold ? 14.f : 2.6f));
        if (step % 5 == 0) carryFrames();
        // internal damping: relax velocity differences along each filament
        pool.run(NF, [&](int f) {
          int c = cut[f]; V3 prev = V[id(f, 0)];
          for (int j = 1; j + 1 < N; j++) {
            int i = id(f, j); V3 v = V[i], nx = V[i + 1];
            V3 lo = c == j - 1 ? v : prev, hi = c == j ? v : nx;
            prev = v;
            v += ((lo + hi) * .5f - v) * (cold ? .3f : .10f * dt / DT0);
            v *= air;
            float m = length(v); if (m > 45.f) v *= 45.f / m;
            V[i] = v;
          }
        }, 32);
        // grips: a spring that runs out and a hanging weight, against what the filaments pull back with
        float pull = 0;
        for (int f = 0; f < NF; f++) {
          pull += AR[f] * std::max(.5f * (tension(f, 0) + tension(f, N - 2)), 0.f);
        }
        pullNow = pull;
        if (cold) rest = pull;  // set up so that the thread hangs at rest
        else {
          const float drive = WEIGHT / NEWTON + (rest - WEIGHT / NEWTON) * std::max(0.f, 1 - grip / TRAVEL), m = rest / (TRAVEL * sq(GRIPW));
          gripV += ((drive - pull) / m - 2 * GRIPZ * GRIPW * gripV) * dt; grip += gripV * dt;
        }
        std::memcpy(P.data(), X.data(), sizeof(V3) * M); std::fill(Q.begin(), Q.end(), 0.f);
        for (int i = 0; i < M; i++) if (W[i] > 0) X[i] += V[i] * dt;
        for (int f = 0; f < NF; f++) { X[id(f, 0)].x = -HL - grip; X[id(f, N - 1)].x = HL + grip; }
        if (step % 7 == 0) findPairs();
        solveElastic(step & 1);
        solvePairs(.22f);
        solveElastic(!(step & 1));
        solvePairs(.22f);
        for (int f = 0; f < NF; f++) load[f] = wedge[f] = 0;
        solveBlade(o, slide, true);
        {  // the holder: sprung up the face and along the edge, moved by everything the steel is pressing on
          float up = 0, on = 0; for (int f = 0; f < NF; f++) { on += load[f]; up += load[f] + wedge[f]; }
          up *= NEWTON / EA; on *= NEWTON / EA; react += (up - react) * .12f; if (cold) up = on = 0;
          const float mb = HOLDK / sq(HOLDW); V3 F = UP * std::min(up, 60.f) + EDGE * (.30f * std::min(on, 60.f));
          deflV += (F / mb - defl * sq(HOLDW) - deflV * (2 * HOLDZ * HOLDW)) * dt; if (cold) deflV = V3(0.f); defl += deflV * dt;
        }
        for (int i = 0; i < M; i++) V[i] = W[i] > 0 ? (X[i] - P[i]) / dt : V3(0.f);
        if (!hair.empty()) hairStep(step, fr, o, slide, cold);
        // ---- failure: whatever the mechanics says, any number at once or none ----
        if (cold) { if (fr >= -4) strain(o), broken.clear(), std::fill(dmg.begin(), dmg.end(), 0.f); continue; }
        strain(o);
        for (const Broke& b : broken) {
          const int i = id(b.f, b.j); float mean = 0; for (int f = 0; f < NF; f++) if (cut[f] < 0) mean += TS[id(f, N / 2)];
          const float D2 = 2 * R[b.f] * RS[i], sec = thin[i] / (PS[i] * (1 + TS[i])) * (b.how == 1 ? leftOver(nick[b.f] / D2) : 1.f);
          fails.push_back({b.f, fr + 1, step, b.how, b.j, clockS, TS[i], TS[i] / std::max(sec, 1e-3f), tough[b.f], nick[b.f] / D2, load[b.f] / EA * NEWTON, PS[i], mean / whole});
          sever(b.f, b.j, b.how, fr + 1);
        }
        if (!broken.empty()) last = broken.back().f;
      }
      al = cold ? 1.f : clampf(1 - (done - want));
      if (fr >= 0) {
        float mt = 0, xt = 0; int on = 0; for (int f = 0; f < NF; f++) if (cut[f] < 0) { float T = TS[id(f, N / 2)]; mt += T; xt = std::max(xt, T); on += load[f] > 0; }
        loads[fr] = {react, dot(defl, UP), grip, pullNow * NEWTON, whole ? mt / whole : 0.f, xt, whole, on};
      }
      if (BALD && fr > 380 && whole == 0) { for (int k = fr + 1; k < NFR; k++) recBlade[k] = defl, focus[k] = focus[fr]; break; }
      if (getenv("NYLON_LOG") && fr % 10 == 0) std::fprintf(stderr, "fr %d whole %d grip %.3f react %.2f N lift %.3f pull %.2f N T %.4f max %.4f touching %d y %.3f hairs parted %d\n", fr, whole, grip, react, dot(defl, UP), pullNow * NEWTON, loads[std::max(fr, 0)].meanT, loads[std::max(fr, 0)].maxT, loads[std::max(fr, 0)].touching, edgeY(simTime(fr / 60.f)), int(std::count_if(hair.begin(), hair.end(), [](const Hair& h) { return h.cut >= 0; })));
    }
    smoothFocus();
  }
};

const Sim& sim() {
  static Sim s;
  static std::once_flag once;
  std::call_once(once, [] {
    // NYLON_CACHE=file keeps the recording between runs. Optional: without it the thread is simulated here.
    const char* path = getenv("NYLON_CACHE");
    if (path && s.restore(path)) return;
    s.run();
    if (path) s.store(path);
  });
  return s;
}


// ---- sampling the recording -----------------------------------------------------------------
struct Look {  // one instant of the thread, with velocities
  const Sim& s; int fr; float a;
  Look(const Sim& s_, float t) : s(s_) {
    float q = clampf(t, 0.f, float(NFR - 3) / FPS) * FPS; fr = int(floorf(q + 1e-3f)); a = std::max(0.f, q - fr); if (a < 2e-3f) a = 0;
  }
  V3 at(int f, int j, int k) const { return s.at(std::max(k, 0), f, j); }
  bool isCut(int f) const { return s.cut[f] >= 0 && fr >= s.cutFrame[f]; }
  V3 vel(int f, int j) const {
    if (fr < WAKE) return V3(0.f);
    int cf = s.cutFrame[f], lo = fr - 1, hi = fr + 1;
    if (fr < cf && hi >= cf) hi = fr;
    if (fr >= cf && lo < cf) lo = fr;
    return hi > lo ? (at(f, j, hi) - at(f, j, lo)) * (float(FPS) / (hi - lo)) : V3(0.f);
  }
  V3 pos(int f, int j) const { V3 p = at(f, j, fr); return a > 0 ? p + vel(f, j) * (a / FPS) : p; }
  float nick(int f) const { return s.recNick[size_t(fr) * NF + f]; }
};

// ---- dressing the filaments ------------------------------------------------------------------
// Surface detail is pinned to the material: arc length and azimuth are taken from the resting thread, so marks do
// not swim while a filament stretches and do not jump when it parts. Every filament reads its own stretch of the
// pattern space, has its own spin (torsion of the drawn yarn) and its own slubs.
struct Dress { std::vector<float> s, off; std::vector<V3> t0, r0; std::vector<int> kind; };
const Dress& dress(const Sim& S) {
  static const Dress d = [&] {
    Dress D; const int N = S.N; D.s.resize(NF * N); D.t0.resize(NF * N); D.r0.resize(NF * N); D.off.resize(NF); D.kind.resize(NF);
    for (int f = 0; f < NF; f++) {
      std::vector<V3> X(N); for (int j = 0; j < N; j++) X[j] = S.at(0, f, j);
      D.off[f] = 6.1f * ((f * 149 + 37) % NF) + 3.f * hash1(f, 301);
      float h = hash1(f, 302); D.kind[f] = h < .46f ? 0 : (h < .82f ? 1 : 2);
      float a = kTau * hash1(f, 303), spin = mix(-1.6f, 1.6f, hash1(f, 304)), s = 0; V3 fr(0, 1, 0);
      for (int j = 0; j < N; j++) {
        V3 t = normalize(X[std::min(j + 1, N - 1)] - X[std::max(j - 1, 0)]); fr = normalize(fr - t * dot(fr, t));
        float q = a + spin * s + .5f * noise({s * .8f, f * 1.7f, 4});
        D.s[f * N + j] = s; D.t0[f * N + j] = t; D.r0[f * N + j] = fr * cosf(q) + ::cross(t, fr) * sinf(q);
        if (j + 1 < N) s += length(X[j + 1] - X[j]);
      }
    }
    return D;
  }();
  return d;
}
struct Pt { V3 p, v, t0, r0; float r, s, w; };  // one node ready to draw
enum End { OPEN, CUT, SNAP };

// A filament as a closed skin: slightly oval, slubbed, pinched where the steel sheared it, with a real cut face.
void fibre(Mesh& m, const std::vector<Pt>& q, int around, V3 col, float off, uint32_t seed, End e0, End e1) {
  const int n = int(q.size()); if (n < 2) return;
  auto P = [&](int i) { return i < 0 ? q[0].p * 2.f - q[1].p : (i >= n ? q[n - 1].p * 2.f - q[n - 2].p : q[i].p); };
  struct Ring { V3 p, v, d, x; float r, s, w, end; };  // end = distance to the nearest cut, in radii
  std::vector<Ring> R;
  const float sA = q[0].s, sB = q[n - 1].s, sd = seed * 3.7f;
  auto put = [&](int i, float u) {
    const Pt &a = q[i], &b = q[std::min(i + 1, n - 1)]; Ring k;
    k.p = catmull(P(i - 1), P(i), P(i + 1), P(i + 2), u); k.v = mix(a.v, b.v, u); k.s = mix(a.s, b.s, u); k.w = mix(a.w, b.w, u);
    V3 t0 = normalize(mix(a.t0, b.t0, u)), x = mix(a.r0, b.r0, u); k.x = x - t0 * dot(x, t0); k.d = t0;
    k.r = mix(a.r, b.r, u) * (1 + .035f * noise({k.s * 9.f, sd, 5}) + .016f * noise({k.s * 33.f, sd, 9}));
    k.end = std::min(e0 == OPEN ? 1e3f : (k.s - sA) / k.r, e1 == OPEN ? 1e3f : (sB - k.s) / k.r);
    if (e0 == SNAP || e1 == SNAP) k.r *= 1 + .55f * hash1(seed, 318) * expf(-sq(((e0 == SNAP && e1 == SNAP ? k.end : e0 == SNAP ? (k.s - sA) / k.r : (sB - k.s) / k.r) - 1.3f) / 1.1f));  // drawn nylon balls up where it lets go
    R.push_back(k);
  };
  for (int i = 0; i + 1 < n; i++) {
    const bool near = fabsf(q[i].p.x) < 1.45f || fabsf(q[i + 1].p.x) < 1.45f;
    const bool tip = (i == 0 && e0 != OPEN) || (i == n - 2 && e1 != OPEN);
    const V3 da = P(i) - P(i - 1), db = P(i + 1) - P(i), dc = P(i + 2) - P(i + 1);
    const bool bend = near && std::min(dot(da, db) / std::max(1e-12f, length(da) * length(db)), dot(db, dc) / std::max(1e-12f, length(db) * length(dc))) < .9990f;
    const int sub = tip ? 5 : bend ? 2 : 1;
    for (int k = 0; k < sub; k++) put(i, float(k) / sub);
  }
  put(n - 2, 1.f);
  const int nr = int(R.size()), b0 = int(m.pos.size());
  const float oval = .02f + .06f * hash1(seed, 311), ov = kTau * hash1(seed, 312), pinch = mix(.10f, .34f, hash1(seed, 313)), pa = kTau * hash1(seed, 314);
  std::vector<V3> X(nr), Y(nr), T(nr);
  for (int i = 0; i < nr; i++) {
    V3 d = normalize(R[std::min(i + 1, nr - 1)].p - R[std::max(i - 1, 0)].p), t0 = R[i].d, x = R[i].x;  // smallest turn from the resting tangent
    x = x - (t0 + d) * (dot(x, d) / std::max(.05f, 1 + dot(t0, d))); x = x - d * dot(x, d);
    if (length2(x) < 1e-6f) { V3 tmp; onb(d, x, tmp); }
    T[i] = d; X[i] = normalize(x); Y[i] = ::cross(d, X[i]);
  }
  auto skin = [&](int i, float c, float sn) {  // cross-section, in units of the ring radius
    const Ring& k = R[i];
    float g = 1 + oval * ((c * c - sn * sn) * cosf(2 * ov) + 2 * c * sn * sinf(2 * ov)) + .030f * noise({c * 1.1f + sd, sn * 1.1f, k.s * 6.f}) + .012f * noise({c * 2.6f, sn * 2.6f + sd, k.s * 27.f});
    float z = std::max(expf(-sq(k.end / 2.6f)), 0.f) * (k.end < 900 ? 1.f : 0.f), q2 = (c * c - sn * sn) * cosf(2 * pa) + 2 * c * sn * sinf(2 * pa);
    return g * (1 + pinch * z * q2 + .06f * z);
  };
  auto shade = [&](const Ring& k) {
    float g = noise({k.s * .7f, sd, 1}), y = noise({k.s * 1.9f, sd, 6});
    return minv(col * (1 + .05f * g) * V3(1.f, 1 - .003f * (1 + y), 1 - .010f * (1 + y)), V3(1.f));
  };
  auto push = [&](V3 p, V3 nn, V3 tx, V3 c, float w, V3 v) { m.pos.push_back(p); m.nrm.push_back(nn); m.tex.push_back(tx); m.col.push_back(c); m.w.push_back(w); m.vel.push_back(v); };
  float cs[24], sn[24]; for (int k = 0; k < around; k++) { cs[k] = cosf(kTau * k / around); sn[k] = sinf(kTau * k / around); }
  // a shear cut is not square: the face leans, and the exit side drags a small lip
  const float lean = mix(.12f, .55f, hash1(seed, 315)), la = kTau * hash1(seed, 316), lip = .5f * sq(hash1(seed, 317));
  auto slant = [&](int side, float c, float s1) { float q1 = c * cosf(la + side * 2.f) + s1 * sinf(la + side * 2.f); return lean * q1 + lip * powf(std::max(0.f, q1), 4.f) + .05f * noise({c * 3 + sd, s1 * 3, float(side)}); };
  for (int i = 0; i < nr; i++) {
    const Ring& k = R[i]; V3 c = shade(k);
    const float e = e0 == CUT ? expf(-sq((k.s - sA) / (1.3f * k.r))) : 0.f, f = e1 == CUT ? expf(-sq((sB - k.s) / (1.3f * k.r))) : 0.f;
    for (int a = 0; a < around; a++) {
      float g = skin(i, cs[a], sn[a]) * k.r;
      V3 o = X[i] * cs[a] + Y[i] * sn[a], p = k.p + o * g;
      if (e > .002f) p -= T[i] * (k.r * e * slant(0, cs[a], sn[a]));
      if (f > .002f) p += T[i] * (k.r * f * slant(1, cs[a], sn[a]));
      push(p, o, V3(cs[a] * g, k.s + off, sn[a] * g), c, k.w, k.v);
    }
  }
  auto at = [&](int i, int a) { return b0 + i * around + (a % around + around) % around; };
  for (int i = 0; i < nr; i++) for (int a = 0; a < around; a++) {
    V3 u = m.pos[at(i, a + 1)] - m.pos[at(i, a - 1)], w = m.pos[at(std::min(i + 1, nr - 1), a)] - m.pos[at(std::max(i - 1, 0), a)], nn = ::cross(u, w);
    if (length2(nn) > 1e-20f) { nn = normalize(nn); if (dot(nn, m.nrm[at(i, a)]) > .2f) m.nrm[at(i, a)] = nn; }
  }
  for (int i = 0; i + 1 < nr; i++) for (int a = 0; a < around; a++) { int A = at(i, a), B = at(i, a + 1), C = at(i + 1, a), D = at(i + 1, a + 1); m.tri.push_back({A, B, D}); m.tri.push_back({A, D, C}); }
  auto close = [&](int side, End e) {
    const int i = side ? nr - 1 : 0; const Ring& k = R[i]; const V3 out = side ? T[i] : -T[i], c = shade(k);
    constexpr int Q = 4; static const float rq[2][Q] = {{1.f, .93f, .62f, .28f}, {1.f, .90f, .66f, .34f}}; static const float hq[2][Q] = {{0, .035f, .02f, 0}, {0, .45f, .80f, .97f}};
    const int t = e == SNAP; int prev = int(m.pos.size());
    for (int r = 0; r < Q; r++) for (int a = 0; a < around; a++) {
      V3 b = m.pos[at(i, a)], ax = k.p; float y = rq[t][r];
      float rough = t ? 0.f : .05f * y * noise({cs[a] * y * 5 + sd, sn[a] * y * 5, float(side) + 3});  // tear marks on the face
      V3 p = ax + (b - ax) * y + out * (k.r * (hq[t][r] + rough));
      push(p, t ? normalize((b - ax) * (y / k.r) + out * (hq[t][r] + .15f)) : normalize(out + (b - ax) * ((r == 0 ? .7f : .12f) / k.r) + (hash3(seed * 64 + a, r + side * 7) - .5f) * .16f),
           V3(cs[a] * y * k.r, k.s + off + (1 - y) * k.r, sn[a] * y * k.r), c, e == OPEN ? 0.f : std::max(k.w, .55f), k.v);
    }
    int top = int(m.pos.size()); push(k.p + out * (k.r * (t ? 1.f : .01f)), out, V3(0, k.s + off + k.r, 0), c, e == OPEN ? 0.f : std::max(k.w, .55f), k.v);
    auto tri = [&](int A, int B, int C) { if (side) m.tri.push_back({A, B, C}); else m.tri.push_back({A, C, B}); };
    for (int a = 0; a < around; a++) {
      int a1 = (a + 1) % around;
      for (int r = 0; r + 1 < Q; r++) { int A = prev + r * around + a, B = prev + r * around + a1, C = A + around, D = B + around; tri(A, B, D); tri(A, D, C); }
      tri(prev + (Q - 1) * around + a, prev + (Q - 1) * around + a1, top);
    }
  };
  close(0, e0); close(1, e1);
}

// ---- blade ----------------------------------------------------------------------------------
// local axes: x across the blade, y up the face, z along the edge (towards camera); origin on the nominal edge
// A single-edge razor blade: .22 mm sheet, folded spine, a notch in either end.
constexpr float S0 = -9.f, S1 = 26.f, FACE = 15.6f, LOW = 1.25f;
float notch(float h) { return 1.75f * smoothstep(8.7f, 9.15f, h) * smoothstep(11.75f, 11.3f, h); }
float endInset(float h, float z) { return notch(h) * (smoothstep(-4.6f, S0, z) - smoothstep(S1 - 4.6f, S1, z)); }
float edgeWear(float z) {  // how far the real edge sits above the nominal one: honing serration, waviness, a few nicks
  float v = .0012f + .0010f * fbm({z * 95.f, 1.3f, 0}, 3) + .0014f * fbm({z * 24.f, 7.7f, 0}, 3) + .0016f * noise({z * 4.1f, 3.1f, 0});
  float saw = fractf(z * 52.f + .35f * noise({z * 13.f, 9.f, 0}));
  v += .0011f * saw * (.4f + .6f * hash1(uint32_t(int(floorf(z * 52.f)) + 4096), 5));
  for (int i = 0; i < 16; i++) {
    float c = mix(-6.f, 8.f, hash1(i, 61)), w = mix(.006f, .022f, hash1(i, 62)), h = mix(.002f, .0075f, sq(hash1(i, 63)));
    v += h * expf(-sq((z - c) / w)) * (1 + .35f * noise({z * 260.f, float(i), 0}));
  }
  return std::max(v, 0.f);
}
struct Blade { std::shared_ptr<const Mesh> bevel, micro, face, heel, spine; };
const Blade& blade() {
  static const Blade b = [] {
    // z stations: 7 um near the thread, coarser away from it
    std::vector<float> zs;
    for (float z = S0; z < S1;) { zs.push_back(z); float d = std::max(0.f, std::max(-2.6f - z, z - 4.2f)); z += .007f + .05f * std::min(d, 3.f); }
    zs.push_back(S1);
    constexpr float MB = .030f;  // micro-bevel height
    const float mbx = BT * (MB / BH) * 1.0f;
    auto strip = [&](const std::vector<float>& hs, const std::function<V3(float h, float z, float side)>& at, bool alongEdge, const std::vector<float>& zs) {
      Mesh m; int nz = int(zs.size()), nh = int(hs.size());
      for (int side = 0; side < 2; side++) {
        int b0 = int(m.pos.size()); float sg = side ? 1.f : -1.f;
        for (int i = 0; i < nh; i++) for (float z : zs) {
          V3 p = at(hs[i], z, sg); m.pos.push_back(p);
          // tex Y runs with the grinding marks: across the edge on the bevels, along it on the face
          m.tex.push_back(alongEdge ? V3(p.y, z, sg * 3.f) : V3(z + .10f * p.y, p.y, sg * 3.f));
        }
        for (int i = 0; i + 1 < nh; i++) for (int k = 0; k + 1 < nz; k++) {
          int a = b0 + i * nz + k, b = a + 1, c = a + nz, d = c + 1;
          if (side) { m.tri.push_back({a, c, b}); m.tri.push_back({b, c, d}); } else { m.tri.push_back({a, b, c}); m.tri.push_back({b, d, c}); }
        }
      }
      m.computeNormals();
      return std::make_shared<const Mesh>(std::move(m));
    };
    // slow grinding waviness of the bevel plane, fractions of a micron to a micron: bends reflections, not silhouettes
    auto wav = [](float h, float z, float sg) { return .0011f * noise({z * 1.7f, h * .8f, sg * 5}) + .00035f * noise({z * 21.f + h * 2.f, h * 1.5f, sg * 9}); };
    // the shoulder where the bevel meets the face is not a ruled line either
    auto shoulder = [](float z, float sg) { return BH + .010f * noise({z * .9f, sg * 4, 2}) + .0035f * noise({z * 17.f, sg * 4, 5}); };
    Blade r;
    std::vector<float> h0, h1, h2;
    for (int i = 0; i <= 10; i++) h0.push_back(i / 10.f);
    for (int i = 0; i <= 26; i++) h1.push_back(i / 26.f);
    for (int i = 0; i <= 14; i++) h2.push_back(sq(i / 14.f));
    r.micro = strip(h0, [&](float u, float z, float sg) {
      float e = edgeWear(z), h = mix(e, MB, u), x = .0009f + (mbx - .0009f) * powf(u, .82f);
      return V3(sg * (u == 0 ? .0f : x), h, z);
    }, false, zs);
    r.bevel = strip(h1, [&](float u, float z, float sg) {
      float top = shoulder(z, sg), h = mix(MB, top, u);
      return V3(sg * (mix(mbx, BT, (h - MB) / (top - MB)) + wav(h, z, sg) * smoothstep(0.f, .1f, u) * smoothstep(1.f, .9f, u)), h, z);
    }, false, zs);
    Mesh face = *strip(h2, [&](float u, float z, float sg) { float top = shoulder(z, sg); return V3(sg * BT, mix(top, LOW, u), z); }, true, zs);
    std::vector<float> zc, h3;  // the plain part of the sheet, up to the fold
    for (int i = 0; i <= 180; i++) zc.push_back(mix(S0, S1, i / 180.f));
    for (float h = LOW; h < 8.6f; h += .9f) h3.push_back(h);
    for (float h = 8.6f; h < 11.9f; h += (fabsf(h - 8.95f) < .4f || fabsf(h - 11.5f) < .4f) ? .035f : .25f) h3.push_back(h);
    h3.push_back(13.f); h3.push_back(FACE);
    face.append(*strip(h3, [&](float h, float z, float sg) { return V3(sg * BT, h, z + endInset(h, z)); }, true, zc));
    r.face = std::make_shared<const Mesh>(std::move(face));
    // sheared end walls, following the notches
    { Mesh m;
      for (int s = 0; s < 2; s++) {
        const float z = s ? S1 : S0; std::vector<V2> pr{{.0009f, edgeWear(z)}, {mbx, MB}, {BT, .5f * (shoulder(z, 1) + shoulder(z, -1))}}; for (float h : h3) pr.push_back({BT, h});
        const int b = int(m.pos.size());
        for (auto& q : pr) for (int k = 0; k < 2; k++) { V3 v{k ? q.x : -q.x, q.y, z + endInset(q.y, z)}; m.pos.push_back(v); m.tex.push_back({v.x, v.y * 3, 1.f + s}); }
        for (int i = 0; i + 1 < int(pr.size()); i++) { int A = b + 2 * i, B = A + 1, C = A + 2, E = A + 3; if (s) { m.tri.push_back({A, B, E}); m.tri.push_back({A, E, C}); } else { m.tri.push_back({A, E, B}); m.tri.push_back({A, C, E}); } }
      }
      m.computeNormals(); r.heel = std::make_shared<const Mesh>(std::move(m)); }
    // the spine: strip steel folded over the back and crimped, so its lips and flanks are never quite true
    { constexpr float HW = .47f, B0 = 12.75f, T0 = 15.95f; std::vector<V2> pr;
      auto arc = [&](V2 c, float rr, float a0, float a1, int n) { for (int i = 0; i <= n; i++) { float a = mix(a0, a1, float(i) / n); pr.push_back({c.x + rr * cosf(a), c.y + rr * sinf(a)}); } };
      pr.push_back({BT + .004f, B0 + .10f}); arc({HW - .14f, B0 + .14f}, .14f, -kPi * .5f, 0, 10);
      for (int i = 1; i < 16; i++) pr.push_back({HW, mix(B0 + .14f, T0, i / 16.f)});
      arc({0, T0}, HW, 0, kPi, 36);
      for (int i = 1; i < 16; i++) pr.push_back({-HW, mix(T0, B0 + .14f, i / 16.f)});
      arc({-HW + .14f, B0 + .14f}, .14f, kPi, kPi * 1.5f, 10); pr.push_back({-BT - .004f, B0 + .10f});
      Mesh m; const int np = int(pr.size()), nz = 700;
      for (int k = 0; k <= nz; k++) for (int i = 0; i < np; i++) {
        float z = mix(S0 + .06f, S1 - .05f, float(k) / nz); V2 q = pr[i]; float flank = smoothstep(B0 + .1f, B0 + .7f, q.y) * smoothstep(T0 + .1f, T0 - .5f, q.y), sg = q.x > 0 ? 1.f : -1.f;
        float dent = 0; for (int d = 0; d < 6; d++) dent += expf(-powf(sq((z - (S0 + 3.2f + 5.7f * d)) / 1.05f) + sq((q.y - 14.25f) / .52f), 2.f));  // crimps
        q.x -= sg * flank * (.085f * dent + .010f * noise({z * .55f, q.y * .5f, sg * 3})); q.y += .012f * noise({z * .8f, sg * 4, 1}) * smoothstep(T0, B0, q.y);
        float end = std::min(z - S0 - .06f, S1 - .05f - z), rr = 1 - .05f * expf(-end / .05f); m.pos.push_back({q.x * rr, q.y, z}); m.tex.push_back({q.x + q.y, z, sg});
      }
      for (int k = 0; k < nz; k++) for (int i = 0; i + 1 < np; i++) { int A = k * np + i, B = A + 1, C = A + np, E = C + 1; m.tri.push_back({A, B, E}); m.tri.push_back({A, E, C}); }
      m.computeNormals();
      for (int e = 0; e < 2; e++) { int b = int(m.pos.size()), o = e ? nz * np : 0; for (int i = 0; i < np; i++) { m.pos.push_back(m.pos[o + i]); m.nrm.push_back({0, 0, e ? 1.f : -1.f}); m.tex.push_back(m.tex[o + i]); }
        for (int i = 0; i + 1 < np / 2; i++) { int A = b + i, B = b + i + 1, C = b + np - 1 - i, E = b + np - 2 - i; if (e) { m.tri.push_back({A, B, E}); m.tri.push_back({A, E, C}); } else { m.tri.push_back({A, E, B}); m.tri.push_back({A, C, E}); } } }
      r.spine = std::make_shared<const Mesh>(std::move(m)); }
    return r;
  }();
  return b;
}

// ---- the rig that explains the shot ------------------------------------------------------------
// The thread runs on past the simulated part to two turned posts and is wound on them; a clamp holds the blade by its spine.
constexpr float POSTX = 27.f, POSTR = 2.6f, WRAP = POSTR + .425f;
struct Rig { std::shared_ptr<const Mesh> yarn[3], post, clamp, screws; };
const Rig& rig(const Sim& S, const Dress& D) {
  static const Rig g = [&] {
    Rig r;
    auto lead = [](float a, V3 q) {  // carries a point of the straight thread onto the wound path
      float sg = a < 0 ? -1.f : 1.f, l = fabsf(a) - POSTX; if (l <= 0) return q;
      float ph = l / WRAP, dr = 1.05f / kTau, y = -dr * ph * ph / (ph + .6f), dy = -dr * (ph * ph + 1.2f * ph) / sq(ph + .6f);
      V3 Z{sg * sinf(ph), 0, cosf(ph)}, T = normalize(V3(sg * cosf(ph) * WRAP, dy, -sinf(ph) * WRAP)) * sg, Y = normalize(::cross(Z, T));
      return V3(sg * POSTX, y, -WRAP) + Z * (WRAP + q.z) + Y * q.y + T * (q.x - a);
    };
    std::vector<Mesh> part(NF);
    parallelFor(NF, [&](int f) {
      if (f % FPP < SKIN) return;  // the two outer shells hide the rest
      const float a1 = POSTX + WRAP * kPi * 5.f; const V3 col = V3(.978f, .970f, .955f) * (.84f + .16f * hash1(f, 72)); std::vector<Pt> q;
      for (int sd = 0; sd < 2; sd++) {
        q.clear(); const int k = f * S.N + (sd ? S.N - 1 : 0); const int n = int((a1 - 7.6f) / .20f);
        for (int i = 0; i <= n; i++) {
          float a = 7.6f + .20f * i; if (sd == 0) a = -(7.6f + .20f * (n - i));
          V3 p = lead(a, Sim::filamentPoint(f, a)), d = normalize(lead(a + .02f, Sim::filamentPoint(f, a + .02f)) - p), up = lead(a, V3(a, 1, 0)) - lead(a, V3(a, 0, 0));
          q.push_back({p, V3(0.f), d, up, S.R[f], D.s[k] + (a - S.A[sd ? S.N - 1 : 0]) * 1.1f, 0});
        }
        fibre(part[f], q, 6, col, D.off[f], f, OPEN, OPEN);
      }
    }, 4);
    for (int k = 0; k < 3; k++) { Mesh m; for (int f = 0; f < NF; f++) if (D.kind[f] == k && !part[f].pos.empty()) m.append(part[f]); m.vel.clear(); r.yarn[k] = std::make_shared<const Mesh>(std::move(m)); }
    { std::vector<V2> pr;  // turned post: collar, waist with generous fillets, flange, crowned top
      auto arc = [&](float cx, float cy, float rr, float a0, float a1, int n) { for (int i = 0; i <= n; i++) { float a = mix(a0, a1, float(i) / n); pr.push_back({cx + rr * cosf(a), cy + rr * sinf(a)}); } };
      pr.push_back({4.3f, -20.f}); for (int i = 1; i < 30; i++) pr.push_back({4.3f, mix(-20.f, -4.75f, i / 30.f)});
      arc(4.05f, -4.75f, .25f, 0, kPi * .5f, 10); arc(POSTR + .5f, -4.f, .5f, kPi * 1.5f, kPi, 14);
      for (int i = 1; i < 24; i++) pr.push_back({POSTR + .02f * noise({i * .7f, 2, 2}), mix(-4.f, .95f, i / 24.f)});
      arc(POSTR + .45f, .95f, .45f, kPi, kPi * .5f, 14); arc(3.42f, 1.62f, .22f, -kPi * .5f, 0, 10); for (int i = 1; i < 6; i++) pr.push_back({3.64f, mix(1.62f, 2.35f, i / 6.f)});
      arc(3.42f, 2.35f, .22f, 0, kPi * .42f, 10); for (int i = 1; i <= 16; i++) { float u = i / 16.f; pr.push_back({mix(3.47f, 0.f, u), 2.56f + .42f * (1 - sq(1 - u))}); }
      Mesh m = makeLathe(pr, 288); m.computeNormals(); m.tex.resize(m.pos.size());
      for (size_t i = 0; i < m.pos.size(); i++) { V3 p = m.pos[i]; float rr = sqrtf(p.x * p.x + p.z * p.z); m.tex[i] = {p.y + .8f * rr, 2.6f * atan2f(p.x, -p.z), rr}; }
      r.post = std::make_shared<const Mesh>(std::move(m)); }
    auto rbox = [](V3 p, V3 h, float rr) { V3 d{fabsf(p.x) - h.x + rr, fabsf(p.y) - h.y + rr, fabsf(p.z) - h.z + rr}; return length(maxv(d, V3(0.f))) + std::min(std::max(d.x, std::max(d.y, d.z)), 0.f) - rr; };
    r.clamp = std::make_shared<const Mesh>(makeSdf([&](V3 p) {
      float b = rbox(p - V3(0, 25.2f, 10), {3.5f, 11.f, 7.f}, .30f);
      b = std::max(b, (fabsf(p.x) - 1.35f - 1.05f * (p.y - 14.2f)) * .69f);      // jaws taper to the spine
      b = std::max(b, -(rbox(p - V3(0, 13.f, 10), {.46f, 3.52f, 9.f}, .12f)));  // slot
      b = std::max(b, -(rbox(p - V3(0, 22.f, 10), {.16f, 6.5f, 9.f}, .05f)));   // relief cut that lets the jaws close
      return b;
    }, V3(-4, 13.6f, 2.4f), V3(4, 36.6f, 17.6f), .14f));
    { Mesh m; for (int i = 0; i < 2; i++) {
        V3 c(3.5f, 19.4f, 6.4f + 7.2f * i); float spin = .5f + 1.9f * i;
        m.append(makeSdf([&](V3 p) {
          V3 q = p - c; float rr = sqrtf(q.y * q.y + q.z * q.z); rr += .022f * smoothstep(.5f, .3f, fabsf(q.x - .55f)) * cosf(48 * atan2f(q.y, q.z));  // knurl
          V2 d{rr - 1.42f + .12f, fabsf(q.x - .55f) - .62f + .12f}; float cap = sqrtf(sq(std::max(d.x, 0.f)) + sq(std::max(d.y, 0.f))) + std::min(std::max(d.x, d.y), 0.f) - .12f;
          float hx = -9; for (int k = 0; k < 3; k++) { float a = spin + k * kPi / 3; hx = std::max(hx, fabsf(q.y * cosf(a) + q.z * sinf(a)) - .66f); }
          return std::max(cap, -std::max(hx, .55f - q.x));
        }, c - V3(.3f, 1.6f, 1.6f), c + V3(1.35f, 1.6f, 1.6f), .035f)); }
      r.screws = std::make_shared<const Mesh>(std::move(m)); }
    return r;
  }();
  return g;
}

// ---- camera ---------------------------------------------------------------------------------
// First the whole set-up, held for about a second, then one unbroken push to the edge.
const Key kDist[] = {{0, logf(224.f)}, {1.f, logf(211.f)}, {2.72f, logf(10.2f)}, {4.2f, logf(9.6f)}, {5.6f, logf(9.8f)}, {6.6f, logf(10.6f)}, {7.1f, logf(10.2f)}, {8.2f, logf(10.9f)}};
constexpr Key kYaw[] = {{0, .63f}, {1.f, .60f}, {2.65f, .44f}, {7.f, .33f}, {8.2f, .30f}};
constexpr Key kElev[] = {{0, .125f}, {1.f, .115f}, {2.65f, .05f}, {7.f, .03f}, {8.2f, .04f}};
constexpr Key kRoll[] = {{0, .0f}, {.9f, .0f}, {2.6f, .12f}, {8.2f, .12f}};
constexpr Key kOffX[] = {{0, .042f}, {1.f, .042f}, {2.2f, .035f}, {8.2f, .035f}};   // framing, in picture widths
constexpr Key kOffY[] = {{0, .180f}, {1.f, .170f}, {2.2f, .035f}, {5.9f, .035f}, {6.7f, -.005f}, {8.2f, -.005f}};
constexpr Key kStop[] = {{0, .0050f}, {1.f, .0055f}, {2.6f, .0130f}, {4.6f, .0115f}, {6.5f, .0075f}, {8.2f, .0075f}};  // lens radius over distance
constexpr Key kNear[] = {{0, 0}, {1.6f, .02f}, {2.6f, .15f}, {3.4f, .17f}, {4.9f, .14f}, {6.2f, .05f}, {6.9f, 0}};  // focus sits on the near strands being cut, then on the edge
Camera camera(const Sim& s, float t) {
  float q = clampf(t * FPS, 0.f, NFR - 2.f); int i = int(q);
  V3 f = mix(s.focus[i], s.focus[i + 1], q - i);
  float D = expf(track(kDist, t)), yaw = track(kYaw, t), el = track(kElev, t);
  V3 dir{sinf(yaw) * cosf(el), sinf(el), cosf(yaw) * cosf(el)};
  Camera c;
  c.vfov = 9.2f;
  V3 right = normalize(::cross(-dir, V3(0, 1, 0))), up = ::cross(right, -dir);
  float W = 2 * D * tanf(c.vfov * kPi / 360) * 16 / 9;
  // breathing of a heavy macro rail, a fraction of a percent of the frame
  V3 sway = right * (.0022f * W * noise({t * .55f, 3, 0})) + up * (.0022f * W * noise({t * .6f, 8, 0}));
  c.target = f + right * (track(kOffX, t) * W) + up * (track(kOffY, t) * W) + sway;
  c.pos = c.target + dir * D;
  const float roll = track(kRoll, t); c.up = normalize(up * cosf(roll) + right * sinf(roll));
  // after the last strand goes, focus eases over to the ends that were cut last
  const float tb = s.cutFrame[s.last] / float(FPS), pull = smootherstep(tb + .04f, tb + .48f, t); V3 tips = f;
  if (pull > 0) {
    V3 sum(0.f); int n = 0; const float a = q - i;
    for (int k = 0; k < NF; k++) if (s.cut[k] >= 0 && s.cutFrame[k] > s.cutFrame[s.last] - 60 && s.cutFrame[k] <= s.cutFrame[s.last]) { sum += mix(s.at(i, k, s.cut[k] + 1), s.at(i + 1, k, s.cut[k] + 1), a); n++; }
    if (n) tips = sum / float(n);
  }
  c.focusOn(mix(f + dir * track(kNear, t), tips, pull));
  c.aperture = track(kStop, t) * D;
  c.blades = 9; c.bladeAngle = .2f; c.fringe = 0;
  return c;
}

}  // namespace ny
}  // namespace

#ifndef NYLON_SIM_ONLY
void build_nylon(Scene& s, float t) {
  using namespace ny;
  const Sim& S = sim();
  const Look L(S, t);
  s.selfMotion = true;

  // ---- camera ----
  s.cam = camera(S, t);
  const float e = 1.f / 240;
  Camera c0 = camera(S, std::max(0.f, t - e)), c1 = camera(S, t + e);
  s.cam.vel = (c1.pos - c0.pos) / (t + e - std::max(0.f, t - e)); s.cam.targetVel = (c1.target - c0.target) / (t + e - std::max(0.f, t - e));

  const float mac = smoothstep(60.f, 13.f, length(s.cam.pos - s.cam.target));  // 0 = whole set-up, 1 = at the edge

  auto seen = [&](float q) { return bladeLead(q) + S.deflAt(q); };  // the holder's path plus how far it gives way

  // ---- materials ----
  // Three lots of yarn, as in any real rope: bright, semi-dull (titania in the melt) and aged. Vertex w = stress whitening.
  int mNylon[3];
  for (int k = 0; k < 3; k++) {
    Mat ny; ny.name = k == 0 ? "nylon bright" : k == 1 ? "nylon semi-dull" : "nylon aged";
    const uint32_t sd = 40u * k;
    // clear drawn filament: little body colour, a hard polished skin; what is seen is mostly light sliding along it
    ny.color = (k == 2 ? V3(.60f, .59f, .575f) : V3(.70f, .705f, .715f)) * mix(1.f, k == 1 ? .74f : .62f, mac); ny.ior = 1.53f; ny.spec = mix(1.6f, 3.4f, mac); ny.rough = k == 0 ? .10f : k == 1 ? .135f : .18f;
    ny.sss = k == 0 ? .34f : k == 1 ? .24f : .16f; ny.sssRadius = V3(.0185f, .0178f, .0165f) * (k == 0 ? 1.35f : k == 1 ? .95f : .75f);
    // Seen close, light goes through a filament and is bent by it; the share that does not is the titania and the crazing.
    ny.trans = (k == 0 ? .80f : k == 1 ? .66f : .72f) * mac; ny.fastShadow = true; ny.absorb = V3(1.2f, 1.25f, 1.4f);
    ny.color = mix(ny.color, k == 2 ? V3(.92f, .905f, .89f) : V3(.955f, .945f, .935f), mac); ny.sss = mix(ny.sss, .10f, mac);
    ny.add({.pat = Pat::Brushed, .size = {.0024f, .36f, .0024f}, .octaves = 4, .warp = .25f, .bump = .00012f, .rough = .05f, .seed = sd + 3});  // die lines
    ny.add({.pat = Pat::Fbm, .size = {.016f, .09f, .016f}, .octaves = 5, .warp = .6f, .lo = .46f, .hi = .84f, .color = V3(.34f, .335f, .325f), .colorMix = mix(.35f, .12f, mac), .rough = .12f, .sss = -.10f, .seed = sd + 5});  // finish oil, dried in patches
    ny.add({.pat = Pat::Speckle, .size = V3(k == 1 ? .0055f : .008f), .octaves = 2, .lo = .35f, .hi = .85f, .bump = .0003f, .color = V3(.86f, .86f, .85f), .colorMix = .40f, .rough = .10f, .sss = -.2f, .seed = sd + 9});  // delustrant, gels, dust
    ny.add({.pat = Pat::Fbm, .size = {.030f, .050f, .030f}, .octaves = 3, .lo = .30f, .hi = .80f, .bump = .00055f, .seed = sd + 12});  // slubs and flats left by the lay plate: the highlight breaks into beads
    ny.add({.pat = Pat::Ridged, .size = {.0065f, .0032f, .0065f}, .octaves = 3, .warp = .5f, .lo = .1f, .hi = .75f, .bump = .0004f, .color = V3(.92f, .92f, .915f), .colorMix = .42f, .rough = .11f, .trans = -.25f, .sss = -.4f, .useW = true, .seed = sd + 15});  // crazing across the filament
    ny.add({.pat = Pat::Fbm, .size = {.09f, .7f, .09f}, .octaves = 3, .lo = .62f, .hi = .92f, .color = V3(.40f, .385f, .365f), .colorMix = mix(.22f, .10f, mac), .rough = .08f, .seed = sd + 18});  // handling grime
    mNylon[k] = s.mat(ny);
  }
  int mHair;
  { Mat h; h.name = "fine nylon"; h.color = V3(.62f, .625f, .635f); h.ior = 1.53f; h.spec = 3.8f; h.rough = .085f; h.sss = .30f;
    h.trans = .80f * mac; h.fastShadow = true; h.absorb = V3(1.2f, 1.25f, 1.4f); h.color = mix(h.color, V3(.93f, .935f, .94f), mac); h.sss = mix(h.sss, .10f, mac);
    h.sssRadius = V3(.012f, .0118f, .0112f);
    h.add({.pat = Pat::Brushed, .size = {.0016f, .16f, .0016f}, .octaves = 3, .bump = .00008f, .rough = .03f, .seed = 71});
    h.add({.pat = Pat::Fbm, .size = {.02f, .055f, .02f}, .octaves = 4, .lo = .45f, .hi = .8f, .bump = .0004f, .rough = .06f, .sss = -.15f, .seed = 72});  // beads and dents along the hair break the highlight up
    h.add({.pat = Pat::Ridged, .size = {.008f, .004f, .008f}, .octaves = 2, .lo = .1f, .hi = .75f, .bump = .0003f, .color = V3(.92f), .colorMix = .6f, .rough = .14f, .sss = -.3f, .useW = true, .seed = 73});
    mHair = s.mat(h); }
  Mat li = diffuseMat(srgb(.93f, .90f, .86f), .35f); li.name = "lint"; li.sheen = .3f;
  const int mLint = s.mat(li);
  Mat fc = metalMat(V3(.71f, .73f, .735f), .22f); fc.name = "blade face"; fc.aniso = .72f;
  fc.add({.pat = Pat::Brushed, .size = {.012f, 3.2f, .012f}, .octaves = 5, .bump = .00045f, .rough = .10f, .seed = 11});
  fc.add({.pat = Pat::Brushed, .size = {.085f, 9.f, .085f}, .octaves = 3, .lo = .35f, .hi = .9f, .color = V3(.40f, .39f, .385f), .colorMix = .45f, .rough = .12f, .seed = 12});
  fc.add({.pat = Pat::Scratches, .size = V3(.55f), .octaves = 3, .lo = .4f, .hi = .9f, .bump = -.0006f, .rough = .15f, .seed = 13});
  fc.add({.pat = Pat::Fbm, .size = V3(1.7f), .octaves = 5, .lo = .45f, .hi = .85f, .color = V3(.34f, .32f, .31f), .colorMix = .35f, .rough = .14f, .seed = 14});
  const int mFace = s.mat(fc);
  Mat bv = metalMat(V3(.775f, .80f, .805f), .115f); bv.name = "ground bevel"; bv.aniso = .66f;
  bv.add({.pat = Pat::Brushed, .size = {.0042f, .55f, .0042f}, .octaves = 4, .bump = .00022f, .rough = .10f, .seed = 21});
  bv.add({.pat = Pat::Brushed, .size = {.030f, 1.4f, .030f}, .octaves = 3, .lo = .45f, .hi = .95f, .bump = -.0005f, .rough = .14f, .seed = 22});
  bv.add({.pat = Pat::Scratches, .size = V3(.16f), .octaves = 2, .lo = .55f, .hi = .95f, .bump = -.0004f, .rough = .12f, .seed = 23});
  bv.add({.pat = Pat::Speckle, .size = V3(.05f), .octaves = 2, .lo = .55f, .hi = .9f, .color = V3(.25f, .23f, .22f), .colorMix = .5f, .rough = .25f, .seed = 24});
  const int mBevel = s.mat(bv);
  Mat mb = metalMat(V3(.86f, .855f, .845f), .10f); mb.name = "honed edge"; mb.aniso = .4f;
  mb.add({.pat = Pat::Brushed, .size = {.0019f, .08f, .0019f}, .octaves = 3, .bump = .00012f, .rough = .12f, .seed = 31});
  const int mEdge = s.mat(mb);

  // ---- rig ----
  const bool wide = length(s.cam.pos - s.cam.target) > 13.f;
  const Dress& D = dress(S);
  Mat sp = metalMat(V3(.72f, .705f, .68f), .22f); sp.name = "folded spine"; sp.aniso = .45f;
  sp.add({.pat = Pat::Brushed, .size = {.02f, 2.6f, .02f}, .octaves = 4, .bump = .0007f, .rough = .10f, .seed = 41});
  sp.add({.pat = Pat::Scratches, .size = V3(.9f), .octaves = 3, .lo = .45f, .hi = .92f, .bump = -.0012f, .rough = .16f, .seed = 42});
  sp.add({.pat = Pat::Fbm, .size = V3(2.3f), .octaves = 5, .lo = .5f, .hi = .85f, .color = V3(.46f, .41f, .36f), .colorMix = .35f, .rough = .18f, .seed = 43});  // tarnish and thumb marks
  const int mSpine = s.mat(sp);
  if (wide) {
    Mat br = metalMat(V3(.80f, .62f, .36f), .20f); br.name = "turned brass"; br.aniso = .6f;
    br.add({.pat = Pat::Brushed, .size = {.030f, 6.f, .030f}, .octaves = 4, .bump = .0009f, .rough = .10f, .seed = 51});
    br.add({.pat = Pat::Fbm, .size = V3(1.5f), .octaves = 5, .warp = .5f, .lo = .48f, .hi = .85f, .color = V3(.42f, .27f, .14f), .colorMix = .55f, .rough = .20f, .seed = 52});  // patina
    br.add({.pat = Pat::Scratches, .size = V3(1.1f), .octaves = 3, .lo = .5f, .hi = .92f, .bump = -.0014f, .rough = .14f, .seed = 53});
    const int mBrass = s.mat(br);
    Mat an = diffuseMat(V3(.020f, .019f, .020f), .36f); an.name = "black anodised"; an.ior = 1.75f;
    an.add({.pat = Pat::Speckle, .size = V3(.05f), .octaves = 2, .lo = .2f, .hi = .8f, .bump = .0022f, .rough = .10f, .seed = 61});
    an.add({.pat = Pat::Scratches, .size = V3(1.6f), .octaves = 3, .lo = .6f, .hi = .95f, .color = V3(.10f, .098f, .095f), .colorMix = .5f, .rough = -.08f, .seed = 62});
    const int mAnod = s.mat(an);
    const Rig& G = rig(S, D);
    for (int k = 0; k < 3; k++) s.instance(G.yarn[k], mNylon[k], Xf{});
    for (int k = 0; k < 2; k++) s.instance(G.post, mBrass, move({k ? POSTX : -POSTX, 0, -WRAP}) * rotate({0, 1, 0}, k ? .4f : 2.1f));
    const V3 bo = seen(t), bv0 = (seen(t + e) - seen(std::max(0.f, t - e))) / (t + e - std::max(0.f, t - e)); Xf cx; cx.y = UP; cx.z = EDGE; cx.o = bo;
    s.instance(G.clamp, mAnod, cx); s.insts.back().vel = bv0;
    s.instance(G.screws, mSpine, cx); s.insts.back().vel = bv0;
  }

  // ---- blade ----
  const V3 o = seen(t), bvel = (seen(t + e) - seen(std::max(0.f, t - e))) / (t + e - std::max(0.f, t - e));
  Xf bx; bx.x = V3(1, 0, 0); bx.y = UP; bx.z = EDGE; bx.o = o;
  const Blade& B = blade();
  s.instance(B.face, mFace, bx); s.insts.back().vel = bvel;
  s.instance(B.bevel, mBevel, bx); s.insts.back().vel = bvel;
  s.instance(B.micro, mEdge, bx); s.insts.back().vel = bvel;
  s.instance(B.heel, mFace, bx); s.insts.back().vel = bvel;
  s.instance(B.spine, mSpine, bx); s.insts.back().vel = bvel;

  // ---- filaments ----
  std::vector<V3> p; std::vector<float> r;
  const float gr = S.recGrip[L.fr];
  auto tint = [](int f) { float h = hash1(f, 71), g = hash1(f, 73); return mix(V3(.955f, .945f, .925f), V3(1.f), h) * (.84f + .16f * hash1(f, 72)) * V3(1.f, 1 - .006f * g, 1 - .02f * g * g); };
  std::vector<Mesh> part(NF);
  parallelFor(NF, [&](int f) {
    std::vector<Pt> q;
    const V3 col = tint(f);
    const bool parted = L.isCut(f);
    // stress whitening: crazes gather where the edge has bitten in, and stay on the cut ends
    const float hurt = parted ? .8f : .7f * smoothstep(0.f, .6f, L.nick(f)), wide = mix(.035f, .11f, hash1(f, 305));
    const int ringNo = f % FPP, around = parted || ringNo >= SKIN ? 12 : 7;
    const End broke = S.mode[f] == 2 ? SNAP : CUT;
    auto side = [&](int j0, int j1, End a0, End a1) {
      q.clear();
      auto beyond = [&](float a, int e) {  // past the simulated part, out of focus
        V3 c = Sim::filamentPoint(f, a); c.x += a < 0 ? -gr : gr; int k = f * S.N + e;
        q.push_back({c, V3(0.f), D.t0[k], D.r0[k], S.R[f], D.s[k] + (a - S.A[e]) * 1.1f, 0});
      };
      if (a0 == OPEN) for (float a = -HL - 2.75f; a < -HL - .1f; a += .25f) beyond(a, 0);
      for (int j = j0; j <= j1; j++) {
        int k = f * S.N + j; float a = S.A[j], x = a - S.A[S.cross[f]];
        float w = hurt * (.75f * expf(-sq(x / wide)) + .25f * expf(-sq(x / (3 * wide))));
        const int c = S.cut[f], ja = std::max(j - 2, parted && j > c ? c + 2 : 0), jb = std::min(j + 2, parted && j <= c ? c - 1 : S.N - 1);  // drawn out: constant volume
        const float st = jb > ja ? length(L.pos(f, jb) - L.pos(f, ja)) / std::max(D.s[f * S.N + jb] - D.s[f * S.N + ja], 1e-4f) : 1.f;
        q.push_back({L.pos(f, j), L.vel(f, j), D.t0[k], D.r0[k], S.R[f] * (1 + .04f * noise({a * 2.3f, f * 3.7f, 1})) / sqrtf(clampf(st, .9f, 2.5f)), D.s[k], clampf(w)});
      }
      if (a1 == OPEN) for (float a = HL + .25f; a < HL + 2.8f; a += .25f) beyond(a, S.N - 1);
      if (q.size() > 1) fibre(part[f], q, around, col, D.off[f], f, a0, a1);
    };
    if (parted) { side(0, S.cut[f], OPEN, broke); side(S.cut[f] + 1, S.N - 1, broke, OPEN); }
    else side(0, S.N - 1, OPEN, OPEN);
  }, 8);
  for (int k = 0; k < 3; k++) {
    Mesh m; size_t nv = 0, nt = 0;
    for (int f = 0; f < NF; f++) if (D.kind[f] == k) { nv += part[f].pos.size(); nt += part[f].tri.size(); }
    m.pos.reserve(nv); m.nrm.reserve(nv); m.tex.reserve(nv); m.col.reserve(nv); m.w.reserve(nv); m.vel.reserve(nv); m.tri.reserve(nt);
    auto join = [](auto& a, const auto& b) { a.insert(a.end(), b.begin(), b.end()); };
    for (int f = 0; f < NF; f++) if (D.kind[f] == k) {
      const int b = int(m.pos.size()); const Mesh& o = part[f];
      join(m.pos, o.pos); join(m.nrm, o.nrm); join(m.tex, o.tex); join(m.col, o.col); join(m.w, o.w); join(m.vel, o.vel);
      for (const Tri& x : o.tri) m.tri.push_back({x.a + b, x.b + b, x.c + b});
    }
    s.add(std::move(m), mNylon[k]);
  }

  // ---- finish droplets and lint riding on the outer filaments ----
  for (int i = 0; i < 260; i++) {
    int f = int(hash1(i, 81) * NF), j = 4 + int(hash1(i, 82) * (S.N - 8)); if (f % FPP < SKIN) f += FPP - SKIN;
    f = std::min(f, NF - 1);
    V3 q = L.pos(f, j), d = normalize(L.pos(f, j + (j == S.cut[f] ? 0 : 1)) - L.pos(f, j - (j == S.cut[f] + 1 ? 0 : 1)));
    V3 u, w; onb(d, u, w); float a = kTau * hash1(i, 83), k = S.R[f], sz = mix(.0010f, .0036f, powf(hash1(i, 84), 3.f));
    s.sphere(q + (u * cosf(a) + w * sinf(a)) * (k * .97f), sz, mNylon[D.kind[f]], tint(f), .15f).vel = L.vel(f, j);
  }

  // ---- fuzz: every hair is read from the simulation ----
  {
    const int nh = int(S.hair.size()); std::vector<Mesh> hp(nh);
    parallelFor(nh, [&](int q) {
      const Hair& h = S.hair[q]; if (L.fr < h.born) return;
      const bool parted = h.cut >= 0 && L.fr >= h.cutFrame;
      const int lo = std::max(std::max(L.fr - 1, h.born), parted ? h.cutFrame : 0), hi = std::min(L.fr + 1, (h.cut >= 0 && !parted) ? std::max(h.cutFrame - 1, L.fr) : NFR - 1);
      std::vector<V3> x(h.n), v(h.n); std::vector<float> th(h.n, 1.f), sl(h.n, 0.f);
      for (int k = 0; k < h.n; k++) { v[k] = hi > lo ? (S.hairAt(hi, h.a + k) - S.hairAt(lo, h.a + k)) * (float(FPS) / (hi - lo)) : V3(0.f); x[k] = S.hairAt(L.fr, h.a + k) + v[k] * (L.a / FPS); if (k) sl[k] = sl[k - 1] + S.HL0[h.a + k - 1]; }
      for (int k = 0; k < h.n; k++) {  // it thins as it is drawn: constant volume
        float a = k + 1 < h.n && !(parted && k == h.cut) ? length(x[k + 1] - x[k]) / S.HL0[h.a + k] : 1.f, b = k && !(parted && k - 1 == h.cut) ? length(x[k] - x[k - 1]) / S.HL0[h.a + k - 1] : 1.f; th[k] = clampf(1 / sqrtf(std::max(.5f * (a + b), .8f)), .40f, 1.06f);
      }
      const float len = sl[h.n - 1], tone = .90f + .10f * hash1(q, 401); const V3 col = V3(1.f, .995f, .985f) * tone;
      std::vector<Pt> pt;
      auto draw = [&](int a, int b, End e0, End e1) {
        if (b - a < 2) return; pt.clear(); V3 t0 = normalize(x[a + 1] - x[a]), f0, g0; onb(t0, f0, g0);
        for (int k = a; k <= b; k++) {
          V3 t = normalize(x[std::min(k + 1, b)] - x[std::max(k - 1, a)]); f0 = normalize(f0 - t * dot(f0, t));
          float u = sl[k] / len, tp = h.kind == FLYAWAY ? mix(1.f, .30f, powf(u, 1.6f)) : h.kind == FIBRIL ? mix(1.f, .22f, u) : 1.f - .25f * hash1(q, 402) * sq(2 * u - 1);
          float w = 0; if (parted) w = .8f * expf(-sq(std::min(fabsf(sl[k] - sl[h.cut]), fabsf(sl[k] - sl[h.cut + 1])) / .03f)); w = std::max(w, .9f * smoothstep(.96f, .75f, th[k]));
          pt.push_back({x[k], v[k], t, f0, h.r * tp * th[k] * (1 + .10f * noise({sl[k] * 7.f, q * 1.7f, 3})), sl[k], clampf(w)});
        }
        fibre(hp[q], pt, 8, col, 2.3f * (q % 977), 5000u + q, e0, e1);
      };
      if (parted) { draw(0, h.cut, OPEN, SNAP); draw(h.cut + 1, h.n - 1, h.r1.f >= 0 ? SNAP : SNAP, h.r1.f >= 0 ? OPEN : SNAP); } else draw(0, h.n - 1, OPEN, h.r1.f >= 0 ? OPEN : SNAP);
    }, 16);
    Mesh m; for (auto& o : hp) if (!o.pos.empty()) m.append(o);
    s.add(std::move(m), mHair);
  }

  // ---- nylon dust: specks on the steel that build up as it cuts, and crumbs thrown off each parting ----
  for (int i = 0; i < 190; i++) {
    float z = mix(-1.9f, 5.2f, hash1(i, 101)), hh = .012f + .75f * sq(hash1(i, 102)), rr = mix(.0012f, .0065f, powf(hash1(i, 103), 4.f)), born = i % 3 == 0 ? 0.f : mix(2.4f, 7.1f, hash1(i, 104));
    if (t < born) continue;
    float x = (hh < BH ? BT * hh / BH : BT) + rr * .55f;
    s.sphere(bx.point({x * (hash1(i, 105) < .7f ? 1.f : -1.f), hh, z}), rr * smoothstep(born, born + .05f, t + (born == 0 ? 1.f : 0.f)), mLint).vel = bvel;
  }
  for (int f = 0; f < NF; f++) {  // now and then a parting throws a crumb; it is gone within half a second
    float dt = t - float(S.cutFrame[f]) / FPS; if (dt < 0 || dt > .55f || hash1(f, 110) > .10f) continue;
    V3 q = S.at(std::min(S.cutFrame[f], NFR - 1), f, std::max(S.cut[f], 0));
    V3 h = hash3(f * 4u, 111) * 2.f - 1.f; V3 v0 = V3(h.x * 2.6f, 1.1f + 1.7f * h.y, 1.3f + 2.1f * h.z) * (.6f + 1.4f * hash1(f * 4u, 112));
    float K = 3.2f, ex = expf(-K * dt); V3 dr = V3(.05f, -1.6f, .04f);
    s.sphere(q + v0 * ((1 - ex) / K) + dr * dt, mix(.0009f, .0026f, sq(hash1(f * 4u, 113))) * smoothstep(.55f, .35f, dt), mLint).vel = v0 * ex + dr;
  }

  // ---- light ----
  const V3 f0 = s.cam.target;
  s.env.top = V3(.055f, .040f, .040f); s.env.horizon = V3(.040f, .013f, .014f); s.env.bottom = V3(.018f, .0045f, .0055f);
  s.env.bgCenter = V3(.060f, .0050f, .0075f); s.env.bgEdge = V3(.012f, .0010f, .0018f);
  s.softbox({19, 30, 30}, {0, 0, 0}, 15, 11, V3(1.f, .985f, .96f) * mix(21.f, 15.f, mac), .4f);    // key, high right
  s.softbox({-17, 19, -24}, {0, 0, 0}, 6, 24, V3(1.f, .985f, .96f) * mix(21.f, 30.f, mac), .35f);   // rim, behind left
  s.softbox({-22, 17, 30}, {0, 0, 0}, 20, 16, V3(1.f, .975f, .95f) * mix(4.6f, 2.8f, mac), .6f);    // second key: opens the side the blade shades
  s.softbox({-14, -24, 22}, {0, 0, 0}, 26, 18, V3(1.f, .62f, .56f) * mix(.75f, .22f, mac), .8f);   // warm bounce from below
  if (mac > 0) {
    // small hard lamps, each on the mirror cone of the strands: a filament flashes when its axis is square to the
    // half-way direction. Two for what lies level, two for the splayed right side (they shine along the steel, not through it).
    s.softbox({-14, 32, 28}, {0, 0, 0}, 5.f, 5.f, V3(1.f, .99f, .97f) * (190.f * mac), 0.f);
    s.softbox({-19, 28, -42}, {0, 0, 0}, 3.4f, 3.4f, V3(1.f, .995f, .985f) * (700.f * mac), 0.f);
    s.softbox({2.5f, 34, 20}, {.4f, 0, 0}, 4.f, 4.f, V3(1.f, .99f, .97f) * (210.f * mac), 0.f);
    s.softbox({3, -28, -36}, {.4f, 0, 0}, 3.6f, 3.6f, V3(1.f, .985f, .97f) * (420.f * mac), 0.f);
  }
  if (mac > 0) { V3 c = normalize(s.cam.pos - f0); s.softbox(f0 + c * 44.f + V3(5.f, 13.f, 0), f0, 34, 20, V3(1.f, .985f, .97f) * (1.1f * mac), 1.f); }  // broad front card: the cut faces and the shaded side turn pearly
  // what the steel sees: a long graded card behind right, and a slim strip that crosses the bevel in the opening second
  s.softbox(f0 + V3(30.f, 9.f, -46.f), f0, 20, 40, V3(.97f, .99f, 1.f) * mix(3.0f, 1.8f, mac), 1.f);
  float sw = mix(-11.f, 0.f, smootherstep(.05f, 1.35f, t)) + 2.6f * smoothstep(2.2f, 8.f, t);  // then keeps creeping, so the steel is never still
  s.softbox(f0 + V3(21.f + sw, -13.f, -27.f), f0, 5.5f, 22, V3(1.f, .97f, .94f) * 5.6f, .7f);
  // wine-red studio wall far behind, painted with light, and a few practicals that melt into discs
  constexpr float WX = -80, WY = -12, WU = 125, WV = 64;
  static const auto wall = [] {
    constexpr int TW = 640, TH = 320;
    auto T = std::make_shared<Texture>(); T->w = TW; T->h = TH; T->channels = 3; T->repeat = false; T->data.resize(TW * TH * 3);
    for (int y = 0; y < TH; y++) for (int x = 0; x < TW; x++) {
      float u = (x + .5f) / TW, v = (y + .5f) / TH, X = WX + WU * (2 * u - 1), Y = WY + WV * (1 - 2 * v);
      auto pool = [&](float a, float b, float wx, float wy) { return expf(-sq((X - a) / wx) - sq((Y - b) / wy)); };
      float g = .06f + .95f * pool(-69, -5, 20, 20) + .70f * pool(-20, 10, 18, 22) + .22f * pool(-108, 13, 20, 34) + .45f * pool(-112, -24, 34, 24) + .16f * (fbm({X * .104f, Y * .107f, 2}, 4) - .35f);
      float h = pool(-62, -8.4f, 16.4f, 16.8f) + .5f * pool(-18, 8.4f, 13, 16.8f) + .20f * pool(-114, -22, 17, 12);  // the hot heart of each pool leans to rose
      V3 c = V3(.175f, .0085f, .0150f) * std::max(g, 0.f) + V3(.155f, .020f, .024f) * (h * .9f);
      float edge = smoothstep(0.f, .10f, u) * smoothstep(1.f, .90f, u) * smoothstep(0.f, .12f, v) * smoothstep(1.f, .88f, v);
      for (int k = 0; k < 3; k++) T->data[(y * TW + x) * 3 + k] = std::max(0.f, c[k] * edge * .40f);
    }
    return std::shared_ptr<const Texture>(T);
  }();
  { Light w; w.type = Light::Quad; w.pos = {WX, WY, -104}; w.u = {WU, 0, 0}; w.v = {0, WV, 0}; w.radiance = V3(1.f); w.tex = s.texture(wall); w.soft = 0; w.visible = true; s.light(w); }
  if (mac > 0) { Light d; d.type = Light::Disk; d.pos = {-43, -7, -101}; d.u = {34, 0, 0}; d.v = {0, 26, 0}; d.radiance = V3(.21f, .0125f, .0200f) * (.55f * mac); d.soft = 1; d.visible = true; s.light(d); }  // opens the wall behind the gap
  for (int i = 0; i < 9; i++) {
    Light d; d.type = Light::Disk; V3 h = hash3(i, 201);
    d.pos = V3(-84.f + 9.6f * i + 5.f * h.x, mix(-13.f, 9.f, h.y), mix(-98.f, -76.f, h.z)); float a = mix(.22f, .60f, hash1(i, 202)); d.u = {a, 0, 0}; d.v = {0, a, 0};
    d.radiance = mix(V3(1.f, .13f, .13f), V3(1.f, .36f, .27f), hash1(i, 203)) * mix(.7f, 2.4f, sq(hash1(i, 204))); d.soft = .4f; d.visible = true; s.light(d);
  }
  s.post.exposure = mix(.15f, .32f, mac); s.post.contrast = 1.06f; s.post.saturation = 1.04f; s.post.bloom = .045f; s.post.bloomSize = .018f; s.post.vignette = .22f;
}
#endif
