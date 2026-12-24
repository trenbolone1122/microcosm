// Shot 05 - a powder-filled latex balloon is pierced by a needle. Units mm; simulation time in ms.
//  latex : pre-stretched neo-Hookean membrane on a packed powder core, explicit dynamics, cracks open on a schedule
//  powder: dust-laden air. Particles carry the powder mass, a variable-density pressure solve couples them to the air
// Everything is deterministic. The simulation state only steps forward, so ascending t is by far the cheapest order.
// Env: POWDER_QUALITY overrides Scene::quality. POWDER_CACHE=<dir> keeps restart checkpoints for jumping around in t.
//      POWDER_CPU=1 forces the CPU dust, POWDER_GRID=<mm> overrides the air grid spacing (testing), POWDER_THREADS=<n>.
#include "scene_api.h"
#include "powder_sim.h"
#include "labplate.h"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
namespace powder {
// provided by powder_sim.cu when that object is linked in; otherwise the same solver runs on CPU threads
__attribute__((weak)) bool gpuDustReady();
__attribute__((weak)) LatexSolver* makeGpuLatex(const LatexModel& m);
__attribute__((weak)) DustSolver* makeGpuDust(const std::vector<Grain>& g, const DustGrid& grid, const std::vector<V3>& noise);
static bool onGpu() { static const bool g = gpuDustReady && makeGpuDust && !std::getenv("POWDER_CPU") && gpuDustReady(); return g; }

// ================================================================ timing
constexpr float kContact = 1.70f, kPop = 3.42f;  // screen seconds
static float ratePerSecond(float t) {            // real ms per screen second
  static const float K[][2] = {{3.42f, .6f}, {3.8f, 1.2f}, {4.3f, 2.5f}, {4.8f, 4.5f}, {5.3f, 8.4f}, {6.f, 13.5f}, {6.8f, 16.8f}, {8.1f, 18.f}};
  const int n = sizeof(K) / sizeof(K[0]);
  if (t <= K[0][0]) return K[0][1];
  for (int i = 0; i + 1 < n; i++)
    if (t < K[i + 1][0]) return std::exp(mix(std::log(K[i][1]), std::log(K[i + 1][1]), smoothstep(K[i][0], K[i + 1][0], t)));
  return K[n - 1][1];
}
static float realMs(float t) {
  static const std::vector<float> tab = [] {
    std::vector<float> v{0};
    for (int i = 0; i < 5200; i++) v.push_back(v.back() + ratePerSecond(kPop + (i + .5f) / 1000.f) / 1000.f);
    return v;
  }();
  float x = (t - kPop) * 1000.f;
  if (x <= 0) return 0;
  int i = std::min(int(x), int(tab.size()) - 2);
  return mix(tab[i], tab[i + 1], std::min(1.f, x - i));
}

static int gQuality = -1;  // fixed by the first build (Scene::quality or POWDER_QUALITY); a change restarts the simulation
static int quality() { return gQuality < 0 ? 2 : gQuality; }
static int cores() {  // containers report the host's core count, so stay at 8 unless told otherwise
  static int n = [] { const char* e = std::getenv("POWDER_THREADS"); return e ? std::max(1, std::atoi(e)) : std::clamp(int(std::thread::hardware_concurrency()), 1, 8); }(); return n;
}

struct Pool {  // persistent workers; one parallel loop at a time, called from one thread
  std::vector<std::jthread> th; std::atomic<int> gen{0}, next{0}, busy{0}; std::atomic<bool> quit{false}; int n = 0, grain = 1; const std::function<void(int)>* fn = nullptr;
  void work() { for (int i; (i = next.fetch_add(grain)) < n;) for (int j = i, e = std::min(n, i + grain); j < e; j++) (*fn)(j); }
  Pool() { for (int k = 1; k < cores(); k++) th.emplace_back([this] { int seen = 0; for (;;) { gen.wait(seen); if (quit) return; seen = gen.load(); work(); if (busy.fetch_sub(1) == 1) busy.notify_all(); } }); }
  ~Pool() { quit = true; gen++; gen.notify_all(); }
  void run(int n_, int g, const std::function<void(int)>& f) {
    if (n_ <= 0) return; if (th.empty() || n_ <= g) { for (int i = 0; i < n_; i++) f(i); return; }
    n = n_; grain = g; fn = &f; next = 0; busy = int(th.size()); gen++; gen.notify_all(); work(); for (int b; (b = busy.load()) > 0;) busy.wait(b);
  }
};
static void pfor(int n, const std::function<void(int)>& f, int grain = 64) { static Pool p; p.run(n, std::max(1, grain), f); }
template <class F> static void chunks(int n, int grain, F f) {
  pfor((n + grain - 1) / grain, [&](int c) { f(c * grain, std::min(n, (c + 1) * grain)); }, 1);
}

// (nested loops are not used: Pool::run is not re-entrant)

struct Host {  // CPU back end of the solver
  std::vector<void*> mem;
  static const char* label() { return "CPU"; }
  template <class T> T* alloc(size_t n) { void* p = std::calloc(std::max<size_t>(n, 1), sizeof(T)); if (!p) { std::fprintf(stderr, "powder: out of memory\n"); std::exit(2); } mem.push_back(p); return (T*)p; }
  void release() { for (void* p : mem) std::free(p); mem.clear(); }
  template <class T> void toDev(T* d, const T* s, size_t n) { std::memcpy((void*)d, (const void*)s, n * sizeof(T)); }
  template <class T> void toHost(T* d, const T* s, size_t n) { std::memcpy((void*)d, (const void*)s, n * sizeof(T)); }
  template <class F> void run(size_t n, F f) { const size_t g = std::clamp<size_t>(n / 256, 16, 16384); pfor(int((n + g - 1) / g), [&](int c) { for (size_t i = c * g, e = std::min(n, i + g); i < e; i++) f(i); }, 1); }
  static void add(float* p, float v) { std::atomic_ref<float>(*p).fetch_add(v, std::memory_order_relaxed); }
};

// ================================================================ balloon shape
// A latex balloon hung by its neck, solved as an inflated membrane: a dipped bladder (radius 10.8 mm, straight body 46 mm tapering to 78 %, short 4 mm shoulder, 1.9 mm neck),
// neo-Hookean with a small Mooney term, blown up to 265 ml and pulled down by the weight of its filling. Height 111.3 mm to the knot, width 70.5 mm.
// Control points of the solved outline: radius, height, stretch along the meridian, stretch around the hoop.
constexpr int kSpan = 48; constexpr float kR = 35.26f, kMidY = -8.35f, kPi2 = kPi * .5f, kLatW = 76.f, kLatH = 114.f;  // widest radius and its height; size of the lattice the powder is packed on
constexpr float kProf[kSpan + 3][4] = {
  {-2.924f, -54.200f, 1.723f, 1.725f}, {0.000f, -54.352f, 1.719f, 1.719f}, {2.924f, -54.200f, 1.723f, 1.725f}, {5.819f, -53.764f, 1.735f, 1.742f},
  {8.658f, -53.050f, 1.755f, 1.770f}, {11.415f, -52.065f, 1.782f, 1.810f}, {14.066f, -50.823f, 1.817f, 1.862f}, {16.591f, -49.341f, 1.860f, 1.927f},
  {18.972f, -47.639f, 1.910f, 2.005f}, {21.195f, -45.735f, 1.966f, 2.099f}, {23.252f, -43.653f, 2.029f, 2.207f}, {25.135f, -41.413f, 2.096f, 2.334f},
  {26.843f, -39.037f, 2.167f, 2.482f}, {28.379f, -36.547f, 2.232f, 2.630f}, {29.747f, -33.961f, 2.287f, 2.761f}, {30.952f, -31.295f, 2.334f, 2.880f},
  {31.999f, -28.563f, 2.375f, 2.987f}, {32.892f, -25.778f, 2.409f, 3.083f}, {33.637f, -22.949f, 2.436f, 3.168f}, {34.237f, -20.086f, 2.458f, 3.241f},
  {34.698f, -17.198f, 2.475f, 3.304f}, {35.024f, -14.291f, 2.487f, 3.356f}, {35.218f, -11.372f, 2.494f, 3.397f}, {35.284f, -8.448f, 2.497f, 3.428f},
  {35.226f, -5.524f, 2.495f, 3.449f}, {35.046f, -2.605f, 2.490f, 3.458f}, {34.748f, 0.305f, 2.479f, 3.458f}, {34.334f, 3.200f, 2.465f, 3.446f},
  {33.807f, 6.077f, 2.446f, 3.424f}, {33.169f, 8.931f, 2.422f, 3.391f}, {32.422f, 11.758f, 2.394f, 3.347f}, {31.567f, 14.555f, 2.360f, 3.291f},
  {30.607f, 17.318f, 2.320f, 3.223f}, {29.544f, 20.042f, 2.274f, 3.143f}, {28.378f, 22.725f, 2.220f, 3.051f}, {27.111f, 25.361f, 2.158f, 2.947f},
  {25.746f, 27.947f, 2.087f, 2.829f}, {24.284f, 30.480f, 2.006f, 2.697f}, {22.729f, 32.957f, 1.914f, 2.552f}, {21.083f, 35.375f, 1.809f, 2.394f},
  {19.354f, 37.733f, 1.691f, 2.221f}, {17.548f, 40.033f, 1.563f, 2.034f}, {15.674f, 42.279f, 1.432f, 1.834f}, {13.749f, 44.479f, 1.312f, 1.630f},
  {11.776f, 46.637f, 1.233f, 1.380f}, {9.692f, 48.704f, 1.224f, 1.158f}, {7.457f, 50.558f, 1.247f, 1.167f}, {5.025f, 52.184f, 1.272f, 1.264f},
  {2.594f, 54.124f, 1.230f, 1.364f}, {2.185f, 56.895f, 1.186f, 1.328f}, {4.867f, 60.297f, 1.223f, 1.333f}};
struct Shape {
  std::vector<V2> p; std::vector<float> arc, l1, l2; float L = 0;
  static constexpr float cell = .5f, rMax = 64, yMin = -62, yMax = 80;
  int gr, gy; std::vector<float> sd;
  Shape() {
    for (int i = 0; i <= 1600; i++) {  // uniform cubic B-spline, so the curvature is continuous everywhere
      const float u = i / 1600.f * kSpan; const int k = std::min(int(u), kSpan - 1); const float t = u - k, w[4] = {(1 - t) * (1 - t) * (1 - t) / 6, (3 * t * t * t - 6 * t * t + 4) / 6, (-3 * t * t * t + 3 * t * t + 3 * t + 1) / 6, t * t * t / 6}; float v[4] = {0, 0, 0, 0};
      for (int a = 0; a < 4; a++) for (int c = 0; c < 4; c++) v[c] += w[a] * kProf[k + a][c]; p.push_back({i ? std::max(0.f, v[0]) : 0.f, v[1]}); l1.push_back(v[2]); l2.push_back(v[3]);
    }
    arc.resize(p.size());
    for (size_t i = 1; i < p.size(); i++) arc[i] = arc[i - 1] + std::hypot(p[i].x - p[i - 1].x, p[i].y - p[i - 1].y);
    L = arc.back();
    gr = int(rMax / cell) + 1; gy = int((yMax - yMin) / cell) + 1; sd.resize(gr * gy);
    pfor(gy, [&](int j) {
      for (int i = 0; i < gr; i++) {
        float r = i * cell, y = yMin + j * cell, best = 1e9f; bool in = false;
        for (size_t k = 0; k + 6 < p.size(); k += 6) {
          V2 a = p[k], b = p[k + 6]; float dx = b.x - a.x, dy = b.y - a.y, t = clampf(((r - a.x) * dx + (y - a.y) * dy) / (dx * dx + dy * dy));
          best = std::min(best, std::hypot(r - a.x - dx * t, y - a.y - dy * t));
          if ((a.y > y) != (b.y > y) && r < a.x + (y - a.y) / dy * dx) in = true;
        }
        sd[j * gr + i] = in ? -best : best;
      }
    }, 4);
  }
  V2 at(float s) const {
    s = clampf(s, 0, L); size_t i = std::upper_bound(arc.begin(), arc.end(), s) - arc.begin(); i = std::min(std::max<size_t>(i, 1), arc.size() - 1);
    float t = (s - arc[i - 1]) / std::max(1e-9f, arc[i] - arc[i - 1]); return {mix(p[i - 1].x, p[i].x, t), mix(p[i - 1].y, p[i].y, t)};
  }
  V2 stretch(float s) const {  // of the inflated rubber along the meridian and around the hoop
    s = clampf(s, 0, L); size_t i = std::upper_bound(arc.begin(), arc.end(), s) - arc.begin(); i = std::min(std::max<size_t>(i, 1), arc.size() - 1); const float t = (s - arc[i - 1]) / std::max(1e-9f, arc[i] - arc[i - 1]); return {mix(l1[i - 1], l1[i], t), mix(l2[i - 1], l2[i], t)};
  }
  float dist(V3 q, V3* n = nullptr) const { return ShapeTab{sd.data(), gr, gy}.dist(q, n); }
};
static const Shape& shape() { static const Shape s; return s; }
constexpr float kPhiP = .80f;  // azimuth of the puncture from +Z towards +X
static float sP() { static float v = [] { const Shape& S = shape(); size_t w = 0; for (size_t i = 0; i < S.p.size(); i++) if (S.p[i].x > S.p[w].x) w = i; return S.arc[w] + 3.f; }(); return v; }  // just above the widest point

static float pleat(float phi) { return .5f * std::sin(9 * phi + .4f) + .34f * std::sin(14 * phi + 2.1f) + .26f * std::sin(23 * phi + 4.f); }
static V3 skin(float phi, float s) {  // unpierced outer surface
  V2 q = shape().at(s); float a = smoothstep(15.f, 4.f, q.x) * std::min(.55f, q.x * .12f) * (s > sP() ? 1.f : 0.f);
  float r = q.x + a * pleat(phi) + .10f * std::sin(2 * phi + 1.f) * smoothstep(0, 20, q.x);
  return {r * std::sin(phi), q.y, r * std::cos(phi)};
}
static V3 puncture() { static V3 p = skin(kPhiP, sP()); return p; }
static V3 punctureN() { static V3 n = [] { V3 q; shape().dist(puncture(), &q); return q; }(); return n; }
static V3 needleDir() { static V3 d = normalize(V3(-.86f, -.17f, -.42f)); return d; }  // direction of travel

// ================================================================ needle motion and dent
static float dentDepth(float t) { return t < kContact ? 0.f : 4.3f * clampf((t - kContact) / (kPop - kContact)); }
// The skin is pushed in further, and over a much wider area, than the solver's starting shape. This part is drawing only: one smooth
// displacement field applied alike to rubber and powder, so neither the tear nor the dust solution changes.
constexpr float kTent = 7.6f, kTentR = 13.5f;  // mm: extra depth, reach
static float tentShape(V3 x) { const V3 e = x - puncture(), nd = needleDir(); const float a = dot(e, nd); if (a > 34) return 0.f; return std::exp(-std::pow(length(e - nd * a) / kTentR, 1.6f)) * smoothstep(34.f, 14.f, a); }
static float tentSkin(float t, float tau) { return t <= kPop ? kTent * clampf((t - kContact) / (kPop - kContact)) : kTent * (1 - smoothstep(0.f, .40f, tau)); }   // springs back as soon as it is cut
static float tentPowder(float t, float tau) { return t <= kPop ? tentSkin(t, 0) : kTent * (1 - smoothstep(.1f, 3.2f, tau)); }                                        // the crater in the powder stays until the powder itself moves
static V3 needleTip(float t) {
  V3 c = puncture(); float in;
  if (t < kContact) { const float d = kContact - t; in = -(6.9f * d + 27.f * std::pow(d, 1.7f)); } else in = dentDepth(std::min(t, kPop)) + tentSkin(std::min(t, kPop), 0);  // glides in from 78 mm out, then keeps pushing at a steady rate
  if (t > kPop) in += .9f * (1 - std::exp(-(t - kPop) * .9f)) - 38.f * smootherstep(4.6f, 6.9f, t);
  return c + needleDir() * in;
}

// ================================================================ latex
constexpr float kSheet = .27f, kRho = .95f, kMu = 480.f, kGc = 1500.f;  // unstretched thickness mm, mg/mm^3, shear modulus (mg/(mm ms^2) = kPa)
struct Latex {
  struct Panel { int base, nc, nr, row0, src; };            // nc columns, nr rows, first global row, source panel
  struct Weld { int a, b, id; float t = 1e9f; };             // t: opening time, filled in as the solver tears it
  std::vector<Panel> panels; std::vector<Weld> welds;
  std::vector<V3> x; std::unique_ptr<LatexSolver> sol; std::vector<float> m, rest, curl, kbu, kbv; std::vector<float> edgeOpen;
  std::vector<CrackNode> nodes; std::vector<CrackPath> paths; std::vector<CrackTip> tips; std::vector<float> openT; int NR_ = 0; bool told = false;
  std::vector<float> rowS, vS, vPhi;                        // per row arc, per vertex rest coordinates
  struct T { int a, b, c; float i00, i01, i10, i11, A; };
  std::vector<T> tris; std::vector<int> triStart;           // per (panel,row) strip
  std::vector<std::array<int, 2>> strips;
  std::vector<std::vector<V3>> snaps; int nSnap = 0;        // one per 1/60 s after the pop
  static float snapT(int k) { return realMs(kPop + k / 60.f); }

  // cracks: 0 passes through the puncture, the rest radiate from the south pole
  struct Crack { float phi, end, tough, wig; };             // tough: local tearing energy against the mean, the skin is never even
  std::vector<Crack> cr{{kPhiP, .94f, 1.f, .05f}, {kPhiP + .92f, .84f, 1.25f, .11f}, {kPhiP + 1.95f, .90f, 1.7f, .10f}, {kPhiP + 3.02f, .80f, .9f, .12f},
                        {kPhiP + 4.02f, .91f, 1.4f, .11f}, {kPhiP + 5.22f, .86f, 1.1f, .10f}};
  float crackPhi(int k, float s) const {
    float d = (s - sP()) / 60.f, add = k >= (int)cr.size() ? kTau : 0; k %= cr.size(); const Crack& c = cr[k];
    float w = c.wig * (std::sin(d * 5.1f + k * 2.3f) - std::sin(k * 2.3f)) + .35f * c.wig * std::sin(d * 13.f + 1.7f * k) * std::min(1.f, std::fabs(d) * 6);
    if (k == 0) w += .012f * std::sin(d * 60.f) * smoothstep(0.01f, .1f, std::fabs(d));
    return c.phi + add + w;
  }
  float openTime(int k, float s) const {  // when the solver tore line k at arc s
    k %= cr.size(); int i = std::clamp(int(std::upper_bound(rowS.begin(), rowS.end(), s) - rowS.begin()), 1, NR_ - 1); float a = openT[k * NR_ + i - 1], b = openT[k * NR_ + i];
    return std::max(a, b) > 1e8f ? 1e9f : mix(a, b, clampf((s - rowS[i - 1]) / std::max(1e-6f, rowS[i] - rowS[i - 1])));
  }
  static float stretch(float s) { const V2 l = shape().stretch(s); return std::sqrt(l.x * l.y); }  // mean pre-stretch, from the inflation solve
  static std::vector<float> graded(float len, float h0, float g, float hmax, bool fromStart, bool fromEnd) {
    std::vector<float> c{0}; auto hAt = [&](float q) { float d = 1e9f; if (fromStart) d = std::min(d, q); if (fromEnd) d = std::min(d, len - q); return std::min(hmax, h0 + g * std::max(0.f, d)); };
    float q = 0; while (q < len) { q += hAt(q); c.push_back(q); }
    for (float& a : c) a /= c.back(); return c;
  }
  Latex() {
    const Shape& sh = shape(); puncture(); punctureN(); needleDir(); sP(); realMs(kPop); const int q = quality(); const float h0 = q > 1 ? .10f : (q ? .14f : .22f), g = q > 1 ? .034f : .05f, hm = q > 1 ? .62f : (q ? .8f : 1.1f);
    { auto lo = graded(sP() - .2f, h0, g, hm, false, true), hi = graded(sh.L - sP(), h0, g, hm, true, false);
      for (float a : lo) rowS.push_back(.2f + a * (sP() - .2f)); for (size_t i = 1; i < hi.size(); i++) rowS.push_back(sP() + hi[i] * (sh.L - sP())); }
    const int NR = rowS.size(), K = cr.size(); std::vector<std::vector<float>> cols(K);
    for (int k = 0; k < K; k++) { float w = (crackPhi(k + 1, sP()) - crackPhi(k, sP())) * kR; cols[k] = graded(w, h0, g, hm, k == 0, k == K - 1); }
    // two ribbons tear across and fly free
    auto splitRow = [&](float s) { return int(std::lower_bound(rowS.begin(), rowS.end(), s) - rowS.begin()); };
    std::vector<int> split(K, -1); split[5] = splitRow(sh.L * .66f); split[2] = splitRow(sh.L * .58f);
    std::vector<std::vector<int>> parts(K);
    for (int k = 0; k < K; k++) {
      std::vector<std::array<int, 2>> rr; if (split[k] < 0) rr.push_back({0, NR - 1}); else { rr.push_back({0, split[k]}); rr.push_back({split[k], NR - 1}); }
      for (auto r : rr) {
        Panel p{(int)x.size(), (int)cols[k].size(), r[1] - r[0] + 1, r[0], k}; parts[k].push_back(panels.size()); panels.push_back(p);
        for (int i = 0; i < p.nr; i++) for (int j = 0; j < p.nc; j++) {
          float s = rowS[r[0] + i], ph = mix(crackPhi(k, s), crackPhi(k + 1, s), cols[k][j]);
          vS.push_back(s); vPhi.push_back(ph); x.push_back(skin(ph, s));
        }
      }
    }
    // welds between neighbouring panels, and across torn rows
    for (int k = 0; k < K; k++) for (int i = 0; i < NR; i++) {
      std::vector<int> c; int l = (k + K - 1) % K;
      for (int id : parts[l]) { auto& p = panels[id]; if (i >= p.row0 && i < p.row0 + p.nr) c.push_back(p.base + (i - p.row0) * p.nc + p.nc - 1); }
      for (int id : parts[k]) { auto& p = panels[id]; if (i >= p.row0 && i < p.row0 + p.nr) c.push_back(p.base + (i - p.row0) * p.nc); }
      size_t nl = c.size() - std::count_if(parts[k].begin(), parts[k].end(), [&](int id) { auto& p = panels[id]; return i >= p.row0 && i < p.row0 + p.nr; });
      welds.push_back({c[0], c[nl], k * NR + i});
    }
    for (int k = 0; k < K; k++) if (parts[k].size() == 2) {
      auto &p = panels[parts[k][0]], &r = panels[parts[k][1]];
      for (int j = 0; j < p.nc; j++) welds.push_back({p.base + (p.nr - 1) * p.nc + j, r.base + j, (K + k) * NR + j});
    }
    NR_ = NR; openT.assign(size_t(2 * K) * NR + 1, 1e9f);
    const int N = x.size(); m.assign(N, 0); rest.assign(N, 0); curl.assign(N, 0); kbu.assign(N, 0); kbv.assign(N, 0); edgeOpen.assign(N, 1e9f);
    // elements
    std::vector<float> stiff(N, 0); std::vector<int> panelTri;
    for (auto& p : panels) for (int i = 0; i + 1 < p.nr; i++) {
      if (!i) panelTri.push_back(tris.size()); strips.push_back({(int)(&p - panels.data()), i}); triStart.push_back(tris.size());
      for (int j = 0; j + 1 < p.nc; j++) {
        int a = p.base + i * p.nc + j, b = a + 1, c = a + p.nc, d = c + 1; int q2[2][3] = {{a, b, d}, {a, d, c}}; if ((i + j) & 1) { int z[2][3] = {{a, b, c}, {b, d, c}}; std::copy(&z[0][0], &z[0][0] + 6, &q2[0][0]); }
        for (auto& t : q2) {
          V3 e1 = x[t[1]] - x[t[0]], e2 = x[t[2]] - x[t[0]], n = normalize(cross(e1, e2)); float s = (vS[t[0]] + vS[t[1]] + vS[t[2]]) / 3, ph = (vPhi[t[0]] + vPhi[t[1]] + vPhi[t[2]]) / 3; const V2 lam = sh.stretch(s);
          V3 me = skin(ph, s + .05f) - skin(ph, s - .05f); me = normalize(me - n * dot(me, n)); const V3 ho = cross(me, n);  // unload along the meridian and the hoop separately
          const V2 r1{dot(e1, ho) / lam.y, dot(e1, me) / lam.x}, r2{dot(e2, ho) / lam.y, dot(e2, me) / lam.x}; const float a00 = std::hypot(r1.x, r1.y), a01 = (r1.x * r2.x + r1.y * r2.y) / a00, a11 = std::fabs(r1.x * r2.y - r1.y * r2.x) / a00, det = std::max(1e-9f, a00 * a11), A = .5f * det;
          T T_{t[0], t[1], t[2], 1 / a00, -a01 / det, 0, 1 / a11, A * kSheet}; tris.push_back(T_);
          float k = kMu * A * kSheet * (sq(T_.i00) + sq(T_.i01) + sq(T_.i11)) * 3.f;
          for (int z : t) { rest[z] += A / 3; stiff[z] += k; }
        }
      }
    }
    triStart.push_back(tris.size()); tearLines(parts, split, panelTri);
    const float dt = kDt0;
    for (int i = 0; i < N; i++) m[i] = std::max(rest[i] * kSheet * kRho, stiff[i] * dt * dt * 1.1f);
    // merge masses of welded copies stay separate: velocities are averaged by mass while welded
    for (auto& p : panels) for (int i = 0; i < p.nr; i++) for (int j = 0; j < p.nc; j++) {
      int a = p.base + i * p.nc + j; const V2 lam = sh.stretch(vS[a]);
      float du = length(x[a] - x[j ? a - 1 : a + 1]) / lam.y, dv = length(x[a] - x[i ? a - p.nc : a + p.nc]) / lam.x;
      const float D = kMu * 3 * kSheet * kSheet * kSheet / 9.f, lim = .05f * m[a] / (dt * dt);
      kbu[a] = std::min(D * dv / (du * du * du), lim); kbv[a] = std::min(D * du / (dv * dv * dv), lim);
      float el = length(x[a] - x[p.base + i * p.nc]) / lam.y, er = length(x[a] - x[p.base + i * p.nc + p.nc - 1]) / lam.y;
      float e = std::min(el, er); curl[a] = du * du * (.95f + .5f * noise(V3(vS[a] * .16f, p.src * 3.f, 0))) * smoothstep(2.4f, .5f, e);
    }
    pfor(N, [&](int i) { x[i] = dented(i, kPop); }, 2048); start();
  }
  // the lines the skin can tear along: from the puncture up and down, from the south pole up the other sides, and across two ribbons
  void tearLines(const std::vector<std::vector<int>>& parts, const std::vector<int>& split, const std::vector<int>& panelTri) {
    const int K = cr.size(), NR = NR_; const float L = shape().L; const int rp = std::lower_bound(rowS.begin(), rowS.end(), sP() - 1e-3f) - rowS.begin();
    auto quad = [&](int k, int row, bool right) { k = (k + K) % K; int id = parts[k].back(); for (int q : parts[k]) if (row < panels[q].row0 + panels[q].nr - 1) { id = q; break; } auto& p = panels[id]; int i = std::clamp(row - p.row0, 0, p.nr - 2), j = right ? p.nc - 2 : 0; return panelTri[id] + 2 * (i * (p.nc - 1) + j); };
    auto up = [&](int k, int from, int to, int need, float tough, float a0) {
      CrackPath P{(int)nodes.size(), 0, need, -1, tough, a0}; const int dir = to > from ? 1 : -1; std::vector<int> rows; for (int i = from; i != to + dir; i += dir) rows.push_back(i);
      for (size_t q = 0; q < rows.size(); q++) { const int i = rows[q], prev = std::clamp(i - dir, 0, NR - 1); size_t f = q; while (f + 1 < rows.size() && std::fabs(rowS[rows[f]] - rowS[i]) < 2.f) f++;  // energy is read 2 mm ahead of the tip, outside its own stress peak
        CrackNode n{}; n.id = k * NR + i; n.ds = q ? std::fabs(rowS[i] - rowS[prev]) : .02f; n.cap = .5f * kTau / K * shape().at(rowS[i]).x / shape().stretch(rowS[i]).y + .3f; int a = quad(k, rows[f], false), b = quad(k - 1, rows[f], true); n.tri[0] = a; n.tri[1] = a + 1; n.tri[2] = b; n.tri[3] = b + 1; nodes.push_back(n); }
      P.n = (int)nodes.size() - P.first; paths.push_back(P); };
    auto last = [&](int k) { int i = NR - 1; while (i > 0 && rowS[i] > cr[k].end * L) i--; return i; };
    up(0, rp, last(0), -1, cr[0].tough, .35f); up(0, rp - 1, 0, rp, cr[0].tough, .35f);
    const float start[6] = {0, .9f, .5f, 6.f, .7f, 1.2f}; for (int k = 1; k < K; k++) up(k, 0, last(k), 0, cr[k].tough, start[k]);  // the crack that reaches the pole runs on across it; the others branch off it from small flaws
    for (int k = 0; k < K; k++) if (parts[k].size() == 2) {
      auto &p = panels[parts[k][0]]; const int row = split[k]; CrackPath P{(int)nodes.size(), p.nc, k * NR + row, ((k + 1) % K) * NR + row, .5f, .5f}; float w = 0; std::vector<float> at(p.nc, 0.f);
      for (int j = 1; j < p.nc; j++) { w += length(x[p.base + (p.nr - 1) * p.nc + j] - x[p.base + (p.nr - 1) * p.nc + j - 1]); at[j] = w; }
      for (int j = 0; j < p.nc; j++) { int f = j; while (f + 1 < p.nc - 1 && at[f] - at[j] < 2.f) f++; f = std::min(f, p.nc - 2); CrackNode n{}; n.id = (K + k) * NR + j; n.ds = j ? at[j] - at[j - 1] : .02f; n.cap = 6.f; int a = panelTri[parts[k][0]] + 2 * ((p.nr - 2) * (p.nc - 1) + f), b = panelTri[parts[k][1]] + 2 * f; n.tri[0] = a; n.tri[1] = a + 1; n.tri[2] = b; n.tri[3] = b + 1; nodes.push_back(n); }
      paths.push_back(P); }
  }
  static constexpr float kDt0 = 1.0e-3f;
  V3 dented(int i, float t, bool pucker = true) const {
    float d = dentDepth(t); V3 q = skin(vPhi[i], vS[i]);
    if (d <= 0) return q;
    V3 e = q - puncture(), nd = needleDir(); float r = length(e - nd * dot(e, nd)); if (dot(q, punctureN()) < 0) return q;
    float rr = std::max(r, length(e) * .8f); V3 o = q + nd * (d * dentShape(rr));
    if (pucker && rr < 9) {  // hoop slack puckers the skin radially around the tip, plus faint concentric ripples
      V3 a = normalize(cross(nd, V3(0, 1, 0))), b = cross(nd, a); float an = std::atan2(dot(e, b), dot(e, a)), k = d / 4.3f; k *= k;
      float puck = std::sin(11 * an + 1.3f * std::sin(3 * an)) * .6f + std::sin(17 * an + .8f) * .4f, env = smoothstep(.25f, 1.1f, rr) * std::exp(-sq(rr / 2.6f));
      o += punctureN() * (k * (.055f * puck * env + .020f * std::sin(rr * 8.5f) * std::exp(-rr / 1.7f) * smoothstep(.2f, .8f, rr)));
    }
    return o;
  }
  static LatexCfg cfg() { return {puncture(), punctureN(), needleDir(), puncture() + needleDir() * dentDepth(kPop), dentDepth(kPop), shape().L - 3.2f, kDt0, kMu, kRho, kGc, quality() == 0 || !onGpu()}; }
  static float core(V3 p, float tau, V3* n) { static const LatexCfg c = cfg(); const Shape& S = shape(); return coreDist({S.sd.data(), S.gr, S.gy}, c, p, tau, n); }
  void start() {  // flatten for the solver
    LatexModel M; M.x = x; M.cfg = cfg(); M.sd = shape().sd; M.gr = shape().gr; M.gy = shape().gy; const int N = x.size(); M.verts.resize(N); std::vector<int> cnt(N, 0);
    for (auto& t : tris) M.tris.push_back({t.a, t.b, t.c, t.i00, t.i01, t.i11, t.A});
    for (auto& p : panels) for (int i = 0; i < p.nr; i++) for (int j = 0; j < p.nc; j++) { int a = p.base + i * p.nc + j; LVert& l = M.verts[a]; std::fill_n(l.adj, 8, -1); l.nc = p.nc; l.has = (j > 0) | (j + 1 < p.nc) << 1 | (i > 0) << 2 | (i + 1 < p.nr) << 3; l.m = m[a]; l.s = vS[a]; l.curl = curl[a]; l.kbu = kbu[a]; l.kbv = kbv[a]; l.openL = p.src * NR_ + p.row0 + i; l.openR = (p.src + 1) % (int)cr.size() * NR_ + p.row0 + i; }
    M.nodes = nodes; M.paths = paths; M.nOpen = openT.size();
    for (int k = 0; k < (int)tris.size(); k++) { const T& t = tris[k]; int r = 0; for (int a : {t.a, t.b, t.c}) M.verts[a].adj[cnt[a]++] = 3 * k + r++; }
    std::vector<uint32_t> used(N, 0); for (auto& w : welds) { size_t g = 0; while ((used[w.a] | used[w.b]) >> g & 1) g++; used[w.a] |= 1u << g; used[w.b] |= 1u << g; if (g >= M.welds.size()) M.welds.resize(g + 1); M.welds[g].push_back({w.a, w.b, w.id}); }
    sol.reset(onGpu() ? makeGpuLatex(M) : nullptr); if (!sol) sol = std::make_unique<dustsim::LatexRun<Host>>(M); std::fprintf(stderr, "powder: %s latex, %d vertices, %zu elements, %zu weld groups\n", onGpu() ? "CUDA" : "CPU", N, tris.size(), M.welds.size());
  }
  const std::vector<V3>& snap(int k) {
    if (nSnap > k) return snaps[k];
    while (nSnap <= k) { sol->advance(snapT(nSnap)); snaps.emplace_back(); sol->positions(snaps.back()); nSnap++; }
    sol->cracks(openT, tips); std::fill(edgeOpen.begin(), edgeOpen.end(), 1e9f); for (auto& w : welds) { w.t = openT[w.id]; edgeOpen[w.a] = std::min(edgeOpen[w.a], w.t); edgeOpen[w.b] = std::min(edgeOpen[w.b], w.t); }
    if (!told && sol->now > 6) { told = true; for (size_t i = 0; i < tips.size(); i++) std::fprintf(stderr, "powder: tear %zu start %.3f ms, %d of %d nodes, end %.3f ms, top speed %.0f m/s, length %.0f mm, last G %.0f J/m2\n", i, tips[i].t0, tips[i].i, paths[i].n, tips[i].t1, tips[i].vmax, tips[i].a, tips[i].G); }
    return snaps[k];
  }
  // positions and velocities (mm per real ms) at real time tau, screen time t
  void pose(float t, std::vector<V3>& p, std::vector<V3>* vel) {
    const int N = x.size(); p.resize(N); if (vel) vel->assign(N, V3(0.f));
    if (t <= kPop) { const float e = tentSkin(t, 0); pfor(N, [&](int i) { p[i] = dented(i, t, false); if (e > 0) p[i] += needleDir() * (e * tentShape(p[i])); }, 2048); return; }
    float q = (t - kPop) * 60.f; int k = int(q); snap(k + 1); const auto &a = snaps[k], &b = snaps[k + 1];
    float ta = snapT(k), tb = snapT(k + 1), w = clampf((realMs(t) - ta) / std::max(1e-9f, tb - ta));
    pfor(N, [&](int i) { p[i] = mix(a[i], b[i], w); if (vel) (*vel)[i] = (b[i] - a[i]) / std::max(1e-9f, tb - ta); }, 2048);
    if (const float k = 1 - smoothstep(0.f, .25f, realMs(t)); k > 0) pfor(N, [&](int i) { if (length2(x[i] - puncture()) < 200) p[i] += (dented(i, kPop, false) - dented(i, kPop)) * k; }, 2048);  // hands over from the drawn dent to the solver without a jump
    if (const float e = tentSkin(t, realMs(t)); e > 0) pfor(N, [&](int i) { p[i] += needleDir() * (e * tentShape(p[i])); }, 2048);
  }
};

// ================================================================ powder: particles + air
static const std::vector<V3>& noiseTable() {  // periodic divergence-free turbulence, unit cube tile, rms about 1
  constexpr int N = dustsim::kTile; static const std::vector<V3> tab = [] {
    std::vector<V3> v(N * N * N); struct M { V3 k, a; float ph; }; std::vector<M> ms; Rng r(77);
    for (int i = 0; i < 90; i++) { V3 d = r.dir(); float kk = r.f(1.f, 5.2f); V3 k{std::round(d.x * kk), std::round(d.y * kk), std::round(d.z * kk)}; if (length2(k) < 1) continue;
      V3 a = normalize(cross(k, r.dir())); ms.push_back({k * kTau, a * std::pow(length(k), -.85f), r.f(0, kTau)}); }
    chunks(N * N * N, 4096, [&](int a, int b) { for (int i = a; i < b; i++) { V3 q{float(i % N) / N, float(i / N % N) / N, float(i / N / N) / N}, s(0.f); for (auto& m : ms) s += m.a * std::sin(dot(m.k, q) + m.ph); v[i] = s; } });
    double e = 0; for (V3 q : v) e += length2(q); float g = 1.f / std::sqrt(float(e / v.size())); for (V3& q : v) q *= g; return v;
  }(); return tab;
}
struct Dust {
  std::vector<Grain> p; std::unique_ptr<DustSolver> sol; double now = 0, t0 = 0; int step = 0; bool dirty = false; std::vector<V3> x0;  // p mirrors the solver after sync(); x0, t0: the state one step earlier

  static float grainR(float d) { return mix(.028f, .062f, smoothstep(3.f, 22.f, d)); }
  Dust(Latex& L) {
    const int q = quality(); const bool gpu = onGpu(); DustGrid gr; gr.h = gridH();
    const V3 lo{-168, -176, -168}, hi{152, 136, 152}; gr.org = lo; auto even = [&](float l) { return (int(l / gr.h) + 15) / 16 * 16; }; gr.nx = even(hi.x - lo.x); gr.ny = even(hi.y - lo.y); gr.nz = even(hi.z - lo.z);  // halves cleanly through the multigrid levels
    const Shape& sh = shape(); const V3 P = puncture();
    // when does the skin leave each patch of the powder? The drop in pressure then eats inwards at the bed's sound speed
    constexpr int NP = 256, NS = 200; constexpr float cs = 13.f; std::vector<float> cov(NP * NS, 0.f); int kEnd = 0; while (Latex::snapT(kEnd) < 6.5f) kEnd++; L.snap(kEnd);
    { std::vector<int> last(NP * NS, -1); std::vector<uint8_t> done(NP * NS, 0); const int nv = L.x.size(); std::vector<int> bin(nv);
      for (int k = 0; k <= kEnd; k++) { const auto& X = L.snap(k); const float tk = Latex::snapT(k);
        chunks(nv, 4096, [&](int a, int b) { for (int i = a; i < b; i++) { bin[i] = -1; if (Latex::core(X[i], tk, nullptr) > .55f) continue; float s, ph; surf(X[i], s, ph); bin[i] = std::clamp(int(s / sh.L * NS), 0, NS - 1) * NP + (int((ph / kTau + 1.f) * NP) % NP); } });
        for (int b : bin) if (b >= 0) { int r = b / NP, c = b % NP; for (int dr = -1; dr <= 1; dr++) for (int dc = -1; dc <= 1; dc++) { int rr = r + dr; if (rr >= 0 && rr < NS) last[rr * NP + (c + dc + NP) % NP] = k; } }
        for (int b = 0; b < NP * NS; b++) if (!done[b]) { if (last[b] == k) cov[b] = Latex::snapT(k + 1); else if (k > 0) done[b] = 1; } } }
    auto skinOff = [&](V3 x) { float s, ph; surf(x, s, ph); float a = s / sh.L * NS - .5f, b = (ph / kTau + 1.f) * NP - .5f; int i = std::clamp(int(a), 0, NS - 2), j = int(b); a = clampf(a - i); b -= j; auto c = [&](int r, int q) { return cov[r * NP + q % NP]; }; return mix(mix(c(i, j), c(i, j + 1), b), mix(c(i + 1, j), c(i + 1, j + 1), b), a); };
    constexpr int OG = 25; constexpr float oc = 5.f; const V3 oo{-60, -61, -60}; std::vector<float> og(OG * OG * OG);
    { std::vector<std::pair<V3, float>> pt; for (int r = 1; r < NS; r += 3) for (int c = 0; c < NP; c += 4) pt.push_back({skin((c + .5f) * kTau / NP, (r + .5f) * sh.L / NS), cov[r * NP + c]});
      pfor(OG * OG * OG, [&](int o) { V3 x = oo + V3(o % OG, o / OG % OG, o / OG / OG) * oc; float t = 1e9f; for (auto& q : pt) t = std::min(t, q.second + length(x - q.first) / cs); og[o] = t; }, 64); }
    auto opens = [&](V3 x, float dep) { V3 u = (x - oo) / oc; int i = std::clamp(int(u.x), 0, OG - 2), j = std::clamp(int(u.y), 0, OG - 2), k = std::clamp(int(u.z), 0, OG - 2); u = u - V3(i, j, k); float t = 0; for (int e = 0; e < 8; e++) t += og[i + (e & 1) + OG * (j + (e >> 1 & 1) + OG * (k + (e >> 2)))] * ((e & 1) ? u.x : 1 - u.x) * ((e & 2) ? u.y : 1 - u.y) * ((e & 4) ? u.z : 1 - u.z);
      if (dep < 2.5f) t = mix(skinOff(x) + dep / cs, std::max(t, skinOff(x) - .4f), smoothstep(1.f, 2.5f, dep)); return std::min(t, 4.6f + .7f * noise(x * .12f, 71)); };
    // packed powder breaks along a network of fissures. Gas escapes through them, faster along rays from the core: that is what throws fingers
    auto fissure = [](V3 x) { V3 d = x / std::max(1.f, length(x)); V3 e = d + V3(noise(d * 1.9f, 65), noise(d * 1.9f, 66), noise(d * 1.9f, 67)) * .55f; float a = mix(1 - std::fabs(noise(e * 2.9f + 3.1f, 61)) * 2.f, 1 - std::fabs(noise(e * 8.3f + 1.7f, 69)) * 2.3f, smoothstep(-.28f, .32f, noise(d * 1.6f, 70))) * smoothstep(-.12f, .42f, noise(d * 2.1f, 68)), b = 1 - std::fabs(noise(x * (1 / 11.f) + d * 1.5f, 62)) * 2.4f, c = 1 - std::fabs(noise(x * (1 / 4.2f), 63)) * 2.6f; return V3(clampf(a), clampf(b), clampf(c)); };
    auto gas = [&](V3 x) { V3 f = fissure(x), d = x / std::max(1.f, length(x)); return .15f + 2.1f * std::pow(f.x, 4.f) + 1.0f * std::pow(f.y, 5.f) + .8f * std::pow(f.z, 4.f) + 2.1f * fbm(d * 1.7f + 7.f, 4, .6f, 2.1f, 5); };
    auto fill = [&](V3 x, float dep) { V3 f = fissure(x); float w = 1 - .35f * std::pow(f.y, 6.f) - .3f * std::pow(f.z, 6.f), l = clampf(.62f + .75f * fbm(x * (1 / 9.f), 4, .55f, 2.1f, 64), .12f, 1.f); return mix(1.f, w * l * .62f, smoothstep(.8f, 7.f, dep)); };
    auto dentAt = [&](V3 x, V3 surface) { V3 e = surface - P, nd = needleDir(); if (length2(e) > 900) return x; float r = length(e - nd * dot(e, nd)); return x + nd * (dentDepth(kPop) * dentShape(std::max(r, length(e) * .8f)) * std::exp(-length(x - surface) / 5.f)); };
    // carriers fill the volume on a jittered lattice
    const float sp = q > 1 ? (gpu ? .40f : .46f) : (q ? (gpu ? .5f : .66f) : .95f), carrier = sp * sp * sp;
    int cx = int(kLatW / sp), cy = int(kLatH / sp); std::vector<std::vector<Grain>> rows(cx);
    pfor(cx, [&](int k) {
      for (int j = 0; j < cy; j++) for (int i = 0; i < cx; i++) {
        uint32_t id = i + cx * (j + cy * k); V3 r = hash3(id, 3), x{-.5f * kLatW + (i + r.x) * sp, -56.f + (j + r.y) * sp, -.5f * kLatW + (k + r.z) * sp}; V3 n; float d = sh.dist(x, &n); if (d > -.10f) continue;
        float u = hash1(id, 8); Grain g{}; g.x = dentAt(x, x - n * d); g.m = carrier * fill(x, -d); g.v = V3(0.f); g.tau = u < .8f ? mix(1.2f, 4.5f, u / .8f) : mix(6.f, 26.f, (u - .8f) / .2f); g.r = .034f + .06f * std::pow(hash1(id, 9), 2.5f); g.q = gas(x); g.depth = -d; g.kick = -1; g.id = id | 0x40000000u; g.open = opens(x, -d); rows[k].push_back(g);
      }
    }, 1);
    for (auto& r : rows) p.insert(p.end(), r.begin(), r.end());
    // visible surface grains, finest at the puncture. Candidate density follows the finest size, thinned by radius.
    float fine = q > 1 ? 1.f : (q ? 1.4f : 2.2f); auto cover = [&](float R0, float band, uint32_t seed, float depthScale, float layers, bool dust) {
      // cap around P for the fine part, whole surface for the coarse part
      float A = band > 0 ? kTau * band * band * .5f : kTau * (kR + .6f) * sh.L; int n = int(A * layers / (2.4f * R0 * R0)); int blk = 20000; std::vector<std::vector<Grain>> out(n / blk + 1);
      pfor(n / blk + 1, [&](int b) {
        for (int c = b * blk; c < std::min(n, (b + 1) * blk); c++) {
          V3 u = hash3(c, seed), w = hash3(c, seed + 1); float s, ph;
          if (band > 0) { float rr = band * std::sqrt(u.x), an = kTau * u.y; s = sP() + rr * std::sin(an); ph = kPhiP + rr * std::cos(an) / sh.at(s).x; } else { s = u.x * sh.L; ph = u.y * kTau; float r = sh.at(s).x; if (w.z > r / (kR + .6f)) continue; }
          if (s > sh.L - 5) continue; V3 x = skin(ph, s), nn; sh.dist(x, &nn); float d = length(x - P), r = grainR(d) * fine; if (dust ? d > band : (hash1(c, seed + 7) < smoothstep(17.f, 8.f, d)) != (band > 0)) continue;
          if (!dust && w.x > sq(R0 / r)) continue; if (dust) r = .007f + .011f * w.y; else r *= .5f + 1.5f * std::pow(w.y, 4.f); float dep = dust ? .02f + .5f * sq(u.z) : r * 1.15f + grainR(d) * fine * depthScale * u.z;
          Grain g{}; g.x = dentAt(x - nn * ((dep + .11f) * (1 + 1.2f * std::exp(-sq(d / 1.0f)))), x); g.m = 0; g.tau = dust ? .35f + 1.6f * w.x : clampf(3e3f * r * r, 1.5f, 34.f) * (.6f + .8f * w.z); g.r = r; g.q = gas(x); g.depth = dep; g.kick = -1; g.id = (c + seed * 7919u) & 0x3fffffffu; g.open = opens(x - nn * dep, dep);
          out[b].push_back(g);
        }
      }, 1);
      for (auto& r : out) p.insert(p.end(), r.begin(), r.end());
    };
    cover(.028f * fine, 17.f, 100, 5.f, 3.2f, false); cover(.056f * fine, 0, 200, 5.f, q > 1 ? 1.7f : 2.0f, false); cover(.020f * fine, 7.f, 300, 0, 8.f, true);
    // air rushes out where the skin splits and carries fine dust with it, in threads that hold together along the crack
    auto liftOff = [&](Grain& g, float s, float ph) {  // elsewhere the vanishing skin leaves a low pressure that peels off a haze of dust, in streaks
      if (hash1(g.id, 24) > (g.m > 0 ? .22f : .6f) * std::exp(-g.depth / .7f)) return; V3 nn; shape().dist(g.x, &nn); Rng r(g.id * 5u + 3u); V3 q = skin(ph, s); const float a = 1 - 2.f * std::fabs(noise(q * .16f, 91)), b = 1 - 2.f * std::fabs(noise(q * .55f, 92)), k = clampf(.55f * a + .45f * b);
      g.kick = g.open + .03f + .7f * sq(r.f()); g.kickV = (nn + V3(noise(q * .2f, 93), noise(q * .2f, 94), noise(q * .2f, 95)) * .8f) * (.4f + 13.f * k * k * k * std::pow(r.f(), 1.5f)) + r.dir() * .4f; };
    chunks((int)p.size(), 4096, [&](int a, int b) { for (int i = a; i < b; i++) { Grain& g = p[i]; if (g.depth > 1.8f) continue; float s, ph; surf(g.x, s, ph); float best = 1e9f; int bk = 0;
      for (int k = 0; k < (int)L.cr.size(); k++) { float d = std::remainder(ph - L.crackPhi(k, s), kTau) * sh.at(s).x; if (std::fabs(d) < std::fabs(best)) { best = d; bk = k; } }
      float t = L.openTime(bk, s); const bool dust = g.r < .0185f; if (t > 100 || hash1(g.id, 21) > (dust ? 1.f : .6f) * std::exp(-sq(best / 2.2f)) * std::exp(-g.depth / .5f)) { liftOff(g, s, ph); continue; }
      V3 nn; shape().dist(g.x, &nn); Rng r(g.id * 3u + 1u); const float wait = std::pow(r.f(), 1.6f), thread = smoothstep(-.25f, .45f, noise(V3(s * 1.15f + 1.2f * noise(V3(best * .9f, s * .5f, bk), 85), best * 1.1f + bk * 9.f, wait * 1.6f), 81)) * (.6f + .55f * noise(V3(s * 3.7f, best * 3.1f, wait * 2.f + bk * 5.f), 82));
      g.kick = t + .02f + .55f * wait + std::fabs(best) * .05f; g.open = std::min(g.open, g.kick); V3 side = normalize(cross(nn, V3(0, 1, 0))), lean = side * (.55f * noise(V3(s * .9f, best * .8f, wait * 2 + bk), 83) - best * .08f) + cross(side, nn) * (.55f * noise(V3(s * 1.1f, best * .8f, wait * 2 + bk + 8), 84));
      g.kickV = (nn + lean) * ((dust ? 1.2f : .5f) + (dust ? 19.f : 6.5f) * std::max(0.f, thread) * std::pow(1 - .6f * wait, 1.5f) * r.f(.55f, 1.f)) + r.dir() * (dust ? .35f : .25f); } });
    order(gr); sol.reset(gpu ? makeGpuDust(p, gr, noiseTable()) : nullptr); if (!sol) sol = std::make_unique<dustsim::Solver<Host>>(p, gr, noiseTable());
    std::fprintf(stderr, "powder: %s dust, grid %d x %d x %d at %.2f mm, %zu grains\n", sol->name(), gr.nx, gr.ny, gr.nz, gr.h, p.size());
  }
  static float gridH() { static const char* e = std::getenv("POWDER_GRID"); if (e) return std::max(.5f, float(std::atof(e))); const int q = quality(); return onGpu() ? (q > 1 ? .92f : q ? 1.28f : 1.9f) : (q > 1 ? 1.4f : q ? 1.8f : 2.4f); }
  static void surf(V3 x, float& s, float& ph) {  // nearest surface coordinates (coarse table on y, good near the skin)
    const Shape& sh = shape(); ph = std::atan2(x.x, x.z); float r = std::hypot(x.x, x.z);
    const float want = std::atan2(r, kMidY - x.y); float a = 0, b = sh.L; for (int i = 0; i < 18; i++) { const float m = .5f * (a + b); const V2 q = sh.at(m); if (std::atan2(q.x, kMidY - q.y) < want) a = m; else b = m; } s = a;  // same angle from the middle of the balloon: every ray leaves the body once
  }
  void order(const DustGrid& gr) {  // neighbours in space sit together in memory
    const int n = p.size(), B = gr.ny * gr.nz; std::vector<int> key(n), cnt(B + 1, 0);
    chunks(n, 8192, [&](int a, int b) { for (int i = a; i < b; i++) { V3 q = (p[i].x - gr.org) / gr.h; key[i] = std::clamp(int(q.y), 0, gr.ny - 1) + gr.ny * std::clamp(int(q.z), 0, gr.nz - 1); } });
    for (int k : key) cnt[k + 1]++; for (int i = 0; i < B; i++) cnt[i + 1] += cnt[i]; std::vector<Grain> o(n); for (int i = 0; i < n; i++) o[cnt[key[i]]++] = p[i]; p.swap(o);
  }
  // run fn(particle) so that no two threads touch the same z slab of a grid with nz layers
  template <class F> static void slabs(const std::vector<Grain>& p, float z0, float cell, int nz, F fn) {
    const int th = 4, S = nz / th + 1, n = p.size(); std::vector<int> key(n), cnt(S + 1, 0), ord(n);
    chunks(n, 16384, [&](int a, int b) { for (int i = a; i < b; i++) key[i] = std::clamp(int((p[i].x.z - z0) / cell - .5f), 0, nz - 1) / th; });
    for (int k : key) cnt[k + 1]++; for (int i = 0; i < S; i++) cnt[i + 1] += cnt[i]; { auto c = cnt; for (int i = 0; i < n; i++) ord[c[key[i]]++] = i; }
    for (int par = 0; par < 2; par++) pfor((S + 1) / 2, [&](int s) { int k = s * 2 + par; if (k < S) for (int i = cnt[k]; i < cnt[k + 1]; i++) fn(p[ord[i]]); }, 1);
  }
  static float dtAt(double t) { const float k = gridH() < 1.2f ? .7f : 1.f; return t < 1 ? .05f : (t < 3 ? .1f : t < 8 ? .25f : t < 40 ? .5f : 1.f) * k; }
  void advance(Latex& L) {
    const float tau = float(now); std::vector<WallSample> w; DustStep s{dtAt(now), tau, .30f, 2.9f, .55f * smoothstep(.6f, 5.f, tau), 0, 1.3f * smoothstep(.6f, 5.f, tau), .009f * smoothstep(10.f, 45.f, tau), 12, .02f};  // the last term is the pull of the still air around the cloud
    if (tau > .02f && tau < 6.f) {  // latex sliding over the powder drags its surface along
      int k = 0; while (Latex::snapT(k + 1) < tau) k++; L.snap(k + 1); const auto &A = L.snap(k), &B = L.snap(k + 1); const float idt = 1.f / std::max(1e-9f, Latex::snapT(k + 1) - Latex::snapT(k)); s.grip = .22f;
      for (size_t i = 0; i < A.size(); i++) { V3 v = (B[i] - A[i]) * idt; if (length2(v) >= .25f && shape().dist(A[i]) <= 1.6f) w.push_back({A[i], v, L.rest[i]}); }
    }
    sol->step(s, w); now += s.dt; step++; dirty = true;
  }
  void sync() { if (dirty) sol->grains(p); dirty = false; }
  // restart files
  static std::string dir() { const char* e = std::getenv("POWDER_CACHE"); return e ? e : ""; }
  static constexpr int kEvery = 24;  // steps between checkpoints
  std::string file(int s) const { return dir() + "/dust_" + sol->name() + "_q" + std::to_string(quality()) + "_v14_" + std::to_string(s) + ".bin"; }
  void save() {
    if (dir().empty()) return; if (FILE* f = fopen(file(step).c_str(), "rb")) { fclose(f); return; } std::string tmp = file(step) + ".tmp"; std::vector<char> st; sol->save(st); FILE* f = fopen(tmp.c_str(), "wb"); if (!f) return;
    bool ok = fwrite(&now, 8, 1, f) == 1 && fwrite(st.data(), 1, st.size(), f) == st.size(); ok = fclose(f) == 0 && ok; if (ok) std::rename(tmp.c_str(), file(step).c_str()); else std::remove(tmp.c_str());
  }
  bool load(int s) {
    FILE* f = fopen(file(s).c_str(), "rb"); if (!f) return false; double t = 0; std::vector<char> st; fseek(f, 0, SEEK_END); long n = ftell(f) - 8; rewind(f); bool ok = n > 0 && fread(&t, 8, 1, f) == 1; if (ok) { st.resize(n); ok = fread(st.data(), 1, n, f) == size_t(n); } fclose(f);
    if (ok && sol->load(st, p.size())) { now = t; step = s; dirty = true; return true; } return false;
  }
};

struct Sim {
  std::unique_ptr<Latex> L; std::unique_ptr<Dust> D; int q = -1;
  void need(float tau) {  // bring the dust to the last step at or before tau
    if (q != quality()) { L.reset(); D.reset(); q = quality(); }
    if (!L) L = std::make_unique<Latex>(); if (!D || (D->t0 > tau + 1e-6 && D->step > 0)) D = std::make_unique<Dust>(*L);
    if (!Dust::dir().empty()) { double t = 0; int s = 0, best = -1; while (t + Dust::dtAt(t) <= tau) { t += Dust::dtAt(t); s++; if (s % Dust::kEvery == 0 && s > D->step) if (FILE* f = fopen(D->file(s).c_str(), "rb")) { fclose(f); best = s; } } if (best > 0) D->load(best); }
    while (D->now <= tau) {  // end with one solver state on each side of tau, so every frame is a true in-between and nothing jumps
      if (D->now + Dust::dtAt(D->now) > tau) { D->sync(); D->x0.resize(D->p.size()); chunks((int)D->p.size(), 16384, [&](int a, int b) { for (int i = a; i < b; i++) D->x0[i] = D->p[i].x; }); D->t0 = D->now; }
      D->advance(*L); if (D->step % Dust::kEvery == 0) D->save(); }
    D->sync();
  }
};
static Sim& sim() { static Sim s; return s; }
static std::mutex gLock;

// ================================================================ look
struct Look { V3 powder, deep, light; };  // diffuse colour of the packed powder, its dark and light grains
static const Look& look() {
  static const Look a{{.94f, .295f, .013f}, {.76f, .15f, .006f}, {.98f, .42f, .030f}}, b{{.03f, .62f, .60f}, {.012f, .40f, .47f}, {.10f, .80f, .72f}};
  static const bool teal = [] { const char* e = std::getenv("POWDER_COLOR"); return e && e[0] == 't'; }(); return teal ? b : a;
}
static V3 scatterAlbedo(V3 c, float g) {  // single-scattering albedo whose deep medium reflects c (van de Hulst inversion)
  auto f = [&](float C) { float lo = 0, hi = 1; for (int i = 0; i < 30; i++) { float s = .5f * (lo + hi); if ((1 - s) * (1 - .139f * s) / (1 + 1.17f * s) > C) lo = s; else hi = s; } float s2 = lo * lo; return clampf((1 - s2) / (1 - g * s2), .02f, .997f); };
  return {f(c.x), f(c.y), f(c.z)};
}
[[maybe_unused]] static float key(float t, const float (*K)[2], int n) {  // monotone cubic through keys
  if (t <= K[0][0]) return K[0][1]; if (t >= K[n - 1][0]) return K[n - 1][1]; int i = 0; while (t >= K[i + 1][0]) i++;
  auto sl = [&](int a) { return (K[a + 1][1] - K[a][1]) / (K[a + 1][0] - K[a][0]); }; auto tan = [&](int a) { if (a == 0 || a == n - 1) return 0.f; float x = sl(a - 1), y = sl(a); return x * y <= 0 ? 0.f : 2 * x * y / (x + y); };
  float h = K[i + 1][0] - K[i][0], u = (t - K[i][0]) / h, u2 = u * u, u3 = u2 * u; return K[i][1] * (2 * u3 - 3 * u2 + 1) + tan(i) * h * (u3 - 2 * u2 + u) + K[i + 1][1] * (3 * u2 - 2 * u3) + tan(i + 1) * h * (u3 - u2);
}
static Camera camera(float) {  // locked off: one studio frame from the first image to the last, no push, no drift
  constexpr float kHigh = 240.f, kAz = .26f, kEl = .045f;  // mm of frame height; turned towards the puncture; almost level
  Camera c; c.vfov = 19; const V3 view{std::sin(kAz) * std::cos(kEl), std::sin(kEl), std::cos(kAz) * std::cos(kEl)};
  c.target = V3(2.f, 4.f, 0); c.pos = c.target + view * (.5f * kHigh / std::tan(c.vfov * kPi / 360)); c.focusOn(puncture()); c.aperture = 1.2f; c.blades = 0; return c;
}

static void latexMeshes(Scene& s, float t, float tau, float rate, int glossy, int dusty) {
  Latex& L = *sim().L; std::vector<V3> x, v; L.pose(t, x, &v); const int N = x.size(); std::vector<V3> n(N, V3(0.f)); std::vector<float> cur(N, 0), ease(N, 0), pull(N, 0);
  for (auto& q : L.tris) { V3 a = cross(x[q.b] - x[q.a], x[q.c] - x[q.a]); float l = length(a) / 6; for (int i : {q.a, q.b, q.c}) { n[i] += a; cur[i] += l; } }
  for (int it = 0; it < 2; it++) for (auto& w : L.welds) if (w.t > tau) { V3 a = (n[w.a] + n[w.b]) * .5f; n[w.a] = n[w.b] = a; float r = (cur[w.a] + cur[w.b]) / (L.rest[w.a] + L.rest[w.b]); cur[w.a] = r * L.rest[w.a]; cur[w.b] = r * L.rest[w.b]; }
  // extra stretch where the needle draws the skin in, against the same skin before contact
  if (t > kContact && tau < 3) {
    std::vector<V3> u0(N); chunks(N, 2048, [&](int a, int b) { for (int i = a; i < b; i++) u0[i] = skin(L.vPhi[i], L.vS[i]); });
    for (auto& q : L.tris) { float a0 = length(cross(u0[q.b] - u0[q.a], u0[q.c] - u0[q.a])) / 6; for (int i : {q.a, q.b, q.c}) ease[i] += a0; }
    for (int it = 0; it < 2; it++) for (auto& w : L.welds) if (w.t > tau) { const float r = (ease[w.a] + ease[w.b]) / (L.rest[w.a] + L.rest[w.b]); ease[w.a] = r * L.rest[w.a]; ease[w.b] = r * L.rest[w.b]; }
    chunks(N, 2048, [&](int a, int b) { for (int i = a; i < b; i++) { const V3 d = u0[i] - puncture(); if (length2(d) > 400) continue; const float ex = cur[i] / std::max(1e-9f, ease[i]) - 1; if (ex <= 0) continue;
      pull[i] = clampf(1 - std::exp(-ex * 2.2f)); } });
  }
  std::vector<float> th(N), wt(N); std::vector<V3> col(N), tex(N); const V3 thick(.46f, .0045f, .014f), mid(.66f, .0085f, .022f), thin(.80f, .016f, .034f);
  chunks(N, 2048, [&](int a, int b) { for (int i = a; i < b; i++) { n[i] = normalize(n[i]); float ph = L.vPhi[i], sv = L.vS[i]; V3 sk = skin(ph, sv);
    const float wall = 1 + .05f * fbm(sk * .03f, 2, .5f, 2.f, 31); float r = cur[i] / std::max(1e-9f, L.rest[i]) / wall; th[i] = clampf(kSheet / std::max(.2f, r), .022f, .34f); tex[i] = sk; float u = clampf((r - 1.f) / 6.5f); col[i] = u < .5f ? mix(thick, mid, u * 2) : mix(mid, thin, u * 2 - 1); wt[i] = smoothstep(.45f, .95f, u) + .8f * pull[i]; col[i] = mix(col[i], V3(.90f, .060f, .085f), .45f * pull[i]); } });
  Mesh out, in; out.pos.resize(N); out.nrm = n; out.col = col; out.tex = tex; out.w = wt; out.vel.resize(N); in = out;
  const V3 pc = look().powder;
  chunks(N, 2048, [&](int a, int b) { for (int i = a; i < b; i++) { out.pos[i] = x[i] + n[i] * (th[i] * .5f); in.pos[i] = x[i] - n[i] * (th[i] * .5f); in.nrm[i] = -n[i]; out.vel[i] = in.vel[i] = v[i] * rate; const float c = clampf(.66f + .30f * fbm(tex[i] * .10f, 3)); in.col[i] = mix(col[i], pc * .9f, c); } });
  for (auto& q : L.tris) { out.tri.push_back({q.a, q.b, q.c}); in.tri.push_back({q.a, q.c, q.b}); }
  // rims: torn rubber snaps back into a fat rolled bead, uneven and wrinkled along the tear
  constexpr int R = 14;
  for (auto& p : L.panels) {
    std::vector<std::array<int, 2>> loop; auto id = [&](int i, int j) { return p.base + i * p.nc + j; };
    for (int j = 0; j < p.nc; j++) loop.push_back({id(0, j), id(1, j)}); for (int i = 1; i < p.nr; i++) loop.push_back({id(i, p.nc - 1), id(i, p.nc - 2)});
    for (int j = p.nc - 2; j >= 0; j--) loop.push_back({id(p.nr - 1, j), id(p.nr - 2, j)}); for (int i = p.nr - 2; i > 0; i--) loop.push_back({id(i, 0), id(i, 1)});
    const int M = loop.size(), base = out.pos.size(); std::vector<V3> C(M);
    for (int m = 0; m < M; m++) { auto [b, k] = loop[m]; V3 c = x[b] - x[k]; C[m] = normalize(c - n[b] * dot(c, n[b])); }
    for (int it = 0; it < 2; it++) { std::vector<V3> D = C; for (int m = 0; m < M; m++) { V3 a = n[loop[m][0]], c = D[(m + M - 1) % M] + D[m] * 2.f + D[(m + 1) % M]; c -= a * dot(c, a); if (length2(c) > .5f) C[m] = normalize(c); } }
    for (int m = 0; m < M; m++) { const int b = loop[m][0]; const V3 c = C[m], q = tex[b]; const float age = tau - L.edgeOpen[b], o = smoothstep(0, .03f, age), h = th[b] * .5f, wr = noise(q * .9f, 51) * .30f + noise(q * 2.4f, 52) * .10f, roll = h + o * (.030f + .055f * smoothstep(.02f, .7f, age)) * std::max(.35f, 1 + wr);
      for (int a = 0; a <= R; a++) { const float u = float(a) / R, an = mix(2.55f, -2.55f, u); V3 d = n[b] * std::sin(an) + c * std::cos(an), e = a == 0 ? n[b] : a == R ? -n[b] : d; const float flat = kPi2 - kPi * u; V3 thin_ = x[b] + (n[b] * std::sin(flat) + c * std::cos(flat)) * h, ring = a == 0 ? x[b] + n[b] * h : a == R ? x[b] - n[b] * h : x[b] + c * (roll * .85f) + d * roll;
        out.pos.push_back(mix(thin_, ring, o)); out.nrm.push_back(normalize(mix(n[b] * std::sin(flat) + c * std::cos(flat), e, o))); out.col.push_back(mix(col[b], thick * 1.15f, .55f * o)); out.tex.push_back(q + d * (roll * 1.5f)); out.w.push_back(wt[b] * (1 - o)); out.vel.push_back(v[b] * rate); } }
    for (int m = 0; m < M; m++) { int a = base + m * (R + 1), b = base + ((m + 1) % M) * (R + 1); for (int r = 0; r < R; r++) { out.tri.push_back({a + r, a + r + 1, b + r}); out.tri.push_back({b + r, a + r + 1, b + r + 1}); } }
  }
  s.add(std::move(out), glossy); s.add(std::move(in), dusty);
}

static const std::vector<std::shared_ptr<const Mesh>>& grainMeshes() {  // starch-like granules: rounded facets, dimples, fused crumbs
  static const std::vector<std::shared_ptr<const Mesh>> v = [] {
    std::vector<std::shared_ptr<const Mesh>> o;
    for (int k = 0; k < 14; k++) {
      Rng r(900 + k); Mesh m = makeSphere(1, 3); std::vector<V3> c; std::vector<float> a; const int n = 1 + k % 4; for (int i = 0; i < n; i++) { c.push_back(i ? r.dir() * r.f(.45f, .8f) : V3(0.f)); a.push_back(i ? r.f(.4f, .72f) : r.f(.75f, .92f)); }
      std::vector<V3> pl; for (int i = 0; i < 9; i++) pl.push_back(r.dir() * r.f(.62f, .95f)); V3 sq3{r.f(.75f, 1.1f), r.f(.75f, 1.1f), r.f(.75f, 1.1f)};
      for (V3& p : m.pos) { V3 d = normalize(p); float R = 0; for (int i = 0; i < n; i++) { float b = dot(c[i], d), q = b * b - length2(c[i]) + a[i] * a[i]; if (q > 0) R = -smin(-R, -(b + std::sqrt(q)), .12f); } R = std::max(R, .35f); for (V3 q : pl) { float l = length(q), g = dot(d, q) / l; if (g > .05f) R = smin(R, l / g, .10f); } R *= 1 + .10f * fbm(d * 2.4f + float(k) * 7.f, 4) + .03f * noise(d * 9.f, k); p = d * R * sq3; }
      m.computeNormals(); o.push_back(std::make_shared<const Mesh>(std::move(m)));
    }
    return o;
  }();
  return v;
}

static Mesh knotMesh() {  // overhand knot, flared tail with a rolled lip
  Mesh m; std::vector<V3> k; for (int i = 0; i < 160; i++) { float a = kTau * i / 160; k.push_back(V3((std::sin(a) + 2 * std::sin(2 * a)) * .70f, 59.f - std::sin(3 * a) * .95f, (std::cos(a) - 2 * std::cos(2 * a)) * .70f)); }
  m = makeTube(k, {1.02f}, 40, false, true); Mesh core = makeSphere(1.75f, 4); core.apply(move({0, 59, 0})); m.append(core);
  Mesh tail; const int NU = 220, NV = 70; auto P = [](float u, float w) { float r = 1.25f + 3.9f * std::pow(w, 1.25f), y = 59.6f + 9.5f * w, f = .16f * r * (std::sin(5 * u + 1) + .6f * std::sin(11 * u + 3) * (1 - .5f * w) + .35f * std::sin(17 * u)); r += f * (1 - .35f * w); V3 p{r * std::sin(u), y + .7f * w * std::sin(3 * u + .5f), .62f * r * std::cos(u)}; p.x += 1.6f * w * w; p.z += 1.1f * w * w; return p; };
  for (int j = 0; j <= NV; j++) for (int i = 0; i <= NU; i++) tail.pos.push_back(P(kTau * i / NU, float(j) / NV));
  for (int j = 0; j < NV; j++) for (int i = 0; i < NU; i++) { int a = j * (NU + 1) + i, b = a + 1, c = a + NU + 1; tail.tri.push_back({a, b, c + 1}); tail.tri.push_back({a, c + 1, c}); }
  std::vector<V3> lip; std::vector<float> lr; for (int i = 0; i < NU; i++) { lip.push_back(P(kTau * i / NU, 1)); lr.push_back(.42f + .06f * std::sin(7 * kTau * i / NU)); }
  tail.computeNormals(); for (int j = 0; j <= NV; j++) { V3 a = normalize(tail.nrm[j * (NU + 1)] + tail.nrm[j * (NU + 1) + NU]); tail.nrm[j * (NU + 1)] = tail.nrm[j * (NU + 1) + NU] = a; }
  m.append(tail); m.append(makeTube(lip, lr, 20, false, true)); return m;
}
static Mesh needleMesh() {
  std::vector<V2> pr; for (int i = 0; i <= 260; i++) { float z = 125.f * std::pow(i / 260.f, 2.2f); pr.push_back({needleRadius(z) - (i == 0 ? .012f : 0.f), z - (i == 0 ? .012f : 0.f)}); } pr[0] = {0, -.012f}; pr.insert(pr.begin() + 1, V2{.009f, -.008f});
  pr.push_back({0, 125}); return makeLathe(pr, 192);  // the shank ends inside the collet chuck, see rig13g.h
}

static V3 hangPoint() { return V3(0, 119.5f, 0); }  // where the pin vise that holds the thread sits, just inside the top of the frame
static Xf driveAxes(V3 origin) { const V3 a = -needleDir(), up = normalize(V3(0, 1, 0) - a * a.y); Xf m; m.x = cross(a, up); m.y = a; m.z = up; m.o = origin; return m; }
#include "rig13g.h"
static void studio(Scene& s) {  // a real balloon shoot: very large diffusion frames close to the subject, bright in the middle and falling away to nothing, so the skin shows long soft gradients and no hard shape
  static const std::shared_ptr<const Texture> scrim = [] { auto t = std::make_shared<Texture>(); t->w = t->h = 160; t->channels = 3; t->repeat = false; for (int j = 0; j < 160; j++) for (int i = 0; i < 160; i++) { const float x = (i + .5f) / 80 - 1, y = (j + .5f) / 80 - 1, r = std::pow(std::pow(std::fabs(x), 3.f) + std::pow(std::fabs(y), 3.f), 1.f / 3), v = smoothstep(1.f, .22f, r); for (int c = 0; c < 3; c++) t->data.push_back(v); } return t; }();
  const int card = s.texture(scrim); auto box = [&](V3 p, V3 at, float w, float h, V3 L) { s.softbox(p, at, w, h, L, 0.f).tex = card; };
  box({-350, 130, 250}, {0, 8, 0}, 720, 1150, V3(1.f, .985f, .96f) * 4.5f);       // key: camera left, front
  box({340, 90, -60}, {5, 8, 0}, 440, 1000, V3(1.f, .99f, .975f) * 3.2f);       // right side, a little behind
  box({-330, 60, -200}, {0, 5, 0}, 420, 700, V3(.95f, .97f, 1.f) * 1.9f);       // left edge, from behind, gentle
  box({30, 330, -260}, {0, 0, 0}, 640, 420, V3(1.f, .98f, .95f) * 8.5f);         // top back: separates cloud and ribbons from the black
  s.env.lobes.push_back({normalize(V3(.1f, -.9f, .45f)), V3(.30f), 36});         // white table bounce, too soft to show a shape
}
static Mat rubber() {  // stretched latex: clean, even colour under a satin skin. No pores, talc or blotches
  Mat m; m.name = "latex"; m.color = V3(1.f); m.thin = true; m.diffTrans = .26f; m.rough = .46f; m.ior = 1.52f; m.spec = .6f; m.coat = 1; m.coatRough = .18f; m.sheen = .10f; m.sheenColor = V3(1.f, .55f, .52f);
  m.add({.pat = Pat::Fbm, .size = V3(22.f), .octaves = 2, .bump = .035f, .seed = 3})                                                    // the faintest waviness, far wider than a pixel, so reflections are not ruler-straight
   .add({.pat = Pat::Fbm, .size = V3(20.f), .octaves = 1, .lo = -2.f, .hi = -1.f, .trans = .10f, .useW = true, .seed = 27});            // even: the thinnest skin lets a little powder colour through
  return m;
}

static void build(Scene& s, float t) {
  const char* e = std::getenv("POWDER_QUALITY"); gQuality = e ? std::atoi(e) : s.quality; const int q = quality(); s.selfMotion = true;
  const float tau = realMs(t), rate = t > kPop ? ratePerSecond(t) : 0.f; sim().need(tau); const Dust& D = *sim().D; const Look& lk = look();
  s.cam = camera(t);
  s.env.top = V3(.010f, .011f, .013f); s.env.horizon = V3(.004f); s.env.bottom = V3(.002f); s.env.bgCenter = s.env.bgEdge = V3(.0009f, .0009f, .0011f);  // even black: a gradient this dark would band in 8 bits
  s.env.bgPos = {.5f, .46f}; s.env.bgRadius = .85f;
  s.post.exposure = 0; s.post.contrast = 1.04f; s.post.bloom = .03f; s.post.bloomSize = .018f; s.post.vignette = .2f;
  studio(s);
  const Mat rub = rubber(); Mat in = rub; in.name = "latex inner, powder coated"; in.coat = .06f; in.coatRough = .5f; in.rough = .85f; in.spec = .3f; in.sheen = 0; in.detail.clear(); in.add({.pat = Pat::Fbm, .size = V3(.6f), .octaves = 3, .bump = .006f, .color = lk.deep, .colorMix = .10f, .seed = 8});
  Mat kn = rub; kn.name = "latex knot"; kn.color = V3(.44f, .0042f, .014f); kn.thin = false; kn.diffTrans = 0; kn.detail.clear(); kn.add({.pat = Pat::Fbm, .size = V3(1.6f, 3.2f, 1.6f), .octaves = 2, .bump = .02f, .seed = 11});
  const int mRub = s.mat(rub), mIn = s.mat(in), mKnot = s.mat(kn);
  latexMeshes(s, t, tau, rate, mRub, mIn);
  static const Mesh knot = knotMesh(), needle = needleMesh(); s.add(knot, mKnot);
  Mat st = metalMat(V3(.50f, .49f, .48f), .24f); st.name = "needle"; st.aniso = .3f;
  { Mesh n = needle; Xf x = move(needleTip(t)) * alignY(-needleDir()); V3 vel = (needleTip(t + .002f) - needleTip(t)) / .002f; s.add(std::move(n), s.mat(st), x); auto& o = s.objs.back().m; o.vel.assign(o.pos.size(), vel); }
  rig13g::add(s, t); labplate::add(s, t);
  { // two-ply cotton thread tied under the tail, held above by the pin vise
    Mat co = diffuseMat(V3(.62f, .58f, .52f), .8f); co.name = "thread"; co.sheen = .4f; const int mc = s.mat(co); std::vector<V3> c; for (int i = 0; i <= 90; i++) { float a = i / 90.f * kTau * 2.6f; c.push_back({1.72f * std::sin(a), 60.55f + .30f * i / 90.f * 2.6f, 1.72f * std::cos(a)}); }
    V3 l = c.back(); for (int i = 1; i <= 130; i++) { float u = i / 130.f; if (l.y + 130 * u > hangPoint().y - 6.9f) break; c.push_back({l.x * std::exp(-u * 9), l.y + 130 * u, l.z * std::exp(-u * 9)}); }
    for (int k = 0; k < 2; k++) { std::vector<V3> p; float arc = 0; for (size_t i = 0; i < c.size(); i++) for (int z = 0; z < 4; z++) { V3 a = c[i], b = c[std::min(i + 1, c.size() - 1)], d = b - a; if (length(d) < 1e-5f) continue; arc += length(d) / 4; V3 T, B; T = normalize(cross(d, V3(.3f, .1f, .9f))); B = normalize(cross(d, T)); float an = arc * 3.2f + k * kPi; p.push_back(a + d * (z / 4.f) + (T * std::cos(an) + B * std::sin(an)) * .13f); } s.curve(p, {.145f}, mc, 2); }
    Rng r(5); for (int i = 0; i < 90; i++) { V3 a = c[int(r.f() * r.f() * (c.size() - 1))]; std::vector<V3> p{a}; V3 d = r.dir(); for (int j = 0; j < 4; j++) { d = normalize(d + r.dir() * .5f); p.push_back(p.back() + d * .22f); } s.curve(p, {.010f}, mc, 2); }
  }
  // Dry powder clings together in crumbs: density varies in patches fixed to the powder itself, so they travel with it. Drawing only, the motion is untouched
  const float dry = smoothstep(.8f, 4.f, tau), csp = q > 1 ? (onGpu() ? .40f : .46f) : (q ? (onGpu() ? .5f : .66f) : .95f); const int ccx = int(kLatW / csp), ccy = int(kLatH / csp);  // the carrier lattice of Dust
  auto crumb = [&](const Grain& g) { const int id = int(g.id & 0x3fffffffu); V3 r{(id % ccx) * csp, (id / ccx % ccy) * csp, (id / ccx / ccy) * csp}; return mix(1.f, clampf(1.f + 1.5f * fbm(r * (1 / 2.6f), 3, .6f, 2.1f, 101) + .9f * noise(r * (1 / .9f), 102), .12f, 2.1f), dry); };
  // powder: volume
  const float span = std::max(1e-6f, float(D.now - D.t0)), mixT = clampf(float((tau - D.t0) / span)); std::vector<V3> pos(D.p.size()); chunks((int)pos.size(), 8192, [&](int a, int b) { for (int i = a; i < b; i++) pos[i] = mix(D.x0[i], D.p[i].x, mixT); });
  if (const float e = tentPowder(t, tau); e > 0) chunks((int)pos.size(), 8192, [&](int a, int b) { for (int i = a; i < b; i++) { const float w = tentShape(pos[i]); if (w > .001f) pos[i] += needleDir() * ((e + .4f * std::min(1.f, e)) * w * std::exp(-std::max(0.f, -Latex::core(pos[i], 0.f, nullptr)) / 16.f)); } });
  V3 lo(1e9f), hi(-1e9f), in0, in1; for (int c = 0; c < 3; c++) { std::vector<int> h(600, 0); int m = 0; for (size_t i = 0; i < pos.size(); i += 3) if (D.p[i].m > 0) { h[std::clamp(int(pos[i][c] + 300), 0, 599)]++; m++; } int cut = m / 9000, a = 0, b = 599, z = 0; while (z + h[a] <= cut) z += h[a++]; in0[c] = a - 300.f + float(cut - z) / h[a]; z = 0; while (z + h[b] <= cut) z += h[b--]; in1[c] = b - 299.f - float(cut - z) / h[b]; lo[c] = in0[c] - 2; hi[c] = in1[c] + 2; }
  // the lattice stays put in space and its spacing changes in small steps, so the cloud does not shimmer from frame to frame
  Volume V; const float cell = .34f * std::pow(1.05f, std::ceil(std::log(std::max(1.f, maxc(hi - lo) / (q > 1 ? 440 : q ? 320 : 170) / .34f)) / std::log(1.05f))); for (int c = 0; c < 3; c++) lo[c] = std::floor(lo[c] / (16 * cell)) * 16 * cell; V.nx = int((hi.x - lo.x) / cell) + 1; V.ny = int((hi.y - lo.y) / cell) + 1; V.nz = int((hi.z - lo.z) / cell) + 1; V.lo = lo; V.hi = lo + V3(V.nx, V.ny, V.nz) * cell; V.scatter.assign(size_t(V.nx) * V.ny * V.nz, 0);
  const float soft = 14.f * smoothstep(9.f, 34.f, tau);  // haze thins out before the lattice ends, single grains carry on past it
  { std::vector<Grain> tmp; tmp.reserve(D.p.size()); for (size_t i = 0; i < pos.size(); i++) if (D.p[i].m > 0) { float w = 1; if (soft > .1f) for (int c = 0; c < 3; c++) w *= smoothstep(0.f, soft, pos[i][c] - in0[c]) * smoothstep(0.f, soft, in1[c] - pos[i][c]); if (w < .002f) continue; tmp.push_back(D.p[i]); tmp.back().x = pos[i]; tmp.back().m *= w; }
    chunks((int)tmp.size(), 8192, [&](int a, int b) { for (int i = a; i < b; i++) tmp[i].m *= crumb(tmp[i]); }); const size_t Y = V.nx, Z = Y * V.ny; float* g = V.scatter.data();
    // every carrier is a small parcel of dust that widens as the cloud thins, so sparse haze stays smooth: a stack of grids, coarse parcels are subdivided up
    struct Lev { int x, y, z; float c; float* d; std::vector<float> own; }; std::vector<Lev> lev(5); for (int l = 0; l < 5; l++) { Lev& v = lev[l]; v.x = l ? (lev[l - 1].x + 1) / 2 + 1 : V.nx; v.y = l ? (lev[l - 1].y + 1) / 2 + 1 : V.ny; v.z = l ? (lev[l - 1].z + 1) / 2 + 1 : V.nz; v.c = cell * float(1 << l); if (l) { v.own.assign(size_t(v.x) * v.y * v.z, 0); v.d = v.own.data(); } else v.d = g; }
    auto splat = [&](Lev& v, float* d, V3 x, float m) { V3 u = (x - lo) / v.c - .5f; int i = int(floorf(u.x)), j = int(floorf(u.y)), k = int(floorf(u.z)); if (i < 0 || j < 0 || k < 0 || i > v.x - 2 || j > v.y - 2 || k > v.z - 2) return; float a = u.x - i, b = u.y - j, c = u.z - k; const size_t y = v.x, z = y * v.y, o = i + y * j + z * k; m /= v.c * v.c * v.c;
      for (int e = 0; e < 8; e++) d[o + (e & 1) + (e & 2 ? y : 0) + (e & 4 ? z : 0)] += m * (e & 1 ? a : 1 - a) * (e & 2 ? b : 1 - b) * (e & 4 ? c : 1 - c); };
    std::vector<float> rho(lev[2].own.size(), 0.f); Dust::slabs(tmp, lo.z, lev[2].c, lev[2].z, [&](const Grain& p) { splat(lev[2], rho.data(), p.x, p.m); });
    chunks((int)tmp.size(), 8192, [&](int a, int b) { const Lev& v = lev[2]; for (int i = a; i < b; i++) { V3 u = (tmp[i].x - lo) / v.c - .5f; int x = std::clamp(int(u.x), 0, v.x - 2), y = std::clamp(int(u.y), 0, v.y - 2), z = std::clamp(int(u.z), 0, v.z - 2); u = u - V3(x, y, z); float r = 0; for (int e = 0; e < 8; e++) r += rho[x + (e & 1) + size_t(v.x) * (y + (e >> 1 & 1) + size_t(v.y) * (z + (e >> 2)))] * clampf(e & 1 ? u.x : 1 - u.x) * clampf(e & 2 ? u.y : 1 - u.y) * clampf(e & 4 ? u.z : 1 - u.z);
      tmp[i].q = clampf(std::log2(mix(7.f, 1.1f, smoothstep(.004f, .09f, r)) * tmp[i].m / std::max(1e-12f, r * cell * cell * cell)) / 3.f, 0.f, 3.999f); } });  // q now holds the level
    for (int l = 0; l < 5; l++) Dust::slabs(tmp, lo.z, lev[l].c, lev[l].z, [&](const Grain& p) { float w = 1 - std::fabs(p.q - l); if (w > 0) splat(lev[l], lev[l].d, p.x, p.m * w); });
    for (int l = 3; l >= 0; l--) { Lev &f = lev[l], &c = lev[l + 1]; pfor(f.z, [&](int k) { const int cz = k / 2, nz = cz + ((k & 1) ? 1 : -1); for (int j = 0; j < f.y; j++) { const int cy = j / 2, ny = cy + ((j & 1) ? 1 : -1); const size_t y = c.x, z = y * c.y; const float *r[4]; float w[4]; int n = 0; for (int e = 0; e < 4; e++) { int yy = e & 1 ? ny : cy, zz = e & 2 ? nz : cz; if (yy < 0 || zz < 0 || yy >= c.y || zz >= c.z) continue; r[n] = c.d + y * yy + z * zz; w[n++] = (e & 1 ? .25f : .75f) * (e & 2 ? .25f : .75f); }
        float* o = f.d + size_t(f.x) * (j + size_t(f.y) * k); for (int i = 0; i < f.x; i++) { const int cx = i / 2, nx = std::clamp(cx + ((i & 1) ? 1 : -1), 0, c.x - 1); float s = 0; for (int e = 0; e < n; e++) s += w[e] * (.75f * r[e][cx] + .25f * r[e][nx]); o[i] += s; } } }, 2); }
    const float free = smoothstep(1.6f, 4.5f, tau), tent = tentPowder(t, tau);  // the taper follows the pushed-in surface: no powder outside the rubber
     if (free < 1) pfor(V.nz, [&](int k) { for (int j = 0; j < V.ny; j++) for (int i = 0; i < V.nx; i++) { float& d = g[i + Y * j + Z * k]; if (d <= 0) continue; V3 at = lo + (V3(i, j, k) + .5f) * cell; if (tent > 0) at -= needleDir() * ((tent + .4f * std::min(1.f, tent)) * tentShape(at)); const float dep = -Latex::core(at, tau, nullptr) - (t <= kPop ? .4f : 0.f); d *= mix(smoothstep(.5f * cell + .20f, 1.5f * cell + .24f, dep), 1.f, free); } }, 2);
    // thin haze scatters light once, where packed powder scatters it many times and deepens its colour: give both the pigment's hue
    const V3 al = scatterAlbedo(lk.powder, .35f), hue = V3(lk.powder.x / al.x, lk.powder.y / al.y, lk.powder.z / al.z), thinTint = mix(hue / maxc(hue), V3(1.f), .2f);
    { const Lev& c = lev[3]; V.tx = c.x; V.ty = c.y; V.tz = c.z; V.tint.resize(c.own.size()); const V3 hi3 = lo + V3(V.nx, V.ny, V.nz) * cell; pfor(c.z, [&](int k) { for (int j = 0; j < c.y; j++) for (int i = 0; i < c.x; i++) { V3 x = lo + (V3(i, j, k) + .5f) / V3(c.x, c.y, c.z) * (hi3 - lo), u = (x - lo) / lev[2].c - .5f; int a = std::clamp(int(u.x), 0, lev[2].x - 2), b = std::clamp(int(u.y), 0, lev[2].y - 2), d = std::clamp(int(u.z), 0, lev[2].z - 2); float r = 0; for (int e = 0; e < 8; e++) r += .125f * rho[a + (e & 1) + size_t(lev[2].x) * (b + (e >> 1 & 1) + size_t(lev[2].y) * (d + (e >> 2)))];
        V.tint[i + size_t(c.x) * (j + size_t(c.y) * k)] = mix(thinTint, V3(1.f), smoothstep(.03f, .8f, r)); } }, 2); }
    for (float& d : V.scatter) d = std::min(d, 1.6f); }
  V.scatterScale = mix(3.4f, 2.2f, smoothstep(6.f, 45.f, tau)); V.g = .35f; V.albedo = scatterAlbedo(lk.powder, V.g); s.volumes.push_back(std::move(V));
  // powder: individual grains
  Mat gm = diffuseMat(V3(1.f), .9f); gm.name = "powder grain"; gm.spec = .25f; gm.add({.pat = Pat::Fbm, .size = V3(.05f), .octaves = 3, .bump = .008f, .seed = 2}); const int mg = s.mat(gm); const float keep = q > 1 ? .62f : .8f;
  std::vector<int> pick; pick.reserve(D.p.size()); for (size_t i = 0; i < D.p.size(); i++) if (D.p[i].m <= 0 || (hash1(D.p[i].id, 40) < keep * smoothstep(.5f, 2.4f, tau))) pick.push_back(int(i));
  if (t <= kPop) pick.clear();  // sealed skin: nothing of the powder can be seen until it is cut
  // crumbs: some carriers near the visible face of the body are drawn as small irregular lumps. They fade in by size, never by popping
  std::vector<float> rad(pick.size()); chunks((int)pick.size(), 8192, [&](int a, int b) { for (int k = a; k < b; k++) rad[k] = D.p[pick[k]].r * (D.p[pick[k]].m > 0 ? .9f : 1.f); });
  if (dry > 0) {
    const Volume& B = s.volumes.back(); auto dens = [&](V3 x) { V3 u = (x - B.lo) / (B.hi - B.lo) * V3(float(B.nx), float(B.ny), float(B.nz)) - .5f; int i = int(floorf(u.x)), j = int(floorf(u.y)), k = int(floorf(u.z)); if (i < 0 || j < 0 || k < 0 || i > B.nx - 2 || j > B.ny - 2 || k > B.nz - 2) return 0.f; u = u - V3(i, j, k); float r = 0; for (int e = 0; e < 8; e++) r += B.scatter[i + (e & 1) + size_t(B.nx) * (j + (e >> 1 & 1) + size_t(B.ny) * (k + (e >> 2)))] * (e & 1 ? u.x : 1 - u.x) * (e & 2 ? u.y : 1 - u.y) * (e & 4 ? u.z : 1 - u.z); return r; };
    const float share = std::min(.8f, 1.5f * csp * csp * csp); std::vector<float> lump(D.p.size(), 0.f);
    chunks((int)D.p.size(), 8192, [&](int a, int b) { for (int i = a; i < b; i++) { const Grain& g = D.p[i]; if (g.m <= 0 || hash1(g.id, 46) > share) continue; const float here = dens(pos[i]); if (here < .015f) continue; const V3 to = normalize(s.cam.pos - pos[i]); float od = 0; for (int e = 0; e < 6 && od < 5; e++) od += dens(pos[i] + to * (.35f + .7f * e)) * B.scatterScale * .7f; lump[i] = (.12f + .40f * std::pow(hash1(g.id, 47), 3.f)) * dry * smoothstep(4.5f, 1.5f, od) * smoothstep(.015f, .10f, here); } });
    std::vector<int> at(D.p.size(), -1); for (size_t k = 0; k < pick.size(); k++) at[pick[k]] = int(k);
    for (size_t i = 0; i < lump.size(); i++) if (lump[i] > .03f) { if (at[i] >= 0) rad[at[i]] = std::max(rad[at[i]], lump[i]); else { pick.push_back(int(i)); rad.push_back(lump[i]); } }
  }
  // anything large enough on screen to show its outline becomes an irregular granule instead of a sphere
  const V3 cz = normalize(s.cam.target - s.cam.pos); const float pix = 2 * std::tan(s.cam.vfov * kPi / 360) / 1440.f; const auto& gmesh = grainMeshes(); const float minPx = q > 1 ? 1.6f : 2.2f; const int maxInst = q > 1 ? 220000 : 60000;
  auto pixels = [&](V3 p, float r) { V3 d = p - s.cam.pos; float z = dot(d, cz); if (z < 1) return 0.f; if (length(d - cz * z) > z * .19f * 1.9f + 1.f) return 0.f; return r / (z * pix); };
  std::vector<uint8_t> big(pick.size(), 0); std::atomic<int> count{0}; float lim = minPx;
  for (int tries = 0; tries < 6; tries++, lim *= 1.35f) { count = 0; chunks((int)pick.size(), 8192, [&](int a, int b) { int c = 0; for (int k = a; k < b; k++) { big[k] = pixels(pos[pick[k]], rad[k]) > lim; c += big[k]; } count += c; }); if (count <= maxInst) break; }
  std::vector<int> slot(pick.size()); int nb = 0, ni = 0; for (size_t k = 0; k < pick.size(); k++) slot[k] = big[k] ? ni++ : nb++;
  const size_t b0 = s.balls.size(), i0 = s.insts.size(); s.balls.resize(b0 + nb); s.insts.resize(i0 + ni);
  chunks((int)pick.size(), 4096, [&](int a, int b) { for (int k = a; k < b; k++) { const Grain& g = D.p[pick[k]]; float u = hash1(g.id, 41), w = hash1(g.id, 42); V3 c = u < .4f ? mix(lk.powder, lk.deep, u * 2.2f) : mix(lk.powder, lk.light, (u - .4f) * 1.2f); c *= .86f + .2f * w; const V3 x = pos[pick[k]], vel = (g.x - D.x0[pick[k]]) * (rate / span);
    if (!big[k]) { s.balls[b0 + slot[k]] = Ball{x, rad[k], c, 1, mg, g.id, vel}; continue; }
    V3 ax = hash3(g.id, 43) * 2.f - 1.f; Xf m = move(x) * rotate(length2(ax) < 1e-4f ? V3(0, 1, 0) : ax, kTau * hash1(g.id, 44) + tau * (hash1(g.id, 45) - .5f) * .5f) * scale(rad[k] * 1.12f); s.insts[i0 + slot[k]] = Inst{gmesh[g.id % gmesh.size()], mg, m, c, 1, 0, g.id, vel}; } });
}
}  // namespace powder

void build_powder(Scene& s, float t) { std::lock_guard<std::mutex> l(powder::gLock); powder::build(s, t); }
