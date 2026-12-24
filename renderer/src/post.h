// Develops a linear scene-referred frame into display-encoded sRGB, 16 bits per channel. CPU only, thread-safe.
// Order: exposure + gain, lens bloom, vignette, saturation, contrast about mid-grey, filmic curve, sRGB encoding.
// Every step maps neutral to neutral exactly, and nothing is thresholded or keyed, so grades animate smoothly.
#pragma once
#include "scene_api.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace postfx {

constexpr float kGrey = .18f, kCap = 65504.f;
// Filmic curve y = a / (a + s), a = x^1.5 + kToe x: nearly straight in the middle of a log plot, a shoulder that
// approaches white without ever reaching it, and a toe that turns linear so the darkest colours keep their hue and
// separation. Mid-grey lands on kGreyOut (display linear).
constexpr float kToe = .04f, kGreyOut = .26f;

inline float finite(float v, float def, float lo, float hi) {  // bit test, so it survives -ffast-math
  return (std::bit_cast<uint32_t>(v) & 0x7f800000u) == 0x7f800000u ? def : std::clamp(v, lo, hi);
}
// Clamp for 0 <= lo <= hi, done on the bits: negatives go to lo, +inf/NaN to hi, and loops vectorise with any flags.
inline float clampPos(float v, float lo, float hi) {
  const int32_t a = std::bit_cast<int32_t>(lo), b = std::bit_cast<int32_t>(hi); int32_t i = std::bit_cast<int32_t>(v);
  i = i > a ? i : a; return std::bit_cast<float>(i < b ? i : b);
}
// Branch-free and accurate to about 1e-6 relative, so loops over them vectorise. x > 0 and normal.
inline float log2Fast(float x) {
  int32_t i = std::bit_cast<int32_t>(x) - 0x3f3504f3, e = i >> 23;
  float m = std::bit_cast<float>((i & 0x007fffff) + 0x3f3504f3), t = (m - 1) / (m + 1), q = t * t;  // m in sqrt(1/2)..sqrt(2)
  return float(e) + t * (2.885390082f + q * (.961796694f + q * (.577078016f + q * (.412198583f + q * .3205989f))));
}
inline float exp2Fast(float x) {  // -126 <= x <= 126
  int32_t n = int32_t(x + 256.5f) - 256; float f = x - float(n);  // f in -.5...5
  float r = 1 + f * (.693147181f + f * (.240226507f + f * (.0555041087f + f * (.00961812911f + f * (.00133335581f + f * .000154035304f)))));
  return r * std::bit_cast<float>((n + 127) << 23);
}
inline float sqrtFast(float x) {  // Newton from a bit estimate, full float precision; std::sqrt only vectorises without errno
  float y = std::bit_cast<float>(0x5f375a86 - (std::bit_cast<int32_t>(x) >> 1)), h = .5f * x;
  y *= 1.5f - h * y * y; y *= 1.5f - h * y * y; y *= 1.5f - h * y * y; return x * y;
}
inline float shoulder(float x) { return x * (sqrtFast(x) + kToe); }
inline float filmic(float x, float s) { float a = shoulder(x); return a / (a + s); }
inline float encode(float v) {  // sRGB, clipped to 0..1
  v = clampPos(v, 1e-30f, 1); const float hi = 1.055f * exp2Fast(log2Fast(v) * (1 / 2.4f)) - .055f, lo = v * 12.92f;
  return clampPos(v <= .0031308f ? lo : hi, 0, 1);
}

inline int mirror(int i, int n) { const int m = 2 * n; i %= m; if (i < 0) i += m; return i < n ? i : m - 1 - i; }

// One source row -> planar rgb with exposure and gain applied. Negatives become 0. Non-finite pixels take the mean of
// their finite neighbours, so one bad sample can never bloom over the frame.
inline void loadRow(const float* rgba, int w, int h, int y, V3 k, float* r, float* g, float* b) {
  const float* s = rgba + size_t(y) * size_t(w) * 4; int bad = 0;
  auto inf = [](float v) { return int((std::bit_cast<uint32_t>(v) & 0x7f800000u) == 0x7f800000u); };
  auto fit = [](float v) { return clampPos(v, 0, kCap); };
  for (int x = 0; x < w; x++) {
    float R = s[4 * x], G = s[4 * x + 1], B = s[4 * x + 2]; bad |= inf(R) | inf(G) | inf(B);
    r[x] = fit(R * k.x); g[x] = fit(G * k.y); b[x] = fit(B * k.z);
  }
  if (!bad) return;
  for (int x = 0; x < w; x++) {
    if (!(inf(s[4 * x]) | inf(s[4 * x + 1]) | inf(s[4 * x + 2]))) continue;
    float a[3] = {0, 0, 0}; int n = 0;
    for (int j = std::max(0, y - 1); j <= std::min(h - 1, y + 1); j++) for (int i = std::max(0, x - 1); i <= std::min(w - 1, x + 1); i++) {
      const float* q = rgba + (size_t(j) * size_t(w) + size_t(i)) * 4; if (inf(q[0]) | inf(q[1]) | inf(q[2])) continue;
      a[0] += fit(q[0] * k.x); a[1] += fit(q[1] * k.y); a[2] += fit(q[2] * k.z); n++;
    }
    const float t = n ? 1.f / float(n) : 0.f; r[x] = a[0] * t; g[x] = a[1] * t; b[x] = a[2] * t;
  }
}

struct Image { int w = 0, h = 0; std::vector<float> px; void size(int W, int H) { w = W; h = H; px.assign(size_t(W) * size_t(H) * 4, 0.f); } };  // rgb + pad
inline void rows(int n, int w, const std::function<void(int)>& fn) { parallelFor(n, fn, std::max(1, 16384 / std::max(1, w))); }

// Cubic B-spline interpolation by an integer factor: C2 smooth, keeps constants and, with mirrored edges, the sum.
// Its transpose is used to reduce. That pair is blind to where a highlight sits on the coarse grid, so halos glide with
// moving highlights instead of stepping from cell to cell.
struct Spline {
  std::vector<int> i; std::vector<float> c;  // 4 indices and 4 weights per output sample
  Spline(int n, int m, int src) : i(size_t(n) * 4), c(size_t(n) * 4) {
    for (int x = 0; x < n; x++) {
      const float f = (float(x % m) + .5f) / float(m) - .5f; const int b = x / m + (f < 0 ? -1 : 0); const float t = f < 0 ? f + 1 : f, u = 1 - t;
      const float k[4] = {u * u * u / 6, (4 - 6 * t * t + 3 * t * t * t) / 6, (4 - 6 * u * u + 3 * u * u * u) / 6, t * t * t / 6};
      for (int j = 0; j < 4; j++) { i[size_t(x) * 4 + size_t(j)] = mirror(b - 1 + j, src); c[size_t(x) * 4 + size_t(j)] = k[j]; }
    }
  }
};
inline void blendRows(const Image& s, const Spline& v, int y, float* out) {
  const float *a[4], *c = &v.c[size_t(y) * 4]; for (int j = 0; j < 4; j++) a[j] = &s.px[size_t(v.i[size_t(y) * 4 + size_t(j)]) * size_t(s.w) * 4];
  for (int x = 0, n = s.w * 4; x < n; x++) out[x] = a[0][x] * c[0] + a[1][x] * c[1] + a[2][x] * c[2] + a[3][x] * c[3];
}

// out = transpose(v) * src / m^2, src given row by row through row(y, buffer of w * 4 floats)
template <class Row> inline void reduce(int w, int h, int m, Row&& row, Image& out) {
  const int W = w / m, H = h / m; const Spline sx(w, m, W), sy(h, m, H); Image mid; mid.size(W, h); out.size(W, H);
  rows(h, w, [&](int y) {
    std::vector<float> buf(size_t(w) * 4); const float* a = row(y, buf.data()); float* q = &mid.px[size_t(y) * size_t(W) * 4]; const float t = 1.f / float(m * m);
    for (int x = 0; x < w; x++) for (int k = 0; k < 4; k++) {
      float* p = q + 4 * sx.i[size_t(x) * 4 + size_t(k)]; const float c = sx.c[size_t(x) * 4 + size_t(k)] * t; for (int n = 0; n < 4; n++) p[n] += a[4 * x + n] * c;
    }
  });
  std::vector<std::vector<std::pair<int, float>>> from(static_cast<size_t>(H));
  for (int y = 0; y < h; y++) for (int k = 0; k < 4; k++) from[size_t(sy.i[size_t(y) * 4 + size_t(k)])].push_back({y, sy.c[size_t(y) * 4 + size_t(k)]});
  rows(H, W * 4 * m, [&](int y) {
    float* q = &out.px[size_t(y) * size_t(W) * 4];
    for (auto [sy0, c] : from[size_t(y)]) { const float* a = &mid.px[size_t(sy0) * size_t(W) * 4]; for (int x = 0, n = W * 4; x < n; x++) q[x] += a[x] * c; }
  });
}

inline void gaussian(Image& im, Image& tmp, float sigma) {
  if (sigma < .05f) return;
  const int R = std::max(1, int(std::ceil(3.6f * sigma))); std::vector<float> k(size_t(R) + 1); float sum = 0;
  for (int i = 0; i <= R; i++) { const float q = 1 / (sigma * 1.41421356f); k[size_t(i)] = .5f * (std::erf((float(i) + .5f) * q) - std::erf((float(i) - .5f) * q)); sum += (i ? 2 : 1) * k[size_t(i)]; }
  for (float& v : k) v /= sum;
  tmp.size(im.w, im.h); const int w = im.w, h = im.h;
  rows(h, w, [&](int y) {
    std::vector<float> pad(size_t(w + 2 * R) * 4); const float* s = &im.px[size_t(y) * size_t(w) * 4]; float* d = &tmp.px[size_t(y) * size_t(w) * 4];
    for (int x = -R; x < w + R; x++) { const float* q = s + 4 * mirror(x, w); for (int c = 0; c < 4; c++) pad[size_t(x + R) * 4 + size_t(c)] = q[c]; }
    const float* p = pad.data() + 4 * R; const int n = 4 * w;
    for (int x = 0; x < n; x++) d[x] = p[x] * k[0];
    for (int i = 1; i <= R; i++) { const float *a = p - 4 * i, *b = p + 4 * i, q = k[size_t(i)]; for (int x = 0; x < n; x++) d[x] += (a[x] + b[x]) * q; }
  });
  rows(h, w, [&](int y) {
    float* d = &im.px[size_t(y) * size_t(w) * 4]; const int n = 4 * w;
    for (int i = 0; i <= R; i++) {
      const float *a = &tmp.px[size_t(mirror(y - i, h)) * size_t(w) * 4], *b = &tmp.px[size_t(mirror(y + i, h)) * size_t(w) * 4], q = i ? k[size_t(i)] : .5f * k[0];
      if (!i) for (int x = 0; x < n; x++) d[x] = (a[x] + b[x]) * q; else for (int x = 0; x < n; x++) d[x] += (a[x] + b[x]) * q;
    }
  });
}

// Lens scatter: a tight core and two progressively wider, fainter skirts. Weights sum to 1 and every filter is symmetric
// with mirrored edges, so light only moves: a flat field stays flat and the frame total is kept.
struct Bloom {
  Image im; int d = 0;  // result at 1/d resolution, d = 0 means off
  Bloom(const float* rgba, int w, int h, V3 gain, float radius) {
    struct Lobe { float weight, sigma; int d; } lobe[3] = {{.62f, .5f, 1}, {.26f, 1.3f, 1}, {.12f, 3.6f, 1}};
    const float widest = 2.f * float(std::max(w, h));  // already uniform under mirroring
    if (!(radius > .05f)) return;
    const int most = std::min(64, (w | h) & -(w | h));  // reduce only by factors that divide the frame, which keeps the sum exact
    for (auto& l : lobe) { l.sigma = std::min(l.sigma * radius, widest); while (l.d < most && l.sigma >= 4.f * float(l.d)) l.d *= 2; }
    Image level[3], tmp;
    for (int j = 0; j < 3; j++) {
      const int D = lobe[j].d; Image& o = level[j];
      if (j && D == lobe[j - 1].d) { o = level[j - 1]; continue; }
      if (j) { const Image& f = level[j - 1]; reduce(f.w, f.h, D / lobe[j - 1].d, [&](int y, float*) { return &f.px[size_t(y) * size_t(f.w) * 4]; }, o); continue; }
      auto load = [&](int y, float* q) {
        std::vector<float> t(size_t(w) * 3); float *r = t.data(), *g = r + w, *b = g + w; loadRow(rgba, w, h, y, gain, r, g, b);
        for (int x = 0; x < w; x++) { q[4 * x] = r[x]; q[4 * x + 1] = g[x]; q[4 * x + 2] = b[x]; q[4 * x + 3] = 0; }
        return q;
      };
      if (D > 1) { reduce(w, h, D, load, o); continue; }
      o.size(w, h); rows(h, w, [&](int y) { load(y, &o.px[size_t(y) * size_t(w) * 4]); });
    }
    // widest first; each result is interpolated up to the next finer grid and added there
    for (int j = 2; j >= 0; j--) {
      const float D = float(lobe[j].d); float var = sq(lobe[j].sigma);  // less what resampling itself blurs
      for (int i = j, last = 0; i >= 0; i--) if (lobe[i].d != last) { last = lobe[i].d; if (last > 1) var -= float(last) * float(last) * (2 / 3.f); }
      gaussian(level[j], tmp, std::sqrt(std::max(var, 0.f)) / D);
      for (float& v : level[j].px) v *= lobe[j].weight;
      if (j == 2) continue;
      Image &o = level[j], &s = level[j + 1]; const int m = lobe[j + 1].d / lobe[j].d;
      if (m == 1) { for (size_t i = 0; i < o.px.size(); i++) o.px[i] += s.px[i]; continue; }
      const Spline sx(o.w, m, s.w), sy(o.h, m, s.h);
      rows(o.h, o.w, [&](int y) {
        std::vector<float> t(size_t(s.w) * 4); blendRows(s, sy, y, t.data()); float* q = &o.px[size_t(y) * size_t(o.w) * 4];
        for (int x = 0; x < o.w; x++) for (int k = 0; k < 4; k++) { const float *p = &t[size_t(sx.i[size_t(x) * 4 + size_t(k)]) * 4], c = sx.c[size_t(x) * 4 + size_t(k)]; for (int n = 0; n < 4; n++) q[4 * x + n] += p[n] * c; }
      });
    }
    im = std::move(level[0]); d = lobe[0].d;
  }
};

struct Grade {
  float sat, contrast, s; bool filmicOn;
  // N pixels at a time, planar, in place. Fixed-size loops vectorise at plain -O2 as well.
  static constexpr int N = 64;
  void apply(float* __restrict r, float* __restrict g, float* __restrict b) const {
    if (sat != 1.f) {
      // Luminance-preserving. Boosts ease off as a colour nears the gamut edge, so no channel is pushed below zero.
      const float k0 = std::min(sat, 1.f), k1 = std::max(sat, 1.f);
      for (int i = 0; i < N; i++) {
        const float l = .2126f * r[i] + .7152f * g[i] + .0722f * b[i]; float m = r[i] < g[i] ? r[i] : g[i]; m = m < b[i] ? m : b[i];
        const float a = (l - m) / (l + 1e-20f), k = k0 * k1 / (1 + (k1 - 1) * (a > 0.f ? a : 0.f));
        const float R = l + (r[i] - l) * k, G = l + (g[i] - l) * k, B = l + (b[i] - l) * k;
        r[i] = R > 0.f ? R : 0.f; g[i] = G > 0.f ? G : 0.f; b[i] = B > 0.f ? B : 0.f;
      }
    }
    if (contrast != 1.f) {
      const float lo = std::exp2(std::max(-120 / contrast, -120.f)), hi = std::exp2(std::min(30 / contrast, 120.f));  // keeps the power in float range
      for (float* p : {r, g, b}) for (int i = 0; i < N; i++) p[i] = kGrey * exp2Fast(contrast * log2Fast(clampPos(p[i] * (1 / kGrey), lo, hi)));
    }
    if (filmicOn) {
      // Film-like colour: channels go through the curve separately, which rolls bright colours towards white. Three
      // corrections keep it photographic. Very bright light first leaks a little into the other channels, so even a pure
      // primary softens to a pale tint rather than a flat neon patch. The original hue is then partly restored, less so near
      // white, where flames should pass through yellow. Below the shoulder part of the original channel ratio is kept, so
      // deep colours stay deep.
      for (int i = 0; i < N; i++) {
        float R = r[i], G = g[i], B = b[i]; float hi = R > G ? R : G; hi = hi > B ? hi : B; float lo = R < G ? R : G; lo = lo < B ? lo : B;
        const float leak = .12f * hi / (hi + 5), inv = 1 / (hi - lo + 1e-20f), n = 1 / (hi + 1e-20f);
        const float hr = (R - lo) * inv, hg = (G - lo) * inv, hb = (B - lo) * inv;  // hue: 0 at the least, 1 at the greatest channel
        R += (hi - R) * leak; G += (hi - G) * leak; B += (hi - B) * leak; lo += (hi - lo) * leak;
        const float top = filmic(hi, s), bot = filmic(lo, s), keep = .25f * (1 - top) * (1 - top), hueK = .4f - .3f * top * top;
        const float fr = filmic(R, s), fg = filmic(G, s), fb = filmic(B, s);
        auto mixUp = [&](float f, float hue, float c) { f += (bot + (top - bot) * hue - f) * hueK; return f + (top * (c * n) - f) * keep; };
        r[i] = mixUp(fr, hr, R); g[i] = mixUp(fg, hg, G); b[i] = mixUp(fb, hb, B);
      }
    }
    for (float* p : {r, g, b}) for (int i = 0; i < N; i++) p[i] = encode(p[i]);
  }
};

}  // namespace postfx

// rgba: 4 floats per pixel, linear, top row first (alpha is ignored). rgb16: 3 uint16 per pixel, sRGB encoded.
// Adds no grain, dither or noise: values are rounded to the nearest of 65536 levels, so seed has no effect.
// Bloom is the only spatial filter: the sharp image keeps weight 1 - bloom, and bloom = 0 touches no neighbours.
inline void develop(const Post& p, int w, int h, const float* rgba, uint16_t* rgb16, [[maybe_unused]] uint32_t seed) {
  using namespace postfx;
  if (w <= 0 || h <= 0 || !rgba || !rgb16) return;
  const float ev = std::exp2(finite(p.exposure, 0, -40, 40));
  const V3 gain{finite(p.gain.x, 1, 0, 1e6f) * ev, finite(p.gain.y, 1, 0, 1e6f) * ev, finite(p.gain.z, 1, 0, 1e6f) * ev};
  const float mixB = finite(p.bloom, 0, 0, 1), vig = finite(p.vignette, 0, 0, .99f);
  const Grade grade{finite(p.saturation, 1, 0, 8), finite(p.contrast, 1, .01f, 8), shoulder(kGrey) * (1 / kGreyOut - 1), p.filmic};
  const Bloom bl(rgba, w, h, gain, mixB > 0 ? finite(p.bloomSize, 0, 0, 1) * float(h) : 0.f);
  const Spline sx(bl.d > 1 ? w : 0, std::max(1, bl.d), std::max(1, bl.im.w)), sy(bl.d > 1 ? h : 0, std::max(1, bl.d), std::max(1, bl.im.h));
  const float vk = 1 / std::sqrt(1 - vig) - 1, vn = 4.f / (float(w) * float(w) + float(h) * float(h));  // cos^4-like, 1 - vignette in the corners
  constexpr int N = Grade::N; const int W = (w + N - 1) / N * N;
  parallelFor(h, [&](int y) {
    static thread_local std::vector<float> buf; buf.resize(size_t(W) * 3 + size_t(bl.im.w) * 4); float *r = buf.data(), *g = r + W, *b = g + W, *t = b + W;
    std::fill(r, t, 0.f); loadRow(rgba, w, h, y, gain, r, g, b);
    if (bl.d) {
      const float a = 1 - mixB; const float* s = t;
      if (bl.d > 1) blendRows(bl.im, sy, y, t); else s = &bl.im.px[size_t(y) * size_t(w) * 4];
      for (int x = 0; x < w; x++) {
        float q[4] = {0, 0, 0, 0};
        if (bl.d == 1) for (int n = 0; n < 4; n++) q[n] = s[4 * x + n];
        else for (int k = 0; k < 4; k++) { const float *z = s + 4 * sx.i[size_t(x) * 4 + size_t(k)], c = sx.c[size_t(x) * 4 + size_t(k)]; for (int n = 0; n < 4; n++) q[n] += z[n] * c; }
        r[x] = r[x] * a + q[0] * mixB; g[x] = g[x] * a + q[1] * mixB; b[x] = b[x] * a + q[2] * mixB;
      }
    }
    if (vig > 0) {
      const float dy = float(y) + .5f - .5f * float(h);
      for (int x = 0; x < w; x++) { const float dx = float(x) + .5f - .5f * float(w), q = 1 / (1 + vk * vn * (dx * dx + dy * dy)), v = q * q; r[x] *= v; g[x] *= v; b[x] *= v; }
    }
    for (int x = 0; x < W; x += N) grade.apply(r + x, g + x, b + x);
    uint16_t* o = rgb16 + size_t(y) * size_t(w) * 3;
    auto q = [](float v) { return uint16_t(int(v * 65535.f + .5f)); };  // encode() gives 0..1
    for (int x = 0; x < w; x++) { o[3 * x] = q(r[x]); o[3 * x + 1] = q(g[x]); o[3 * x + 2] = q(b[x]); }
  }, 8);
}
