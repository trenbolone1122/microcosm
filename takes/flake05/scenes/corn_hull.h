// Shot 04 - POPCORN: the raw kernel and its hull. Kernel frame, mm: +Y crown, -Y tip, X broad, Z thin, germ dent on +Z.
#pragma once
#include "corn_types.h"
#include <array>
#include <map>
namespace corn {
struct Starch; template <class St> Surf starchAt(float grow, V3 dir) { St s; s.grow = grow; return surface(s, dir); }  // both live in corn_starch.h, which every scene includes after this
// ---- raw kernel shape ------------------------------------------------------------------------------------------------
constexpr float K_TOP = 4.12f, K_TIP = -4.10f, K_COLLAR = -2.92f;  // crown, blunt tip end, and where the skin ends over the tip cap
namespace hull {
// half width squared and half depth squared of the body, measured off the footage, against height
inline float profile(const float* v, float y) {
  static const float Y[13] = {-3.30f, -2.92f, -2.20f, -1.45f, -.80f, -.10f, .60f, 1.25f, 1.95f, 2.70f, 3.30f, 3.78f, 4.12f};
  int i = 0; while (i < 11 && y > Y[i + 1]) i++;
  auto m = [&](int k) { return k <= 0 ? (v[1] - v[0]) / (Y[1] - Y[0]) : k >= 12 ? (v[12] - v[11]) / (Y[12] - Y[11]) : ((v[k + 1] - v[k]) / (Y[k + 1] - Y[k]) * (Y[k] - Y[k - 1]) + (v[k] - v[k - 1]) / (Y[k] - Y[k - 1]) * (Y[k + 1] - Y[k])) / (Y[k + 1] - Y[k - 1]); };
  float h = Y[i + 1] - Y[i], t = clampf((y - Y[i]) / h), t2 = t * t, t3 = t2 * t;
  return (2 * t3 - 3 * t2 + 1) * v[i] + (t3 - 2 * t2 + t) * h * m(i) + (3 * t2 - 2 * t3) * v[i + 1] + (t3 - t2) * h * m(i + 1);
}
inline constexpr float W[13] = {1.02f, 1.96f, 4.28f, 5.95f, 7.13f, 8.12f, 8.82f, 8.94f, 8.32f, 6.50f, 4.54f, 2.02f, 0}, D[13] = {.86f, 1.41f, 2.78f, 3.63f, 4.20f, 4.75f, 5.12f, 5.18f, 4.83f, 3.78f, 2.66f, 1.20f, 0};
inline float profile_w(float y) { return profile(W, y); }
inline float profile_d(float y) { return profile(D, y); }
inline float collarY(V3 p) { return K_COLLAR + .17f * p.x + .05f * p.z + .11f * noise(p * 1.1f, 403) + .05f * noise(p * 3.1f, 407); }  // the skin ends on a slant, not on a ring
inline float field(V3 p) {  // < 0 inside the smooth kernel
  float w = profile(W, p.y), d = profile(D, p.y), cy = collarY(p), tip = smoothstep(cy + .05f, cy - .16f, p.y);
  if (tip > 0) { float e = clampf((K_COLLAR - p.y) / (K_COLLAR - K_TIP)), r = 1 - std::pow(clampf((e - .72f) / .28f), 2.6f); float c = 1.30f - 1.25f * e + .30f * e * e; w = mix(w, sq(c) * r, tip); d = mix(d, sq(c * .84f) * r, tip); }
  if (w < 1e-5f || d < 1e-5f) return 1;
  float x = p.x - .13f * std::sin((p.y + 1.f) * .5f) + .10f * tip, z = p.z + .025f * p.y; float a = x * x / w, b = z * z / d;
  return std::pow(std::pow(a, 1.09f) + std::pow(b, 1.09f), .4587f) - 1;
}
}  // namespace hull
inline float kernelRadius(V3 dir) {  // centre to outer hull surface along unit dir
  float lo = .5f, hi = 5.f; for (int i = 0; i < 17; i++) { float m = .5f * (lo + hi); (hull::field(dir * m) < 0 ? lo : hi) = m; }
  float r = .5f * (lo + hi); V3 p = dir * r;
  float cy = hull::collarY(p), body = smoothstep(cy, cy + 1.1f, p.y), front = smoothstep(.1f, .85f, dir.z), tip = smoothstep(cy + .02f, cy - .14f, p.y);
  float g = sq(p.x / (1.05f + .16f * (p.y + 1.f))) + sq((p.y + .55f) / 2.1f);                            // germ dent: long shallow trough with a faint raised rim
  r -= front * body * (.24f * std::exp(-1.3f * g) - .045f * std::exp(-2.f * sq(g - 1.8f)));
  r -= .10f * std::exp(-sq(p.x + .4f) / 1.2f - sq(p.z - .15f) / .5f) * smoothstep(2.5f, 3.8f, p.y);       // shallow crown dimple, off centre
  r += body * (.070f * noise(p * .38f + 3.1f, 401) + .034f * noise(p * .9f, 402));                       // no outline is a clean curve
  if (p.y < cy + .5f) {                                                                            // skin ends in a wavy lip over a crumbly, broken tip cap
    float lip = smoothstep(cy + .30f, cy + .05f, p.y) * (1 - tip); r += .045f * lip * (1 + noise(p * 2.2f, 404));
    r += tip * (.13f * noise(V3(p.x * 1.6f, p.y * .8f, p.z * 1.6f), 405) + .07f * noise(V3(p.x * 4.f, p.y * 1.7f, p.z * 4.f), 406));
  }
  return r;
}
inline float kernelSdf(V3 p) { float l = length(p); return l < 1e-4f ? -2.f : (l - kernelRadius(p / l)) * .8f; }  // negative inside

// ---- skin -------------------------------------------------------------------------------------------------------------
namespace hull {
inline V3 streakTex(V3 p) {  // rest coordinates in which lengthwise streaks run into the tip and crown as on the real skin
  float w = std::sqrt(std::max(.35f, profile_w(p.y))), d = std::sqrt(std::max(.2f, profile_d(p.y))); return {p.x / w * 3.4f, p.y, p.z / d * 2.6f};
}
struct Skin { V3 col; float rough; };
inline Skin skinAt(V3 p, float heat) {  // p: point on the closed hull. Cream base, amber body, deep crown; browner as it heats
  float side = .55f * noise(p * .33f, 411) + .22f * noise(p * .95f, 412), y = p.y + side + .16f * p.x;
  V3 st = streakTex(p); float lines = .6f * noise(V3(st.x * 3.1f, st.y * .16f, st.z * 3.1f), 413) + .4f * noise(V3(st.x * 8.5f, st.y * .30f, st.z * 8.5f), 414);
  y += .55f * lines;
  const V3 cream = mix(srgb(.965f, .860f, .640f), srgb(.950f, .750f, .470f), heat), amber = mix(srgb(.945f, .690f, .255f), srgb(.900f, .560f, .160f), heat), crown = mix(srgb(.845f, .440f, .090f), srgb(.520f, .185f, .050f), heat);
  V3 c = mix(cream, amber, smoothstep(-2.6f, .7f, y)); c = mix(c, crown, smoothstep(.5f, 3.5f, y + .5f * heat));
  c = c * (1 + .16f * lines); float rough = .40f + .05f * noise(p * 1.7f, 415);
  float cy = collarY(p), tip = smoothstep(cy + .05f, cy - .06f, p.y);  // dry, crumbly cap
  if (tip > 0) {
    float pit = smoothstep(.02f, .42f, noise(V3(p.x * 3.4f, p.y * 1.5f, p.z * 3.4f), 417)), end = smoothstep(K_TIP + .55f, K_TIP + .08f, p.y + .2f * noise(p * 3.f, 418));
    V3 t = mix(srgb(.925f, .885f, .865f), srgb(.62f, .53f, .49f), .6f * pit); t = mix(t, srgb(.36f, .23f, .15f), .8f * end); c = mix(c, t, tip); rough = mix(rough, .82f, tip);
  }
  return {minv(maxv(c, V3(.01f)), V3(.95f)), rough};
}
inline Mat skinMat() {
  Mat m = diffuseMat(V3(1.f), .4f); m.name = "corn hull"; m.ior = 1.48f; m.sss = .72f; m.sssRadius = {.080f, .048f, .026f};  // colour is made inside the 0.08 mm skin, so white starch right under it cannot wash it out
  m.coat = .55f; m.coatRough = .30f;
  Detail a; a.pat = Pat::Fbm; a.size = {.085f, 1.5f, .085f}; a.octaves = 4; a.warp = .3f; a.lo = -.6f; a.hi = .6f; a.bump = .0052f; a.rough = .10f; a.color = srgb(.52f, .25f, .09f); a.colorMix = .13f; a.seed = 421; m.add(a);  // lengthwise fibres
  Detail b; b.pat = Pat::Fbm; b.size = {.36f, .75f, .36f}; b.octaves = 3; b.lo = -.7f; b.hi = .7f; b.bump = .010f; b.seed = 422; m.add(b);  // soft waxy unevenness
  Detail c; c.pat = Pat::Fbm; c.size = {.16f, .9f, .16f}; c.octaves = 3; c.lo = -3.f; c.hi = -2.f; c.coat = -.55f; c.sss = -.72f; c.rough = .22f; c.useW = true; c.seed = 423; m.add(c);  // the inside and the broken edges are dry: no wax, no gloss, and no glow, which would wash a sheet this thin out to white
  return m;
}
inline const Mesh& closedMesh() {
  static const Mesh M = [] { Mesh m = makeSphere(1, 7); parallelFor(int(m.pos.size()), [&](int i) { V3 d = normalize(m.pos[i]); m.pos[i] = d * kernelRadius(d); }, 512); m.computeNormals(); m.tex.resize(m.pos.size()); for (size_t i = 0; i < m.pos.size(); i++) m.tex[i] = streakTex(m.pos[i]); return m; }();
  return M;
}

// ---- torn hull --------------------------------------------------------------------------------------------------------
// One skin, cut once at rest. Piece 0 is the cup round the tip plus four flaps that hinge on its torn rim; pieces 1.. are shards.
constexpr float HINGE = -1.18f;
struct Flap { float az, a, yc, b, swing, delay; };  // azimuth from +Z towards +X; half width, centre height, half height (mm); own swing (rad)
inline constexpr Flap FLAPS[4] = {{.22f, 1.75f, .30f, 2.00f, 1.55f, 0.f}, {-1.12f, 1.38f, .25f, 1.88f, 1.90f, .03f}, {1.48f, 1.34f, .15f, 1.78f, 1.80f, .06f}, {-2.85f, 1.20f, -.35f, 1.22f, .80f, .10f}};
struct Shard { V3 c, n; float size = 0; bool chip = false; V3 aim; float small = 1; };  // aim: where on the starch it ends up; small: what is left of it once it has broken up
struct Patch { V3 dir; float pack; };  // petals that carry hull: their shards stay together as a cracked mosaic
inline constexpr Patch PATCH[5] = {{{-.22f, .96f, .12f}, .64f}, {{.90f, .42f, .10f}, .56f}, {{-.70f, .70f, -.02f}, .72f}, {{.12f, .80f, -.60f}, .58f}, {{-.05f, -.02f, -1.f}, .40f}};
//  // rest centre on the outer skin, normal, rough radius
struct Torn { std::vector<V3> pos, nin, tex; std::vector<Tri> tri; std::vector<int> piece; std::vector<uint8_t> side, flap; std::vector<Shard> shard; };  // side: 0 skin, 1 inside, 2 broken edge
inline V3 flapOut(const Flap& f) { return {std::sin(f.az), 0, std::cos(f.az)}; }
inline V3 flapSide(const Flap& f) { return {std::cos(f.az), 0, -std::sin(f.az)}; }
inline float flapField(int k, V3 p, bool torn) {  // > 0 on the flap, about mm
  const Flap& f = FLAPS[k]; if (dot(p, flapOut(f)) < 0) return -1; float u = dot(p, flapSide(f)) / (f.a * mix(.50f, 1.f, smoothstep(HINGE - .1f, HINGE + 1.25f, p.y))), v = (p.y - f.yc) / f.b;
  float n4 = noise(p * 4.2f, 435), jag = .13f * noise(p * 1.25f, 431 + k) + .055f * n4 + .022f * noise(p * 13.f, 436); if (torn) jag += .12f * noise(p * 2.6f, 451 + k) + .16f * (.45f - 1.5f * std::fabs(noise(p * 3.1f, 455 + k))) + .06f * noise(p * 8.f, 459);  // snags and tongues along the tear
  float e = (1 - std::sqrt(u * u + v * v)) * std::min(f.a, f.b) + jag; if (!torn) return e;
  const float around = std::atan2(u, v) * f.a + .10f * noise(p * 3.f, 463); static constexpr float AT[3] = {-1.25f, .25f, 1.55f};  // rips running in from the edge
  for (int i = 0; i < 3; i++) { V3 h = hash3(uint32_t(k * 5 + i), 464); float deep = mix(.30f, 1.45f, h.x * h.x), wide = mix(.05f, .20f, h.y), x = std::fabs(around - AT[i] - 1.1f * (h.z - .5f)); if (e < deep) e = std::min(e, x - wide * (1 - std::max(e, 0.f) / deep)); }
  return e;
}
inline float body0(V3 p, int& flap, bool torn = true) {  // > 0 on piece 0
  float rim = HINGE - .09f - .22f * (1 + noise(p * 1.1f, 437)) - .07f * noise(p * 5.f, 438) - .025f * noise(p * 14.f, 439) - (torn ? .24f * (.45f - 1.5f * std::fabs(noise(p * 1.9f, 460))) + .09f * noise(p * 7.f, 461) : 0.f), cup = rim - p.y, a = -9, b = -9; int k0 = 0;
  for (int k = 0; k < 4; k++) { float f = flapField(k, p, torn); if (f > a) { b = a; a = f; k0 = k; } else b = std::max(b, f); }
  a = std::min(a, a - b - .07f); if (p.y < HINGE - .7f) a = -9; flap = cup > 0 || a <= 0 ? 0 : k0 + 1; return std::max(cup, a);
}
inline const std::vector<V3>& seeds() {  // shard centres: uneven spacing, finer towards the crown
  static const std::vector<V3> S = [] { std::vector<V3> v; for (int i = 0; i < 900; i++) { V3 h = hash3(uint32_t(i), 441); float z = 2 * h.x - 1, a = 2 * kPi * h.y, r = std::sqrt(std::max(0.f, 1 - z * z)); V3 d(r * std::cos(a), z, r * std::sin(a)), p = d * kernelRadius(d); int fl; if (p.y < HINGE - .3f || body0(p, fl, false) > .05f) continue;
      float gap = mix(.42f, 1.02f, clampf(.5f + .9f * noise(p * .75f, 442) - .13f * (p.y - 1.5f))); bool ok = true; for (V3 q : v) if (length(q - p) < gap) { ok = false; break; } if (ok) v.push_back(p); } return v; }();
  return S;
}
inline V3 crackWarp(V3 p) { return p + V3(noise(p * 1.6f, 443), noise(p * 1.6f, 444), noise(p * 1.6f, 445)) * .13f + V3(noise(p * 6.f, 446), noise(p * 6.f, 447), noise(p * 6.f, 448)) * .028f; }
inline float shardField(int k, V3 q) { const auto& S = seeds(); float me = length(q - S[k]), o = 99; for (int j = 0; j < int(S.size()); j++) if (j != k) o = std::min(o, length(q - S[j])); return .5f * (o - me); }
inline const Torn& torn() {
  static const Torn T = [] {
    Torn t; const Mesh& M = closedMesh(); const auto& S = seeds(); const int n = int(M.pos.size()), ns = int(S.size()); std::vector<int> id(n), fl(n); std::vector<float> f0(n); std::vector<V3> wq(n);
    parallelFor(n, [&](int i) { f0[i] = body0(M.pos[i], fl[i]); wq[i] = crackWarp(M.pos[i]); if (f0[i] > 0) { id[i] = 0; return; } float b = 99; for (int j = 0; j < ns; j++) { float d = length(wq[i] - S[j]); if (d < b) { b = d; id[i] = j + 1; } } }, 1024);
    std::vector<float> area(ns + 1, 0.f); std::vector<V3> cen(ns + 1, V3(0.f)), nor(ns + 1, V3(0.f));
    for (const Tri& q : M.tri) { int k = id[q.a]; V3 c = cross(M.pos[q.b] - M.pos[q.a], M.pos[q.c] - M.pos[q.a]); float a = .5f * length(c); area[k] += a; cen[k] += (M.pos[q.a] + M.pos[q.b] + M.pos[q.c]) * (a / 3); nor[k] += c; }
    t.shard.resize(ns + 1); for (int k = 1; k <= ns; k++) if (area[k] > 0) t.shard[k] = {cen[k] / area[k], normalize(nor[k]), std::sqrt(area[k] / kPi), false};
    auto field = [&](int k, int i) { return k == 0 ? f0[i] : std::min(-f0[i], shardField(k - 1, wq[i])); };
    auto th = [&](V3 p, int k) { return k ? .078f : mix(.105f, .075f, smoothstep(-1.6f, .4f, p.y)); };
    std::vector<V3> P, N, X; std::vector<int> pc; std::vector<uint8_t> fp; std::vector<int> own(n, -1); std::map<std::array<int, 3>, int> cut; std::vector<Tri> tri; std::vector<std::array<int, 2>> rim;
    auto put = [&](V3 p, V3 nn, V3 x, int k, int f) { P.push_back(p); N.push_back(nn); X.push_back(x); pc.push_back(k); fp.push_back(uint8_t(f)); return int(P.size()) - 1; };
    auto whole = [&](int i) { if (own[i] < 0) own[i] = put(M.pos[i], M.nrm[i], M.tex[i], id[i], fl[i]); return own[i]; };
    for (const Tri& q : M.tri) {
      const int v[3] = {int(q.a), int(q.b), int(q.c)}; int ks[3], nk = 0; for (int i : v) { bool seen = false; for (int j = 0; j < nk; j++) seen |= ks[j] == id[i]; if (!seen) ks[nk++] = id[i]; }
      for (int kk = 0; kk < nk; kk++) {
        const int k = ks[kk]; if (k && area[k] < .035f) continue; if (nk == 1) { tri.push_back({int(whole(v[0])), int(whole(v[1])), int(whole(v[2]))}); continue; }
        int poly[5], np = 0, c0 = -1, c1 = -1;
        for (int e = 0; e < 3; e++) {
          int i = v[e], j = v[(e + 1) % 3]; bool in = id[i] == k, jn = id[j] == k; if (in) poly[np++] = whole(i); if (in == jn) continue;
          int lo = std::min(i, j), hi = std::max(i, j); auto [it, fresh] = cut.try_emplace({k, lo, hi}, 0);
          if (fresh) { float a = field(k, lo), b = field(k, hi), u = clampf(std::fabs(a - b) > 1e-6f ? a / (a - b) : .5f, .04f, .96f); it->second = put(mix(M.pos[lo], M.pos[hi], u), normalize(mix(M.nrm[lo], M.nrm[hi], u)), mix(M.tex[lo], M.tex[hi], u), k, in ? fl[i] : fl[j]); }
          poly[np++] = it->second; (in ? c0 : c1) = it->second;
        }
        for (int i = 2; i < np; i++) tri.push_back({poly[0], poly[i - 1], poly[i]}); if (c0 >= 0 && c1 >= 0) rim.push_back({c0, c1});
      }
    }
    const int m = int(P.size()); auto emit = [&](int i, int sd) { t.pos.push_back(P[i]); t.nin.push_back(sd == 1 || sd == 3 ? N[i] * -th(P[i], pc[i]) : V3(0.f)); t.tex.push_back(X[i]); t.piece.push_back(pc[i]); t.flap.push_back(fp[i]); t.side.push_back(uint8_t(std::min(sd, 2))); return int(t.pos.size()) - 1; };
    for (int i = 0; i < m; i++) emit(i, 0); for (int i = 0; i < m; i++) emit(i, 1); t.tri = tri; for (const Tri& q : tri) t.tri.push_back({q.a + m, q.c + m, q.b + m});
    std::map<int, std::array<int, 2>> ed; auto edge = [&](int i) { auto [it, fresh] = ed.try_emplace(i); if (fresh) { it->second[0] = emit(i, 2); it->second[1] = emit(i, 3); } return it->second; };
    for (auto [a, b] : rim) { auto A = edge(a), B = edge(b); t.tri.push_back({A[0], A[1], B[1]}); t.tri.push_back({A[0], B[1], B[0]}); }
    int chips = 0; for (int pass = 0; pass < 2 && chips < 3; pass++) for (int k = 1; k <= ns && chips < 3; k++) { Shard& s = t.shard[k]; if (!s.chip && s.size > .22f && s.size < (pass ? .42f : .34f) && s.c.y > .8f && s.c.z > -.6f) { s.chip = true; chips++; } }
    int left = 0; for (int k = 1; k <= ns; k++) if (t.shard[k].size > 0) {  // the big front dome and roll stay almost clean: their hull went with the ear
      Shard& s = t.shard[k]; const V3 d = normalize(s.c), h = hash3(uint32_t(k), 453); const bool front = std::max(dot(d, normalize(V3(-.1f, .62f, .78f))), dot(d, normalize(V3(.15f, .05f, 1.f)))) > .84f; s.aim = d;
      if (front && left < 3 && s.size < .5f) { left++; s.small = mix(.35f, .75f, h.x); continue; }
      int b = 0; float best = -2; if (!front) for (int j = 0; j < 5; j++) { float v = dot(d, normalize(PATCH[j].dir)) + (j ? 0.f : .06f); if (v > best) best = v, b = j; }
      const V3 c = normalize(PATCH[b].dir); s.aim = normalize(mix(c, d, PATCH[b].pack)); s.small = b ? mix(.45f, 1.f, h.x) : 1.f - .55f * h.x * h.x * h.x;
    }
    return t;
  }();
  return T;
}
// How the pieces stand at one instant.
struct Pose { Xf body; float open, crack, swell, since; const SurfFn* starch; std::vector<V3> skin; };  // skin: the starch surface now, kernel frame, even spread of directions
// Clearance, measured against the finished starch mesh at these moments of its growth: how far each shard, and each part of each flap, has to stand off along its own normal so the starch
// does not come through it. A negative number takes a shard under for good: the starch has folded over it there, and a sliver left showing looks like a mistake.
constexpr int NK = 20, NS = 6, NW = 3;
inline constexpr float KEY[NK] = {0.f, .015f, .03f, .045f, .06f, .08f, .10f, .13f, .16f, .20f, .25f, .30f, .36f, .43f, .50f, .60f, .70f, .80f, .90f, 1.f};
inline constexpr short SHARD_LIFT[85][NK] = {  // 1/1000 mm
  {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,1,0,16,33,66,97,128,144,102,69,43,41,51,110,174,226}, {0,0,0,37,118,236,332,566,800,800,787,753,694,620,558,500,250,75,0,0},
  {0,0,0,94,230,461,514,647,800,800,787,721,654,381,206,115,107,102,99,98}, {0,0,8,65,188,360,473,593,714,579,493,572,531,324,219,145,152,147,143,142}, {0,0,29,142,413,767,800,800,800,800,770,693,406,221,136,128,120,120,120,120},
  {0,0,86,217,435,691,800,800,800,800,770,693,518,371,231,173,120,120,120,120}, {0,15,306,612,800,800,800,800,800,800,770,693,560,393,252,173,120,120,120,120}, {0,0,207,414,800,800,800,800,800,800,770,693,386,180,87,95,105,108,110,109},
  {0,0,0,43,121,250,461,680,800,800,787,753,694,516,289,146,57,52,52,52}, {0,0,64,152,305,227,218,307,228,248,421,693,560,393,252,173,120,120,120,120}, {0,128,388,777,800,800,800,800,800,800,770,408,174,40,42,45,53,56,59,60},
  {0,0,230,461,800,800,800,800,800,800,770,693,367,154,44,47,53,59,61,61}, {0,0,0,66,198,397,598,800,800,800,787,753,694,616,414,261,190,168,159,152}, {0,0,0,0,0,0,0,62,300,290,220,140,40,-70,-180,-310,-420,-420,-420,-420},
  {0,0,35,135,413,755,800,800,800,800,770,693,450,288,226,173,120,120,120,120}, {0,43,291,583,800,800,800,800,800,800,770,438,225,116,126,123,120,120,120,120}, {0,0,14,28,53,26,26,91,182,259,299,318,371,424,342,321,303,329,351,374},
  {0,0,69,188,469,800,800,800,800,785,770,693,496,299,226,173,120,120,120,112}, {0,0,0,16,53,156,219,173,105,60,-170,-420,-420,-420,-420,-420,-420,-420,-420,-420}, {0,0,56,112,181,182,201,227,311,190,92,87,91,95,99,107,120,120,120,120},
  {0,0,0,0,32,74,300,537,515,289,139,86,94,82,75,73,82,91,100,103}, {0,0,0,49,155,310,443,576,685,512,548,753,661,570,546,523,500,326,192,159}, {0,0,35,140,311,552,310,96,109,133,120,108,70,34,21,15,27,44,50,53},
  {0,0,199,400,800,800,800,800,800,800,770,437,223,112,119,105,88,72,62,55}, {0,0,7,15,29,14,7,0,33,66,68,70,61,54,58,66,53,58,70,75}, {0,0,0,0,19,38,62,90,132,140,153,166,157,156,184,230,302,328,329,331},
  {0,0,58,237,475,800,800,800,800,800,770,693,560,393,226,113,60,120,120,120}, {0,0,144,400,800,800,800,800,800,800,770,693,466,293,180,144,120,120,120,120}, {0,0,0,0,0,20,113,278,319,375,520,605,450,330,190,60,-170,-420,-420,-420},
  {0,0,0,0,76,86,0,0,49,15,30,47,51,59,60,-170,-420,-420,-420,-420}, {0,0,0,12,60,147,270,185,168,153,168,179,125,71,52,102,241,406,500,500}, {0,0,5,138,301,591,800,800,800,800,787,753,694,374,167,60,59,54,51,50},
  {0,0,85,214,428,251,98,163,261,365,437,458,326,254,215,236,265,270,276,275}, {0,0,0,18,142,284,497,286,147,294,368,426,413,263,185,144,149,150,151,150}, {0,0,0,0,0,8,131,177,251,219,302,392,425,330,190,60,-170,-420,-420,-420},
  {0,0,6,109,229,446,568,690,745,582,441,483,546,610,555,523,500,305,159,113}, {0,0,0,9,112,283,549,678,486,383,280,312,289,225,161,147,141,149,165,180}, {0,0,8,74,178,341,457,615,800,559,537,666,497,329,262,195,256,280,288,285},
  {0,0,0,0,0,0,0,9,14,112,225,319,433,330,190,60,-170,-420,-420,-420}, {0,0,0,7,15,38,62,31,27,55,66,73,64,59,55,188,323,413,450,453}, {0,0,46,166,446,800,800,800,800,800,770,693,560,393,252,144,93,66,67,68},
  {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,56,388,777,800,800,800,800,800,800,770,416,195,74,69,69,72,79,80,82}, {0,0,0,25,79,191,400,642,800,678,575,582,584,370,230,135,114,101,93,87},
  {0,0,175,352,704,800,800,800,800,800,770,693,393,194,98,102,103,105,105,104}, {0,0,0,0,53,107,158,91,27,61,98,128,127,112,97,140,239,388,500,500}, {0,0,0,0,42,39,90,170,190,150,80,0,-90,-190,-310,-420,-420,-420,-420,-420},
  {0,23,209,418,699,800,800,800,800,800,770,473,264,156,126,97,74,66,64,63}, {0,0,72,145,289,363,478,593,780,625,522,610,534,366,251,174,151,144,138,132}, {0,0,0,16,96,218,405,418,450,483,588,693,560,326,92,106,120,120,120,99},
  {0,4,219,439,751,800,800,800,800,800,770,405,188,41,41,33,28,24,24,24}, {0,0,0,23,130,210,240,220,150,50,-170,-420,-420,-420,-420,-420,-420,-420,-420,-420}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
  {0,0,0,0,59,234,468,800,800,665,554,608,686,616,393,234,176,169,161,156}, {0,0,0,0,81,183,366,183,144,206,237,227,167,122,106,105,119,125,131,134}, {0,0,11,22,40,37,35,66,97,106,115,113,68,36,25,31,38,32,23,15},
  {0,0,0,85,226,347,331,223,101,23,25,34,25,13,33,-170,-420,-420,-420,-420}, {0,0,0,156,400,800,800,800,800,800,770,580,391,274,163,120,120,120,120,120}, {0,4,112,225,298,395,581,800,800,800,770,693,560,393,252,173,120,120,120,120},
  {0,0,0,29,190,429,800,800,800,800,787,753,594,346,201,106,98,90,85,82}, {0,0,0,13,132,264,532,800,800,762,757,753,694,458,233,163,103,97,88,83}, {0,0,0,0,0,0,0,43,113,225,253,207,161,101,46,21,10,49,110,220},
  {0,0,0,0,0,49,143,197,177,160,274,330,190,60,-170,-420,-420,-420,-420,-420}, {0,0,0,2,72,144,354,564,800,800,787,753,694,616,377,226,92,71,114,157}, {0,0,0,0,0,0,56,68,47,6,-170,-420,-420,-420,-420,-420,-420,-420,-420,-420},
  {0,0,0,40,124,300,520,452,404,399,375,276,181,194,293,500,500,315,173,131}, {0,0,13,26,13,21,42,88,138,211,252,283,222,148,89,84,91,93,94,95}, {0,0,73,177,355,456,590,800,800,800,770,693,560,393,252,173,120,120,120,120},
  {0,0,0,31,120,300,360,320,230,120,-20,-140,-270,-420,-420,-420,-420,-420,-420,-420}, {0,0,0,0,0,0,7,46,53,0,0,0,0,0,58,60,-170,-420,-420,-420}, {0,0,49,121,317,537,278,72,20,21,30,41,29,14,17,30,37,46,56,60},
  {0,0,0,39,80,227,375,549,708,512,557,741,630,538,546,523,500,500,500,500}, {0,0,0,43,170,430,773,800,800,793,787,753,694,448,275,146,90,69,50,46}, {0,0,0,0,14,33,72,116,103,91,93,95,89,84,87,101,115,109,103,89},
  {0,0,12,119,239,406,603,800,800,793,787,753,544,314,136,57,32,28,28,28}, {0,0,220,440,800,800,800,800,800,800,770,693,375,164,57,62,71,83,87,88}, {0,0,0,22,100,200,389,579,800,800,776,753,694,616,328,175,32,72,115,207},
  {0,0,0,19,38,172,354,651,800,695,590,568,546,350,236,146,138,124,110,104}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,198,397,760,800,800,800,800,800,770,693,363,150,40,47,53,57,58,58},
  {0,0,0,0,18,64,129,175,192,210,266,275,224,173,88,27,2,27,54,61}, {0,0,25,195,425,800,800,800,800,800,770,693,406,212,118,112,106,100,95,92}, {0,0,0,11,93,187,353,322,291,252,214,240,226,148,103,67,67,75,81,85},
  {0,0,0,36,117,272,472,636,800,800,787,753,694,616,445,278,240,205,199,194},
};
inline constexpr short FLAP_LIFT[4][NS * NW][NK] = {
  {{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,194,310,310,260,336,318,311,353,415,453,459,494,495,499,499,499}, {0,0,0,0,130,198,210,172,230,213,222,257,320,370,402,490,495,499,499,499}, {0,0,0,0,34,69,94,50,30,6,0,0,0,0,11,64,127,136,133,133}, {0,0,0,0,189,302,310,295,357,385,453,551,647,744,840,993,1066,1123,1106,1106}, {0,0,0,0,132,202,207,172,244,243,285,338,415,501,555,678,687,744,747,747}, {0,0,0,0,34,69,99,53,34,7,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,52,105,103,100,167,251,371,468,560,665,779,908,970,960,948,945}, {0,0,0,0,14,28,28,22,47,100,174,257,338,429,527,620,639,634,626,624}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,40,121,256,431,524,617,710,812,856,864,865,865}, {0,0,0,0,0,0,0,0,27,88,175,295,376,470,564,662,702,707,708,708}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,7,98,196,326,409,490,571,658,695,693,688,688}, {0,0,0,0,0,0,0,0,6,89,178,308,395,464,533,619,641,634,624,623}, {0,0,0,0,0,0,0,0,0,0,0,4,8,4,0,0,0,0,0,0}},
  {{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,49,74,73,79,124,299,284,352,420,354,475,496,496,499,499,499}, {0,0,0,0,90,145,143,130,161,378,315,355,395,425,488,498,496,499,499,499}, {0,0,0,0,168,247,270,216,178,269,198,277,373,425,488,498,497,499,499,499}, {0,0,0,0,33,67,50,61,569,1250,722,379,382,343,507,633,711,855,960,999}, {0,0,0,0,89,144,140,121,175,366,381,392,410,486,596,641,704,772,877,923}, {0,0,0,0,165,244,262,203,165,253,178,250,366,498,691,876,857,854,858,873}, {0,0,0,0,0,0,0,0,595,1216,637,218,159,175,292,402,501,661,812,857}, {0,0,0,0,0,0,0,0,0,105,72,145,183,243,374,469,447,442,476,508}, {0,0,0,0,0,0,0,0,0,6,0,66,132,241,388,485,479,489,502,517}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,34,68,112}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,46,100,152,209,310,358}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,68,146,200,250,350,393}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}},
  {{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,51,41,0,0,0,0,0,2,5,0,0,22,19,19,19}, {0,0,0,0,0,15,18,0,0,0,0,5,11,23,0,0,93,109,117,117}, {0,0,0,0,0,106,120,0,0,7,0,5,10,18,0,0,199,274,309,309}, {0,0,0,0,0,68,65,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,29,29,0,0,95,122,107,68,34,0,0,4,10,20,21}, {0,0,0,0,0,105,118,0,0,69,121,112,96,48,0,0,155,240,286,286}, {0,0,0,0,0,39,46,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,67,131,156,135,99,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,47,94,136,111,59,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,0,10,36,72,64,0,0,24,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,2,0,0,11,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,31,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,5,0,0,0}},
  {{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,237,0,0,488,370,484,425,413,453,472,466,463,464}, {0,0,0,0,0,0,0,184,0,0,421,93,258,324,360,484,499,498,498,499}, {0,0,0,0,0,0,0,13,0,0,233,46,174,367,375,484,499,498,498,499}, {0,0,0,0,0,0,0,264,0,0,820,557,577,578,517,369,277,271,269,272}, {0,0,0,0,0,0,0,170,0,0,764,427,363,295,319,412,506,496,490,489}, {0,0,0,0,0,0,0,0,0,0,596,15,98,169,260,411,529,518,513,513}, {0,0,0,0,0,0,0,0,0,0,750,463,349,298,241,132,44,45,52,75}, {0,0,0,0,0,0,0,0,0,0,695,386,321,226,178,213,218,172,139,121}, {0,0,0,0,0,0,0,0,0,0,274,0,0,0,39,139,275,248,231,222}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}},
};
inline float liftAt(const short* v, float grow) {  // smooth through the keys
  grow = clampf(grow); int i = 0; while (i < NK - 2 && grow > KEY[i + 1]) i++; auto slope = [&](int j) { const int a = std::max(0, j - 1), b = std::min(NK - 1, j + 1); return (v[b] - v[a]) / (KEY[b] - KEY[a]); };
  const float h = KEY[i + 1] - KEY[i], x = (grow - KEY[i]) / h, x2 = x * x, x3 = x2 * x; return .001f * ((2 * x3 - 3 * x2 + 1) * v[i] + (x3 - 2 * x2 + x) * h * slope(i) + (3 * x2 - 2 * x3) * v[i + 1] + (x3 - x2) * h * slope(i + 1));
}
struct FlapPose { float lift[NS * NW] = {}; float limp = 0; int id = 0; V3 out, side; float hinge; std::vector<V3> c, c1; std::vector<float> ang; };  // centre line at rest and now, turn at each step (step .1 mm of height)
struct ShardPose { V3 o, u, v, n, ru, rv, rn; float ku = 0, kv = 0, flat = 0, size = 1, curl = 0, cu = 1, cv = 0, edge = 0, gone = 1; };
inline V3 swollen(V3 p, float sw) { return p * (1 + .035f * sw * smoothstep(-2.2f, 1.f, p.y)); }
inline V3 unbody(const Xf& b, V3 p) { p = p - b.o; return {dot(b.x, p), dot(b.y, p), dot(b.z, p)}; }
inline float easeOut(float x) { x = clampf(x); return 1 - (1 - x) * (1 - x) * (1 - x); }
inline FlapPose poseFlap(int k, const Pose& q) {
  const Flap& f = FLAPS[k]; FlapPose r; r.limp = smoothstep(.01f, .22f, q.open); r.id = k; r.out = flapOut(f); r.side = flapSide(f); r.hinge = HINGE; if (*q.starch) for (int i = 0; i < NS * NW; i++) r.lift[i] = liftAt(FLAP_LIFT[k][i], q.open); const int n = int((f.yc + f.b + .45f - HINGE) / .1f) + 2;
  for (int i = 0; i < n; i++) { float y = std::min(HINGE + .1f * i, 3.4f), lo = .2f, hi = 4.5f; for (int j = 0; j < 14; j++) { float m = .5f * (lo + hi); (field(r.out * m + V3(0, y, 0)) < 0 ? lo : hi) = m; } r.c.push_back(swollen(r.out * (lo - .10f) + V3(0, HINGE + .1f * i, 0), q.swell)); }
  float turn = f.swing * easeOut((q.open - f.delay * .5f) * 1.7f) + .06f * q.crack; const V3 H = r.c[0]; const float len = f.yc + f.b - HINGE;
  for (V3 p : q.skin) {  // whatever starch stands in its way pushes it clear
    V3 d = p - H; const float side = std::fabs(dot(d, r.side)), o = dot(d, r.out), l = std::hypot(o, d.y); if (o < .02f || l < .8f || side > f.a) continue; const float reach = smoothstep(.02f, .7f, o) * smoothstep(.8f, 1.2f, l);
    V3 c = r.c[std::min(n - 1, int(l * 10.f))] - H; const float rest = std::atan2(dot(c, r.out), c.y), u = l / 1.7f, bent = std::max(.5f, u < 1 ? u * u * (1 - .5f * u) : 1 - .5f / u);  // share of the turn reached this far out
    turn = std::max(turn, (std::atan2(o, d.y) - rest + .12f) / bent * reach * smoothstep(f.a, .75f * f.a, side) * smoothstep(len + .9f, len, l) * smoothstep(0.f, .06f, q.open));
  }
  turn = turn < 2.f ? turn : 2.f + .6f * (1 - std::exp(-(turn - 2.f) / .6f)); float curl = (k & 1 ? .27f : -.12f) * easeOut(q.open * 1.3f); r.ang.resize(n); r.c1.resize(n); r.c1[0] = H;
  for (int i = 0; i < n; i++) { float s = .1f * i; r.ang[i] = turn * smoothstep(0.f, 1.7f, s) + curl * std::max(0.f, s - .5f); }
  for (int i = 1; i < n; i++) { V3 e = r.c[i] - r.c[i - 1]; float a = .5f * (r.ang[i] + r.ang[i - 1]), x = dot(e, r.out), y = e.y; r.c1[i] = r.c1[i - 1] + r.out * (x * std::cos(a) + y * std::sin(a)) + V3(0, y * std::cos(a) - x * std::sin(a), 0); }
  return r;
}
inline float flapLift(const FlapPose& r, float s, float w) {  // s: mm from the hinge, w: mm across
  const float x = clampf(s / .7f, 0.f, NS - 1.001f), y = clampf(w / FLAPS[r.id].a * .5f + .5f) * (NW - 1.001f); const int i = int(x), j = int(y); const float u = smoothstep(0.f, 1.f, x - i), v = smoothstep(0.f, 1.f, y - j); const float* L = r.lift + i * NW + j;
  return mix(mix(L[0], L[1], v), mix(L[NW], L[NW + 1], v), u);
}
inline V3 onFlap(const FlapPose& r, V3 p, float y) {  // p: swollen rest point, y: its height at rest
  float s = std::max(0.f, (y - r.hinge) / .1f); int i = std::min(int(s), int(r.c.size()) - 2); float u = std::min(s - i, 1.f); if (s <= 0) return p;
  float a = mix(r.ang[i], r.ang[i + 1], u); V3 d = p - mix(r.c[i], r.c[i + 1], u); float x = dot(d, r.out), h = d.y; const float w = dot(d, r.side), far = r.limp * smoothstep(3.f, 17.f, s); const V3 at(w, .1f * s, 3.7f * r.id);  // off the kernel it loses the kernel's round shape: flatter, buckled, one edge rolled
  x += far * (.11f * w * w + .34f * noise(at * .75f, 465) + .10f * noise(at * 2.1f, 466) + .10f * w * std::fabs(w)) + flapLift(r, .1f * s, w); return mix(r.c1[i], r.c1[i + 1], u) + r.side * dot(d, r.side) + r.out * (x * std::cos(a) + h * std::sin(a)) + V3(0, h * std::cos(a) - x * std::sin(a), 0);
}
inline ShardPose poseShard(int k, const Shard& s, const Pose& q) {
  ShardPose r; r.rn = s.n; r.ru = normalize(cross(V3(0, 1, 0) + V3(.01f, 0, .02f), s.n)); r.rv = cross(s.n, r.ru); const V3 c = swollen(s.c, q.swell), h = hash3(uint32_t(k), 451);
  const Xf& B = q.body; r.o = B.point(c + s.n * (.05f * q.crack)); r.u = B.vec(r.ru); r.v = B.vec(r.rv); r.n = B.vec(r.rn);
  if (s.chip && q.since > 0) {  // free flight: thrown off, gravity in real seconds, steady tumble
    float t = q.since; V3 v = normalize(B.vec(s.n) + V3((h.y - .5f) * .5f, .45f, (h.z - .4f) * .4f)) * mix(1700.f, 2900.f, h.x); r.o = r.o + v * t - V3(0, .5f * 9810.f * t * t, 0);
    V3 ax = normalize(h - V3(.5f) + V3(.01f)); float a = mix(180.f, 420.f, h.y) * t; r.u = rotateAxis(r.u, ax, a); r.v = rotateAxis(r.v, ax, a); r.n = rotateAxis(r.n, ax, a); return r;
  }
  if (!*q.starch) return r;
  const float w = .7f * s.size, on = smoothstep(0.f, .10f, q.open), go = smoothstep(.01f, .20f, q.open), turn = smoothstep(.01f, .24f, q.open); const V3 dc = s.aim * kernelRadius(s.aim), tu = normalize(r.ru - s.aim * dot(r.ru, s.aim)), tv = cross(s.aim, tu); const float e0 = .5f * w;
  Surf at0 = (*q.starch)(normalize(s.c)), m = (*q.starch)(s.aim), a = (*q.starch)(normalize(dc + tu * e0)), b = (*q.starch)(normalize(dc - tu * e0)), e = (*q.starch)(normalize(dc + tv * e0)), g = (*q.starch)(normalize(dc - tv * e0));
  auto near = [&](Surf& x) { float k = smoothstep(4.5f * w, 2.8f * w, length(x.p - m.p)) * smoothstep(.2f, .6f, dot(x.n, m.n)); x.p = mix(m.p, x.p, k); x.n = normalize(mix(m.n, x.n, k)); };  // a neighbour across a fold of the starch does not count
  near(a); near(b); near(e); near(g);
  V3 N = normalize(m.n * 2.f + a.n + b.n + e.n + g.n);
  auto swing = [](V3 v, V3 from, V3 to, float k) { V3 ax = cross(from, to); float l = length(ax); if (l < 1e-5f) return v; return rotateAxis(v, ax / l, k * std::atan2(l, dot(from, to))); };
  V3 U = swing(r.u, r.n, N, 1) * .6f + (a.p - b.p) * (.35f / w); U = U - N * dot(U, N); const float sure = smoothstep(.08f, .45f, length(U)); U = normalize(U + (length(U) < 1e-4f ? swing(r.u, r.n, N, 1) : V3(0.f))); V3 V = cross(N, U);
  auto bend = [&](const Surf& p, const Surf& o, V3 ax) { V3 d = p.p - o.p; float l = length(d); return l < .2f * w ? 0.f : clampf(dot(p.n - o.n, ax) / l, -.35f, .55f); };
  r.ku = bend(a, b, U); r.kv = bend(e, g, V);
  float tip = .16f * on * smoothstep(.1f, .6f, q.open); N = normalize(N + U * (tip * (h.x - .5f)) + V * (tip * (h.y - .5f))); U = normalize(U - N * dot(U, N)); V = cross(N, U);  // no two sit quite alike
  const V3 d0 = normalize(s.c); const float R0 = kernelRadius(d0), sag = (R0 - length(s.c)) * s.small * s.small;
  V3 at = mix(B.point(c), at0.p + B.vec(c - d0 * (R0 - .12f)), smoothstep(0.f, .015f, q.open)) + B.vec(s.n) * (.05f * q.crack); at = mix(at, m.p + N * (.034f + .024f * h.z - sag), std::min(on, go));  // sits a little way into the starch
  const V3 n0 = r.n; r.n = normalize(swing(n0, n0, N, turn)); V3 u1 = swing(r.u, n0, N, turn), u2 = swing(r.u, n0, N, 1); u1 = normalize(u1 - r.n * dot(u1, r.n)); float tw = std::atan2(dot(cross(u2, U), N), dot(u2, U)); tw *= sure * (.5f + .5f * std::cos(tw));  // fades to none at half a turn, where it would flip sides
  r.o = at; r.u = rotateAxis(u1, r.n, tw * turn); r.v = cross(r.n, r.u); return r;
}
inline V3 onShard(const ShardPose& r, V3 d) {  // d: rest point minus the shard's rest centre
  float u = dot(d, r.ru), v = dot(d, r.rv), h = dot(d, r.rn); const float bow = .15f * (u * u + v * v), up = std::max(0.f, (u * r.cu + v * r.cv) * r.size - r.edge); h = mix(h, (h + bow) - bow * r.size * r.size, r.flat); u *= r.size; v *= r.size;  // one edge curls up
  float now = h + r.curl * up * up + (.5f * (.30f * (u * u + v * v)) - .5f * (r.ku * u * u + r.kv * v * v)) * r.flat; return r.o + (r.u * u + r.v * v + r.n * now) * r.gone;
}
// Every shard's whole flight, smoothed along the growth: the starch lookup can swing its normal right round within two or three frames, and a shard must not.
constexpr int NG = 120;
struct Turn { float w = 1; V3 v{0, 0, 0}; };
inline Turn turnOf(V3 x, V3 y, V3 z) {  // rotation whose columns are x, y, z
  const float t = x.x + y.y + z.z; Turn q;
  if (t > 0) { float s = std::sqrt(t + 1) * 2; q = {.25f * s, V3(y.z - z.y, z.x - x.z, x.y - y.x) / s}; }
  else if (x.x > y.y && x.x > z.z) { float s = std::sqrt(std::max(1e-8f, 1 + x.x - y.y - z.z)) * 2; q = {(y.z - z.y) / s, V3(.25f * s, (y.x + x.y) / s, (z.x + x.z) / s)}; }
  else if (y.y > z.z) { float s = std::sqrt(std::max(1e-8f, 1 + y.y - x.x - z.z)) * 2; q = {(z.x - x.z) / s, V3((y.x + x.y) / s, .25f * s, (z.y + y.z) / s)}; }
  else { float s = std::sqrt(std::max(1e-8f, 1 + z.z - x.x - y.y)) * 2; q = {(x.y - y.x) / s, V3((z.x + x.z) / s, (z.y + y.z) / s, .25f * s)}; }
  return q;
}
inline V3 turned(const Turn& q, V3 p) { V3 t = cross(q.v, p) * 2.f; return p + t * q.w + cross(q.v, t); }
struct Track { std::vector<V3> o, k; std::vector<Turn> r; };  // place, bend, orientation
inline const std::vector<Track>& tracks() {
  static const std::vector<Track> L = [] { const Torn& t = torn(); const int ns = int(t.shard.size()); std::vector<Track> v(ns), raw(ns); std::vector<std::vector<Surf>> on(ns); for (int k = 0; k < ns; k++) { raw[k].o.resize(NG + 1); raw[k].r.resize(NG + 1); raw[k].k.resize(NG + 1); on[k].resize(NG + 1); }
    parallelFor(NG + 1, [&](int g) { const float grow = float(g) / NG; int call = 0; Surf spot{}; /* second lookup: the shard's own place */ const SurfFn f = [&](V3 d) { Surf x = starchAt<Starch>(grow, d); if (++call == 2) spot = x; return x; }; const Pose q{Xf(), grow, 1, 1, -1, &f, {}};
      for (int k = 1; k < ns; k++) if (t.shard[k].size > 0 && !t.shard[k].chip) { call = 0; ShardPose p = poseShard(k, t.shard[k], q); raw[k].o[g] = p.o; raw[k].r[g] = turnOf(p.u, p.v, p.n); raw[k].k[g] = V3(p.ku, p.kv, 0); on[k][g] = spot; } }, 1);
    parallelFor(ns - 1, [&](int j) { const int k = j + 1; const Shard& s = t.shard[k]; if (s.size <= 0 || s.chip) return; Track& a = raw[k];
      for (int g = 1; g <= NG; g++) { Turn& q = a.r[g]; const Turn& p = a.r[g - 1]; if (q.w * p.w + dot(q.v, p.v) < 0) q = {-q.w, -q.v}; }
      auto blur = [&](float sigma, auto add) { for (int g = 0; g <= NG; g++) { const float sg = std::max(1e-3f, sigma * NG * smoothstep(0.f, .06f, float(g) / NG)); const int R = int(3 * sg) + 1; for (int i = std::max(0, g - R); i <= std::min(NG, g + R); i++) add(g, i, std::exp(-.5f * (i - g) * (i - g) / (sg * sg))); } };
      Track& b = v[k]; b.o.assign(NG + 1, V3(0.f)); b.k = b.o; b.r.assign(NG + 1, Turn{0, V3(0.f)}); std::vector<float> w(NG + 1, 0.f), push(NG + 1, 0.f), soft(NG + 1, 0.f), w2(NG + 1, 0.f);
      blur(.012f, [&](int g, int i, float e) { b.o[g] += a.o[i] * e; b.k[g] += a.k[i] * e; w[g] += e; }); for (int g = 0; g <= NG; g++) b.o[g] = b.o[g] / w[g], b.k[g] = b.k[g] / w[g];
      blur(.030f, [&](int g, int i, float e) { b.r[g].w += a.r[i].w * e; b.r[g].v += a.r[i].v * e; }); for (Turn& q : b.r) { float l = std::sqrt(q.w * q.w + dot(q.v, q.v)); q = {q.w / l, q.v / l}; }
      for (int g = 0; g <= NG; g++) { const Surf& m = on[k][g]; const float x = float(g) / NG, want = dot(a.o[g] - m.p, m.n) - .04f; push[g] = std::max(0.f, want - dot(b.o[g] - m.p, m.n)) * smoothstep(.08f, .20f, x); }  // smoothing may have sunk it: lift it back out
      blur(.015f, [&](int g, int i, float e) { soft[g] += push[i] * e; w2[g] += e; }); for (int g = 0; g <= NG; g++) b.o[g] += turned(b.r[g], V3(0, 0, 1)) * (soft[g] / w2[g]);
    }, 1);
    return v; }();
  return L;
}
inline ShardPose flyShard(int k, const Shard& s, const Pose& q) {  // the smoothed flight, placed in the scene
  const SurfFn none; Pose rest = q; rest.starch = &none; ShardPose r = poseShard(k, s, rest); if (s.chip || q.open <= 0 || !*q.starch) return r;
  const Track& a = tracks()[k]; const float x = clampf(q.open) * NG; const int g = std::min(int(x), NG - 1); const float f = x - g; const Turn &p = a.r[g], &n = a.r[g + 1]; Turn m{mix(p.w, n.w, f), mix(p.v, n.v, f)}; const float l = std::sqrt(m.w * m.w + dot(m.v, m.v)); m = {m.w / l, m.v / l};
  r.o = r.o + q.body.vec(mix(a.o[g], a.o[g + 1], f) - a.o[0]); r.u = q.body.vec(turned(m, V3(1, 0, 0))); r.v = q.body.vec(turned(m, V3(0, 1, 0))); r.n = q.body.vec(turned(m, V3(0, 0, 1))); const V3 h = hash3(uint32_t(k), 451), c = mix(a.k[g], a.k[g + 1], f);
  const float go = smoothstep(.01f, .20f, q.open); r.ku = c.x; r.kv = c.y; r.flat = smoothstep(0.f, .10f, q.open); r.size = mix(1.f, s.small, go); r.curl = go * mix(.10f, .55f, h.x * h.x); r.cu = std::cos(6.2832f * h.y); r.cv = std::sin(6.2832f * h.y); r.edge = .15f * s.size; const float lift = liftAt(SHARD_LIFT[k], q.open); r.o += r.n * lift; r.gone = 1 - .998f * smoothstep(.10f, .36f, -lift); return r;
}
struct Standing { Pose q; std::vector<FlapPose> f; std::vector<ShardPose> s; };
inline Standing stand(const Pose& q0) {
  const Torn& t = torn(); if (q0.open > 0) tracks(); Standing r; r.q = q0; Pose& q = r.q; if (*q.starch && q.open > 0) { q.skin.resize(700); parallelFor(700, [&](int i) { float z = 1 - (2 * i + 1) / 700.f, a = i * 2.39996323f, e = std::sqrt(1 - z * z); q.skin[i] = unbody(q.body, (*q.starch)(V3(e * std::cos(a), z, e * std::sin(a))).p); }, 16); }
  for (int k = 0; k < 4; k++) r.f.push_back(poseFlap(k, q)); r.s.resize(t.shard.size()); parallelFor(int(t.shard.size()) - 1, [&](int k) { if (t.shard[k + 1].size > 0) r.s[k + 1] = flyShard(k + 1, t.shard[k + 1], q); }, 4); return r; }
inline V3 carry(const Standing& a, V3 p, int piece, int flap) { if (piece) return onShard(a.s[piece], p - torn().shard[piece].c); V3 s = swollen(p, a.q.swell); return a.q.body.point(flap ? onFlap(a.f[flap - 1], s, p.y) : s); }

// ---- sweat: clear oil beads -------------------------------------------------------------------------------------------
struct Bead { V3 p, n; float r, at; int piece, flap; };
inline const std::vector<Bead>& beads() {
  static const std::vector<Bead> L = [] { std::vector<Bead> v; const auto& S = seeds(); const Torn& T = torn();
    for (int i = 0; i < 2200 && v.size() < 17; i++) { V3 h = hash3(uint32_t(i), 461), g = hash3(uint32_t(i), 462); float z = 2 * h.x - 1, a = 2 * kPi * h.y, rr = std::sqrt(std::max(0.f, 1 - z * z)); V3 d(rr * std::cos(a), z, rr * std::sin(a)), p = d * kernelRadius(d);
      if (g.x > smoothstep(-3.0f, .4f, p.y) * (.35f + .65f * smoothstep(-.25f, .35f, noise(p * .55f, 463)))) continue; float r = v.size() < 5 ? mix(.32f, .50f, g.y) : v.size() < 11 ? mix(.20f, .32f, g.y) : mix(.11f, .20f, g.y);
      bool ok = true; for (const Bead& b : v) if (length(b.p - p) < 1.25f * (b.r + r) + (r > .16f ? .5f : 0.f)) { ok = false; break; } if (!ok) continue;
      V3 t1 = normalize(cross(d, V3(.3f, 1, .2f))), t2 = cross(d, t1); V3 A = normalize(d + t1 * .03f), B = normalize(d + t2 * .03f); V3 n = normalize(cross(A * kernelRadius(A) - p, B * kernelRadius(B) - p)); if (dot(n, d) < 0) n = -n;
      int fl = 0, pc = 0; if (body0(p, fl) <= 0) { V3 w = crackWarp(p); float b = 99; for (int j = 0; j < int(S.size()); j++) { float e = length(w - S[j]); if (e < b) { b = e; pc = j + 1; } } if (T.shard[pc].size < .12f || T.shard[pc].chip) continue; }
      v.push_back({p, n, r, g.z, pc, fl}); } return v; }();
  return L;
}
}  // namespace hull

// since: real seconds since the pop, for the flying chips (< 0: none fly)
inline void addHull(Scene& s, const Xf& body, const HullState& h, const SurfFn& starch, float since = -1) {
  using namespace hull; static thread_local bool open = false; if (!s.shutterPass) open = h.crack > 0 || h.open > 0;  // t and t+shutter always use the same mesh
  const int skin = s.mat(skinMat()); Mat oil = diffuseMat(V3(1.f), .28f); oil.name = "oil bead"; oil.ior = 1.47f; oil.sss = .72f; oil.sssRadius = {.080f, .048f, .026f}; oil.coat = 1; oil.coatRough = .09f; // a low clear drop shows the skin under it, so it carries that colour itself under a gloss: real glass this thin only mirrored the lamps
  const int bead = s.mat(oil);
  Mesh m; Standing now; if (open) now = stand({body, h.open, h.crack, h.swell, since, &starch, {}});
  if (!open) {
    m = closedMesh(); const int n = int(m.pos.size()); if (!s.shutterPass) { m.col.resize(n); m.rough.resize(n); parallelFor(n, [&](int i) { Skin k = skinAt(m.pos[i], h.heat); m.col[i] = k.col; m.rough[i] = k.rough; }, 2048); m.w.assign(n, 0.f); }
    parallelFor(n, [&](int i) { m.pos[i] = body.point(swollen(m.pos[i], h.swell)); }, 8192); m.computeNormals();
  } else {
    const Torn& t = torn(); const int n = int(t.pos.size()); m.pos.resize(n); m.tri = t.tri; m.tex = t.tex; parallelFor(n, [&](int i) { m.pos[i] = carry(now, t.pos[i] + t.nin[i], t.piece[i], t.flap[i]); }, 2048); m.computeNormals();
    if (!s.shutterPass) { m.col.resize(n); m.rough.resize(n); m.w.resize(n); parallelFor(n, [&](int i) { Skin k = skinAt(t.pos[i], h.heat); m.w[i] = t.side[i] ? 1.f : 0.f; if (t.side[i]) { if (t.side[i] == 2) k.col = mix(k.col, srgb(.90f, .76f, .55f), .45f); else k.col = mix(k.col, srgb(.56f, .33f, .13f), .62f) * (1 + .22f * noise(t.pos[i] * 1.6f, 467) + .12f * noise(t.pos[i] * 5.f, 468)); k.rough = .55f; } m.col[i] = k.col; m.rough[i] = k.rough; }, 2048); }
  }
  s.add(std::move(m), skin);
  static const Mesh ball3 = makeSphere(1, 3), ball4 = makeSphere(1, 4); const auto& L = beads();
  for (size_t i = 0; i < L.size(); i++) {
    const Bead& b = L[i]; float g = smoothstep(.55f * b.at, .55f * b.at + .4f, h.heat), r = b.r * mix(.02f, 1.f, g); auto at = [&](V3 p) { return open ? carry(now, p, b.piece, b.flap) : body.point(swollen(p, h.swell)); };
    Mesh d = b.r > .13f ? ball4 : ball3; V3 T = normalize(cross(b.n, V3(.2f, .9f, .3f))), U = cross(T, b.n), sd = b.p * 7.f; const float tall = mix(.62f, .44f, smoothstep(.08f, .40f, b.r));  // low clear drops: a shallow cap that follows the skin, big ones flatter
    const V3 down = unbody(Xf{body.x, body.y, body.z, V3(0.f)}, V3(0, -1, 0)); if (!s.shutterPass) { d.col.resize(d.pos.size()); d.rough.assign(d.pos.size(), .28f); }
    for (size_t j = 0; j < d.pos.size(); j++) { V3& p = d.pos[j]; float w = 1 + .20f * noise(V3(p.x, p.z, 0) * 1.1f + sd, 471) + .05f * noise(V3(p.x, p.z, 0) * 2.6f + sd, 472), y = p.y - .45f; V3 across = T * p.x + U * p.z, q = normalize(b.p + across * (r * w)); if (!s.shutterPass) d.col[j] = skinAt(q * kernelRadius(q), h.heat).col * (.90f + .20f * dot(across, down)); p = at(q * kernelRadius(q) + b.n * (r * y * (y > 0 ? tall : .06f))); }
    d.nrm.clear(); s.add(std::move(d), bead);
  }
}
}  // namespace corn
