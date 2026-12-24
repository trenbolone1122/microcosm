// Scene (artist API) -> flat arrays. Host only. Runs on the builder thread.
#pragma once
#include "scene_api.h"
#include "gscene.h"
#include "bsdf.h"
#include <map>
#include <tuple>

MHD GXf gxf(const Xf& m) { return {m.x, m.y, m.z, m.o}; }
struct Flat {
  GScene g{}; Post post; int frame = 0;
  std::vector<GMat> mats; std::vector<GDetail> dets; std::vector<V3> filmLut, bb;
  std::vector<V3> pos0, pos1; std::vector<VAttr> attr;         // vertices of per-frame meshes only
  std::vector<ITri> tri; std::vector<int> triMat; size_t dynO = 0;  // per-frame triangles, opaque first
  std::vector<GInst> inst; std::vector<std::shared_ptr<const Mesh>> mesh;  // instances of shared meshes, never flattened
  std::vector<GBall> balls; size_t ballO = 0; std::vector<GRound> rounds; size_t roundO = 0;
  std::vector<std::shared_ptr<const Texture>> tex; std::vector<Volume> vol; std::vector<V2> maj[2];
};
struct RenderOpts { int width = 1280, height = 720, spp = 64, depth = 12, volDepth = 48, quality = 1; float clampInd = 12; uint32_t seed = 1; };

inline std::vector<VAttr> meshAttr(const Mesh& m) {
  Mesh tmp; const std::vector<V3>* n = &m.nrm; if (m.nrm.empty()) { tmp.pos = m.pos; tmp.tri = m.tri; tmp.computeNormals(); n = &tmp.nrm; }
  std::vector<VAttr> a(m.pos.size()); auto has = [&](const auto& v) { return v.size() == m.pos.size(); }; bool t = has(m.tex), c = has(m.col), w = has(m.w), r = has(m.rough), u = has(m.uv);
  parallelFor(int(a.size()), [&](int i) { a[i] = {(*n)[i], t ? m.tex[i] : m.pos[i], c ? m.col[i] : V3(1.f), w ? m.w[i] : 1.f, r ? m.rough[i] : -1.f, u ? m.uv[i] : V2{}}; }, 16384);
  return a;
}
// spectral Airy reflectance of film (n1) on base (n2, or metal F0), CIE 1931 (Wyman fits), linear sRGB, white = 1
inline std::vector<V3> bakeFilm(float n1, float n2, bool metal, V3 F0, float hmax) {
  std::vector<V3> out(size_t(kLutH) * kLutC); constexpr int NL = 81; float lam[NL]; V3 rgbw[NL]; V3 sum(0.f);
  auto gs = [](float x, float m, float a, float b) { float t = (x - m) * (x < m ? a : b); return std::exp(-.5f * t * t); };
  for (int i = 0; i < NL; i++) { float l = 380 + 5.f * i; lam[i] = l;
    rgbw[i] = {1.056f * gs(l, 599.8f, .0264f, .0323f) + .362f * gs(l, 442.f, .0624f, .0374f) - .065f * gs(l, 501.1f, .0490f, .0382f), .821f * gs(l, 568.8f, .0213f, .0247f) + .286f * gs(l, 530.9f, .0613f, .0322f), 1.217f * gs(l, 437.f, .0845f, .0278f) + .681f * gs(l, 459.f, .0385f, .0725f)}; sum += rgbw[i]; }
  for (auto& w : rgbw) { V3 x = w / sum * V3(.95047f, 1, 1.08883f); w = {3.2406f * x.x - 1.5372f * x.y - .4986f * x.z, -.9689f * x.x + 1.8758f * x.y + .0415f * x.z, .0557f * x.x - .2040f * x.y + 1.0570f * x.z}; }
  parallelFor(kLutC, [&](int j) { float c0 = std::max(float(j) / (kLutC - 1), 1e-3f), s2 = 1 - c0 * c0, c1 = std::sqrt(std::max(0.f, 1 - s2 / (n1 * n1))), k2 = 1 - s2 / (n2 * n2), c2 = std::sqrt(std::max(k2, 0.f));
    float r01[2] = {(c0 - n1 * c1) / (c0 + n1 * c1), (n1 * c0 - c1) / (n1 * c0 + c1)};
    for (int i = 0; i < kLutH; i++) { float h = hmax * i / (kLutH - 1); V3 acc(0.f);
      for (int ch = 0; ch < (metal ? 3 : 1); ch++) for (int p = 0; p < 2; p++) {
        float r12; if (metal) { float f = std::sqrt(clampf(F0[ch] + (1 - F0[ch]) * pow5(1 - c1))); r12 = p ? f : -f; } else if (k2 <= 0) r12 = p ? -1.f : 1.f; else r12 = p ? (n2 * c1 - n1 * c2) / (n2 * c1 + n1 * c2) : (n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2);
        for (int l = 0; l < NL; l++) { float cs = std::cos(2 * kTau * n1 * h * c1 / lam[l]), a = r01[p], b = r12, R = (a * a + b * b + 2 * a * b * cs) / (1 + a * a * b * b + 2 * a * b * cs);
          if (metal) acc[ch] += .5f * R * rgbw[l][ch]; else acc += rgbw[l] * (.5f * R); } }
      out[size_t(j) * kLutH + i] = minv(maxv(acc, V3(0.f)), V3(1.f)); } }, 1);
  return out;
}

inline const std::vector<V2>& bakeGgx() {
  static const std::vector<V2> T = [] { std::vector<V2> t(kGgxE * kGgxE); constexpr int N = 48;
    parallelFor(kGgxE, [&](int y) { float r = float(y) / (kGgxE - 1), a = mx(r * r, 4e-4f);
      for (int x = 0; x < kGgxE; x++) { float c = mx(sq(float(x) / (kGgxE - 1)), 1e-3f); V3 v(std::sqrt(1 - c * c), 0, c); double A = 0, B = 0;
        for (int i = 0; i < N * N; i++) { V3 h = ggxVndf(v, a, a, {(i % N + .5f) / N, (i / N + .5f) / N}), l = reflect(-v, h); if (l.z <= 0) continue; float w = (1 + ggxL(v, a, a)) / (1 + ggxL(v, a, a) + ggxL(l, a, a)), f = pow5(clampf(1 - dot(h, v))); A += w * (1 - f); B += w * f; }
        t[y * kGgxE + x] = {float(A / (N * N)), float(B / (N * N))}; } }, 1);
    return t; }();
  return T;
}
inline void packCamera(GCam& g, const Camera& c, float aspect) {
  V3 f = normalize(c.target - c.pos), r = normalize(cross(f, c.up)), u = cross(r, f); float t = std::tan(c.vfov * kPi / 360);
  g = {c.pos, r * (t * aspect), u * t, f, std::max(c.focusDistance, 1e-4f), c.aperture};
}
inline Flat packScene(Scene& s, Scene* e, float dt, const RenderOpts& o, int frame) {
  Flat F; GScene& g = F.g; F.post = s.post; F.frame = frame; bool moved = false;
  g.width = o.width; g.height = o.height; g.maxDepth = o.depth; g.volDepth = o.volDepth; g.seed = hashu(o.seed, uint32_t(frame)); g.clampInd = o.clampInd * std::exp2(-s.post.exposure);
  // materials
  static std::map<std::tuple<float, float, bool, float, float, float, float>, std::vector<V3>> lutCache; std::map<const std::vector<V3>*, int> lutId;
  std::vector<bool> pass; if (s.mats.empty()) s.mats.push_back(Mat{});
  for (const Mat& m : s.mats) {
    GMat q{}; q.color = m.color; q.metal = m.metal; q.rough = m.rough; q.ior = m.ior; q.spec = m.spec; q.aniso = clampf(m.aniso, 0, .95f); q.anisoAxis = normalize(m.anisoAxis); q.trans = m.trans; q.absorb = m.absorb; q.g = m.g; q.scatter = m.scatter; q.disp = m.disp; q.priority = m.priority;
    q.diffTrans = m.diffTrans; q.coat = m.coat; q.emit = m.emit; q.coatRough = m.coatRough; q.sheenColor = m.sheenColor; q.sheen = m.sheen; q.sssRadius = m.sssRadius; q.sss = m.sss; q.film = m.film; q.filmIor = m.filmIor;
    auto tx = [&](int t) { return t >= 0 && t < int(std::min<size_t>(s.textures.size(), 16)) ? t : -1; }; q.colorTex = tx(m.colorTex); q.roughTex = tx(m.roughTex); q.bumpTex = tx(m.bumpTex); q.filmTex = tx(m.filmTex); q.userLut = tx(m.filmLut); q.bumpScale = m.bumpScale; q.filmLutMax = m.filmLutMax;
    bool fast = m.fastShadow && m.trans > 0 && !m.thin, ps = fast || (m.thin && m.trans > 0 && m.rough < .02f); q.flags = (fast ? F_FAST : 0) | (m.thin ? F_THIN : 0) | (m.soapFn && m.thin ? F_SOAP : 0) | (m.emitCol ? F_EMITCOL : 0) | (ps ? F_PASS : 0); pass.push_back(ps);
    q.det0 = int(F.dets.size()); bool film = m.film > 0 || m.filmTex >= 0 || m.soapFn;
    for (const Detail& d : m.detail) { if (d.pat == Pat::None || q.ndet >= 6) continue; float ms = std::min(d.size.x, std::min(d.size.y, d.size.z)); if (d.pat == Pat::Brushed) ms = std::min(d.size.x, d.size.z);
      if (d.pat == Pat::Cracks || d.pat == Pat::Scratches) ms *= .1f; F.dets.push_back({int(d.pat), d.octaves, d.seed, d.useW, V3(1.f) / d.size, d.warp, d.lo, 1 / std::max(d.hi - d.lo, 1e-6f), d.bump, ms, d.color, d.colorMix, d.rough, d.metal, d.trans, d.coat, d.sss, d.film, d.emit}); q.ndet++; film |= d.film != 0; }
    if (film && q.userLut < 0) {
      bool met = m.metal > .5f && !m.thin; auto key = std::make_tuple(m.filmIor, m.thin ? 1.f : m.ior, met, met ? m.color.x : 0, met ? m.color.y : 0, met ? m.color.z : 0, m.filmLutMax);
      auto& L = lutCache[key]; if (L.empty()) L = bakeFilm(m.filmIor, m.thin ? 1.f : m.ior, met, m.color, m.filmLutMax);
      auto [it, fresh] = lutId.try_emplace(&L, int(lutId.size())); if (fresh) F.filmLut.insert(F.filmLut.end(), L.begin(), L.end()); q.filmLut = it->second; }
    F.mats.push_back(q);
  }
  int NM = int(F.mats.size()); auto M = [&](int m) { return m >= 0 && m < NM ? m : 0; }; g.nmat = NM;
  // per-frame meshes
  { size_t nO = s.objs.size(); std::vector<size_t> v0(nO); size_t nv = 0, nt = 0; std::vector<size_t> t0(nO);
    for (size_t i = 0; i < nO; i++) { v0[i] = nv; nv += s.objs[i].m.pos.size(); }
    for (int k = 0; k < 2; k++) { for (size_t i = 0; i < nO; i++) if (int(pass[M(s.objs[i].mat)]) == k) { t0[i] = nt; nt += s.objs[i].m.tri.size(); } if (!k) F.dynO = nt; }
    F.pos0.resize(nv); F.pos1.resize(nv); F.attr.resize(nv); F.tri.resize(nt); F.triMat.resize(nt);
    for (size_t i = 0; i < nO; i++) { const Mesh& m = s.objs[i].m; size_t n = m.pos.size(); if (!n) continue; int mt = M(s.objs[i].mat);
      std::copy(m.pos.begin(), m.pos.end(), F.pos0.begin() + v0[i]); const Mesh* q = e && e->objs.size() == nO ? &e->objs[i].m : nullptr;
      if (m.vel.size() == n && dt > 0) { moved = true; for (size_t j = 0; j < n; j++) F.pos1[v0[i] + j] = m.pos[j] + m.vel[j] * dt; }
      else if (q && m.motion && q->motion && q->pos.size() == n && q->tri.size() == m.tri.size()) { std::copy(q->pos.begin(), q->pos.end(), F.pos1.begin() + v0[i]); if (!moved) for (size_t j = 0; j < n && !moved; j++) moved = length2(q->pos[j] - m.pos[j]) > 1e-14f; }
      else std::copy(m.pos.begin(), m.pos.end(), F.pos1.begin() + v0[i]);
      auto a = meshAttr(m); std::copy(a.begin(), a.end(), F.attr.begin() + v0[i]); int B = int(v0[i]), fl = m.flat ? kTriFlat : 0;
      for (size_t j = 0; j < m.tri.size(); j++) { Tri t = m.tri[j]; F.tri[t0[i] + j] = {t.a + B, t.b + B, t.c + B}; F.triMat[t0[i] + j] = mt | fl; } } }
  // instances of shared meshes
  { std::map<const Mesh*, int> id; bool match = e && e->insts.size() == s.insts.size(); F.inst.reserve(s.insts.size());
    for (size_t i = 0; i < s.insts.size(); i++) { const Inst& n = s.insts[i]; if (!n.mesh || n.mesh->tri.empty() || !(std::fabs(n.xf.det()) > 1e-24f)) continue; int mt = M(n.mat);
      auto [it, fresh] = id.try_emplace(n.mesh.get(), int(F.mesh.size())); if (fresh) F.mesh.push_back(n.mesh);
      GInst q{gxf(n.xf), gxf(n.xf), n.col, n.id ? hash3(n.id, 91u) * 1000.f : V3(0.f), n.w, n.roughAdd, mt, it->second, 0, int(pass[mt])};
      if (n.vel.x < kAuto * .5f) q.b.o += n.vel * dt; else if (match && e->insts[i].mesh == n.mesh) q.b = gxf(e->insts[i].xf);
      q.moving = dt > 0 && length2(q.b.o - q.a.o) + length2(q.b.x - q.a.x) + length2(q.b.y - q.a.y) + length2(q.b.z - q.a.z) > 1e-14f; moved |= q.moving; g.hasPass |= q.pass; F.inst.push_back(q); } }
  // spheres and fibres, opaque first
  { size_t n = s.balls.size(), no = 0; std::vector<uint32_t> at(n); for (auto& b : s.balls) no += !pass[M(b.mat)]; size_t a = 0, b = no; for (size_t i = 0; i < n; i++) at[i] = uint32_t(pass[M(s.balls[i].mat)] ? b++ : a++);
    F.balls.resize(n); F.ballO = no; bool match = e && e->balls.size() == n; std::atomic<bool> mv{false};
    parallelFor(int(n), [&](int i) { const Ball& q = s.balls[i]; V3 c1 = q.vel.x < kAuto * .5f ? q.c + q.vel * dt : (match ? e->balls[i].c : q.c); if (length2(c1 - q.c) > 1e-14f) mv.store(true, std::memory_order_relaxed); F.balls[at[i]] = {q.c, std::max(q.r, 1e-7f), c1, M(q.mat), q.col, q.w, q.id}; }, 8192); moved |= mv; }
  { bool match = e && e->rounds.size() == s.rounds.size() && e->roundObj == s.roundObj;
    for (int k = 0; k < 2; k++) { for (size_t i = 0; i < s.rounds.size(); i++) { const Round& q = s.rounds[i]; if (int(pass[M(q.mat)]) != k) continue; bool v = q.va.x < kAuto * .5f; V3 a1 = v ? q.a + q.va * dt : (match ? e->rounds[i].a : q.a), b1 = v ? q.b + (q.vb.x < kAuto * .5f ? q.vb : q.va) * dt : (match ? e->rounds[i].b : q.b);
        moved |= length2(a1 - q.a) + length2(b1 - q.b) > 1e-14f; F.rounds.push_back({q.a, std::max(q.ra, 1e-7f), q.b, std::max(q.rb, 1e-7f), a1, b1, q.ref, q.s0, q.s1, q.col, q.w, M(q.mat)}); } if (!k) F.roundO = F.rounds.size(); } }
  g.hasPass |= F.tri.size() > F.dynO || F.balls.size() > F.ballO || F.rounds.size() > F.roundO;
  // camera
  float asp = float(o.width) / o.height; packCamera(g.cam0, s.cam, asp); Camera c1 = e ? e->cam : s.cam; if (!e) { c1.pos += s.cam.vel * dt; c1.target += s.cam.targetVel * dt; } packCamera(g.cam1, c1, asp);
  moved |= length2(g.cam0.pos - g.cam1.pos) + length2(g.cam0.f - g.cam1.f) + sq(g.cam0.focus - g.cam1.focus) + sq(g.cam0.lens - g.cam1.lens) + length2(g.cam0.u - g.cam1.u) > 1e-14f; g.motion = moved && dt > 0;
  g.pixSpread = 2 * std::tan(s.cam.vfov * kPi / 360) / o.height; g.blades = float(s.cam.blades); g.bladeAngle = s.cam.bladeAngle; g.squeeze = s.cam.squeeze; g.fringe = s.cam.fringe;
  // environment
  g.envTop = s.env.top; g.envHor = s.env.horizon; g.envBot = s.env.bottom; g.envShow = s.env.showToCamera; g.bgC = s.env.bgCenter; g.bgE = s.env.bgEdge; g.bgx = s.env.bgPos.x; g.bgy = s.env.bgPos.y; g.bgr = std::max(s.env.bgRadius, 1e-3f);
  float grad = luma(s.env.top + s.env.horizon * 2.f + s.env.bottom) * .25f * kTau, tot = grad; g.nlobe = int(std::min<size_t>(s.env.lobes.size(), kMaxLobes));
  for (int i = 0; i < g.nlobe; i++) { auto& l = s.env.lobes[i]; float k = 1 / sq(std::max(l.width, .5f) * kPi / 180), p = luma(l.radiance) * kTau / k * (1 - std::exp(-2 * k)); g.lobe[i] = {normalize(l.dir), k, l.radiance, p}; tot += p; }
  g.envLum = tot; float un = grad > 0 ? .8f : .98f, lo = tot - grad; if (lo > 0) { float f = std::min(un, lo / tot) / lo; for (int i = 0; i < g.nlobe; i++) g.lobe[i].w *= f; }
  g.fogS = s.fog.scatter; g.fogA = s.fog.absorb; g.fogG = s.fog.g; g.fogO = s.cam.target; g.fogR = maxc(s.fog.scatter + s.fog.absorb) > 0 ? 3 * length(s.cam.pos - s.cam.target) : 0;
  // lights
  for (const Light& l : s.lights) { if (g.nlight >= kMaxLights || !(maxc(l.radiance) > 0)) continue; GLight q{}; q.pos = l.pos; q.type = int(l.type); q.radiance = l.radiance; q.soft = l.soft; q.radius = l.radius; q.visible = l.visible; q.twoSided = l.twoSided; q.tex = l.type == Light::Quad && l.tex < int(s.textures.size()) ? l.tex : -1;
    q.hu = length(l.u); q.hv = length(l.v); q.u = normalize(l.u); q.v = l.v - q.u * dot(l.v, q.u); q.v = normalize(q.v); q.n = cross(q.u, q.v); q.area = l.type == Light::Disk ? kPi * q.hu * q.hv : 4 * q.hu * q.hv; q.lum = std::max(luma(l.radiance), 1e-6f) * (1 - .55f * l.soft); g.light[g.nlight++] = q; }
  // textures, volumes, blackbody table
  F.tex = s.textures; if (F.tex.size() > 16) F.tex.resize(16); g.ntex = int(F.tex.size()); for (int i = 0; i < g.ntex; i++) g.tex[i] = {F.tex[i]->w, F.tex[i]->h, F.tex[i]->channels, F.tex[i]->repeat, nullptr};
  F.bb.resize(512); for (int i = 0; i < 512; i++) { float T = 500 + 8.f * i; F.bb[i] = blackbodyColor(T) * blackbodyPower(T); }
  for (auto& v : s.volumes) { size_t n = size_t(v.nx) * v.ny * v.nz; if (!n || g.nvol >= 2) continue; auto ok = [&](const std::vector<float>& a) { return a.size() == n; }; if (!ok(v.scatter)) v.scatter.clear(); if (!ok(v.absorb)) v.absorb.clear(); if (!ok(v.kelvin)) v.kelvin.clear(); if (!ok(v.glow)) v.glow.clear(); if (v.fire.size() != n) v.fire.clear(); if (v.fire.empty() || v.fireVel.empty() || v.fireVel.size() != size_t(v.vx) * v.vy * v.vz) v.fireVel.clear();
    GVol q{}; q.nx = v.nx; q.ny = v.ny; q.nz = v.nz; q.lo = v.lo; q.hi = v.hi; V3 ext = v.hi - v.lo; q.inv = V3(float(v.nx), float(v.ny), float(v.nz)) / ext; q.tx = v.tx; q.ty = v.ty; q.tz = v.tz; q.albedo = v.albedo; q.glowColor = v.glowColor; q.ss = v.scatterScale; q.as = v.absorbScale; q.es = v.emitScale; q.g = v.g; q.lightsSurfaces = v.lightsSurfaces; q.step = 1 / maxc(q.inv);
    q.vx = v.vx; q.vy = v.vy; q.vz = v.vz; q.fp = v.fireP; q.fp.shutter = v.fireVel.empty() ? 0.f : dt; g.motion |= q.fp.shutter > 0; const bool fire = !v.fire.empty(); if (fire) { v.absorb.clear(); v.kelvin.clear(); v.glow.clear(); }
    q.mx = (v.nx + 7) / 8; q.my = (v.ny + 7) / 8; q.mz = (v.nz + 7) / 8; auto& mj = F.maj[g.nvol]; mj.resize(size_t(q.mx) * q.my * q.mz);
    parallelFor(int(mj.size()), [&](int b) { int X = b % q.mx * 8, Y = b / q.mx % q.my * 8, Z = b / q.mx / q.my * 8; float a = 0, c = 0, gl = 0;
      for (int z = std::max(0, Z - 1); z < std::min(v.nz, Z + 9); z++) for (int y = std::max(0, Y - 1); y < std::min(v.ny, Y + 9); y++) for (int x = std::max(0, X - 1); x < std::min(v.nx, X + 9); x++) { size_t i = (size_t(z) * v.ny + y) * v.nx + x; if (!v.scatter.empty()) a = std::max(a, v.scatter[i]); if (!v.absorb.empty()) c = std::max(c, v.absorb[i]); if (!v.glow.empty()) gl = std::max(gl, v.glow[i]); }
      mj[b] = {a * v.scatterScale, fire ? fireBlockMax(q.fp, v.fire.data(), v.nx, v.ny, v.nz, q.inv, v.fireVel.empty() ? nullptr : v.fireVel.data(), v.vx, v.vy, v.vz, X, Y, Z) : std::max(c * v.absorbScale, gl > 0 ? 1e-6f : 0.f)}; }, 16);
    g.vol[g.nvol++] = q; F.vol.push_back(std::move(v)); }
  return F;
}
