// Inline implementation of scene_api.h (host only). Artists: include scene_api.h, not this.
#pragma once
#include <array>
#include <unordered_map>

inline V3 blackbodyColor(float T) {  // Planck locus fit (Kim et al.) -> xyY(1) -> linear sRGB, clipped
  T = clampf(T, 800.f, 25000.f);
  float t = 1000.f / std::max(T, 1667.f), x, y;
  x = T < 4000 ? ((-.2661239f * t - .2343589f) * t + .8776956f) * t + .179910f : ((-3.0258469f * t + 2.1070379f) * t + .2226347f) * t + .240390f;
  if (T < 2222) y = ((-1.1063814f * x - 1.34811020f) * x + 2.18555832f) * x - .20219683f;
  else if (T < 4000) y = ((-.9549476f * x - 1.37418593f) * x + 2.09137015f) * x - .16748867f;
  else y = ((3.0817580f * x - 5.87338670f) * x + 3.75112997f) * x - .37001483f;
  float X = x / y, Z = (1 - x - y) / y;
  V3 c{3.2406f * X - 1.5372f - .4986f * Z, -.9689f * X + 1.8758f + .0415f * Z, .0557f * X - .2040f + 1.0570f * Z};
  if (T < 1667) c = mix(V3(3.6f, .33f, 0), c, clampf((T - 800) / 867));  // deep red embers
  c = maxv(c, V3(0.f));
  return c / std::max(luma(c), 1e-4f);
}
inline float blackbodyPower(float T) { return T < 500 ? 0.f : std::exp(-25200.f * (1.f / T - 1.f / 1800.f)); }  // Wien at ~570 nm

inline Mesh& Mesh::computeNormals() {
  nrm.assign(pos.size(), V3(0.f));
  for (auto& f : tri) {  // angle weighted
    V3 p[3] = {pos[f.a], pos[f.b], pos[f.c]}; int id[3] = {f.a, f.b, f.c};
    V3 n = cross(p[1] - p[0], p[2] - p[0]); float l = length(n); if (!(l > 1e-30f)) continue; n /= l;
    for (int k = 0; k < 3; k++) {
      V3 e = p[(k + 1) % 3] - p[k], g = p[(k + 2) % 3] - p[k];
      nrm[id[k]] += n * std::acos(clampf(dot(e, g) / std::sqrt(std::max(dot(e, e) * dot(g, g), 1e-30f)), -1, 1));
    }
  }
  for (auto& n : nrm) n = normalize(n);
  return *this;
}
template <class T> inline void padTo(std::vector<T>& v, size_t n, T d) { if (v.size() < n) v.resize(n, d); }
inline Mesh& Mesh::append(const Mesh& o) {
  size_t n0 = pos.size(), n1 = n0 + o.pos.size();
  auto join = [&](auto& a, const auto& b, auto d) { if (a.empty() && b.empty()) return; padTo(a, n0, d); a.insert(a.end(), b.begin(), b.end()); padTo(a, n1, d); };
  if (nrm.empty() && n0) computeNormals();
  if (!o.nrm.empty() || n0 == 0) nrm.insert(nrm.end(), o.nrm.begin(), o.nrm.end());
  else { Mesh c = o; c.computeNormals(); nrm.insert(nrm.end(), c.nrm.begin(), c.nrm.end()); }
  if (tex.empty() && n0 && !o.tex.empty()) tex = pos;
  if (!tex.empty() || (!o.tex.empty() && !n0)) { const auto& b = o.tex.empty() ? o.pos : o.tex; tex.insert(tex.end(), b.begin(), b.end()); }
  join(col, o.col, V3(1.f)); join(w, o.w, 1.f); join(uv, o.uv, V2{}); join(vel, o.vel, V3(0.f));
  if (!rough.empty() || !o.rough.empty()) join(rough, o.rough, .4f);
  pos.insert(pos.end(), o.pos.begin(), o.pos.end());
  size_t t0 = tri.size(); tri.insert(tri.end(), o.tri.begin(), o.tri.end());
  for (size_t i = t0; i < tri.size(); i++) { tri[i].a += int(n0); tri[i].b += int(n0); tri[i].c += int(n0); }
  flat = flat || o.flat; motion = motion && o.motion;
  return *this;
}
inline Mesh& Mesh::apply(const Xf& x) {
  if (tex.empty()) tex = pos;
  parallelFor(int(pos.size()), [&](int i) { pos[i] = x.point(pos[i]); if (!nrm.empty()) nrm[i] = x.normal(nrm[i]) * (x.det() < 0 ? -1.f : 1.f); }, 8192);
  if (x.det() < 0) for (auto& f : tri) std::swap(f.b, f.c);
  return *this;
}
inline Mesh& Mesh::displace(const std::function<float(V3, V3)>& h) {
  if (nrm.empty()) computeNormals();
  if (tex.empty()) tex = pos;
  parallelFor(int(pos.size()), [&](int i) { pos[i] += nrm[i] * h(pos[i], nrm[i]); }, 1024);
  return computeNormals();
}
inline Mesh& Mesh::paint(const std::function<V3(V3, V3)>& c) {
  if (nrm.empty()) computeNormals();
  col.resize(pos.size()); parallelFor(int(pos.size()), [&](int i) { col[i] = c(pos[i], nrm[i]); }, 1024); return *this;
}
inline Mesh& Mesh::weight(const std::function<float(V3, V3)>& f) {
  if (nrm.empty()) computeNormals();
  w.resize(pos.size()); parallelFor(int(pos.size()), [&](int i) { w[i] = f(pos[i], nrm[i]); }, 1024); return *this;
}

// ---- scene ------------------------------------------------------------------------------------
inline void Scene::add(Mesh m, int mat, const Xf& x) {
  if (m.pos.empty() || m.tri.empty()) { m.pos.clear(); m.tri.clear(); }
  if (m.tex.empty()) m.tex = m.pos;
  if (m.nrm.empty() && !m.flat) m.computeNormals();
  m.apply(x);
  objs.push_back({std::move(m), mat});
}
inline Round& Scene::roundCone(V3 a, float ra, V3 b, float rb, int mat, V3 col, float w) {
  V3 r, q; onb(normalize(b - a), r, q);
  roundObj.push_back(int(rounds.size()));
  rounds.push_back({a, b, ra, rb, r, 0, length(b - a), col, w, mat});
  return rounds.back();
}
inline V3 catmull(V3 a, V3 b, V3 c, V3 d, float u) {
  float u2 = u * u, u3 = u2 * u;
  return (a * (-u3 + 2 * u2 - u) + b * (3 * u3 - 5 * u2 + 2) + c * (-3 * u3 + 4 * u2 + u) + d * (u3 - u2)) * .5f;
}
inline void Scene::curve(const std::vector<V3>& p, const std::vector<float>& r, int mat, int sub, V3 col, float w, const std::vector<V3>& vel) {
  int n = int(p.size()); if (n < 2 || r.empty()) return;
  roundObj.push_back(int(rounds.size()));
  auto P = [&](int i) { return i < 0 ? p[0] * 2.f - p[1] : (i >= n ? p[n - 1] * 2.f - p[n - 2] : p[i]); };
  auto R = [&](int i, float u) { return r.size() == 1 ? r[0] : mix(r[std::min(size_t(i), r.size() - 1)], r[std::min(size_t(i + 1), r.size() - 1)], u); };
  auto V = [&](int i, float u) { return vel.empty() ? V3(kAuto, 0, 0) : (vel.size() == 1 ? vel[0] : mix(vel[std::min(size_t(i), vel.size() - 1)], vel[std::min(size_t(i + 1), vel.size() - 1)], u)); };
  V3 ref(0.f), tmp; float s = 0;
  for (int i = 0; i + 1 < n; i++) for (int k = 0; k < sub; k++) {
    float u0 = float(k) / sub, u1 = float(k + 1) / sub;
    V3 a = catmull(P(i - 1), P(i), P(i + 1), P(i + 2), u0), b = catmull(P(i - 1), P(i), P(i + 1), P(i + 2), u1);
    V3 d = b - a; float l = length(d); if (l > 1e-12f) d /= l; else d = V3(0, 1, 0);
    if (rounds.size() == size_t(roundObj.back())) onb(d, ref, tmp);
    ref = ref - d * dot(ref, d); if (length2(ref) < 1e-8f) onb(d, ref, tmp); ref = normalize(ref);
    rounds.push_back({a, b, R(i, u0), R(i, u1), ref, s, s + l, col, w, mat, V(i, u0), V(i, u1)});
    s += l;
  }
}
inline Light& Scene::softbox(V3 pos, V3 at, float w, float h, V3 radiance, float soft, V3 up) {
  V3 n = normalize(at - pos); if (std::fabs(dot(n, normalize(up))) > .999f) up = std::fabs(n.x) < .9f ? V3(1, 0, 0) : V3(0, 0, 1);
  Light l; l.pos = pos; l.u = normalize(cross(up, n)); l.v = cross(n, l.u); l.u *= w * .5f; l.v *= h * .5f; l.radiance = radiance; l.soft = soft;
  return light(l);
}
inline Light& Scene::sphereLight(V3 pos, float r, V3 radiance, bool visible) {
  Light l; l.type = Light::Sphere; l.pos = pos; l.radius = r; l.radiance = radiance; l.visible = visible; l.soft = 0; return light(l);
}

// ---- mesh makers ------------------------------------------------------------------------------
inline Mesh makeSphere(float r, int subdiv) {
  const float a = .525731112f, b = .850650808f;
  Mesh m; m.pos = {{-a, b, 0}, {a, b, 0}, {-a, -b, 0}, {a, -b, 0}, {0, -a, b}, {0, a, b}, {0, -a, -b}, {0, a, -b}, {b, 0, -a}, {b, 0, a}, {-b, 0, -a}, {-b, 0, a}};
  m.tri = {{0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8}, {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
  for (int s = 0; s < subdiv; s++) {
    std::unordered_map<uint64_t, int> mid; mid.reserve(m.tri.size() * 2);
    auto M = [&](int i, int j) {
      uint64_t k = (uint64_t(std::min(i, j)) << 32) | uint32_t(std::max(i, j));
      auto [it, fresh] = mid.try_emplace(k, int(m.pos.size()));
      if (fresh) m.pos.push_back(normalize(m.pos[i] + m.pos[j]));
      return it->second;
    };
    std::vector<Tri> t; t.reserve(m.tri.size() * 4);
    for (auto f : m.tri) { int x = M(f.a, f.b), y = M(f.b, f.c), z = M(f.c, f.a); t.push_back({f.a, x, z}); t.push_back({f.b, y, x}); t.push_back({f.c, z, y}); t.push_back({x, y, z}); }
    m.tri.swap(t);
  }
  m.nrm = m.pos; for (auto& p : m.pos) p *= r;
  return m;
}
inline Mesh makeBox(V3 h, float bevel, int seg, int face) {
  // Each side is a grid; border rows wrap around the rounded edges. Welded by shared edge positions.
  bevel = std::min(bevel, std::min(h.x, std::min(h.y, h.z)) * .999f);
  std::vector<float> g;  // signed parameter: |g|<=1 flat part, beyond = angle fraction (0..1) around the edge
  int bs = bevel > 0 ? std::max(1, seg) : 0; face = std::max(1, face);
  for (int i = bs; i > 0; i--) g.push_back(-1 - float(i) / bs);
  for (int i = 0; i <= face; i++) g.push_back(-1 + 2.f * i / face);
  for (int i = 1; i <= bs; i++) g.push_back(1 + float(i) / bs);
  int n = int(g.size()); Mesh m; V3 in = h - bevel;
  for (int ax = 0; ax < 3; ax++) for (int sg = -1; sg <= 1; sg += 2) {
    int u = (ax + 1) % 3, v = (ax + 2) % 3, b0 = int(m.pos.size());
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) {
      auto cut = [](float q) { return clampf(q, -1, 1); }; auto ang = [](float q) { return std::tan((q - clampf(q, -1, 1)) * kPi * .25f); };
      V3 c(0.f), d(0.f); c[ax] = sg * in[ax]; c[u] = cut(g[i]) * in[u]; c[v] = cut(g[j]) * in[v];
      d[ax] = float(sg); d[u] = ang(g[i]); d[v] = ang(g[j]); d = normalize(d);
      m.pos.push_back(c + d * bevel); m.nrm.push_back(d);
    }
    for (int j = 0; j + 1 < n; j++) for (int i = 0; i + 1 < n; i++) {
      int a = b0 + j * n + i, b = a + 1, c = a + n + 1, d = a + n;
      if (sg > 0) { m.tri.push_back({a, b, c}); m.tri.push_back({a, c, d}); } else { m.tri.push_back({a, c, b}); m.tri.push_back({a, d, c}); }
    }
  }
  return m;
}
inline Mesh makeHeightfield(float w, float d, int nx, int nz, const std::function<float(float, float)>& y) {
  Mesh m; m.pos.resize(size_t(nx + 1) * (nz + 1)); m.uv.resize(m.pos.size()); m.tri.resize(size_t(nx) * nz * 2);
  parallelFor(nz + 1, [&](int j) { for (int i = 0; i <= nx; i++) {
    float X = w * (float(i) / nx - .5f), Z = d * (float(j) / nz - .5f); size_t k = size_t(j) * (nx + 1) + i;
    m.pos[k] = {X, y ? y(X, Z) : 0.f, Z}; m.uv[k] = {float(i) / nx, float(j) / nz}; } }, 4);
  for (int j = 0; j < nz; j++) for (int i = 0; i < nx; i++) {
    int a = j * (nx + 1) + i, b = a + 1, c = a + nx + 2, e = a + nx + 1; size_t k = (size_t(j) * nx + i) * 2;
    m.tri[k] = {a, c, b}; m.tri[k + 1] = {a, e, c}; }
  return m.computeNormals();
}
inline Mesh makePlane(float w, float d, int nx, int nz) { return makeHeightfield(w, d, nx, nz, nullptr); }
inline Mesh makeLathe(const std::vector<V2>& p, int around) {
  Mesh m; int n = int(p.size()); float L = 0; std::vector<float> s(n, 0.f);
  for (int i = 1; i < n; i++) s[i] = L += std::hypot(p[i].x - p[i - 1].x, p[i].y - p[i - 1].y);
  for (int i = 0; i < n; i++) for (int k = 0; k <= around; k++) {
    float a = kTau * (k == around ? 0 : k) / around; m.pos.push_back({p[i].x * std::cos(a), p[i].y, p[i].x * std::sin(a)}); m.uv.push_back({float(k) / around, L > 0 ? s[i] / L : 0}); }
  for (int i = 0; i + 1 < n; i++) for (int k = 0; k < around; k++) {
    int a = i * (around + 1) + k, b = a + 1, c = b + around + 1, d = a + around + 1;
    if (p[i].x > 1e-9f) m.tri.push_back({a, c, b});
    if (p[i + 1].x > 1e-9f) m.tri.push_back({a, d, c}); }
  // analytic profile normals: smooth where the profile turns gently, so add short bevel points for hard edges
  std::vector<V2> pn(n);
  for (int i = 0; i < n; i++) { V2 a = p[std::max(i - 1, 0)], b = p[std::min(i + 1, n - 1)], q{0, 0};
    auto acc = [&](V2 u, V2 v) { float dx = v.x - u.x, dy = v.y - u.y, l = std::hypot(dx, dy); if (l > 1e-12f) { float wt = 1 / l; q.x += dy / l * wt; q.y -= dx / l * wt; } };
    if (i > 0) acc(a, p[i]);
    if (i + 1 < n) acc(p[i], b);
    float l = std::hypot(q.x, q.y); pn[i] = l > 0 ? V2{q.x / l, q.y / l} : V2{1, 0}; if (p[i].x <= 1e-9f) pn[i] = {0, i == 0 ? -1.f : 1.f}; }
  for (int i = 0; i < n; i++) for (int k = 0; k <= around; k++) { float a = kTau * (k == around ? 0 : k) / around; m.nrm.push_back({pn[i].x * std::cos(a), pn[i].y, pn[i].x * std::sin(a)}); }
  return m;
}
inline Mesh makeFrustum(float r0, float r1, float h, int around, float bevel) {
  std::vector<V2> p; float b = std::max(bevel, 1e-4f * std::max(std::max(r0, r1), h)); int q = bevel > 0 ? 6 : 1;
  b = std::min(b, .49f * h);
  p.push_back({0, 0});
  if (r0 > b) { p.push_back({(r0 - b) * .5f, 0}); for (int i = 0; i <= q; i++) { float a = kPi * .5f * i / q; p.push_back({r0 - b + b * std::sin(a), b - b * std::cos(a)}); } }
  if (r1 > b) { for (int i = 0; i <= q; i++) { float a = kPi * .5f * i / q; p.push_back({r1 - b + b * std::cos(a), h - b + b * std::sin(a)}); } p.push_back({(r1 - b) * .5f, h}); }
  p.push_back({0, h});
  return makeLathe(p, around);
}
inline Mesh makeTube(const std::vector<V3>& c, const std::vector<float>& r, int around, bool caps, bool closed) {
  Mesh m; int n = int(c.size()); if (n < 2) return m;
  auto rad = [&](int i) { return r[std::min(size_t(i), r.size() - 1)]; };
  V3 u, v; float s = 0; V3 u0;
  for (int i = 0; i < n; i++) {
    V3 d = closed ? c[(i + 1) % n] - c[(i + n - 1) % n] : c[std::min(i + 1, n - 1)] - c[std::max(i - 1, 0)]; d = normalize(d);
    if (i == 0) { onb(d, u, v); u0 = u; } else { u = u - d * dot(u, d); u = normalize(u); v = cross(d, u); s += length(c[i] - c[i - 1]); }
    float dr = (rad(std::min(i + 1, n - 1)) - rad(std::max(i - 1, 0))) / std::max(length(c[std::min(i + 1, n - 1)] - c[std::max(i - 1, 0)]), 1e-9f);
    for (int k = 0; k <= around; k++) { float a = kTau * (k == around ? 0 : k) / around; V3 e = u * std::cos(a) + v * std::sin(a);
      m.pos.push_back(c[i] + e * rad(i)); m.nrm.push_back(normalize(e - d * dr)); m.tex.push_back({rad(i) * std::cos(a), s, rad(i) * std::sin(a)}); m.uv.push_back({float(k) / around, s}); }
  }
  int W = around + 1;
  for (int i = 0; i + 1 < n + (closed ? 1 : 0); i++) for (int k = 0; k < around; k++) { int j = (i + 1) % n, a = i * W + k, b = a + 1, d = j * W + k, e = d + 1; m.tri.push_back({a, b, e}); m.tri.push_back({a, e, d}); }
  if (caps && !closed) for (int end = 0; end < 2; end++) {
    int i = end ? n - 1 : 0, b0 = int(m.pos.size()); V3 d = normalize(end ? c[n - 1] - c[n - 2] : c[0] - c[1]);
    m.pos.push_back(c[i]); m.nrm.push_back(d); m.tex.push_back({0, m.tex[i * W].y, 0}); m.uv.push_back({0, 0});
    for (int k = 0; k <= around; k++) { m.pos.push_back(m.pos[i * W + k]); m.nrm.push_back(d); m.tex.push_back(m.tex[i * W + k]); m.uv.push_back(m.uv[i * W + k]); }
    for (int k = 0; k < around; k++) m.tri.push_back(end ? Tri{b0, b0 + 1 + k, b0 + 2 + k} : Tri{b0, b0 + 2 + k, b0 + 1 + k});
  }
  return m;
}
inline Mesh makeTorus(float R, float r, int around, int tube) {
  Mesh m;
  for (int i = 0; i <= around; i++) for (int k = 0; k <= tube; k++) { float a = kTau * (i % around) / around, b = kTau * (k % tube) / tube; V3 e{std::cos(a), 0, std::sin(a)}, n = e * std::cos(b) + V3(0, std::sin(b), 0); m.pos.push_back(e * R + n * r); m.nrm.push_back(n); m.uv.push_back({float(i) / around, float(k) / tube}); }
  for (int i = 0; i < around; i++) for (int k = 0; k < tube; k++) { int a = i * (tube + 1) + k, b = a + 1, c = a + tube + 1, d = c + 1; m.tri.push_back({a, b, d}); m.tri.push_back({a, d, c}); }
  return m;
}
inline Mesh makeSdf(const std::function<float(V3)>& user, V3 lo, V3 hi, float h, float lip) {  // sparse naive surface nets
  V3 bc = (lo + hi) * .5f, bh = (hi - lo) * .5f - h * .5f;
  auto f = [&](V3 p) { return std::max(user(p), maxc(absv(p - bc) - bh)); };  // closed at the box
  constexpr int B = 8; Mesh m; m.motion = false;
  int nx = std::max(1, int(std::ceil((hi.x - lo.x) / h / B))), ny = std::max(1, int(std::ceil((hi.y - lo.y) / h / B))), nz = std::max(1, int(std::ceil((hi.z - lo.z) / h / B)));
  float reach = lip * h * (B * .5f + 1) * 1.7320508f;
  int NB = nx * ny * nz; std::vector<uint8_t> act(NB, 0);
  auto P = [&](int x, int y, int z) { return lo + V3(float(x), float(y), float(z)) * h; };
  parallelFor(NB, [&](int b) { int x = b % nx, y = b / nx % ny, z = b / nx / ny; act[b] = std::fabs(f(lo + V3(x + .5f, y + .5f, z + .5f) * (h * B))) <= reach; }, 32);
  std::vector<int> list; for (int b = 0; b < NB; b++) if (act[b]) list.push_back(b);
  struct Blk { std::vector<int> id; std::vector<V3> v; std::vector<std::array<int, 4>> q; int base = 0; };
  std::vector<Blk> bl(list.size()); std::vector<int> where(NB, -1); for (size_t i = 0; i < list.size(); i++) where[list[i]] = int(i);
  int NX = nx * B, NY = ny * B, NZ = nz * B;
  constexpr int S = B + 1;  // corners per block side
  std::vector<std::vector<float>> val(list.size());
  parallelFor(int(list.size()), [&](int i) {
    int b = list[i], X = b % nx * B, Y = b / nx % ny * B, Z = b / nx / ny * B; auto& d = val[i]; d.resize(S * S * S);
    for (int z = 0; z < S; z++) for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
      float q = f(P(X + x, Y + y, Z + z));
      d[(z * S + y) * S + x] = q == 0 ? 1e-9f : q; }
    auto& k = bl[i]; k.id.assign(B * B * B, -1);
    for (int z = 0; z < B; z++) for (int y = 0; y < B; y++) for (int x = 0; x < B; x++) {
      float c[8]; int mask = 0; for (int q = 0; q < 8; q++) { c[q] = d[((z + (q >> 2)) * S + y + ((q >> 1) & 1)) * S + x + (q & 1)]; mask |= (c[q] < 0) << q; }
      if (mask == 0 || mask == 255) continue;
      V3 s(0.f); int cnt = 0;
      for (int a = 0; a < 8; a++) for (int ax = 0; ax < 3; ax++) if (!(a >> ax & 1)) { int e = a | 1 << ax; if ((c[a] < 0) != (c[e] < 0)) { V3 q(float(a & 1), float(a >> 1 & 1), float(a >> 2)); q[ax] += c[a] / (c[a] - c[e]); s += q; cnt++; } }
      V3 p = P(X + x, Y + y, Z + z) + s * (h / cnt);
      k.id[(z * B + y) * B + x] = int(k.v.size()); k.v.push_back(p); } }, 1);
  int tot = 0; for (auto& k : bl) { k.base = tot; tot += int(k.v.size()); }
  auto vid = [&](int x, int y, int z) { if (x < 0 || y < 0 || z < 0 || x >= NX || y >= NY || z >= NZ) return -1; int b = where[(z / B * ny + y / B) * nx + x / B]; if (b < 0) return -1; int q = bl[b].id[(z % B * B + y % B) * B + x % B]; return q < 0 ? -1 : q + bl[b].base; };
  m.pos.resize(tot); m.nrm.resize(tot);
  parallelFor(int(list.size()), [&](int i) {
    auto& k = bl[i]; float e = h * .5f;
    for (size_t j = 0; j < k.v.size(); j++) {
      V3 p = k.v[j], g;
      for (int it = 0; it < 2; it++) {  // pull onto the true surface, then shade with the true gradient
        g = {f(p + V3(e, 0, 0)) - f(p - V3(e, 0, 0)), f(p + V3(0, e, 0)) - f(p - V3(0, e, 0)), f(p + V3(0, 0, e)) - f(p - V3(0, 0, e))}; g /= 2 * e;
        float l2 = length2(g); if (it || l2 < 1e-12f) break; V3 st = g * (f(p) / l2); float l = length(st); p -= st * std::min(1.f, .5f * h / std::max(l, 1e-20f)); }
      m.pos[k.base + j] = p; m.nrm[k.base + j] = normalize(g); }
    int b = list[i], X = b % nx * B, Y = b / nx % ny * B, Z = b / nx / ny * B; auto& d = val[i];
    for (int z = 0; z < B; z++) for (int y = 0; y < B; y++) for (int x = 0; x < B; x++) for (int ax = 0; ax < 3; ax++) {
      int o[3] = {x, y, z}; float c0 = d[(z * S + y) * S + x]; o[ax]++; float c1 = d[(o[2] * S + o[1]) * S + o[0]]; if ((c0 < 0) == (c1 < 0)) continue;
      int g[3] = {X + x, Y + y, Z + z}, u = (ax + 1) % 3, v = (ax + 2) % 3, q[4];
      for (int c = 0; c < 4; c++) { int w[3] = {g[0], g[1], g[2]}; if (c == 1 || c == 2) {} else w[u]--; if (c >= 2) {} else w[v]--; q[c] = vid(w[0], w[1], w[2]); }
      if (q[0] < 0 || q[1] < 0 || q[2] < 0 || q[3] < 0) continue;
      if (c0 < 0) k.q.push_back({q[0], q[1], q[2], q[3]}); else k.q.push_back({q[3], q[2], q[1], q[0]}); } }, 1);
  for (auto& k : bl) for (auto& q : k.q) {
    if (length2(m.pos[q[0]] - m.pos[q[2]]) < length2(m.pos[q[1]] - m.pos[q[3]])) { m.tri.push_back({q[0], q[1], q[2]}); m.tri.push_back({q[0], q[2], q[3]}); }
    else { m.tri.push_back({q[1], q[2], q[3]}); m.tri.push_back({q[1], q[3], q[0]}); } }
  return m;
}
