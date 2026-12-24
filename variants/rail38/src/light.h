// Area lights (solid-angle sampled softboxes), sphere lights, gradient + lobe environment.
#pragma once
#include "surface.h"

struct SphQuad { V3 o, x, y, z; float z0, x0, y0, x1, y1, b0, b1, k, S; bool ok; };  // Urena et al. 2013
MHD SphQuad sphQuad(const GLight& L, V3 o) {
  SphQuad q; q.o = o; q.x = L.u; q.y = L.v; q.z = cross(L.u, L.v); V3 d = L.pos - L.u * L.hu - L.v * L.hv - o;
  q.z0 = dot(d, q.z); if (q.z0 > 0) { q.z = -q.z; q.z0 = -q.z0; }
  q.x0 = dot(d, q.x); q.y0 = dot(d, q.y); q.x1 = q.x0 + 2 * L.hu; q.y1 = q.y0 + 2 * L.hv;
  float n0 = -q.y0 / sqrtf(q.z0 * q.z0 + q.y0 * q.y0), n1 = q.x1 / sqrtf(q.z0 * q.z0 + q.x1 * q.x1), n2 = q.y1 / sqrtf(q.z0 * q.z0 + q.y1 * q.y1), n3 = -q.x0 / sqrtf(q.z0 * q.z0 + q.x0 * q.x0);
  auto ac = [](float x) { return acosf(clampf(x, -1, 1)); };
  float g0 = ac(-n0 * n1), g1 = ac(-n1 * n2), g2 = ac(-n2 * n3), g3 = ac(-n3 * n0);
  q.b0 = n0; q.b1 = n2; q.k = kTau - g2 - g3; q.S = g0 + g1 - q.k; q.ok = q.z0 < -1e-5f && q.S > 2e-3f; return q;
}
MHD V3 sphQuadPoint(const SphQuad& q, V2 u) {
  float au = u.x * q.S + q.k, fu = (cosf(au) * q.b0 - q.b1) / sinf(au), cu = clampf(1 / sqrtf(fu * fu + q.b0 * q.b0) * (fu > 0 ? 1.f : -1.f), -1, 1);
  float xu = clampf(-(cu * q.z0) / mx(sqrtf(1 - cu * cu), 1e-7f), q.x0, q.x1), d = sqrtf(xu * xu + q.z0 * q.z0);
  float h0 = q.y0 / sqrtf(d * d + q.y0 * q.y0), h1 = q.y1 / sqrtf(d * d + q.y1 * q.y1), hv = h0 + u.y * (h1 - h0), hv2 = hv * hv, yv = hv2 < 1 - 1e-6f ? hv * d / sqrtf(1 - hv2) : q.y1;
  return q.o + q.x * xu + q.y * yv + q.z * q.z0;
}
MHD V3 lightRad(const GScene& S, const GLight& L, float a, float b, float* cover = nullptr) {  // a,b in -1..1 on the card; cover = opacity at a soft edge
  float k = 1;
  if (L.soft > 0) {
    float r2 = a * a + b * b; k = mix(1.f, expf(-1.6f * r2), .6f * L.soft); float e = mx(L.soft * .8f, 1e-3f);
    float g = L.type == 1 ? smoothstep(1.f, 1.f - e, sqrtf(r2)) : smoothstep(1.f, 1.f - e, fabsf(a)) * smoothstep(1.f, 1.f - e, fabsf(b)); k *= g; if (cover) *cover = g;
  }
  V3 c = L.radiance * k; if (L.tex >= 0) c *= texLook(S.tex[L.tex], {.5f + .5f * a, .5f - .5f * b}); return c;
}
MHD float lightHit(const GScene& S, const GLight& L, V3 o, V3 d, float tmax, V3& rad, float* cover = nullptr) {  // -1 = miss
  if (L.type == 2) { V3 m = L.pos - o; float b = dot(m, d); V3 e = m - d * b; float D = L.radius * L.radius - dot(e, e); if (D <= 0) return -1; float t = b - sqrtf(D); if (t <= 1e-6f || t >= tmax) return -1; rad = L.radiance; return t; }
  float c = dot(d, L.n); if (c >= -1e-7f && !L.twoSided) return -1; if (fabsf(c) < 1e-7f) return -1;
  float t = dot(L.pos - o, L.n) / c; if (t <= 1e-6f || t >= tmax) return -1;
  V3 q = o + d * t - L.pos; float a = dot(q, L.u) / L.hu, b = dot(q, L.v) / L.hv; if (L.type == 1 ? a * a + b * b > 1 : (fabsf(a) > 1 || fabsf(b) > 1)) return -1;
  rad = lightRad(S, L, a, b, cover); return t;
}
MHD float lightEst(const GLight& L, V3 p) {  // selection importance ~ received irradiance
  V3 d = L.pos - p; float d2 = dot(d, d); if (L.type == 2) return L.lum * kPi * L.radius * L.radius / mx(d2, L.radius * L.radius);
  float h = -dot(d, L.n); if (h <= 0) { if (!L.twoSided) return 0; h = -h; } float A = L.area, r2 = d2 + .1f * A;
  return L.lum * A * mx(h, .05f * sqrtf(A)) / (r2 * sqrtf(r2));
}
// n = surface normal when only the side facing n can receive light, else 0: lights below the horizon are never picked
MHD float lightEstN(const GLight& L, V3 p, V3 n) {
  float e = lightEst(L, p); if (e <= 0 || (n.x == 0 && n.y == 0 && n.z == 0)) return e; V3 d = L.pos - p; float l = mx(length(d), 1e-12f), c = dot(d, n) / l, R = L.type == 2 ? L.radius : (L.type == 1 ? mx(L.hu, L.hv) : sqrtf(L.hu * L.hu + L.hv * L.hv)), s = mn(R / l, 1.f);
  if (R >= l) return e * mx(c, .25f); if (c <= -s) return 0; return e * mx(c >= s ? c : sq(c + s) / (4 * s), .05f);
}
MHD float lightTotal(const GScene& S, V3 p, V3 n) { float s = S.envLum; for (int i = 0; i < S.nlight; i++) s += lightEstN(S.light[i], p, n); return s; }
MHD float lightPdfDir(const GLight& L, V3 o, V3 d, float t) {  // solid-angle pdf of having sampled direction d
  if (L.type == 2) { float s2 = L.radius * L.radius / mx(length2(L.pos - o), 1e-20f); if (s2 >= 1) return 1 / (4 * kPi); float c1 = s2 < 1e-3f ? s2 * (.5f + s2 * .125f) : 1 - sqrtf(1 - s2); return 1 / (kTau * c1); }
  if (L.type == 0) { SphQuad q = sphQuad(L, o); if (q.ok) return 1 / q.S; }
  return t * t / mx(fabsf(dot(d, L.n)) * L.area, 1e-20f);
}
MHD bool sampleLight(const GScene& S, const GLight& L, V3 o, V2 u, V3& wi, float& dist, V3& rad, float& pdf) {
  if (L.type == 2) {
    V3 m = L.pos - o; float d2 = dot(m, m), s2 = L.radius * L.radius / mx(d2, 1e-20f); if (s2 >= 1) return false; V3 w = m / sqrtf(d2), t, b; onb(w, t, b);
    float c1 = s2 < 1e-3f ? s2 * (.5f + s2 * .125f) : 1 - sqrtf(1 - s2), k = u.x * c1, c = 1 - k, s = sqrtf(mx(0.f, k * (2 - k))), p = kTau * u.y; wi = normalize(t * (s * cosf(p)) + b * (s * sinf(p)) + w * c);
    float B = dot(m, wi); V3 e = m - wi * B; dist = B - sqrtf(mx(0.f, L.radius * L.radius - dot(e, e))); rad = L.radiance; pdf = 1 / (kTau * c1); return true;
  }
  V3 p; bool sph = false; SphQuad q;
  if (L.type == 0) { q = sphQuad(L, o); sph = q.ok; p = sph ? sphQuadPoint(q, u) : L.pos + L.u * (L.hu * (2 * u.x - 1)) + L.v * (L.hv * (2 * u.y - 1)); }
  else { V2 d = disk(u); p = L.pos + L.u * (L.hu * d.x) + L.v * (L.hv * d.y); }
  V3 d = p - o; dist = length(d); if (dist < 1e-9f) return false; wi = d / dist; float c = dot(wi, L.n); if (c >= -1e-7f && !L.twoSided) return false; if (fabsf(c) < 1e-7f) return false;
  V3 r = p - L.pos; rad = lightRad(S, L, clampf(dot(r, L.u) / L.hu, -1, 1), clampf(dot(r, L.v) / L.hv, -1, 1)); pdf = sph ? 1 / q.S : dist * dist / (fabsf(c) * L.area); return true;
}
MHD V3 envRad(const GScene& S, V3 d) {
  V3 c = d.y > 0 ? mix(S.envHor, S.envTop, smoothstep(0, 1, d.y)) : mix(S.envHor, S.envBot, smoothstep(0, 1, -d.y));
  for (int i = 0; i < S.nlobe; i++) c += S.lobe[i].radiance * expf(S.lobe[i].k * (dot(d, S.lobe[i].dir) - 1)); return c;
}
MHD float envPdf(const GScene& S, V3 d) {
  float w0 = 1, p = 0; for (int i = 0; i < S.nlobe; i++) { const GLobe& L = S.lobe[i]; w0 -= L.w; p += L.w * L.k / (kTau * (1 - expf(-2 * L.k))) * expf(L.k * (dot(d, L.dir) - 1)); }
  return p + mx(w0, 0.f) / (4 * kPi);
}
MHD V3 envSample(const GScene& S, V2 u) {
  float x = u.x, w0 = 1; for (int i = 0; i < S.nlobe; i++) { const GLobe& L = S.lobe[i];
    if (x < L.w) { x /= L.w; float c = clampf(1 + logf(mx(1e-20f, x + (1 - x) * expf(-2 * L.k))) / L.k, -1, 1), s = sqrtf(mx(0.f, 1 - c * c)), p = kTau * u.y; V3 t, b; onb(L.dir, t, b); return normalize(t * (s * cosf(p)) + b * (s * sinf(p)) + L.dir * c); }
    x -= L.w; w0 -= L.w; }
  return sphereDir({clampf(x / mx(w0, 1e-9f), 0, .9999999f), u.y});
}
