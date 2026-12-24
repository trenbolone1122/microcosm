// Layered material: coat / sheen / GGX metal-dielectric / diffuse / SSS / thin sheets / rough glass / thin film.
#pragma once
#include "surface.h"
#include "soap_device.h"

MHD V3 filmR(const GScene& S, const GMat& m, float nm, float c) {
  if (m.userLut >= 0) return maxv(texLook(S.tex[m.userLut], {clampf(nm / m.filmLutMax), clampf(c)}), V3(0.f));
  const V3* L = S.filmLut + size_t(m.filmLut) * kLutH * kLutC;
  float x = clampf(nm / m.filmLutMax) * (kLutH - 1), y = clampf(c) * (kLutC - 1); int X = int(mn(x, kLutH - 2.f)), Y = int(mn(y, kLutC - 2.f)); x -= X; y -= Y;
  return mix(mix(L[Y * kLutH + X], L[Y * kLutH + X + 1], x), mix(L[(Y + 1) * kLutH + X], L[(Y + 1) * kLutH + X + 1], x), y);
}
MHD float fresnel(float c, float ei, float et) {  // c = cos on the ei side, >= 0
  float r = ei / et, s2 = r * r * (1 - c * c); if (s2 >= 1) return 1;
  float ct = sqrtf(1 - s2), a = (ei * c - et * ct) / (ei * c + et * ct), b = (et * c - ei * ct) / (et * c + ei * ct); return .5f * (a * a + b * b);
}
MHD V3 schlick(V3 f0, float c) { return f0 + (V3(clampf(maxc(f0) * 50.f)) - f0) * pow5(clampf(1 - c)); }
MHD V2 envE(const GScene& S, float rough, float nv) {  // baked: albedo = F0*x + F90*y
  float x = sqrtf(clampf(nv)) * (kGgxE - 1), y = clampf(rough) * (kGgxE - 1); int X = int(mn(x, kGgxE - 2.f)), Y = int(mn(y, kGgxE - 2.f)); x -= X; y -= Y;
  const V2 *a = S.ggxE + Y * kGgxE + X, *b = a + kGgxE; auto l = [&](float p, float q, float r, float s) { return mix(mix(p, q, x), mix(r, s, x), y); };
  return {l(a[0].x, a[1].x, b[0].x, b[1].x), l(a[0].y, a[1].y, b[0].y, b[1].y)};
}
struct Bsdf {
  const GMat* m; V3 ng, ns, T, B;  // all on the wo side
  V3 base, F0, specE, sheen, emit, tint; float metal, ax, ay, trans, diffTrans, coat, coatA, sss, film, msc, eI, eT;
  bool thin, smooth, coatSmooth; float pc, ps, pd, pt, pr0;  // pr0 = minimum reflect share of the glass lobe
};
struct BSample { V3 wi, weight; float pdf; int type; };
enum { B_NONE, B_REFLECT, B_MIRROR, B_STRAIGHT, B_REFRACT, B_REFRACT_DELTA, B_SSS, B_THINDIFF };

MHD Bsdf makeBsdf(const GScene& S, Surf& s, V3 wo, float eI, float eT, float fw, int depth, bool reg = false) {
  const GMat& m = S.mat[s.mat]; Bsdf b; b.m = &m; b.thin = m.flags & F_THIN; b.eI = eI; b.eT = eT;
  bool front = dot(wo, s.ng) >= 0; float sgn = front ? 1.f : -1.f; float film = m.film;
  if (m.flags & F_SOAP) { film = soapFilmNm(s.tex, s.col, s.w, m.film); s.col = V3(1.f); s.w = 1; }
  V3 base = m.color * s.col; float rough = s.rough >= 0 ? s.rough : m.rough, metal = m.metal, trans = m.trans, coat = m.coat, sss = m.sss, em = 1, gx = 0, gy = 0;
  if (m.colorTex >= 0) base *= texLook(S.tex[m.colorTex], s.uv);
  if (m.roughTex >= 0) rough *= texLook(S.tex[m.roughTex], s.uv).x;
  if (m.filmTex >= 0) film += texLook(S.tex[m.filmTex], s.uv).x;
  if (m.bumpTex >= 0) { const GTex& t = S.tex[m.bumpTex]; float du = mx(length(V3(s.UX.x * t.w, s.UX.y * t.h, 0)), length(V3(s.UY.x * t.w, s.UY.y * t.h, 0))), e = mx(fw * .7f, .5f / mx(du, 1e-9f)), h = texLook(t, s.uv).x;
    gx += (texLook(t, {s.uv.x + s.UX.x * e, s.uv.y + s.UX.y * e}).x - h) * m.bumpScale / e; gy += (texLook(t, {s.uv.x + s.UY.x * e, s.uv.y + s.UY.y * e}).x - h) * m.bumpScale / e; }
  for (int i = 0; i < m.ndet; i++) {
    const GDetail& d = S.det[m.det0 + i]; float k = d.useW ? s.w : 1.f;
    float fade = d.bump != 0 ? smoothstep(1.2f, .3f, fw / d.minSize) : 0.f, e = mx(fw * .7f, d.minSize * .012f), v3[3] = {0, 0, 0};
    for (int tap = 0; tap < (fade > 0 ? 3 : 1); tap++) v3[tap] = clampf((detailValue(d, tap == 0 ? s.tex : s.tex + (tap == 1 ? s.TX : s.TY) * e, fw) - d.lo) * d.invRange) * k;
    float v = v3[0]; base = mix(base, d.color, clampf(v * d.colorMix)); rough += v * d.rough; metal += v * d.metal; trans += v * d.trans; coat += v * d.coat; sss += v * d.sss; film += v * d.film; em *= mix(1.f, v, d.emit);
    if (fade > 0) { gx += fade * d.bump * (v3[1] - v) / e; gy += fade * d.bump * (v3[2] - v) / e; }
  }
  metal = clampf(metal); trans = clampf(trans) * (1 - metal); b.coat = clampf(coat); b.sss = b.thin ? 0.f : clampf(sss); b.metal = metal; b.trans = trans; b.diffTrans = b.thin ? m.diffTrans : 0.f;
  base = minv(maxv(base, V3(0.f)), V3(1.f)); rough = clampf(rough, 0.f, 1.f); float cr = m.coatRough; if (reg) { cr = mx(cr, .25f); if (trans <= 0) rough = mx(rough, .25f); }  // after a diffuse bounce: no sharp secondary highlights, no fireflies
  b.emit = m.emit * (s.w * em) * ((m.flags & F_EMITCOL) ? s.col : V3(1.f));
  if (gx != 0 || gy != 0) s.ns = normalize(s.ns - (s.X * gx + s.Y * gy));
  b.ng = s.ng * sgn; b.ns = s.ns * sgn;
  if (dot(b.ns, wo) < .02f || dot(reflect(-wo, b.ns), b.ng) < .005f) {  // keep mirror directions above the surface
    float a = 0, c = 1; V3 n0 = b.ns; for (int i = 0; i < 6; i++) { float t = .5f * (a + c); V3 n = normalize(mix(n0, b.ng, t)); if (dot(n, wo) < .02f || dot(reflect(-wo, n), b.ng) < .005f) a = t; else c = t; } b.ns = normalize(mix(n0, b.ng, c)); }
  V3 ta = s.X * dot(m.anisoAxis, s.TX) + s.Y * dot(m.anisoAxis, s.TY); ta = ta - b.ns * dot(ta, b.ns);
  if (m.aniso > 0 && length2(ta) > 1e-8f) { b.B = normalize(ta); b.T = cross(b.B, b.ns); } else onb(b.ns, b.T, b.B);
  float a = rough * rough; b.smooth = rough < .02f; a = mx(a, 4e-4f); float asp = sqrtf(1 - .9f * m.aniso); b.ax = mn(1.f, a / asp); b.ay = mx(4e-4f, a * asp);
  b.coatSmooth = cr < .02f; b.coatA = mx(sq(cr), 4e-4f); b.sheen = m.sheenColor * m.sheen;
  b.base = base; b.film = film; float r0 = sq((eT - eI) / (eT + eI)) * m.spec; b.F0 = mix(V3(mn(r0, 1.f)), base, metal);
  float nv = clampf(dot(b.ns, wo), 1e-3f, 1.f); V2 E = envE(S, rough, nv); V3 f0 = film > 0 && trans < 1 ? filmR(S, m, film, nv) : b.F0;
  b.msc = clampf(1 / mx(E.x + E.y, .2f) - 1, 0, 2); b.specE = minv((f0 * E.x + V3(clampf(maxc(f0) * 50.f) * E.y)) * (V3(1.f) + f0 * b.msc), V3(1.f));
  b.tint = V3(sqrtf(base.x), sqrtf(base.y), sqrtf(base.z)); if (b.thin) b.tint = base;
  V2 Ec = envE(S, cr, nv); float cE = b.coat * (.04f * Ec.x + Ec.y);
  float sp = luma(b.specE), df = (1 - metal) * (1 - sp) * mx(luma(base), .05f);
  b.pc = cE > 0 ? mx(cE, .12f * b.coat) : 0; b.pt = trans; b.ps = (1 - trans) * (sp > 1e-4f ? mx(sp, .12f) : 0.f); b.pd = (1 - trans) * (df + .15f * luma(b.sheen)); 
  float n = b.pc + b.ps + b.pd + b.pt; if (n <= 0) { b.pd = 1; n = 1; } n = 1 / n; b.pc *= n; b.ps *= n; b.pd *= n; b.pt *= n; b.pr0 = depth < 2 ? .25f : .02f;
  return b;
}
MHD bool hasNonDelta(const Bsdf& b) { return !(b.smooth && b.pd < 1e-6f && (b.pc <= 0 || b.coatSmooth)); }

// GGX helpers in the local frame (z = normal)
MHD V3 toL(const Bsdf& b, V3 v) { return {dot(v, b.T), dot(v, b.B), dot(v, b.ns)}; }
MHD V3 toW(const Bsdf& b, V3 v) { return b.T * v.x + b.B * v.y + b.ns * v.z; }
MHD float ggxD(V3 h, float ax, float ay) { float k = sq(h.x / ax) + sq(h.y / ay) + h.z * h.z; return kInvPi / (ax * ay * k * k); }
MHD float ggxL(V3 v, float ax, float ay) { return .5f * (sqrtf(1 + (sq(v.x * ax) + sq(v.y * ay)) / mx(v.z * v.z, 1e-12f)) - 1); }
MHD V3 ggxVndf(V3 v, float ax, float ay, V2 u) {  // Dupuy & Benyoub spherical caps
  V3 w = normalize(V3(v.x * ax, v.y * ay, v.z)); float p = kTau * u.x, z = (1 - u.y) * (1 + w.z) - w.z, s = sqrtf(clampf(1 - z * z));
  V3 h = V3(s * cosf(p), s * sinf(p), z) + w; return normalize(V3(h.x * ax, h.y * ay, h.z));
}
MHD V3 glassF(const GScene& S, const Bsdf& b, float c) {
  V3 F; if (b.film > 0) F = filmR(S, *b.m, b.film, c); else F = V3(fresnel(c, b.eI, b.eT) );
  if (b.thin && b.film <= 0) F = V3(2 * F.x / (1 + F.x)); 
  return b.film > 0 && !b.thin && fresnel(c, b.eI, b.eT) >= 1 ? V3(1.f) : F;
}
MHD float glassPr(const Bsdf& b, V3 F) { float f = maxc(F); return f >= 1 ? 1.f : (b.film > 0 && b.thin && b.pr0 > .1f ? .5f : clampf(mx(f, b.pr0), 0.f, .97f)); }

// f * |cos| for all non-delta lobes, plus the combined sampling pdf
MHD V3 evalBsdf(const GScene& S, const Bsdf& b, V3 wo, V3 wi, float& pdf) {
  pdf = 0; V3 v = toL(b, wo), l = toL(b, wi), f(0.f); if (v.z <= 1e-6f) return f; float gl = dot(b.ng, wi), nv = v.z, nl = l.z;
  if (nl > 1e-6f && gl > 0) {
    V3 h = normalize(v + l); float hv = clampf(dot(h, v)); V3 below(1.f);
    if (b.coat > 0) {
      if (!b.coatSmooth && b.pc > 0) { float D = ggxD(h, b.coatA, b.coatA), Lv = ggxL(v, b.coatA, b.coatA), Ll = ggxL(l, b.coatA, b.coatA); f += V3(b.coat * (.04f + .96f * pow5(1 - hv)) * D / (4 * nv * (1 + Lv + Ll))); pdf += b.pc * D / (4 * nv * (1 + Lv)); }
      below = V3((1 - b.coat * (.04f + .96f * pow5(1 - nv))) * (1 - b.coat * (.04f + .96f * pow5(1 - nl))));
    }
    if (!b.smooth && (b.ps > 0 || b.pt > 0)) {
      float D = ggxD(h, b.ax, b.ay), Lv = ggxL(v, b.ax, b.ay), Ll = ggxL(l, b.ax, b.ay), G = D / (4 * nv * (1 + Lv + Ll)), P = D / (4 * nv * (1 + Lv));
      if (b.ps > 0) { V3 F = b.film > 0 ? filmR(S, *b.m, b.film, hv) : schlick(b.F0, hv); f += below * F * (V3(1.f) + F * b.msc) * (G * (1 - b.trans)); pdf += b.ps * P; }
      if (b.pt > 0) { V3 F = glassF(S, b, hv); f += below * F * (G * b.trans); pdf += b.pt * glassPr(b, F) * P; }
    }
    if (b.pd > 0) {
      f += below * b.base * (V3(1.f) - b.specE) * ((1 - b.metal) * (1 - b.sss) * (1 - b.diffTrans) * (1 - b.trans) * nl * kInvPi);
      if (maxc(b.sheen) > 0) { float sh = sqrtf(mx(0.f, 1 - h.z * h.z)), ir = 1 / .35f, D = (2 + ir) * powf(sh, ir) / kTau; f += below * b.sheen * (D * nl / (4 * mx(nl + nv - nl * nv, 1e-4f))); }
      pdf += b.pd * (1 - b.sss) * (1 - b.diffTrans) * nl * kInvPi;
    }
  } else if (nl < -1e-6f && gl < 0) {
    if (b.diffTrans > 0 && b.pd > 0) { f += b.base * (V3(1.f) - b.specE) * ((1 - b.metal) * b.diffTrans * (1 - b.trans) * -nl * kInvPi); pdf += b.pd * b.diffTrans * -nl * kInvPi; }
    if (b.pt > 0 && !b.smooth) {
      if (b.thin) { V3 q(l.x, l.y, -l.z), h = normalize(v + q); float hv = clampf(dot(h, v)), D = ggxD(h, b.ax, b.ay), Lv = ggxL(v, b.ax, b.ay), Ll = ggxL(q, b.ax, b.ay); V3 F = glassF(S, b, hv);
        f += (V3(1.f) - F) * b.tint * (b.trans * D / (4 * nv * (1 + Lv + Ll))); pdf += b.pt * (1 - glassPr(b, F)) * D / (4 * nv * (1 + Lv)); }
      else if (fabsf(b.eI - b.eT) > 1e-5f) {
        V3 h = normalize(v * b.eI + l * b.eT); if (h.z < 0) h = -h; float hv = dot(h, v), hl = dot(h, l);
        if (hv > 0 && hl < 0) { V3 F = glassF(S, b, hv); float D = ggxD(h, b.ax, b.ay), Lv = ggxL(v, b.ax, b.ay), Ll = ggxL(l, b.ax, b.ay), J = b.eT * b.eT * -hl / sq(b.eI * hv + b.eT * hl), P = D * hv / nv * J;
          f += (V3(1.f) - F) * b.tint * (b.trans * P / (1 + Lv + Ll)); pdf += b.pt * (1 - glassPr(b, F)) * P / (1 + Lv); }
      }
    }
  }
  return f;
}
MHD BSample sampleBsdf(const GScene& S, const Bsdf& b, V3 wo, float r, V2 u, float r2) {
  BSample s; s.type = B_NONE; s.pdf = 0; s.wi = b.ns; s.weight = V3(0.f); V3 v = toL(b, wo); v.z = mx(v.z, 1e-5f); int fin = B_NONE;  // fin: weight = eval / pdf, done once at the end
  V3 below = V3(1 - (b.coat > 0 ? b.coat * (.04f + .96f * pow5(1 - v.z)) : 0.f));
  if (r < b.pc) {
    if (b.coatSmooth) { s.wi = reflect(-wo, b.ns); s.weight = V3(b.coat * (.04f + .96f * pow5(1 - v.z)) / b.pc); s.type = B_MIRROR; }
    else { s.wi = toW(b, reflect(-v, ggxVndf(v, b.coatA, b.coatA, u))); fin = B_REFLECT; }
  } else if ((r -= b.pc) < b.ps) {
    if (b.smooth) { V3 F = b.film > 0 ? filmR(S, *b.m, b.film, v.z) : schlick(b.F0, v.z); s.wi = reflect(-wo, b.ns); s.weight = below * below * F * ((1 - b.trans) / b.ps); s.type = B_MIRROR; }
    else { s.wi = toW(b, reflect(-v, ggxVndf(v, b.ax, b.ay, u))); fin = B_REFLECT; }
  } else if ((r -= b.ps) < b.pt) {
    V3 h = b.smooth ? V3(0, 0, 1) : ggxVndf(v, b.ax, b.ay, u); float hv = clampf(dot(h, v), 1e-5f, 1.f); V3 F = glassF(S, b, hv); float pr = glassPr(b, F);
    V3 through = (V3(1.f) - F) * b.tint * (b.trans / (b.pt * mx(1 - pr, 1e-6f)));
    if (r2 < pr) { s.wi = toW(b, reflect(-v, h)); if (b.smooth) { s.weight = below * below * F * (b.trans / (b.pt * pr)); s.type = B_MIRROR; } else fin = B_REFLECT; }
    else if (b.thin) { if (b.smooth) { s.wi = -wo; s.weight = through; s.type = B_STRAIGHT; } else { V3 q = reflect(-v, h); s.wi = toW(b, V3(q.x, q.y, -q.z)); fin = B_REFRACT; } }
    else {
      float e = b.eI / b.eT; V3 H = toW(b, h); auto refr = [&](V3 n) { float c = dot(n, wo), k = 1 - e * e * (1 - c * c); return k < 0 ? V3(0.f) : normalize(n * (e * c - sqrtf(k)) - wo * e); };
      bool same = fabsf(b.eI - b.eT) <= 1e-5f; s.wi = same ? -wo : refr(H);
      if (dot(s.wi, b.ng) >= 0) { if (!b.smooth) return s; s.wi = refr(b.ng); if (dot(s.wi, b.ng) >= 0) return s; }
      if (b.smooth || same) { s.weight = through; s.type = B_REFRACT_DELTA; } else fin = B_REFRACT;
    }
  } else if (b.sss > 0 && r2 < b.sss) { s.type = B_SSS; s.weight = below * (V3(1.f) - b.specE) * ((1 - b.metal) * (1 - b.trans) / b.pd); }
  else { float r3 = b.sss > 0 ? (r2 - b.sss) / mx(1 - b.sss, 1e-6f) : r2; bool dt = r3 < b.diffTrans; s.wi = cosineDir(dt ? -b.ns : b.ns, u); fin = dt ? B_THINDIFF : B_REFLECT; }
  if (fin != B_NONE) { float p; V3 f = evalBsdf(S, b, wo, s.wi, p); if (p > 1e-12f) { s.weight = f / p; s.pdf = p; s.type = fin; } }
  return s;
}
