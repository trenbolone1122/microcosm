// Unidirectional path tracer with NEE + MIS, nested dielectrics, random-walk SSS, volumes.
// Tr must provide: Hit closest(V3 o, V3 d, float tmax, float time, bool passOnly); bool occluded(V3 o, V3 d, float tmax, float time);
// void reorder(const GScene&, const Hit&) - a hint only, may do nothing.
#pragma once
#include "bsdf.h"
#include "light.h"
#include "volume.h"

struct Aov { V3 albedo, normal; bool set; };
struct Media {  // solids around a point: one entry per material with the number of overlapping bodies, so any number of them may overlap
  int n = 0; int16_t m[8], c[8];
  MHD void push(int id) { for (int i = 0; i < n; i++) if (m[i] == id) { c[i]++; return; } if (n < 8) { m[n] = int16_t(id); c[n++] = 1; } }
  MHD bool pop(int id) { for (int i = n - 1; i >= 0; i--) if (m[i] == id) { if (--c[i] > 0) return true; for (; i + 1 < n; i++) { m[i] = m[i + 1]; c[i] = c[i + 1]; } n--; return true; } return false; }
  MHD int top(const GScene& S) const { int b = -1; for (int i = 0; i < n; i++) if (b < 0 || S.mat[m[i]].priority >= S.mat[b].priority) b = m[i]; return b; }
};
MHD float misw(float a, float b) { return a * a / mx(a * a + b * b, 1e-30f); }
MHD V3 clampL(V3 c, float m) { float l = maxc(c); if (!(l < 1e30f) || !(dot(c, V3(1.f)) >= 0)) return V3(0.f); return l > m ? c * (m / l) : c; }
MHD float iorOf(const GScene& S, int m, float lam) { return m < 0 ? 1.f : (S.mat[m].disp > 0 && lam > 0 ? cauchy(S.mat[m].ior, S.mat[m].disp, lam) : S.mat[m].ior); }
MHD bool fogSpan(const GScene& S, V3 o, V3 d, float tmax, float& a, float& b) {
  V3 m = S.fogO - o; float B = dot(m, d); V3 e = m - d * B; float D = S.fogR * S.fogR - dot(e, e); if (D <= 0) return false; D = sqrtf(D); a = mx(0.f, B - D); b = mn(tmax, B + D); return a < b;
}

template <class Tr> struct Path {
  const GScene& S; Tr& tr; Sampler q; float time = 0, lam = 0; int volB = 0;
  MHD Path(const GScene& s, Tr& t, Sampler smp) : S(s), tr(t), q(smp) {}

  // transmittance towards a light. refr = crossed a solid with straight (fake) refraction
  MHD V3 shadow(V3 o, V3 d, float dist, Media med, bool& refr) {
    refr = false; float tmax = dist * (1 - 2e-4f); if (tr.occluded(o, d, tmax, time)) return V3(0.f);
    V3 T(1.f); int cur = med.top(S); 
    if (cur < 0 && S.fogR > 0) { float a, b; if (fogSpan(S, o, d, tmax, a, b)) T = expv((S.fogS + S.fogA) * (a - b)); }
    for (int i = 0; i < S.nvol; i++) { T *= gridShadow(S.vol[i], o, d, tmax, q, volB > 6 ? 1 - S.vol[i].g : 1.f, time); if (T.x + T.y + T.z <= 0) return T; }
    if (!S.hasPass) return T;
    float left = tmax;
    for (int i = 0; i < 24; i++) {
      Hit h = tr.closest(o, d, left, time, true); cur = med.top(S);
      if (cur >= 0) T *= expv((S.mat[cur].absorb + S.mat[cur].scatter) * -(h.kind ? h.t : left));
      if (!h.kind) return T;
      Surf s = fetchHit(S, h, o, d, time); const GMat& m = S.mat[s.mat]; bool front = dot(d, s.ng) < 0; float eI = 1, eT = m.ior;
      if (!(m.flags & F_THIN)) {
        int before = cur; if (front) med.push(s.mat); else med.pop(s.mat); int after = med.top(S);
        if (before != after) { eI = iorOf(S, before, lam); eT = iorOf(S, after, lam); refr = true; } else eI = eT = 1;
      }
      if (eI != eT || (m.flags & F_THIN)) { Bsdf b = makeBsdf(S, s, -d, eI, eT, 1e3f, 9); T *= (V3(1.f) - glassF(S, b, clampf(dot(b.ns, -d)))) * b.tint * b.trans; }
      if (maxc(T) < 1e-4f) return V3(0.f);
      left -= h.t; o = offsetRay(s.p, front ? -s.ng : s.ng); if (left <= 0) return T;
    }
    return V3(0.f);
  }
  // one light sample. f(wi, pdf&) -> bsdf*cos or phase; at(wi, media&) -> offset origin, updating the medium when crossing
  template <class F, class O> MHD V3 nee(V3 p, V3 nN, const Media& med, F f, O at) {
    float tot = lightTotal(S, p, nN); if (tot <= 0) return V3(0.f); float r = q.f() * tot; V2 u = q.v2(); int li = S.nlight; float est = S.envLum;
    for (int i = 0; i < S.nlight; i++) { float e = lightEstN(S.light[i], p, nN); if (r < e) { li = i; est = e; break; } r -= e; }
    if (li == S.nlight && S.envLum <= 0) return V3(0.f);
    V3 wi, rad; float dist = 1e8f, pl; float ps = est / tot;
    if (li < S.nlight) { if (!sampleLight(S, S.light[li], p, u, wi, dist, rad, pl)) return V3(0.f); } else { wi = envSample(S, u); pl = envPdf(S, wi); rad = envRad(S, wi); }
    pl *= ps; if (!(pl > 0) || maxc(rad) <= 0) return V3(0.f); float pb; V3 c = f(wi, pb); if (maxc(c) <= 0) return V3(0.f);
    Media mm = med; V3 from = at(wi, mm); bool refr; V3 T = shadow(from, wi, dist, mm, refr); if (maxc(T) <= 0) return T; return c * T * rad * ((refr ? 1.f : misw(pl, pb)) / pl);
  }
  // diffusion inside a closed mesh; returns false when the path died. On success p,n = exit point (n outward)
  MHD bool walk(const GMat& m, int id, V3 A, V3& p, V3& n, V3& beta) {
    V3 a(0.f), st(0.f); for (int i = 0; i < 3; i++) { float x = clampf(A[i], 0, .999f); a[i] = 1 - expf(-5.09406f * x + 2.61188f * x * x - 4.31805f * x * x * x); st[i] = 1 / mx((1.9f - x + 3.5f * sq(x - .8f)) * m.sssRadius[i], 1e-5f); }
    V3 o = offsetRay(p, -n), d = cosineDir(-n, q.v2()); int in = 1;  // bodies of this material around the walker
    for (int k = 0; k < 96; k++) {
      V3 w = maxv(beta, V3(0.f)); float sum = w.x + w.y + w.z; if (!(sum > 0)) return false; w /= sum; float r = q.r(); int c = r < w.x ? 0 : (r < w.x + w.y ? 1 : 2);
      float t = -logf(1 - q.r()) / st[c]; Hit h = tr.closest(o, d, t, time, false); if (h.kind) t = h.t; V3 T = expv(st * -t);
      if (h.kind) {
        beta *= T / mx(dot(w, T), 1e-20f); Surf s = fetchHit(S, h, o, d, time);
        if (s.mat == id) {
          bool out = dot(d, s.ng) > 0; o = offsetRay(s.p, out ? s.ng : -s.ng); in += out ? -1 : 1; bool left = in <= 0;
          if (out && h.kind != 1) { Hit k = tr.closest(o, d, 1e16f, time, false); left = true; if (k.kind) { Surf e = fetchHit(S, k, o, d, time); left = e.mat != id || dot(d, e.ng) < 0; } }  // fibre segments share end caps, so counting is not enough
          if (out && left) { p = s.pS; n = s.ng; return true; } continue;
        }
        V3 f = dot(d, s.ng) < 0 ? s.ng : -s.ng; o = offsetRay(s.p, f); d = cosineDir(f, {q.r(), q.r()}); beta *= .5f;  // embedded object
      } else { V3 P = st * T; beta *= a * P / mx(dot(w, P), 1e-20f); o += d * t; d = sphereDir({q.r(), q.r()}); }
      if (k > 6) { float s = mn(maxc(beta) * 1.2f, .97f); if (q.r() > s) return false; beta /= s; }
    }
    return false;
  }

  MHD V3 run(float px, float py, Aov& aov) {
    V3 L(0.f), beta(1.f); aov.set = false; aov.albedo = aov.normal = V3(0.f);
    V2 uf = q.v2(), ul = q.v2(), ut = q.v2(); time = S.motion ? ut.x : 0.f;
    auto tent = [](float x) { return x < .5f ? sqrtf(2 * x) - 1 : 1 - sqrtf(2 - 2 * x); };
    float sx = (px + .5f + .8f * tent(uf.x)) / S.width, sy = (py + .5f + .8f * tent(uf.y)) / S.height;
    GCam c = S.cam0; if (S.motion) { const GCam& e = S.cam1; c.pos = mix(c.pos, e.pos, time); c.r = mix(c.r, e.r, time); c.u = mix(c.u, e.u, time); c.f = mix(c.f, e.f, time); c.focus = mix(c.focus, e.focus, time); c.lens = mix(c.lens, e.lens, time); }
    if (S.fringe > 0) { lam = 400 + 300 * ut.y; beta *= lambdaWeight(lam); c.focus *= 1 + S.fringe * (lam - 550) * .01f; }
    V3 d = c.f + c.r * (2 * sx - 1) + c.u * (1 - 2 * sy), o = c.pos;
    if (c.lens > 0) {
      V2 k; int N = int(S.blades);
      if (N >= 3) { float s = ul.x * N; int i = int(s); s = sqrtf(s - i); float a0 = S.bladeAngle + kTau * i / N, a1 = a0 + kTau / N, y = ul.y; k = {s * ((1 - y) * cosf(a0) + y * cosf(a1)), s * ((1 - y) * sinf(a0) + y * sinf(a1))}; } else k = disk(ul);
      V3 off = normalize(c.r) * (k.x * c.lens * S.squeeze) + normalize(c.u) * (k.y * c.lens); o += off; d = d * c.focus - off;
    }
    d = normalize(d);
    enum { SPEC, NEE, FAKE }; int mode = SPEC, depth = 0; bool straight = true, spec = true, exitV = false, dead = false; V3 misP = o, misN(0.f); float pdf = 0, cw = 0, spread = S.pixSpread; Media med;
    auto add = [&](V3 e) { L += clampL(e, (depth > 0 && !spec) || volB > 0 ? S.clampInd : 1e6f); };
    enum { V_NONE, V_BSDF, V_PHASE, V_LAMBERT }; V3 vp = o, vn = d; int vmat = -1, cur = -1;
    // Each turn: find the next vertex, light it, choose the next direction. One call site each for the trace, the light sample and the BSDF.
    // Smooth films and glass seen directly by the camera follow reflection AND transmission: no coin-flip noise there.
    struct Fork { V3 o, d, beta; Media med; int depth; float cw; }; Fork fk[3]; int nf = 0, forks = 0;
    for (int it = 0; it < 512; it++) {
      if (dead) { if (!nf) break; const Fork& k = fk[--nf]; o = k.o; d = k.d; beta = k.beta; med = k.med; depth = k.depth; cw = k.cw; mode = SPEC; straight = exitV = dead = false; spec = true; volB = 0; pdf = 0; spread = S.pixSpread; }
      dead = true;  // every way out of this turn except reaching the end (or a continue) finishes the path
      int kind = V_NONE; Bsdf b; Media mT; V3 wo = -d, oR, oT; bool openR = false, openT = false, solid = false, fakeT = false; float eI = 1, eT = 1, g = 0;
      if (exitV) { exitV = false; kind = V_LAMBERT; oR = offsetRay(vp, vn); openR = cur < 0 || (S.mat[cur].flags & F_FAST); }  // light leaving a subsurface walk
      else {
        Hit h = tr.closest(o, d, 1e16f, time, false); tr.reorder(S, h); float tE = h.kind ? h.t : 1e16f; int li = -1;
        for (int i = 0; i < S.nlight; i++) { const GLight& l = S.light[i]; if (!l.visible && (straight || (l.type == 2 && mode == SPEC))) continue; V3 r; float t = lightHit(S, l, o, d, tE, r); if (t > 0) { tE = t; li = i; } }
        // ---- media on this segment
        cur = med.top(S); int vs = -1; float simil = 1, tS = tE; bool homog = false; V3 b0 = beta; float hg = 0;
        for (int i = 0; i < S.nvol; i++) { float sm = volB > 6 ? 1 - S.vol[i].g : 1.f, t = gridScatter(S.vol[i], o, d, tS, q, sm); if (t < tS) { tS = t; vs = i; simil = sm; } }
        V3 sa(0.f), ss(0.f); float h0 = 0, h1 = tS;
        if (cur >= 0) { sa = S.mat[cur].absorb; ss = S.mat[cur].scatter; hg = S.mat[cur].g; } else if (S.fogR > 0 && fogSpan(S, o, d, tS, h0, h1)) { sa = S.fogA; ss = S.fogS; hg = S.fogG; }
        if (maxc(ss) > 0) {
          if (volB > 6) { ss = ss * (1 - hg); hg = 0; } V3 st = sa + ss, w = maxv(beta, V3(0.f)); w /= mx(w.x + w.y + w.z, 1e-30f); float r = q.f(); int c3 = r < w.x ? 0 : (r < w.x + w.y ? 1 : 2);
          float t = st[c3] > 0 ? -logf(1 - q.r()) / st[c3] : 1e30f;
          if (t < h1 - h0) { V3 T = expv(st * -t); beta *= ss * T / mx(dot(w, st * T), 1e-30f); homog = true; tS = h0 + t; } else { V3 T = expv(st * -(h1 - h0)); beta *= T / mx(dot(w, T), 1e-30f); }
        } else if (maxc(sa) > 0) beta *= expv(sa * -mn(h1 - h0, 1e6f));
        for (int i = 0; i < S.nvol; i++) { const GVol& v = S.vol[i]; V3 T; bool want = v.lightsSurfaces || spec; V3 e = gridEmit(S, v, o, d, tS, q, time, want, T); if (want) { L += clampL(b0 * e, depth > 0 ? S.clampInd : 1e6f); } beta *= T; }
        if (homog || vs >= 0) {
          vp = oR = o + d * tS; g = hg; V3 al(.8f); if (!homog) { const GVol& v = S.vol[vs]; al = gridAlbedo(v, vp, q); beta *= al; g = simil < 1 ? 0.f : v.g; } if (!aov.set) { aov.set = true; aov.albedo = al; }
          if (++volB > S.volDepth) continue; spec = straight = false; openR = cur < 0 || (S.mat[cur].flags & F_FAST); vn = d; kind = V_PHASE;
        } else if (li >= 0 || !h.kind) {
          // Cards and lamps add to what lies behind them, exactly as light sampling assumes. Seen directly they cover it, fading at soft edges.
          float tM = h.kind ? h.t : 1e16f;
          if (li >= 0) for (int i = 0; i < S.nlight; i++) {
            const GLight& l = S.light[i]; if (!l.visible && (straight || (l.type == 2 && mode == SPEC))) continue; V3 r; float al = 1, t = lightHit(S, l, o, d, tM, r, &al); if (t <= 0) continue;
            if (mode != FAKE) { float w = 1; if (mode == NEE) { float dist = length(o + d * t - misP); w = misw(pdf, lightPdfDir(l, misP, d, dist) * lightEstN(l, misP, misN) / mx(lightTotal(S, misP, misN), 1e-30f)); } add(beta * r * w); }
            if (straight) beta *= 1 - al;
          }
          if (h.kind) continue;
          if (straight && !S.envShow) { float x = (sx - S.bgx) * S.width / S.height, y = sy - S.bgy; V3 bg = mix(S.bgC, S.bgE, smoothstep(0, 1, sqrtf(x * x + y * y) / S.bgr)); L += beta * bg; if (!aov.set) { aov.set = true; aov.albedo = minv(bg, V3(1.f)); } }
          else if (mode != FAKE) { V3 e = envRad(S, d); float w = mode == NEE ? misw(pdf, envPdf(S, d) * S.envLum / mx(lightTotal(S, misP, misN), 1e-30f)) : 1.f; add(beta * e * w); }
          continue;
        } else {
          // ---- surface
          Surf s = fetchHit(S, h, o, d, time); vmat = s.mat; const GMat& m = S.mat[s.mat]; cw += spread * h.t; bool front = dot(d, s.ng) < 0, thin = m.flags & F_THIN; mT = med; vp = s.p;
          int nxt = cur; eI = iorOf(S, cur, lam); eT = m.ior; solid = m.trans > 0 && !thin;
          if (solid) {
            if (m.disp > 0 && lam <= 0) { lam = 400 + 300 * q.f(); beta *= lambdaWeight(lam); }
            if (front) mT.push(s.mat); else if (!mT.pop(s.mat)) cur = s.mat;
            nxt = mT.top(S);
            if (front ? nxt != s.mat || cur == s.mat : cur != s.mat || nxt == s.mat) { med = mT; o = offsetRay(s.p, front ? -s.ng : s.ng); dead = false; continue; }  // hidden boundary inside a merged solid
            eI = iorOf(S, cur, lam); eT = iorOf(S, nxt, lam);
          }
          b = makeBsdf(S, s, wo, eI, eT, cw / mx(.25f, fabsf(dot(d, s.ng))), depth, !spec);
          if (maxc(b.emit) > 0) add(beta * b.emit);
          bool nd = hasNonDelta(b);
          if (!aov.set && (nd || (thin && b.film > 0))) { aov.set = true; aov.normal = b.ns; aov.albedo = b.film > 0 && thin ? minv(filmR(S, m, b.film, dot(b.ns, wo)) * 4.f, V3(1.f)) : minv(b.base * ((1 - b.metal) * (1 - b.trans)) + b.specE, V3(1.f)); }
          if (depth >= S.maxDepth) continue;
          openR = cur < 0 || (S.mat[cur].flags & F_FAST); openT = nxt < 0 || (S.mat[nxt].flags & F_FAST);
          fakeT = solid && (m.flags & F_FAST) && mode != SPEC; if (fakeT) openT = false;  // that light already arrived through the straight shadow ray
          if (nd && (openR || openT)) kind = V_BSDF; oR = offsetRay(front && !solid ? s.pS : s.p, b.ng); oT = offsetRay(s.p, -b.ng); vn = b.ng;
        }
      }
      bool surf = kind == V_BSDF || kind == V_NONE;
      V3 nN(0.f); if (kind == V_LAMBERT || (kind == V_BSDF && (!openT || (b.pt <= 0 && b.diffTrans <= 0)))) nN = vn;  // opaque here: skip lights below the horizon
      if (kind == V_BSDF || (kind != V_NONE && openR))
        add(beta * nee(vp, nN, med, [&](V3 wi, float& pb) {
          if (kind == V_PHASE) { pb = hgPhase(dot(d, wi), g); return V3(pb); }
          if (kind == V_LAMBERT) { pb = mx(dot(wi, vn), 0.f) * kInvPi; return V3(pb); }
          pb = 0; if (dot(wi, vn) > 0 ? !openR : !openT) return V3(0.f); return evalBsdf(S, b, wo, wi, pb);
        }, [&](V3 wi, Media& mm) { if (!surf || dot(wi, vn) > 0) return oR; if (solid) mm = mT; return oT; }));
      if (kind == V_PHASE) {
        d = hgSample(vn, g, q.v2()); pdf = hgPhase(dot(d, vn), g); mode = openR ? NEE : SPEC; misP = o = vp; misN = V3(0.f); spread = .3f; cw = 0;
        if (volB > 4) { float s = mn(maxc(beta), .98f); if (q.r() > s) continue; beta /= s; }
        dead = false; continue;
      }
      if (kind == V_LAMBERT) { d = cosineDir(vn, q.v2()); pdf = dot(d, vn) * kInvPi; o = oR; misP = vp; misN = nN; mode = openR ? NEE : SPEC; cw = 0; spread = .3f; }
      else {
        const GMat& m = S.mat[vmat]; V2 u1 = q.v2(), u2 = q.v2(); bool two = b.pt > .999f && b.smooth && forks < 3 && spec && (straight ? b.thin || depth == 0 : false);
        if (two) {
          float c = clampf(dot(b.ns, wo), 1e-5f, 1.f); V3 F = glassF(S, b, c); if (maxc(F) >= 1) two = false;
          else { V3 r = reflect(-wo, b.ns); if (dot(r, b.ng) > 0) { forks++; fk[nf++] = {offsetRay(vp, b.ng), r, beta * F * b.trans, med, depth + 1, cw}; } beta *= 1 - glassPr(b, F); u1 = {.5f, .9999999f}; }
        }
        BSample bs = sampleBsdf(S, b, wo, u1.x, u2, u1.y); if (bs.type == B_NONE) continue;
        beta *= bs.weight; depth++;
        if (bs.type == B_SSS) { spec = straight = false; if (!walk(m, vmat, b.base, vp, vn, beta)) continue; exitV = true; dead = false; continue; }
        bool up = dot(bs.wi, b.ng) > 0; if (!up && solid) med = mT; o = offsetRay(vp, up ? b.ng : -b.ng); d = bs.wi;
        if (bs.type == B_MIRROR) { mode = SPEC; straight = false; }
        else if (bs.type == B_STRAIGHT) { depth--; if (!(m.flags & F_PASS)) mode = SPEC; }
        else if (bs.type == B_REFRACT_DELTA) { bool same = fabsf(eI - eT) <= 1e-5f; if (!same) straight = false; if (!(m.flags & F_FAST)) mode = SPEC; else if (mode == NEE) mode = FAKE; }
        else { straight = false; if (b.ax * b.ay > 1e-3f || bs.type == B_THINDIFF) spec = false; misP = vp; misN = nN; pdf = bs.pdf; mode = !up && fakeT ? FAKE : ((up ? openR : openT) ? NEE : SPEC); spread = mx(spread, .25f * sqrtf(b.ax)); }
      }
      if (!(maxc(beta) > 0) || !(maxc(beta) < 1e20f)) continue;
      if (depth > 3) { float s1 = mn(maxc(beta), .95f); if (q.r() > s1) continue; beta /= s1; }
      dead = false;
    }
    return clampL(L, 1e6f);
  }
};
