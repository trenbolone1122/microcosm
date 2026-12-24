// Hit reconstruction, round-cone intersection, procedural detail.
#pragma once
#include "gscene.h"
#include "sampling.h"

MHD V3 offsetRay(V3 p, V3 n) {  // Waechter & Binder, scale tuned for mm scenes near the origin
  auto f = [](float x, float g) {
    if (fabsf(x) < 1.f / 32.f) return x + g * (1.f / 131072.f);
    union { float f; int i; } v; v.f = x; int k = int(128.f * g); v.i += x < 0 ? -k : k; return v.f;
  };
  return {f(p.x, n.x), f(p.y, n.y), f(p.z, n.z)};
}

// Round cone = convex hull of two spheres. Returns entry (or exit when starting inside) distance > tmin, else -1.
MHD float hitRound(V3 o, V3 d, V3 a, float ra, V3 b, float rb, float tmin, float tmax) {
  V3 ax = b - a; float L = length(ax); float sh = dot((a + b) * .5f - o, d); V3 q = o + d * sh;  // recentre for precision
  float best[2] = {1e30f, -1e30f};
  auto put = [&](float t) { if (t < best[0]) best[0] = t; if (t > best[1]) best[1] = t; };
  auto ball = [&](V3 c, float r, float lo, float hi, V3 u, V3 org) {
    V3 m = q - c; float B = dot(m, d); V3 e = m - d * B; float D = r * r - dot(e, e); if (D < 0) return;
    D = sqrtf(D); for (int i = 0; i < 2; i++) { float t = i ? -B + D : -B - D, y = dot(q + d * t - org, u); if (y >= lo && y <= hi) put(t); }
  };
  if (L <= fabsf(ra - rb) + 1e-9f) { if (ra >= rb) ball(a, ra, -1e30f, 1e30f, ax, a); else ball(b, rb, -1e30f, 1e30f, ax, b); }
  else {
    V3 u = ax / L; float s = (ra - rb) / L, c2 = 1 - s * s, ya = ra * s, yb = L + rb * s;
    ball(a, ra, -1e30f, ya, u, a); ball(b, rb, yb, 1e30f, u, a);
    // cone: |x_perp| * c = ra - s*y  (distance to the slanted side)
    V3 m = q - a; float my = dot(m, u), dy = dot(d, u); V3 mp = m - u * my, dp = d - u * dy; float k = ra - s * my;
    float A = c2 * dot(dp, dp) - s * s * dy * dy, B = c2 * dot(mp, dp) + s * dy * k, C = c2 * dot(mp, mp) - k * k;
    float roots[2]; int n = 0;
    if (fabsf(A) > 1e-9f) { float D = B * B - A * C; if (D >= 0) { D = sqrtf(D); float w = B > 0 ? -B - D : -B + D; roots[n++] = w / A; if (fabsf(w) > 1e-20f) roots[n++] = C / w; } }
    else if (fabsf(B) > 1e-12f) roots[n++] = -.5f * C / B;
    for (int i = 0; i < n; i++) { float t = roots[i], y = my + t * dy; if (ra - s * y >= 0 && y >= ya && y <= yb) put(t); }
  }
  for (int i = 0; i < 2; i++) { float t = best[i] + sh; if (fabsf(best[i]) < 1e29f && t > tmin && t < tmax) return t; }
  return -1;
}

struct Surf {
  V3 p, pS, ng, ns;           // pS = terminator-safe shadow origin; ng, ns outward
  V3 X, Y, TX, TY; V2 UX, UY; // tangent frame and its image in tex / uv space
  V3 tex, col; V2 uv; float w, rough; int mat;
};
MHD Surf fetchHit(const GScene& S, const Hit& h, V3 o, V3 d, float time) {
  Surf s; s.UX = s.UY = s.uv = V2{0, 0}; s.rough = -1;
  if (h.kind == 1) {
    V3 p0, p1, p2; VAttr a, b, c; bool flat, flip = false;
    if (h.inst >= 0) {  // shared mesh, transform applied here
      const GInst& I = S.inst[h.inst]; const GMesh& M = S.mesh[I.mesh]; ITri f = M.tri[h.prim]; GXf X = lerpXf(I, time); a = M.attr[f.a]; b = M.attr[f.b]; c = M.attr[f.c];
      p0 = xfP(X, M.pos[f.a]); p1 = xfP(X, M.pos[f.b]); p2 = xfP(X, M.pos[f.c]); s.mat = I.mat; flat = M.flat;
      V3 cx = cross(X.y, X.z), cy = cross(X.z, X.x), cz = cross(X.x, X.y); flip = dot(X.x, cx) < 0; if (flip) { cx = -cx; cy = -cy; cz = -cz; }
      for (VAttr* k : {&a, &b, &c}) { k->n = normalize(cx * k->n.x + cy * k->n.y + cz * k->n.z); k->tex += I.texOff; k->col *= I.col; k->w *= I.w; if (I.roughAdd != 0) k->rough = clampf((k->rough >= 0 ? k->rough : S.mat[I.mat].rough) + I.roughAdd); }
    } else {
      ITri f = S.tri[h.prim]; int mt = S.triMat[h.prim]; s.mat = mt & (kTriFlat - 1); flat = mt & kTriFlat; a = S.attr[f.a]; b = S.attr[f.b]; c = S.attr[f.c];
      p0 = S.pos0[f.a]; p1 = S.pos0[f.b]; p2 = S.pos0[f.c]; if (S.motion) { p0 = mix(p0, S.pos1[f.a], time); p1 = mix(p1, S.pos1[f.b], time); p2 = mix(p2, S.pos1[f.c], time); }
    }
    float u = h.u, v = h.v, q = 1 - u - v; V3 e1 = p1 - p0, e2 = p2 - p0;
    s.p = p0 + e1 * u + e2 * v; s.ng = normalize(cross(e1, e2)); if (flip) s.ng = -s.ng;
    s.tex = a.tex * q + b.tex * u + c.tex * v; s.col = a.col * q + b.col * u + c.col * v; s.w = a.w * q + b.w * u + c.w * v;
    s.rough = a.rough < 0 ? -1.f : a.rough * q + b.rough * u + c.rough * v; s.uv = {a.uv.x * q + b.uv.x * u + c.uv.x * v, a.uv.y * q + b.uv.y * u + c.uv.y * v};
    float l1 = mx(length(e1), 1e-20f); s.X = e1 / l1; s.Y = cross(s.ng, s.X); float ex = dot(e2, s.X) / l1, ey = dot(e2, s.Y); ey = 1.f / (fabsf(ey) > 1e-20f ? ey : 1e-20f);
    V3 t1 = b.tex - a.tex, t2 = c.tex - a.tex; s.TX = t1 / l1; s.TY = (t2 - t1 * ex) * ey;
    V2 v1{b.uv.x - a.uv.x, b.uv.y - a.uv.y}, v2{c.uv.x - a.uv.x, c.uv.y - a.uv.y}; s.UX = {v1.x / l1, v1.y / l1}; s.UY = {(v2.x - v1.x * ex) * ey, (v2.y - v1.y * ex) * ey};
    s.pS = s.p;
    if (flat) s.ns = s.ng;
    else {
      s.ns = normalize(a.n * q + b.n * u + c.n * v); if (dot(s.ns, s.ng) <= 0) s.ns = s.ng;
      V3 A = s.p - p0, B = s.p - p1, C = s.p - p2;  // Hanika shadow terminator offset
      A -= a.n * mn(0.f, dot(A, a.n)); B -= b.n * mn(0.f, dot(B, b.n)); C -= c.n * mn(0.f, dot(C, c.n));
      s.pS = s.p + A * q + B * u + C * v;
    }
    return s;
  }
  V3 p = o + d * h.t;
  if (h.kind == 2) {
    const GBall& b = S.ball[h.prim]; V3 c = S.motion ? mix(b.c, b.c1, time) : b.c; s.ng = normalize(p - c); s.p = c + s.ng * b.r;
    s.tex = s.ng * b.r + hash3(b.id, 91u) * (b.id ? 1000.f * b.r : 0.f); s.col = b.col; s.w = b.w; s.mat = b.mat;
    onb(s.ng, s.X, s.Y); s.TX = s.X; s.TY = s.Y;
  } else {
    const GRound& r = S.round[h.prim]; V3 a = r.a, b = r.b; if (S.motion) { a = mix(a, r.a1, time); b = mix(b, r.b1, time); }
    V3 ax = b - a; float L = length(ax); V3 u = L > 1e-20f ? ax / L : V3(0, 1, 0); float sn = L > 1e-20f ? clampf((r.ra - r.rb) / L, -1, 1) : 0.f, y = dot(p - a, u);
    if (L <= fabsf(r.ra - r.rb) + 1e-9f) { V3 c = r.ra >= r.rb ? a : b; s.ng = normalize(p - c); s.p = c + s.ng * mx(r.ra, r.rb); }
    else if (y < r.ra * sn) { s.ng = normalize(p - a); s.p = a + s.ng * r.ra; }
    else if (y > L + r.rb * sn) { s.ng = normalize(p - b); s.p = b + s.ng * r.rb; }
    else { V3 e = normalize(p - a - u * y); s.ng = normalize(e * sqrtf(1 - sn * sn) + u * sn); s.p = p - s.ng * (dot(p - a, s.ng) - r.ra); }
    V3 rx = normalize(r.ref - u * dot(r.ref, u)), rz = cross(rx, u); V3 e = s.p - a; auto L3 = [&](V3 v) { return V3(dot(v, rx), dot(v, u), dot(v, rz)); };
    s.tex = L3(e); s.tex.y += r.s0; s.col = r.col; s.w = r.w; s.mat = r.mat;
    onb(s.ng, s.X, s.Y); s.TX = L3(s.X); s.TY = L3(s.Y);
  }
  s.ns = s.ng; s.pS = s.p; return s;
}

// ---- procedural detail: v in 0..1. fw = footprint in feature units; octaves finer than it are dropped --------
MHD int octs(int n, float fw) { float k = fw > 0 ? -log2f(fw * 2.f) + 1.f : 16.f; return k < 1 ? 1 : (k < n ? int(k) : n); }
MHD float detailValue(const GDetail& d, V3 t, float fw) {
  V3 p = t * d.inv; uint32_t s = d.seed; int n = octs(d.octaves, fw * maxc(absv(d.inv)));
  p += V3(3.71f, 9.13f, 5.57f) * float((s % 97u) + 1u);
  if (d.warp != 0 && d.pat != 12) p += V3(noise(p, s + 101u), noise(p + 31.4f, s + 102u), noise(p - 17.9f, s + 103u)) * d.warp;
  switch (d.pat) {
    case 1: return clampf(.5f + .85f * fbm(p, n, .5f, 2.03f, s));
    case 2: return ridged(p, n, .5f, 2.03f, s);
    case 3: return u01(hashu(voronoi(p, 1.f, s).id, 5u));
    case 4: { Cell c = voronoi(p, .9f, s); return clampf(1 - 1.35f * c.f1 * c.f1); }
    case 5: { Cell c = voronoi(p, 1.f, s); return 1 - smoothstep(.015f, .11f, c.f2 - c.f1); }
    case 6: {
      float v = 0;
      for (uint32_t k = 0; k < 4u; k++) {
        V3 r = hash3(k, s + 7u) * 2.f - V3(1.f), a = normalize(r + V3(.01f, .02f, .03f)), b, c; onb(a, b, c);
        float x = dot(p, a) + .12f * noise(p * .35f, s + k), y = dot(p, b) * .12f, z = dot(p, c) * .12f, id = floorf(x);
        uint32_t h = hash3i(int(id), int(k), 3, s); float off = .15f + .7f * u01(h), wd = .015f + .05f * u01(hashu(h + 1u));
        float gate = smoothstep(.05f, .2f, noise(V3(id * 7.3f, y * 2.f, z * 2.f), s + 40u + k));
        v = mx(v, (1 - smoothstep(wd * .3f, wd + fw * .5f * maxc(absv(d.inv)), fabsf(x - id - off))) * gate * (.35f + .65f * u01(hashu(h + 2u))));
      }
      return v;
    }
    case 7: return clampf(.5f + .9f * fbm(V3(p.x, p.y * .025f, p.z), n, .62f, 2.3f, s));
    case 8: { Cell c = voronoi(p, .85f, s); uint32_t h = hashu(c.id, 9u); float r = u01(h) < .55f ? .08f + .3f * sq(u01(hashu(h))) : 0.f; return r > 0 ? 1 - smoothstep(r * .75f, r, c.f1) : 0.f; }
    case 9: { float r = sqrtf(p.x * p.x + p.z * p.z); return clampf(.5f + .5f * (.55f * sinf(kTau * r + .8f * noise(V3(r * .5f, 0, 0), s)) + .9f * fbm(V3(r * 2.7f, 7.7f, 0), n, .6f, 2.3f, s))); }
    case 10: return .5f + .5f * sinf(kTau * p.y);
    case 11: {
      float x = p.x, z = p.z, cx = floorf(x), cz = floorf(z), fx = x - cx - .5f, fz = z - cz - .5f; bool odd = (int(cx) + int(cz)) & 1;
      float a = sqrtf(mx(0.f, 1 - 4.4f * fx * fx)) * (.62f + .38f * (odd ? 1.f : -1.f) * cosf(kPi * fz)), b = sqrtf(mx(0.f, 1 - 4.4f * fz * fz)) * (.62f + .38f * (odd ? -1.f : 1.f) * cosf(kPi * fx));
      return clampf(mx(a, b));
    }
    case 12: {
      float w = d.warp != 0 ? d.warp : 1.f; V3 q(fbm(p, 3, .5f, 2.03f, s + 1u), fbm(p + 5.2f, 3, .5f, 2.03f, s + 2u), fbm(p - 8.3f, 3, .5f, 2.03f, s + 3u));
      V3 r = p + q * (3.5f * w), e(fbm(r + 1.7f, 3, .5f, 2.03f, s + 4u), fbm(r + 9.2f, 3, .5f, 2.03f, s + 5u), fbm(r - 2.8f, 3, .5f, 2.03f, s + 6u));
      return .5f + .5f * sinf(3.f * kPi * fbm(p + e * (3.f * w), n, .5f, 2.03f, s) + 2.f * q.x);
    }
  }
  return 0;
}
MHD V3 texel(const GTex& t, int x, int y) {
  if (t.repeat) { x %= t.w; y %= t.h; if (x < 0) x += t.w; if (y < 0) y += t.h; }
  else { x = x < 0 ? 0 : (x >= t.w ? t.w - 1 : x); y = y < 0 ? 0 : (y >= t.h ? t.h - 1 : y); }
  const float* q = t.data + (size_t(y) * t.w + x) * t.ch; return t.ch == 1 ? V3(q[0]) : V3(q[0], q[1], q[2]);
}
MHD V3 texLook(const GTex& t, V2 uv) {
  float x = uv.x * t.w - .5f, y = uv.y * t.h - .5f, fx = floorf(x), fy = floorf(y); int X = int(fx), Y = int(fy); x -= fx; y -= fy;
  return mix(mix(texel(t, X, Y), texel(t, X + 1, Y), x), mix(texel(t, X, Y + 1), texel(t, X + 1, Y + 1), x), y);
}
