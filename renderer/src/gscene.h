// Flat scene as seen by the tracer. Plain data, shared by host packer, CPU harness and OptiX device code.
#pragma once
#include "micro_math.h"
#include "fire_shader.h"

MHD float pow5(float x) { float y = x * x; return y * y * x; }
enum { F_FAST = 1, F_THIN = 2, F_SOAP = 4, F_EMITCOL = 8, F_PASS = 16 };
struct GDetail {
  int pat, octaves; uint32_t seed; int useW;
  V3 inv; float warp, lo, invRange, bump, minSize; V3 color;
  float colorMix, rough, metal, trans, coat, sss, film, emit;
};
struct GMat {
  V3 color; float metal; float rough, ior, spec, aniso; V3 anisoAxis; float trans;
  V3 absorb; float g; V3 scatter; float disp; int priority, flags; float diffTrans, coat;
  V3 emit; float coatRough; V3 sheenColor; float sheen; V3 sssRadius; float sss;
  float film, filmIor; int det0, ndet; int colorTex, roughTex, bumpTex, filmTex; float bumpScale;
  int filmLut, userLut; float filmLutMax;
};
struct GLight { V3 pos; int type; V3 u; float radius; V3 v; float area; V3 n; float lum; V3 radiance; float soft; float hu, hv; int tex, visible, twoSided; };
struct GLobe { V3 dir; float k; V3 radiance; float w; };
struct GTex { int w, h, ch, repeat; const float* data; };
struct GVol {
  int nx, ny, nz; V3 lo, hi, inv;  // inv = n/(hi-lo)
  const float *scatter, *absorb, *kelvin, *glow; const V3* tint; int tx, ty, tz;
  int mx, my, mz; const V2* maj;  // per 8^3 block: x = max scatter, y = max absorb (or >0 where glow)
  V3 albedo, glowColor; float ss, as, es, g; float step; int lightsSurfaces;
  const V3 *fire, *fireVel; int vx, vy, vz; FireParams fp;
};
struct VAttr { V3 n, tex, col; float w, rough; V2 uv; };
struct GBall { V3 c; float r; V3 c1; int mat; V3 col; float w; uint32_t id; };
struct GRound { V3 a; float ra; V3 b; float rb; V3 a1, b1, ref; float s0, s1; V3 col; float w; int mat; };
struct ITri { int a, b, c; };
struct GXf { V3 x, y, z, o; };  // columns + origin
struct GInst { GXf a, b; V3 col, texOff; float w, roughAdd; int mat, mesh, moving, pass; };  // a at t, b at t+shutter
struct GMesh { const ITri* tri; const V3* pos; const VAttr* attr; int flat, ntri; };
struct GCam { V3 pos, r, u, f; float focus, lens; };  // r,u already scaled by tan(fov/2) (r also by aspect)

constexpr int kLutH = 1024, kLutC = 64, kMaxLights = 32, kMaxLobes = 8, kTriFlat = 1 << 30, kGgxE = 48;
struct GScene {
  int width, height, spp0, maxDepth, volDepth; uint32_t seed; int motion, hasPass;
  float clampInd, pixSpread, blades, bladeAngle, squeeze, fringe;
  GCam cam0, cam1;
  V3 envTop, envHor, envBot; float envLum; int nlobe; GLobe lobe[kMaxLobes]; int envShow;
  V3 bgC, bgE; float bgx, bgy, bgr;
  V3 fogS, fogA; float fogG; V3 fogO; float fogR;
  int nlight, nmat, nvol, ntex; GLight light[kMaxLights]; GVol vol[2]; GTex tex[16];
  const GMat* mat; const GDetail* det; const V3* filmLut; const V3* bbLut;  // bbLut: 512 entries, 500..4596 K
  const V2* ggxE;  // kGgxE^2 directional albedo of GGX: (F0 part, F90 part), x = cos, y = roughness
  const ITri* tri; const int* triMat; const V3 *pos0, *pos1; const VAttr* attr;
  const GBall* ball; const GRound* round; const GInst* inst; const GMesh* mesh;
};
struct Hit { float t; int kind, prim; float u, v; int inst = -1; };  // kind: 0 miss, 1 triangle, 2 ball, 3 round. inst >= 0: triangle of an instance
MHD GXf lerpXf(const GInst& g, float t) { if (!g.moving) return g.a; return {mix(g.a.x, g.b.x, t), mix(g.a.y, g.b.y, t), mix(g.a.z, g.b.z, t), mix(g.a.o, g.b.o, t)}; }
MHD V3 xfP(const GXf& m, V3 p) { return m.x * p.x + m.y * p.y + m.z * p.z + m.o; }
MHD int hitMat(const GScene& S, const Hit& h) { return h.inst >= 0 ? S.inst[h.inst].mat : h.kind == 1 ? S.triMat[h.prim] & (kTriFlat - 1) : h.kind == 2 ? S.ball[h.prim].mat : S.round[h.prim].mat; }
