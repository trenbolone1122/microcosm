// Microcosm scene API (v1).  One file per shot: micro/scenes/NAME.cpp (micro/NAME.cpp also works), #include "scene_api.h", defining only
//     void build_NAME(Scene& s, float t);          // t = seconds, 0..8
// Units are millimetres and seconds.  Right-handed, Y up.  Colours are LINEAR (use srgb()/hex()).
// RULES
//  * build_NAME must be a pure function of t (no rand(), clocks, order dependence). Use hash1/hash3/Rng.
//    One long-lived process, one builder thread, normally ascending t: static caches of simulations and
//    shared meshes are fine and encouraged. OpenMP and parallelFor are both available inside.
//  * It is called twice per frame: t, then t+shutter with s.shutterPass = true (only geometry, camera and
//    velocities are read then: skip textures, volumes, paint). Objects with matching vertex/prim counts
//    get true motion blur; others are held still unless you give velocities (mm/s), which always win.
//  * Emit objects in the same order every call. Keep the action near the origin (float precision);
//    ray offsets scale with position, so 0.002 mm features are safe within ~50 mm of it.
//  * Winding is CCW seen from outside; transmissive/SSS meshes must be closed. Overlapping solids of the
//    SAME material merge. Between different transmissive materials higher Mat::priority wins, so overlap
//    liquid slightly into its container. An air bubble is a closed shape of airMat() (ior 1, priority 100).
//  * Mesh::tex is the rest position (mm) used by procedural detail: it sticks to moving objects.
#pragma once
#include "micro_math.h"
#include "fire_shader.h"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

// ---- materials --------------------------------------------------------------------------------
enum class Pat : int {
  None,
  Fbm,        // soft cloudy noise
  Ridged,     // sharp veins / crests
  Cells,      // random constant value per voronoi cell (grains, facets, flakes)
  Bumps,      // rounded voronoi pebbles, 1 at the centre
  Cracks,     // 1 on cell borders, 0 inside; warp makes it organic
  Scratches,  // sparse fine random-direction scratches, 1 on the scratch
  Brushed,    // streaks running along tex Y (machined / drawn metal, fibres)
  Speckle,    // sparse round dots of random size (dust, pores, pigment)
  Rings,      // concentric rings around tex Y (lathe marks, growth rings)
  Waves,      // sine bands along tex Y (grooves, threads)
  Weave,      // over-under cloth height in tex XZ
  Marble      // strongly domain-warped flowing bands (inks, soap film)
};
// A detail layer computes v in 0..1, then m = clamp((v-lo)/(hi-lo)) * (useW ? vertex w : 1) and
// applies every non-zero effect scaled by m. Evaluated per ray hit, so it resolves at any zoom.
struct Detail {
  Pat pat = Pat::None;
  V3 size{1, 1, 1};     // feature size in mm per tex axis (anisotropic allowed)
  int octaves = 4;
  float warp = 0;       // domain warp, in units of feature size
  float lo = 0, hi = 1;
  float bump = 0;       // height in mm, + is outward (true slope, keep well below size)
  V3 color{0, 0, 0};
  float colorMix = 0;   // 0..1 blend of base colour towards color
  float rough = 0, metal = 0, trans = 0, coat = 0, sss = 0;  // added to the material value, result clamped
  float film = 0;       // added film thickness in nm
  float emit = 0;       // surface emission is multiplied by mix(1, m, emit)
  bool useW = false;
  uint32_t seed = 0;
};
struct Mat {
  std::string name;
  V3 color{.8f, .8f, .8f};   // diffuse albedo / metal F0 / transmission tint at the surface
  float metal = 0, rough = .4f, ior = 1.5f, spec = 1;  // spec scales the dielectric highlight
  float aniso = 0;           // 0..0.95, highlight stretched ACROSS anisoAxis (= groove direction in tex space)
  V3 anisoAxis{0, 1, 0};
  // solid dielectric
  float trans = 0;           // 1 = glass / liquid
  V3 absorb{0, 0, 0};        // Beer-Lambert per mm. Helper: tintAt(color, mm)
  V3 scatter{0, 0, 0};       // volume scattering per mm (cloudy gel, wax, milk, ice haze)
  float g = 0;               // phase anisotropy -0.9..0.9
  float disp = 0;            // dispersion n(blue)-n(red): glass .01, diamond .044
  int priority = 0;
  bool fastShadow = false;   // light passes straight through, tinted: clean light under/inside glass, no caustics
  // thin sheets (single surface, no inside): soap film, petals, paper, foil
  bool thin = false;
  float diffTrans = 0;       // share of diffuse light passing through a thin sheet
  // extras
  V3 emit{0, 0, 0};          // radiance, multiplied by vertex w. Emissive meshes glow but are not sampled
                             // as lights: pair small bright ones with a sphereLight.
  float coat = 0, coatRough = .05f;
  float sheen = 0; V3 sheenColor{1, 1, 1};
  float sss = 0; V3 sssRadius{1, .4f, .2f};  // random-walk subsurface; radius = mean free path mm
  float film = 0, filmIor = 1.33f;           // thin-film interference, thickness nm (soap 100..900)
  std::vector<Detail> detail;                // up to 6 used, in order
  bool soapFn = false;                       // thin only: film nm = soapFilmNm(tex, col, w, film) from
                                             //   include/soap_device.h; col and w are then data, not tint
  bool emitCol = false;                      // emission also multiplied by vertex/instance colour
  // textures: ids from Scene::texture(), bilinear, looked up with Mesh::uv, -1 = none
  int colorTex = -1;                         // RGB, multiplies color
  int roughTex = -1;                         // R, multiplies rough
  int bumpTex = -1; float bumpScale = 0;     // R * bumpScale = height in mm
  int filmTex = -1;                          // R = thickness in nm, added to film
  int filmLut = -1;                          // optional RGB reflectance table replacing the built-in spectral
  float filmLutMax = 1500;                   //   Airy one: u = thickness/filmLutMax, v = cos(theta)
  Mat& add(const Detail& d) { detail.push_back(d); return *this; }
};
// absorption so that white light becomes `c` after travelling `mm`
inline V3 tintAt(V3 c, float mm) { auto f = [&](float x) { return -std::log(std::max(x, 1e-4f)) / mm; }; return {f(c.x), f(c.y), f(c.z)}; }
inline Mat diffuseMat(V3 c, float rough = .5f) { Mat m; m.color = c; m.rough = rough; return m; }
inline Mat metalMat(V3 f0, float rough = .2f) { Mat m; m.color = f0; m.metal = 1; m.rough = rough; return m; }
inline Mat glassMat(float ior = 1.5f, float rough = 0, V3 absorb = V3(0.f)) { Mat m; m.color = V3(1.f); m.trans = 1; m.ior = ior; m.rough = rough; m.absorb = absorb; return m; }
inline Mat soapFilmMat(float nm = 400) { Mat m = glassMat(1.33f); m.thin = true; m.film = nm; m.filmIor = 1.33f; return m; }
inline Mat waterMat() { return glassMat(1.333f); }
inline Mat airMat() { Mat m = glassMat(1.f); m.priority = 100; return m; }
namespace F0 {  // linear metal reflectances
constexpr V3 silver{.972f, .960f, .915f}, aluminium{.913f, .922f, .924f}, gold{1.f, .766f, .336f}, copper{.955f, .638f, .538f},
    steel{.56f, .57f, .58f}, chromium{.550f, .556f, .554f}, titanium{.542f, .497f, .449f}, brass{.887f, .789f, .434f}, tungsten{.50f, .48f, .45f};
}

// blackbody chromaticity (linear sRGB, luminance 1) and relative luminance vs 1800 K
V3 blackbodyColor(float kelvin);
float blackbodyPower(float kelvin);

// ---- transforms -------------------------------------------------------------------------------
struct Xf {  // affine: columns x,y,z + origin
  V3 x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1}, o{0, 0, 0};
  V3 point(V3 p) const { return x * p.x + y * p.y + z * p.z + o; }
  V3 vec(V3 v) const { return x * v.x + y * v.y + z * v.z; }
  V3 normal(V3 n) const { return normalize(cross(y, z) * n.x + cross(z, x) * n.y + cross(x, y) * n.z); }
  float det() const { return dot(x, cross(y, z)); }
};
inline Xf operator*(const Xf& a, const Xf& b) { return {a.vec(b.x), a.vec(b.y), a.vec(b.z), a.point(b.o)}; }  // b applied first
inline Xf move(V3 p) { Xf m; m.o = p; return m; }
inline Xf scale(V3 s) { Xf m; m.x.x = s.x; m.y.y = s.y; m.z.z = s.z; return m; }
inline Xf scale(float s) { return scale(V3(s)); }
inline Xf rotate(V3 axis, float rad) { axis = normalize(axis); Xf m; m.x = rotateAxis(m.x, axis, rad); m.y = rotateAxis(m.y, axis, rad); m.z = rotateAxis(m.z, axis, rad); return m; }
inline Xf alignY(V3 dir) { Xf m; m.y = normalize(dir); onb(m.y, m.z, m.x); return m; }  // local +Y -> dir

// ---- meshes -----------------------------------------------------------------------------------
struct Tri { int a, b, c; };
struct Mesh {
  std::vector<V3> pos;       // required
  std::vector<Tri> tri;      // required
  std::vector<V3> nrm;       // empty = computed smooth normals when added
  std::vector<V3> tex;       // empty = pos before the add() transform
  std::vector<V3> col;       // empty = white; multiplies Mat::color
  std::vector<float> rough;  // empty = Mat::rough; replaces it per vertex
  std::vector<V2> uv;        // needed only for textures
  std::vector<float> w;      // empty = 1; scales Mat::emit and Detail layers with useW
  std::vector<V3> vel;       // optional explicit velocity mm/s in world space (for remeshed liquids)
  bool flat = false;         // faceted shading (crystals, fractures)
  bool motion = true;        // false = never pair vertices between t and t+shutter
  Mesh& computeNormals();
  Mesh& append(const Mesh& o);                              // merge (attributes filled as needed)
  Mesh& apply(const Xf& x);                                 // bakes pos/nrm only, tex keeps rest position
  Mesh& displace(const std::function<float(V3 p, V3 n)>& h);  // move along normal by h mm, parallel; renormals
  Mesh& paint(const std::function<V3(V3 p, V3 n)>& c);      // fill col, parallel
  Mesh& weight(const std::function<float(V3 p, V3 n)>& f);  // fill w, parallel
};

// ---- lights, environment, camera --------------------------------------------------------------
struct Light {
  enum Type : int { Quad, Disk, Sphere } type = Quad;
  V3 pos{0, 0, 0};           // centre
  V3 u{1, 0, 0}, v{0, 0, 1}; // half extents (Quad/Disk); emits towards cross(u,v), and behind if twoSided
  float radius = 1;          // Sphere only
  V3 radiance{1, 1, 1};
  int tex = -1;              // Quad only: RGB texture multiplying radiance over the card
  float soft = .25f;         // 0 = uniform card, 1 = strong falloff to the edges (softbox look in reflections)
  bool visible = false;      // seen by camera rays, also straight through thin sheets (reflections/refractions always see Quad/Disk)
  bool twoSided = false;
};
struct EnvLobe { V3 dir{0, 1, 0}; V3 radiance{1, 1, 1}; float width = 20; };  // soft glow, width = gaussian sigma in degrees
struct Env {
  V3 top{.25f, .27f, .3f}, horizon{.08f, .08f, .09f}, bottom{.02f, .02f, .02f};  // lighting + reflections
  std::vector<EnvLobe> lobes;                                                 // up to 8
  bool showToCamera = false;                      // false: camera (and rays straight through thin sheets) see bg
  V3 bgCenter{.02f, .02f, .025f}, bgEdge{0, 0, 0};  // radial backdrop gradient
  V2 bgPos{.5f, .5f}; float bgRadius = .8f;       // in screen heights
};
struct Fog { V3 scatter{0, 0, 0}, absorb{0, 0, 0}; float g = .3f; };  // haze per mm filling all air, lit by lights
// Dense grid(s), x fastest: index = x + nx*(y + ny*z). Any channel may be empty. Voxel centres, trilinear.
// Uploaded as 32-bit floats. Scattering is tracked with full multiple scattering and light shadows;
// absorption + emission are integrated smoothly along every camera, bounce and shadow ray.
struct Volume {
  int nx = 0, ny = 0, nz = 0;
  V3 lo{0, 0, 0}, hi{1, 1, 1};
  std::vector<float> scatter;         // sigma_s per mm (smoke, powder)
  std::vector<float> absorb;          // sigma_a per mm (soot)
  std::vector<float> kelvin;          // temperature: emits blackbody(T) * absorb
  std::vector<float> glow;            // extra emission per mm, times glowColor (blue CH zone)
  int tx = 0, ty = 0, tz = 0;         // optional lower-res albedo grid over the same box
  std::vector<V3> tint;               //   multiplies albedo
  V3 albedo{1, 1, 1};                 // single-scattering colour of `scatter`
  float scatterScale = 1, absorbScale = 1, emitScale = 1;  // emitScale = radiance of an opaque 1800 K flame
  V3 glowColor{.1f, .25f, 1};
  float g = .3f;                      // phase anisotropy
  bool lightsSurfaces = true;         // false: only camera/specular paths see the emission (you add sphereLights)
  std::vector<V3> fire;               // flame state (Z, B, S) per voxel, shaded by fire_shader.h instead of absorb/kelvin/glow
  std::vector<V3> fireVel;            // optional coarse gas velocity over the same box, mm/s: motion blur of the flame
  int vx = 0, vy = 0, vz = 0;
  FireParams fireP;
};
struct Texture { int w = 0, h = 0, channels = 1; std::vector<float> data; bool repeat = true; };  // 1, 3 or 4 channels
struct Camera {
  V3 pos{0, 0, 50}, target{0, 0, 0}, up{0, 1, 0};
  float vfov = 25;           // vertical degrees
  float focusDistance = 50;  // mm from pos to the focal plane, measured along the view axis
  float aperture = 0;        // lens radius in mm (0 = pinhole). Macro: 0.5..4 at 30..60mm
  int blades = 0;            // 0 = round bokeh, 5..9 = polygon
  float bladeAngle = 0, squeeze = 1;  // squeeze < 1 = oval anamorphic bokeh
  float fringe = 0;          // longitudinal colour fringing, e.g. .003
  V3 vel{0, 0, 0}, targetVel{0, 0, 0};  // mm/s, used only with Scene::selfMotion
  void focusOn(V3 p) { focusDistance = dot(p - pos, normalize(target - pos)); }
};
struct Post {
  float exposure = 0;        // stops
  float contrast = 1, saturation = 1;
  V3 gain{1, 1, 1};          // white balance
  float bloom = .04f, bloomSize = .02f;  // energy fraction, radius in image heights
  float vignette = .15f;
  bool filmic = true;        // filmic shoulder + sRGB; false = plain sRGB clip
};

constexpr float kAuto = 1e30f;  // velocity not given: derive it from the t+shutter build

// ---- scene ------------------------------------------------------------------------------------
struct Ball { V3 c; float r; V3 col{1, 1, 1}; float w = 1; int mat = 0; uint32_t id = 0; V3 vel{kAuto, 0, 0}; };  // id offsets the detail pattern
struct Round { V3 a, b; float ra, rb; V3 ref; float s0, s1; V3 col; float w; int mat; V3 va{kAuto, 0, 0}, vb{kAuto, 0, 0}; };
struct Inst { std::shared_ptr<const Mesh> mesh; int mat; Xf xf; V3 col{1, 1, 1}; float w = 1, roughAdd = 0; uint32_t id = 0; V3 vel{kAuto, 0, 0}; };
struct Scene {
  Camera cam; Env env; Fog fog; Post post;
  bool shutterPass = false;                                   // see RULES
  bool selfMotion = false;                                    // set true to skip the second call: motion then comes only
                                                              // from vel fields and cam.vel / cam.targetVel
  float shutter = 0;                                          // seconds between the two calls
  int width = 0, height = 0;                                  // output size, for level of detail decisions
  int quality = 2;                                            // 0 draft, 1 preview, 2 final
  std::vector<Mat> mats;
  std::vector<Light> lights;                                  // up to 32
  std::vector<Volume> volumes;                                // up to 2, not overlapping
  std::vector<std::shared_ptr<const Texture>> textures;       // up to 16
  struct Obj { Mesh m; int mat; };
  std::vector<Obj> objs;
  std::vector<Inst> insts;                                    // may be filled directly (parallel) for big counts
  std::vector<Ball> balls;                                    // same; 1-3 million is fine
  std::vector<Round> rounds; std::vector<int> roundObj;

  int mat(const Mat& m) { mats.push_back(m); return int(mats.size()) - 1; }  // returns material id
  // Upload is cached by pointer: keep static textures in a static shared_ptr.
  int texture(std::shared_ptr<const Texture> t) { textures.push_back(std::move(t)); return int(textures.size()) - 1; }
  int texture(Texture t) { return texture(std::make_shared<const Texture>(std::move(t))); }
  // mesh rebuilt this frame, copied/transformed into the scene (std::move it in to avoid the copy)
  void add(Mesh m, int mat, const Xf& x = {});
  // cached mesh: keep the shared_ptr static, geometry uploads once, transform is free. 100k instances are fine.
  void instance(std::shared_ptr<const Mesh> m, int mat, const Xf& x = {}, V3 col = V3(1.f), float w = 1) { insts.push_back({std::move(m), mat, x, col, w}); }
  Ball& sphere(V3 c, float r, int mat, V3 col = V3(1.f), float w = 1) { balls.push_back({c, r, col, w, mat, uint32_t(balls.size())}); return balls.back(); }  // exact
  Round& roundCone(V3 a, float ra, V3 b, float rb, int mat, V3 col = V3(1.f), float w = 1);  // exact capsule/cone
  // smooth exact fibre through pts (Catmull-Rom) with round ends. r and vel: one entry or one per point.
  // tex = (local x, mm along fibre, local z), so Brushed runs along it. For flat cut ends use makeTube.
  void curve(const std::vector<V3>& pts, const std::vector<float>& r, int mat, int sub = 4, V3 col = V3(1.f), float w = 1, const std::vector<V3>& vel = {});

  Light& light(const Light& l) { lights.push_back(l); return lights.back(); }
  // softbox at `pos` aimed at `at`, full size w x h mm
  Light& softbox(V3 pos, V3 at, float w, float h, V3 radiance, float soft = .25f, V3 up = V3(0, 1, 0));
  // also usable inside flames: unless visible, hidden from camera, mirrors and glass; lights diffuse/rough surfaces only
  Light& sphereLight(V3 pos, float r, V3 radiance, bool visible = false);
};

// ---- helpers ----------------------------------------------------------------------------------
struct Rng {
  uint32_t s;
  explicit Rng(uint32_t seed) : s(hashu(seed + 0x51ed27u)) {}
  float f() { s = s * 747796405u + 2891336453u; return u01(hashu(s)); }        // 0..1
  float f(float a, float b) { return a + (b - a) * f(); }
  float gauss() { float u = std::max(f(), 1e-7f); return std::sqrt(-2 * std::log(u)) * std::cos(kTau * f()); }
  V3 dir() { float z = f(-1, 1), a = f(0, kTau), r = std::sqrt(std::max(0.f, 1 - z * z)); return {r * std::cos(a), z, r * std::sin(a)}; }
};
inline void parallelFor(int n, const std::function<void(int)>& fn, int grain = 64) {
  static const int nt = [] { const char* e = std::getenv("MICRO_THREADS"); int k = e ? std::atoi(e) : int(std::min(8u, std::thread::hardware_concurrency())); return std::max(1, k); }();
  if (nt == 1 || n <= grain) { for (int i = 0; i < n; i++) fn(i); return; }
  std::atomic<int> next{0}; std::vector<std::thread> th;
  for (int k = 0; k < std::min(nt, (n + grain - 1) / grain); k++) th.emplace_back([&] {
    for (int i; (i = next.fetch_add(grain)) < n;) for (int j = i, e = std::min(n, i + grain); j < e; j++) fn(j); });
  for (auto& t : th) t.join();
}

// Mesh makers. All closed ones have outward normals. Around/along counts control tessellation.
Mesh makeSphere(float r, int subdiv = 6);                              // icosphere: 20*4^subdiv tris (7=328k)
Mesh makeBox(V3 half, float bevel = 0, int seg = 4, int face = 1);     // rounded box; face = splits per side for displacement
Mesh makePlane(float w, float d, int nx, int nz);                      // XZ plane facing +Y, centred
Mesh makeHeightfield(float w, float d, int nx, int nz, const std::function<float(float x, float z)>& y);
Mesh makeFrustum(float r0, float r1, float h, int around = 96, float bevel = 0);  // along +Y from y=0 to h, capped
Mesh makeLathe(const std::vector<V2>& profile, int around = 128);      // (radius,y) points bottom->top, outer surface; end at radius 0 to close
Mesh makeTube(const std::vector<V3>& path, const std::vector<float>& r, int around = 32, bool caps = true, bool closed = false);
Mesh makeTorus(float R, float r, int around = 192, int tube = 48);     // around Y
// Isosurface of f<0 (ideally a distance field) in box lo..hi with cell size `cell` mm. Best route for liquids,
// melts and organic blobs. f may be scaled/warped: raise `lip` if holes appear (upper bound on |grad f|).
Mesh makeSdf(const std::function<float(V3)>& f, V3 lo, V3 hi, float cell, float lip = 1.5f);

// SDF bricks (negative inside)
inline float sdSphere(V3 p, V3 c, float r) { return length(p - c) - r; }
inline float sdCapsule(V3 p, V3 a, V3 b, float ra, float rb) { V3 d = b - a; float h = clampf(dot(p - a, d) / std::max(dot(d, d), 1e-12f)); return length(p - a - d * h) - mix(ra, rb, h); }
inline float sdBox(V3 p, V3 half, float round = 0) { V3 q = absv(p) - half + round; return length(maxv(q, V3(0.f))) + std::min(maxc(q), 0.f) - round; }
inline float sdCylY(V3 p, float r, float halfH, float round = 0) { float a = std::hypot(p.x, p.z) - r + round, b = std::fabs(p.y) - halfH + round; return std::min(std::max(a, b), 0.f) + std::hypot(std::max(a, 0.f), std::max(b, 0.f)) - round; }
inline float smin(float a, float b, float k) { float h = std::max(k - std::fabs(a - b), 0.f) / k; return std::min(a, b) - h * h * h * k * (1.f / 6.f); }  // smooth union
inline float smax(float a, float b, float k) { return -smin(-a, -b, k); }

#include "scene_api_impl.h"
