// Shot 02, writing - one unbroken push from the wide page to the macro.  90 frames at 60 fps (0-89); the next frame is build_pen's frame 330.
//
// Frame 0 is build_pen's frame 60 (with the steel nose of the intro) and t = 1.5 s is its frame 330, in position and in speed. In between:
//   page    the stroke is the original one, point for point. The hand runs along it from its speed at frame 60 (6.6 mm/s) and eases to the slow
//           0.62 mm/s early; from about frame 69 on the page clock is simply t + 4 s, so ball, ink and paper arrive at frame 330 by themselves
//   camera  the original push on a clock 11 % faster. The slow creep that build_pen adds after its push is laid under it, on the late page clock
//   nose    fixed to the barrel until it is well out of the picture, then drawn up the pen, so its shade is gone before the cut
//
// penintro.cpp (and pen_ink08.h through it) is compiled into a namespace of this file, so all pen scenes can be linked into one build.
#define penintro_ref penbridge_ref
#define penintro_ref_build_pen penbridge_ref_build_pen
#define build_penintro penbridge_ref_build_penintro
#include "penintro.cpp"
#undef penintro_ref
#undef penintro_ref_build_pen
#undef build_penintro

namespace penbridge_ref { namespace bridge {

constexpr double T0 = 1.0, T1 = 5.5, LEN = 1.5;             // build_pen's clock at both ends (frames 60 and 330); length of this shot in seconds
constexpr float NOSE_GO = 1.10f, NOSE_GONE = 1.48f;         // the nose leaves while nobody can see it

// ---------------------------------------------------------------- the hand
double ease(double u) { u = u < 0 ? 0 : u > 1 ? 1 : u; return u * u * u * (u * (6 * u - 15) + 10); }
double easeArea(double u) { u = u < 0 ? 0 : u; return u >= 1 ? u - 0.5 : u * u * u * u * (u * (u - 3) + 2.5); }      // integral of ease
double paceAt(double t) { const double u = std::min(1.0, std::max(0.0, (t - T_SLOW0) / (double(T_SLOW1) - T_SLOW0))); return V_HAND - (V_HAND - double(SPEED)) * u * u * (3 - 2 * u); }   // d travel / dt before the stop
double wayAt(double t) {                                    // travel() in double precision, before the stop
    const double b = double(T_SLOW1) - T_SLOW0, u = std::min(1.0, std::max(0.0, (t - T_SLOW0) / b)), r = t >= T_SLOW1 ? t - 0.5 * (double(T_SLOW0) + T_SLOW1) : b * (u * u * u - 0.5 * u * u * u * u);
    return V_HAND * (t - T_SLOW1) - (V_HAND - double(SPEED)) * (r - 0.5 * b);
}
struct Clock { float t, rate; };                            // build_pen's time, and how fast it runs
Clock pageClock(double t) {
    static const double s0 = wayAt(T0), v0 = paceAt(T0), v1 = SPEED, slow = 2 * ((wayAt(T1) - s0) / LEN - v1) / (v0 - v1) * LEN;   // the easing ends where the distance comes out right
    if (t >= slow) return {float(t + (T1 - LEN)), 1.f};
    const double s = s0 + v0 * t - (v0 - v1) * slow * easeArea(t / slow), v = v0 - (v0 - v1) * ease(t / slow);
    if (t <= 0) return {float(T0 + t), 1.f};
    double lo = T0, hi = T1; for (int k = 0; k < 48; k++) { const double m = 0.5 * (lo + hi); (wayAt(m) < s ? lo : hi) = m; }
    return {float(0.5 * (lo + hi)), float(v / paceAt(0.5 * (lo + hi)))};
}

// ---------------------------------------------------------------- the camera: buildCamera() with its push, creep and tracking on clocks of their own
void buildCamera(Scene& sc, double t, const State& S) {
    const float farD = 680.f, nearD = 7.3f, c0 = float(T0 + t * (2.66 - T0) / LEN);                        // the push ends exactly with the shot
    const float push = smootherstep(0.9f, 2.66f, c0), creep = smoothstep(2.3f, 7.8f, float(t + (T1 - LEN))) * float(ease(t / LEN)), drift = 1 - smoothstep(-0.7f, 1.9f, c0);
    const float d0 = std::exp(mix(std::log(farD), std::log(nearD), push)), dist = d0 * mix(1.f, 0.70f, creep) * (1 + 0.085f * drift);
    const float az = mix(-0.42f, -0.30f, push) + 0.22f * creep - 0.11f * drift, el = mix(0.50f, 0.150f, push) + 0.105f * creep + 0.035f * drift;
    const V3 d{std::sin(az) * std::cos(el), std::sin(el), std::cos(az) * std::cos(el)}, right{std::cos(az), 0, -std::sin(az)}, up = cross(d, right);
    const float w = 1.5f, along = S.s <= -w ? 0.f : S.s >= w ? S.s : sq(S.s + w) / (4 * w);                // picks up the moving tip gradually; build_pen: max(0, s)
    const V3 contact = Path::at(along * 0.94f + 0.02f), hero = contact + V3{0.13f, 0.345f - 0.085f * creep, 0};
    const float k = (d0 - nearD) / (farD - nearD);
    const V3 at = hero + (right * 5.f + up * 27.f) * k;
    Camera& c = sc.cam; c.target = at; c.pos = at + d * dist; c.vfov = 11.5f;
    c.aperture = std::exp(mix(std::log(4.6f), std::log(0.10f), push));
    V3 nip = S.c; nip.y = std::max(0.f, S.c.y - R - S.lift); nip += V3{std::sin(az), 0, std::cos(az)} * 0.13f;
    c.focusOn(mix(S.pen(0, 0, 24) + d * 4.f, nip, smootherstep(0.85f, 1.95f, c0)));
}

}}  // namespace penbridge_ref::bridge

void build_penbridge(Scene& s, float t) {
    using namespace penbridge_ref;
    static const MeshPtr nose = intro::makeNose();
    const bool nosed = t - (s.shutterPass ? s.shutter : 0.f) < float(bridge::LEN) - 1e-4f;                  // the same parts through one exposure
    const bridge::Clock K = bridge::pageClock(t);
    State S(K.t); S.vel = S.vel * K.rate; S.omega *= K.rate;                                                // speeds on the page, in real seconds
    const Mats M = buildMaterials(s);
    buildPaper(s, M, S);
    buildPen(s, M, S);
    if (nosed) { Xf x; x.x = S.px; x.y = S.py; x.z = S.pz; x.o = S.c + S.py * (60.f * smootherstep(bridge::NOSE_GO, bridge::NOSE_GONE, t)); s.instance(nose, M.cone, x); }
    buildBall(s, M, S);
    buildLead(s, M, S);
    buildLine(s, M, S);
    buildBridge(s, M, S);
    for (V3& v : s.objs.back().m.vel) v = v * K.rate;                                                       // ink threads carry their own velocity
    buildLights(s);
    bridge::buildCamera(s, t, S);
}
