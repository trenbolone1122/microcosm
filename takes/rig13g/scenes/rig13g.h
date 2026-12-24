// Needle drive and overhead suspension for shot 05. Owner: optix_engineer.
// Include INSIDE namespace powder, after driveAxes(), hangPoint() and needleTip(); call rig13g::add(s, t) once per build. It includes nothing itself: scene_api.h must come first.
// Replaces carriage(), stage(), stand() and their materials. Adds meshes and materials only: no lights, volumes or textures.
namespace rig13g {
struct Pose { Xf drive, stage; V3 vel, hang; float shank; };
// sizes, mm. Drive axes: X towards the camera side, Y back along the needle, Z up
constexpr float kNose = 94;       // collet nose behind the tip; the needle mesh ends hidden in the chuck at 125
constexpr float kFront = 112;     // nothing on the fixed stage reaches nearer to the balloon
constexpr float kBarEnd = 420;    // rail, base bar and rods run out of frame
constexpr float kPostAt = 186;    // post, along the rail
constexpr float kCoupling = 37.8f;  // centre of the overhead coupling, along the arm from the thread; everything thicker than the arm starts at 32 or beyond
// ================================================================ solids
// Units mm. The camera sees the +X side and the rear (+Y) ends of the drive, almost level, at about .16 mm per pixel: every edge break is .25 mm or wider and no
// surface pattern is finer than that. Milled parts are distance fields (true fillets, pockets, counterbores), round parts are lathe profiles, long bars are extrusions.
static float cbox(V3 p, V3 h, V3 ch, float k) {  // box with flat chamfers ch = (edges along Z, along X, along Y), every edge softened over k
  const V3 q = absv(p) - h; float d = smax(smax(q.x, q.y, k), q.z, k);
  d = smax(d, (q.x + q.y + ch.x) * .7071f, k); d = smax(d, (q.y + q.z + ch.y) * .7071f, k); return smax(d, (q.x + q.z + ch.z) * .7071f, k);
}
static float slotRect(float a, float b, float ha, float hb, float r) { const float x = std::fabs(a) - ha + r, y = std::fabs(b) - hb + r; return std::min(std::max(x, y), 0.f) + std::hypot(std::max(x, 0.f), std::max(y, 0.f)) - r; }  // end-milled pocket outline
struct Corner { float x, z, r; };
static Mesh bar(const std::vector<Corner>& c, float y0, float y1, float ch) {  // extruded bar: outline in X,Z running up the +X side, each corner rounded by r, both ends chamfered by ch
  std::vector<V2> p, q; const int n = c.size(); auto dir = [](Corner a, Corner b) { const float x = b.x - a.x, z = b.z - a.z, l = std::hypot(x, z); return V2{x / l, z / l}; };
  for (int i = 0; i < n; i++) { const Corner a = c[(i + n - 1) % n], m = c[i], b = c[(i + 1) % n]; const V2 u = dir(a, m), v = dir(m, b); const float r = std::min(m.r, .45f * std::min(std::hypot(m.x - a.x, m.z - a.z), std::hypot(b.x - m.x, b.z - m.z)));
    for (int k = 0; k <= 6; k++) { const float t = k / 6.f, w0 = sq(1 - t), w2 = t * t; p.push_back({m.x - u.x * r * w0 + v.x * r * w2, m.z - u.y * r * w0 + v.y * r * w2}); const float dx = mix(u.x, v.x, t), dz = mix(u.y, v.y, t), l = std::max(1e-6f, std::hypot(dx, dz)); q.push_back({dz / l, -dx / l}); } }
  Mesh m; const int M = p.size(); std::vector<int> ring; auto put = [&](float y, float in, float ny) { ring.push_back(m.pos.size()); const float s = 1 / std::sqrt(1 + ny * ny); for (int i = 0; i < M; i++) { m.pos.push_back({p[i].x - q[i].x * in, y, p[i].y - q[i].y * in}); m.nrm.push_back({q[i].x * s, ny * s, q[i].y * s}); } };
  put(y0, ch, -1); put(y0 + ch, 0, -1); const int L = std::max(1, int((y1 - y0) / 20)); for (int k = 0; k <= L; k++) put(mix(y0 + ch, y1 - ch, float(k) / L), 0, 0); put(y1 - ch, 0, 1); put(y1, ch, 1);
  for (size_t j = 0; j + 1 < ring.size(); j++) { if (j == 1 || j + 3 == ring.size()) continue; for (int i = 0; i < M; i++) { const int k = (i + 1) % M, a = ring[j] + i, b = ring[j] + k, d = ring[j + 1] + i, e = ring[j + 1] + k; m.tri.push_back({a, e, b}); m.tri.push_back({a, d, e}); } }
  for (int e = 0; e < 2; e++) { const int from = e ? ring.back() : ring[0], o = m.pos.size(); V3 g(0.f); for (int i = 0; i < M; i++) g += m.pos[from + i] / float(M); m.pos.push_back(g); m.nrm.push_back({0, e ? 1.f : -1.f, 0}); for (int i = 0; i < M; i++) { const V3 x = m.pos[from + i]; m.pos.push_back(x); m.nrm.push_back({0, e ? 1.f : -1.f, 0}); }
    for (int i = 0; i < M; i++) { const int a = o + 1 + i, b = o + 1 + (i + 1) % M; if (e) m.tri.push_back({o, b, a}); else m.tri.push_back({o, a, b}); } }
  return m;
}
static Mesh turned(const std::vector<V2>& corners, int around, const std::function<float(float, float)>& cut = nullptr, float brk = .24f) {  // lathe work: straight runs between corners, each corner broken by brk; cut(angle, y) = depth of milled flutes
  Mesh m; std::vector<V2> p, nn; const int n = corners.size(); auto dir = [](V2 a, V2 b) { const float x = b.x - a.x, y = b.y - a.y, l = std::max(1e-6f, std::hypot(x, y)); return V2{x / l, y / l}; };
  for (int i = 0; i < n; i++) { const V2 c = corners[i]; if (i == 0 || i == n - 1) { const V2 d = i ? dir(corners[i - 1], c) : dir(c, corners[1]); p.push_back(c); nn.push_back({d.y, -d.x}); continue; }
    const V2 a = dir(corners[i - 1], c), b = dir(c, corners[i + 1]); const float la = std::hypot(c.x - corners[i - 1].x, c.y - corners[i - 1].y), lb = std::hypot(c.x - corners[i + 1].x, c.y - corners[i + 1].y), r = std::min(brk, .42f * std::min(la, lb));
    for (int k = 0; k <= 6; k++) { const float t = k / 6.f, w0 = sq(1 - t), w2 = t * t; p.push_back({c.x - a.x * r * w0 + b.x * r * w2, c.y - a.y * r * w0 + b.y * r * w2}); const V2 d{mix(a.x, b.x, t), mix(a.y, b.y, t)}; const float l = std::max(1e-6f, std::hypot(d.x, d.y)); nn.push_back({d.y / l, -d.x / l}); } }
  if (cut) { std::vector<V2> q, z; for (size_t i = 0; i + 1 < p.size(); i++) { const int s = std::max(1, int(std::hypot(p[i + 1].x - p[i].x, p[i + 1].y - p[i].y) / .20f)); for (int k = 0; k < s; k++) { const float t = float(k) / s; q.push_back({mix(p[i].x, p[i + 1].x, t), mix(p[i].y, p[i + 1].y, t)}); z.push_back({mix(nn[i].x, nn[i + 1].x, t), mix(nn[i].y, nn[i + 1].y, t)}); } } q.push_back(p.back()); z.push_back(nn.back()); p = q; nn = z; }
  const int M = p.size(); auto rad = [&](float x, float th, float y) { return std::max(0.f, x - (cut ? cut(th, y) : 0.f)); };
  for (int j = 0; j < M; j++) for (int i = 0; i <= around; i++) { const float th = kTau * i / around, s = std::sin(th), c = std::cos(th), r = rad(p[j].x, th, p[j].y); m.pos.push_back({r * s, p[j].y, r * c}); V3 k{nn[j].x * s, nn[j].y, nn[j].x * c};
    if (cut && r > .01f) { const float da = (rad(p[j].x, th + .004f, p[j].y) - rad(p[j].x, th - .004f, p[j].y)) / .008f, dy = (rad(p[j].x, th, p[j].y + .02f) - rad(p[j].x, th, p[j].y - .02f)) / .04f; k = normalize(k - V3(c, 0, -s) * (da / r * nn[j].x) - V3(0, dy * nn[j].x, 0)); } m.nrm.push_back(normalize(k)); }
  for (int j = 0; j + 1 < M; j++) for (int i = 0; i < around; i++) { const int a = j * (around + 1) + i, b = a + 1, c = a + around + 1; m.tri.push_back({a, b, c + 1}); m.tri.push_back({a, c + 1, c}); }
  return m;
}
static Mesh screw(float r, float h, V3 at, V3 dir) {  // socket head: rounded rim, true hex recess, each one turned to its own angle
  Mesh m = makeSdf([=](V3 p) { const float q = std::hypot(p.x, p.z), hex = std::max({std::fabs(p.x), std::fabs(.5f * p.x + .866f * p.z), std::fabs(.5f * p.x - .866f * p.z)}) - r * .50f; const float d = smax(q - r, std::fabs(p.y - .5f * h) - .5f * h, .3f); return smax(d, -std::max(hex, .3f * h - p.y), .16f); }, V3(-r - .2f, -.2f, -r - .2f), V3(r + .2f, h + .2f, r + .2f), .055f);
  m.apply(rotate({0, 1, 0}, at.x * 3.1f + at.y * 1.7f + at.z * 2.3f)); m.apply(move(at) * alignY(dir)); return m;
}
struct Rig { Mesh steel, dark, rail, black, block, screws, oxide; };
static void collar(Mesh& to, Mesh& screws, const Xf& x, float R, float bore, float hh) {  // split clamping collar around local Y: slit at -.6 rad below +X, its tangent screw in a counterbore above
  const float sx = .5f * (R + bore), cb = .42f * (R - bore), fz = .42f * std::sqrt(R * R - sx * sx); const float s = std::sin(-.6f), c = std::cos(-.6f); const Xf T = x * Xf{{c, 0, s}, {0, 1, 0}, {-s, 0, c}, {}};
  Mesh m = makeSdf([=](V3 p) { const float q = std::hypot(p.x, p.z), y = std::fabs(p.y); float d = smax(q - R, y - hh, .3f); d = smax(d, (q - R + y - hh + .16f * hh + .3f) * .7071f, .25f); d = smax(d, smin(q - R + .3f, .30f * hh - y, .25f), .25f);
    d = smax(d, bore - q, .25f); d = smax(d, -std::max(std::fabs(p.z) - .24f, -p.x), .2f); return smax(d, -std::max(std::hypot(p.x - sx, p.y) - cb, fz - p.z), .2f); }, V3(-R - .3f, -hh - .3f, -R - .3f), V3(R + .3f, hh + .3f, R + .3f), R > 8 ? .15f : .10f);
  m.apply(T); to.append(m); Mesh b = screw(cb - .14f, .95f * cb, {sx, 0, fz}, {0, 0, 1}); b.apply(T); screws.append(b);
}
// ================================================================ moves with the needle; Y = distance behind the tip
static const Rig& carriage(const Pose& pose) {
  static const Rig R = [&] { Rig r; const float bore = pose.shank + .015f, nose = pose.shank + .40f;
    // collet: a short straight land closed on the needle, then a clean cone; three slots with round ends split it into jaws
    r.steel = makeSdf([=](V3 p) { const float q = std::hypot(p.x, p.z); float d = smax(smax(q - mix(nose, 3.75f, clampf((p.y - 95.4f) / 7.8f)), kNose - p.y, .3f), p.y - 107.f, .2f); d = smax(d, bore - q, .12f);
      for (int k = 0; k < 3; k++) { const float a = .55f + kTau * k / 3, c = std::cos(a), s = std::sin(a), side = std::hypot(p.z * c - p.x * s, std::max(0.f, p.y - 100.9f)) - .17f; d = smax(d, -std::max(side, -(p.x * c + p.z * s)), .14f); } return d; }, {-4.2f, 93.6f, -4.2f}, {4.2f, 107.4f, 4.2f}, .055f, 1.8f);
    // closing nut: long lead-in cone, a band of round-bottomed grip flutes, relief groove, plain land
    r.steel.append(turned({{3.8f, 102.6f}, {4.7f, 102.6f}, {6.05f, 104.3f}, {6.05f, 110.8f}, {5.6f, 111.2f}, {5.6f, 111.9f}, {6.1f, 112.3f}, {6.1f, 114.4f}, {5.5f, 115.1f}, {4.5f, 115.1f}}, 720, [](float th, float y) { return .30f * smoothstep(104.9f, 105.7f, y) * smoothstep(110.5f, 109.7f, y) * sq(std::max(0.f, std::cos(th * 30))); }));
    // ground spindle, slotted lock nut behind the clamp, draw rod
    r.steel.append(turned({{4.6f, 115.0f}, {4.6f, 117.6f}, {4.25f, 117.95f}, {4.25f, 118.7f}, {4.6f, 119.05f}, {4.6f, 123.6f}, {4.25f, 123.95f}, {4.25f, 124.6f}, {4.6f, 124.9f}, {4.6f, 168.3f}, {4.1f, 168.8f}, {3.3f, 168.8f}, {3.0f, 168.3f}, {2.1f, 168.3f}}, 256));
    r.steel.append(turned({{4.5f, 163.6f}, {5.6f, 163.6f}, {6.1f, 164.1f}, {6.1f, 167.6f}, {5.6f, 168.1f}, {4.5f, 168.1f}}, 480, [](float th, float) { return .8f * smoothstep(.95f, .65f, std::fabs(std::remainder(th - .35f, kPi / 2)) * 6.1f); }));
    r.rail = turned({{2.2f, 168.f}, {2.2f, 420.f}, {0, 420.f}}, 160);
    collar(r.steel, r.screws, move({0, 126.95f, 0}), 6.8f, 4.62f, 1.9f);
    // split clamp, front half: raised barrel over the spindle with a shallow milled pocket, lower shoulders carrying four sunk screws
    r.black = makeSdf([](V3 p) { const float y = p.y - 146, ay = std::fabs(y), az = std::fabs(p.z); float d = cbox({p.x - 4.f, y, p.z}, {3.1f, 13.2f, 8.6f}, {.8f, .7f, 1.1f}, .32f); d = smax(d, smin(p.x - 5.4f, (az - 3.6f - (p.x - 5.4f) * .5f) * .894f, .7f), .32f);
      d = smax(d, -smax(slotRect(y, p.z, 9.2f, 1.9f, 1.5f), 6.55f - p.x, .3f), .25f); d = smax(d, 4.62f - std::hypot(p.x, p.z), .3f); return smax(d, -std::max(std::hypot(ay - 9.5f, az - 6.05f) - 1.62f, 4.2f - p.x), .22f); }, {.4f, 132.2f, -9.2f}, {7.7f, 159.8f, 9.2f}, .13f);
    for (float y : {136.5f, 155.5f}) for (float z : {-6.05f, 6.05f}) r.screws.append(screw(1.42f, 1.05f, {4.2f, y, z}, {1, 0, 0}));
    // rear half, a dark parting gap between the two, two screws sunk in its end
    r.black.append(makeSdf([](V3 p) { const float y = p.y - 146, az = std::fabs(p.z); float d = cbox({p.x + 4.3f, y, p.z}, {4.6f, 14.f, 8.6f}, {.9f, .8f, 1.3f}, .32f); d = smax(d, 4.62f - std::hypot(p.x, p.z), .3f); return smax(d, -std::max(std::hypot(p.x + 6.1f, az - 5.4f) - 1.5f, 12.9f - y), .22f); }, {-9.4f, 131.5f, -9.2f}, {.8f, 160.5f, 9.2f}, .16f));
    for (float z : {-5.4f, 5.4f}) r.screws.append(screw(1.3f, 1.f, {-6.1f, 158.9f, z}, {0, 1, 0}));
    // adapter plate, waisted between its two locking screws
    r.black.append(makeSdf([](V3 p) { const float y = p.y - 146, ay = std::fabs(y), ax = std::fabs(p.x); float d = cbox({p.x, y, p.z + 10.2f}, {10.f, 17.f, 1.7f}, {1.3f, .5f, .55f}, .3f); d = smax(d, smin(ax - 9.0f, (10.6f - ay - (ax - 9.0f) * .6f) * .857f, .8f), .3f); return smax(d, -std::max(std::hypot(ay - 13.5f, p.z + 10.2f) - 1.0f, 9.3f - p.x), .2f); }, {-10.5f, 128.5f, -12.4f}, {10.5f, 163.5f, -8.f}, .14f));
    for (float y : {132.5f, 159.5f}) r.screws.append(screw(.86f, .58f, {9.3f, y, -10.2f}, {1, 0, 0}));
    // linear bearing: ground upper datum, relief groove, set-back flank, clearance around the rail; polymer end caps, then thin wiper plates
    auto section = [](float x, float z, float in) { const float ax = std::fabs(x) + in, u = z + 16.1f; float d = smax(ax - 8.6f, std::fabs(u) + in - 4.3f, .3f); d = smax(d, (ax - 8.6f + u + in - 4.3f + .9f) * .7071f, .28f); d = smax(d, (ax - 8.6f - u + in - 4.3f + 1.7f) * .7071f, .28f);
      return smax(d, smin(5.f - std::fabs(x), .5f - u, .3f), .25f); };
    r.block = makeSdf([=](V3 p) { const float ay = std::fabs(p.y - 146), ax = std::fabs(p.x), u = p.z + 16.1f; float d = section(p.x, p.z, 0); d = smax(d, smin(ax - 8.15f, 1.6f - u, .35f), .28f); d = smax(d, -std::max(std::fabs(u - 1.6f) - .26f, 7.75f - ax), .2f); d = smax(d, ay - 13.4f, .3f); d = smax(d, (d + ay - 13.4f + .3f) * .7071f, .2f);
      return smax(d, -std::max(std::hypot(p.y - 146, u + .9f) - 1.15f, 7.35f - p.x), .22f); }, {-9.f, 132.2f, -20.8f}, {9.f, 159.8f, -11.4f}, .13f);
    r.screws.append(screw(1.0f, .62f, {7.35f, 146.f, -17.f}, {1, 0, 0}));
    r.dark = makeSdf([=](V3 p) { const float y = std::fabs(std::fabs(p.y - 146) - 14.4f) - .9f, s = section(p.x, p.z, .22f); return smax(smax(s, y, .3f), (s + y + .35f) * .7071f, .22f); }, {-9.f, 130.2f, -20.8f}, {9.f, 161.8f, -11.4f}, .14f);
    r.block.append(makeSdf([=](V3 p) { return smax(section(p.x, p.z, .5f), std::fabs(std::fabs(p.y - 146) - 15.66f) - .34f, .2f); }, {-9.f, 129.7f, -20.8f}, {9.f, 162.3f, -11.4f}, .12f));
    for (float x : {-6.3f, 6.3f}) r.screws.append(screw(.85f, .5f, {x, 161.98f, -14.3f}, {0, 1, 0}));
    return r; }(); return R;
}
// ================================================================ fixed; Y = distance from the puncture along the needle line
static const Rig& stage() {
  static const Rig R = [] { Rig r; const float y0 = kFront, y1 = kBarEnd;
    // profile rail: undercut foot, ball races with round bottoms, chamfered crown
    r.rail = bar({{4.2f, -23.2f, .05f}, {4.2f, -22.75f, .12f}, {4.6f, -22.35f, .15f}, {4.6f, -21.3f, .3f}, {3.55f, -20.5f, .5f}, {3.55f, -19.1f, .5f}, {4.6f, -18.3f, .3f}, {4.6f, -16.75f, .22f}, {3.95f, -16.1f, .22f}, {-3.95f, -16.1f, .22f}, {-4.6f, -16.75f, .22f}, {-4.6f, -23.2f, .1f}}, y0 + 3.4f, y1, .1f);
    // base bar: one T-slot between two fine witness lines, closed at the front by an end plate
    r.black = bar({{11.3f, -32.1f, .22f}, {12.f, -31.4f, .22f}, {12.f, -30.8f, .12f}, {11.68f, -30.48f, .12f}, {12.f, -30.16f, .12f}, {12.f, -29.35f, .16f}, {11.5f, -28.85f, .16f}, {8.8f, -28.85f, .3f}, {8.8f, -26.45f, .3f}, {11.5f, -26.45f, .16f}, {12.f, -25.95f, .16f}, {12.f, -25.14f, .12f}, {11.68f, -24.82f, .12f}, {12.f, -24.5f, .12f}, {12.f, -23.9f, .22f}, {11.3f, -23.2f, .22f}, {-11.3f, -23.2f, .22f}, {-12.f, -23.9f, .22f}, {-12.f, -31.4f, .22f}, {-11.3f, -32.1f, .22f}}, y0 + 1.4f, y1, .1f);
    r.black.append(makeSdf([=](V3 p) { return cbox(p - V3(0, y0 + .68f, -27.65f), {12.f, .64f, 4.45f}, {.35f, .35f, 1.f}, .25f); }, {-12.4f, y0 - .4f, -32.5f}, {12.4f, y0 + 1.8f, -22.8f}, .11f));
    // front stop with two sunk screws and a round rubber buffer
    r.black.append(makeSdf([=](V3 p) { const V3 q = p - V3(0, y0 + 1.72f, -18.05f); float d = cbox(q, {7.5f, 1.68f, 5.2f}, {.45f, .45f, 1.3f}, .3f); return smax(d, -std::max(std::hypot(q.y, std::fabs(q.z) - 2.6f) - .98f, 6.75f - q.x), .2f); }, {-8.f, y0 - .4f, -23.7f}, {8.f, y0 + 3.8f, -12.4f}, .10f));
    for (float z : {-20.65f, -15.45f}) r.screws.append(screw(.84f, .6f, {6.75f, y0 + 1.72f, z}, {1, 0, 0}));
    r.dark = turned({{1.5f, y0 + 3.f}, {1.5f, y0 + 3.7f}, {1.2f, y0 + 4.f}, {0, y0 + 4.f}}, 96); r.dark.apply(move({0, 0, -14.1f}));
    return r; }(); return R;
}
static const Rig& stand(const Pose& pose) {  // world axes: post under the rail, and the arm the balloon hangs from
  static const Rig R = [&] { Rig r; const Xf D = pose.stage; const V3 top = D.point({0, kPostAt, -32.f});
    // saddle under the bar, tied to its T-slot by a screwed side plate
    r.black = makeSdf([](V3 p) { return cbox(p - V3(0, kPostAt, -35.3f), {12.f, 10.f, 3.1f}, {1.1f, .7f, 1.6f}, .34f); }, {-12.5f, kPostAt - 10.5f, -38.9f}, {12.5f, kPostAt + 10.5f, -31.7f}, .17f);
    r.black.append(makeSdf([](V3 p) { const V3 q = p - V3(13.2f, kPostAt, -31.6f); float d = cbox(q, {1.12f, 8.4f, 5.7f}, {.55f, 1.2f, .55f}, .3f); d = smax(d, -smax(slotRect(q.y, q.z, 5.9f, 1.5f, 1.2f), .55f - q.x, .3f), .22f); return smax(d, -std::max(std::hypot(std::fabs(q.y) - 5.5f, std::fabs(q.z) - 3.55f) - 1.3f, .1f - q.x), .22f); }, {11.7f, kPostAt - 8.9f, -37.8f}, {14.8f, kPostAt + 8.9f, -25.4f}, .13f));
    for (float y : {-5.5f, 5.5f}) for (float z : {-35.15f, -28.05f}) r.screws.append(screw(1.13f, .8f, {13.3f, kPostAt + y, z}, {1, 0, 0}));
    r.black.apply(D); r.screws.apply(D);
    // post with a pair of turned index grooves and a split collar
    const Xf U = move(top + V3(0, -4.5f, 0)); r.oxide = turned({{7.f, -260.f}, {7.f, -26.9f}, {6.6f, -26.5f}, {6.6f, -25.8f}, {7.f, -25.4f}, {7.f, -22.9f}, {6.6f, -22.5f}, {6.6f, -21.8f}, {7.f, -21.4f}, {7.f, -.6f}, {6.4f, 0}, {0, 0}}, 256); r.oxide.apply(U);
    collar(r.black, r.screws, U * move({0, -11.f, 0}) * Xf{{std::sin(.26f), 0, std::cos(.26f)}, {0, 1, 0}, {-std::cos(.26f), 0, std::sin(.26f)}, {}}, 10.8f, 7.02f, 4.f);
    // overhead: a slim arm from the left and behind carries a pin vise that grips the thread; the coupling and collar stay 32 mm or more to the left, clear of the flying latex
    const V3 h = pose.hang, out = normalize(V3(-1, 0, -.20f)), front = normalize(cross(-out, V3(0, 1, 0))); const Xf B = move(h) * Xf{front, out, {0, -1, 0}, {}};  // local Y runs out along the arm, X faces the camera
    auto put = [&](Mesh& to, Mesh m) { m.apply(B); to.append(m); };
    put(r.oxide, turned({{0, -1.7f}, {1.15f, -1.7f}, {1.4f, -1.45f}, {1.4f, 38.f}, {0, 38.f}}, 128)); put(r.oxide, turned({{0, 37.f}, {3.f, 37.f}, {3.f, 420.f}, {0, 420.f}}, 192));
    put(r.black, makeSdf([](V3 p) { const float y = std::fabs(p.y - kCoupling), q = std::hypot(p.x, p.z); float d = smax(q - 4.6f, y - 5.4f, .32f); d = smax(d, (q - 4.6f + y - 5.4f + .8f) * .7071f, .28f); d = smax(d, p.x - 4.1f, .3f); d = smax(d, smin(q - 3.95f, .4f - y, .3f), .25f); return smax(d, -std::max(std::hypot(y - 2.9f, p.z) - 1.15f, 3.35f - p.x), .22f); }, {-5.f, kCoupling - 5.8f, -5.f}, {5.f, kCoupling + 5.8f, 5.f}, .12f));
    for (float y : {-2.9f, 2.9f}) put(r.screws, screw(1.f, .55f, {3.35f, kCoupling + y, 0}, {1, 0, 0}));
    collar(r.black, r.screws, B * move({0, 48.2f, 0}), 4.9f, 3.02f, 2.3f);
    Mesh pin = turned({{.32f, -8.4f}, {.7f, -8.4f}, {1.2f, -7.1f}, {1.2f, -6.3f}, {1.6f, -6.1f}, {1.6f, -4.1f}, {1.25f, -3.9f}, {1.25f, -2.2f}, {1.85f, -2.f}, {1.85f, 1.9f}, {1.6f, 2.1f}, {0, 2.1f}}, 240, [](float th, float y) { return .09f * smoothstep(-6.f, -5.8f, y) * smoothstep(-4.2f, -4.4f, y) * sq(std::max(0.f, std::cos(th * 12))); }, .14f); pin.apply(move(h)); r.steel.append(pin);
    return r; }(); return R;
}
static void add(Scene& s, float t) {
  const Pose p{driveAxes(needleTip(t)), driveAxes(puncture()), (needleTip(t + .002f) - needleTip(t)) / .002f, hangPoint(), needleRadius(125)};
  // finishes: gloss varies in soft bands along the cut and in wide, faint handling marks. Nothing here moves the surface, so nothing can glitter
  auto worn = [](Mat m, const char* name, V3 cut, float amount, float marks, uint32_t seed) { m.name = name; m.add({.pat = Pat::Fbm, .size = cut, .octaves = 2, .rough = amount, .seed = seed}).add({.pat = Pat::Fbm, .size = V3(15.f), .octaves = 2, .rough = .06f, .seed = seed + 1}).add({.pat = Pat::Scratches, .size = V3(8.f), .lo = .25f, .hi = 1.2f, .rough = marks, .seed = seed + 2}); return m; };
  const V3 lathe{9.f, .55f, 9.f}, milled{.6f, 26.f, .6f};
  Mat anod; anod.color = V3(.017f, .018f, .020f); anod.rough = .37f; anod.spec = .85f; Mat dark = anod; dark.name = "rubber and seals"; dark.color = V3(.010f); dark.rough = .6f; dark.spec = .6f;
  Mat ground = metalMat(V3(.120f, .122f, .127f), .27f); ground.aniso = .25f; Mat burnished = metalMat(V3(.078f, .080f, .085f), .31f); burnished.aniso = .2f; Mat bolt = metalMat(V3(.095f, .096f, .100f), .33f); bolt.name = "black oxide screws";
  const int ms = s.mat(worn(metalMat(V3(.150f, .153f, .160f), .28f), "satin gunmetal", lathe, .07f, .09f, 41)), mr = s.mat(worn(ground, "hardened rail", milled, .06f, .07f, 51)), mk = s.mat(worn(burnished, "burnished bearing steel", milled, .06f, .10f, 61)), mb = s.mat(worn(anod, "black anodised aluminium", milled, .07f, -.09f, 71)),
            mo = s.mat(worn(metalMat(V3(.070f, .072f, .077f), .30f), "black oxide steel", lathe, .06f, .08f, 81)), md = s.mat(dark), mc = s.mat(bolt);
  auto put = [&](const Rig& r, const Xf& x, V3 vel) { const std::pair<const Mesh*, int> L[] = {{&r.steel, ms}, {&r.rail, mr}, {&r.black, mb}, {&r.block, mk}, {&r.dark, md}, {&r.screws, mc}, {&r.oxide, mo}}; for (auto& [m, k] : L) if (!m->tri.empty()) { s.add(*m, k, x); auto& o = s.objs.back().m; o.vel.assign(o.pos.size(), vel); } };
  put(carriage(p), p.drive, p.vel); put(stage(), p.stage, V3(0.f)); put(stand(p), {}, V3(0.f));
}
}  // namespace rig13g
