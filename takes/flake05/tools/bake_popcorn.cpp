// Runs the rigid-body simulation in popcorn.cpp and stores it:  ./bake_popcorn > ../scenes/popcorn_track.h
// Run again whenever corn_hull.h (shape) or corn_starch.h (shape or growth) changes.
#define CORN_BAKE 1
#include "../scenes/popcorn.cpp"
#include <cstdio>
int main() {
  using namespace corn; const float dt = 2.5e-4f; const Story& S = story();
  printf("// Written by micro/tools/bake_popcorn.cpp. Real time, one row every DT seconds: centre of mass (mm), rotation (w x y z).\n#pragma once\nnamespace corn::track {\ninline constexpr float DT = %gf;\n", dt);
  auto put = [&](const char* n, const Track& t, float T) {
    printf("inline constexpr float %s[][7] = {\n", n);
    for (int i = 0; i * dt <= T + 2 * dt; i++) { Pose p = t.at(i * dt); printf("{%.5g,%.5g,%.5g,%.6g,%.6g,%.6g,%.6g},\n", p.com.x + 0.f, p.com.y, p.com.z, p.q.w, p.q.x, p.q.y, p.q.z); }
    printf("};\ninline constexpr float H%s[][5] = {{0,0,0,0,0}", n); for (const Hit& h : t.hits) printf(",{%.6g,%.5g,0,%.5g,%.5g}", h.now, h.pos.x, h.pos.z, h.speed); printf("};\n");
  };
  put("A", S.a, T_CUT * RATE_A); put("B", S.b, (9.55f - T_CUT) * RATE_B); printf("}\n");
}
