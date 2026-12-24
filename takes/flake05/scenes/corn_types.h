// Shot 04 - popcorn. Types shared by corn_hull.h, corn_starch.h, corn_pan.h and popcorn.cpp (owner: soap_artist).
// World: mm, +Y up, metal of the pan at y = 0. Kernel frame: origin at its centre, +Y crown, -Y pale tip, X width, +Z germ face.
#pragma once
#include "scene_api.h"
#include <array>
namespace corn {

struct Surf { V3 p, n; };                       // a point and its outward normal
using SurfFn = std::function<Surf(V3 dir)>;     // dir: unit direction in the kernel frame

// Clocks. Shot A (the drop) runs 4x slow, shot B (the pop) 40x slow. `now` is REAL seconds since the start of that shot,
// `rate` is real seconds per screen second. Physics uses `now`; Mesh::vel must be per SCREEN second (real velocity * rate).
struct Clock { float t = 0, now = 0, rate = 1; bool close = false; };   // close: shot B

struct HullState {
  float heat = 0;    // 0 raw yellow .. 1 hot: darker crown, glossy, small sweat beads
  float swell = 0;   // 0..1 pressure bulge just before the pop
  float crack = 0;   // 0..1 tear lines run over the crown
  float open = 0;    // 0..1 pieces lift, curl and ride out on the starch (same clock as Starch::grow)
};

struct Hit { float now; V3 pos; float speed; };           // kernel strikes the oil: real time, place, mm/s downwards
struct Touch {                                            // where kernel or flake stands in the oil now
  V3 pos; float radius;                                   // mean radius, shrinks to 0 as the body lifts out
  std::array<float, 48> rim{};                            // distance to the body at the oil surface in direction k * 2pi / 48, from +x towards +z; all 0 = unknown
};
struct Stand { float from, to; Touch at; };               // one period of standing in the oil (real s) and its footprint half way
struct PanState {
  Clock c;
  float heat = 0;                  // 0..1 oil: still -> shimmering, small bubbles at the contact line
  std::vector<Hit> hits;           // all hits of this shot, past and future (ignore those with now > c.now)
  std::vector<Stand> stands;       // the same list for every frame of a shot, past and future; from = -1: since before the shot
  std::vector<Touch> touch;        // may be empty while the kernel is in the air
};
}  // namespace corn
