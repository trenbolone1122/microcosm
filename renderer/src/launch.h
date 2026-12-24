// Parameters shared by host and OptiX device code.
#pragma once
#include <optix.h>
#include "gscene.h"
struct F4 { float x, y, z, w; };
constexpr int kBuckets = 8, kBlock = 16;  // sample i of a pixel goes to bucket (i / kBlock) % kBuckets
enum { ID_TRI = 0, ID_TRI_PASS, ID_BALL, ID_BALL_PASS, ID_ROUND, ID_ROUND_PASS, ID_INST = 8 };
enum { RG_PATH, RG_RESOLVE, RG_MASK, RG_BLEND, RG_CHECK, RG_COUNT };
struct Launch {
  OptixTraversableHandle world; const GScene* scene;
  int base[6];              // first primitive of each per-frame structure
  int width, height, spp, maxSpp, reorder;
  float threshold, exposure, denoise;
  const uint32_t* list;     // RG_PATH: pixels to sample, tile order
  uint32_t* count;          // samples taken per pixel
  F4* bucket;               // kBuckets * pixels: radiance sum, sample count
  F4 *albedo, *normal;      // sums
  F4 *hdr, *gAlbedo, *gNormal, *den, *out;
  float* err; uint8_t* mask;
  F4* check;
};
