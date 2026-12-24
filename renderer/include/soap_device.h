// Shot 04 soap film: per-hit thickness, shared by host, CPU checker and OptiX device code.
// tex = REST position on the undisturbed bubble (mm) after full back-advection, i.e. a flow map: swirls live in
//       tex, the features below live in the material and get stretched and folded by it.
// col = the same but only recently advected, scaled by (1 + detail): carries grain and speckles that must stay
//       round, |col| / 20 - 1 is the detail amount 0..1.
// w   = thickness multiplier (drainage, aureole compression in front of the tear, black spot).
#pragma once
#include "micro_math.h"

MHD float soapGauss(float x) { return expf(-x * x); }

MHD float soapFilmNm(V3 tex, V3 col, float w, float base) {
  V3 p = tex;
  // Gravity-drained profile: thin at the crown, thick below, axis slightly tilted so bands cross the frame.
  float s = dot(p, V3(0.275f, 0.936f, -0.22f)) * (1.f / 20.f);
  V3 q = p * 0.13f + V3(3.1f, 7.7f, 1.3f);
  float broad = noise(q, 5u);
  float mid = noise(p * 0.30f + V3(broad * 1.6f, 2.f, 0.f), 11u);
  float h = base - 105.f * s + 46.f * broad + 26.f * mid;

  // Marginal-regeneration sheets: plateaus of slightly different thickness, soft step, thin seam between them.
  float n1 = noise(p * 0.36f + V3(9.2f, 1.1f, 4.4f), 21u) + 0.22f * noise(p * 0.95f, 22u);
  float gate = smoothstep(-0.20f, 0.25f, noise(p * 0.25f + 4.f, 42u));
  h += 18.f * (smoothstep(-0.09f, 0.09f, n1) - 0.5f);
  h -= 24.f * soapGauss((n1 - 0.01f) / 0.024f) * (0.25f + 0.75f * gate);
  // Tension bands: long folded filaments on level sets of other smooth fields.
  float n2 = noise(p * 0.50f + V3(2.2f, 5.1f, 8.8f), 31u) + 0.18f * noise(p * 1.3f, 32u);
  h -= 28.f * soapGauss((n2 - 0.12f) / 0.022f) * gate;
  h -= 15.f * soapGauss((n2 + 0.10f) / 0.030f);
  float n3 = noise(p * 0.75f + V3(6.6f, 0.4f, 2.9f), 41u);
  h += 18.f * soapGauss((n3 + 0.08f) / 0.035f) * (1.f - gate);
  // Trace eddies: weak mid-scale variation, folded by the flow into small broken curls.
  h += 9.f * noise(p * 1.55f + 7.f, 45u) + 5.f * noise(p * 3.3f + 3.f, 46u);

  // "Eyes": sparse thin pockets, pale gold core inside a magenta halo.
  Cell c = voronoi(p * 0.30f + V3(1.7f, 0.3f, 5.5f), 0.9f, 51u);
  float pick = u01(hashu(c.id + 7u));
  if (pick > 0.50f) {
    float r = c.f1 / (0.10f + 0.10f * u01(hashu(c.id + 9u)));
    h -= 58.f * expf(-r * r * r);
  }

  // Micro detail stays nearly undeformed: soft grain, and surfactant specks gathered along the bands.
  float cl = length(col), amt = clampf(cl * (1.f / 20.f) - 1.f);
  if (amt > 0.01f) {
    V3 m = col * (20.f / cl);
    h += amt * 1.4f * noise(m * 2.6f, 61u);
    Cell d = voronoi(m * 7.f, 0.95f, 71u);
    float dens = smoothstep(0.05f, 0.42f, noise(p * 0.55f + 13.f, 72u));
    if (u01(hashu(d.id + 3u)) < 0.60f * dens) {
      float k = u01(hashu(d.id + 5u)), r = d.f1 / (0.07f + 0.17f * k * k);
      h -= amt * 5.f * expf(-r * r);
    }
  }
  h *= w;
  return h > 0.f ? h : 0.f;
}

// Reference colour model (Belcour & Barla 2017 sensitivity fit). R -> 0 as h -> 0 (Newton black film).
MHD V3 soapReflectance(float hNm, float cosI, float n = 1.33f) {
  cosI = clampf(fabsf(cosI), 1e-3f, 1.f);
  float cosT = sqrtf(1.f - (1.f - cosI * cosI) / (n * n));
  float rs = (cosI - n * cosT) / (cosI + n * cosT), rp = (n * cosI - cosT) / (n * cosI + cosT);
  float opd = 2.f * n * hNm * cosT;
  float ph = kTau * opd * 1e-9f;
  auto S = [&](float m) {  // normalised spectral visibility of cos(m*phase), XYZ
    float q = ph * m;
    float X = 5.4856e-13f * sqrtf(kTau * 4.3278e9f) * cosf(1.6810e6f * q) * expf(-4.3278e9f * q * q) +
              9.7470e-14f * sqrtf(kTau * 4.5282e9f) * cosf(2.2399e6f * q) * expf(-4.5282e9f * q * q);
    float Y = 4.4201e-13f * sqrtf(kTau * 9.3046e9f) * cosf(1.7953e6f * q) * expf(-9.3046e9f * q * q);
    float Z = 5.2481e-13f * sqrtf(kTau * 6.6121e9f) * cosf(2.2084e6f * q) * expf(-6.6121e9f * q * q);
    return V3(X, Y, Z);
  };
  const V3 S0 = V3(5.4856e-13f * sqrtf(kTau * 4.3278e9f) + 9.7470e-14f * sqrtf(kTau * 4.5282e9f),
                   4.4201e-13f * sqrtf(kTau * 9.3046e9f), 5.2481e-13f * sqrtf(kTau * 6.6121e9f));
  V3 xyz(0.f);
  for (int pol = 0; pol < 2; pol++) {
    float R = sq(pol ? rp : rs);
    // Airy: |r|^2 = 2R(1-cos d)/(1+R^2-2R cos d) = 2R/(1+R) * [1 - (1-R) * sum R^(m-1) cos(m d)] ... Fourier form
    float a0 = 2.f * R / (1.f + R), k = 1.f - R;
    V3 v = V3(1.f), acc = V3(1.f);
    float pw = k;
    for (int m = 1; m <= 3; m++) { v = S(float(m)) / S0; acc = acc - v * pw; pw *= R; }
    xyz += acc * (0.5f * a0);
  }
  xyz = xyz * V3(0.95047f, 1.f, 1.08883f);  // neutral film -> D65 white
  V3 c(3.2406f * xyz.x - 1.5372f * xyz.y - 0.4986f * xyz.z, -0.9689f * xyz.x + 1.8758f * xyz.y + 0.0415f * xyz.z,
       0.0557f * xyz.x - 0.2040f * xyz.y + 1.0570f * xyz.z);
  return maxv(c, V3(0.f));
}
