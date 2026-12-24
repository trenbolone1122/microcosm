# Microcosm

Six everyday events, rendered at the scale of the moving parts: graphite breaking away from a pencil, ink rolling off a ballpoint, nylon parting under a blade, popcorn opening in hot oil, a powder balloon rupturing, and a match catching fire.

This repository contains the C++ scene builders, CUDA solvers, OptiX path tracer, material and volume shaders, camera motion, baked popcorn tracks, edit and audio mix code used for a **44.5 second, 1920 x 1080, 60 fps** film. The film is 2,670 frames long. No recorded video is composited into the shots.

## Find a shot

All ranges below are half open. Shot clocks and the film clock both run at 60 frames per second.

| Film time | Frames | Source and edit |
| --- | ---: | --- |
| 0.0 to 8.0 | 480 | [Pencil](takes/graphite02/scenes/pencil.cpp), with [corrected chip visibility](takes/graphite03/scenes/pencil.cpp) on frames 433 to 443 inclusive. |
| 8.0 to 14.0 | 360 | [Spring and latch](takes/piston02/scenes/penintro.cpp), [continuous move to the ball](takes/piston02/scenes/penbridge.cpp), then [ink transfer and lift](takes/flow08/scenes/pen.cpp) from frame 330. |
| 14.0 to 21.0 | 420 | [Blade and nylon](takes/rail38/scenes/nylon.cpp) frames 28:448. One continuous camera path. |
| 21.0 to 30.5 | 570 | [Drop into oil](takes/pan05/scenes/popcorn.cpp) frames 0:120, then [heat, rupture, flight and landing](takes/flake05/scenes/popcorn.cpp) frames 120:570. |
| 30.5 to 38.5 | 480 | [Suspended latex and puncture rig](takes/rig13g/scenes/powder.cpp), [fixture](takes/rig13g/scenes/rig13g.h), [lab](takes/rig13g/scenes/labplate.h) and [CUDA powder solver](takes/rig13g/scenes/powder_sim.cu). |
| 38.5 to 44.5 | 360 | [Striker and ignition](takes/spark01/scenes/match.cpp), [grid-aligned reaction volume](takes/wall02/scenes/match.cpp), [CUDA flame solver](takes/wall02/scenes/match_sim.cu) and [fire shading](renderer/include/fire_shader.h). The cut uses frames 30:390. |

## Render one frame

The production machines ran Linux with GCC 13.3, CUDA 13.2, OptiX 8.1 headers and Blackwell GPUs. The build uses Bash, Python 3, g++, OpenMP, the CUDA toolkit, zlib development headers and a working NVIDIA driver. The profile script uses nvidia-smi. Use FFmpeg and ffprobe with libx264, libx265 and zscale for the edit.

```bash
./film.sh list
./film.sh verify
./film.sh preview popcorn-flake05 240
./film.sh render popcorn-flake05 240
```

The first two commands only stage and check source files. The preview writes a 960 x 540 PPM under `out/preview/`. The render writes a 16-bit developed PPM and a scene-linear EXR under `out/frames/`. A single frame may still need a simulation warm-up.

Set `OPTIX` to the absolute directory containing `include/optix.h`, or let the build fetch the pinned v8.1.0 headers using Git. Set `CUDA` if the toolkit is not under `/usr/local/cuda`. The default CUDA simulation target is `sm_120`; choose `SIM_ARCH` and `ARCH` for a different GPU and toolchain. The OptiX headers, driver and vendor binaries are not redistributed.

## Rebuild the film

```bash
export MC_ROOT="$PWD/out"
./film.sh all
./film.sh edit social
./film.sh edit master
```

Use a large scratch disk: the developed frames alone occupy over 33 GB, before EXRs, caches and encodes. The output directory must support hard links. `all` builds and renders the takes in sequence. You can instead run individual jobs such as `./film.sh render nylon-rail38 28:448`. A missing nylon cache is computed on first use. Only use one writer for each take and cache. The render command resumes complete frames and rejects a changed binary in an existing take directory. For source changes, use a fresh output directory and update the corresponding manifest deliberately.

The edit produces silent H.264 and 10-bit HEVC files under `out/films/`. For a 44.5-second stereo WAV:

```bash
./film.sh mux social /path/to/stereo.wav
./film.sh mux master /path/to/stereo.wav
```

The full audio exports are written to `out/delivery/`. The checks validate frame count, presentation times, colour tags, codec and audio duration and decode the entire file. The pen contains short stationary exposures while its mechanism is at rest. These are accounted for explicitly in [the frame checker](check/motion_qc.cpp).

## Why there are multiple takes

The delivery used more than one build. [The launcher](film.sh) reconstructs the input tree for each build from [the common renderer](renderer/), a take directory, and the matching [overrides](variants/). It verifies the original per-file hashes in [manifests](manifests/) before compiling. The two pen views share their ink implementation. Both parts of the nylon rail used identical scene and shader sources, so one manifest covers them.

The common tracer implements direct-light sampling, multiple importance sampling, nested dielectrics, subsurface scattering and participating media. The nylon build changes light sampling. The popcorn close-up changes how steam contributes to the denoiser guides, leaving the actual path radiance alone. Those changes should not be applied to every shot.

[Assembly](check/assemble.sh) replaces only the affected graphite frames and combines the three pen passes. The match uses the corrected floor alignment from frame 181, blending back to the other integration over 302:315 with a [same-time blend](check/crossfade.cpp), not a blend between consecutive moments. The popcorn close-up is split at frame 290 only for encoding. Several production jobs ran in parallel; the launcher is a portable reconstruction of those jobs, not a cloud deployment script. Matching source hashes do not guarantee identical pixels on another driver or architecture.

## What is simulated

The yarn uses 993 load-bearing filaments, blade contact, progressive notching, failure and recoil. Loose hairs and fibrils follow lighter one-way dynamics. The slow-motion clock and some of the material parameters are chosen for the shot, not measured from a physical specimen.

The kernel uses rigid-body contact, gravity, friction, spin and an evolving shape. The initial impulse was selected for the hop. The starch folds and expansion are art-directed, not a thermodynamic foam simulation. The playback tracks are included with both popcorn takes; each also has the C++ track baker. The powder and flame use separate CUDA solvers. This is a film renderer, not a validated engineering model.

## Sound

The [mix](audio/mix.py) uses 20 selected Foley stems and reads the recorded failure events from the nylon cache. The stem timings, layering, short resonances and final recoil are in the code. The original MP3s and output videos are not included in this source repository.

```bash
python3 audio/generate.py                    # list only; no network call
# Optional: python3 audio/generate.py --generate   # paid requests via fal.ai
python3 audio/mix.py
ffmpeg -i audio/microcosm-preview.wav -af loudnorm=I=-16:TP=-1.6:LRA=10 -ar 48000 -c:a pcm_s24le audio/stereo.wav
./film.sh mux social audio/stereo.wav
```

The mixer needs NumPy, SciPy, FFmpeg, the nylon cache and the named MP3s in `audio/foley/`. The optional generator uses the fal-client Python package with its standard local authentication and the [ElevenLabs sound effects model on fal.ai](https://fal.ai/models/elevenlabs/sound-effects/v3/api). New generations will differ; adjust the transient offsets in the mix for new recordings. Neither rendering nor editing invokes the audio service automatically.
