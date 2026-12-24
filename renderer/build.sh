#!/usr/bin/env bash
# Builds build/micro.  Usage: ./build.sh [scene ...]   (default: every scene file found)
#   OPTIX=/path/to/optix-dev   OptiX 8.1 headers (folder holding include/optix.h); fetched from github.com/NVIDIA/optix-dev if absent
#   CUDA=/usr/local/cuda       toolkit      CXX=g++      ARCH=compute_89      DEVICE=ptx  to embed PTX instead of OptiX-IR
#   A scene may bring its own CUDA solver: scenes/NAME_sim.cu is compiled for SIM_ARCH (sm_120) and linked with scene NAME.  NO_SIM=1 leaves them out.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p build; B=build
CUDA=${CUDA:-/usr/local/cuda}; CXX=${CXX:-g++}; ARCH=${ARCH:-compute_89}; DEVICE=${DEVICE:-optix-ir}; JOBS=${JOBS:-$(n=$(nproc); echo $((n > 8 ? 8 : n)))}
if [ -z "${OPTIX:-}" ]; then OPTIX=$B/optix-dev; [ -f "$OPTIX/include/optix.h" ] || git clone -q --depth 1 -b v8.1.0 https://github.com/NVIDIA/optix-dev.git "$OPTIX"; fi
INC="-Iinclude -Isrc -I$B -I$OPTIX/include"; FLAGS="-O3 -march=${MARCH:-native} -fno-math-errno -fopenmp -pthread -Wno-misleading-indentation ${EXTRA:-}"
run() { local out=$1; shift; if ! "$@" >"$out.log" 2>&1; then echo "FAILED: $out (full log: $out.log)"; head -c 1500 "$out.log"; echo; return 1; fi; }

names=("$@"); [ ${#names[@]} -gt 0 ] || names=(pencil pen nylon popcorn powder match)
found=(); for n in "${names[@]}"; do f=scenes/$n.cpp; [ -f "$f" ] || f=$n.cpp; if [ -f "$f" ]; then found+=("$n:$f"); else echo "note: no source for scene '$n', skipped"; fi; done
[ ${#found[@]} -gt 0 ] || { echo "no scenes found"; exit 1; }

pids=()
( run $B/device.code "$CUDA/bin/nvcc" --$DEVICE -arch="$ARCH" -std=c++20 -O3 -use_fast_math $INC src/device.cu -o $B/device.code
  python3 - $B/device.code $B/device_code.cpp <<'PY'
import sys
d=open(sys.argv[1],'rb').read(); n=len(d); d+=b'\0'*8
with open(sys.argv[2],'w') as f:
    f.write('extern "C" { extern const unsigned char kDeviceCode[]; extern const unsigned long long kDeviceCodeSize;\nalignas(16) const unsigned char kDeviceCode[] = {')
    for i in range(0,len(d),64): f.write(','.join(map(str,d[i:i+64]))+',\n')
    f.write('};\nconst unsigned long long kDeviceCodeSize = %d; }\n'%n)
PY
  run $B/device_code.o "$CXX" -O0 -c $B/device_code.cpp -o $B/device_code.o ) & pids+=($!)
wait_slot() { while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n || true; done; }
# scenes: one that fails to compile is reported and left out, the others still build
for e in "${found[@]}"; do n=${e%%:*}; f=${e#*:}; wait_slot; rm -f $B/scene_$n.ok; ( run $B/scene_$n.o "$CXX" -std=c++23 $FLAGS $INC -c "$f" -o $B/scene_$n.o && touch $B/scene_$n.ok ) & done
# solvers: a failure here only means the scene falls back to its CPU version
for e in "${found[@]}"; do n=${e%%:*}; f=${e#*:}; f=${f%.cpp}_sim.cu; rm -f $B/sim_$n.o; [ -f "$f" ] && [ -z "${NO_SIM:-}" ] || continue; wait_slot
  ( run $B/sim_$n.o "$CUDA/bin/nvcc" -ccbin "$CXX" -arch="${SIM_ARCH:-sm_120}" -O3 -std=c++20 --extended-lambda ${SIM_FLAGS:-} $INC -c "$f" -o $B/sim_$n.o || rm -f $B/sim_$n.o ) & done
wait "${pids[0]}"; wait || true
ok=(); for e in "${found[@]}"; do n=${e%%:*}; [ -f $B/scene_$n.ok ] && ok+=("$n") || echo "WARNING: scene $n left out of this build"; done; [ ${#ok[@]} -gt 0 ] || exit 1
sims=(); for n in "${ok[@]}"; do if [ -f $B/sim_$n.o ]; then sims+=($B/sim_$n.o); elif [ -f scenes/${n}_sim.cu ]; then echo "WARNING: scene $n uses its CPU solver"; fi; done
{ for n in "${ok[@]}"; do echo "void build_$n(Scene&, float);"; done; echo "static const SceneEntry kScenes[] = {"; for n in "${ok[@]}"; do echo "  {\"$n\", build_$n},"; done; echo "};"; echo "static const int kNumScenes = ${#ok[@]};"; } > $B/scenes_gen.h
run $B/main.o "$CXX" -std=c++20 $FLAGS $INC -I"$CUDA/include" ${ZLIB_INC:-} -c src/main.cpp -o $B/main.o
run $B/micro "$CXX" -fopenmp -pthread -o $B/micro.new $B/main.o $B/device_code.o $(printf "$B/scene_%s.o " "${ok[@]}") "${sims[@]}" -L"$CUDA/lib64" -L"$CUDA/lib" -lcudart_static ${ZLIB_LIB:--lz} -ldl -lrt
mv $B/micro.new $B/micro; echo "built $B/micro with scenes: ${ok[*]}"
