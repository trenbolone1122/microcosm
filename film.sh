#!/usr/bin/env bash
# Recreate each production source tree, then compile and run one take at a time.
set -euo pipefail
cd "$(dirname "$0")"
base=$PWD
export MC_ROOT="$(realpath -m "${MC_ROOT:-$base/out}")"
export NYLON_CACHE="${NYLON_CACHE:-$MC_ROOT/simulation/sim38.bin}"
export POWDER_COLOR=teal MICRO_THREADS=${MICRO_THREADS:-5} OMP_NUM_THREADS=${OMP_NUM_THREADS:-5} POWDER_THREADS=${POWDER_THREADS:-5}
mkdir -p "$MC_ROOT"/{stage,frames,films,simulation,logs}
list=(pencil-graphite02 pencil-graphite03 penintro-piston02 penbridge-piston02 pen-flow08 nylon-rail38 popcorn-pan05 popcorn-flake05 powder-rig13g match-spark01 match-wall02)
configure(){
  id=$1; scene=${id%%-*}; take=${id#*-}
  stage=$MC_ROOT/stage/$id
  frames=$MC_ROOT/frames/$id
  flags=(); early=0
  case $id in
    pencil-graphite02) span=0:480; params="80 128 .020 .32"; early=1;;
    pencil-graphite03) span=432:445; params="80 128 .020 .32"; early=1;;
    penintro-piston02) span=0:120; params="80 124 .018 .30"; flags=(--no-reorder);;
    penbridge-piston02) span=0:90; params="80 112 .018 .32"; flags=(--no-reorder);;
    pen-flow08) span=330:480; params="80 112 .018 .32"; early=1;;
    nylon-rail38) span=28:448; params="80 120 .016 .31"; early=1;;
    popcorn-pan05) span=0:120; params="64 100 .018 .30"; flags=(--no-reorder);;
    popcorn-flake05) span=120:570; params="64 100 .018 .30"; flags=(--no-reorder);;
    powder-rig13g) span=0:480; params="96 168 .014 .28"; flags=(--no-reorder);;
    match-spark01) span=0:390; params="96 144 .015 .29"; early=1;;
    match-wall02) span=181:315; params="96 144 .015 .29"; early=1;;
    *) echo "Unknown take: $id" >&2; exit 2;;
  esac
  read -r spp cap noise shutter <<<"$params"
}
prepare(){
  mkdir -p "$stage"
  cp -Rf renderer/. "$stage/"
  cp -Rf "takes/$take/." "$stage/"
  if ((early));then cp variants/early/build.sh "$stage/";fi
  if [[ -d variants/$take/src ]];then cp -R "variants/$take/src/." "$stage/src/";fi
  (cd "$stage"; sha256sum --quiet -c "$base/manifests/$id.sha256")
  echo "$id: recorded source checksums match"
}
compile(){
  prepare
  (cd "$stage"; bash build.sh "$scene"; if [[ "$scene" == powder || "$scene" == match ]];then
    test -s "build/sim_$scene.o" || { echo "CUDA solver was not linked" >&2;exit 3; }
  fi)
}
record(){
  local which=${1:-$span}
  mkdir -p "$frames"
  local sig
  sig="$(sha256sum "$stage/build/micro" |cut -d' ' -f1) $params ${flags[*]}"
  if [[ -e $frames/take.cfg ]];then
    [[ "$(<"$frames/take.cfg")" == "$sig" ]] || { echo "Changed binary: choose another MC_ROOT." >&2;exit 4; }
  else
    printf '%s\n' "$sig" >"$frames/take.cfg"
  fi
  (cd "$stage"; bash "$base/check/profile.sh" "$scene" "$which" final 1920 "$spp" "$frames" --bits 16 --max-spp "$cap" --noise "$noise" --denoise 1 --shutter "$shutter" --skip-existing "${flags[@]}")
}
case ${1:-list} in
  list) for i in "${list[@]}";do configure "$i"; printf '%-24s %-9s %s %s\n' "$id" "$span" "$params" "${flags[*]}";done;;
  verify) for i in "${list[@]}";do configure "$i"; prepare;done;;
  stage) configure "${2:?take}";prepare;;
  build) configure "${2:?take}";compile;;
  preview) configure "${2:?take}";compile
    (cd "$stage"; bash "$base/check/profile.sh" "$scene" "${3:-${span%:*}}" final 960 32 "$MC_ROOT/preview/$id" --bits 8 --max-spp 64 --denoise 1 --shutter "$shutter" --no-exr "${flags[@]}");;
  render) configure "${2:?take}"; if [[ ! -x $stage/build/micro ]];then compile;fi;record "${3:-$span}";;
  all) for i in "${list[@]}";do configure "$i"; if [[ ! -x $stage/build/micro ]];then compile;fi;record;done;;
  edit) bash check/assemble.sh "${2:-social}";;
  mux) bash check/final.sh "${2:-social}" "$MC_ROOT/delivery" "${3:?stereo WAV file}";;
  *) echo 'Commands: list, verify, stage, build, preview, render, all, edit, mux' >&2;exit 1;;
esac
