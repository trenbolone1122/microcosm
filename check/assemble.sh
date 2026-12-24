#!/usr/bin/env bash
# Rebuild the paper edit using only native developed exposures. No time interpolation.
set -euo pipefail
cd "$(dirname "$0")/.."
type=${1:-social}
[[ $type == social || $type == master ]] || exit 2
root=${MC_ROOT:-$PWD/out}
frames=$root/frames
mkdir -p "$root"/{edit,logs,films,bin}
g++ -std=c++20 -O3 check/crossfade.cpp -o "$root/bin/crossfade"
g++ -std=c++20 -O3 check/motion_qc.cpp -o "$root/bin/qc"
link_frame(){
  local shot=$1 index=$2 take=$3 native=$4 src dst
  printf -v src '%s/%s/%s_%05d.ppm' "$frames" "$take" "${take%%-*}" "$native"
  printf -v dst '%s/%s_%05d.ppm' "$dir" "$shot" "$index"
  test -s "$src" || { echo "Missing $src" >&2; exit 6; }
  if [[ -e $dst ]];then [[ "$dst" -ef "$src" ]] || { echo "Stale frame $dst" >&2;exit 7; }
  else ln "$src" "$dst";fi
}
encode(){
  local shot=$1 path=$2 label=$3 start=$4 length=$5
  "$root/bin/qc" "$path" "$shot" "$start" "$((start+length))" 1920 1080 >"$root/logs/$label.csv"
  bash check/finish.sh part "$shot" "$path" "$label" "$start" "$length" 1920 "$type"
}
dir=$root/edit/graphite; mkdir -p "$dir"
for ((f=0;f<480;f++));do
  take=pencil-graphite02
  if ((f>=433 && f<=443));then take=pencil-graphite03;fi
  link_frame pencil "$f" "$take" "$f"
done
encode pencil "$dir" pencil-graphite03 0 480
dir=$root/edit/click-piston02;mkdir -p "$dir"
for ((f=0;f<360;f++));do
  if ((f<120));then link_frame pen "$f" penintro-piston02 "$f"
  elif ((f<210));then link_frame pen "$f" penbridge-piston02 "$((f-120))"
  else link_frame pen "$f" pen-flow08 "$((f+120))";fi
done
encode pen "$dir" pen-piston02 0 360
encode nylon "$frames/nylon-rail38" nylon-rail38 28 420
encode popcorn "$frames/popcorn-pan05" CornDrop 0 120
encode popcorn "$frames/popcorn-flake05" CornRise 120 170
encode popcorn "$frames/popcorn-flake05" CornLand 290 280
bash check/finish.sh kernel popcorn-crack05 "$type" CornDrop 120 CornRise 170 CornLand 280
encode powder "$frames/powder-rig13g" powder-rig13g 0 480
dir=$root/edit/strike;mkdir -p "$dir"
for ((f=30;f<390;f++));do
  if ((f>=302 && f<=314));then
    printf -v name 'match_%05d.ppm' "$f"
    "$root/bin/crossfade" "$frames/match-wall02/$name" "$frames/match-spark01/$name" "$dir/$name" "$((f-301))" 14
  elif ((f>=181 && f<302));then link_frame match "$f" match-wall02 "$f"
  else link_frame match "$f" match-spark01 "$f";fi
done
encode match "$dir" match-rail 30 360
bash check/finish.sh join Microcosm 1920 "$type" pencil-graphite03 pen-piston02 nylon-rail38 popcorn-crack05 powder-rig13g match-rail
