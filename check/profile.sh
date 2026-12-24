#!/usr/bin/env bash
# Run from the project root on the pod. Stills only until shot review.
set -euo pipefail
shot=${1:?shot must be provided}
whichframes=${2:?frame list or range}
quality=${3:-preview}
width=${4:-960}
spp=${5:-16}
dest=${6:-looks/$shot}
shift $(( $#<6 ? $# : 6 ))
height=$((width*9/16))
test $((height*16)) -eq $((width*9)) || exit 2
case "$shot" in
  pen|penintro|penwide|penbridge|pencil|nylon|soap|popcorn|powder|match) ;;
  *) echo "unknown shot"; exit 2;;
esac
exe=${MICRO_BIN:-build/micro}
test -x "$exe" || { echo "Missing executable $exe";exit 3;}
mkdir -p "$dest"
stamp="$(date -u +%Y%m%d-%H%M%S)-$$"
base="$dest/profile-$stamp"
printf 'shot=%s frames=%s size=%sx%s quality=%s spp=%s fps=60\n' "$shot" "$whichframes" "$width" "$height" "$quality" "$spp" | tee "$base.log"
date +%s%N > "$base.start"
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw --format=csv,nounits -lms 350 > "$base.csv" 2>/dev/null &
sample=$!
finish() {
  code=$?
  kill "$sample" 2>/dev/null || :
  wait "$sample" 2>/dev/null || :
  peak=$(awk -F, 'NR>1 && $3+0>m{m=$3+0}END{print m+0}' "$base.csv")
  start=$(<"$base.start")
  end=$(date +%s%N)
  printf 'exit=%s wall_ms=%s peak_vram_MiB=%s\n' "$code" "$(((end-start)/1000000))" "$peak" | tee -a "$base.log"
}
trap finish EXIT
"$exe" --scene "$shot" --frames "$whichframes" --fps 60 --width "$width" --height "$height" --quality "$quality" --spp "$spp" --out "$dest" "$@" 2>&1 | tee -a "$base.log"
