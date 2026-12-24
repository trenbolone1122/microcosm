#!/usr/bin/env bash
# Use developed display RGB directly. No resizing, interpolation, added grain, overlays or audio.
# Usage: bash check/finish.sh part scene directory label first count width [social|master]
#        bash check/finish.sh join label width [social|master] pencil pen nylon popcorn powder match
#        bash check/finish.sh kernel label [social|master] shotA countA shotB countB [...]
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=${MC_ROOT:-"$PWD/out"}
OUT="$ROOT/films"; mkdir -p "$OUT"
what=${1:?part or join}; shift
if [[ "$what" == part ]]; then
  scene=$1; directory=$2; label=$3; first=$4; count=$5; w=$6; type=${7:-social}
elif [[ "$what" == join ]]; then
  label=$1; w=$2; type=$3; count=2670; shift 3
  [ $# -eq 6 ] || exit 9
elif [[ "$what" == kernel ]]; then
  label=$1; w=1920; type=$2; count=570; shift 2
  parts=(); lengths=(); total=0
  while (( $# )); do
    [[ "$2" =~ ^[1-9][0-9]*$ ]] || exit 9
    parts+=("$1"); lengths+=("$2"); ((total+=$2)); shift 2
  done
  (( total==570 && lengths[0]==120 )) || exit 9
  set -- "${parts[@]}"
else exit 4; fi
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
h=$((w*9/16))
if [[ "$type" == master ]]; then
  fmt=yuv420p10le; codec=hevc
  enc=(-c:v libx265 -tag:v hvc1 -preset medium -crf 12 -x265-params "pools=5:frame-threads=2:keyint=120:min-keyint=30:aq-mode=3:log-level=error:repeat-headers=1")
elif [[ "$type" == social ]]; then
  fmt=yuv420p; codec=h264
  enc=(-c:v libx264 -threads 6 -preset medium -crf 13 -profile:v high -x264-params "keyint=120:min-keyint=30:aq-mode=3:aq-strength=0.90:deblock=-1,-1")
else exit 5; fi
base=$OUT/$label-$type
dst=$base.tmp.mp4
ff=(ffmpeg -hide_banner -loglevel error -y -xerror)
if [[ "$what" == part ]]; then
  [[ "$directory" == "$ROOT/"* && "$scene" =~ ^(pencil|pen|penintro|popcorn|nylon|match|powder)$ ]] || exit 6
  src="$directory/${scene}_%05d.ppm"
  end=$((first+count))
  for ((f=first;f<end;++f)); do test -s "$(printf "$src" "$f")" || { echo "missing $f";exit 7; };done
  # Packed RGB to planar RGB preserves the original 16-bit channel codes. Only
  # apply the 709 colour matrix and range mapping, not a second view transform.
  filter="format=gbrp16le,zscale=matrixin=gbr:matrix=709:rangein=full:range=limited:chromal=left:filter=spline36:dither=none,format=$fmt,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
  "${ff[@]}" -framerate 60 -start_number "$first" -i "$src" -frames:v "$count" -an -vf "$filter" "${enc[@]}" -pix_fmt "$fmt" -movflags +faststart -video_track_timescale 60000 -color_range tv -colorspace bt709 -color_trc bt709 -color_primaries bt709 "$dst"
else
  : > "$base.ffconcat"
  slot=0
  for part in "$@"; do
    [[ "$part" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 3
    [ -s "$OUT/$part-$type.mp4" ] || exit 7
    ((++slot))
    frames=480; duration=8
    if [[ "$what" = join ]]; then
      case $slot in
        1|5) frames=480;duration=8;;
        2|6) frames=360;duration=6;;
        3) frames=420;duration=7;;
      esac
    fi
    if [ "$slot" = 4 ]; then frames=570;duration=9.5;fi
    if [[ "$what" = kernel ]];then
      frames=${lengths[slot-1]}
      duration=$(LC_ALL=C awk -v n="$frames" 'BEGIN{printf "%.6f",n/60}')
    fi
    grep -qx "nb_frames=$frames" "$OUT/$part-$type.stream" || { echo "Incorrect edit length: $part";exit 9; }
    printf "file '%s-%s.mp4'\nduration %s\n" "$part" "$type" "$duration" >> "$base.ffconcat"
  done
  "${ff[@]}" -f concat -safe 1 -i "$base.ffconcat" -map 0:v:0 -c copy -an -movflags +faststart -video_track_timescale 60000 "$dst"
fi
# Full decode and timestamp check: no damaged frames, no repeats/drops in presentation time.
ffprobe -v error -show_entries stream=index,codec_name,width,height,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames,time_base,duration,color_space,color_transfer,color_primaries -of default=nw=1 "$dst" > "$base.stream"
for key in "codec_name=$codec" "pix_fmt=$fmt" "width=$w" "height=$h" "r_frame_rate=60/1" "avg_frame_rate=60/1" "nb_frames=$count" "time_base=1/60000" "color_space=bt709" "color_transfer=bt709" "color_primaries=bt709"; do
  grep -qx "$key" "$base.stream" || { echo "Wrong $key"; cat "$base.stream"; exit 8; }
done
test "$(grep -c '^index=' "$base.stream")" = 1
ffprobe -v error -select_streams v:0 -show_frames -show_entries frame=best_effort_timestamp -of csv=p=0 "$dst" 2>"$base.decode" |
  awk -v need="$count" -F, '$1~/^[0-9]+$/ { if ($1!=n*1000) { print "bad timestamp",$1; exit 10 } n++ } END { if(n!=need) {print "bad count",n;exit 11} }'
if [ -s "$base.decode" ]; then tail "$base.decode";exit 12;fi
mv "$dst" "$base.mp4"; sha256sum "$base.mp4" > "$base.sha256"
cat "$base.stream"
du -h "$base.mp4"
