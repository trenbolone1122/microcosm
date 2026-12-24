#!/usr/bin/env bash
# Remux only. The master and social versions are tracked separately at every step.
set -euo pipefail
method=${1:?social or master}
dest=$(realpath -m "${2:?output directory}")
wav=$(realpath "${3:?final 48 kHz stereo WAV}")
mkdir -p "$dest"
cd "$(dirname "$0")/.."
out=${MC_ROOT:-"$PWD/out"}/films
parts=(pencil-graphite03 pen-piston02 nylon-rail38 popcorn-crack05 powder-rig13g match-rail)
for part in "${parts[@]}";do sha256sum -c "$out/$part-$method.sha256";done
args=()
case "$method" in
  social) stem=Microcosm-1080p60; codec=h264; pix=yuv420p; tag=avc1;;
  master) stem=Microcosm-1080p60-Master-10bit; codec=hevc; pix=yuv420p10le; tag=hvc1; args=(-tag:v hvc1);;
  *) exit 2;;
esac
stage="$out/$stem.signed-off.mp4"
bash check/finish.sh join Microcosm 1920 "$method" "${parts[@]}"
in=$out/Microcosm-$method.mp4
ffmpeg -v error -nostdin -y -xerror -i "$in" -i "$wav" -map 0:v:0 -map 1:a:0 -map_metadata -1 -map_chapters -1 -c:v copy "${args[@]}" -c:a aac -b:a 320k -ar 48000 -ac 2 -t 44.5 -video_track_timescale 60000 -movflags +faststart "$stage"
check=$(ffprobe -v error -show_entries stream=codec_name,codec_tag_string,width,height,pix_fmt,r_frame_rate,avg_frame_rate,start_time,channels,sample_rate,nb_frames,duration,color_space,color_transfer,color_primaries -of default=nw=1 "$stage")
for entry in "codec_name=$codec" "codec_tag_string=$tag" "pix_fmt=$pix" width=1920 height=1080 r_frame_rate=60/1 avg_frame_rate=60/1 nb_frames=2670 codec_name=aac channels=2 sample_rate=48000 color_space=bt709 color_transfer=bt709 color_primaries=bt709; do
  grep -Fqx "$entry" <<<"$check" || { echo "mismatch $entry"; echo "$check"; exit 4; }
done
[[ $(grep -cFx 'start_time=0.000000' <<<"$check") -eq 2 && $(grep -cFx 'duration=44.500000' <<<"$check") -eq 2 ]] || { echo "$check"; exit 5; }
mediahash() { ffmpeg -v error -xerror -i "$1" -map 0:v:0 -c copy -f hash -hash sha256 - ; }
[[ "$(mediahash "$stage")" == "$(mediahash "$in")" ]] || exit 7
ffmpeg -v error -xerror -i "$stage" -map 0:v:0 -map 0:a:0 -f null -
ffprobe -v error -select_streams v -show_packets -show_entries packet=pts -of csv=p=0 "$stage" | LC_ALL=C sort -n | awk '{if ($1!=n*1000)exit 1; ++n}END{if(n!=2670)exit 2}'
ffmpeg -hide_banner -nostats -i "$stage" -vn -af ebur128=peak=true -f null - 2>&1 | tail -13
echo "$check"
cp "$stage" "$dest/$stem.mp4"
cmp "$stage" "$dest/$stem.mp4"
sha256sum "$stage" > "$stage.sha256"
du -h "$dest/$stem.mp4"
