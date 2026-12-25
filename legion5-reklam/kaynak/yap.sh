#!/bin/sh
# Reklami bastan sona uretir. Cikti: legion5-reklam.mp4
# Gerekenler: python 3.13 (bpy 5.3, numpy, scipy, numba, pillow, opencv-python-headless, OpenEXR, opencolorio), node + playwright, ffmpeg
# Yarida kesilirse yeniden calistirin: bitmis kareler atlanir.
set -e
cd "$(dirname "$0")"
U="$(cd .. && pwd)/uretim"
N="${N:-$(nproc)}"                        # ayni anda calisacak surec sayisi
mkdir -p "$U/log"
export LEGION_TEX="$U/doku" LEGION_SCR="$U/ekran" NUMBA_CACHE_DIR="$U/nb"
mkdir -p "$LEGION_TEX" "$LEGION_SCR"

echo "1/5 laptop ekranindaki goruntu"
[ -f "$LEGION_SCR/dogus/0119.jpg" ] || for m in dongu dogus; do
  for i in $(seq 0 $((N - 1))); do node ekran/uret.js $m "$LEGION_SCR/$m" $i $N & done; wait
done

echo "2/5 muzik"
python muzik.py "$U/muzik.wav"

echo "3/5 3D kareler (en uzun adim)"
python hazirlik.py "$U/kurgu"
for s in S01 S02 S03 S04 S05 S06 S07 S08 S09 S10 M1 M2 M3 M4 M5 M6 M7 M8 S13; do
  for i in $(seq 0 $((N - 1))); do echo "$s $i/$N"; done
done | xargs -P "$N" -L 1 sh -c 'python render.py "$0" "'"$U"'/kare/$0" --parca "$1" --iplik 1 > "'"$U"'/log/$0_$(echo $1 | tr / _).log" 2>&1'

echo "4/5 kurgu"
for i in $(seq 0 $((N - 1))); do python kurgu.py "$U/kare" "$U/kurgu" "$U/p$i.mkv" --parca $i/$N & done; wait
for i in $(seq 0 $((N - 1))); do echo "file p$i.mkv"; done > "$U/liste.txt"

echo "5/5 son kodlama"
ffmpeg -hide_banner -loglevel error -y -f concat -safe 0 -i "$U/liste.txt" -i "$U/muzik.wav" \
  -c:v libx264 -preset slow -crf 17 -x264-params aq-mode=3 -profile:v high -pix_fmt yuv420p -color_primaries bt709 -color_trc bt709 -colorspace bt709 \
  -c:a aac -b:a 320k -movflags +faststart ../legion5-reklam.mp4
echo "bitti: legion5-reklam.mp4"
