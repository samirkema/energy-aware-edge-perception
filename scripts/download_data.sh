#!/usr/bin/env bash
# Télécharge les datasets d'évaluation dans data/ (≈ 5 Go une fois décompressés).
# Reprend automatiquement après une coupure réseau. Usage : bash scripts/download_data.sh [coco] [visdrone] [mot17]
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)/data"
WANT="${*:-coco visdrone mot17}"

size() { stat -f%z "$1" 2>/dev/null || stat -c%s "$1" 2>/dev/null || echo 0; }

fetch() { # url out
  local url=$1 out=$2 want
  want=$(curl -sSIL "$url" | grep -i '^content-length' | tail -1 | tr -dc 0-9)
  echo "[$(date +%T)] $out (${want:-?} octets)"
  for i in $(seq 1 300); do
    [[ -n $want && $(size "$out") -eq $want ]] && return 0
    curl -sSL -C - --speed-limit 1000 --speed-time 60 -o "$out" "$url"
    [[ -z $want ]] && unzip -tq "$out" >/dev/null 2>&1 && return 0
    sleep 3
  done
  echo "ECHEC $out" >&2; return 1
}

if [[ $WANT == *coco* ]]; then
  mkdir -p "$ROOT/coco" && cd "$ROOT/coco"
  fetch http://images.cocodataset.org/zips/val2017.zip val2017.zip &&
  fetch http://images.cocodataset.org/annotations/annotations_trainval2017.zip annotations_trainval2017.zip &&
  unzip -q -o val2017.zip && unzip -q -o annotations_trainval2017.zip && rm val2017.zip annotations_trainval2017.zip &&
  echo "COCO val2017 : $(ls val2017 | wc -l) images"
fi

if [[ $WANT == *visdrone* ]]; then
  mkdir -p "$ROOT/visdrone_vid" && cd "$ROOT/visdrone_vid"
  fetch "https://drive.usercontent.google.com/download?id=1xuG7Z3IhVfGGKMe3Yj6RnrFHqo_d2a1B&export=download&confirm=t" VisDrone2019-VID-val.zip &&
  unzip -q -o VisDrone2019-VID-val.zip && rm VisDrone2019-VID-val.zip &&
  echo "VisDrone2019-VID val : $(find . -name '*.jpg' | wc -l) images"
fi

if [[ $WANT == *mot17* ]]; then
  mkdir -p "$ROOT/mot17" && cd "$ROOT/mot17"
  fetch https://motchallenge.net/data/MOT17.zip MOT17.zip &&
  unzip -q -o MOT17.zip && rm MOT17.zip &&
  find . -maxdepth 3 -type d \( -name '*-DPM' -o -name '*-SDP' \) -exec rm -rf {} + &&  # 3 copies identiques de chaque séquence
  echo "MOT17 : $(find . -name '*.jpg' | wc -l) images"
fi
