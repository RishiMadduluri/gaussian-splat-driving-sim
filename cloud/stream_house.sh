#!/bin/bash
# GPU part of the new-style house video. usage: bash cloud/stream_house.sh [every]
set -e; ln -sfn /vol/scenes/alameda/final.ply scenes/alameda/scene.ply; D=/vol/demo/st_house; K=/vol/demo/st_photos; mkdir -p $D $K; ln -sfn $K /tmp/photos
if [ $(ls $K | wc -l) -lt 233 ]; then mkdir -p /tmp/raw; tar xf /vol/data/alameda.tar -C /tmp/raw
  while read n; do p=$(find /tmp/raw -name "$n" | sort | head -1); [ -n "$p" ] || { echo "missing $n"; find /tmp/raw | head; exit 1; }; cp "$p" $K/$n; done < demo/stream_house_photos.txt; fi
python demo/stream_demo.py plan --cfg demo/stream_house.json --dir $D
python demo/stream_demo.py render --cfg demo/stream_house.json --dir $D --every ${1:-1}
if [ -n "$1" ]; then python demo/stream_demo.py compose --cfg demo/stream_house.json --dir $D --out $D/sheet.jpg --sheet $1; fi
