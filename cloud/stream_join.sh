#!/bin/bash
# Join the frames into the finished videos (CPU). usage: bash cloud/stream_join.sh house|circuits
set -e; V=/vol/demo; c() { python demo/stream_demo.py compose --cfg demo/stream_$1.json --dir $V/st_$1 --out /tmp/$1.mp4 --jobs $2; }
E="-c:v libx264 -crf 19 -preset slow -pix_fmt yuv420p -r 30 -movflags +faststart"
if [ "$1" = house ]; then c house 15; cp /tmp/house.mp4 $V/st_house/main.mp4
else
  c austin 9 & a=$!; c spa 3 & b=$!; c saopaulo 3 & d=$!; wait $a; wait $b; wait $d
  # COTA up to the end of its driving shot, then Spa and Interlagos, then COTA's overview and result card
  T=$(python -c "import json;F=json.load(open('$V/st_austin/shots.json'))['frames'];print(1.9+sum(f['shot']!='outro' for f in F)/30)")
  ffmpeg -y -loglevel error -i /tmp/austin.mp4 -i /tmp/spa.mp4 -i /tmp/saopaulo.mp4 -filter_complex "[0:v]split[x][y];[x]trim=0:$T,setpts=PTS-STARTPTS[a];[y]trim=$T,setpts=PTS-STARTPTS[d];[a][1:v][2:v][d]concat=n=4:v=1[v]" -map "[v]" $E $V/st_austin/main.mp4
fi; echo JOIN_OK
