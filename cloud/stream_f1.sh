#!/bin/bash
# GPU part of the circuit video: record seed 0's lap, plan cameras, render. usage: bash cloud/stream_f1.sh <circuit> [every]
set -e; D=/vol/demo/st_$1; mkdir -p $D; C=demo/stream_$1.json
[ -f $D/rec.npz ] || python demo/record_run.py --run /vol/runs/f1_s0 --scene /vol/f1/$1 --out $D/rec.npz
python demo/stream_demo.py plan --cfg $C --dir $D; python demo/stream_demo.py render --cfg $C --dir $D --every ${2:-1}
if [ -n "$2" ]; then python demo/stream_demo.py compose --cfg $C --dir $D --out $D/sheet.jpg --sheet $2; fi
