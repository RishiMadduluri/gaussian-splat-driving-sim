#!/bin/bash
# Harder tests for one house policy. usage: bash cloud/house_eval.sh <run dir>
S=scenes/alameda; for d in $S scenes/alameda_reversed; do ln -sfn /vol/scenes/alameda/final.ply $d/scene.ply; done; r=0; P=()
e() { python scripts/eval_policy.py --run "$1" --device cuda "${@:3}" --out "$1/eval_$2" > "$1/eval_$2.txt" 2>&1; }
e $1 a --scene $S --shifts nominal latency100ms steer_bias --episodes 12 --expert & P+=($!)
e $1 b --scene $S --shifts dark bright pitch4 height2cm --episodes 12 & P+=($!)
e $1 c --scene $S --shifts slippery frame_drop combined front_only --episodes 12 & P+=($!)
e $1 rev --scene scenes/alameda_reversed --shifts nominal --episodes 6 --expert & P+=($!)
for p in ${P[@]}; do wait $p || r=1; done; grep -hE "laps|Error" $1/eval_*.txt; exit $r
