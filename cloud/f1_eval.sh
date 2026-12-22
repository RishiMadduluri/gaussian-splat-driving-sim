#!/bin/bash
# Circuits the policy never saw, 12 fixed starts each. usage: bash cloud/f1_eval.sh <run dir>
# The expert needs no pictures, so its baseline is physics only (seed 0's job does it once).
P=(); r=0; for c in austin spa saopaulo; do python -W ignore scripts/eval_policy.py --run $1 --device cuda --scene /vol/f1/$c --shifts nominal --episodes 12 --out $1/eval_$c > $1/eval_$c.txt 2>&1 & P+=($!); done
case $1 in *_s0) for c in austin spa saopaulo; do python scripts/check_route.py --scene /vol/f1/$c --episodes 12 --need 0 > $1/expert_$c.txt 2>&1 & P+=($!); done;; esac
for p in ${P[@]}; do wait $p || r=1; done; grep -HE "laps|stopped|Error" $1/eval_*.txt $1/expert_*.txt; exit $r
