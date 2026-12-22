#!/bin/bash
# Circuits the policy never saw, 12 fixed starts each. usage: bash cloud/f1_eval.sh <run dir>
P=(); r=0; for c in austin spa saopaulo; do python scripts/eval_policy.py --run $1 --device cuda --scene /vol/f1/$c --shifts nominal combined --episodes 12 --expert --out $1/eval_$c > $1/eval_$c.txt 2>&1 & P+=($!); done
for p in ${P[@]}; do wait $p || r=1; done; grep -hE "laps|Error" $1/eval_*.txt; exit $r
