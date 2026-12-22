#!/bin/bash
# One camera-only policy for circuits. Trains on six, both ways; Spa, COTA and Interlagos stay unseen. usage: bash cloud/f1_policy.sh <seed>
set -e; F=/vol/f1
python scripts/train_dagger.py --scene $F/silverstone --also-scenes $F/monza $F/spielberg $F/catalunya $F/melbourne $F/budapest --both-ways --randomize \
  --rig scenes/alameda/rig.json --res 128x96 --iters 7 --episodes 12 --steps 400 --epochs 6 --expert-noise 0.1 --aug camera --eval-episodes 3 --shift-episodes 1 --seed $1 --device cuda --out /vol/runs/f1_s$1
