#!/bin/bash
# Real-robot check: train camera-only policies in the splat of one drive, then run them on real frames of another.
# usage (inside cloud/modal_run.py): bash cloud/robot_policy.sh <seed> [held-out drive: hold1_ or hold2_]
set -e; H=${2:-hold1_}; D=/vol/runs/pioneer; S=scenes/pioneer; O=/vol/runs/robot_${H}s$1
ln -sfn $D/splat.ply $S/scene.ply
python scripts/tum_scene.py --colmap $D/undistorted/sparse --out $S --holdout $H
python scripts/check_route.py --scene $S
python scripts/train_dagger.py --scene $S --rig $S/rig.json --res 128x96 --iters 6 --episodes 12 --steps 300 --epochs 8 --expert-noise 0.1 --aug camera \
  --eval-episodes 10 --shift-episodes 4 --seed $1 --device cuda --out $O
python scripts/real_frame_policy_test.py --run $O --scene $S --transforms $S/heldout.json --images $D/undistorted/images --out $O/real
cp $S/*.json $S/plan.png $O/
