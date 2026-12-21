#!/bin/bash
# Camera-only (and LiDAR-baseline) policy sweeps in the splat. Job array = seeds x rigs.
#   sbatch --array=0-11 --export=ALL,SCENE=scenes/hallway hpc3/train_policy.sbatch
# index -> rig in {front, 3cam, 4cam} (x4 seeds). Each task checkpoints policy.pt every DAgger round;
# a requeued task restarts its run (runs are short: ~20-40 min on a GPU with gsplat).
#SBATCH --job-name=splatdrive-policy
#SBATCH -p free-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=/pub/%u/logs/%x-%A_%a.out
set -euo pipefail
source hpc3/common.sh
RIGS=(front 3cam 4cam)
IDX=${SLURM_ARRAY_TASK_ID:-0}
RIG=${RIGS[$((IDX % 3))]}
SEED=$((IDX / 3))
SCENE=${SCENE:-scenes/synth_loop}
OUT=runs/$(basename "$SCENE")/${RIG}_seed${SEED}
python scripts/train_dagger.py --scene "$SCENE" --rig "$RIG" --res 128x96 --iters 6 --episodes 8 --steps 300 \
    --epochs 10 --eval-episodes 12 --shift-episodes 6 --seed "$SEED" --device cuda --out "$OUT"
