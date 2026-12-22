#!/bin/bash
# Video -> splat -> aligned scene on a free (preemptible) HPC3 GPU.
#   rsync -av capture/hallway/ <UCInetID>@access-hpc3.rcic.uci.edu:/pub/<UCInetID>/gaussian-splat-driving-sim/capture/hallway/
#   sbatch --export=ALL,NAME=hallway,CAM_H=0.15,HALF_W=0.6 hpc3/reconstruct.sbatch
# A splatfacto run is ~30-60 min on an A30-class GPU (estimate); if preempted it simply reruns.
#SBATCH --job-name=splat-recon
#SBATCH -p free-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=/pub/%u/logs/%x-%j.out
set -euo pipefail
source "$(dirname "$0")/common.sh" 2>/dev/null || source hpc3/common.sh
bash scripts/reconstruct.sh "$NAME" "capture/$NAME/*.mov capture/$NAME/*.mp4" "$CAM_H" "$HALF_W"
