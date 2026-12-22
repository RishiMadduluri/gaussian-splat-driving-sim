#!/bin/bash
#SBATCH -J hero
#SBATCH -p free-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH -t 3:00:00
#SBATCH --requeue
#SBATCH -o /pub/%u/driving-sim/logs/%x.%j.out
# sbatch hero.slurm <run name> [train_splat.py flags]   (photos: data/alameda, fetched by fetch_house.slurm)
set -eo pipefail
R=/pub/$USER/driving-sim; N=$1; shift
export PYTHONNOUSERSITE=1 TORCH_HOME=$TMPDIR XDG_CACHE_HOME=$TMPDIR
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$R/env/bin/python -u $R/repo/scripts/train_splat.py $R/data/alameda $R/runs/$N --images images_2 --views $R/repo/scenes/alameda/views.txt "$@"
