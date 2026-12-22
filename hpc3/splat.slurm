#!/bin/bash
#SBATCH -J splat
#SBATCH -p free-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH -t 2:00:00
#SBATCH --requeue
#SBATCH -o /pub/%u/driving-sim/logs/%x.%j.out
# sbatch splat.slurm <scene under data/> <run name> [train_splat.py flags]
set -eo pipefail
R=/pub/$USER/driving-sim; S=$1; N=$2; shift 2
export PYTHONNOUSERSITE=1 TORCH_HOME=$TMPDIR XDG_CACHE_HOME=$TMPDIR
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$R/env/bin/python -u $R/repo/scripts/train_splat.py $R/data/$S $R/runs/$N "$@"
