# sourced by the sbatch scripts
module load miniconda3/23.5.2
source ~/.mycondainit-23.5.2
conda activate /pub/$USER/envs/splatdrive
export PROJECT=${PROJECT:-/pub/$USER/gaussian-splat-driving-sim}
cd "$PROJECT"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
