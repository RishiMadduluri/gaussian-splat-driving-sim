#!/usr/bin/env bash
# One-time environment on UCI HPC3 (run on an interactive GPU node so CUDA builds see a GPU):
#   srun -p free-gpu --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=2:00:00 --pty bash
#   bash hpc3/setup_env.sh
# UNTESTED on HPC3 (written from RCIC docs as recorded in the KB, Dec 2026). Check `sinfo` for GPU names.
set -euo pipefail
module load miniconda3/23.5.2
source ~/.mycondainit-23.5.2
ENV=/pub/$USER/envs/splatdrive
if [ ! -d "$ENV" ]; then
  conda create -y -p "$ENV" python=3.11
fi
conda activate "$ENV"
conda install -y -c conda-forge ffmpeg colmap   # COLMAP from conda-forge (CUDA build may not be picked; CPU SIFT is fine for <1k frames)
# PyTorch: pick the CUDA build that matches the node driver (nvidia-smi). cu126 is the safe choice on older drivers.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install gsplat nerfstudio numpy gymnasium plyfile imageio imageio-ffmpeg pillow matplotlib pytest
python -c "import torch, gsplat; print(torch.__version__, torch.cuda.is_available(), gsplat.__version__)"
echo "env ready: conda activate $ENV"
