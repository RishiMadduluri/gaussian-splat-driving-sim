# Running on UCI HPC3

Untested on the cluster itself; written from the RCIC facts recorded in your KB
(skill-hpc3-slurm-apptainer, Dec 2026). Free partitions are preemptible with a 3-day cap.

1. `ssh <UCInetID>@hpc3.rcic.uci.edu` (VPN off campus), then `sinfo -p free-gpu,free-gpu32 -o "%N %G"` to see GPU types.
2. Copy the project: `rsync -av gaussian-splat-driving-sim/ <UCInetID>@access-hpc3.rcic.uci.edu:/pub/<UCInetID>/gaussian-splat-driving-sim/`
3. Environment (once, on an interactive GPU node): `bash hpc3/setup_env.sh`
4. Smoke test: `srun -p free-gpu --gres=gpu:1 --pty bash -c "source hpc3/common.sh && python scripts/check_env.py && python -m pytest -q tests"`
5. Reconstruct a capture: `sbatch --export=ALL,NAME=hallway,CAM_H=0.15,HALF_W=0.6 hpc3/reconstruct.sbatch`
6. Policy sweep: `sbatch --array=0-11 --export=ALL,SCENE=scenes/hallway hpc3/train_policy.sbatch`

Container option (no conda): `apptainer pull nerfstudio.sif docker://ghcr.io/nerfstudio-project/nerfstudio:latest`
then `apptainer exec --nv --bind /pub/$USER nerfstudio.sif bash scripts/reconstruct.sh ...`
(the image tag and contents were not checked here; run `ns-train --help` inside it first).
Keep envs, data and runs in /pub (home is 50 GB).
