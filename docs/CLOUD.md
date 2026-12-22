# Cloud option (when HPC3 is busy or you want it done in one sitting)

Prices from your KB's pricing note (RunPod pages read Dec 12-20, 2026; re-check before renting):
RTX 4090 24 GB $0.89/h · L40S 48 GB $1.09/h · A100 80 GB $2.09/h (RunPod on-demand, per-second billing).
Modal Starter gives $30/month of free credit.

| Job | GPU | Time (estimate) | Cost |
|---|---|---|---|
| COLMAP + splatfacto for one hallway capture (~400 frames) | 4090 | 45-75 min incl. setup | ~$1 |
| novel-view hold-out eval + dataset export (2k frames) | 4090 | 15 min | ~$0.25 |
| DAgger policy sweep, 3 rigs x 4 seeds | 4090 | ~6 h | ~$5 |
| PPO fine-tune (RAD-style) 3 rigs x 2 seeds, ~5M steps each | 4090 | ~10 h | ~$9 |
| Difix3D+ repair pass on one scene | 4090 | 1-2 h | ~$2 |
| **Whole M1-M6 plan** | | | **~$15-20, under the $25 flag** |

Nothing here needs more than 24 GB. Times are my estimates from gsplat's speed class, not measured.

## RunPod recipe
1. Pod: any PyTorch 2.7+ CUDA 12.x template, RTX 4090, 50 GB volume.
2. `git clone`/upload this folder, then:
   ```
   apt-get update && apt-get install -y ffmpeg colmap
   pip install gsplat nerfstudio gymnasium plyfile imageio imageio-ffmpeg matplotlib pytest
   python scripts/check_env.py && python -m pytest -q tests
   bash scripts/reconstruct.sh hallway "capture/hallway/*.mov" 0.15 0.6
   ```
3. Download `scenes/hallway/` (the PLY is ~50-300 MB) and stop the pod.
