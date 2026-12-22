# CLAUDE.md - gaussian-splat-driving-sim (splatdrive)

## What this project is
A closed-loop driving simulator built from Gaussian splats of real places, captured
with a phone, used to train **camera-only** driving policies (Tesla-style, no LiDAR) for a
small car, then deploy on a real cheap-camera car. Owner: Rishi (UCI CS + math).
Spec and milestones: docs/PLAN.md. Paste-ready milestone prompts: docs/MILESTONE_PROMPTS.md.
Background and sources: docs/RESEARCH.md.

## Layout
- `splatdrive/` the library: `gaussians.py` (scene + PLY I/O), `render.py` (gsplat CUDA backend;
  `torch` vectorised CPU/MPS backend; `torch_loop` reference), `rig.py` (multi-camera rig),
  `vehicle.py` (kinematic bicycle + servo lag), `mj_vehicle.py` (MuJoCo car: Ackermann servos, RWD with open diff, tyre friction; the default dynamics), `mj_scene.py` (splat -> MuJoCo heightfield obstacles), `track.py` (route), `scene.py` (scene dir +
  novelty score), `env.py` (gymnasium env + privileged pure-pursuit expert), `policy.py`
  (camera-only CNN), `sensors.py` (simulated 2D LiDAR), `scene_synth.py` (procedural test scene).
- `scripts/` CLI tools (all take `--help`). `tests/` pytest. `hpc3/` Slurm + env. `cloud/` Modal jobs. `docs/` all guides (`CLOUD.md` costs + recipe, `HPC3.md`).
- `scenes/<name>/` = scene.ply + scene.json + track.json (+ capture_cams.npy). `runs/` outputs.

## Conventions (do not break)
- World: metres, z up, ground at `scene.ground_z` (0 after alignment). Splat PLYs stay in their
  reconstruction frame; `scene.json["T_world_from_ply"]` (4x4 similarity) maps them into the world.
- Body frame: x forward, y left, z up, origin on the ground under the rear axle. Camera frames:
  OpenCV (x right, y down, z forward). `viewmat` = world->camera 4x4. Yaw left-positive.
- Track lateral offset > 0 = left of travel. Actions: `[steer -1..1 (left +), speed_frac 0..1]`.
- A camera-only policy may read only `obs["images"]` and `obs["speed"]`. Everything in `info`
  is privileged (expert, labels, logging). Never leak it into the policy input.
- Rig JSON is the single source of truth for camera placement in sim AND on the real car.
- Physics belongs to MuJoCo (Rishi's preference); the splat only renders. Keep the kinematic model as a fast fallback.
- Keep the `torch` backend working (the Mac has no CUDA). New render features need a torch path
  or must degrade gracefully.

## Commands
```
python scripts/check_env.py                       # what this machine can do + render speed
python -m pytest -q tests                         # must pass before any commit
python scripts/make_synthetic_scene.py --out scenes/synth_loop
python scripts/render_views.py --scene scenes/synth_loop --offsets -0.3 0 0.3 --out out/views
python scripts/train_dagger.py --scene scenes/synth_loop --out runs/dagger
bash scripts/reconstruct.sh <name> "capture/<name>/*.mov" <cam_height_m> <half_width_m>
python scripts/novel_view_eval.py --scene scenes/<name> --transforms ... --only-tags left2 right2
python scripts/export_dataset.py --scene scenes/<name> --frames 2000 --out data/<name>_perception
```

## Rules for changes
- Every new script gets a `--help` docstring with an example command and, when it computes
  geometry, a test in `tests/` built on the synthetic scene (it is ground truth).
- Report results with episode counts and spread (mean ± CI over seeds); never a single run.
- Evaluate policies from fixed perturbed starts (see `run_eval` in train_dagger.py) so runs compare.
- External tool flags (nerfstudio, COLMAP, gsplat trainer, Brush) drift between versions: check
  `--help` of the installed version before editing reconstruct.sh.
- Cloud spending over ~$25 needs Rishi's OK first. HPC3 free partitions are preemptible:
  checkpoint every round and make jobs restartable.
- Every new policy gets the memorisation test (`eval_policy.py` on a road variant / second route)
  and the harder shifts; report Wilson intervals, not just lap counts.
- Track half-width may vary along the route: use `track.hw_at(j)` / `half_width_at(s)`, never a constant.
