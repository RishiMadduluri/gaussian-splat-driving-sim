# Synthetic scene: first results and full tool list

This was the first version of the project: a procedural splat scene, used to check every part against known geometry.
The real-house and real-robot results are in the [main README](../README.md).

![synthetic demo](../results/demo/demo_preview.gif)

Video: [results/demo/demo.mp4](../results/demo/demo.mp4), styled like streaming-reconstruction
project videos (one full-frame 3D view on charcoal, a top-down map and the live camera as insets).
In order: a follow camera rides behind the capture camera while the scene appears as a point cloud,
as that camera first sees it (a visualisation; the simulator always has the whole scene); the points
grow into Gaussian splats as the view pulls back; the camera drops in behind the car; then the
camera-only policy drives a closed-loop lap with MuJoCo physics (teal = driven path, the front-camera
inset is exactly what is rendered for the policy). The scene is the procedural splat stand-in
(high-quality version). The policy was trained on the plain version of this scene and drives the
high-quality one zero-shot: 3/3 laps, 6.1 cm mean offset. The older dashboard-style video (chase
view, depth, bird's-eye map, all three cameras, live stats) comes from `scripts/make_demo_dashboard.py`.
`scripts/make_demo_video.py` takes any scene folder with `capture_cams.npy`, so it can render the
house scene the same way; `--frames-dir` lets an interrupted render resume.

The splat files are standard 3DGS PLYs: drop `scenes/synth_loop_hq/scene.ply` into any web splat
viewer (for example SuperSplat) to fly around the 3D scene.

**Verdict: yes, it's possible, and the core of it now runs.** A phone video → Gaussian
splat → closed-loop simulator where a car with 3 cheap cameras learns to drive from pixels
alone, with MuJoCo doing the car physics and collisions. It is photoreal *near where you
filmed*. The one hard limit is views the phone never saw: when the car drifts far off the
recorded path, a pure splat breaks down (Waymo says the same about splats in its Feb 2026
World Model post). The plan handles that with capture design, a measured "trusted
corridor", and diffusion repair (Difix3D+ / GAE) as a later milestone.

Everything except the splat training (needs CUDA: your 2070 Super, HPC3 or a ~$1 cloud run)
was built and tested here on a 4-core CPU with no GPU.

## What was built and tested (Dec 21, 2026)
| Piece | Status |
|---|---|
| `splatdrive/render.py` splat rasteriser: gsplat on CUDA, pure-PyTorch on CPU/Mac (vectorised + reference) | tested: both torch paths agree to 2e-4 |
| `splatdrive/mj_vehicle.py` **MuJoCo car**: Ackermann steering servos with lag, rear-wheel drive through an open differential, speed loop on wheel rpm, tyre friction | tested: tracks speed, slight understeer vs bicycle model, spins out on a slippery floor (μ 0.2) |
| `splatdrive/mj_scene.py` splat → **MuJoCo heightfield** so walls/cones/trees are solid | tested: driving at a wall is a detected crash |
| `splatdrive/rig.py` multi-camera rig (front / 3cam / 4cam presets or your own JSON) | tested: projection geometry |
| `splatdrive/env.py` gymnasium env + privileged pure-pursuit expert | expert laps 6/6 |
| `splatdrive/policy.py` + `scripts/train_dagger.py` camera-only CNN trained with DART + DAgger, evaluated under shifts | results below |
| `splatdrive/sensors.py` simulated 2D LiDAR from the same splat (camera vs LiDAR in one world) | tested: wall at 2 m reads 2 m |
| `scripts/align_scene.py` reconstructed splat → gravity, ground, metric scale, route | tested on a fake COLMAP capture in a random frame: **1.6% scale error, 0.01° tilt, 2.5 mm ground error** |
| `scripts/extract_frames.py` sharpest-frame video → images | tested |
| `scripts/reconstruct.sh` ffmpeg → COLMAP → splatfacto (gsplat) → export → align → renders | written, **not run here** (no CUDA/COLMAP in this container) |
| `scripts/novel_view_eval.py` render quality vs distance from the recorded path (held-out passes) | synthetic demo runs |
| `scripts/export_dataset.py` cameras + splat depth + LiDAR + top-down occupancy for BEV nets | tested |
| `scripts/render_views.py`, `scripts/topdown.py`, `scripts/check_env.py` | tested |
| `scripts/eval_policy.py` + `splatdrive/evaluate.py` memorisation test, harder shifts (latency, servo trim, deadband, dropped frames, dead side cameras, combined), Wilson intervals, p95/max offset, lap time | results below |
| Corridor width that varies along the route (`Track`, `--varying-width` scene, `align_scene.py --width-from-passes / --width-csv`) | tested: recovers a 0.23-0.75 m varying width from side passes |
| `scripts/real_frame_policy_test.py` policy steering on REAL held-out frames vs splat renders at the same poses (+ `make_fake_heldout.py`) | checked on fake phone frames |
| `scripts/make_demo_video.py` streaming-reconstruction-style demo (point cloud streaming in behind the capture camera, points-to-splats morph, fly-in, follow-cam lap with map and live-camera insets, results card); `--preview` renders stills in a minute | rendered: `results/demo/` |
| `scripts/make_demo_dashboard.py` dashboard-style demo (chase view with frustums, depth inset, BEV, all cameras, policy input, live stats) | runs |
| `make_synthetic_scene.py --hq` same layout, better looks: sun shading, contact shadows, sky dome with clouds, crisp paint, ground to the horizon | policy drives it zero-shot, 3/3 |
| `tests/` 14 pytest checks | all pass |

### First results (synthetic splat scene, MuJoCo car, 3 cameras at 96×72, CPU)
DAgger: 1 expert round with steering noise + 3 learner rounds, 3,200 labelled frames, 35 min
total on 4 CPU cores. Evaluation: full laps of the 20.9 m loop (1 m wide road) from perturbed
starts (±0.15 m, ±8°). "Self-estimate error" is how far the policy's own guess of its position
on the road (an auxiliary head, pixels only) is from the truth.

| Condition (never seen in training except nominal) | Laps | Mean distance from centre line | Self-estimate error |
|---|---|---|---|
| Privileged expert (reads true pose) | 6/6 | 5.3 cm | - |
| **Camera-only policy** | **6/6** | **5.3 cm** | 0.5 cm |
| Light dimmed to 60% | 3/3 | 7.8 cm | 2.5 cm |
| Light brightened to 140% | 3/3 | 5.9 cm | 1.9 cm |
| Camera mount tilted 4° down | 3/3 | 6.0 cm | 6.0 cm |
| Cameras 2 cm higher | 3/3 | 5.6 cm | 3.9 cm |
| Slippery floor, friction 0.35 (MuJoCo) | 3/3 | 6.6 cm (expert 6.0) | 0.5 cm |

What it says: from pixels alone the policy matches the expert's line, and none of these shifts
made it leave the road. The shifts are still too gentle to break it, but they show where the
damage goes first: a 4° camera tilt makes the policy's own position estimate 12× worse (0.5 →
6 cm) even while the closed loop holds. That points at camera-mount calibration as the first
thing to get right on the real car. The real test is M2-M3 on your own capture,
where off-path views get genuinely worse.

### Does it just memorise the loop? (same landmarks, new road shape)
Same buildings, trees and cones as the training scene; only the road paint changes
(`scenes/synth_variant1` = oval, `synth_variant3` = mirrored loop). 4 starts each.

| Scene | Expert | Camera-only policy | Policy's own position estimate error |
|---|---|---|---|
| training loop | 6/6, 5.3 cm | 6/6, 5.3 cm | 0.5 cm |
| new oval road | 4/4, 3.0 cm | 4/4, 4.0 cm | 1.5 cm |
| mirrored road | 4/4, 5.1 cm | 4/4, 6.2 cm | 1.7 cm |

It follows the new roads, so it steers by the road, not by remembering landmarks (in this
synthetic world; the real test is a second route through your filmed place).

### Harder real-car shifts (training loop, 3 starts each, 95% Wilson interval 0.44-1.00 for 3/3)
| Shift | Laps | Mean / max offset | Own estimate error |
|---|---|---|---|
| 100 ms camera latency | 3/3 | 4.3 / 18.7 cm | 0.9 cm |
| servo trim +0.05 | 3/3 | 4.4 / 18.7 cm | 0.5 cm |
| latency + trim + 60% light + 20% dropped frames | 3/3 | 5.7 / 18.5 cm | 1.8 cm |
| **side cameras dead (front only)** | **2/3** | **13.6 / 46.2 cm** | **17.2 cm** |

The one shift that hurt is losing the side cameras: the policy leans on them to know
where it is, so a single unplugged camera on the real car is the failure to design for
(train with random camera dropout, or keep a front-only fallback policy). Small counts:
3/3 only bounds the lap rate above 44%; run more starts on a GPU before claiming more.

### Real-vs-rendered steering check (geometry only, so far)
On fake held-out "phone" frames rendered from the ground-truth scene with a wider lens
and hand-held tilt, the policy's steering on the warped "real" frames matches its steering
on splat renders (correlation 0.999, mean difference 0.04) and its position estimate is off
by 0.9 cm. That only proves the pose and warp code; your two held-out passes give the real number.

Videos and plots in `results/`: `dagger_mujoco/` (policy_nominal.mp4, policy_dark_0.6.mp4,
trajectories.png, metrics.json, policy.pt), `eval_memorisation/`, `eval_shifts/`,
`real_frame_check_synthetic/`, `demo/`, `views/` (3-camera renders at 0 and +0.3 m off the
path), `topdown/` (the scene map with route and capture path), `novel_view_demo/`.

## Quickstart
```bash
cd camera-driving-sim
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # Mac/CPU; on the 2070 Super add: pip install gsplat nerfstudio
python scripts/check_env.py                        # what your machine can do + render speed
python -m pytest -q tests                          # 14 checks
python scripts/make_synthetic_scene.py --out scenes/synth_loop
python scripts/render_views.py --scene scenes/synth_loop --offsets -0.3 0 0.3 --out out/views
python scripts/train_dagger.py --scene scenes/synth_loop --out runs/dagger     # ~35 min on 4 CPU cores
python scripts/eval_policy.py --run runs/dagger --scene scenes/synth_variant1 scenes/synth_variant3 --expert
python scripts/make_demo_video.py --run runs/dagger --scene scenes/synth_loop_hq --out results/demo/demo.mp4
```

## Your own scene (weekend 1)
1. Film a hallway loop at car-camera height in 3-5 parallel passes: `docs/CAPTURE_GUIDE.md`.
2. On the 2070 Super (or `hpc3/reconstruct.sbatch`, or a 4090 for ~$1):
   `bash scripts/reconstruct.sh hallway "capture/hallway/*.mov" 0.15 0.6`
3. Check it: `python scripts/topdown.py --scene scenes/hallway --out out/hallway.png`
4. Drive in it: `python scripts/train_dagger.py --scene scenes/hallway --device cuda --out runs/hallway`

## How it fits together
```
phone video ──ffmpeg──► sharp frames ──COLMAP──► poses ──splatfacto/gsplat──► splat.ply
                                                                                │ align_scene.py
                                                 gravity, ground, scale, route ◄┘
 scenes/<name>/ ─► MuJoCo world: car (wheels, servo, friction) + splat heightfield (walls)
                 └► camera rig renders (gsplat or torch) ─► camera-only policy ─► steer, speed ─┐
                                   ▲                                                         │
                                   └─────────────── MuJoCo steps the car ◄──────────────────┘
```
Pictures come from the splat; physics and contacts come from MuJoCo; the policy never sees
anything but pixels and speed. Privileged state is only for the expert, labels and logging.

## Hardware and cost
| Machine | What it does here |
|---|---|
| Mac (no CUDA) | everything except splat training; torch renderer measured at ~0.1 s per 96×72 camera on 4 CPU cores here; train splats with Brush (Metal) |
| RTX 2070 Super 8 GB | COLMAP + splatfacto for a hallway-size capture (fits with images ≤1600 px, downscale 2; estimate), gsplat rendering for fast training |
| HPC3 (free, preemptible) | `hpc3/` Slurm scripts: reconstruction and policy sweeps as job arrays |
| Cloud | whole M1-M6 plan ≈ $15-20 on a RunPod 4090 ($0.89/h); nothing needs over 24 GB (`docs/CLOUD.md`) |

## Docs
- `docs/PLAN.md` milestones M0-M8 (each ends in a number to post) and ambitious extensions.
- `docs/MILESTONE_PROMPTS.md` paste-ready Claude Code prompts, one per milestone.
- `docs/RESEARCH.md` Tesla, comma, Waymo, RAD, HUGSIM, Difix3D+, GAE, with sources.
- `.claude/CLAUDE.md` spec and conventions for Claude Code.

## How this was built
The code, tests and docs in this repository were written with Claude (Anthropic) as an AI coding agent; the results above come from running them.

## Honest limits
- The policy results above are in a *synthetic* splat (a procedural scene stored as Gaussians), so
  they prove the pipeline, not real-world transfer. M2-M3 run the same code on your capture.
- `reconstruct.sh` uses nerfstudio/COLMAP flags from their docs; it was not executed here.
- Splats are appearance, not surfaces: the MuJoCo heightfield is a proxy built from opaque
  splat centres (check it with `topdown.py`), and the simulated LiDAR has no material effects.
- CPU rendering is slow (seconds per training step at large sizes). Use gsplat on a GPU for anything beyond M0.
