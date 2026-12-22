# camera-driving-sim

**Photos of a real place in, a closed-loop driving simulator out.** A small car learns to drive through a photoreal
Gaussian splat of a real house from three cameras and its speed. No LiDAR, no map, no position input.

[![The camera-only policy driving a lap of the house](results/demo_house/demo_preview.gif)](results/demo_house/demo.mp4)

**[Watch the full video](results/demo_house/demo.mp4)** (@@DUR@@ s). The driving is one recorded lap of a trained policy; the small
insets are the exact images it was given.

| | |
|---|---|
| **@@LAPS@@ laps** | camera-only policy in the house, 3 training seeds (95% interval @@CI@@) |
| **4.7° on real photos** | steering error on 86 real robot-camera frames from a drive never used for training; constant steering gives 7.9° |
| **22.8 dB PSNR** | splat against 150 held-out photos of the house |

## How it works

```
photos ─► COLMAP poses ─► Gaussian splat ─► floor rebuilt from the photos ─► drivable scene
                                                                                 │
     cameras rendered from the splat ─► camera-only policy ─► steering, speed ─┐ │
                  ▲                                                            ▼ ▼
                  └────────────── MuJoCo moves the car, tyres and collisions ◄───┘
```

1. **Splat.** `scripts/train_splat.py` trains on gsplat with per-photo exposure and held-out scoring.
2. **Floor.** Nobody films a floor from 13 cm, so a car-height camera sees haze. The floor is a known plane, so
   `scripts/bake_floor.py` projects the photos onto it and replaces the haze with flat splats. This is what made the scene drivable.
3. **Route and collisions.** `scripts/build_house_scene.py` finds the floor, plans a loop that clears the furniture, and turns
   nearby splats into solid obstacles. `scripts/check_route.py` proves the scene can be driven before any training.
4. **Policy.** `scripts/train_dagger.py` trains a small CNN by DAgger: an expert that knows the true position labels
   what the camera-only policy sees. Position never reaches the policy.

## Results

### Driving in the house
@@HOUSE@@

### Does the steering carry over to a real camera?
A splat was built from one drive of a real robot (TUM RGB-D, `freiburg2_pioneer_slam`). Three policies were trained only on its
renders, then shown **real frames from a different drive** (`slam3`), and separately the render at the same pose.

| Steering, degrees (25 is full lock) | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| **Policy on real photos, error against the expert** | 4.6 | 4.3 | 5.2 | **4.7** |
| Policy on renders, error against the expert | 4.4 | 3.5 | 5.5 | 4.5 |
| Real photo against render, same policy | 3.1 | 2.5 | 3.4 | 3.0 |
| Best constant steering, error against the expert | 7.9 | 7.9 | 7.9 | 7.9 |

Correlation with the expert on real photos is 0.82 to 0.87. The real photos cost almost nothing over the renders.

**What this does not show.** It is open loop: the policy did not move the robot. The 86 frames come from one drive, and neighbouring
frames look alike, so the 95% interval of the gain over constant steering still includes zero for every seed.
Held-out frames were used to find their own camera poses, never to train the splat or the policy.
All per-frame numbers are in [results/real_robot](results/real_robot).

### Reconstruction
| Scene | Test | PSNR | SSIM |
|---|---|---|---|
| House, 2.4 M splats, 1,048 training photos | 150 held-out photos | 22.8 | 0.774 |
| Robot hall, 1.5 M splats, 266 training frames | 39 held-out frames, same drive | 26.6 | 0.859 |
| Robot hall | all 429 frames of two unseen drives | 20.9 | 0.773 |

The first version, a synthetic scene with known geometry, is written up in [docs/SYNTHETIC_RESULTS.md](docs/SYNTHETIC_RESULTS.md).

## Limits
- The policies learned these particular places. @@MEMO@@
- **The house footage is public, not mine**: Zip-NeRF's `alameda` capture. The size of the house is an estimate (1.44 m per
  COLMAP unit) from standard counter, table and door heights.
- The car in the video is a 3D model lit by the splat; the physics car is a 26 cm wheelbase MuJoCo model. No real car has driven yet.
- Splats are pictures, not surfaces. Obstacles are a height map of splats up to 30 cm, which can miss thin things.

## Run it
```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python -m pytest -q tests                                  # 21 checks
python scripts/check_route.py --scene scenes/synth_loop    # physics only, runs on a laptop
python scripts/train_dagger.py --scene scenes/synth_loop --out runs/dagger
```
The house and robot splats are too large for git. `cloud/` (Modal) and `hpc3/` (Slurm) hold the jobs that build them; every script
has `--help` with an example. To use your own place, start with [capture/CAPTURE_GUIDE.md](capture/CAPTURE_GUIDE.md).

## Contributions
| Who | What |
|---|---|
| Rishi Madduluri | Project idea and goals, requirements (camera-only, MuJoCo physics, closed loop), direction and review |
| Claude Code (Anthropic) | Wrote the code, tests and docs, and ran the experiments, under that direction |

## Credits
- House photos: **Zip-NeRF dataset**, Barron et al., ICCV 2023, `alameda` scene, CC BY 4.0; undistorted copy from **SMERF**, Duckworth et al., 2024.
- Robot drives: **TUM RGB-D benchmark**, Sturm et al., IROS 2012, CC BY 4.0.
- Car model: **Car Concept** by Eric Chadwick, Darmstadt Graphics Group, CC BY 4.0; badge and plate blanked.
- [gsplat](https://github.com/nerfstudio-project/gsplat), [COLMAP](https://colmap.github.io), [MuJoCo](https://mujoco.org), [Blender](https://www.blender.org), Depth Anything V2 Small (Apache 2.0), Inter typeface (OFL).
