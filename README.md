# camera-driving-sim

**Photos of a real place in, a closed-loop driving simulator out.** A small car learns to drive through a photoreal
Gaussian splat of a real house from three cameras and its speed. No LiDAR, no map, no position input.

[![The camera-only policy driving a lap of the house](results/demo_house/demo_preview.gif)](results/demo_house/demo.mp4)

**[Watch the full video](results/demo_house/demo.mp4)** (46 s). The driving is one recorded lap of a trained policy; the small
insets are the exact images it was given.

| From photos to a drive, in one shot |
|---|
| [![Point cloud of the house growing into splats, then the car driving](results/demo_house_stream/demo_preview.gif)](results/demo_house_stream/demo.mp4) |
| [Watch](results/demo_house_stream/demo.mp4) (37 s). It follows 158 real photos in the order they were taken; the corner shows the photo itself. The point-by-point build-up is a visualisation: the splat was trained on all its photos at once. Same recorded lap as above. The preview is sped up. |

| | |
|---|---|
| **36/36 laps** | camera-only policy in the house, 3 training seeds (95% interval 0.90–1.00) |
| **6.5° on real photos** | steering error on 137 real robot-camera frames from two drives never used for training; constant steering gives 10.4° |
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
Two versions, each trained three times from different random seeds. Version 1 saw one lane in one direction. Version 2 also practised the
other direction, with cameras tilted up to 3° and moved up to 2 cm, varying floor grip, and side cameras that sometimes went dark. Each
seed drives from the same twelve fixed starts (six for the reversed lane), some off-centre and turned on purpose; a lap is 17.7 m.

| Condition | Version 1 | Version 2 | 95% interval, version 2 | Did version 2 practise it? |
|---|---|---|---|---|
| Expert, which reads its true position | 36/36 | 36/36 | 0.90–1.00 |  |
| **Camera-only policy** | 36/36 | 36/36 | 0.90–1.00 |  |
| Light at 60% | 36/36 | 35/36 | 0.86–1.00 | mild |
| Light at 140% | 36/36 | 36/36 | 0.90–1.00 | mild |
| 20% of camera frames dropped | 35/36 | 36/36 | 0.90–1.00 | no |
| 100 ms camera delay | 34/36 | 35/36 | 0.86–1.00 | no |
| Servo off centre by 1.25° | 32/36 | 36/36 | 0.90–1.00 | no |
| Delay + off-centre servo + 60% light + dropped frames | 34/36 | 35/36 | 0.86–1.00 | no |
| Cameras 2 cm higher | 34/36 | 36/36 | 0.90–1.00 | yes |
| Cameras tilted by 4° | 20/36 | 36/36 | 0.90–1.00 | up to 3° |
| Both side cameras dead | 0/36 | 36/36 | 0.90–1.00 | yes |
| Same lane, driven the other way | 0/18 | 18/18 | 0.82–1.00 | yes |
| Slippery floor (friction 0.35) | 27/36 | 26/36 | 0.56–0.84 | down to 0.4 |

Version 1 had memorised one route by sight: it failed every lap in the other direction and every lap without side cameras. Varied
practice fixed both. The delay, servo and dropped-frame rows are the fair test of robustness, because neither version ever practised them.

**Still true:** both directions were practised, so this shows it can learn more than one route, not that it can drive a house it has never
seen. The slippery floor is mostly a grip limit: from the same twelve starts the expert finishes only 8. The video's lap was driven by version 1.

### Does the steering carry over to a real camera?
A splat was built from one drive of a real robot (TUM RGB-D, `freiburg2_pioneer_slam`). Policies were trained only on its renders
(three per test route), then shown **real frames from two other drives** (`slam3` and `slam2`) and, separately, the render at the same pose.

| Mean steering error, degrees (25 is full lock) | Drive A, 86 frames | Drive B, 51 frames | Both | 95% interval |
|---|---|---|---|---|
| **Policy on real photos** | 4.7 | 9.6 | **6.5** | 2.5 to 10.6 |
| Policy on renders at the same poses | 4.5 | 6.0 | 5.0 | 2.4 to 7.7 |
| Best constant steering | 7.9 | 14.7 | 10.4 | 4.4 to 16.4 |

Errors are against the expert, averaged over three seeds. Swapping the render for the real photo costs about 1.5°, nearly all of it on drive B.

**What this does not show.** It is open loop: the policy did not move the robot. Neighbouring frames look alike, so 137 frames count as only
seven independent blocks, and the gain over constant steering (3.9°, interval −1.2 to 9.0) is encouraging but not yet certain.
The held-out frames were used to find their own camera poses, never to train the splat or the policy.
Per-frame numbers are in [results/real_robot](results/real_robot).

### Reconstruction
| Scene | Test | PSNR | SSIM |
|---|---|---|---|
| House, 2.4 M splats, 1,048 training photos | 150 held-out photos | 22.8 | 0.774 |
| Robot hall, 1.5 M splats, 266 training frames | 39 held-out frames, same drive | 26.6 | 0.859 |
| Robot hall | all 429 frames of two unseen drives | 20.9 | 0.773 |

The house score was measured before the floor was rebuilt. The rebuilt floor draws on all nearby photos, held-out ones included, so it is not
scored. With it, the drivable scene has 4.2 M splats.

The first version, a synthetic scene with known geometry, is written up in [docs/SYNTHETIC_RESULTS.md](docs/SYNTHETIC_RESULTS.md).

## Limits
- The house policies learned this one house. Version 1 failed the same lane backwards every time (0/18); version 2 drives it only because it practised it (18/18).
- **The house footage is public, not mine**: Zip-NeRF's `alameda` capture. The size of the house is an estimate (1.44 m per
  COLMAP unit) from standard counter, table and door heights.
- The car in the video is a 3D model lit by the splat; the physics car is a 26 cm wheelbase MuJoCo model. No real car has driven yet.
- Splats are pictures, not surfaces. Obstacles are a height map of splats up to 30 cm, which can miss thin things.

## Run it
```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python -m pytest -q tests                                  # 24 checks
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
