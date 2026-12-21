# Build plan: from phone video to a camera-only car

Goal: a car that drives itself with a few cheap cameras, trained in a photoreal sim made
from your own video, then the same policy on a real small car. Each milestone ends in a
number you can post (Day X/365).

Compute tiers: **Mac** (everything runs, slowly, with the torch renderer), **2070 Super**
(gsplat: reconstruction + fast rendering, 8 GB is enough for hallway-size scenes),
**HPC3** (free, preemptible sweeps), **cloud** (one-sitting jobs; whole plan ~$15-20).

## M0 - the sim runs (today, Mac, $0) ✅ built and tested in this folder
- Synthetic Gaussian scene (road loop, buildings, trees), torch rasteriser, kinematic
  bicycle with servo lag, 3-camera rig, privileged pure-pursuit expert, DAgger-trained
  camera-only CNN, evaluation under light and camera-mount shifts, simulated 2D LiDAR,
  auto-alignment of a reconstructed splat, off-path quality benchmark, dataset export.
- Done when: `python -m pytest -q tests` passes and `train_dagger.py` laps the loop.

### Added after review (Dec 21)
- **Memorisation test** (`eval_policy.py` on `scenes/synth_variant1|3`): same buildings, trees
  and cones, new road shape. Passing it means the policy steers by the road, not by
  remembering "turn left at the red house". Run it for every policy you train.
- **Harder real-car shifts** in `eval_policy.py`: 100 ms camera latency, servo trim (+0.05),
  deadband, 20% dropped frames, side cameras dead (front_only), and all combined. Stats now
  include a 95% Wilson interval on lap rate, p95/max offset and lap time.
- **Corridor width that changes along the route** (basements, doorways): `align_scene.py
  --width-from-passes 0.05` measures it from your side passes, or `--width-csv` from tape.
- **Real-vs-rendered steering** (`real_frame_policy_test.py`): checked end to end on fake phone
  frames; on your capture it is the M3 headline number.
- **Paper-style demo video** (`make_demo_video.py`): splat streaming in along the capture
  path with camera frustums, then the closed-loop drive with chase view, BEV and all cameras.

## M1 - your first drivable splat (weekend 1, 2070 Super or HPC3, $0)
- Capture a hallway loop or a campus path at car-camera height (capture/CAPTURE_GUIDE.md).
- `bash scripts/reconstruct.sh hallway "capture/hallway/*.mov" 0.15 0.6`
- Basement or hallway whose width changes: film one pass hugging each wall, then
  `ROUTE_TAGS=center` and add `--width-from-passes 0.05` to the align step (or tape-measure
  widths every metre into a CSV for `--width-csv`).
- Done when: align reports >50% ground inliers; a tape-measured corridor width matches the
  splat within 5%; `render_views.py` videos at 0 and ±half-width look like the hallway.

## M2 - camera-only driving in the real splat (weekend 1-2)
- `train_dagger.py --scene scenes/hallway` (GPU: gsplat makes it ~50x faster than CPU).
- Done when: ≥ 10/12 laps from perturbed starts; report lateral error vs the expert.

## M3 - how far off the path is the sim real? (weekend 2) ← first strong post
- Train splats on {centre}, {centre, ±1/3}, {rig capture}; evaluate held-out ±2/3 passes
  with `novel_view_eval.py`. Plot PSNR/SSIM vs distance to the nearest training camera.
- **Real-image test without a car:** film 2 held-out passes (one offset pass, one
  "recovery" pass that drifts toward a wall and back), keep them out of the splat, train a
  single-camera policy whose rig matches the phone, and run `real_frame_policy_test.py`:
  steering on real vs rendered frames at the same poses, both vs the expert, plus the
  policy's own lateral estimate vs truth. On fake frames the pipeline gives real-vs-render
  steering correlation 0.999 (geometry check only); your capture gives the real number.
- Output: a rule like "with 3 passes, renders stay within 2 dB of on-path quality up to
  X cm off-path", and the policy's real-frame error.

## M4 - learn faster and better: PPO in the splat, camera count, Tesla vs Waymo (HPC3/cloud)
- RAD recipe at toy scale: PPO with an imitation regulariser, novelty-aware termination
  (`novelty_limit`), friction/servo-lag randomisation (mild, per the KB racing notes).
- Ablations on the same scene: 1 vs 3 vs 4 cameras; camera-only vs simulated 2D LiDAR
  (`splatdrive/sensors.py`) vs both. Same policy size, same data budget, 4 seeds each.
- Done when: a table of lap completion, lateral error and robustness under shifts, with CIs.

## M5 - a Tesla-style 3D intermediate (BEV occupancy)
- `export_dataset.py` gives multi-camera images + splat depth + ego-centred occupancy
  grids for free. Train a small lift-splat-shoot-style BEV net (cameras → 64×64 occupancy),
  then a policy on BEV features. Compare end-to-end pixels→steer vs pixels→BEV→steer,
  in-distribution and under the M3 off-path shift.

## M6 - fix the views the phone never saw
- Difix3D+ (single-step diffusion repair, distilled back into the splat) vs GAE
  (DA3-latent generative novel views) as offline pseudo-view generators. Re-run M3: does
  the off-path curve flatten? Does the M3 real-frame policy error drop?

## M7 - generalisation: many places
- 4-6 captures (hallways, garage, campus paths). Train on N-1, test on the held-out place.
  Plot success vs number of training scenes (your generalisation thread on wheels).

## M8 - the real car (when you build it)
- Chassis from the LiDAR-car kit (Donkey-class 1/14-1/10; KB ~$150 car), Pi 5 8 GB (~$60, KB)
  for 2 CSI cameras + 1 USB camera, or Jetson Orin Nano Super ($399, KB) to run the CNN
  onboard at 20+ Hz. Cheap cameras (Pi Camera Module 3 / Wide or USB fisheye modules;
  prices not checked here). Mount them exactly as in `rig.json`; measure servo lag by
  filming a steering step and put `steer_tau` in `VehicleParams`.
- Deploy the policy; 10 laps per controller; report the sim-to-real gap.
- **Fleet loop (Tesla's data engine, tiny):** the car's own camera logs become new
  captures → re-reconstruct → retrain on its failures. Keep the LiDAR kit's
  slam_toolbox map as ground truth for the camera-only map (KB idea card).

## Ambitious extensions
1. **Learned world model sim (comma's route):** train a small action-conditioned video model
   on your splat rollouts + real drives; compare policies trained in the splat vs in the world model.
2. **Dynamic actors:** insert people/cars as separate object splats moving on scripted paths;
   train avoidance; HUGSIM-style.
3. **Relighting / time of day:** your Feb 1 lighting study, on wheels: train under one light,
   test under graded light shifts rendered from a relightable splat.
4. **Conformal novelty alarm:** calibrate the novelty/coverage score so the real car slows
   down when its view looks unlike anything in training (KB conformal notes).
5. **Adversarial scenario search:** search start poses, lighting and mount errors that make
   the policy fail (falsification), then retrain on them.
6. **Racing:** feed the minimum-curvature racing line (KB project) as the expert and race the splat.
