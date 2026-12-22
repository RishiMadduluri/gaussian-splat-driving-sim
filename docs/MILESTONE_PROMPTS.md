# Paste-ready Claude Code prompts, one per milestone

Open Claude Code in this folder (it reads .claude/CLAUDE.md first). Paste one prompt at a time.
Each ends with checks Claude Code must run before saying it's done.

---
## M0 - set up and reproduce (Mac or 2070 Super)
```
Read .claude/CLAUDE.md and README.md. Create a Python 3.11 venv, install the deps for this machine
(Mac: torch from PyPI, no gsplat; 2070 Super: torch CUDA build + gsplat), then run
scripts/check_env.py and `python -m pytest -q tests`. Regenerate scenes/synth_loop with
scripts/make_synthetic_scene.py, render views at offsets -0.3 0 0.3, and run
scripts/train_dagger.py with the defaults into runs/m0. Report: render speed per rig frame,
test results, and the eval table from runs/m0/metrics.json compared with the numbers in
README.md. If gsplat is available, also confirm gsplat and torch renders agree (max pixel
difference) on 5 random poses and add that as a test (skip when CUDA is missing).
Done when: all tests pass and the policy laps at least 5 of 6 nominal episodes.
```

## M1 - reconstruct my capture
```
I put my capture videos in capture/<NAME>/ (see docs/CAPTURE_GUIDE.md). Camera height
was <H> m, corridor half-width <W> m. Run scripts/reconstruct.sh on the 2070 Super (or write
and submit the HPC3 job with hpc3/reconstruct.sbatch if VRAM runs out). Fix any flag that the
installed nerfstudio/COLMAP version rejects, in the script itself. Then check the alignment:
print scene.json's align block, render a top-down orthographic view of the splat with the
route drawn on it (add a script scripts/topdown.py for this), and render_views at 0 and
±W. I measured <D> m between two landmarks I'll name; measure the same distance in the
splat and report the scale error.
Done when: ground inliers > 50%, scale error < 5%, and the route sits inside the corridor
in the top-down image.
```

## M2 - drive camera-only in my splat
```
Train the DAgger camera-only policy in scenes/<NAME> with the 3cam rig on the GPU
(device cuda, backend gsplat), 6 DAgger rounds, 12 eval episodes, plus all shift tests.
Then run scripts/eval_policy.py on the trained run with --shifts nominal latency100ms
steer_bias deadband frame_drop front_only combined, and the memorisation test (make
scenes/synth_variant1 and 3 with make_synthetic_scene.py --road-variant N --base <scene>,
or for a real scene film a second route through the same place). Report the eval tables
with the Wilson intervals and the trajectory plots. If laps < 10/12, diagnose (look at the failure episode video) and fix with data,
not with reward hacks; explain what you changed.
```

## M3 - off-path realism curve + real-frame test
```
Split my passes: train splats on (a) center only, (b) center+left1+right1, (c) all but
left2/right2. Hold out left2/right2. For each, run scripts/novel_view_eval.py on the
held-out passes and plot PSNR/SSIM vs distance to the nearest training camera, all three
curves on one figure. Then make rigs/phone_front.json (one camera with my phone's FOV and the
car-camera height), train a single-camera policy with it, and run
scripts/real_frame_policy_test.py on the held-out passes (it warps each real frame into the
rig camera and renders the splat at the same pose). Report steering real vs render vs
expert and the lateral-estimate errors, with the plot.
Done when: the figure, the CSV and a 5-sentence summary of what corridor width is
trustworthy for each capture pattern.
```

## M4 - PPO in the splat; cameras vs LiDAR
```
Add scripts/train_ppo.py: PPO (write it in plain PyTorch or use a small dependency like
CleanRL-style single-file code) with vectorised envs (batch the rig renders across envs in
one gsplat call), novelty-aware termination (env.novelty_limit from the M3 curve), mild
steering-lag and friction randomisation, and an imitation regulariser toward the DAgger
policy (RAD-style: KL/L2 to the IL action, weight annealed). Add an observation mode
"lidar" that uses splatdrive.sensors.lidar_2d (360 beams) with a 1D-CNN (TinyLidarNet-like),
and "camera+lidar". Run the sweep: {front, 3cam, 4cam, lidar, 3cam+lidar} x {DAgger, PPO}
x 4 seeds on HPC3 (adapt hpc3/train_policy.sbatch into an array job) or a 4090.
Done when: one table with mean ± 95% CI for lap completion, mean |lateral|, and robustness
under each shift, plus a paragraph answering "in my hallway, do cameras need LiDAR?".
```

## M5 - BEV occupancy like Tesla
```
Use scripts/export_dataset.py to make 20k frames from scenes/<NAME> (and synth_loop for a
second domain). Implement a small lift-splat-shoot BEV model: per-camera CNN features,
depth-distribution lift using the rig intrinsics/extrinsics from rig.json, sum-pool into a
64x64 ego grid, predict occupancy (BCE vs the exported bev) with splat depth as an auxiliary
target. Report IoU in-distribution and on off-path poses (lateral beyond the training
corridor). Then train a policy head on frozen BEV features and compare with the end-to-end
CNN policy from M2/M4 under the same shifts.
```

## M6 - repair novel views (Difix3D+ vs GAE)
```
Install NVIDIA Difix3D+ (nv-tlabs/Difix3D, weights nvidia/difix on Hugging Face; read its
license first and tell me) on the 4090/HPC3. Implement the distillation loop: render the
splat at off-path poses (lateral 0.3-1.0 of the half-width), repair the renders with Difix,
add them as pseudo-training images with lower weight, continue splat training, re-export,
re-align. Repeat with TencentARC GAE (reference-conditioned novel-view synthesis from the
nearest real frames) as the second arm. Re-run the M3 curve and the real-frame policy test
for: no repair / Difix / GAE.
```

## M7 - many places
```
I captured scenes <A,B,C,D,E>. Reconstruct all (HPC3 array job), then train the camera-only
policy on N-1 scenes and test on the held-out one, for N-1 = 1,2,3,4, 3 seeds each. Plot
held-out lap completion vs number of training scenes.
```

## M8 - the real car
```
The car is built: <chassis>, <computer>, cameras mounted as measured in rig_real.json.
1) Write a calibration helper: checkerboard intrinsics per camera and a tape-measure
extrinsics file in the rig.json format. 2) Film a steering step at 240 fps and fit steer_tau.
3) Export the policy to ONNX/TorchScript; write the onboard loop (camera capture → resize →
policy → PWM via PCA9685) at 20 Hz with a gamepad dead-man switch. 4) Re-train the policy
with the measured rig and tau, then run 10 laps per controller (expert-free: policy vs
pure pursuit on a taped line). Report the sim-to-real gap table.
```
