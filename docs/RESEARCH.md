# Research notes: camera-only driving and driving sims built from video

Read Dec 21, 2026. Each claim says where it came from. "KB" = Rishi's knowledge base note.

## 1. How the big players do it

### Tesla (camera-only, end-to-end)
- **What they say now:** one network from cameras to controls; "The gradients flow all the way from controls to sensor inputs, thus optimizing the entire network holistically" (Ashok Elluswamy, after his ICCV 2025 talk, as quoted by Teslarati, Oct 24 2025). Inputs: multiple cameras, navigation maps, kinematics. Fleet data described as "500 years of driving every day", curated by data pipelines.
- **Simulation:** a *neural world simulator* to test new models in closed loop, and a "Generative Gaussian Splatting" method that rebuilds 3D scenes in milliseconds and models moving objects (article's description, not a direct quote; Teslarati). Chinese-language write-ups of the same talk exist (news.qq.com, tmtpost) but were not read in full.
- **Earlier public architecture (AI Day 2021-22, from memory, not re-read):** shared backbone over 8 cameras, transformer lift into a bird's-eye "vector space", occupancy networks predicting 3D voxels of free/occupied space, lanes as a language-like set prediction. The end-to-end era (FSD v12+, 2024) replaced most hand-written planning code.
- **Lesson for you:** the camera-only argument is *data + a learned 3D intermediate (occupancy/BEV) + closed-loop sim*. You can copy all three at toy scale: rendered depth from the splat gives free occupancy labels (`export_dataset.py`), and the splat is the closed-loop sim.

### comma.ai openpilot (camera-only, shipped, trained in a learned simulator)
- "Learning to Drive from a World Model" (Goff, Hogan, Hotz et al., arXiv 2504.19077, CVPR 2025 workshop): two simulators compared, *reprojective* (warp real frames to new poses) and a *learned world model*; policies trained in sim on real human driving, no hand-coded perception outputs.
- openpilot 0.11 (Mar 17 2026): the driving model was trained in a 2B-parameter diffusion-transformer world model learned from 2.5M minutes of video; "the first real-world robotics agent shipped to real users that was fully trained in a learned simulation". The old reprojective sim could only simulate *small* deviations, which is exactly the off-path problem a splat has (comma blog, 0.11 release).
- **Lesson:** a sim built from your own video works if the policy never needs views far from the data, *or* you add a generative model that can hallucinate the missing views.

### Waymo (LiDAR + cameras + radar)
- Waymo World Model (Feb 6 2026), built on DeepMind's Genie 3: generates camera *and* LiDAR, controllable by driving actions, scene layout and language. Waymo explicitly contrasts it with "purely reconstructive methods, such as 3D Gaussian Splats", which show "visual breakdowns due to missing observations" when the simulated route departs from the original drive (Waymo blog).
- **Lesson:** even Waymo names the splat weakness you will hit. Measure it (`novel_view_eval.py`), design the capture around it, and keep a generative repair step on the roadmap.

### Academic closed-loop splat sims
- **RAD** (Horizon Robotics + HUST, arXiv 2502.13144, NeurIPS 2025 poster): 4,305 real scenes each reconstructed as a 3DGS environment (StreetGaussian + road mesh constraint, sky model, depth/normal supervision); ego moves with a kinematic bicycle model, other traffic replays logs; PPO + an imitation regulariser (4 RL rounds per IL round); discrete lateral/longitudinal actions; collision ratio 0.089 vs 0.270 for the best IL baseline (VADv2). Compute: 128 RTX 4090s pretraining, 32 for RL. **This is the closest published system to what you want**, at fleet scale. Note it uses a bicycle model and terminates on 2 m deviation - it also limits how far the car may wander from the log.
- **HUGSIM** (arXiv 2412.01718): real-time photoreal closed-loop simulator; RGB only (no LiDAR needed), decomposes ground / static background / rigid vehicles; multi-plane ground model to stop lane lines warping in extrapolated views; inserts new cars from 3DRealCar; 70+ sequences (KITTI-360, Waymo, nuScenes, PandaSet); HD-Score = no-collision, drivable-area compliance, time-to-collision, comfort, route completion.
- **OmniRe / drivestudio, Street Gaussians, DrivingGaussian** (background, not re-read): dynamic driving-scene splats (rigid cars, deformable people) from multi-camera logs. Use them if you move to full-size public datasets.
- **NVIDIA Difix3D+** (CVPR 2025; code nv-tlabs/Difix3D, weights on Hugging Face nvidia/difix): a single-step diffusion model that removes artifacts from renders of under-observed regions; used both to clean pseudo-views that are distilled back into the splat and as a real-time enhancer at render time; ~2x FID improvement; their driving demo shows a **6 m lateral displacement**. This is the most practical off-path repair tool to add after the baseline works. Check the license before any non-research use.
- **gsplat** (nerfstudio): CUDA rasteriser used here and inside splatfacto; up to 4x less training memory than the original 3DGS code (README claim); now includes NVIDIA **3DGUT** (fisheye, distortion, unscented-transform projection) - relevant because cheap wide cameras are fisheye-ish; requires PyTorch 2.7+ for v1.6; no CPU/Mac path (hence our torch fallback).
- **Brush** (Apache-2.0): splat trainer on wgpu, runs on macOS/Windows/Linux and in the browser; reads COLMAP and nerfstudio-format data. Your Mac route.

### Generative novel views (the coordinator's lead)
- **GAE** (TencentARC, arXiv 2609.24981): a latent space on frozen Depth Anything 3 features that decodes RGB, depth and point maps, with a flow model for camera-controlled video and reference-conditioned novel-view synthesis; released checkpoint GAE-D64-1B; Python 3.10-3.12, torch 2.5.1; no VRAM or speed figures in the README; its eval protocol uses 1 reference + 9 views per scene.
- **Verdict:** too slow and not guaranteed consistent enough to be the *per-step* renderer of a 20 Hz closed-loop sim (25 sampling steps per clip, ~1B parameters). Good as an **offline view generator**: render the splat where coverage is poor, have GAE or Difix generate the missing views from nearby real frames, add them as pseudo-training images, re-fit the splat. Same recipe as Difix3D+ distillation, so do Difix first (single step, driving demos) and GAE as a comparison arm.

### Video-to-3D tools in your KB
- **LingBot-Map** (KB): streaming feed-forward poses + depth, ~13 GB at defaults (2070 Super is a stretch), KITTI ATE ~24 m, so driving-scale monocular odometry is far from solved. Use it for long hallway videos where COLMAP is slow, or as the camera-only SLAM on the real car (KB card idea-lingbot-map-camera-only-vs-lidar-slam-car).
- **VGGT / π³ / DA3 / MapAnything** (KB): fast poses for sparse captures; 8 GB needs fp16 and few frames. COLMAP (sequential matching) remains the reliable default for a few hundred video frames.

## 2. The core technical problem: views the camera never saw
A splat is only trustworthy near where the capture camera went. The car will leave that path (that is what driving is). Counter-measures, cheapest first:
1. **Capture design** (biggest win, $0): record at the car's camera height, in several parallel passes across the corridor width, plus slow yaw sweeps at bends; walk both directions. See `capture/CAPTURE_GUIDE.md`.
2. **Capture with the rig itself:** mount 3 phones/cameras in the same layout as the car rig, so side cameras' views are in the training set (the synthetic run shows side cameras at novelty ~1.9 when only a forward phone was used).
3. **Measure it:** `novel_view_eval.py` on held-out passes gives PSNR vs distance; set the sim's `novelty_limit` and corridor width from that curve.
4. **Regularise the splat:** depth priors (DA3 depth), a flat-ground constraint (HUGSIM's multi-plane ground, RAD's road mesh), MCMC densification (gsplat), appearance embeddings for exposure changes.
5. **Repair renders:** Difix3D+ distillation; GAE as a second arm.
6. **Train the policy to not need the bad views:** terminate or penalise on novelty (RAD-style deviation limits), augment images, add DAgger recoveries only within the trusted corridor.

## 3. Sources
- Teslarati on Elluswamy's ICCV 2025 talk: https://www.teslarati.com/tesla-vp-explains-why-end-to-end-ai-future-self-driving/
- RAD: https://arxiv.org/html/2502.13144v2
- comma, Learning to Drive from a World Model: https://arxiv.org/abs/2504.19077 ; openpilot 0.11: https://blog.comma.ai/011release/
- Waymo World Model: https://waymo.com/blog/2026/02/the-waymo-world-model-a-new-frontier-for-autonomous-driving-simulation
- HUGSIM: https://arxiv.org/html/2412.01718v1
- Difix3D+: https://research.nvidia.com/labs/toronto-ai/difix3d
- gsplat README: https://raw.githubusercontent.com/nerfstudio-project/gsplat/main/README.md
- Brush: https://github.com/ArthurBrussee/brush
- GAE: https://github.com/TencentARC/GAE-GeometricAutoEncoder
- KB: lingbot-map-streaming-feed-forward-reconstruction, feed-forward-reconstruction-2025-2026-on-8gb, learned-driving-policies-imitation-rl-sim2real, small-autonomous-car-platforms, skill-hpc3-slurm-apptainer, cloud-compute-pricing-2026-12-21, kit-lidar-slam-car, idea-c-walk-the-track-handheld-rig-lidar-car
