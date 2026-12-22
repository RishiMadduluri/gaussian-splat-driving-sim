#!/usr/bin/env python3
"""Train a camera-only driving policy inside the splat with DAgger, then test it closed-loop.

  python scripts/train_dagger.py --scene scenes/synth_loop --out runs/dagger_synth

Loop: (0) the privileged pure-pursuit expert drives with injected steering noise
(DART) so the data already contains recoveries; (k>=1) the learner drives, the expert
labels every visited state (DAgger); aggregate and retrain. The policy only ever sees
the rendered camera images + speed. Evaluation runs full laps from perturbed starts,
then under shifts the policy never trained on: darker/brighter light, a camera mount
that tilted 4 deg, and a camera 2 cm higher (both common on a real car).
"""
import argparse
import json
import os
import time

import _common
import numpy as np
import torch
import torch.nn.functional as F

from splatdrive.augment import camera_aug  # noqa: E402
from splatdrive import Rig, Scene
from splatdrive.env import PurePursuitExpert, SplatDriveEnv
from splatdrive.policy import DrivingPolicy
from splatdrive.track import Track

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default="scenes/synth_loop")
ap.add_argument("--rig", default="3cam")
ap.add_argument("--res", default="96x72")
ap.add_argument("--iters", type=int, default=4, help="DAgger iterations after the expert round")
ap.add_argument("--episodes", type=int, default=4, help="episodes per iteration")
ap.add_argument("--steps", type=int, default=200, help="max steps per training episode")
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--expert-noise", type=float, default=0.12, help="steering noise std injected in round 0 (DART)")
ap.add_argument("--eval-episodes", type=int, default=6)
ap.add_argument("--shift-episodes", type=int, default=3)
ap.add_argument("--dynamics", default="mujoco", choices=["mujoco", "kinematic"])
ap.add_argument("--friction", type=float, default=1.0, help="floor friction during training (MuJoCo)")
ap.add_argument("--backend", default="auto")
ap.add_argument("--device", default="auto")
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--aug", default="light", choices=["light", "camera"],
                help="camera: also vary gamma, colour balance, sharpness, noise and hidden patches, for transfer to real cameras")
ap.add_argument("--also", nargs="*", default=[], help="more routes through the same splat (scene folders); training episodes take turns")
ap.add_argument("--also-scenes", nargs="*", default=[], help="more places, each with its own splat; training episodes take turns")
ap.add_argument("--both-ways", action="store_true", help="also train on every route driven the other way")
ap.add_argument("--randomize", action="store_true",
                help="each episode gets its own camera tilt (+-3 deg), camera height (+-2 cm) and floor grip (0.4-1), and 10%% of training images lose the side cameras")
ap.add_argument("--out", default="runs/dagger")
a = ap.parse_args()

if a.threads:
    torch.set_num_threads(a.threads)
dev = _common.pick_device(a.device)
torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)
os.makedirs(a.out, exist_ok=True)
W, H = map(int, a.res.split("x"))
scene = Scene.load(a.scene, dev)
scale = float(scene.meta.get("scale", 1.0))
rig = Rig.load(a.rig) if a.rig.endswith(".json") else Rig.preset(a.rig, W, H, scale)
rig.save(os.path.join(a.out, "rig.json"))
hw = scene.track.half_width


def make_env(**kw):
    kw.setdefault("friction", a.friction)
    return SplatDriveEnv(scene, rig, backend=a.backend, device=dev, dynamics=a.dynamics, **kw)


env = make_env(max_steps=a.steps, start_lat_std=0.35 * hw, start_yaw_std_deg=12, offroad_margin=0.3 * hw)
envs = [env]
for d in a.also:
    main_scene, scene = scene, Scene(scene.g, Track.load(os.path.join(d, "track.json")), json.load(open(os.path.join(d, "scene.json"))))
    envs.append(make_env(max_steps=a.steps, start_lat_std=0.35 * hw, start_yaw_std_deg=12, offroad_margin=0.3 * hw)); scene = main_scene
for d in a.also_scenes:
    main_scene, scene = scene, Scene.load(d, dev)
    envs.append(make_env(max_steps=a.steps, start_lat_std=0.35 * hw, start_yaw_std_deg=12, offroad_margin=0.3 * hw)); scene = main_scene
if a.both_ways:
    for e in list(envs):
        main_scene, src = scene, e.scene; tr = src.track; scene = Scene(src.g, Track(tr.xy[::-1], tr.hw_v[::-1], tr.closed), src.meta)
        scene._hfield = getattr(src, "_hfield", None)      # same obstacles, no need to rebuild them
        if scene._hfield is None: del scene._hfield
        envs.append(make_env(max_steps=a.steps, start_lat_std=0.35 * hw, start_yaw_std_deg=12, offroad_margin=0.3 * hw)); scene = main_scene
experts = [PurePursuitExpert(e) for e in envs]
policy = DrivingPolicy(len(rig.cams)).to(dev)
opt = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=1e-4)
D = {"img": [], "speed": [], "act": [], "aux": []}
log = {"args": vars(a), "rounds": []}


turn = [0]


def collect(beta: float, noise: float, n_eps: int):
    """Roll out; execute expert w.p. beta (plus noise), else the learner. Label with the expert."""
    stats = []
    for ep in range(n_eps):
        k = (ep + turn[0]) % len(envs); env, expert = envs[k], experts[k]
        if a.randomize:
            env.perturb = {"dpitch_deg": float(rng.uniform(-3, 3)), "dz": float(rng.uniform(-0.02, 0.02))}
            if hasattr(env.car, "model"): env.car.model.geom_friction[:, 0] = rng.uniform(0.4, 1.0)
        seed, tr = int(rng.integers(1 << 30)), env.scene.track       # open routes start anywhere too, not only at the beginning
        obs, info = env.reset(seed=seed, options=None if tr.closed else {"s0": float(rng.uniform(0, 0.8 * tr.length))})
        for t in range(a.steps):
            st = env.state()
            lab = expert(st)
            D["img"].append(obs["images"])
            D["speed"].append(obs["speed"])
            D["act"].append(lab)
            D["aux"].append([st["lateral"] / hw, st["heading_err"]])
            if rng.random() < beta:
                act = lab.copy()
                act[0] = np.clip(act[0] + rng.normal(0, noise), -1, 1)
            else:
                policy.eval()
                act, _ = policy.act_np(obs, dev)
            obs, r, term, trunc, info = env.step(act)
            if term or trunc:
                break
        if ep == n_eps - 1: turn[0] += n_eps        # carry on with the next place in the next round
        stats.append(dict(place=k, steps=t + 1, progress=round(info["progress"], 2), offroad=bool(info.get("offroad"))))
    return stats


def train(epochs: int):
    img = torch.as_tensor(np.stack(D["img"]))
    sp = torch.as_tensor(np.stack(D["speed"]), dtype=torch.float32)
    act = torch.as_tensor(np.stack(D["act"]), dtype=torch.float32)
    aux = torch.as_tensor(np.array(D["aux"]), dtype=torch.float32)
    n = len(img)
    policy.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, 64):
            b = perm[i:i + 64]
            x = DrivingPolicy.preprocess(img[b].to(dev))
            if a.aug == "camera":
                x = camera_aug(x + 0.5) - 0.5
            if a.randomize and x.shape[1] > 1:
                x[torch.rand(len(b), device=dev) < 0.1, 1:] = -0.5
            # photometric augmentation: brightness/contrast per sample (cheap robustness)
            g = (1 + 0.25 * (torch.rand(len(b), 1, 1, 1, 1, device=dev) - 0.5))
            x = (x + 0.5) * g - 0.5 + 0.05 * (torch.rand(len(b), 1, 1, 1, 1, device=dev) - 0.5)
            pa, paux = policy(x, sp[b].to(dev))
            loss = F.smooth_l1_loss(pa[:, 0], act[b, 0].to(dev)) * 4 + F.smooth_l1_loss(pa[:, 1], act[b, 1].to(dev)) \
                + 0.5 * F.smooth_l1_loss(paux, aux[b].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
    return tot / n


def run_eval(controller: str, n_eps: int, video: str | None = None, **envkw):
    ev = make_env(max_steps=max(600, int(scene.track.length / (0.5 * env.vp.max_speed * env.vp.dt))), **envkw)
    ex = PurePursuitExpert(ev)
    res, frames, trajs = [], [], []
    starts = [(s, l, y) for s, l, y in zip(np.linspace(0, scene.track.length, n_eps, endpoint=False),
                                           np.tile([0.0, 0.3 * hw, -0.3 * hw], n_eps), np.tile([0, 8, -8], n_eps))]
    for k, (s0, l0, y0) in enumerate(starts):
        obs, info = ev.reset(options={"s0": s0, "lat0": l0, "dyaw0": np.deg2rad(y0)})
        lat, aux_err, traj = [], [], []
        for t in range(ev.max_steps):
            st = ev.state()
            if controller == "expert":
                act = ex(st)
            else:
                act, aux = policy.act_np(obs, dev)
                aux_err.append(abs(aux[0] * hw - st["lateral"]))
            obs, r, term, trunc, info = ev.step(act)
            lat.append(abs(info["lateral"]))
            traj.append((ev.car.x, ev.car.y))
            if video and k == 0:
                frames.append(ev.render())
            if term or trunc:
                break
        res.append(dict(lap=bool(info["lap_complete"]), offroad=bool(info["offroad"]), progress_m=round(info["progress"], 2),
                        mean_abs_lat_m=round(float(np.mean(lat)), 4), max_abs_lat_m=round(float(np.max(lat)), 4),
                        steps=t + 1, lateral_estimate_err_m=round(float(np.mean(aux_err)), 4) if aux_err else None))
        trajs.append(np.array(traj))
    if video and frames:
        _common.write_video(frames, video)
    summ = dict(laps_completed=sum(r["lap"] for r in res), episodes=len(res),
                mean_progress_frac=round(float(np.mean([min(r["progress_m"] / scene.track.length, 1) for r in res])), 3),
                mean_abs_lat_m=round(float(np.mean([r["mean_abs_lat_m"] for r in res])), 4),
                offroad=sum(r["offroad"] for r in res), episodes_detail=res)
    return summ, trajs


policy.eval()
t0 = time.time()
for it in range(a.iters + 1):
    beta = 1.0 if it == 0 else max(0.0, 0.5 ** it)
    stats = collect(beta, a.expert_noise if it == 0 else 0.5 * a.expert_noise, a.episodes)
    loss = train(a.epochs)
    rd = dict(iter=it, beta=beta, dataset=len(D["img"]), loss=round(loss, 4), rollouts=stats, minutes=round((time.time() - t0) / 60, 1))
    log["rounds"].append(rd)
    print(json.dumps({k: v for k, v in rd.items() if k != "rollouts"}), "| rollouts:", [(s["progress"], s["offroad"]) for s in stats], flush=True)
    torch.save(policy.state_dict(), os.path.join(a.out, "policy.pt"))

policy.eval()
print("evaluating ...", flush=True)
log["eval"] = {}
traj_sets = {}
for name, ctrl, kw, n in [
    ("expert_nominal", "expert", {}, a.eval_episodes),
    ("policy_nominal", "policy", {}, a.eval_episodes),
    ("policy_dark_0.6", "policy", {"brightness": 0.6}, a.shift_episodes),
    ("policy_bright_1.4", "policy", {"brightness": 1.4}, a.shift_episodes),
    ("policy_cam_pitch_+4deg", "policy", {"perturb": {"dpitch_deg": 4.0}}, a.shift_episodes),
    ("policy_cam_height_+2cm", "policy", {"perturb": {"dz": 0.02 * scale}}, a.shift_episodes),
] + ([("expert_slippery_floor_0.35", "expert", {"friction": 0.35}, a.shift_episodes),
      ("policy_slippery_floor_0.35", "policy", {"friction": 0.35}, a.shift_episodes)] if a.dynamics == "mujoco" else []):
    vid = os.path.join(a.out, f"{name}.mp4") if name in ("policy_nominal", "policy_dark_0.6") else None
    summ, trajs = run_eval(ctrl, n, vid, **kw)
    log["eval"][name] = summ
    traj_sets[name] = trajs
    print(f"  {name:28s} laps {summ['laps_completed']}/{summ['episodes']}  progress {summ['mean_progress_frac']:.2f}  "
          f"mean|lat| {summ['mean_abs_lat_m']:.3f} m  offroad {summ['offroad']}", flush=True)
log["minutes_total"] = round((time.time() - t0) / 60, 1)
json.dump(log, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)

try:  # top-down plot of the evaluation runs
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr = scene.track
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    for axi, keys in zip(ax, [("expert_nominal", "policy_nominal"), ("policy_dark_0.6", "policy_cam_pitch_+4deg", "policy_cam_height_+2cm")]):
        for e in tr.edges():
            axi.plot(e[:, 0], e[:, 1], "k-", lw=0.8)
        for kname, c in zip(keys, ["tab:blue", "tab:orange", "tab:green"]):
            for j, tj in enumerate(traj_sets[kname]):
                axi.plot(tj[:, 0], tj[:, 1], color=c, lw=1, alpha=0.8, label=kname if j == 0 else None)
        axi.set_aspect("equal")
        axi.legend(fontsize=8)
    ax[0].set_title("nominal: privileged expert vs camera-only policy")
    ax[1].set_title("camera-only policy under shifts it never trained on")
    if "policy_slippery_floor_0.35" in traj_sets:
        for j, tj in enumerate(traj_sets["policy_slippery_floor_0.35"]):
            ax[1].plot(tj[:, 0], tj[:, 1], color="tab:red", lw=1, alpha=0.8, label="policy_slippery_floor_0.35" if j == 0 else None)
        ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "trajectories.png"), dpi=110)
except ImportError:
    print("matplotlib missing: skipped trajectories.png")
print(f"done in {log['minutes_total']} min -> {a.out}")
