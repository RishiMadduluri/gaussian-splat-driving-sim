#!/usr/bin/env python3
"""Evaluate a trained camera-only policy in any scene, under a list of shifts.

  # memorisation test: same landmarks, new road shapes
  python scripts/eval_policy.py --run results/dagger_mujoco --scene scenes/synth_variant1 scenes/synth_variant3
  # harder real-car shifts in the training scene
  python scripts/eval_policy.py --run results/dagger_mujoco --scene scenes/synth_loop \
      --shifts nominal latency100ms steer_bias deadband frame_drop combined

Shifts: nominal, dark, bright, pitch4, height2cm, slippery, latency50ms, latency100ms,
steer_bias (+0.05 = ~1.25 deg servo trim), deadband (0.08), frame_drop (20%), front_only
(side cameras black), combined (latency100ms + steer_bias + dark + frame_drop).
Writes <out>/eval.json and a trajectory plot per scene.
"""
import argparse
import json
import os

import _common
import numpy as np
import torch

from splatdrive import Rig, Scene
from splatdrive.env import SplatDriveEnv
from splatdrive.evaluate import run_eval
from splatdrive.policy import DrivingPolicy
from splatdrive.vehicle import VehicleParams

SHIFTS = {
    "nominal": ({}, {}),
    "dark": ({"brightness": 0.6}, {}),
    "bright": ({"brightness": 1.4}, {}),
    "pitch4": ({"perturb": {"dpitch_deg": 4.0}}, {}),
    "height2cm": ({"perturb": {"dz": 0.02}}, {}),
    "slippery": ({"friction": 0.35}, {}),
    "latency50ms": ({}, {"latency_steps": 1}),
    "latency100ms": ({}, {"latency_steps": 2}),
    "steer_bias": ({}, {"steer_bias": 0.05}),
    "deadband": ({}, {"deadband": 0.08}),
    "frame_drop": ({}, {"frame_drop": 0.2}),
    "combined": ({"brightness": 0.6}, {"latency_steps": 2, "steer_bias": 0.05, "frame_drop": 0.2}),
}


class FrontOnly(torch.nn.Module):
    """Wraps a policy so every camera except the first is black (camera failure test)."""

    def __init__(self, p):
        super().__init__()
        self.p = p

    def act_np(self, obs, device="cpu"):
        o = dict(obs)
        im = obs["images"].copy()
        im[1:] = 0
        o["images"] = im
        return self.p.act_np(o, device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="training output dir with policy.pt and rig.json")
    ap.add_argument("--scene", nargs="+", required=True)
    ap.add_argument("--shifts", nargs="+", default=["nominal"])
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--expert", action="store_true", help="also run the privileged expert (nominal only)")
    ap.add_argument("--dynamics", default="mujoco")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = _common.pick_device(a.device)
    rig = Rig.load(os.path.join(a.run, "rig.json"))
    pol = DrivingPolicy(len(rig.cams)).to(dev)
    pol.load_state_dict(torch.load(os.path.join(a.run, "policy.pt"), map_location=dev))
    pol.eval()
    out = a.out or os.path.join(a.run, "eval")
    os.makedirs(out, exist_ok=True)
    results = {}
    for sc_path in a.scene:
        sc = Scene.load(sc_path, dev)
        name = os.path.basename(sc_path.rstrip("/"))
        results[name] = {}
        trajs = {}
        runs = ([("expert", "nominal")] if a.expert else []) + [("policy", s) for s in a.shifts]
        for ctrl, shift in runs:
            envkw, wrap = SHIFTS["nominal" if shift == "front_only" else shift]
            env = SplatDriveEnv(sc, rig, backend=a.backend, device=dev, dynamics=a.dynamics, max_steps=max(600, int(sc.track.length / (0.5 * VehicleParams.for_scene(sc.meta).max_speed * 0.05))), **envkw)
            p = FrontOnly(pol) if shift == "front_only" else pol
            frames = [] if a.video else None
            summ, tj = run_eval(env, ctrl, a.episodes, policy=p, device=dev, video_frames=frames, **wrap)
            key = f"{ctrl}_{shift}"
            results[name][key] = summ
            trajs[key] = tj
            if frames:
                _common.write_video(frames, os.path.join(out, f"{name}_{key}.mp4"))
            lo, hi = summ["lap_rate_wilson95"]
            print(f"{name:18s} {key:22s} laps {summ['laps_completed']}/{summ['episodes']} (95% CI {lo:.2f}-{hi:.2f})  "
                  f"mean|lat| {100*summ['mean_abs_lat_m']:.1f} cm  p95 {100*summ['p95_abs_lat_m']:.1f}  max {100*summ['max_abs_lat_m']:.1f}  "
                  f"lap {summ['mean_lap_time_s']} s  self-est {summ['lateral_estimate_err_m']}", flush=True)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6, 6))
            for e in sc.track.edges():
                ax.plot(e[:, 0], e[:, 1], "k-", lw=0.8)
            for i, (k, tl) in enumerate(trajs.items()):
                for j, t in enumerate(tl):
                    ax.plot(t[:, 0], t[:, 1], color=f"C{i}", lw=1, alpha=0.8, label=k if j == 0 else None)
            ax.set_aspect("equal")
            ax.legend(fontsize=7)
            ax.set_title(name)
            fig.tight_layout()
            fig.savefig(os.path.join(out, f"{name}_trajectories.png"), dpi=110)
            plt.close(fig)
        except ImportError:
            pass
    json.dump(results, open(os.path.join(out, "eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
