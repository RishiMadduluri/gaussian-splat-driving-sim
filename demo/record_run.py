#!/usr/bin/env python3
"""Record closed-loop laps of a trained policy for the demo video.

  python demo/record_run.py --run runs/house --scene scenes/alameda --out rec/nominal.npz [--shift dark] [--s0 3.0]

Saves what actually happened at every control step: pose, wheel angle, speed, the policy's commands, its own
estimate of where it is on the route, and the exact images it was given. Nothing is re-simulated later.
"""
import argparse, os, sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import _common  # noqa: E402
from eval_policy import SHIFTS  # noqa: E402
from splatdrive import Rig, Scene  # noqa: E402
from splatdrive.env import SplatDriveEnv  # noqa: E402
from splatdrive.policy import DrivingPolicy  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True); ap.add_argument("--scene", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--shift", nargs="+", default=["nominal"]); ap.add_argument("--s0", type=float, default=0.0)
    ap.add_argument("--laps", type=float, default=1.0); ap.add_argument("--device", default="auto")
    a = ap.parse_args(); dev = _common.pick_device(a.device); sc = Scene.load(a.scene, dev); rig = Rig.load(os.path.join(a.run, "rig.json"))
    pol = DrivingPolicy(len(rig.cams)).to(dev); pol.load_state_dict(torch.load(os.path.join(a.run, "policy.pt"), map_location=dev)); pol.eval()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for sh in a.shift:
        envkw, wrap = SHIFTS[sh]; env = SplatDriveEnv(sc, rig, device=dev, max_steps=max(900, int(a.laps * sc.track.length / 0.05)), laps=a.laps, **envkw)
        lag = wrap.get("latency_steps", 0); rng = np.random.default_rng(0)
        obs, info = env.reset(options=dict(s0=a.s0, lat0=0.0, dyaw0=0.0)); hist = [obs] * (lag + 1); last = obs
        rec = {k: [] for k in "x y yaw steer v act_steer act_speed est_lat lat s img".split()}
        while True:
            seen = hist[-1 - lag] if rng.random() >= wrap.get("frame_drop", 0) else last; last = seen
            act, aux = pol.act_np(seen, dev); act = np.array(act, np.float32)
            if abs(act[0]) < wrap.get("deadband", 0): act[0] = 0
            act[0] = np.clip(act[0] + wrap.get("steer_bias", 0), -1, 1); st = env.state()
            for k, v in dict(x=st["x"], y=st["y"], yaw=st["yaw"], steer=env.car.steer, v=st["v"], act_steer=act[0], act_speed=act[1],
                             est_lat=aux[0] * sc.track.half_width, lat=st["lateral"], s=st["s"], img=seen["images"]).items(): rec[k].append(v)
            obs, _, term, trunc, info = env.step(act); hist.append(obs)
            if term or trunc: break
        out = a.out if len(a.shift) == 1 else a.out.replace(".npz", f"_{sh}.npz")
        np.savez_compressed(out, dt=env.vp.dt, lap=info["lap_complete"], offroad=info["offroad"], shift=sh, **{k: np.array(v) for k, v in rec.items()})
        print(sh, "lap" if info["lap_complete"] else "NO LAP", len(rec["x"]) * env.vp.dt, "s", out, flush=True)


if __name__ == "__main__":
    main()
