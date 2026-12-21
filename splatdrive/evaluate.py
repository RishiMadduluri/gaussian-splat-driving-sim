"""Closed-loop evaluation with fixed perturbed starts, harder real-car shifts, and honest stats.

Shifts applied around the policy (the env itself can add light, mount and friction shifts):
  latency_steps  the policy sees the frame from k control steps ago (k * dt seconds; 2 = 100 ms at 20 Hz)
  steer_bias     constant offset added to every steering command (a mis-trimmed servo), in -1..1 units
  deadband       steering commands with |u| below this are sent as 0 (a sloppy servo)
  frame_drop     probability that the camera delivers the previous frame again
Stats: lap rate with a 95% Wilson interval, mean / p95 / max distance from the centre line,
lap time, and the policy's own position-estimate error (its auxiliary head).
"""
from __future__ import annotations

import collections
import math

import numpy as np

from .env import PurePursuitExpert, SplatDriveEnv


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fixed_starts(track, n: int):
    hw = track.half_width
    return [(float(s), float(l), float(y)) for s, l, y in zip(np.linspace(0, track.length, n, endpoint=False),
                                                             np.tile([0.0, 0.3 * hw, -0.3 * hw], n), np.tile([0, 8, -8], n))]


def run_eval(env: SplatDriveEnv, controller, n_eps: int, policy=None, device="cpu", video_frames: list | None = None,
             latency_steps: int = 0, steer_bias: float = 0.0, deadband: float = 0.0, frame_drop: float = 0.0, seed: int = 0):
    """controller: "expert" or "policy". Returns (summary dict, list of trajectories)."""
    rng = np.random.default_rng(seed)
    ex = PurePursuitExpert(env)
    tr = env.scene.track
    res, trajs = [], []
    for k, (s0, l0, y0) in enumerate(fixed_starts(tr, n_eps)):
        obs, info = env.reset(options={"s0": s0, "lat0": l0, "dyaw0": np.deg2rad(y0)})
        hist = collections.deque([obs] * (latency_steps + 1), maxlen=latency_steps + 1)
        last_seen = obs
        lat, aux_err, traj = [], [], []
        for t in range(env.max_steps):
            st = env.state()
            if controller == "expert":
                act = ex(st)
            else:
                seen = hist[0]
                if frame_drop and rng.random() < frame_drop:
                    seen = last_seen
                last_seen = seen
                act, aux = policy.act_np(seen, device)
                aux_err.append(abs(aux[0] * tr.half_width - st["lateral"]))
            act = np.array(act, dtype=np.float32)
            if abs(act[0]) < deadband:
                act[0] = 0.0
            act[0] = np.clip(act[0] + steer_bias, -1, 1)
            obs, r, term, trunc, info = env.step(act)
            hist.append(obs)
            lat.append(abs(info["lateral"]))
            traj.append((env.car.x, env.car.y))
            if video_frames is not None and k == 0:
                video_frames.append(env.render())
            if term or trunc:
                break
        lat = np.array(lat)
        res.append(dict(lap=bool(info["lap_complete"]), offroad=bool(info["offroad"]), crashed=bool(info.get("crashed", False)),
                        progress_m=round(info["progress"], 2), lap_time_s=round((t + 1) * env.vp.dt, 2) if info["lap_complete"] else None,
                        mean_abs_lat_m=round(float(lat.mean()), 4), p95_abs_lat_m=round(float(np.percentile(lat, 95)), 4),
                        max_abs_lat_m=round(float(lat.max()), 4), steps=t + 1,
                        lateral_estimate_err_m=round(float(np.mean(aux_err)), 4) if aux_err else None))
        trajs.append(np.array(traj))
    laps = sum(r["lap"] for r in res)
    lo, hi = wilson(laps, len(res))
    lt = [r["lap_time_s"] for r in res if r["lap_time_s"]]
    le = [r["lateral_estimate_err_m"] for r in res if r["lateral_estimate_err_m"] is not None]
    summ = dict(laps_completed=laps, episodes=len(res), lap_rate_wilson95=[round(lo, 3), round(hi, 3)],
                mean_progress_frac=round(float(np.mean([min(r["progress_m"] / tr.length, 1) for r in res])), 3),
                mean_abs_lat_m=round(float(np.mean([r["mean_abs_lat_m"] for r in res])), 4),
                p95_abs_lat_m=round(float(np.max([r["p95_abs_lat_m"] for r in res])), 4),
                max_abs_lat_m=round(float(np.max([r["max_abs_lat_m"] for r in res])), 4),
                mean_lap_time_s=round(float(np.mean(lt)), 2) if lt else None,
                lateral_estimate_err_m=round(float(np.mean(le)), 4) if le else None,
                offroad=sum(r["offroad"] for r in res), crashes=sum(r["crashed"] for r in res), episodes_detail=res)
    return summ, trajs
