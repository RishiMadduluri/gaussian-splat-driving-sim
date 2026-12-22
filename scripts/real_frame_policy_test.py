#!/usr/bin/env python3
"""Does the policy act the same on REAL images as on the splat's renders? (no car needed)

For every frame of your held-out passes (filmed but NOT used to train the splat):
  1. take the frame's COLMAP pose -> where a car carrying that camera would stand;
  2. warp the real photo into the rig camera it stands in for (same centre, rig intrinsics
     and mount angle; a pure-rotation homography), and render the splat from the same pose;
  3. run the policy on both, and the privileged pure-pursuit expert on the true pose.
Reports steering on real vs rendered vs expert, and the policy's own lateral-position
estimate vs the truth. Open loop, but it is direct evidence of real-image transfer.

  python scripts/real_frame_policy_test.py --run runs/hallway_front --scene scenes/hallway \
      --transforms data/hallway/transforms.json --dataparser outputs/hallway/splatfacto/<ts>/dataparser_transforms.json \
      --images data/hallway --only-tags left2 right2 --out out/real_frame_test

Best with a single-camera policy whose rig camera matches the phone (FOV <= the phone's,
same height): train it with `train_dagger.py --rig rigs/phone_front.json`. With a multi-camera
policy, only --real-slot gets the real image; the other slots are rendered (a hybrid test).
Pixels the phone did not see stay black; the CSV reports how much of the slot was covered.
Synthetic check of the geometry: scripts/make_fake_heldout.py makes "real" frames from a GT scene.
"""
import argparse
import csv
import json
import os

import _common
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from splatdrive import Rig, Scene, render
from splatdrive.env import PurePursuitExpert
from splatdrive.policy import DrivingPolicy
from splatdrive.rig import rot_z


def block_ci(x, block=20):
    """95% interval of the mean of x. Neighbouring video frames are alike, so averages of consecutive
    blocks (not single frames) count as the independent samples in a t-interval."""
    from scipy.stats import t
    x = np.asarray(x, float); k = max(2, len(x) // block); m = np.array([b.mean() for b in np.array_split(x, k)])
    h = t.ppf(0.975, k - 1) * m.std(ddof=1) / np.sqrt(k); return [float(x.mean() - h), float(x.mean() + h)]


class _StubEnv:  # just what PurePursuitExpert needs
    def __init__(self, scene, vp):
        self.scene, self.vp = scene, vp


def warp_to_slot(img: torch.Tensor, K_real: np.ndarray, R_real: np.ndarray, K_v: np.ndarray, R_v: np.ndarray, W: int, H: int):
    """img (h,w,3) float. R_*: world_from_cam rotations (OpenCV). Returns (H,W,3) image and coverage mask."""
    dev = img.device
    ys, xs = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
    pix = torch.stack([xs, ys, torch.ones_like(xs)], -1).reshape(-1, 3).double()
    M = torch.tensor(K_real @ R_real.T @ R_v @ np.linalg.inv(K_v), dtype=torch.float64, device=dev)
    q = pix @ M.T
    front = q[:, 2] > 1e-6
    uv = q[:, :2] / q[:, 2:3].clamp_min(1e-9)
    h, w = img.shape[:2]
    grid = torch.stack([uv[:, 0] / w * 2 - 1, uv[:, 1] / h * 2 - 1], -1).float().reshape(1, H, W, 2)
    out = F.grid_sample(img.permute(2, 0, 1)[None], grid, mode="bilinear", align_corners=False, padding_mode="zeros")[0]
    inside = ((grid.abs() <= 1).all(-1)[0]) & front.reshape(H, W)
    return out.permute(1, 2, 0) * inside[..., None], inside


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--transforms", required=True)
    ap.add_argument("--dataparser", default=None)
    ap.add_argument("--images", required=True)
    ap.add_argument("--only-tags", nargs="*")
    ap.add_argument("--real-slot", default="front")
    ap.add_argument("--speed", type=float, default=None, help="speed fed to the policy/expert (default: half max speed)")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="out/real_frame_test")
    a = ap.parse_args()
    from align_scene import read_transforms

    dev = _common.pick_device(a.device)
    os.makedirs(a.out, exist_ok=True)
    sc = Scene.load(a.scene, dev)
    rig = Rig.load(os.path.join(a.run, "rig.json"))
    pol = DrivingPolicy(len(rig.cams)).to(dev)
    pol.load_state_dict(torch.load(os.path.join(a.run, "policy.pt"), map_location=dev))
    pol.eval()
    slot = [c.name for c in rig.cams].index(a.real_slot)
    cam = rig.cams[slot]
    from splatdrive.vehicle import VehicleParams
    vp = VehicleParams.preset(sc.meta.get("scale_preset", "rc"))
    expert = PurePursuitExpert(_StubEnv(sc, vp))
    speed = a.speed if a.speed is not None else 0.5 * vp.max_speed
    T = np.array(sc.meta.get("T_world_from_ply", np.eye(4)))
    s_ = np.cbrt(np.linalg.det(T[:3, :3]))
    names, c2w_all = read_transforms(a.transforms, a.dataparser)
    meta = json.load(open(a.transforms))
    frames = {os.path.basename(f["file_path"]): f for f in meta["frames"]}
    tr = sc.track
    rows = []
    for name, M in zip(names, c2w_all):
        if a.only_tags and not any(name.startswith(t) for t in a.only_tags):
            continue
        f = frames[name]
        g = lambda k: float(f.get(k, meta.get(k)))
        K_real = np.array([[g("fl_x"), 0, g("cx")], [0, g("fl_y"), g("cy")], [0, 0, 1]])
        Mw = T @ M
        Mw[:3, :3] /= s_
        fwd = Mw[:3, 2]
        yaw = float(np.arctan2(fwd[1], fwd[0])) - np.deg2rad(cam.yaw_deg)
        body_xy = Mw[:2, 3] - (rot_z(yaw) @ np.array([cam.x, cam.y, cam.z]))[:2]
        V, K = rig.viewmats_Ks(body_xy[0], body_xy[1], yaw, sc.ground_z, dev)
        rgb, _, _ = render(sc.g, V, K, rig.W, rig.H, bg=sc.bg, backend=a.backend)
        img = torch.tensor(np.asarray(Image.open(os.path.join(a.images, f["file_path"])).convert("RGB")), dtype=torch.float32, device=dev) / 255
        R_v = np.linalg.inv(V[slot].cpu().numpy())[:3, :3]
        real_slot, inside = warp_to_slot(img, K_real, Mw[:3, :3], K[slot].cpu().numpy(), R_v, rig.W, rig.H)
        rend_u8 = (rgb * 255).byte().cpu().numpy()
        real_u8 = rend_u8.copy()
        real_u8[slot] = (real_slot * 255).byte().cpu().numpy()
        sp = np.array([speed], np.float32)
        a_rend, aux_rend = pol.act_np({"images": rend_u8, "speed": sp}, dev)
        a_real, aux_real = pol.act_np({"images": real_u8, "speed": sp}, dev)
        s_route, lat, j = tr.project(body_xy)
        herr = (yaw - tr.heading[int(j)] + np.pi) % (2 * np.pi) - np.pi
        a_exp = expert(dict(x=body_xy[0], y=body_xy[1], yaw=yaw, v=speed, s=float(s_route)))
        rows.append(dict(frame=name, lateral_true_m=round(float(lat), 4), heading_err_deg=round(float(np.degrees(herr)), 2),
                         steer_expert=round(float(a_exp[0]), 4), steer_real=round(float(a_real[0]), 4), steer_render=round(float(a_rend[0]), 4),
                         lat_est_real_m=round(float(aux_real[0] * tr.half_width), 4), lat_est_render_m=round(float(aux_rend[0] * tr.half_width), 4),
                         slot_coverage=round(float(inside.float().mean()), 3)))
        if len(rows) <= 6:
            Image.fromarray(np.concatenate([real_u8[slot], rend_u8[slot]], 1)).save(os.path.join(a.out, f"real_vs_render_{name}.png"))
    if not rows:
        raise SystemExit("no frames matched --only-tags")
    with open(os.path.join(a.out, "real_frame_test.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    col = lambda k: np.array([r[k] for r in rows])
    se, sr, sn, lt = col("steer_expert"), col("steer_real"), col("steer_render"), col("lateral_true_m")
    corr = lambda x, y: float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 1e-6 and np.std(y) > 1e-6 else float("nan")
    summary = {"frames": len(rows), "mean_slot_coverage": float(col("slot_coverage").mean()),
               "steer_abs_diff_real_vs_render": float(np.abs(sr - sn).mean()),
               "steer_abs_err_real_vs_expert": float(np.abs(sr - se).mean()),
               "steer_abs_err_render_vs_expert": float(np.abs(sn - se).mean()),
               "steer_corr_real_vs_render": corr(sr, sn), "steer_corr_real_vs_expert": corr(sr, se),
               "lat_est_abs_err_real_m": float(np.abs(col("lat_est_real_m") - lt).mean()),
               "lat_est_abs_err_render_m": float(np.abs(col("lat_est_render_m") - lt).mean())}
    # A policy that ignored its images could do no better than the best constant (chosen here with hindsight).
    summary.update(baseline_constant_steer_abs_err=float(np.abs(se - np.median(se)).mean()), baseline_centre_lat_abs_err_m=float(np.abs(lt).mean()),
                   ci95_real_vs_expert=block_ci(np.abs(sr - se)), ci95_real_vs_render=block_ci(np.abs(sr - sn)),
                   ci95_gain_over_constant=block_ci(np.abs(se - np.median(se)) - np.abs(sr - se)))
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    for k, v in summary.items():
        print(f"{k:34s} {v:.4f}" if isinstance(v, float) else f"{k:34s} {v}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
        ax[0].plot(se, "k-", label="expert (true pose)")
        ax[0].plot(sr, "C3-", label="policy on REAL frames")
        ax[0].plot(sn, "C0--", label="policy on splat renders")
        ax[0].set_ylabel("steer")
        ax[0].legend(fontsize=7)
        ax[1].plot(lt, "k-", label="true lateral")
        ax[1].plot(col("lat_est_real_m"), "C3-", label="estimate from real")
        ax[1].plot(col("lat_est_render_m"), "C0--", label="estimate from render")
        ax[1].set_ylabel("lateral (m)")
        ax[1].set_xlabel("held-out frame")
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "real_vs_render.png"), dpi=110)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
