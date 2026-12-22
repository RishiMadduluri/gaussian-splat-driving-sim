#!/usr/bin/env python3
"""Drivable scene from a real robot's drive, with a different real drive kept for testing.

  python scripts/tum_scene.py --colmap data/p_joint/sparse/0 --out scenes/pioneer

Input is the joint model from tum_to_colmap.py (metres, z up, floor at z=0). The route is a stretch
the robot itself drove in the training drive, smoothed to what the car can turn. Of all stretches of that
drive, it keeps the one the held-out drive covers best (that choice looks at held-out poses, never at
held-out images or at any policy output). The rig is one front camera at the robot camera's median
height and tilt. Writes scene.json, track.json, rig.json, capture_cams.npy, heldout.json (transforms
of the held-out frames, for real_frame_policy_test.py) and plan.png.
"""
import argparse, json, os

import _common  # noqa: F401
import numpy as np
from scipy import ndimage as nd

from splatdrive.colmap_io import read_model
from splatdrive.track import Track


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def smooth_path(P, stiff, step=0.04):
    """Evenly spaced open curve through P, smoothed; returns points, length, smallest turn radius."""
    def even(p):
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; t = np.linspace(0, L[-1], max(20, int(L[-1] / step)))
        return np.c_[np.interp(t, L, p[:, 0]), np.interp(t, L, p[:, 1])], L[-1]
    p, L = even(P)
    for _ in range(3): p, L = even(nd.gaussian_filter1d(p, stiff, axis=0, mode="nearest"))
    d = p[8:] - p[:-8]; a = np.arctan2(d[:, 1], d[:, 0])
    return p, L, 1 / (np.abs(wrap(a[8:] - a[:-8])) / (8 * L / len(p))).max()


def near(track, xy, yaw, lat, deg):
    s, l, j = track.project(xy)      # the last 0.8 m is left out: the expert needs route ahead of it
    return (s > 0.05) & (s < track.length - 0.8) & (np.abs(l) < lat) & (np.abs(wrap(yaw - track.heading[j])) < np.radians(deg))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--colmap", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--train", default="train1_"); ap.add_argument("--holdout", default="hold1_")
    ap.add_argument("--half-width", type=float, default=0.5); ap.add_argument("--min-radius", type=float, default=0.62)
    ap.add_argument("--length", type=float, nargs=2, default=[5, 20])
    a = ap.parse_args()
    m = read_model(a.colmap); R = m["R"].transpose(0, 2, 1); C = -np.einsum("nij,nj->ni", R, m["t"])
    yaw = np.arctan2(R[:, 1, 2], R[:, 0, 2]); pitch = np.degrees(-np.arcsin(R[:, 2, 2]))
    nm = np.array(m["names"]); tr, ho = (np.char.startswith(nm, p) for p in (a.train, a.holdout))
    X, best = C[tr, :2], None; st = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    for i in range(0, len(X), 5):
        for j in range(i + 20, len(X), 5):
            if not a.length[0] < st[j] - st[i] < a.length[1]: continue
            for stiff in (5, 8, 12, 16):                        # the lightest smoothing that the car can follow
                p, L, r = smooth_path(X[i:j + 1], stiff)
                if r >= a.min_radius: break
            else: continue
            if L < a.length[0]: continue
            k = near(Track(p, a.half_width, closed=False), C[ho, :2], yaw[ho], a.half_width, 30).sum()
            if best is None or k - L > best[0]: best = (k - L, i, j, p, L, r)      # frames covered, less a little for sheer length
    if best is None: raise SystemExit("no stretch of the training drive is smooth enough for the car")
    _, i, j, p, L, r = best
    track = Track(p, a.half_width, closed=False); os.makedirs(a.out, exist_ok=True); track.save(os.path.join(a.out, "track.json"))
    use = ho & near(track, C[:, :2], yaw, a.half_width, 30)
    med = lambda v: round(float(np.median(v[tr])), 3)
    json.dump({"cameras": [dict(name="front", x=0.0, y=0.0, z=med(C[:, 2]), yaw_deg=0.0, pitch_deg=med(pitch), hfov_deg=60.0, width=128, height=96)]},
              open(os.path.join(a.out, "rig.json"), "w"), indent=1)
    c2w = np.tile(np.eye(4), (len(C), 1, 1)); c2w[:, :3, :3] = R; c2w[:, :3, 3] = C; np.save(os.path.join(a.out, "capture_cams.npy"), c2w[tr])
    model, w, h, q = m["cameras"][int(m["cam_id"][0])]; gl = c2w.copy(); gl[:, :3, 1:3] *= -1    # transforms.json uses OpenGL axes
    if str(model) not in ("1", "PINHOLE"): print(f"camera model {model} is not PINHOLE: heldout.json skipped, run again on the undistorted model")
    else: json.dump(dict(fl_x=q[0], fl_y=q[1], cx=q[2], cy=q[3], w=w, h=h,
                   frames=[dict(file_path=n, transform_matrix=M.tolist()) for n, M in zip(nm[use], gl[use])]), open(os.path.join(a.out, "heldout.json"), "w"))
    stats = dict(route_m=round(L, 2), min_turn_radius_m=round(float(r), 2), route_frames=[str(nm[tr][i]), str(nm[tr][j])],
                 camera_height_m=med(C[:, 2]), camera_tilt_deg=med(pitch), heldout_frames_on_route=int(use.sum()), heldout_frames=int(ho.sum()))
    json.dump(dict(name=os.path.basename(a.out.rstrip("/")), scale_preset="rc", scale=1.0, ground_z=0.0, vehicle=dict(max_speed=1.0), hf_min_splats=3, lane_margin_m=0.06, bg=[0, 0, 0], ply="scene.ply", T_world_from_ply=np.eye(4).tolist(),
                   scale_source="motion capture shipped with the dataset", source="TUM RGB-D freiburg2/pioneer (CC BY 4.0)", route=stats), open(os.path.join(a.out, "scene.json"), "w"), indent=1)
    print(json.dumps(stats))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    f, x = plt.subplots(figsize=(7, 7)); P = m["xyz"][(m["track_len"] >= 3) & (m["xyz"][:, 2] > .08) & (m["xyz"][:, 2] < 1.2)]
    x.plot(P[:, 0], P[:, 1], "k.", ms=.6); x.plot(*X.T, ".", c="tab:blue", ms=3, label="training drive"); x.plot(*C[ho, :2].T, ".", c="tab:orange", ms=3, label="held-out drive")
    x.quiver(*C[use, :2].T, np.cos(yaw[use]), np.sin(yaw[use]), color="tab:red", width=.003, label="held-out frames tested")
    for e in track.edges(): x.plot(*e.T, "g-", lw=1)
    x.set_xlim(-4, 4); x.set_ylim(-4, 4); x.set_aspect("equal"); x.legend(); f.savefig(os.path.join(a.out, "plan.png"), dpi=90)


if __name__ == "__main__":
    main()
