#!/usr/bin/env python3
"""Make a reconstructed splat drivable: find gravity and the ground, fix metric scale,
and turn the recorded camera path into the car's route.

  python scripts/align_scene.py --ply results/hallway/point_cloud.ply --colmap data/hallway/sparse/0 \
      --cam-height 0.15 --half-width 0.6 --out scenes/hallway

Inputs (pick one pose source, in the SAME frame as the PLY):
  --colmap DIR        COLMAP model (images.txt or images.bin)
  --transforms FILE   nerfstudio transforms.json (+ --dataparser dataparser_transforms.json
                      when the PLY came from `ns-export gaussian-splat`, which writes in
                      nerfstudio's normalised frame)
How it works:
  1. up: plane through the camera centres (the rig was carried at a fixed height),
     sign from the cameras' own "down" axes; falls back to the down axes alone if the
     path is a straight line.
  2. ground: RANSAC plane through splat centres below the cameras, normal within 20 deg of up.
  3. scale: metres per unit = --cam-height / (camera-plane to ground-plane distance).
     Override with --scale if you measured it another way (ArUco marker, tape).
  4. route: camera centres (optionally only frames whose names start with --route-tags),
     time-ordered, smoothed, dropped onto the ground.
Writes scenes/<name>/{scene.json, track.json, capture_cams.npy} and links the PLY.
"""
import argparse
import json
import os
import shutil
import struct

import _common  # noqa: F401
import numpy as np

from splatdrive.gaussians import load_ply
from splatdrive.track import Track


# ---------------------------------------------------------------- pose readers
def qvec2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_colmap(path):
    """Returns names, c2w (N,4,4) OpenCV convention."""
    recs = []
    txt, binf = os.path.join(path, "images.txt"), os.path.join(path, "images.bin")
    if os.path.exists(txt):
        lines = [l for l in open(txt) if not l.startswith("#")]
        for i in range(0, len(lines), 2):
            el = lines[i].split()
            if len(el) < 10:
                continue
            q = np.array(list(map(float, el[1:5])))
            t = np.array(list(map(float, el[5:8])))
            recs.append((el[9], q, t))
    elif os.path.exists(binf):
        with open(binf, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            for _ in range(n):
                struct.unpack("<i", f.read(4))
                q = np.array(struct.unpack("<4d", f.read(32)))
                t = np.array(struct.unpack("<3d", f.read(24)))
                struct.unpack("<i", f.read(4))
                name = b""
                while (c := f.read(1)) != b"\x00":
                    name += c
                npts = struct.unpack("<Q", f.read(8))[0]
                f.read(24 * npts)
                recs.append((name.decode(), q, t))
    else:
        raise SystemExit(f"no images.txt / images.bin in {path}")
    recs.sort(key=lambda r: r[0])
    names, c2w = [], []
    for name, q, t in recs:
        R = qvec2rot(q)
        T = np.eye(4)
        T[:3, :3] = R.T
        T[:3, 3] = -R.T @ t
        names.append(name)
        c2w.append(T)
    return names, np.stack(c2w)


def read_transforms(path, dataparser=None):
    d = json.load(open(path))
    fr = sorted(d["frames"], key=lambda f: f["file_path"])
    names = [os.path.basename(f["file_path"]) for f in fr]
    c2w = np.stack([np.array(f["transform_matrix"], dtype=np.float64) for f in fr])
    c2w[:, :3, 1:3] *= -1  # OpenGL (x right, y up, z back) -> OpenCV (x right, y down, z forward)
    if d.get("applied_transform") is not None:  # nerfstudio may store poses pre-transformed
        pass
    if dataparser:
        dp = json.load(open(dataparser))
        T = np.eye(4)
        T[:3, :] = np.array(dp["transform"])
        s = float(dp["scale"])
        c2w = np.einsum("ij,njk->nik", T, c2w)
        c2w[:, :3, 3] *= s
    return names, c2w


# ---------------------------------------------------------------- geometry
def rot_a_to_b(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def estimate_up(C, R):
    down = R[:, :, 1].mean(0)  # OpenCV y axis = image down
    up_cam = -down / np.linalg.norm(down)
    X = C - C.mean(0)
    w, V = np.linalg.eigh(X.T @ X)
    n = V[:, 0]
    planar = w[1] > 0.02 * w[2] and w[0] < 0.2 * w[1]
    if n @ up_cam < 0:
        n = -n
    if planar and np.degrees(np.arccos(np.clip(n @ up_cam, -1, 1))) < 35:
        return n, "camera-path plane"
    return up_cam, "camera down-axes (path not planar enough)"


def ransac_ground(P, up, iters=400, thresh=None, max_tilt_deg=20, rng=None):
    rng = rng or np.random.default_rng(0)
    if thresh is None:
        ext = np.ptp(P @ np.linalg.svd(np.cov(P.T))[0][:, :2], axis=0).max()
        thresh = 0.004 * ext
    best, best_n, best_d = -1, up, None
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        if n @ up < 0:
            n = -n
        if np.degrees(np.arccos(np.clip(n @ up, -1, 1))) > max_tilt_deg:
            continue
        d = -n @ s[0]
        inl = np.abs(P @ n + d) < thresh
        if inl.sum() > best:
            best, best_n, best_d = int(inl.sum()), n, d
    inl = np.abs(P @ best_n + best_d) < thresh
    Q = P[inl]
    c = Q.mean(0)
    w, V = np.linalg.eigh((Q - c).T @ (Q - c))
    n = V[:, 0] if V[:, 0] @ up > 0 else -V[:, 0]
    return n, -n @ c, inl.mean()


def smooth_route(xy, win, closed=False):
    if win <= 1 or len(xy) < 3:
        return xy
    k = np.ones(win) / win
    pad = np.pad(xy, ((win // 2, win - 1 - win // 2), (0, 0)), mode="wrap" if closed else "edge")
    return np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(2)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--colmap")
    ap.add_argument("--transforms")
    ap.add_argument("--dataparser")
    ap.add_argument("--cam-height", type=float, required=True, help="camera lens height above the ground during capture (m)")
    ap.add_argument("--scale", type=float, default=None, help="metres per reconstruction unit (overrides the height method)")
    ap.add_argument("--half-width", type=float, default=0.5, help="half-width of the drivable corridor (m)")
    ap.add_argument("--width-from-passes", type=float, default=None, metavar="MARGIN",
                    help="vary the corridor along the route: half-width = how far your side passes went from the route "
                         "(within +-0.2 m of route length) + MARGIN m. For basements/hallways whose width changes.")
    ap.add_argument("--width-csv", default=None, help="CSV with columns s_m,half_width_m (tape-measured widths along the route)")
    ap.add_argument("--min-half-width", type=float, default=0.12)
    ap.add_argument("--route-tags", nargs="*", default=None, help="only frames whose file name starts with one of these")
    ap.add_argument("--closed", choices=["auto", "yes", "no"], default="auto")
    ap.add_argument("--smooth", type=int, default=9, help="moving-average window over frames")
    ap.add_argument("--preset", default="rc", choices=["rc", "car"])
    ap.add_argument("--crop-radius", type=float, default=None, help="drop Gaussians farther than this (m) from the route centroid")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if bool(a.colmap) == bool(a.transforms):
        raise SystemExit("give exactly one of --colmap / --transforms")
    names, c2w = read_colmap(a.colmap) if a.colmap else read_transforms(a.transforms, a.dataparser)
    C, R = c2w[:, :3, 3], c2w[:, :3, :3]
    g = load_ply(a.ply)
    P = g.means.numpy().astype(np.float64)
    op = g.opacities().numpy()

    lo, hi = np.quantile(P, 0.02, axis=0), np.quantile(P, 0.98, axis=0)
    inside = np.all((C > lo) & (C < hi), axis=1).mean()
    if inside < 0.5:
        print(f"WARNING: only {inside:.0%} of camera centres lie inside the splat's extent - the poses are probably "
              "in a different frame than the PLY (nerfstudio export? pass --dataparser; gsplat? disable world-space normalisation)")
    up, how = estimate_up(C, R)
    # candidate ground points: opaque splats below the cameras, near the camera path
    h_rel = (P - C.mean(0)) @ up
    dist_xy = np.min(np.linalg.norm((P[:, None, :] - C[None, ::max(1, len(C) // 200), :]) - ((P[:, None, :] - C[None, ::max(1, len(C) // 200), :]) @ up)[..., None] * up, axis=-1), axis=1) if len(P) < 400000 else None
    span = np.ptp(C, axis=0).max()
    mask = (h_rel < 0) & (op > 0.3)
    if dist_xy is not None:
        mask &= dist_xy < 0.25 * span + 1e-9
    cand = P[mask]
    if len(cand) > 60000:
        cand = cand[np.random.default_rng(0).choice(len(cand), 60000, replace=False)]
    n, d, frac = ransac_ground(cand, up)
    cam_h_units = float(np.median(C @ n + d))
    if cam_h_units <= 0:
        raise SystemExit("ground plane came out above the cameras - check the pose source / PLY frame")
    s = a.scale if a.scale else a.cam_height / cam_h_units

    Rw = rot_a_to_b(n, np.array([0.0, 0.0, 1.0]))
    # yaw: first principal travel direction -> +x (cosmetic)
    Cr = (C @ Rw.T)
    dxy = Cr[-1, :2] - Cr[0, :2] if np.linalg.norm(Cr[-1, :2] - Cr[0, :2]) > 0.1 * np.ptp(Cr[:, :2], 0).max() else Cr[min(5, len(Cr) - 1), :2] - Cr[0, :2]
    yaw = -np.arctan2(dxy[1], dxy[0])
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    Rtot = Rz @ Rw
    T = np.eye(4)
    T[:3, :3] = s * Rtot
    # ground at z=0, first camera above the origin
    p0 = C[0] - (C[0] @ n + d) * n
    T[:3, 3] = -s * Rtot @ p0
    c2w_world = np.einsum("ij,njk->nik", T, c2w)
    c2w_world[:, :3, :3] /= s

    sel = np.ones(len(names), bool) if not a.route_tags else np.array([any(nm.startswith(t) for t in a.route_tags) for nm in names])
    raw = c2w_world[sel, :2, 3]
    closed = (np.linalg.norm(raw[-1] - raw[0]) < 4 * a.half_width) if a.closed == "auto" else a.closed == "yes"
    xy = smooth_route(raw, a.smooth, closed)
    res = 0.02 if a.preset == "rc" else 0.1
    track = Track(xy, a.half_width, closed=closed, resample=res)
    width_note = "constant"
    if a.width_from_passes is not None or a.width_csv:
        sv = track.s[: len(track.xy)]
        if a.width_csv:
            arr = np.loadtxt(a.width_csv, delimiter=",", skiprows=1, ndmin=2)
            hw = np.interp(sv, arr[:, 0], arr[:, 1], period=track.length if closed else None)
            width_note = f"from {a.width_csv}"
        else:
            s_c, lat_c, _ = track.project(c2w_world[:, :2, 3])
            hw = np.full(len(sv), np.nan)
            for i, s0 in enumerate(sv):
                d = np.abs(track.ds(s0, s_c)) if closed else np.abs(s_c - s0)
                m = d < 0.2
                if m.any():
                    hw[i] = np.abs(lat_c[m]).max() + a.width_from_passes
            ok = ~np.isnan(hw)
            hw = np.interp(sv, sv[ok], hw[ok]) if ok.any() else np.full(len(sv), a.half_width)
            width_note = f"from side passes + {a.width_from_passes} m"
        hw = np.maximum(hw, a.min_half_width)
        track = Track(track.xy, hw, closed=closed, resample=res)

    os.makedirs(a.out, exist_ok=True)
    dst = os.path.join(a.out, "scene.ply")
    if os.path.abspath(a.ply) != os.path.abspath(dst):
        shutil.copy(a.ply, dst)
    meta = {"name": os.path.basename(a.out.rstrip("/")), "scale_preset": a.preset, "scale": 1.0, "ground_z": 0.0,
            "bg": [0.6, 0.6, 0.6], "source": a.ply, "T_world_from_ply": T.tolist(),
            "align": {"up_from": how, "ground_inlier_frac": round(float(frac), 3), "metres_per_unit": s,
                      "cam_height_units": cam_h_units, "n_cams": int(len(names)), "route_frames": int(sel.sum()),
                      "width": width_note, "half_width_min_max": [float(track.hw_v.min()), float(track.hw_v.max())]}}
    if a.crop_radius:
        meta["crop_radius"] = a.crop_radius
        meta["crop_center"] = [float(xy[:, 0].mean()), float(xy[:, 1].mean()), 0.0]
    json.dump(meta, open(os.path.join(a.out, "scene.json"), "w"), indent=2)
    track.save(os.path.join(a.out, "track.json"))
    np.save(os.path.join(a.out, "capture_cams.npy"), c2w_world)
    json.dump(names, open(os.path.join(a.out, "capture_names.json"), "w"))
    print(f"up from {how}; ground inliers {frac:.1%}; scale {s:.4f} m/unit; route {track.length:.2f} m "
          f"({'closed' if closed else 'open'}), {sel.sum()} frames, half-width {track.hw_v.min():.2f}-{track.hw_v.max():.2f} m "
          f"({width_note}) -> {a.out}")


if __name__ == "__main__":
    main()
