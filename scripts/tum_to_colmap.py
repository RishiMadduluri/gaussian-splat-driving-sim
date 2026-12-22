"""TUM RGB-D robot drives -> one metric COLMAP model (z up), with whole drives held out.

usage: python scripts/tum_to_colmap.py <raw_dir> <out> --train slam slam2 --holdout slam3 [--fps 2]

COLMAP computes the camera poses from the images alone. The motion-capture path that ships
with the data is used for two things only: to skip matching frames that were nowhere near each
other, and to put the finished model in metres. colmap_vs_mocap in poses.json is what remains
after that one similarity fit, so it measures how accurate the image-only poses are.
"""
import argparse, json, os
from pathlib import Path

import numpy as np
import pycolmap
from PIL import Image


def sharpness(p):
    g = np.asarray(Image.open(p).convert("L"), np.float32)
    return (4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]).var()


def umeyama(a, b):
    ma, mb = a.mean(0), b.mean(0)
    U, D, Vt = np.linalg.svd((b - mb).T @ (a - ma) / len(a))
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / ((a - ma) ** 2).sum(1).mean()
    return s, R, mb - s * R @ ma


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--train", nargs="+", required=True); ap.add_argument("--holdout", nargs="*", default=[])
    ap.add_argument("--fps", type=float, default=2)
    ap.add_argument("--radius", type=float, default=4.0, help="match frames closer than this, in metres")
    ap.add_argument("--neighbors", type=int, default=40, help="match each frame with at most this many others, nearest first")
    ap.add_argument("--max-frames", type=int, default=None, help="per drive, for quick tests")
    a = ap.parse_args()
    img = a.out / "images"; img.mkdir(parents=True)  # stops if the folder exists
    pos, fwd = {}, {}
    for tag, seqs in (("train", a.train), ("hold", a.holdout)):
        for k, s in enumerate(seqs, 1):
            d = a.raw / f"rgbd_dataset_freiburg2_pioneer_{s}"
            gt = np.loadtxt(d / "groundtruth.txt")
            fr = sorted((float(p.stem), p) for p in (d / "rgb").glob("*.png"))
            slots = {}
            for t, p in fr:
                j = np.abs(gt[:, 0] - t).argmin()
                if abs(gt[j, 0] - t) < 0.02:  # frames without a nearby mocap sample are skipped
                    slots.setdefault(int((t - fr[0][0]) * a.fps), []).append((t, p, gt[j]))
            keep = [max(v[::3], key=lambda x: sharpness(x[1])) for _, v in sorted(slots.items())][: a.max_frames]
            for n, (t, p, g) in enumerate(keep, 1):
                name = f"{tag}{k}_{n:04d}.png"; os.symlink(p.resolve(), img / name)
                x, y, z, w = g[4:8]
                pos[name] = g[1:4]; fwd[name] = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
            print(f"{s}: {len(fr)} frames, {len(keep)} kept as {tag}{k}_*", flush=True)
    names = sorted(pos); P = np.stack([pos[n] for n in names]); F = np.stack([fwd[n] for n in names])
    near = (np.linalg.norm(P[:, None] - P[None], axis=2) < a.radius) & (F @ F.T > 0.5)
    cost = np.linalg.norm(P[:, None] - P[None], axis=2) / a.radius + 2 * (1 - F @ F.T) + 9 * ~near
    rank = cost.argsort(1).argsort(1) <= a.neighbors          # rank 0 is the frame itself
    near &= rank | rank.T
    pairs = [(names[i], names[j]) for i, j in zip(*np.nonzero(np.triu(near, 1)))]
    (a.out / "pairs.txt").write_text("\n".join(" ".join(p) for p in pairs))
    print(f"{len(names)} frames, {len(pairs)} of {len(names) * (len(names) - 1) // 2} pairs to match", flush=True)

    db = a.out / "database.db"
    pycolmap.extract_features(db, img, camera_mode=pycolmap.CameraMode.SINGLE, device=pycolmap.Device.cpu)
    opt = pycolmap.ImportedPairingOptions(); opt.match_list_path = str(a.out / "pairs.txt")
    pycolmap.match_image_pairs(db, pairing_options=opt, device=pycolmap.Device.cpu)
    tmp = a.out / "sfm"; tmp.mkdir()
    recs = pycolmap.incremental_mapping(db, img, tmp)
    r = max(recs.values(), key=lambda m: m.num_reg_images())
    ims = {i.name: i for i in r.images.values() if i.has_pose}
    reg = sorted(ims)
    C = np.stack([ims[n].projection_center() for n in reg]); G = np.stack([pos[n] for n in reg])
    ok = np.ones(len(C), bool)
    for _ in range(10):
        s, R, t = umeyama(C[ok], G[ok]); e = np.linalg.norm(s * C @ R.T + t - G, axis=1)
        ok = e < max(3 * np.median(e), 0.03)
    r.transform(pycolmap.Sim3d(s, pycolmap.Rotation3d(R), t))
    (a.out / "sparse/0").mkdir(parents=True); r.write(a.out / "sparse/0")
    rep = dict(source="TUM RGB-D freiburg2 pioneer (CC BY 4.0)", train=a.train, holdout=a.holdout,
               models=sorted((m.num_reg_images() for m in recs.values()), reverse=True),
               points=r.num_points3D(), reproj_px=round(r.compute_mean_reprojection_error(), 2),
               registered={p: [sum(n in ims for n in names if n.startswith(p + "_")), sum(n.startswith(p + "_") for n in names)]
                           for p in sorted({n.split("_")[0] for n in names})},
               colmap_vs_mocap={p: dict(median_cm=round(100 * float(np.median(q)), 1), p90_cm=round(100 * float(np.percentile(q, 90)), 1))
                                for p in sorted({n.split("_")[0] for n in reg})
                                for q in [e[[n.startswith(p + "_") for n in reg]]]})
    (a.out / "poses.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1)); print("POSES_OK")


if __name__ == "__main__":
    main()
