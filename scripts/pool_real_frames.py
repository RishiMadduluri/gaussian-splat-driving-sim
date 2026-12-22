#!/usr/bin/env python3
"""Pool the real-frame steering test over held-out drives and training seeds.

  python scripts/pool_real_frames.py --drives "results/real_robot/seed*_real_frame_test.csv" "results/real_robot/drive2_seed*_real_frame_test.csv" --out results/real_robot/pooled.json

Seeds see the same photos, so they are averaged frame by frame first; blocks of 20 neighbouring frames are then the
independent samples of the 95% t-interval. Angles are in degrees (full lock is --max-steer).
"""
import argparse, csv, glob, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def pool(drives, block=20):
    """drives: one array (seeds, frames) per drive. Mean and 95% interval of the per-frame average."""
    from scipy.stats import t
    f = [np.mean(d, 0) for d in drives]; b = np.array([x.mean() for d in f for x in np.array_split(d, max(1, round(len(d) / block)))])
    m = float(np.concatenate(f).mean()); h = float(t.ppf(0.975, len(b) - 1) * b.std(ddof=1) / np.sqrt(len(b))); return dict(mean=round(m, 2), ci95=[round(m - h, 2), round(m + h, 2)], blocks=len(b))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drives", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--max-steer", type=float, default=25.0)
    a = ap.parse_args(); D = []
    for g in a.drives:
        rows = [list(csv.DictReader(open(p))) for p in sorted(glob.glob(g))]; D.append({k: np.array([[float(r["steer_" + k]) for r in s] for s in rows]) * a.max_steer for k in ("expert", "real", "render")})
    err = [np.abs(d["real"] - d["expert"]) for d in D]; const = [np.abs(d["expert"] - np.median(d["expert"], 1, keepdims=True)) for d in D]
    o = dict(frames=[e.shape[1] for e in err], seeds=[e.shape[0] for e in err], per_drive_real_error=[round(float(e.mean()), 2) for e in err], per_drive_constant_error=[round(float(c.mean()), 2) for c in const],
             real_vs_expert=pool(err), render_vs_expert=pool([np.abs(d["render"] - d["expert"]) for d in D]), real_vs_render=pool([np.abs(d["real"] - d["render"]) for d in D]), constant_vs_expert=pool(const), gain_over_constant=pool([c - e for c, e in zip(const, err)]))
    json.dump(o, open(a.out, "w"), indent=1); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    main()
