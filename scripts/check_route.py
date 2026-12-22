#!/usr/bin/env python3
"""Can the expert drive this scene at all? Physics only, no rendering; run it before training.

  python scripts/check_route.py --scene scenes/alameda

Prints laps, crashes and where any run ended; exits 1 when fewer laps than --need (a share) are completed.
Some starts are off-centre on purpose, so a narrow stretch can fail one of them.
"""
import argparse
import os
import sys

import _common  # noqa: F401
import numpy as np
import torch

import splatdrive.env as E
from splatdrive import Rig, Scene
from splatdrive.evaluate import run_eval


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True); ap.add_argument("--rig"); ap.add_argument("--episodes", type=int, default=10); ap.add_argument("--need", type=float, default=1.0); ap.add_argument("--friction", type=float, default=1.0)
    a = ap.parse_args(); sc = Scene.load(a.scene, "cpu"); torch.set_num_threads(1)
    E.render = lambda g, V, K, W, H, **k: (torch.zeros(len(V), H, W, 3), torch.zeros(len(V), H, W), torch.ones(len(V), H, W))
    r = a.rig or os.path.join(a.scene, "rig.json"); rig = Rig.load(r) if os.path.exists(r) else Rig.preset("front", 32, 24)
    summ, tj = run_eval(E.SplatDriveEnv(sc, rig, device="cpu", max_steps=2000, friction=a.friction), "expert", a.episodes)
    print(f"expert laps {summ['laps_completed']}/{summ['episodes']}  mean|lat| {100 * summ['mean_abs_lat_m']:.1f} cm")
    for d, t in zip(summ["episodes_detail"], tj):
        if not d["lap"]: print(f"  stopped at x {t[-1][0]:.2f} y {t[-1][1]:.2f} after {d['progress_m']} m, crashed {d['crashed']}")
    sys.exit(summ["laps_completed"] < a.need * summ["episodes"])


if __name__ == "__main__":
    main()
