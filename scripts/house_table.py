#!/usr/bin/env python3
"""Join the eval_*.txt files of several training seeds into one table with Wilson intervals.

  python scripts/house_table.py --runs evals/s0 evals/s1 evals/s2 --out results/house/gen1.json
"""
import argparse, glob, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from splatdrive.evaluate import wilson  # noqa: E402

LINE = re.compile(r"^(\S+)\s+(expert|policy)_(\S+)\s+laps (\d+)/(\d+).*?mean\|lat\| ([\d.]+) cm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); T = {}
    for r in a.runs:
        for p in sorted(glob.glob(os.path.join(r, "eval_*.txt"))):
            for m in filter(None, map(LINE.match, open(p))): T.setdefault(f"{m[1]}/{m[2]}/{m[3]}", []).append((int(m[4]), int(m[5]), float(m[6])))
    o = {k: dict(laps=sum(x[0] for x in v), episodes=sum(x[1] for x in v), per_seed=[f"{x[0]}/{x[1]}" for x in v], wilson95=[round(c, 2) for c in wilson(sum(x[0] for x in v), sum(x[1] for x in v))], mean_abs_lat_cm=[x[2] for x in v]) for k, v in T.items()}
    json.dump(o, open(a.out, "w"), indent=1)
    for k, v in o.items(): print(f"{k:44s} {v['laps']}/{v['episodes']}  {v['wilson95']}  {v['per_seed']}  {v['mean_abs_lat_cm']}")


if __name__ == "__main__":
    main()
