#!/bin/bash
# Quick end-to-end check on a GPU: tests, car-height views, a tiny training run. Usage: bash cloud/smoke.sh scenes/alameda /vol/smoke
S=$1; O=$2; mkdir -p "$O"
python -m pytest -q tests > "$O/pytest.txt" 2>&1 & a=$!
python scripts/render_views.py --scene "$S" --rig "$S/rig.json" --res 320x240 --step 1.5 --offsets 0 --device cuda --out "$O/views" > "$O/views.txt" 2>&1 & b=$!
( time python scripts/train_dagger.py --scene "$S" --rig "$S/rig.json" --res 128x96 --iters 1 --episodes 2 --steps 300 --epochs 2 --eval-episodes 2 --shift-episodes 1 --device cuda --out "$O/dagger" ) > "$O/dagger.txt" 2>&1 & c=$!
r=0; for p in $a $b $c; do wait $p || r=1; done
for f in pytest views dagger; do echo "== $f"; tail -n 14 "$O/$f.txt"; done; exit $r
