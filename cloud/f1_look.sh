#!/bin/bash
# Rebuild the three unseen circuits with the final look. usage: bash cloud/f1_look.sh
b() { d=/vol/f1/${1,,}; python scripts/make_f1_scene.py --circuit $1 --seed $2 --kerb $3 --out $d --preview $d.jpg && python scripts/check_route.py --scene $d --episodes 6 --need 0.8; }
r=0; b Austin 11 blue & p1=$!; b Spa 12 yellow & p2=$!; b SaoPaulo 13 red & p3=$!; for p in $p1 $p2 $p3; do wait $p || r=1; done; exit $r
