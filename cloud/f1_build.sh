#!/bin/bash
# Build the nine circuit scenes on the cloud volume and check that the expert can drive each. usage: bash cloud/f1_build.sh
mkdir -p /vol/f1; r=0; P=()
b() { d=/vol/f1/${1,,}; python scripts/make_f1_scene.py --circuit $1 --seed $2 --kerb $3 --out $d --preview $d.jpg && python scripts/check_route.py --scene $d --episodes 6 --need 0.8; }
i=0; for c in "Austin 11 blue" "Spa 12 yellow" "SaoPaulo 13 red" "Silverstone 1 red" "Monza 2 green" "Spielberg 3 red" "Catalunya 4 yellow" "Melbourne 5 blue" "Budapest 6 green"; do
  b $c > /tmp/$i.log 2>&1 & P+=($!); i=$((i+1)); [ $((i % 3)) = 0 ] && { for p in ${P[@]}; do wait $p || r=1; done; P=(); }; done
grep -hE "lap_m|Gaussians|laps|stopped|Error" /tmp/?.log; exit $r
