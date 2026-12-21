#!/usr/bin/env bash
# Phone/camera video -> posed images -> Gaussian splat (PLY) -> drivable scene.
#
#   bash scripts/reconstruct.sh hallway "capture/hallway/*.mov" 0.15 0.6
#      args: <scene-name> "<video glob>" <camera-height-m> <corridor-half-width-m>
#
# Route A (default, CUDA: 2070 Super / HPC3 / cloud): nerfstudio = COLMAP poses + splatfacto (gsplat inside).
# Route B (Mac, no CUDA): COLMAP via ns-process-data on CPU, then train in Brush (GUI/CLI, Metal), export PLY,
#          then run the align step at the bottom by hand with --colmap.
# Every external flag here was written from the tools' docs as of Dec 2026; if one errors, run the
# tool with --help and fix it here (Claude Code: see docs/MILESTONE_PROMPTS.md, M2).
set -euo pipefail
NAME=${1:?scene name}; VIDEOS=${2:?video glob}; CAM_H=${3:?camera height in m}; HALF_W=${4:-0.5}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA=$ROOT/data/$NAME
mkdir -p "$DATA"

echo "== 1. frames (sharpest frame per window, names keep the pass tag)"
python "$ROOT/scripts/extract_frames.py" --videos $VIDEOS --out "$DATA/raw_images" --fps "${FPS:-3}" --max-side "${MAX_SIDE:-1600}"

echo "== 2. camera poses with COLMAP (sequential matching suits video; use exhaustive if passes cross a lot)"
ns-process-data images --data "$DATA/raw_images" --output-dir "$DATA" \
    --matching-method "${MATCHING:-sequential}" --camera-type "${CAMERA_TYPE:-perspective}" --num-downscales 2

echo "== 3. train the splat (splatfacto ~30k steps; 2070 Super: keep images <=1600 px, use --pipeline.datamanager.cache-images cpu)"
ns-train "${METHOD:-splatfacto}" --data "$DATA" --output-dir "$ROOT/outputs" --viewer.quit-on-train-completion True \
    --pipeline.datamanager.cache-images cpu nerfstudio-data --downscale-factor "${DOWNSCALE:-2}"
CFG=$(ls -td "$ROOT"/outputs/"$NAME"/*/*/config.yml | head -1)
RUN_DIR=$(dirname "$CFG")

echo "== 4. export PLY (writes in nerfstudio's normalised frame -> pass dataparser_transforms.json below)"
ns-export gaussian-splat --load-config "$CFG" --output-dir "$RUN_DIR/export"

echo "== 5. align: gravity, ground plane, metric scale, route"
python "$ROOT/scripts/align_scene.py" --ply "$RUN_DIR/export/splat.ply" \
    --transforms "$DATA/transforms.json" --dataparser "$RUN_DIR/dataparser_transforms.json" \
    --cam-height "$CAM_H" --half-width "$HALF_W" ${ROUTE_TAGS:+--route-tags $ROUTE_TAGS} --out "$ROOT/scenes/$NAME"

echo "== 6. sanity renders: drive the route and 3 lateral offsets"
python "$ROOT/scripts/render_views.py" --scene "$ROOT/scenes/$NAME" --offsets "-$HALF_W" 0 "$HALF_W" --step 0.1 --out "$ROOT/out/$NAME/views"
echo "done -> scenes/$NAME ; open out/$NAME/views/*.mp4"
