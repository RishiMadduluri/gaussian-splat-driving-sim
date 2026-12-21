# Capture guide: phone video that makes a drivable splat

The splat can only show what a camera saw. The car's cameras sit ~15 cm off the floor
(RC car) and look sideways too, so capture **from where the car's cameras will be**.

## Gear ($0-30)
- 1 phone (any recent iPhone/Android), or better **3 phones / cheap cameras on one bar** in
  the same layout as the car rig (front + 65 deg left + 65 deg right). A cardboard box,
  skateboard or office chair at car-camera height is fine as a cart.
- Tape measure (camera height, corridor width), optional printed ArUco marker for scale checks.

## Settings
- 4K or 1080p, 30 fps, **lock exposure and focus** (iPhone: long-press to AE/AF lock;
  Android: pro mode). Exposure changes between frames show up as floaters and colour seams.
- Wide (1x) lens, not ultra-wide, unless you plan to use gsplat's 3DGUT fisheye path.
- Stabilisation on is fine; avoid digital zoom.

## Passes (one video file per pass; name the files, the names become pass tags)
1. `center.mov` - drive the route at car-camera height along the centre line, slowly (~0.5 m/s).
2. `left1.mov`, `right1.mov` - same route offset ~1/3 of the half-width to each side.
3. `left2.mov`, `right2.mov` - offset ~2/3 of the half-width. Hold these two out for `novel_view_eval.py`.
4. `bends.mov` - at each bend, stop and rotate the camera slowly ±60 deg (side views).
5. `reverse.mov` - centre line in the opposite direction (gives rear-facing views for a 4-cam rig).
6. Optional `high.mov` - walking height, for better global COLMAP registration.

Basement / changing width: make passes 2-3 hug the walls on each side (as close as the cart
allows) so the alignment can measure the corridor width along the route
(`--width-from-passes`). Film the held-out passes with a lens at least as wide as the car
camera's field of view (the 0.5x lens on iPhones), so `real_frame_policy_test.py` can fill
the whole rig image. Keep one held-out pass as a "recovery" path that drifts toward a wall
and back: that is where a policy shows whether it learned to recover.

Rules: overlap is everything (no fast turns, no pointing at blank walls for long), keep
people out of frame or expect ghosts, keep the light constant (indoor at night is easiest),
3-8 minutes total is plenty for a hallway loop.

## Then
```
bash scripts/reconstruct.sh hallway "capture/hallway/*.mov" 0.15 0.6
# ROUTE_TAGS=center to build the route from the centre pass only
```
Hold-out experiment: train on center/left1/right1/bends, evaluate on left2/right2
(see docs/MILESTONE_PROMPTS.md, M3).
