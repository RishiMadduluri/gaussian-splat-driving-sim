"""Render the demo car (RGBA + depth) for a list of camera and car poses, lit by the splat itself.

usage: blender -b --factory-startup -P demo/blender_car.py -- shots.json car.glb out_dir [start end]

shots.json: {"width","height","samples","rig":[{x,y,z,yaw_deg}], "frames":[{"c2w":4x4 OpenCV world metres,
"fy": pixels, "car":[x,y,yaw], "steer": rad, "roll": wheel angle rad, "env": equirect image path}]}
World frame: metres, z up, floor at z=0. The car's origin is under its rear axle, as in the simulator.
Car model: "Car Concept" by Eric Chadwick / Darmstadt Graphics Group, CC BY 4.0 (Khronos glTF sample assets).
"""
import json, math, os, sys
import bpy
from mathutils import Euler, Matrix, Vector

args = sys.argv[sys.argv.index("--") + 1:]
shots, glb, out = json.load(open(args[0])), args[1], args[2]
F = shots["frames"]; a, b = (int(args[3]), int(args[4])) if len(args) > 4 else (0, len(F))
os.makedirs(out, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=glb)
D = bpy.data.objects
bpy.context.view_layer.update()


def center(o):
    P = [o.matrix_world @ Vector(c) for c in o.bound_box]
    return sum(P, Vector()) / 8, P


wheels = {}
for k in ("FrontL", "FrontR", "RearL", "RearR"):
    rim = [o for o in D if o.type == "MESH" and o.name.startswith(f"Wheel{k}") and "Pad" not in o.name]
    P = [p for o in rim for p in center(o)[1]]
    lo, hi = (Vector([f(p[i] for p in P) for i in range(3)]) for f in (min, max))
    wheels[k] = dict(parts=rim, pads=[o for o in D if o.name.startswith(f"Wheel{k}") and "Pad" in o.name],
                     c=(lo + hi) / 2, r=(hi.z - lo.z) / 2)
base = abs(wheels["FrontL"]["c"].y - wheels["RearL"]["c"].y)
S = shots.get("wheelbase", 0.26) / base
ground = min(w["c"].z - w["r"] for w in wheels.values())
rear = (wheels["RearL"]["c"] + wheels["RearR"]["c"]) / 2
print("CAR wheelbase", round(base, 3), "scale", round(S, 4), "wheel radius m", round(wheels["RearL"]["r"] * S, 4))

# car (model units, nose along -Y) -> body frame (x forward, y left, origin on the floor under the rear axle)
car = bpy.data.objects.new("CAR", None); s.collection.objects.link(car)
fit = bpy.data.objects.new("FIT", None); s.collection.objects.link(fit); fit.parent = car
fit.matrix_local = Matrix.Scale(S, 4) @ Matrix.Rotation(math.pi / 2, 4, "Z") @ Matrix.Translation((-rear.x, -rear.y, -ground))
for o in [o for o in D if o.parent is None and o not in (car, fit)]:
    m = o.matrix_world.copy(); o.parent = fit; o.matrix_parent_inverse = Matrix(); o.matrix_basis = m
for k, w in wheels.items():
    steer = bpy.data.objects.new(k + "_steer", None); s.collection.objects.link(steer)
    steer.parent = fit; steer.location = w["c"]
    spin = bpy.data.objects.new(k + "_spin", None); s.collection.objects.link(spin); spin.parent = steer
    for o in w["parts"] + w["pads"]:
        m = o.matrix_world.copy(); o.parent = steer if o in w["pads"] else spin
        o.matrix_parent_inverse = Matrix(); o.matrix_basis = Matrix.Translation(-w["c"]) @ m
    w["steer"], w["spin"] = steer, spin


def mat(name, color, rough, metal=0.0, emit=None):
    m = bpy.data.materials.new(name); m.use_nodes = True; p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*color, 1); p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    if emit: p.inputs["Emission Color"].default_value = (*emit, 1); p.inputs["Emission Strength"].default_value = 3
    return m


def add(kind, mtl, loc, scale, rot=(0, 0, 0), **kw):
    getattr(bpy.ops.mesh, f"primitive_{kind}_add")(**kw); o = bpy.context.object
    o.parent = car; o.location, o.scale, o.rotation_euler = loc, scale, rot; o.data.materials.append(mtl)
    if kind == "cube":
        m = o.modifiers.new("b", "BEVEL"); m.width = 0.25; m.segments = 4
    for p in o.data.polygons: p.use_smooth = True
    return o


# roof pod: one small camera at each pose the policy really sees from
black, lens = mat("pod", (0.012, 0.012, 0.014), 0.35), mat("lens", (0.01, 0.012, 0.03), 0.03, 0.6)
ring = mat("ring", (0.0, 0.5, 0.6), 0.3, emit=(0.0, 0.75, 1.0))
rig = shots["rig"]
if rig:
    cx = sum(c["x"] for c in rig) / len(rig); z = rig[0]["z"]
    add("cube", black, (cx - 0.012, 0, z - 0.0155), (0.026, 0.044, 0.004), size=2)
    roof = 0.104; add("cylinder", black, (cx - 0.012, 0, (z - 0.018 + roof) / 2), (0.007, 0.007, max(0.002, (z - 0.018 - roof) / 2 + 0.004)), radius=1, depth=2)
    for c in rig:
        y = math.radians(c["yaw_deg"]); d = Vector((math.cos(y), math.sin(y), 0)); p = Vector((c["x"], c["y"], c["z"]))
        r = (0, math.pi / 2, y)
        add("cube", black, p - d * 0.012, (0.009, 0.011, 0.011), (0, 0, y), size=2)
        add("cylinder", ring, p - d * 0.0030, (0.0085, 0.0085, 0.0012), r, radius=1, depth=2, vertices=48)
        add("cylinder", lens, p - d * 0.0020, (0.0070, 0.0070, 0.0016), r, radius=1, depth=2, vertices=48)

# floor: catches the car's shadow and a soft reflection, everything else stays transparent
bpy.ops.mesh.primitive_plane_add(size=6); floor = bpy.context.object
fm = mat("floor", shots.get("floor_color", (0.42, 0.27, 0.15)), shots.get("floor_rough", 0.32)); floor.data.materials.append(fm)
floor.is_shadow_catcher = True

w = bpy.data.worlds.new("w"); s.world = w; w.use_nodes = True; nt = w.node_tree
env = nt.nodes.new("ShaderNodeTexEnvironment"); bg = nt.nodes["Background"]; nt.links.new(env.outputs[0], bg.inputs[0])
bg.inputs[1].default_value = shots.get("env_strength", 1.0)

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); s.collection.objects.link(cam); s.camera = cam
cam.data.sensor_fit = "VERTICAL"; cam.data.sensor_height = 24; cam.data.clip_start, cam.data.clip_end = 0.01, 200
s.render.engine = "CYCLES"; s.cycles.samples = shots.get("samples", 64); s.cycles.use_denoising = True
s.cycles.max_bounces = 6; s.render.use_persistent_data = True; s.render.film_transparent = True
s.view_settings.view_transform = "Standard"
p = bpy.context.preferences.addons["cycles"].preferences
for t in ("OPTIX", "METAL", "CUDA"):
    try:
        p.compute_device_type = t; p.get_devices()
        if not any(d.type == t for d in p.devices): continue
        for d in p.devices: d.use = d.type == t
        s.cycles.device = "GPU"; print("DEVICE", t, [d.name for d in p.devices if d.use]); break
    except TypeError:
        continue
s.render.resolution_x, s.render.resolution_y = shots["width"], shots["height"]
vl = s.view_layers[0]; vl.use_pass_z = True
im = s.render.image_settings
if hasattr(im, "media_type"): im.media_type = "MULTI_LAYER_IMAGE"
im.file_format = "OPEN_EXR_MULTILAYER"; im.color_depth = "16"; im.exr_codec = "DWAA" if shots.get("lossy", True) else "ZIP"

# the plate carries a Khronos logo, which the model's licence leaves out: paint it plain
for o in D:
    if o.type == "MESH":
        for sl in o.material_slots:
            if sl.material and sl.material.name.startswith("License"): sl.material = black


def border(shadow=0.35):
    """Only render the part of the frame that the car and its shadow can touch."""
    from bpy_extras.object_utils import world_to_camera_view
    bpy.context.view_layer.update()
    L, W2 = 0.26 * 1.6, 0.12; P = []
    for X in (-0.12 - shadow, L - 0.05 + shadow):
        for Y in (-W2 - shadow, W2 + shadow):
            P.append(car.matrix_world @ Vector((X, Y, 0)))
    for X in (-0.12, L):
        for Y in (-W2, W2): P.append(car.matrix_world @ Vector((X, Y, 0.19)))
    q = [world_to_camera_view(s, cam, v) for v in P]
    if min(v.z for v in q) < 0.05: return 0, 1, 0, 1           # part of it is beside the lens
    x0, x1, y0, y1 = min(v.x for v in q), max(v.x for v in q), min(v.y for v in q), max(v.y for v in q)
    return max(0, x0), min(1, x1), max(0, y0), min(1, y1)


CV = Matrix(((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))
last = None
for i in range(a, b):
    path = os.path.join(out, f"{i:05d}.exr")
    if os.path.exists(path): continue
    f = F[i]
    if not f.get("car"): continue          # a shot of the empty scene
    cam.matrix_world = Matrix(f["c2w"]) @ CV
    cam.data.lens = f["fy"] * 24 / shots["height"]
    x, y, yaw = f["car"]
    car.location = (x, y, 0); car.rotation_euler = (0, 0, yaw); floor.location = (x, y, 0)
    for k, wh in wheels.items():
        wh["steer"].rotation_euler = (0, 0, f["steer"] if k.startswith("Front") else 0)
        wh["spin"].rotation_euler = (f["roll"], 0, 0)
    if not f.get("env") and os.path.exists(f"env/{i:05d}.hdr"): f["env"] = f"env/{i:05d}.hdr"      # from render_splat.py
    if f.get("env") and f["env"] != last:
        old = env.image; env.image = bpy.data.images.load(f["env"]); last = f["env"]
        if old: bpy.data.images.remove(old)
    r = s.render; r.use_border = True; r.use_crop_to_border = False
    x0, x1, y0, y1 = border()
    if x1 - x0 < 0.002 or y1 - y0 < 0.002: print("FRAME", i, "off screen", flush=True); continue
    r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = x0, x1, y0, y1
    s.render.filepath = path; bpy.ops.render.render(write_still=True)
    print("FRAME", i, flush=True)
print("BLENDER_OK")
