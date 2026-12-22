"""Render the demo car's frames with Blender Cycles (OptiX) on several GPUs at once.

usage: modal volume put driving-sim shots.json /demo/full/shots.json   (and assets/CarConcept.glb to /demo/)
       modal run --detach cloud/modal_blender.py --job full --workers 4
Reads /vol/demo/<job>/shots.json and env/*.hdr (from demo/render_splat.py), writes /vol/demo/<job>/car/*.exr.
Finished frames are skipped, so a rerun only fills gaps.
"""
import json

import modal

app = modal.App("camera-driving-sim-blender")
vol = modal.Volume.from_name("driving-sim", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.13")
         .apt_install("libxrender1", "libxi6", "libxkbcommon0", "libxxf86vm1", "libxfixes3", "libgl1", "libegl1", "libsm6", "libice6", "libgomp1", "libxext6", "libx11-6")
         .pip_install("bpy==5.3.1", "numpy")
         .add_local_file("demo/blender_car.py", "/root/blender_car.py"))


@app.function(image=image, gpu="A10G", cpu=4, memory=16384, timeout=60 * 60, volumes={"/vol": vol})
def chunk(job: str, a: int, b: int):
    import subprocess
    d = f"/vol/demo/{job}"
    try:
        subprocess.run(f"set -o pipefail; cd {d} && python -u /root/blender_car.py -- shots.json /vol/demo/CarConcept.glb car {a} {b} 2>&1 | grep -E 'CAR|FRAME|OK|Error|error|DEVICE'",
                       shell=True, check=True, executable="/bin/bash")
        import os
        want = json.load(open(f"{d}/shots.json"))["frames"][a:b]; miss = [a + i for i, f in enumerate(want) if f.get("car") and not os.path.exists(f"{d}/car/{a + i:05d}.exr")]
        print("CHUNK", a, b, "without a car image (off screen or failed):", len(miss), miss[:5])
    finally:
        vol.commit()


@app.function(image=image, volumes={"/vol": vol})
def count(job: str):
    return len(json.load(open(f"/vol/demo/{job}/shots.json"))["frames"])


@app.local_entrypoint()
def main(job: str, workers: int = 4, first: int = 0, last: int = 0):
    n = last or count.remote(job); k = max(1, -(-(n - first) // workers))
    list(chunk.starmap([(job, i, min(n, i + k)) for i in range(first, n, k)])); print("BLENDER_ALL_OK")
