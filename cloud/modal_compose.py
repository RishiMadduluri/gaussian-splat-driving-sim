"""Join rendered frames into the demo video on a CPU machine next to the data.

usage: modal run --detach cloud/modal_compose.py --job house_b --swap hero=house_h
--swap takes one shot's frames from another job. Reads /vol/demo/<job>, writes /vol/demo/<job>/main.mp4 and sheet.png.
"""
import modal

app = modal.App("camera-driving-sim-compose")
vol = modal.Volume.from_name("driving-sim", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12").apt_install("ffmpeg", "libgl1", "libglib2.0-0")
         .pip_install("numpy", "scipy", "opencv-python-headless", "OpenEXR", "pillow", "torch==2.7.1", extra_index_url="https://download.pytorch.org/whl/cpu")
         .add_local_dir(".", "/root/repo", ignore=[".venv", ".git", "results", "**/*.ply", "runs", "**/__pycache__"]))


@app.function(image=image, cpu=16, memory=32768, timeout=50 * 60, volumes={"/vol": vol})
def compose(job: str, swap: str, sheet: int):
    import json, os, shutil, subprocess
    from concurrent.futures import ThreadPoolExecutor
    src, d = f"/vol/demo/{job}", "/tmp/d"; os.makedirs(d); S = json.load(open(f"{src}/shots.json")); F = S["frames"]
    parts = dict(p.split("=") for p in swap.split(",") if p); alt = {k: json.load(open(f"/vol/demo/{v}/shots.json"))["frames"] for k, v in parts.items()}
    for x in ("rgb", "depth", "car"): os.makedirs(f"{d}/{x}")
    miss, copy, have = [], [], {}
    for i, f in enumerate(F):
        j, s = (f["i"], f"/vol/demo/{parts[f['shot']]}") if f["shot"] in parts else (i, src)
        if f["shot"] in parts: F[i] = alt[f["shot"]][j]
        for x, e in (("rgb", "jpg"), ("depth", "npz"), ("car", "exr")):
            p = f"{s}/{x}/{j:05d}.{e}"
            if j in have.setdefault((s, x), {int(n[:5]) for n in os.listdir(f"{s}/{x}")}): copy.append((p, f"{d}/{x}/{i:05d}.{e}"))
            elif x != "car" or F[i].get("car"): miss.append(p)
    with ThreadPoolExecutor(48) as ex: list(ex.map(lambda c: shutil.copy(*c), copy))
    print("missing frames:", len(miss), miss[:4]); json.dump(S, open(f"{d}/shots.json", "w")); os.chdir("/root/repo")
    base = ["python", "demo/compose.py", "--dir", d, "--rec", f"{src}/rec.npz", "--scene", "scenes/alameda", "--facts", "demo/facts_house.json"]
    subprocess.run([*base, "--every", str(sheet), "--out", f"{src}/sheet.png"], check=True)
    if not miss: subprocess.run([*base, "--jobs", "15", "--out", f"{src}/main.mp4"], check=True)
    vol.commit(); print("COMPOSE_ALL_OK" if not miss else "SHEET_ONLY")


@app.local_entrypoint()
def main(job: str, swap: str = "", sheet: int = 70):
    compose.remote(job, swap, sheet)
