"""Run any repo command on a Modal GPU (policy training, evaluation, demo renders).

usage: modal run --detach cloud/modal_run.py --cmd "python scripts/train_dagger.py --scene scenes/alameda --out /vol/runs/pol"
       add --cpu for work that needs no GPU, such as joining video frames

The repo is mounted at /root/repo; big files live on the `driving-sim` volume at /vol. Splats are too
large for git, so /vol/scenes/<name>/scene.ply is linked into scenes/<name>/ before the command starts.
"""
import modal

app = modal.App("camera-driving-sim-run")
vol = modal.Volume.from_name("driving-sim", create_if_missing=True)
W = "https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-linux_x86_64.whl"
SKIP = [".venv/**", ".git/**", "runs/**", "data/**", "out/**", "**/*.ply", "**/*.mp4", "**/__pycache__/**"]
image = (modal.Image.debian_slim(python_version="3.10").apt_install("libgl1", "libglib2.0-0", "ffmpeg")
         .pip_install("torch==2.4.1", "numpy<2", index_url="https://download.pytorch.org/whl/cu124")
         .pip_install("packaging", "typing_extensions", "ninja", "jaxtyping", "rich", "pillow", "imageio", "imageio-ffmpeg", "OpenEXR", "mujoco",
                      "gymnasium", "plyfile", "scipy", "matplotlib", "opencv-python-headless<4.12", "pytest")
         .run_commands(f"pip install --no-deps '{W}'")
         .add_local_dir(".", "/root/repo", ignore=SKIP))


@app.function(image=image, gpu="A10G", cpu=6, memory=24576, timeout=60 * 60, volumes={"/vol": vol})
def run(cmd: str): work(cmd)


@app.function(image=image, cpu=16, memory=32768, timeout=60 * 60, volumes={"/vol": vol})
def run_cpu(cmd: str): work(cmd)


def work(cmd):
    import glob, os, subprocess
    os.chdir("/root/repo"); os.environ["PYTHONUNBUFFERED"] = "1"
    for p in glob.glob("/vol/scenes/*/scene.ply"):
        d = f"scenes/{p.split('/')[3]}"; os.makedirs(d, exist_ok=True)
        if not os.path.exists(f"{d}/scene.ply"): os.symlink(p, f"{d}/scene.ply")
    try:
        subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")
    finally:
        vol.commit()
    print("RUN_OK")


@app.local_entrypoint()
def main(cmd: str, cpu: bool = False):
    (run_cpu if cpu else run).remote(cmd)
