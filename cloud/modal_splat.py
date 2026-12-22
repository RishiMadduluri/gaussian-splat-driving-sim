"""Train a splat on a Modal GPU from an openly licensed Zip-NeRF scene (CC BY 4.0).

usage: modal run --detach cloud/modal_splat.py --scene alameda
then:  modal volume get driving-sim /runs/alameda out/
"""
import modal

app = modal.App("camera-driving-sim")
vol = modal.Volume.from_name("driving-sim", create_if_missing=True)
W = "https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-linux_x86_64.whl"
image = (modal.Image.debian_slim(python_version="3.10").apt_install("wget", "unzip", "libgl1", "libglib2.0-0")
         .pip_install("torch==2.4.1", "numpy<2", index_url="https://download.pytorch.org/whl/cu124")
         .pip_install("packaging", "typing_extensions", "ninja", "jaxtyping", "rich", "pillow", "pycolmap", "imageio", "imageio-ffmpeg")
         .pip_install("transformers==4.46.3")
         .run_commands(f"pip install --no-deps '{W}'")
         .add_local_file("scripts/train_splat.py", "/root/train_splat.py")
         .add_local_dir("scenes", "/root/scenes", ignore=["**/*.ply", "**/*.npy", "**/*.png"]))


FETCH = """set -e; cd /tmp; T=/vol/data/{0}.tar; mkdir -p /vol/data
if [ -f $T ]; then tar xf $T; else
wget -q https://storage.googleapis.com/gresearch/refraw360/zipnerf-undistorted/{0}.zip
unzip -q {0}.zip '{0}/images_2/*' '{0}/sparse/*'; rm {0}.zip; tar cf $T.part {0}; mv $T.part $T; fi
ls {0}/images_2 | wc -l"""


@app.function(image=image, gpu="A10G", cpu=8, memory=32768, timeout=90 * 60, volumes={"/vol": vol})
def train(scene: str, runs: list[list[str]]):
    """Each run is [name, flags]; all runs share one download."""
    import subprocess
    sh = lambda c: subprocess.run(c, shell=True, check=True, executable="/bin/bash")
    sh(FETCH.format(scene))
    vol.commit()
    for name, flags in runs:
        try:
            sh(f"python -u /root/train_splat.py /tmp/{scene} /vol/runs/{name} --images images_2 {flags}")
        finally:
            vol.commit()


@app.local_entrypoint()
def main(scene: str = "alameda", flags: str = "--mcmc --max-splats 3000000 --steps 30000 --selftest 500", sweep: str = ""):
    """--sweep "name=flags;name=flags" trains several short variants in one container."""
    runs = [r.split("=", 1) for r in sweep.split(";")] if sweep else [[scene, flags]]
    train.remote(scene, runs)
