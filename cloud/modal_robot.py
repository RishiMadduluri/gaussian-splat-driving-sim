"""Real robot drives (TUM RGB-D pioneer, CC BY 4.0): camera poses on CPU, then a splat of the training drive on a GPU.

usage: modal run --detach cloud/modal_robot.py
Writes /vol/runs/pioneer (splat + undistorted photos and poses). One drive trains the splat; the others are only posed.
"""
import modal

from modal_splat import image as base  # same environment as the house splat

app = modal.App("camera-driving-sim-robot")
vol = modal.Volume.from_name("driving-sim", create_if_missing=True)
image = base.add_local_file("scripts/tum_to_colmap.py", "/root/tum_to_colmap.py").add_local_file("cloud/modal_splat.py", "/root/modal_splat.py")
URL = "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_pioneer_{}.tgz"


def sh(c):
    import subprocess
    subprocess.run("set -o pipefail; " + c, shell=True, check=True, executable="/bin/bash")


@app.function(image=image, cpu=16, memory=24576, timeout=60 * 60, volumes={"/vol": vol})
def poses(train: str, hold: str, neighbors: int):
    names = (train + " " + hold).split(); sh("mkdir -p /tmp/raw /vol/data")
    sh(" & ".join(f"(wget -q -O - {URL.format(n)} | tar xz -C /tmp/raw --exclude='*/depth/*')" for n in names) + " & wait; ls /tmp/raw")
    try:
        sh(f"python -u /root/tum_to_colmap.py /tmp/raw /tmp/pioneer --train {train} --holdout {hold} --neighbors {neighbors} 2>&1 | grep -vE '^[IWE]20'")
        sh("cd /tmp && tar chf /vol/data/pioneer.tar pioneer/images pioneer/sparse pioneer/poses.json")   # h: store the photos, not links to them
    finally:
        vol.commit()


@app.function(image=image, gpu="A10G", cpu=6, memory=24576, timeout=60 * 60, volumes={"/vol": vol})
def splat(flags: str):
    vol.reload(); sh("cd /tmp && tar xf /vol/data/pioneer.tar")
    try:
        sh(f"python -u /root/train_splat.py /tmp/pioneer /tmp/out --holdout-prefix hold {flags}"); sh("rm -rf /vol/runs/pioneer; mkdir -p /vol/runs; cp -r /tmp/out /vol/runs/pioneer")
    finally:
        vol.commit()


@app.local_entrypoint()
def main(train: str = "slam", hold: str = "slam3 slam2", neighbors: int = 30, skip_poses: bool = False,
         flags: str = "--steps 30000 --near 0.2 --depth-weight 0.05 --depth-prior 0.5 --max-angle 0.15 --max-splats 1500000 --selftest 5000"):
    if not skip_poses: poses.remote(train, hold, neighbors)
    splat.remote(flags); print("ROBOT_OK")
