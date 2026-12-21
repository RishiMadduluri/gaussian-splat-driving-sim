"""splatdrive: a closed-loop, camera-only driving simulator on top of Gaussian splats."""
from .gaussians import Gaussians, load_ply, save_ply
from .render import render, has_gsplat
from .rig import Rig, CameraSpec
from .scene import Scene
from .track import Track
from .vehicle import Vehicle, VehicleParams

__all__ = ["Gaussians", "load_ply", "save_ply", "render", "has_gsplat", "Rig", "CameraSpec", "Scene", "Track", "Vehicle", "VehicleParams"]
