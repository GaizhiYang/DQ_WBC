"""Lowest point of each D1 collision mesh above the moving table or belt."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import torch

from tools.shape_pointnet import triangles
from utils.d1_piper_ik import quat_to_matrix


def _collision_hull(urdf):
    """URDF collision vertices in the actor frame, before PhysX decomposition."""
    links = ET.parse(urdf).findall("link")
    if len(links) != 1:
        raise ValueError(f"Stable grip requires a single rigid object in {urdf}")
    clouds = []
    for part in links[0].findall("collision"):
        mesh = part.find("geometry/mesh")
        if mesh is None or Path(mesh.attrib["filename"]).suffix.lower() != ".obj":
            raise ValueError(f"Expected an OBJ collision mesh in {urdf}")
        points = triangles(urdf.parent / mesh.attrib["filename"]).reshape(-1, 3)
        points *= np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
        origin = part.find("origin")
        if origin is not None:
            xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            points = Rotation.from_euler("xyz", rpy).apply(points) + xyz
        clouds.append(points)
    if not clouds:
        raise ValueError(f"Missing collision geometry in {urdf}")
    # A linear projection takes its minimum at a hull vertex, even for a concave object.
    vertices = np.concatenate(clouds)
    return vertices[ConvexHull(vertices).vertices]


def build_collision_hulls(asset_cfg, objects, device):
    """Call once at environment creation. Return [object, xyz, vertex] in object order."""
    root = Path(asset_cfg["assetRoot"])
    if not root.is_absolute() and not root.is_dir():
        root = Path(__file__).resolve().parents[1] / root
    # Match B1Z1PickMulti._create_envs. Only the URDF applies mesh scaling.
    default = Path(asset_cfg["assetFileObj"])
    clouds = [_collision_hull(root / entry.get("urdf", default / name / "model.urdf"))
              for name, entry in objects.items()]
    length = max(map(len, clouds))
    # Zero padding could introduce a nonexistent lowest point on off-centre assets.
    padded = np.stack([np.pad(v.T, ((0, 0), (0, length - len(v))), mode="edge") for v in clouds])
    return torch.as_tensor(padded, dtype=torch.float32, device=device).contiguous()


def clearance(obj_states, belt_z, hulls):
    """Signed clearance in metres for world xyz/xyzw states, object i % M per env."""
    n, m = obj_states.shape[0], hulls.shape[0]
    # Group the vertical projections by object, including a partial last cycle.
    # A single batched matmul avoids copying each mesh for every environment.
    vertical = quat_to_matrix(obj_states[:, 3:7])[:, 2]
    rows = torch.nn.functional.pad(vertical, (0, 0, 0, -n % m))
    grouped = rows.reshape(-1, m, 3).transpose(0, 1)
    lowest = torch.bmm(grouped, hulls).amin(-1).T.reshape(-1)[:n]
    return obj_states[:, 2] + lowest - belt_z
