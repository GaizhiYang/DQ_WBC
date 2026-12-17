"""Generate the Gym MJCF articulation needed for a native finger tendon.

Gym Preview ignores URDF mimic tags and has no Python API to add tendons.
Its MJCF importer supports fixed tendons but ignores inertial-frame rotations.
Consequently callers MUST restore full URDF inertias with the helper below,
then pass recomputeInertia=False when setting actor rigid-body properties.
The URDF remains the source of geometry, mass, kinematics and joint limits.
"""

from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np


CONVERTER_VERSION = 1
FINGER_TENDON_NAME = "piper_finger_coupling"
FIXED_PIPER_MODEL = "fixed_piper_l"
DEFAULT_URDF = Path(__file__).resolve().parents[1] / "data/asset/d1_piper_l/d1_piper_l.urdf"


def _numbers(text):
    return np.asarray([float(value) for value in text.split()], dtype=np.float64)


def _format(values):
    return " ".join(format(float(value), ".12g") for value in values)


def _rotation(rpy):
    r, p, y = rpy
    sr, sp, sy = math.sin(r), math.sin(p), math.sin(y)
    cr, cp, cy = math.cos(r), math.cos(p), math.cos(y)
    return np.asarray(((cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr),
                       (sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr),
                       (-sp, cp*sr, cp*cr)))


def _quaternion(matrix):
    """Rotation matrix to a normalized MJCF quaternion (w, x, y, z)."""
    trace = np.trace(matrix)
    if trace > 0:
        scale = math.sqrt(trace + 1.) * 2.
        q = np.asarray((.25*scale, (matrix[2, 1]-matrix[1, 2])/scale,
                        (matrix[0, 2]-matrix[2, 0])/scale,
                        (matrix[1, 0]-matrix[0, 1])/scale))
    else:
        i = int(np.argmax(np.diag(matrix)))
        j, k = (i+1) % 3, (i+2) % 3
        scale = math.sqrt(1.+matrix[i, i]-matrix[j, j]-matrix[k, k])*2.
        q = np.zeros(4)
        q[0] = (matrix[k, j]-matrix[j, k])/scale
        q[i+1] = .25*scale
        q[j+1] = (matrix[j, i]+matrix[i, j])/scale
        q[k+1] = (matrix[k, i]+matrix[i, k])/scale
    return q / np.linalg.norm(q)


def _pose(origin):
    if origin is None:
        return {"pos": "0 0 0", "quat": "1 0 0 0"}
    return {"pos": origin.get("xyz", "0 0 0"),
            "quat": _format(_quaternion(_rotation(
                _numbers(origin.get("rpy", "0 0 0")))))}


def _inertial(link):
    inertial = link.find("inertial")
    if inertial is None:
        raise ValueError("Explicit inertial required for " + link.get("name"))
    tensor = inertial.find("inertia")
    matrix = np.asarray(((float(tensor.get("ixx")), float(tensor.get("ixy")), float(tensor.get("ixz"))),
                         (float(tensor.get("ixy")), float(tensor.get("iyy")), float(tensor.get("iyz"))),
                         (float(tensor.get("ixz")), float(tensor.get("iyz")), float(tensor.get("izz")))))
    origin = inertial.find("origin")
    com = _numbers(origin.get("xyz", "0 0 0")) if origin is not None else np.zeros(3)
    rotation = _rotation(_numbers(origin.get("rpy", "0 0 0"))) if origin is not None else np.eye(3)
    mass = float(inertial.find("mass").get("value"))
    return mass, com, rotation @ matrix @ rotation.T


def _signature(source):
    digest = hashlib.sha256(Path(source).read_bytes()).hexdigest()
    return "d1_piper_asset version=%d urdf_sha256=%s" % (CONVERTER_VERSION, digest)


def generate_mjcf(urdf_path, output_path, *, fixed_piper=False):
    """Convert D1/Piper, its arm subtree or an extracted gripper with a fixed tendon.

    The virtual `gripper` joint must already be fixed in the source URDF.
    Mesh paths are relative because Gym incorrectly prefixes absolute paths.
    Visual geoms have collision bits zero; collision geoms are transparent.
    """
    source, destination = Path(urdf_path).resolve(), Path(output_path).resolve()
    root = ET.parse(source).getroot()
    links = {node.get("name"): node for node in root.findall("link")}
    joints = root.findall("joint")
    for joint in joints:
        if joint.get("name") == "gripper" and joint.get("type") != "fixed":
            raise ValueError("The virtual gripper coordinate must be a fixed joint")
    by_child = {joint.find("child").get("link"): joint for joint in joints}
    children = {name: [] for name in links}
    for joint in joints:
        children[joint.find("parent").get("link")].append(joint.find("child").get("link"))
    roots = [name for name in links if name not in by_child]
    if len(roots) != 1:
        raise ValueError("Expected exactly one articulation root")
    available = {joint.get("name") for joint in joints if joint.get("type") != "fixed"}
    if not {"gripper_joint1", "gripper_joint2"}.issubset(available):
        raise ValueError("Both physical finger joints are required")
    model = root.get("name", "d1_piper_l")
    root_link = roots[0]
    if fixed_piper:
        # Start at the arm mount, without the D1-to-mount transform. Traversing
        # just its descendants also omits all unused chassis and wheel meshes.
        model = FIXED_PIPER_MODEL
        root_link = "piper_base_link"
        if root_link not in links:
            raise ValueError("The fixed Piper-L requires piper_base_link")
        by_child.pop(root_link, None)
    out = ET.Element("mujoco", model=model)
    out.append(ET.Comment(_signature(source)))
    ET.SubElement(out, "compiler", angle="radian", coordinate="local", inertiafromgeom="false")
    assets = ET.SubElement(out, "asset")
    world = ET.SubElement(out, "worldbody")
    meshes = {}
    materials = {node.get("name"): node for node in root.findall("material")}

    def add_body(name, parent):
        link, joint = links[name], by_child.get(name)
        body = ET.SubElement(parent, "body", name=name,
                             **_pose(joint.find("origin") if joint is not None else None))
        if joint is not None and joint.get("type") != "fixed":
            kind = joint.get("type")
            if kind not in ("revolute", "continuous", "prismatic"):
                raise ValueError("Unsupported URDF joint: " + kind)
            axis = joint.find("axis")
            attrs = {"name": joint.get("name"), "type": "slide" if kind == "prismatic" else "hinge",
                     "pos": "0 0 0", "axis": axis.get("xyz") if axis is not None else "1 0 0"}
            limit = joint.find("limit")
            if kind != "continuous" and limit is not None:
                attrs.update(limited="true", range=limit.get("lower")+" "+limit.get("upper"))
            else:
                attrs["limited"] = "false"
            # Motor PD, armature, effort and velocity limits are set by the
            # environment's robot contract, identically for URDF and MJCF.
            ET.SubElement(body, "joint", **attrs)
        mass, com, inertia = _inertial(link)
        diagonal, axes = np.linalg.eigh(inertia)
        if np.min(diagonal) <= 0 or mass <= 0:
            raise ValueError("Nonpositive mass/inertia for " + name)
        if np.linalg.det(axes) < 0:
            axes[:, 0] *= -1
        ET.SubElement(body, "inertial", mass=format(mass, ".12g"), pos=_format(com),
                      diaginertia=_format(diagonal), quat=_format(_quaternion(axes)))
        for kind, collision_bits in (("visual", "0"), ("collision", "1")):
            for index, node in enumerate(link.findall(kind)):
                geometry = node.find("geometry")[0]
                attrs = {"name": "%s_%s%d" % (name, kind, index), "contype": collision_bits,
                         "conaffinity": collision_bits, **_pose(node.find("origin"))}
                material = node.find("material")
                color = None
                if material is not None:
                    color = material.find("color")
                    if color is None and material.get("name") in materials:
                        color = materials[material.get("name")].find("color")
                attrs["rgba"] = (color.get("rgba") if color is not None else "0.7 0.7 0.7 1") if kind == "visual" else "0 0 0 0"
                if geometry.tag == "mesh":
                    key = (geometry.get("filename"), geometry.get("scale", "1 1 1"))
                    if key not in meshes:
                        mesh_path = (source.parent/key[0]).resolve()
                        if not mesh_path.is_file():
                            raise FileNotFoundError(mesh_path)
                        mesh_name = "mesh%d" % len(meshes)
                        meshes[key] = mesh_name
                        ET.SubElement(assets, "mesh", name=mesh_name,
                                      file=os.path.relpath(mesh_path, destination.parent), scale=key[1])
                    attrs.update(type="mesh", mesh=meshes[key])
                elif geometry.tag == "box":
                    attrs.update(type="box", size=_format(_numbers(geometry.get("size")) / 2.))
                elif geometry.tag == "cylinder":
                    attrs.update(type="cylinder", size=_format((float(geometry.get("radius")), float(geometry.get("length")) / 2.)))
                elif geometry.tag == "sphere":
                    attrs.update(type="sphere", size=geometry.get("radius"))
                else:
                    raise ValueError("Unsupported geometry: " + geometry.tag)
                ET.SubElement(body, "geom", **attrs)
        for child in children[name]:
            add_body(child, body)

    add_body(root_link, world)
    tendon = ET.SubElement(ET.SubElement(out, "tendon"), "fixed",
                           name=FINGER_TENDON_NAME, limited="true", range="0 0")
    for name in ("gripper_joint1", "gripper_joint2"):
        ET.SubElement(tendon, "joint", joint=name, coef="1")
    # Pretty-print with minidom to support the project's Python 3.8 runtime.
    from xml.dom import minidom
    text = minidom.parseString(ET.tostring(out)).toprettyxml(indent="  ")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Atomic replacement allows two simultaneous launches to generate safely.
    with tempfile.NamedTemporaryFile(mode="w", dir=str(destination.parent),
                                     prefix=destination.name+".", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(text)
    try:
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def ensure_mjcf_asset(urdf_path, output_path):
    """Regenerate once at environment construction if the source changed."""
    destination = Path(output_path)
    signature = _signature(urdf_path)
    if not destination.is_file() or signature not in destination.read_text():
        return generate_mjcf(urdf_path, destination, fixed_piper=destination.stem == FIXED_PIPER_MODEL)
    return destination


def validate_mjcf_source(mjcf_path, urdf_path=None):
    """Reject stale conversion or missing/incorrect native finger coupling."""
    source = DEFAULT_URDF if urdf_path is None else Path(urdf_path)
    asset = Path(mjcf_path)
    regenerate = "python -m utils.d1_piper_asset %s %s" % (source, asset)
    fixed_piper = asset.stem == FIXED_PIPER_MODEL
    if fixed_piper:
        regenerate += " --fixed-piper"
    if not asset.is_file() or _signature(source) not in asset.read_text():
        raise ValueError("Missing or stale D1 MJCF asset. Regenerate with: " + regenerate)
    root = ET.parse(asset).getroot()
    if fixed_piper:
        mount = root.find("worldbody/body")
        if (mount is None or mount.get("name") != "piper_base_link"
                or not np.array_equal(_numbers(mount.get("pos", "0 0 0")), [0., 0., 0.])
                or not np.array_equal(_numbers(mount.get("quat", "1 0 0 0")), [1., 0., 0., 0.])):
            raise ValueError("Expected a standalone Piper-L arm. Regenerate with: " + regenerate)
    tendons = root.findall("tendon/fixed")
    expected = [("gripper_joint1", "1"), ("gripper_joint2", "1")]
    if (len(tendons) != 1 or tendons[0].get("name") != FINGER_TENDON_NAME
            or tendons[0].get("limited") != "true" or tendons[0].get("range") != "0 0"
            or [(joint.get("joint"), joint.get("coef")) for joint in tendons[0].findall("joint")] != expected):
        raise ValueError("Missing or incorrect native Piper tendon. Regenerate with: " + regenerate)
    if root.find(".//body/joint[@name='gripper']") is not None:
        raise ValueError("Virtual gripper must not be a simulated DOF")
    return True


@lru_cache(maxsize=16)
def _cached_body_properties(source, mtime_ns, size):
    del mtime_ns, size
    return {link.get("name"): _inertial(link)
            for link in ET.parse(source).getroot().findall("link")}


def read_urdf_body_properties(source_urdf):
    """Return cached link mass/COM/full inertia (no parsing per environment)."""
    path = Path(source_urdf).resolve()
    stat = path.stat()
    return _cached_body_properties(str(path), stat.st_mtime_ns, stat.st_size)


def restore_urdf_body_properties(props, body_names, source_urdf=None):
    """Restore imported masses, COMs and full link-frame inertia in place.

    `source_urdf` can be a path or the already cached mapping returned above.
    Caller must subsequently use set_actor_rigid_body_properties(..., False).
    """
    from isaacgym import gymapi
    if source_urdf is None:
        source_urdf = DEFAULT_URDF
    source = read_urdf_body_properties(source_urdf) if isinstance(source_urdf, (str, Path)) else source_urdf
    if len(props) != len(body_names):
        raise ValueError("Rigid-body property/name counts differ")
    for name, prop in zip(body_names, props):
        mass, com, inertia = source[name]
        prop.mass = mass
        prop.com = gymapi.Vec3(*com)
        matrix = gymapi.Mat33()
        matrix.x, matrix.y, matrix.z = (gymapi.Vec3(*row) for row in inertia)
        prop.inertia = matrix
    return props


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf_path", type=Path)
    parser.add_argument("output_path", type=Path)
    parser.add_argument("--fixed-piper", action="store_true",
                        help="Export only the arm and gripper rooted at piper_base_link")
    args = parser.parse_args()
    print(generate_mjcf(args.urdf_path, args.output_path, fixed_piper=args.fixed_piper))
