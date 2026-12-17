"""Robot contracts for the mobile and fixed Piper-L teachers.

The locomotion/arm actuator values and reset posture follow the exported run
2026-11-29_21-36-36_fixed_stand_forward. The gripper uses one aperture drive
with two mechanically coupled finger coordinates, rather than three motors.
This module uses only the standard library so asset validation and FK checks
can run without importing either Isaac Gym or Isaac Lab.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
import math
from pathlib import Path
from typing import Tuple
import xml.etree.ElementTree as ET


LEGS = ("FL", "FR", "RL", "RR")
LEG_JOINT_NAMES = tuple(leg + "_" + joint + "_joint"
                        for leg in LEGS for joint in ("hip", "thigh", "calf", "foot"))
ARM_JOINT_NAMES = tuple("joint%d" % index for index in range(1, 7))
GRIPPER_JOINT_NAMES = ("gripper_joint1", "gripper_joint2")
DOF_NAMES = LEG_JOINT_NAMES + ARM_JOINT_NAMES + GRIPPER_JOINT_NAMES
ASSET_FILE = "d1_piper_l/d1_piper_l.xml"  # Native PhysX tendon is imported via MJCF.
FIXED_ASSET_FILE = "d1_piper_l/fixed_piper_l.xml"
ASSET_PATH = Path(__file__).resolve().parents[1] / "data" / "asset" / "d1_piper_l/d1_piper_l.urdf"


def _triple(text):
    values = tuple(float(value) for value in text.split())
    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        raise ValueError("Expected three finite URDF coordinates: " + text)
    return values


def _multiply(left, right):
    return tuple(tuple(sum(a * b for a, b in zip(row, column))
                       for column in zip(*right)) for row in left)


def _rpy_matrix(rpy):
    r, p, y = rpy
    sr, sp, sy = math.sin(r), math.sin(p), math.sin(y)
    cr, cp, cy = math.cos(r), math.cos(p), math.cos(y)
    return ((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr))


def _pose_matrix(xyz, rpy):
    rotation = _rpy_matrix(rpy)
    return tuple(tuple(rotation[i]) + (xyz[i],) for i in range(3)) + ((0., 0., 0., 1.),)


def _chain(root, parent, child):
    by_child = {joint.find("child").get("link"): joint for joint in root.findall("joint")}
    result, visited = [], set()
    while child != parent:
        if child not in by_child or child in visited:
            raise ValueError("No URDF joint chain from %s to %s" % (parent, child))
        visited.add(child)
        joint = by_child[child]
        result.append(joint)
        child = joint.find("parent").get("link")
    return tuple(reversed(result))


def arm_forward_kinematics(joint_positions, urdf_path=None):
    """Return (xyz, roll/pitch/yaw) of end_effector in piper_base_link.

    Joint values are in joint1..joint6 order. The URDF flange-to-TCP offset
    of +0.10 m along local Z is included; the base mounting offset is not.
    """
    if len(joint_positions) != 6 or not all(math.isfinite(value) for value in joint_positions):
        raise ValueError("Piper FK requires six finite joint positions")
    root = ET.parse(ASSET_PATH if urdf_path is None else urdf_path).getroot()
    positions = dict(zip(ARM_JOINT_NAMES, joint_positions))
    transform = _pose_matrix((0., 0., 0.), (0., 0., 0.))
    for joint in _chain(root, "piper_base_link", "end_effector"):
        origin = joint.find("origin")
        xyz = _triple(origin.get("xyz", "0 0 0")) if origin is not None else (0.,) * 3
        rpy = _triple(origin.get("rpy", "0 0 0")) if origin is not None else (0.,) * 3
        transform = _multiply(transform, _pose_matrix(xyz, rpy))
        if joint.get("type") == "revolute":
            if joint.find("axis").get("xyz") != "0 0 1":
                raise ValueError("Unexpected Piper joint axis: " + joint.get("name"))
            transform = _multiply(transform, _pose_matrix((0.,) * 3,
                                  (0., 0., positions[joint.get("name")])))
        elif joint.get("type") != "fixed":
            raise ValueError("Unexpected Piper joint kind: " + joint.get("type"))
    pitch = math.atan2(-transform[2][0], math.hypot(transform[0][0], transform[1][0]))
    roll = math.atan2(transform[2][1], transform[2][2])
    yaw = math.atan2(transform[1][0], transform[0][0])
    return tuple(transform[index][3] for index in range(3)), (roll, pitch, yaw)


@dataclass(frozen=True)
class D1PiperSpec:
    dof_names: Tuple[str, ...]
    default_q: Tuple[float, ...]
    stiffness: Tuple[float, ...]
    damping: Tuple[float, ...]
    effort: Tuple[float, ...]
    velocity: Tuple[float, ...]
    # Sim 5: breakaway effort (Nm or N). Gym: dimensionless multiplier of
    # transmitted spatial force. These are distinct physical quantities.
    source_static_friction_effort: Tuple[float, ...]
    gym_friction_coefficient: Tuple[float, ...]
    armature: Tuple[float, ...]
    lower: Tuple[float, ...]
    upper: Tuple[float, ...]
    initial_ee_position: Tuple[float, ...]
    initial_ee_rpy: Tuple[float, ...]
    asset_file: str = ASSET_FILE
    base_link: str = "base_link"
    ee_link: str = "end_effector"
    wrist_link: str = "link6"
    flange_link: str = "flange_link"
    foot_links: Tuple[str, ...] = tuple(leg + "_foot" for leg in LEGS)
    leg_joint_names: Tuple[str, ...] = LEG_JOINT_NAMES
    arm_joint_names: Tuple[str, ...] = ARM_JOINT_NAMES
    gripper_joint_names: Tuple[str, ...] = GRIPPER_JOINT_NAMES
    arm_base_position: Tuple[float, ...] = (0.20, 0., 0.09)
    arm_base_rpy: Tuple[float, ...] = (0., 0., 0.)
    arm_base_quaternion: Tuple[float, ...] = (0., 0., 0., 1.)  # xyzw
    initial_base_height: float = 0.45
    gripper_closed: Tuple[float, ...] = (0., 0.)
    gripper_open: Tuple[float, ...] = (0.05, -0.05)
    # One actuator in aperture coordinates w=q1-q2. Its effort F maps to
    # (F,-F); the passive coupling enforces q1+q2=0 separately. These are
    # simulation gains, not the real motor's rotary PD gains.
    gripper_max_width: float = 0.1
    gripper_kp: float = 50.0  # N/m of aperture error
    gripper_kd: float = 1.5  # N*s/m of aperture speed
    gripper_effort: float = 40.0  # N, generalized aperture effort
    tendon_stiffness: float = 100000.0  # N/m of coupling error
    tendon_damping: float = 100.0  # N*s/m of coupling speed
    collapse_fixed_joints: bool = False
    chassis_link: str = "base_link"
    chassis_body_links: Tuple[str, ...] = ("F_base_link", "R_base_link")
    # Conservative base-frame envelope, for broad phase checks only.
    chassis_center: Tuple[float, ...] = (0., 0., -0.03)
    chassis_half_extents: Tuple[float, ...] = (0.3625, 0.075, 0.12)
    # Exact boxes: (body link, local center, local half extents).
    chassis_boxes: Tuple = (
        ("F_base_link", (0., 0., 0.), (0.1375, 0.075, 0.09)),
        ("F_base_link", (0., 0., -0.1), (0.175, 0.075, 0.05)),
        ("R_base_link", (0., 0., 0.), (0.1375, 0.075, 0.09)),
        ("R_base_link", (0., 0., -0.1), (0.175, 0.075, 0.05)),
    )
    # Raw Contact-GraspNet frame: +Z approach, X jaw closing. Piper TCP:
    # +Z approach, Y jaw closing. This replaces the Z1 Rx @ Rz @ Rx correction.
    grasp_rotation_correction: Tuple = ((0., 1., 0.), (-1., 0., 0.), (0., 0., 1.))

    @property
    def num_leg_dofs(self):
        return len(self.leg_joint_names)

    @property
    def num_arm_dofs(self):
        return len(self.arm_joint_names)

    @property
    def num_gripper_dofs(self):
        return len(self.gripper_joint_names)

    @property
    def default_joint_positions(self):
        return dict(zip(self.dof_names, self.default_q))

    def joint_indices(self, actual_names):
        """Canonical joint indices into a simulator's possibly reordered DOFs."""
        actual_names = tuple(actual_names)
        if len(actual_names) != len(set(actual_names)) or set(actual_names) != set(self.dof_names):
            raise ValueError("Expected the %d physical joints of %s, got %r" %
                             (len(self.dof_names), self.asset_file, actual_names))
        return tuple(actual_names.index(name) for name in self.dof_names)

    def ordered(self, field, actual_names):
        """Return a per-joint field in actual simulator order, without reindex assumptions."""
        self.joint_indices(actual_names)
        values = getattr(self, field)
        if len(values) != len(self.dof_names):
            raise ValueError("Not a per-joint D1/Piper field: " + field)
        by_name = dict(zip(self.dof_names, values))
        return tuple(by_name[name] for name in actual_names)


@lru_cache(maxsize=4)
def load_d1_piper_spec(urdf_path=None):
    """Validate the installed asset and return control/reset metadata."""
    root = ET.parse(ASSET_PATH if urdf_path is None else urdf_path).getroot()
    joints = {joint.get("name"): joint for joint in root.findall("joint")
              if joint.get("type") != "fixed"}
    if set(joints) != set(DOF_NAMES):
        raise ValueError("D1/Piper asset must contain 16 leg/wheel, 6 arm and 2 finger DOFs")
    helper = root.find("joint[@name='gripper']")
    if helper is None or helper.get("type") != "fixed":
        raise ValueError("D1/Piper gripper helper must be fixed, not an independent actuator")
    mount = root.find("joint[@name='piper_mount_joint']/origin")
    if _triple(mount.get("xyz")) != (0.2, 0., 0.09) or _triple(mount.get("rpy")) != (0., 0., 0.):
        raise ValueError("D1/Piper mount changed; update the arm anchor contract")
    limits = [joints[name].find("limit") for name in DOF_NAMES]
    lower = tuple(float(limit.get("lower")) for limit in limits)
    upper = tuple(float(limit.get("upper")) for limit in limits)
    expected_fingers = ((0., -0.05), (0.05, 0.))
    if (lower[-2:], upper[-2:]) != expected_fingers:
        raise ValueError("D1/Piper gripper limit contract changed")
    default_q = tuple(value for leg in LEGS
                      for value in (0., 0.8 if leg.startswith("F") else 1., -1.6, 0.))
    default_q += (0., 1., -1.5, 0., 0.5, 0., 0., 0.)
    ee_position, ee_rpy = arm_forward_kinematics(default_q[16:22], urdf_path)
    spec = D1PiperSpec(
        dof_names=DOF_NAMES, default_q=default_q,
        # Finger per-joint PD is disabled: one aperture controller supplies
        # their force pair. Per-joint effort metadata bounds that applied pair;
        # solver-generated passive coupling reactions are not motor efforts.
        stiffness=(60., 60., 60., 0.) * 4 + (80., 80., 80., 40., 25., 25.) + (0.,) * 2,
        damping=(3., 3., 3., 0.5) * 4 + (5., 5., 5., 5., 1.5, 1.5) + (0.,) * 2,
        effort=(80., 80., 80., 12.) * 4 + (20., 20., 15., 10., 10., 10.) + (40.,) * 2,
        velocity=(20., 20., 20., 30.) * 4 + (5.,) * 6 + (3.,) * 2,
        source_static_friction_effort=(0.589, 0.589, 0.589, 0.) * 4 + (0.01,) * 8,
        # Gym cannot represent Sim 5's constant breakaway effort with its
        # load-dependent joint friction. Omit that small static term, rather
        # than introducing a much larger, load-dependent resisting torque.
        gym_friction_coefficient=(0.,) * 24,
        armature=(0.0535, 0.0535, 0.0535, 0.) * 4 + (0.01,) * 6 + (0.001,) * 2,
        lower=lower, upper=upper,
        initial_ee_position=ee_position, initial_ee_rpy=ee_rpy,
    )
    if not all(lo <= q <= hi for q, lo, hi in zip(spec.default_q, lower, upper)):
        raise ValueError("D1/Piper reset posture exceeds URDF limits")
    return spec


@lru_cache(maxsize=4)
def load_fixed_piper_spec(urdf_path=None, *, raised_start=True):
    """Keep the same actuators and TCP on a tabletop-mounted, arm-only Piper-L."""
    mobile = load_d1_piper_spec(urdf_path)
    if raised_start:
        # TCP (0.42, 0, 0.42) m above the mount, jaws along Y. Tilting
        # 30 degrees from vertical leaves joint 5 over 10 degrees of travel.
        arm_q = (0., 1.518993, -1.760604, 0., 1.376075, 0.)
    else:
        # Legacy checkpoint reset at (0.42, 0, 0.34) m, 20 degrees off vertical.
        arm_q = (0., 1.550097, -1.580445, 0., 1.339345, 0.)
    position, rpy = arm_forward_kinematics(arm_q, urdf_path)
    fields = ("dof_names", "stiffness", "damping", "effort", "velocity",
              "source_static_friction_effort", "gym_friction_coefficient", "armature",
              "lower", "upper")
    arm_fields = {key: getattr(mobile, key)[mobile.num_leg_dofs:] for key in fields}
    spec = replace(
        mobile, **arm_fields, asset_file=FIXED_ASSET_FILE, base_link="piper_base_link",
        arm_base_position=(0., 0., 0.), initial_base_height=.55,
        default_q=arm_q + mobile.gripper_open, initial_ee_position=position, initial_ee_rpy=rpy,
        leg_joint_names=(), foot_links=(), chassis_link="", chassis_body_links=(),
        chassis_center=(), chassis_half_extents=(), chassis_boxes=(),
    )
    if not all(lo <= q <= hi for q, lo, hi in zip(spec.default_q, spec.lower, spec.upper)):
        raise ValueError("Fixed Piper reset posture exceeds URDF limits")
    return spec


def gripper_joint_targets(command):
    """DQ convention: -1 closed, +1 open; return the two finger coordinates.

    Works for a Python scalar or a torch tensor without importing torch here.
    A tensor input returns a tuple of tensors, suitable for torch.stack(...,-1).
    """
    opening = ((command.clamp(-1., 1.) if hasattr(command, "clamp")
                else max(-1., min(1., command))) + 1.) * 0.5
    return opening * 0.05, opening * -0.05
