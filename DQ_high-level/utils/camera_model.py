"""Camera visibility geometry and the env.perception settings (no torch, no Isaac Gym).

The functions work on NumPy arrays and torch tensors alike: they only index,
add, multiply, compare and call abs(). Camera frames use +x as the optical axis,
+y left and +z up; a mount is a position and roll/pitch/yaw (degrees) relative
to its parent body, and positive pitch tilts the optical axis down.

env.perception (see PERCEPTION_DEFAULTS) models the real robot's two Intel
RealSense D435 cameras. Its default mounts follow the D1 + Piper-L geometry
(envs/d1_piper_pickmulti.py, data/asset/d1_piper_l): the chassis front face is
0.375 m ahead of the root, the Piper TCP (end_effector) is 0.10 m beyond the
flange with +z as the approach axis and y as the jaw-closing axis.
  - Front ("head") camera: on the chassis front face, 0.39 m ahead of the root
    and 0.05 m above it, looking forward and tilted up 10 degrees: object
    origins on the table are 0.05-0.28 m above the root, so a level camera
    would lose high objects from about 1 m away.
  - Wrist camera: beside the gripper, 0.065 m off the approach axis along TCP x
    (clear of the jaws, which move along y) and 0.13 m behind the TCP, looking
    along the approach axis; its wider horizontal FOV spans TCP x.
  - Both use the D435 colour FOV, 69 x 42 degrees (the 6D pose estimator runs on
    RGB-D; the colour stream is the narrower one), and a depth range: the front
    camera 0.30-3.0 m, the wrist camera 0.18-1.5 m (D435 minimum depth is about
    0.11-0.28 m depending on the resolution). An object at the TCP is therefore
    too close for the wrist camera: the last few centimetres are bridged by the
    EKF, then by in-hand tracking once the gripper closes.
The fixed Piper has only a wrist D435. Its mount keeps the TCP in range and
looks slightly upstream. All mounts are estimates, adjustable in the YAML.
"""

import math

FRONT_CAMERA_DEFAULTS = {"position": [0.39, 0.0, 0.05], "rpyDeg": [0.0, -10.0, 0.0],
                         "fovDeg": [69.0, 42.0], "rangeM": [0.30, 3.0]}
WRIST_CAMERA_DEFAULTS = {"enabled": True, "position": [0.065, 0.0, -0.13], "rpyDeg": [-90.0, -90.0, 0.0],
                         "fovDeg": [69.0, 42.0], "rangeM": [0.18, 1.5]}
FIXED_WRIST_DEFAULTS = dict(WRIST_CAMERA_DEFAULTS, position=[-0.13, 0., -0.16],
                            rpyDeg=[17.81, -52.95, -21.93])
PERCEPTION_DEFAULTS = {
    "enabled": False,            # simulate the cameras: dropouts, EKF bridging, staleness input
    "frontCamera": FRONT_CAMERA_DEFAULTS,   # on the robot base (root) frame
    "wristCamera": WRIST_CAMERA_DEFAULTS,   # on the Piper end_effector (TCP) frame
    "inHandTracking": True,      # while the gripper is closed within 0.2 m (the env's grasp
                                 # proxy) the pose counts as measured: attached to the gripper
    "lostTimeout": 1.5,          # seconds without a measurement before the episode fails (0: never)
    "stalenessClip": 1.5,        # seconds; actor input = min(time since last measurement, clip) / clip
    "criticTruePose": True,      # critic-only true object pose (frame A), stripped from the actor
    "startMarginDeg": 2.0,       # Level03 starts keep the object this far inside the front FOV
}
_CAMERA_KEYS = ("position", "rpyDeg", "fovDeg", "rangeM")


def _finite_list(value, length, name):
    if (not isinstance(value, (list, tuple)) or len(value) != length
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value)):
        raise ValueError(f"{name} must be {length} finite numbers")
    return [float(v) for v in value]


def _camera_settings(supplied, defaults, name, with_enabled):
    if not isinstance(supplied, dict):
        raise ValueError(f"{name} must be a mapping")
    allowed = set(defaults)
    unknown = set(supplied) - allowed
    if unknown:
        raise ValueError(f"Unknown {name} settings: {sorted(unknown)}")
    settings = dict(defaults, **supplied)
    if with_enabled and type(settings["enabled"]) is not bool:
        raise ValueError(f"{name}.enabled must be a boolean")
    settings["position"] = _finite_list(settings["position"], 3, name + ".position")
    settings["rpyDeg"] = _finite_list(settings["rpyDeg"], 3, name + ".rpyDeg")
    settings["fovDeg"] = _finite_list(settings["fovDeg"], 2, name + ".fovDeg")
    settings["rangeM"] = _finite_list(settings["rangeM"], 2, name + ".rangeM")
    if not all(0 < value < 180 for value in settings["fovDeg"]):
        raise ValueError(f"{name}.fovDeg angles must lie in (0, 180) degrees")
    if not 0 <= settings["rangeM"][0] < settings["rangeM"][1]:
        raise ValueError(f"{name}.rangeM must be 0 <= near < far")
    return settings


def perception_config(env_cfg):
    """Return env.perception merged with the defaults and validated."""
    supplied = env_cfg.get("perception", {}) or {}
    if not isinstance(supplied, dict):
        raise ValueError("env.perception must be a mapping")
    unknown = set(supplied) - set(PERCEPTION_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown env.perception settings: {sorted(unknown)}")
    fixed = env_cfg.get("robotProfile") == "fixed_piper_l"
    settings = PERCEPTION_DEFAULTS.copy()
    if fixed:
        settings.update(frontCamera=None, wristCamera=FIXED_WRIST_DEFAULTS, inHandTracking=False,
                        criticTruePose=False, lostTimeout=0.)
    settings.update(supplied)
    for name in ("enabled", "inHandTracking", "criticTruePose"):
        if type(settings[name]) is not bool:
            raise ValueError(f"env.perception.{name} must be a boolean")
    for name in ("lostTimeout", "stalenessClip", "startMarginDeg"):
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"env.perception.{name} must be finite and non-negative")
        settings[name] = float(value)
    if settings["stalenessClip"] <= 0:
        raise ValueError("env.perception.stalenessClip must be positive")
    if fixed:
        settings["frontCamera"] = None
        settings["wristCamera"] = _camera_settings(settings["wristCamera"], FIXED_WRIST_DEFAULTS,
                                                   "env.perception.wristCamera", True)
        if settings["enabled"]:
            if not settings["wristCamera"]["enabled"] or settings["inHandTracking"] or settings["criticTruePose"]:
                raise ValueError("Fixed Piper requires the wrist camera alone, without inHandTracking or criticTruePose")
            if not env_cfg.get("noVelocityObs", True) or env_cfg.get("esra", {}).get("privilegedActor"):
                raise ValueError("Fixed Piper wrist perception requires noVelocityObs and no ESRA privilegedActor")
        return settings
    settings["frontCamera"] = _camera_settings(settings["frontCamera"], FRONT_CAMERA_DEFAULTS,
                                               "env.perception.frontCamera", False)
    settings["wristCamera"] = _camera_settings(settings["wristCamera"], WRIST_CAMERA_DEFAULTS,
                                               "env.perception.wristCamera", True)
    if settings["startMarginDeg"] >= settings["frontCamera"]["fovDeg"][0] / 2:
        raise ValueError("env.perception.startMarginDeg must be below half the front camera's horizontal FOV")
    return settings


# ------------------------------------------------------------------ geometry
def rpy_matrix(rpy_deg):
    """Rows of R = Rz(yaw) Ry(pitch) Rx(roll), angles in degrees; positive pitch turns +x down."""
    roll, pitch, yaw = (math.radians(value) for value in rpy_deg)
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return ((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr))


def make_camera(parent, position, rpy_deg, fov_deg, range_m):
    """A validated camera mounted on parent ("base" or "end_effector")."""
    if parent not in ("base", "end_effector"):
        raise ValueError("cameras mount on the base or the end_effector")
    position, rpy_deg = tuple(float(v) for v in position), tuple(float(v) for v in rpy_deg)
    fov_deg, range_m = tuple(float(v) for v in fov_deg), tuple(float(v) for v in range_m)
    if len(position) != 3 or len(rpy_deg) != 3 or not all(map(math.isfinite, position + rpy_deg)):
        raise ValueError("camera position and rpy need three finite values")
    if len(fov_deg) != 2 or not all(0 < value < 180 for value in fov_deg):
        raise ValueError("camera FOV needs horizontal and vertical angles in (0, 180) degrees")
    if len(range_m) != 2 or not 0 <= range_m[0] < range_m[1] or not math.isfinite(range_m[1]):
        raise ValueError("camera range needs 0 <= near < far (metres)")
    return {"parent": parent, "position": position, "rpy_deg": rpy_deg, "fov_deg": fov_deg,
            "range_m": range_m, "matrix": rpy_matrix(rpy_deg),
            "tan_half_fov": tuple(math.tan(math.radians(value) / 2) for value in fov_deg)}


def cameras_from_perception(settings):
    """(front, wrist) cameras of a validated mapping, None for absent cameras."""
    front = settings["frontCamera"]
    wrist = settings["wristCamera"]
    front_camera = make_camera("base", *(front[key] for key in _CAMERA_KEYS)) if front is not None else None
    wrist_camera = (make_camera("end_effector", *(wrist[key] for key in _CAMERA_KEYS))
                    if wrist["enabled"] else None)
    return front_camera, wrist_camera


def camera_settings(camera):
    """The user-facing parameters of a camera (or None)."""
    if camera is None:
        return None
    return {key: list(camera[key]) if isinstance(camera[key], tuple) else camera[key]
            for key in ("parent", "position", "rpy_deg", "fov_deg", "range_m")}


def rotate(quaternion, vector, inverse=False):
    """Rotate vector components (vx, vy, vz) by xyzw unit quaternions [..., 4] (NumPy or torch)."""
    x, y, z, w = quaternion[..., 0], quaternion[..., 1], quaternion[..., 2], quaternion[..., 3]
    if inverse:
        x, y, z = -x, -y, -z
    vx, vy, vz = vector
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return vx + w * tx + y * tz - z * ty, vy + w * ty + z * tx - x * tz, vz + w * tz + x * ty - y * tx


def camera_coordinates(point, parent_position, parent_quaternion, camera):
    """Components of world points [..., 3] in a camera frame (+x optical axis, +y left, +z up)."""
    offset = tuple(point[..., i] - parent_position[..., i] for i in range(3))
    local = rotate(parent_quaternion, offset, inverse=True)
    relative = tuple(local[i] - camera["position"][i] for i in range(3))
    rows = camera["matrix"]
    # R^T v gives the camera-frame components of a parent-frame vector.
    return tuple(rows[0][j] * relative[0] + rows[1][j] * relative[1] + rows[2][j] * relative[2]
                 for j in range(3))


def in_frustum(coordinates, camera, margin_deg=0.0):
    """Whether camera-frame points lie inside the pinhole frustum and the depth range.

    margin_deg shrinks the horizontal half-angle (start-state sampling).
    """
    x, y, z = coordinates
    near, far = camera["range_m"]
    tan_horizontal, tan_vertical = camera["tan_half_fov"]
    if margin_deg:
        tan_horizontal = math.tan(math.radians(camera["fov_deg"][0] / 2 - margin_deg))
    return ((x >= near) & (x <= far) & (abs(y) <= tan_horizontal * x)
            & (abs(z) <= tan_vertical * x))
