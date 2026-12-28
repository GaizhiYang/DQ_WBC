import os
import json
import yaml
import argparse
import math
import warnings
from copy import deepcopy
from pathlib import Path


SGS_DEFAULTS = {
    "mode": "disabled",
    "bank_path": "",
    "bank_size": None,
    "history_size": 100,
    "target_success": 0.5,
    "kappa": 1.0,
    "temperature": 2.0,
    "epsilon": 1e-4,
    "p_init": 0.0,
}

TSIL_DEFAULTS = {
    "enabled": False,
    "top_k": 5,
    "samples_per_trajectory": 32,
    "coefficient": 0.05,
    "value_coefficient": 0.05,
    "micro_batch_size": 2048,
    "screen_batch_size": 4096,
}


def apply_tsil_config(cfg, args, is_eval=False):
    """One complete temporal method; chunk sizes change memory use, not sampling."""
    settings = dict(TSIL_DEFAULTS)
    settings.update(cfg["env"].get("tsil", {}))
    for key, argument in (("enabled", "tsil"), ("micro_batch_size", "tsil_micro_batch_size"),
                          ("screen_batch_size", "tsil_screen_batch_size")):
        value = getattr(args, argument, None)
        if value is not None:
            settings[key] = value
    if type(settings["enabled"]) is not bool:
        raise ValueError("env.tsil.enabled must be Boolean")
    for name in ("top_k", "samples_per_trajectory", "micro_batch_size", "screen_batch_size"):
        if type(settings[name]) is not int or settings[name] <= 0:
            raise ValueError(f"env.tsil.{name} must be a positive integer")
    for name in ("coefficient", "value_coefficient"):
        if not math.isfinite(float(settings[name])) or float(settings[name]) <= 0:
            raise ValueError(f"env.tsil.{name} must be finite and positive")
    if settings["enabled"]:
        if args.resume or (args.checkpoint and not is_eval):
            raise ValueError("TSIL training starts from scratch; checkpoints support evaluation, not archive/sampler resume")
        if not is_eval and cfg["env"]["sgs"]["mode"] == "disabled":
            raise ValueError("TSIL teacher training requires SGS configuration identities (--sgs_mode sgs or uniform)")
        if args.task != "B1Z1PickMulti":
            raise ValueError("TSIL is implemented for the B1Z1PickMulti teacher")
        if cfg.get("reward", {}).get("only_positive_rewards", False):
            raise ValueError("TSIL requires signed task rewards (only_positive_rewards=False)")
    cfg["env"]["tsil"] = settings
    return settings


def level01_motion_config(env_cfg):
    """D1 moving table. Direction is sampled independently of the speed magnitude."""
    settings = {"minSpeed": 0.30, "maxSpeed": 0.50, "objectYawLimitDeg": 180.0}
    supplied = env_cfg.get("level01Motion", {})
    if not isinstance(supplied, dict) or supplied.keys() - settings.keys():
        raise ValueError(f"env.level01Motion expects a mapping with keys from {sorted(settings)}")
    settings.update(supplied)
    for key, value in settings.items():
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"env.level01Motion.{key} must be finite and nonnegative")
    if settings["minSpeed"] > settings["maxSpeed"]:
        raise ValueError("env.level01Motion.minSpeed cannot exceed maxSpeed")
    if settings["objectYawLimitDeg"] > 180:
        raise ValueError("env.level01Motion.objectYawLimitDeg cannot exceed 180")
    return settings


def level02_conveyor_config(env_cfg):
    """D1 Level02, including evaluation of checkpoints predating the belt."""
    settings = {"minSpeed": 0.30, "maxSpeed": 0.50, "minHeight": 0.30, "maxHeight": 0.60,
                "objectYawLimitDeg": 180.0, "width": 0.20, "length": 4.0, "entryInset": 0.50,
                "tableGap": 0.02, "tableSideWidth": 0.03, "tableDrop": 0.05,
                "maxDepenetrationVelocity": 10.0}
    supplied = env_cfg.get("level02Conveyor", {})
    yaw_key = "robotYawTowardMotionDeg"
    allowed = set(settings) | {yaw_key}
    if not isinstance(supplied, dict) or set(supplied) - allowed:
        raise ValueError(f"env.level02Conveyor expects a mapping with keys from {sorted(allowed)}")
    # Saved runs explicitly include the old bare belt or the first side-table
    # layout. Use the current dimensions for these defaults on resume and eval.
    bare = supplied.get("width") == 0.50 and not {"tableGap", "tableSideWidth"}.intersection(supplied)
    old_sides = (supplied.get("width"), supplied.get("tableGap"), supplied.get("tableSideWidth")) == (
        0.35, 0.05, 0.10)
    if bare or old_sides:
        supplied = {k: v for k, v in supplied.items() if k not in ("width", "tableGap", "tableSideWidth")}
    settings.update(supplied)
    for name, value in settings.items():
        # Missing from older checkpoints, which sampled yaw independently of the belt.
        if name == yaw_key:
            if (not isinstance(value, (list, tuple)) or len(value) != 2
                    or any(type(x) not in (float, int) or not math.isfinite(x) for x in value)
                    or not 0 <= value[0] <= value[1] <= 90):
                raise ValueError(f"env.level02Conveyor.{yaw_key} requires 0 <= min <= max <= 90 degrees")
            settings[name] = list(value)
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"env.level02Conveyor.{name} must be a finite number")
        if name != "tableDrop" and value <= 0:
            raise ValueError(f"env.level02Conveyor.{name} must be positive")
    if not 0 <= settings["tableDrop"] < settings["minHeight"]:
        raise ValueError("env.level02Conveyor.tableDrop must be non-negative and smaller than minHeight")
    if settings["minSpeed"] > settings["maxSpeed"]:
        raise ValueError("env.level02Conveyor.minSpeed cannot exceed maxSpeed")
    if settings["minHeight"] > settings["maxHeight"]:
        raise ValueError("env.level02Conveyor.minHeight cannot exceed maxHeight")
    if settings["objectYawLimitDeg"] > 180:
        raise ValueError("env.level02Conveyor.objectYawLimitDeg cannot exceed 180")
    if settings["entryInset"] >= settings["length"] / 2:
        raise ValueError("env.level02Conveyor.entryInset must be less than half the length")
    return settings


LEVEL03_MOTION_DEFAULTS = {
    "translationAxes": "xy",
    "minSpeed": 0.25,
    "maxSpeed": 0.45,
    "maxYawRate": 0.4,
    "linearAcceleration": 1.0,
    "yawAcceleration": 1.8,
    "driveDuration": [6.0, 10.0],
    "throttleUpdateTime": [0.4, 0.8],
    "steeringUpdateTime": [0.3, 0.65],
    "turnHoldTime": [2.0, 4.0],
    "stopHoldTime": [0.4, 0.9],
    "inputResponseTime": 0.12,
    "throttleTrackingGain": 0.4,
    "throttleVariation": 0.18,
    "cruiseThrottleRange": [0.56, 0.95],
    "steeringTrackingGain": 0.6,
    "steeringVariation": 0.08,
    "turnMagnitudeRange": [0.45, 0.95],
    "stopProbability": 0.0,
    "reverseProbability": 0.0,
    "straightProbability": 0.35,
    # False: the carrier starts every episode at rest. True: it is already
    # cruising (RemoteCarMotion.start_rolling), and the object moves with it.
    "rollingStart": False,
}

# Named Level03 variants: only these keys differ from the YAML's Level03, the
# objects, robot, rewards and success rule stay the same (--level03_preset).
LEVEL03_PRESETS = {
    # Level03-H: harder carrier dynamics, without stops or reversals.
    "hard": {
        "level03Motion": {
            "rollingStart": True,       # already cruising at reset, in a random direction
            "maxSpeed": 0.5,            # per local axis, up to ~0.71 m/s combined
            "maxYawRate": 0.7,          # sharper turns (Level03: 0.4 rad/s) ...
            "yawAcceleration": 6.3,     # ... with Level03's yaw response time (6.3 / 0.7 = 3.6 / 0.4)
            "straightProbability": 0.2,
            "turnHoldTime": [1.0, 2.5],
            "stopProbability": 0.0,     # no stops
            "reverseProbability": 0.0,  # no reversals
        },
        "level03Reset": {"distanceRange": [2.0, 3.0]},  # base to table centre (Level03: 1.5-2.5 m)
    },
}


def apply_level03_preset(env_cfg, name):
    """Overlay a named Level03 variant (LEVEL03_PRESETS) on the D1 Level03 settings."""
    if name not in LEVEL03_PRESETS:
        raise ValueError(f"Unknown Level03 preset {name!r}; choices: {sorted(LEVEL03_PRESETS)}")
    if env_cfg.get("D1_bench_task_level") != "Level03":
        raise ValueError(f"--level03_preset modifies Level03, not {env_cfg.get('D1_bench_task_level')}")
    if env_cfg.get("robotProfile", "b1z1") != "d1_piper_l":
        raise ValueError("--level03_preset is defined for the D1/Piper teacher (robotProfile d1_piper_l)")
    if not isinstance(env_cfg.get("level03Reset"), dict):
        raise ValueError("--level03_preset needs the visible-start reset env.level03Reset")
    preset = LEVEL03_PRESETS[name]
    motion = dict(env_cfg.get("level03Motion") or {})
    motion.update(deepcopy(preset["level03Motion"]))
    env_cfg["level03Motion"] = motion
    env_cfg["level03Reset"] = dict(env_cfg["level03Reset"], **deepcopy(preset["level03Reset"]))
    env_cfg["level03Preset"] = name
    return env_cfg


def level03_motion_config(env_cfg):
    """Validate local translation axes, steering and response limits."""
    supplied = env_cfg.get("level03Motion", {})
    if not isinstance(supplied, dict):
        raise ValueError("env.level03Motion must be a mapping")
    # Older saved runs contain the independent, held-target sampler's options.
    # Keep those runs readable without reintroducing forced full-throttle turns.
    legacy = set(supplied) & {"commandHoldTime", "fullTurnProbability", "fullTurnHoldTime"}
    if legacy:
        warnings.warn("Deprecated env.level03Motion settings ignored: {}. "
                      "Using correlated driver settings instead.".format(sorted(legacy)),
                      UserWarning, stacklevel=2)
        supplied = {key: value for key, value in supplied.items() if key not in legacy}
    unknown = set(supplied) - set(LEVEL03_MOTION_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown env.level03Motion settings: {sorted(unknown)}")
    settings = deepcopy(LEVEL03_MOTION_DEFAULTS)
    settings.update(supplied)
    # Saved motion configurations predating the driving-speed floor retain
    # their original zero lower limit, including existing Level03 SGS banks.
    if "maxSpeed" in supplied and "minSpeed" not in supplied:
        settings["minSpeed"] = 0.0
    # Saved configurations with an explicit speed but no axis selection used
    # local Y only. Preserve their trajectories and existing SGS-bank replay.
    if "maxSpeed" in supplied and "translationAxes" not in supplied:
        settings["translationAxes"] = "y"
    if settings["translationAxes"] not in ("y", "xy"):
        raise ValueError("env.level03Motion.translationAxes must be 'y' or 'xy'")
    for name in ("maxSpeed", "maxYawRate", "linearAcceleration", "yawAcceleration", "inputResponseTime"):
        value = settings[name]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f"env.level03Motion.{name} must be finite and positive")
    minimum = settings["minSpeed"]
    if (isinstance(minimum, bool) or not isinstance(minimum, (int, float))
            or not math.isfinite(minimum) or not 0 <= minimum < settings["maxSpeed"]):
        raise ValueError("env.level03Motion.minSpeed must be finite and in [0, maxSpeed)")
    for name in ("stopProbability", "reverseProbability", "straightProbability",
                 "throttleVariation", "steeringVariation"):
        value = settings[name]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError(f"env.level03Motion.{name} must be in [0, 1]")
    for name in ("throttleTrackingGain", "steeringTrackingGain"):
        value = settings[name]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 < value <= 1):
            raise ValueError(f"env.level03Motion.{name} must be in (0, 1]")
    for name in ("cruiseThrottleRange", "turnMagnitudeRange"):
        value = settings[name]
        if (not isinstance(value, (list, tuple)) or len(value) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) or not 0 <= v <= 1 for v in value)
                or value[0] > value[1]):
            raise ValueError(f"env.level03Motion.{name} must be an ordered [min, max] in [0, 1]")
        settings[name] = list(value)
    if settings["stopProbability"] + settings["reverseProbability"] > 1.0:
        raise ValueError("env.level03Motion.stopProbability + reverseProbability must not exceed 1")
    if type(settings["rollingStart"]) is not bool:
        raise ValueError("env.level03Motion.rollingStart must be true or false")
    for name in ("driveDuration", "throttleUpdateTime", "steeringUpdateTime", "turnHoldTime", "stopHoldTime"):
        value = settings[name]
        if (not isinstance(value, (list, tuple)) or len(value) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) or v <= 0 for v in value)
                or value[0] > value[1]):
            raise ValueError(f"env.level03Motion.{name} must be an ordered positive [min, max] in seconds")
        settings[name] = list(value)
    return settings


def level03_motion_limits(env_cfg):
    """Return the per-axis local linear and yaw acceleration budgets."""
    settings = level03_motion_config(env_cfg)
    return settings["linearAcceleration"], settings["yawAcceleration"]


def level03_reset_config(env_cfg):
    """Optional visible-start distribution; absent keys preserve saved-run resets.

    Distances are horizontal base-to-table-center distances. The sector is
    centered on the robot's yaw, while table yaw is sampled in world coordinates.
    """
    if "level03Reset" not in env_cfg:
        return None
    supplied = env_cfg["level03Reset"]
    defaults = {"horizontalFovDeg": 69.0, "distanceRange": [2.0, 3.0],
                "tableYawRangeDeg": [-180.0, 180.0]}
    if not isinstance(supplied, dict):
        raise ValueError("env.level03Reset must be a mapping")
    unknown = set(supplied) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown env.level03Reset settings: {sorted(unknown)}")
    settings = dict(defaults, **supplied)
    width = settings["horizontalFovDeg"]
    if (isinstance(width, bool) or not isinstance(width, (int, float))
            or not math.isfinite(width) or not 0 < width <= 360):
        raise ValueError("env.level03Reset.horizontalFovDeg must be in (0, 360]")
    for name in ("distanceRange", "tableYawRangeDeg"):
        value = settings[name]
        if (not isinstance(value, (tuple, list)) or len(value) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) for v in value)
                or value[0] > value[1]):
            raise ValueError(f"env.level03Reset.{name} must be an ordered finite [min, max]")
        settings[name] = [float(v) for v in value]
    if settings["distanceRange"][0] <= 0:
        raise ValueError("env.level03Reset.distanceRange must be positive")
    if not -180 <= settings["tableYawRangeDeg"][0] <= settings["tableYawRangeDeg"][1] <= 180:
        raise ValueError("env.level03Reset.tableYawRangeDeg must be within [-180, 180]")
    settings["horizontalFovDeg"] = float(width)
    return settings


ROBOT_PROFILES = ("b1z1", "d1_piper_l")


def apply_teacher_robot_config(cfg, args):
    """Select a robot without replacing asset or policy paths from its YAML."""
    env_cfg = cfg["env"]
    profile = getattr(args, "robot_profile", None)
    if profile is not None:
        env_cfg["robotProfile"] = profile
    profile = env_cfg.get("robotProfile", "b1z1")
    if profile not in ROBOT_PROFILES:
        raise ValueError(f"env.robotProfile must be one of {ROBOT_PROFILES}")
    policy_path = getattr(args, "low_policy_path", None)
    if policy_path is not None:
        if not policy_path.strip():
            raise ValueError("--low_policy_path must not be empty")
        env_cfg["low_policy_path"] = str(Path(policy_path).expanduser())
    # Validate a configured start pose before creating a simulator.
    teacher_robot_start_pose(env_cfg)
    velocity_limit = env_cfg.get('baseCommandVelocityLimit', .45)
    if (isinstance(velocity_limit, bool) or not isinstance(velocity_limit, (int, float))
            or not math.isfinite(velocity_limit) or velocity_limit <= 0):
        raise ValueError('env.baseCommandVelocityLimit must be a finite positive speed in m/s')
    return profile


def teacher_robot_start_pose(env_cfg, is_eval=False):
    """Keep the B1 defaults while permitting a robot-specific root height."""
    height = env_cfg.get("robotStartHeight",
                         .45 if env_cfg.get("robotProfile") == "d1_piper_l" else .55)
    default = [-.85 if is_eval else -2., 0., height]
    pose = env_cfg.get("robotStartPose", default)
    if (not isinstance(pose, (tuple, list)) or len(pose) != 3
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) for value in pose) or pose[2] <= 0):
        raise ValueError("env.robotStartPose must contain finite [x, y, positive z] values")
    return tuple(float(value) for value in pose)


def validate_teacher_robot_config(cfg, args):
    """The D1 port supports the ordinary pose-based PPO teacher and R-online.

    R-online is env.margin with a reach model, online T and margin shaping;
    margin tokens, the margin curriculum (needs SGS) and HITS are not ported.
    """
    env_cfg = cfg["env"]
    if env_cfg.get("robotProfile", "b1z1") != "d1_piper_l":
        return
    if args.task not in ("", "B1Z1PickMulti"):
        raise ValueError("D1/Piper teacher requires --task B1Z1PickMulti")
    args.task = "B1Z1PickMulti"
    unsupported = []
    if env_cfg.get("sgs", {}).get("mode", "disabled") != "disabled":
        unsupported.append("SGS")
    if env_cfg.get("tsil", {}).get("enabled", False):
        unsupported.append("TSIL")
    margin = env_cfg.get("margin", {}) or {}
    if margin.get("reachModel"):
        if margin.get("tokens", False):
            unsupported.append("margin tokens")
        if margin.get("curriculum", "disabled") != "disabled":
            unsupported.append("the margin curriculum")
        if margin.get("hits", "off") not in ("off", False):
            unsupported.append("HITS")
    if cfg.get("sensor", {}).get("enableCamera", False):
        unsupported.append("camera observations")
    for flag in ("fixed_base", "pitch_control", "observe_gait_commands"):
        if getattr(args, flag, False):
            unsupported.append("--" + flag)
    if unsupported:
        raise ValueError("D1/Piper baseline does not support " + ", ".join(unsupported))
    policy_path = env_cfg.get("low_policy_path", "")
    if not isinstance(policy_path, str) or not policy_path.lower().endswith(".onnx"):
        raise ValueError("D1/Piper env.low_policy_path must point to the exported .onnx policy")


def validate_shape_bank(asset):
    """Record the exact offline inputs for a new bank and check them on replay."""
    import hashlib
    path = Path(asset["shapeBank"])
    if not path.is_file():
        raise FileNotFoundError(f"Missing shape bank: {path}. Generate or copy it before training/evaluation.")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if asset.setdefault("shapeBankSha256", digest) != digest:
        raise ValueError(f"Shape bank {path} differs from the file used for this checkpoint")


def apply_arm_limit_config(cfg, args, saved=None, *, is_eval=False):
    """Resolve the D1 joint-limit reward independently of the policy architecture."""
    penalty = getattr(args, "arm_limit_penalty", None)
    start = getattr(args, "arm_limit_start_deg", None)
    reward = cfg.get("reward", {})
    scales = reward.get("scales", {})
    if saved is not None:
        # The launcher may pass a fresh base recipe when resuming a run.
        metadata, _, source = saved
        saved_scale = source.get("scales", {}).get("arm_limit")
        saved_penalty = -saved_scale if saved_scale is not None else metadata.get("arm_limit_penalty")
        saved_start = source.get("armLimitStartDeg", metadata.get("arm_limit_start_deg"))
        if is_eval or args.resume:
            if penalty is not None and penalty != (saved_penalty or 0.):
                raise ValueError("--arm_limit_penalty conflicts with the saved reward")
            if start is not None and start != (saved_start if saved_start is not None else 10.):
                raise ValueError("--arm_limit_start_deg conflicts with the saved reward")
            scales.pop("arm_limit", None)
            reward.pop("armLimitStartDeg", None)
        if penalty is None:
            penalty = saved_penalty
        if start is None:
            start = saved_start
    if penalty is None and start is None and "arm_limit" not in scales and "armLimitStartDeg" not in reward:
        return
    if cfg["env"].get("robotProfile") != "d1_piper_l":
        raise ValueError("The arm limit reward requires --robot_profile d1_piper_l")
    if start is None:
        start = reward.get("armLimitStartDeg", 10.)
    if isinstance(start, bool) or not isinstance(start, (int, float)) or not math.isfinite(start) or start <= 0:
        raise ValueError("--arm_limit_start_deg / reward.armLimitStartDeg must be positive and finite")
    if penalty is not None:
        if not math.isfinite(penalty) or penalty < 0:
            raise ValueError("--arm_limit_penalty must be nonnegative and finite")
        reward.setdefault("scales", {})["arm_limit"] = -penalty
    elif "arm_limit" in scales:
        scale = scales["arm_limit"]
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale > 0:
            raise ValueError("reward.scales.arm_limit must be nonpositive and finite")
    reward["armLimitStartDeg"] = start
    cfg["reward"] = reward


def apply_wheel_table_config(cfg, args, saved=None, *, is_eval=False):
    """Restore the two independent Level02 costs, including old contact-only runs."""
    for name in ("wheel_table", "wheel_prediction"):
        _apply_wheel_penalty(cfg, args, name, saved, is_eval)


def _apply_wheel_penalty(cfg, args, name, saved, is_eval):
    env = cfg["env"]
    option = name + "_penalty"
    penalty = getattr(args, option, None)
    scales = cfg.get("reward", {}).get("scales", {})
    if saved is not None:
        metadata, saved_env, reward = saved
        saved_scale = reward.get("scales", {}).get(name)
        saved_penalty = -saved_scale if saved_scale is not None else metadata.get(option)
        if is_eval or args.resume:
            if penalty is not None and penalty != (saved_penalty or 0.):
                raise ValueError(f"--{option} conflicts with the saved reward")
            scales.pop(name, None)
            # An explicit cross-level evaluation has no conveyor side tables.
            if is_eval and penalty is None and getattr(args, "motion_level", None) in ("Level01", "Level03"):
                return
            if saved_penalty and getattr(args, "motion_level", None) is None:
                # A fresh base recipe can default to Level03 even for a Level02 run.
                level = saved_env.get("D1_bench_task_level") or metadata.get("motion_level")
                if level:
                    env["D1_bench_task_level"] = level
        if penalty is None:
            penalty = saved_penalty
    if penalty is None and name not in scales:
        return
    if penalty is not None:
        if not math.isfinite(penalty) or penalty < 0:
            raise ValueError(f"--{option} must be nonnegative and finite")
        scales = cfg.setdefault("reward", {}).setdefault("scales", {})
        scales[name] = -penalty
    scale = scales[name]
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale > 0:
        raise ValueError(f"reward.scales.{name} must be nonpositive and finite")
    if scale and (env.get("robotProfile") != "d1_piper_l" or env.get("D1_bench_task_level") != "Level02"):
        raise ValueError(f"--{option} requires --robot_profile d1_piper_l and --motion_level Level02")


STABLE_GRIP_DEFAULTS = {
    "enabled": False, "forceThreshold": 0.5, "clearanceThreshold": 0.02, "holdSeconds": 1.5,
}
STABLE_GRIP_SCALES = {"grip": 5.0, "lifting": 2.0, "pick_up": 50.0}


def validate_stable_grip_task(env_cfg):
    """Keep the D1 grip task consistent across training, simulation and evaluation."""
    if (env_cfg.get("robotProfile") != "d1_piper_l" or
            env_cfg.get("D1_bench_task_level") not in ("Level01", "Level02", "Level03")):
        raise ValueError("--stable_grip requires --robot_profile d1_piper_l "
                         "and --motion_level Level01, Level02 or Level03")


def stable_grip_config(env_cfg):
    """Read the moving table or conveyor grip criterion. Older YAMLs retain height-based success."""
    supplied = env_cfg.get("stableGrip", {})
    if not isinstance(supplied, dict) or supplied.keys() - STABLE_GRIP_DEFAULTS.keys():
        raise ValueError(f"env.stableGrip expects a mapping with keys from {sorted(STABLE_GRIP_DEFAULTS)}")
    settings = dict(STABLE_GRIP_DEFAULTS, **supplied)
    if type(settings["enabled"]) is not bool:
        raise ValueError("env.stableGrip.enabled must be a boolean")
    for name in ("forceThreshold", "clearanceThreshold", "holdSeconds"):
        value = settings[name]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"env.stableGrip.{name} must be positive and finite")
    return settings


def apply_stable_grip_config(cfg, args, saved=None, *, is_eval=False):
    """Restore the saved task definition together with its reward scales."""
    env = cfg["env"]
    requested = getattr(args, "stable_grip", None)
    if env.get("robotProfile") != "d1_piper_l" and "stableGrip" not in env and not requested:
        return
    saved_scales = {}
    if args.checkpoint and (is_eval or args.resume):
        metadata, saved_env, saved_reward = saved or ({}, {}, {})
        settings = stable_grip_config(saved_env)
        if "stableGrip" not in saved_env:
            settings["enabled"] = bool(metadata.get("stable_grip", False))
        if requested is not None and requested != settings["enabled"]:
            flag = "--stable_grip" if requested else "--no_stable_grip"
            raise ValueError(f"{flag} conflicts with the checkpoint's saved success rule")
        if settings["enabled"] and getattr(args, "motion_level", None) is None:
            env["D1_bench_task_level"] = (saved_env.get("D1_bench_task_level")
                                         or metadata.get("motion_level") or "Level02")
        saved_scales = saved_reward.get("scales", {})
    else:
        settings = stable_grip_config(env)
        if requested is not None:
            settings["enabled"] = requested
    env["stableGrip"] = settings
    if not settings["enabled"]:
        scales = cfg.get("reward", {}).get("scales", {})
        # A previously resolved stable-grip YAML may be reused for a legacy run.
        if "grip" in scales:
            scales.pop("grip")
            scales.update(lifting=0.8, pick_up=50.0)
        for key in ("lifting", "pick_up"):
            if key in saved_scales:
                scales[key] = saved_scales[key]
        return
    validate_stable_grip_task(env)
    reward = cfg.setdefault("reward", {})
    if (getattr(args, "approach_shaping", None) or reward.get("approachShaping", "record")) != "record":
        raise ValueError("--stable_grip replaces the lift reward and requires --approach_shaping record")
    scales = reward.setdefault("scales", {})
    for key, default in STABLE_GRIP_SCALES.items():
        scales[key] = saved_scales.get(key, default)


POSE_AXIS_MODES = ("axis", "axis_no_lateral", "axis_no_approach", "axis_no_closing", "axis_endpoint")
POSE_PRIOR_MODES = ("off", "full", "position", "unconditional", "geometry") + POSE_AXIS_MODES
POSE_PRIOR_MAPPINGS = ("amp", "sigmoid")
POSE_PRIOR_REWARD_MODES = ("absolute", "rotation_delta", "stepwise")
POSE_GUIDANCE_MODES = ("off", "four", "geometry", "position", "rotation")
POSE_GUIDANCE_VERSIONS = ("v1", "v2", "v3", "v3_static", "v3_gated", "v3_wrist")
POSE_GUIDANCE_TIMINGS = ("off", "adaptive", "selected", "always")
ARM_STEP_CONTROLS = ("legacy", "rebase", "bounded")
RAY_VERSIONS = ("v1", "v2")
POSE_PRIOR_DEFAULTS = {
    "mode": "off", "mapping": "amp", "weight": 0.5, "startDistance": 0.20, "fullDistance": 0.10,
    "rewardMode": "absolute", "stepRewardClip": 0.3, "jointApproach": False, "useBackoff": True,
    "rayApproach": False, "rayVersion": "v1", "rayBeta": 1.0,
    "guardedStep": False, "coldStartV4": True,
    "guidance": "off", "guidanceVersion": "v1", "guidanceTiming": "off", "guidanceFreeAxes": False,
    "guidanceWeight": 0.3, "guidanceMargin": 0.1,
    "guidanceStart": 1.0, "guidanceEnd": 0.20, "guidanceBackoff": 0.10,
    "guidanceTurnDeg": 10.0, "guidanceMinDeg": 15.0,
    "episodeCap": 5.0, "batchSize": 1024, "updates": 4, "learningRate": 1.e-4,
    "gradientPenalty": 10.0, "axisSigma": 0.05,
}
POSE_PRIOR_ARGS = {
    "mapping": "pose_prior_mapping", "axisSigma": "pose_prior_axis_sigma",
    "rewardMode": "pose_prior_reward_mode", "stepRewardClip": "pose_prior_step_reward_clip",
    "jointApproach": "joint_approach", "useBackoff": "pose_backoff",
    "rayApproach": "ray_approach", "rayVersion": "ray_version", "rayBeta": "ray_beta",
    "guardedStep": "guarded_step", "coldStartV4": "cold_start_v4",
    "guidance": "pose_guidance", "guidanceVersion": "pose_guidance_version",
    "guidanceTiming": "pose_guidance_timing",
    "guidanceFreeAxes": "pose_guidance_free_axes",
    "guidanceWeight": "pose_guidance_weight",
    "guidanceMargin": "pose_guidance_margin", "guidanceStart": "pose_guidance_start",
    "guidanceEnd": "pose_guidance_end", "guidanceBackoff": "pose_guidance_backoff",
    "guidanceTurnDeg": "pose_guidance_turn_deg", "guidanceMinDeg": "pose_guidance_min_deg",
    "mode": "pose_prior", "weight": "pose_prior_weight", "startDistance": "pose_prior_start_distance",
    "fullDistance": "pose_prior_full_distance", "episodeCap": "pose_prior_episode_cap",
    "batchSize": "pose_prior_batch_size", "updates": "pose_prior_updates",
    "learningRate": "pose_prior_lr", "gradientPenalty": "pose_prior_gradient_penalty",
}


def pose_prior_config(env_cfg, overrides=None):
    """Resolve training-only settings. Pre-prior checkpoints default to plain ESRA."""
    supplied = env_cfg.get("posePrior", {})
    if not isinstance(supplied, dict) or supplied.keys() - POSE_PRIOR_DEFAULTS.keys():
        raise ValueError(f"env.posePrior expects a mapping with keys from {sorted(POSE_PRIOR_DEFAULTS)}")
    if overrides and overrides.get("mode") == "off":
        # Clear discriminator-specific choices inherited from a training YAML.
        overrides = {"rewardMode": "absolute", "useBackoff": True, "guardedStep": False, **overrides}
    if overrides and overrides.get("guardedStep") is False:
        # Returning to the old method drops saved guarded-step options.
        overrides = {"coldStartV4": True, "guidance": "off", **overrides}
    if overrides and overrides.get("guidance") == "off":
        overrides = {"guidanceVersion": "v1", "guidanceTiming": "off", "guidanceFreeAxes": False, **overrides}
    if overrides and overrides.get("jointApproach") is False:
        overrides = {"rayApproach": False, **overrides}
    explicit = {**supplied, **(overrides or {})}
    settings = dict(POSE_PRIOR_DEFAULTS)
    if explicit.get("rewardMode") == "rotation_delta":
        settings.update(mapping="sigmoid", weight=4.0)
    elif explicit.get("rewardMode") == "stepwise":
        settings.update(mapping="sigmoid", startDistance=.40)
    settings.update(explicit)
    if settings["mode"] is False:  # PyYAML treats an unquoted off as a boolean.
        settings["mode"] = "off"
    if settings["guidance"] is False:
        settings["guidance"] = "off"
    if settings["guidanceTiming"] is False:
        settings["guidanceTiming"] = "off"
    if settings["guidance"] not in POSE_GUIDANCE_MODES:
        raise ValueError(f"env.posePrior.guidance must be one of {POSE_GUIDANCE_MODES}")
    if settings["guidanceVersion"] not in POSE_GUIDANCE_VERSIONS:
        raise ValueError(f"env.posePrior.guidanceVersion must be one of {POSE_GUIDANCE_VERSIONS}")
    if settings["guidanceTiming"] not in POSE_GUIDANCE_TIMINGS:
        raise ValueError(f"env.posePrior.guidanceTiming must be one of {POSE_GUIDANCE_TIMINGS}")
    if settings["mode"] not in POSE_PRIOR_MODES:
        raise ValueError(f"env.posePrior.mode must be one of {POSE_PRIOR_MODES}")
    if settings["mapping"] not in POSE_PRIOR_MAPPINGS:
        raise ValueError(f"env.posePrior.mapping must be one of {POSE_PRIOR_MAPPINGS}")
    if settings["rewardMode"] not in POSE_PRIOR_REWARD_MODES:
        raise ValueError(f"env.posePrior.rewardMode must be one of {POSE_PRIOR_REWARD_MODES}")
    if settings["rewardMode"] == "rotation_delta" and settings["mode"] not in ("full", "unconditional"):
        raise ValueError("env.posePrior.rewardMode rotation_delta requires --pose_prior full or unconditional")
    for name in ("jointApproach", "rayApproach", "useBackoff", "guardedStep", "coldStartV4",
                 "guidanceFreeAxes"):
        if type(settings[name]) is not bool:
            raise ValueError(f"env.posePrior.{name} must be a boolean")
    if settings["rayApproach"] and not settings["jointApproach"]:
        raise ValueError("--ray_approach requires --joint_approach")
    if settings["rayVersion"] not in RAY_VERSIONS:
        raise ValueError(f"env.posePrior.rayVersion must be one of {RAY_VERSIONS}")
    guidance_version = settings["guidanceVersion"]
    if settings["guidanceTiming"] != "off" and not (
            guidance_version == "v2" and settings["guidance"] in ("four", "geometry", "rotation")
            and settings["rayApproach"] and settings["rayVersion"] == "v2"):
        raise ValueError("--pose_guidance_timing requires --pose_guidance_version v2 with "
                         "--pose_guidance four, geometry or rotation and --ray_approach --ray_version v2")
    if settings["guidanceFreeAxes"] and not (
            guidance_version.startswith("v3") and settings["guidance"] in ("four", "geometry", "rotation")):
        raise ValueError("--pose_guidance_free_axes requires v3 wrist guidance (four, geometry or rotation)")
    if guidance_version != "v1":
        requires = f"--pose_guidance_version {guidance_version} requires"
        if settings["guidance"] == "off":
            raise ValueError(f"{requires} --pose_guidance four, geometry, position or rotation")
        if not settings["rayApproach"] or settings["rayVersion"] != "v2":
            raise ValueError(f"{requires} --ray_approach --ray_version v2")
    if settings["guardedStep"]:
        if settings["rewardMode"] != "stepwise":
            raise ValueError("--guarded_step requires env.posePrior.rewardMode stepwise")
        if not settings["useBackoff"]:
            settings["coldStartV4"] = False  # No reference bank is available.
    elif not settings["coldStartV4"]:
        raise ValueError("--no_cold_start_v4 requires --guarded_step")
    if settings["rewardMode"] == "stepwise":
        # The sample bins end at 40 cm and the zero-score offset is specific to sigmoid.
        if settings["mode"] != "full" or settings["mapping"] != "sigmoid" or settings["startDistance"] != .40:
            raise ValueError("env.posePrior.rewardMode stepwise requires --pose_prior full, sigmoid mapping "
                             "and startDistance 0.40")
    elif not settings["useBackoff"]:
        raise ValueError("--no_pose_backoff requires env.posePrior.rewardMode stepwise")
    if settings["guidance"] != "off" and not (
            settings["guardedStep"] and settings["useBackoff"] and settings["jointApproach"]):
        raise ValueError("--pose_guidance requires --guarded_step --pose_backoff --joint_approach")
    for name in ("batchSize", "updates"):
        if type(settings[name]) is not int or settings[name] <= 0:
            raise ValueError(f"env.posePrior.{name} must be a positive integer")
    if settings["guardedStep"] and settings["batchSize"] < 5:
        raise ValueError("env.posePrior.batchSize must be at least 5 for --guarded_step (one complete pack)")
    for name in ("weight", "startDistance", "fullDistance", "episodeCap", "learningRate", "gradientPenalty",
                 "axisSigma", "stepRewardClip", "rayBeta", "guidanceWeight", "guidanceMargin", "guidanceStart",
                 "guidanceEnd", "guidanceBackoff", "guidanceTurnDeg", "guidanceMinDeg"):
        value = settings[name]
        positive = name in ("startDistance", "episodeCap", "learningRate", "axisSigma", "stepRewardClip",
                            "guidanceMargin", "guidanceBackoff", "guidanceTurnDeg")
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
            sign = "positive" if positive else "nonnegative"
            raise ValueError(f"env.posePrior.{name} must be {sign} and finite")
    if settings["rewardMode"] != "stepwise" and settings["fullDistance"] >= settings["startDistance"]:
        raise ValueError("env.posePrior.fullDistance must be smaller than env.posePrior.startDistance")
    if settings["guidanceEnd"] >= settings["guidanceStart"]:
        raise ValueError("env.posePrior.guidanceEnd must be smaller than guidanceStart")
    if settings["guidanceBackoff"] > .20:
        raise ValueError("env.posePrior.guidanceBackoff exceeds the 20 cm V4 reference range")
    if settings["guidanceTurnDeg"] > 180 or settings["guidanceMinDeg"] >= 180:
        raise ValueError("env.posePrior guidance angles must not exceed a half turn")
    return settings


def apply_pose_prior_config(cfg, args, saved=None, *, is_eval=False):
    env = cfg["env"]
    if is_eval:
        # A saved training YAML can enable the discriminator. Playback never needs it.
        env["posePrior"] = dict(POSE_PRIOR_DEFAULTS)
        return
    overrides = {key: getattr(args, flag) for key, flag in POSE_PRIOR_ARGS.items()
                 if getattr(args, flag, None) is not None}
    if args.resume and saved is not None:
        metadata, saved_env, _ = saved
        if "posePrior" not in saved_env:
            saved_env = {"posePrior": {key: metadata[flag] for key, flag in POSE_PRIOR_ARGS.items()
                                       if metadata.get(flag) is not None}}
        settings = pose_prior_config(saved_env)
        for key, value in overrides.items():
            if value != settings[key]:
                raise ValueError(f"--{POSE_PRIOR_ARGS[key]} conflicts with the saved pose prior")
    else:
        settings = pose_prior_config(env, overrides)
    if settings["mode"] != "off" or settings["jointApproach"]:
        if env.get("robotProfile") != "d1_piper_l" or not env.get("stableGrip", {}).get("enabled"):
            raise ValueError("--pose_prior and --joint_approach require --robot_profile d1_piper_l and --stable_grip")
    if settings["jointApproach"]:
        scales = cfg["reward"]["scales"]
        if not scales.get("approaching", 0.) > 0:
            raise ValueError("--joint_approach requires a positive reward.scales.approaching")
        scales["ee_orn"] = 0.
    if settings["guidance"] != "off" and env.get("graspAblation") != "aligned_t":
        raise ValueError("--pose_guidance requires --grasp_ablation aligned_t")
    env["posePrior"] = settings


def apply_arm_step_control(env, args, saved=None, *, is_eval=False):
    """Restore the execution interface independently of training-only pose guidance."""
    requested = getattr(args, "arm_step_control", None)
    if saved is not None and (is_eval or args.resume):
        metadata, saved_env, _ = saved
        mode = saved_env.get("armStepControl", metadata.get("arm_step_control") or "legacy")
        if requested is not None and requested != mode:
            raise ValueError("--arm_step_control conflicts with the saved arm controller")
    else:
        mode = env.get("armStepControl", "legacy") if requested is None else requested
    if mode not in ARM_STEP_CONTROLS:
        raise ValueError(f"env.armStepControl must be one of {ARM_STEP_CONTROLS}")
    if mode != "legacy":
        if env.get("robotProfile") != "d1_piper_l" or env.get("armOrientationRepresentation") != "rotation6d":
            raise ValueError("--arm_step_control requires D1/Piper with rotation6d")
        prior = env["posePrior"]
        if prior["guidance"] != "off" and not prior["guidanceVersion"].startswith("v3"):
            raise ValueError("--arm_step_control rebase/bounded requires v3 guidance or --pose_guidance off")
    if env.get("robotProfile") == "d1_piper_l":
        env["armStepControl"] = mode


YAW_CURRICULUM_MODES = ("off", "adaptive", "repeat")
YAW_CURRICULUM_DEFAULTS = {
    "mode": "off", "metrics": False, "fraction": .25, "offsetDeg": 20., "maxEpisodes": 16,
}
YAW_CURRICULUM_ARGS = {
    "mode": "yaw_curriculum", "metrics": "yaw_curriculum_metrics",
    "fraction": "yaw_curriculum_fraction", "offsetDeg": "yaw_curriculum_offset_deg",
    "maxEpisodes": "yaw_curriculum_max_episodes",
}


def apply_yaw_curriculum_config(env, args, saved=None, *, is_eval=False):
    """Only a new training run can change the reset distribution of a checkpoint."""
    overrides = {k: getattr(args, flag) for k, flag in YAW_CURRICULUM_ARGS.items()
                 if getattr(args, flag, None) is not None}
    if env.get("robotProfile") != "d1_piper_l" and "yawCurriculum" not in env and not overrides:
        return
    if is_eval:
        env["yawCurriculum"] = dict(YAW_CURRICULUM_DEFAULTS)
        return
    restoring = args.resume and saved is not None
    if restoring:
        metadata, saved_env, _ = saved
        saved_args = {k: metadata[flag] for k, flag in YAW_CURRICULUM_ARGS.items() if metadata.get(flag) is not None}
        supplied = saved_env.get("yawCurriculum", saved_args)
    else:
        supplied = env.get("yawCurriculum", {})
    if not isinstance(supplied, dict) or supplied.keys() - YAW_CURRICULUM_DEFAULTS.keys():
        raise ValueError(f"env.yawCurriculum expects a mapping with keys from {sorted(YAW_CURRICULUM_DEFAULTS)}")
    settings = {**YAW_CURRICULUM_DEFAULTS, **supplied}
    if settings["mode"] is False:  # unquoted YAML off
        settings["mode"] = "off"
    if restoring:
        for key, value in overrides.items():
            if settings[key] != value:
                raise ValueError(f"--{YAW_CURRICULUM_ARGS[key]} conflicts with the saved yaw curriculum")
    settings.update(overrides)
    if settings["mode"] not in YAW_CURRICULUM_MODES or type(settings["metrics"]) is not bool:
        raise ValueError(f"env.yawCurriculum requires mode in {YAW_CURRICULUM_MODES} and boolean metrics")
    for field, upper in (("fraction", 1.), ("offsetDeg", 180.)):
        value = settings[field]
        if type(value) not in (int, float) or not 0 < value <= upper:
            raise ValueError(f"env.yawCurriculum.{field} must be in (0, {upper}]")
    if type(settings["maxEpisodes"]) is not int or settings["maxEpisodes"] < 1:
        raise ValueError("env.yawCurriculum.maxEpisodes must be a positive integer")
    if settings["mode"] != "off":
        settings["metrics"] = True
    if settings["metrics"]:
        prior = env["posePrior"]
        if (env.get("D1_bench_task_level") != "Level02" or not env.get("stableGrip", {}).get("enabled")
                or prior["guidance"] != "four" or prior["guidanceVersion"] != "v2"
                or not prior["rayApproach"] or prior["rayVersion"] != "v2"):
            raise ValueError("--yaw_curriculum requires Level02 stable-grip Four2 + Ray V2")
        recipe = Path(__file__).resolve().parents[1] / "data/cfg/DQ_teacher_d1_piper_shapes28.yaml"
        subset = yaml.safe_load(recipe.read_text())
        asset = env["asset"]
        if (list(select_objects(asset["asset_multi"], args.object_name)) != subset["objects"]
                or Path(asset.get("shapeBank") or "").name != Path(subset["shapeBank"]).name):
            raise ValueError("--yaw_curriculum requires the V4 bank and the ordered shapes28 object set")
    env["yawCurriculum"] = settings
    for key, flag in YAW_CURRICULUM_ARGS.items():
        setattr(args, flag, settings[key])


def configure_teacher_experiment(cfg, args, is_eval=False, strict_eval=False):
    """Apply entrypoint overrides without changing the planned reward horizon."""
    if args.timesteps <= 0:
        raise ValueError("--timesteps must be positive")
    if args.stop_after is not None and args.stop_after <= 0:
        raise ValueError("--stop_after must be positive")
    env_cfg = cfg["env"]
    apply_teacher_robot_config(cfg, args)
    saved = None
    bank = getattr(args, "shape_bank", None)
    asset = env_cfg.get("asset", {})
    if bank is not None:
        if not asset.get("shapeBank") or not bank.strip():
            raise ValueError("--shape_bank requires an NPZ path and a shape-set experiment")
        asset["shapeBank"] = str(Path(bank).expanduser())
    if env_cfg.get("robotProfile") == "d1_piper_l":
        # The launcher passes the current YAML even on resume. Old runs have
        # no compactTeacherObs key and must keep their original input shapes.
        if args.checkpoint:
            saved = _saved_teacher_settings(args.checkpoint)
            if saved is not None:
                saved_asset = saved[1].get("asset", {})
                saved_bank = saved_asset.get("shapeBank") or saved[0].get("shape_bank")
                if saved_bank:
                    if not asset.get("shapeBank"):
                        raise ValueError("Use the shape-set config associated with this checkpoint")
                    if bank is not None and Path(asset["shapeBank"]).resolve() != Path(saved_bank).resolve():
                        raise ValueError("--shape_bank conflicts with the checkpoint's saved shape bank")
                    asset["shapeBank"] = saved_bank
                    if "shapeBankSha256" in saved_asset:
                        asset["shapeBankSha256"] = saved_asset["shapeBankSha256"]
                elif bank is not None and saved_asset:
                    raise ValueError("--shape_bank conflicts with a checkpoint trained without a shape bank")
                env_cfg["compactTeacherObs"] = saved[1].get("compactTeacherObs", False)
                # The policy architecture and local correction ranges belong to
                # the checkpoint, even when the launcher passes the base recipe.
                hybrid = dict(saved[1].get("hybridGrasp", {}))
                enabled = hybrid.get("enabled", saved[0].get("hybrid_grasp") or False)
                requested = getattr(args, "hybrid_grasp", None)
                if requested == "wide":
                    if any(hybrid.get(k) != v for k, v in HYBRID_WIDE_PROFILE.items()):
                        raise ValueError("--hybrid_grasp wide conflicts with the saved grasp settings")
                    requested = True
                if requested not in (None, enabled):
                    raise ValueError("--hybrid_grasp conflicts with the checkpoint's policy architecture")
                for key, argument in HYBRID_OPTION_ARGS.items():
                    # Older checkpoints use the defaults for missing options.
                    if key not in hybrid and saved[0].get(argument) is not None:
                        hybrid[key] = saved[0][argument]
                    if key in ("executionFeedback", "speedMode") and hybrid.get(key) is False:
                        hybrid[key] = "off"  # PyYAML reads unquoted off as False.
                    requested = getattr(args, argument, None)
                    if requested is not None and requested != hybrid.get(key, HYBRID_GRASP_DEFAULTS[key]):
                        raise ValueError(f"--{argument} conflicts with the checkpoint's saved grasp settings")
                env_cfg["hybridGrasp"] = dict(hybrid, enabled=enabled)
        if not isinstance(env_cfg.setdefault("compactTeacherObs", False), bool):
            raise ValueError("env.compactTeacherObs must be a boolean")
    # Ablations must be reconstructed before building a policy, including when
    # evaluating outside the launcher or resuming with a fresh base YAML.
    variant = getattr(args, "grasp_ablation", None)
    if saved is not None and (is_eval or args.resume):
        stored = saved[1].get("graspAblation", saved[0].get("grasp_ablation"))
        if variant is not None and variant != stored:
            raise ValueError("--grasp_ablation conflicts with the saved policy")
        variant = stored
    elif variant is None:
        variant = env_cfg.get("graspAblation")
    if variant is not None:
        if variant not in GRASP_ABLATIONS:
            raise ValueError(f"Unknown env.graspAblation: {variant}")
        env_cfg["graspAblation"] = variant
    else:
        env_cfg.pop("graspAblation", None)
    apply_arm_limit_config(cfg, args, saved, is_eval=is_eval)
    if getattr(args, "motion_level", None) is not None:
        env_cfg["D1_bench_task_level"] = args.motion_level
    if saved is not None and (args.resume or is_eval):
        saved_level = saved[1].get("D1_bench_task_level") or saved[0].get("motion_level")
        # A normalized action's physical speed and the conveyor geometry are part
        # of the saved experiment, even if a launcher passes today's base YAML.
        if "baseCommandVelocityLimit" in saved[1]:
            env_cfg["baseCommandVelocityLimit"] = saved[1]["baseCommandVelocityLimit"]
        if saved_level == "Level02":
            if args.motion_level is None:
                env_cfg["D1_bench_task_level"] = saved_level
            if env_cfg["D1_bench_task_level"] == "Level02":
                env_cfg["level02Conveyor"] = dict(saved[1].get("level02Conveyor", {}))
        if saved_level == "Level01":
            if args.motion_level is None:
                env_cfg["D1_bench_task_level"] = saved_level
            if env_cfg["D1_bench_task_level"] == "Level01":
                env_cfg["level01Motion"] = level01_motion_config(saved[1])
    apply_wheel_table_config(cfg, args, saved, is_eval=is_eval)
    apply_stable_grip_config(cfg, args, saved, is_eval=is_eval)
    apply_pose_prior_config(cfg, args, saved, is_eval=is_eval)
    apply_arm_step_control(env_cfg, args, saved, is_eval=is_eval)
    apply_yaw_curriculum_config(env_cfg, args, saved, is_eval=is_eval)
    if getattr(args, "level03_preset", None) is not None:
        apply_level03_preset(env_cfg, args.level03_preset)
    env_cfg["level03Motion"] = level03_motion_config(env_cfg)
    reset_cfg = level03_reset_config(env_cfg)
    if reset_cfg is not None:
        env_cfg["level03Reset"] = reset_cfg
    apply_actor_history_config(cfg, args)
    apply_critic_history_config(cfg, args)
    sgs = dict(SGS_DEFAULTS)
    sgs.update(env_cfg.get("sgs", {}))
    if args.sgs_mode is not None:
        sgs["mode"] = args.sgs_mode
    if args.sgs_bank is not None:
        sgs["bank_path"] = args.sgs_bank
    if sgs["mode"] not in ("disabled", "uniform", "sgs"):
        raise ValueError("env.sgs.mode must be disabled, uniform, or sgs")
    if sgs["mode"] != "disabled" and env_cfg["level03Motion"]["rollingStart"]:
        raise ValueError("SGS banks replay carrier states recorded from rest; "
                         "env.level03Motion.rollingStart needs env.sgs.mode disabled")
    if sgs["bank_size"] is not None and (type(sgs["bank_size"]) is not int or sgs["bank_size"] <= 0):
        raise ValueError("env.sgs.bank_size must be null (automatic) or a positive integer")
    sgs["seed"] = args.seed
    env_cfg["sgs"] = sgs
    cfg["seed"] = args.seed
    success_mode = args.success_mode or env_cfg.get("successMode", "hold")
    if success_mode not in ("legacy", "hold"):
        raise ValueError("successMode must be legacy or hold")
    # Keep old commands/configurations readable while using one success rule
    # for ordinary resets, bank resets and evaluation.
    env_cfg["successMode"] = "hold"
    env_cfg.setdefault("holdSteps", 10)
    if type(env_cfg["holdSteps"]) is not int or env_cfg["holdSteps"] <= 0:
        raise ValueError("holdSteps must be a positive integer")

    if strict_eval:
        if not is_eval or not args.checkpoint or args.resume:
            raise ValueError("Strict evaluation requires --checkpoint and does not accept --resume")
        if args.eval_episodes <= 0:
            raise ValueError("--eval_episodes must be positive")
        if args.task not in ("", "B1Z1PickMulti"):
            raise ValueError("Strict SGS evaluation supports --task B1Z1PickMulti")
        if args.object_name not in (None, "sugar_box"):
            raise ValueError("Strict SGS evaluation supports --object_name sugar_box")
        args.task = "B1Z1PickMulti"
        args.object_name = "sugar_box"
        sgs["mode"] = "disabled"
        env_cfg.update({"terrainType": "plane", "D1_bench_task_level": "Level02",
                        "robotStartDistanceRange": [2.0, 2.0], "maxEpisodeLength": 100})
    elif is_eval and sgs["mode"] != "disabled":
        raise ValueError("Use eval_sgs_teacher.py for original-task evaluation; training-bank sampling is disabled there")

    if not is_eval and sgs["mode"] != "disabled":
        if args.resume or args.checkpoint:
            raise ValueError("SGS/uniform-bank training currently starts from scratch; --resume/--checkpoint cannot restore sampler state")
        if args.task != "B1Z1PickMulti" or args.object_name != "sugar_box":
            raise ValueError("SGS training requires --task B1Z1PickMulti --object_name sugar_box")
        if not sgs["bank_path"] or not Path(sgs["bank_path"]).is_file():
            raise ValueError("SGS training requires an existing validated bank via --sgs_bank or env.sgs.bank_path")
        # The bank loader validates the schema, source task, and physical validation.
    if env_cfg.get("robotProfile") == "d1_piper_l" and env_cfg["D1_bench_task_level"] == "Level01":
        env_cfg["level01Motion"] = level01_motion_config(env_cfg)
    if env_cfg.get("robotProfile") == "d1_piper_l" and env_cfg["D1_bench_task_level"] == "Level02":
        env_cfg["level02Conveyor"] = level02_conveyor_config(env_cfg)
        # Apply before saving the experiment and constructing PhysX. Preserve a
        # stricter scene-wide limit if one was explicitly set.
        cap = env_cfg["level02Conveyor"]["maxDepenetrationVelocity"]
        physx = cfg.setdefault("sim", {}).setdefault("physx", {})
        physx["max_depenetration_velocity"] = min(physx.get("max_depenetration_velocity", cap), cap)
    apply_tsil_config(cfg, args, is_eval=is_eval)
    return cfg


def teacher_run_end(planned_timesteps, initial_timestep=0, stop_after=None):
    """Return the loop end; callers keep args.timesteps as the total plan."""
    if planned_timesteps <= initial_timestep:
        raise ValueError("--timesteps must exceed the checkpoint step (it is the total plan, not remaining steps)")
    if stop_after is None:
        return planned_timesteps
    if stop_after <= 0:
        raise ValueError("--stop_after must be positive")
    return min(planned_timesteps, initial_timestep + stop_after)

def load_cfg(file_path):
    with open(os.path.join(os.getcwd(), file_path)) as f:
        cfg = yaml.safe_load(f)
    # Shape-set recipes inherit the active D1 settings. Saved runs contain
    # the fully resolved configuration and do not consult the recipe again.
    if "shapeSubsetOf" in cfg:
        # Select after resolving both original and added objects, including
        # mesh offsets, resting rotations and the original grasp indices.
        names = cfg["objects"]
        if not names or len(set(names)) != len(names):
            raise ValueError("A shape subset requires a nonempty list of unique object names")
        parent = load_cfg(Path(file_path).with_name(cfg["shapeSubsetOf"]))
        asset = parent["env"]["asset"]
        asset["asset_multi"] = select_objects(asset["asset_multi"], ",".join(names))
        asset["shapeBank"] = cfg["shapeBank"]
        return parent
    if "keepOnlyFrom" in cfg:
        # Use the same ordered keep list, recentered URDFs and PointNet features.
        cfg = yaml.safe_load(Path(file_path).with_name(cfg["keepOnlyFrom"]).read_text())
        cfg["add"] = {}
    if "shapeSetFor" in cfg:
        recipe = cfg
        cfg = yaml.safe_load(Path(file_path).with_name(recipe["shapeSetFor"]).read_text())
        asset = cfg["env"]["asset"]
        selected = {name: asset["asset_multi"][name] for name in recipe["keep"]}
        for name, correction in recipe.get("recenter", {}).items():
            selected[name].update(correction, urdf=f"d1_shapes/{name}.urdf")
        for name, entry in recipe["add"].items():
            if name in selected:
                raise ValueError(f"Duplicate shape representative {name}")
            entry["urdf"] = (f"d1_shapes/{name}.urdf" if "offset" in entry
                             else f"{entry['source']}/{name}/model.urdf")
            selected[name] = entry
        asset.update(asset_multi=selected, shapeBank=recipe["shapeBank"])
    return cfg

def copy_cfg(file_path, target_path, cfg=None):
    import subprocess
    Path(target_path).mkdir(parents=True, exist_ok=True)
    if cfg is not None:
        with open(Path(target_path) / Path(file_path).name, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        return
    subprocess.run(["cp", file_path, target_path])


def select_objects(asset_multi, spec=None):
    """The env.asset.asset_multi entries that --object_name selects.

    spec: None or "all" (every listed object, in YAML order), one name, or a
    comma-separated list (kept in the given order, repeats dropped). Environment
    i gets object i % len(selection); grasp predictions follow the same order
    through each object's dict_idx, so two entries must not share one.
    """
    if not asset_multi:
        raise ValueError("env.asset.asset_multi lists no objects")
    if spec is None or spec.strip() == "all":
        names = list(asset_multi)
    else:
        names = list(dict.fromkeys(name.strip() for name in spec.split(",") if name.strip()))
        if not names:
            raise ValueError("--object_name needs an object name, a comma-separated list, or all")
        unknown = [name for name in names if name not in asset_multi]
        if unknown:
            raise ValueError(f"Unknown --object_name {', '.join(map(repr, unknown))}. "
                             f"Available objects: {', '.join(asset_multi)}")
    selected = {name: asset_multi[name] for name in names}
    indices = [entry["dict_idx"] for entry in selected.values()]
    if len(set(indices)) != len(indices):
        raise ValueError(f"Selected objects share a dict_idx (grasp prediction file): {indices}")
    return selected


def apply_velocity_obs_config(cfg, args):
    """--no_velocity_obs / --velocity_obs override env.noVelocityObs; returns whether velocities are observed.

    The velocity observations are the robot's local linear velocity (3) and the
    object's planar velocity relative to it (2), DQ-Net's velocity input.
    Without either flag the (saved) YAML decides.
    """
    remove, keep = getattr(args, "no_velocity_obs", False), getattr(args, "velocity_obs", False)
    if remove and keep:
        raise ValueError("--velocity_obs and --no_velocity_obs contradict each other")
    if remove or keep:
        cfg["env"]["noVelocityObs"] = bool(remove)
    return not cfg["env"].get("noVelocityObs", False)


def apply_pose_prediction_config(cfg, args):
    """Apply only explicit CLI overrides, preserving saved experiment settings."""
    settings = cfg["env"].setdefault("posePrediction", {})
    defaults = dict(enabled=False, horizons=[0.30, 0.60], history=5, qScale=1.0, rScale=0.01)
    for key, value in defaults.items():
        settings.setdefault(key, value)
    overrides = dict(enabled="future_pose_obs", horizons="future_pose_horizons",
                     history="ekf_history", qScale="ekf_q_scale", rScale="ekf_r_scale")
    for key, argument in overrides.items():
        value = getattr(args, argument, None)
        if value is not None:
            settings[key] = value
    return settings


def restore_student_teacher_observation_config(cfg, teacher_checkpoint):
    """Restore teacher-only input settings before applying explicit CLI overrides.

    Saved runs can use a custom YAML recorded in teacher_run.json. With no saved
    YAML, leave the student's existing defaults intact for standalone legacy
    checkpoints; never substitute the repository's current teacher defaults.
    """
    if not teacher_checkpoint:
        return None
    run_dir = Path(teacher_checkpoint).expanduser().resolve().parent.parent
    candidates = []
    metadata_path = run_dir / "teacher_run.json"
    if metadata_path.is_file():
        with metadata_path.open() as stream:
            metadata = json.load(stream)
        config_file = metadata.get("config_file")
        if config_file:
            candidates.append(run_dir / Path(config_file).name)
    candidates.append(run_dir / "DQ_teacher.yaml")
    config_path = next((path for path in candidates if path.is_file()), None)
    if config_path is None:
        return None
    with config_path.open() as stream:
        saved = yaml.safe_load(stream)
    saved_env = saved["env"]
    cfg["env"]["posePrediction"] = deepcopy(saved_env.get("posePrediction", {}))
    cfg["env"]["noVelocityObs"] = saved_env.get("noVelocityObs", False)
    if "actionScaling" in saved_env:
        # The student env must map teacher actions the way the teacher was trained.
        cfg["env"]["actionScaling"] = saved_env["actionScaling"]
    # ... and with its EE increment limits; a YAML without them used 0.02 m / 0.06 rad.
    for name, default in LEGACY_EE_DELTA_LIMITS.items():
        cfg["env"][name] = saved_env.get(name, default)
    return config_path


def apply_actor_history_config(cfg, args):
    frames = getattr(args, "actor_history_frames", None)
    if frames is None:
        frames = cfg["env"].get("actorHistoryFrames", 1)
    if type(frames) is not int or frames < 1:
        raise ValueError("actor_history_frames must be a positive integer (including the current frame)")
    cfg["env"]["actorHistoryFrames"] = frames
    return frames


def apply_critic_history_config(cfg, args):
    """Critic frames including the current one; a configuration without the key used 1.

    The wrapper stacks max(actor, critic) frames; each network reads its newest ones.
    """
    frames = getattr(args, "critic_history_frames", None)
    if frames is None:
        frames = cfg["env"].get("criticHistoryFrames", 1)
    if type(frames) is not int or frames < 1:
        raise ValueError("critic_history_frames must be a positive integer (including the current frame)")
    cfg["env"]["criticHistoryFrames"] = frames
    return frames


def _saved_teacher_settings(checkpoint):
    """Saved arguments, environment and rewards, independent of the launcher's defaults."""
    run_dir = Path(checkpoint).expanduser().resolve().parent.parent
    metadata_path = run_dir / "teacher_run.json"
    if not metadata_path.is_file():
        return None
    with metadata_path.open() as stream:
        metadata = json.load(stream)
    arguments = metadata.get("arguments", {})
    saved_cfg = {}
    for path in (run_dir / Path(metadata.get("config_file") or "DQ_teacher.yaml").name,
                 run_dir / "DQ_teacher.yaml"):
        if path.is_file():
            with path.open() as stream:
                saved_cfg = yaml.safe_load(stream) or {}
            break
    return arguments, saved_cfg.get("env", {}), saved_cfg.get("reward", {})


def saved_history_frames(checkpoint):
    """Use the run's resolved frame counts, falling back to its YAML or one frame."""
    saved = _saved_teacher_settings(checkpoint)
    if saved is None:
        return None
    arguments, saved_env, _ = saved
    frames = []
    for name, key in (("actor_history_frames", "actorHistoryFrames"),
                      ("critic_history_frames", "criticHistoryFrames")):
        value = arguments.get(name)
        frames.append(value if value is not None else saved_env.get(key, 1))
    return tuple(frames)


ACTION_SCALING_MODES = ("legacy", "normalized")


def validate_action_scaling(env_cfg):
    """Return env.actionScaling; configurations without the key mean legacy.

    legacy:     the environment clips raw policy outputs at the physical limits.
    normalized: the environment clips outputs to [-1, 1], then scales them to
                the physical limits. It replaces the Tanh path, not combines with it.
    """
    mode = env_cfg.get("actionScaling", "legacy")
    if mode not in ACTION_SCALING_MODES:
        raise ValueError(f"env.actionScaling must be one of {ACTION_SCALING_MODES}, got {mode!r}")
    if mode == "normalized" and env_cfg.get("useTanh", False):
        raise ValueError("env.actionScaling=normalized cannot be combined with --use_tanh")
    return mode


def apply_action_scaling_config(cfg, args):
    """An explicit --action_scaling overrides the YAML; otherwise keep the YAML value."""
    mode = getattr(args, "action_scaling", None)
    if mode is not None:
        cfg["env"]["actionScaling"] = mode
    cfg["env"]["actionScaling"] = validate_action_scaling(cfg["env"])
    return cfg["env"]["actionScaling"]


# Per-step increments of the EE goal: meters per axis (actions 0-2) and radians
# per RPY channel (actions 3-5). A configuration or run without these keys
# predates them and used 0.02 m / 0.06 rad.
LEGACY_EE_DELTA_LIMITS = {"eeDeltaPositionLimit": 0.02, "eeDeltaRotationLimit": 0.06}


def ee_delta_limits(env_cfg):
    """(position m, rotation rad) per-step EE-goal increment limits of env_cfg."""
    return tuple(float(env_cfg.get(name, default)) for name, default in LEGACY_EE_DELTA_LIMITS.items())


def validate_ee_delta_limits(env_cfg):
    for name, default in LEGACY_EE_DELTA_LIMITS.items():
        value = env_cfg.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"env.{name} must be positive and finite")
    return ee_delta_limits(env_cfg)


def saved_ee_delta_limits(checkpoint):
    """The limits a checkpoint's run trained with, or None without teacher_run.json.

    A run whose metadata lacks them predates the setting: 0.02 m / 0.06 rad.
    """
    metadata_path = Path(checkpoint).resolve().parent.parent / "teacher_run.json"
    if not metadata_path.is_file():
        return None
    with metadata_path.open() as stream:
        saved = json.load(stream).get("ee_delta_limits", {})
    return {name: saved.get(name, default) for name, default in LEGACY_EE_DELTA_LIMITS.items()}


def apply_ee_delta_limits(cfg, checkpoint=None):
    """Evaluating a saved run replays its own limits, whatever YAML is passed;
    otherwise keep the YAML values. The result is stored back in cfg."""
    saved = saved_ee_delta_limits(checkpoint) if checkpoint else None
    if saved is not None:
        cfg["env"].update(saved)
    position, rotation = validate_ee_delta_limits(cfg["env"])
    cfg["env"]["eeDeltaPositionLimit"], cfg["env"]["eeDeltaRotationLimit"] = position, rotation
    return {"eeDeltaPositionLimit": position, "eeDeltaRotationLimit": rotation}


COMMAND_REWARD_SCHEDULES = ("step", "constant", "ramp")
APPROACH_SHAPING_MODES = ("record", "potential")
REWARD_OPTION_DEFAULTS = {
    "commandRewardSchedule": "step",     # step: off until total_timesteps / 2 (original)
    "commandRewardRampFraction": 0.2,    # ramp: reaches full weight at this training fraction
    "approachShaping": "record",         # record: reward only new closest distance / height
    "shapingGamma": 0.99,                # potential: must equal the PPO discount factor
}


def validate_reward_options(reward_cfg):
    """Return the T2 reward options with defaults; configurations without them mean the original rewards."""
    options = {name: reward_cfg.get(name, default) for name, default in REWARD_OPTION_DEFAULTS.items()}
    if options["commandRewardSchedule"] not in COMMAND_REWARD_SCHEDULES:
        raise ValueError(f"reward.commandRewardSchedule must be one of {COMMAND_REWARD_SCHEDULES}")
    ramp = options["commandRewardRampFraction"]
    if isinstance(ramp, bool) or not isinstance(ramp, (int, float)) or not 0 < ramp <= 1:
        raise ValueError("reward.commandRewardRampFraction must be in (0, 1]")
    if options["approachShaping"] not in APPROACH_SHAPING_MODES:
        raise ValueError(f"reward.approachShaping must be one of {APPROACH_SHAPING_MODES}")
    gamma = options["shapingGamma"]
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not 0 < gamma <= 1:
        raise ValueError("reward.shapingGamma must be in (0, 1]")
    if options["approachShaping"] == "potential" and reward_cfg.get("only_positive_rewards", False):
        # Clipping negative rewards would break the telescoping potential difference.
        raise ValueError("reward.approachShaping=potential requires only_positive_rewards=False")
    return options


def apply_perception_config(cfg, args):
    """Explicit CLI flags override env.perception (utils/camera_model.py); stored back validated.

    --perception_invisible_penalty P sets reward.scales.object_invisible to -P.
    """
    from utils.camera_model import perception_config
    supplied = cfg["env"].get("perception", {}) or {}
    if not isinstance(supplied, dict):
        raise ValueError("env.perception must be a mapping")
    supplied = dict(supplied)
    if getattr(args, "perception", None) is not None:
        supplied["enabled"] = args.perception
    if getattr(args, "perception_lost_timeout", None) is not None:
        supplied["lostTimeout"] = args.perception_lost_timeout
    cfg["env"]["perception"] = supplied
    settings = perception_config(cfg["env"])
    cfg["env"]["perception"] = settings
    penalty = getattr(args, "perception_invisible_penalty", None)
    if penalty is not None:
        if not math.isfinite(penalty) or penalty < 0:
            raise ValueError("--perception_invisible_penalty must be finite and non-negative")
        cfg["reward"]["scales"]["object_invisible"] = -float(penalty)
    if settings["enabled"] and cfg["env"].get("robotProfile", "b1z1") != "d1_piper_l":
        raise ValueError("env.perception is implemented for the D1/Piper teacher (--robot_profile d1_piper_l)")
    return settings


def apply_reward_options(cfg, args):
    """Explicit CLI reward options override the YAML; the result is stored back in cfg."""
    overrides = {"commandRewardSchedule": getattr(args, "command_reward_schedule", None),
                 "approachShaping": getattr(args, "approach_shaping", None)}
    for name, value in overrides.items():
        if value is not None:
            cfg["reward"][name] = value
    cfg["reward"].update(validate_reward_options(cfg["reward"]))
    return {name: cfg["reward"][name] for name in REWARD_OPTION_DEFAULTS}


MARGIN_CURRICULUM_MODES = ("disabled", "prior", "frontier")
REACH_GOALS = ("position", "pose")  # modules.reachability.REACH_GOALS
# intercept: Phi = 1 - tau*/max_time (earliest interception time). slack: the first
# design, Phi from the clipped margin M; it failed (ours_s44) and stays as an ablation.
MARGIN_POTENTIALS = ("intercept", "slack", "current_time", "current_distance")
MARGIN_DEFAULTS = {
    "reachModel": "",            # trained T file, "analytic" (B3), "new:mlp"/"new:quasimetric" (online), "" = off
    "reachGoal": "position",     # position | pose (6D T: EE position and rotation; doc ESRA-v2 4.1)
    "gripperSymmetric": True,    # pose: a candidate also counts turned by pi about its approach axis
    "horizonStep": 0.3,          # seconds between margin horizons; the first horizon is 0
    "horizonCount": 16,          # 0.0, 0.3, ..., 4.5 s
    "clip": 2.0,                 # seconds; clips the token margins and the slack potential
    "chunkEnvs": 1024,           # environments per T evaluation chunk (GPU memory)
    "candidates": 30,            # grasp candidates per object (the first N of PredictPoint's)
    "reward": False,             # potential-based shaping, weight reward.scales.margin_shaping
    "potential": "intercept",    # see MARGIN_POTENTIALS
    "keepTracking": True,        # with reward: keep approaching/base_approaching (False: replace them)
    "tokens": False,             # actor: per-horizon best-grasp tokens from world-frame EKF forecasts
    "curriculum": "disabled",    # disabled | prior | frontier (dynamic SGS; requires SGS)
    "priorStrength": 4.0,        # pseudo-episodes of the M0 prior in the SGS success estimate
    "priorTemperature": 0.5,     # seconds
    "deltaStart": 0.5,           # seconds; delta decreases linearly over training ...
    "deltaEnd": 0.0,             # ... to this value
    "frontierProbability": 0.25, # frontier: fraction of full_task resets offered a faster table
    "frontierMaxSpeedScale": 1.6,
    "frontierCandidates": 8,
    "online": False,             # refine T during training from the policy's own rollouts
    "onlineInterval": 24,        # environment steps between updates (one PPO rollout)
    "onlineUpdates": 8,
    "onlineBatch": 8192,
    "onlineLearningRate": 3.0e-4,
    "onlineEmaDecay": 0.99,
    "onlineFreezeFraction": 0.5, # stop updating T after this training fraction (fixed potential after)
    "window": 48,                # hindsight window, environment steps
    "maxPairSteps": 32,          # longest hindsight pair, environment steps
    "expectile": 0.1,
    # HITS (doc/HITS_后见截获时间自模仿_构思方案.md): T queried on the recorded object track.
    "hits": "off",               # off | log (statistics only) | bonus (HITS-lite reward) | replay (full HITS)
    "hitsEngageThreshold": 3.0,  # seconds; engagement = first step with tau*_hind at most this
    "hitsContactTolerance": 0.04,  # m; EE-to-candidate distance that counts as the interception
    "hitsSlipTolerance": 0.015,  # m; object drift on the table that ends the exogenous track
    "hitsPostQuantile": 0.1,     # quantile of the post-interception duration (c_hat)
    "hitsPostWindow": 4096,      # recent successes in that quantile (and in the centered bonus)
    "hitsBonus": "auto",         # auto (ratio for bonus, none otherwise) | none | ratio | centered
    "hitsBonusScale": 1.0,       # ratio: pick_up x (1 + scale * eta)
    "hitsCenteredScale": 0.25,   # centered: pick_up x (1 + scale * clip(z(-regret), -2, 2))
    "hitsReplayCoef": 0.05,      # replay: self-imitation actor coefficient (0: bitwise PPO)
    "hitsReplayValueCoef": 0.05, # replay: critic coefficient, relative to hitsReplayCoef
    "hitsRank": "regret",        # regret (HITS) | time (cell-TSIL ablation: fastest = luckiest)
    "hitsStepWeight": "progress",  # progress (per transition) | trajectory (cell-TSIL efficiency)
    "hitsProgressWindow": 3,     # steps; window of the per-step regret
    "hitsCells": [2, 4, 3, 2],   # archive bins of d0, bearing, radial and tangential table speed
    "hitsTopK": 16,              # archived episodes per cell
    "hitsRescoreInterval": 10,   # PPO updates between rescoring the archive with the current T
    "hitsSamplesPerTrajectory": 32,
    "hitsReplayWarmup": 256,     # archived episodes before the replay loss starts
    "hitsBinEstimate": 4096,     # eligible successes that fix the cell quantiles
    "hitsNegativeRegretTolerance": 0.3,  # s; faster than T allows by more -> T error, not archived
    "hitsLuckHorizon": 1.0,      # s; forecast horizon of the exogenous luck L_exo
    "hitsCellHorizon": 1.0,      # s; table-velocity window of the cell key
}
HITS_MODES = ("off", "log", "bonus", "replay")
HITS_BONUS_FORMS = ("auto", "none", "ratio", "centered")
HITS_RANKS = ("regret", "time")
HITS_STEP_WEIGHTS = ("progress", "trajectory")
# Phi changes by about 0.15 s / 8 s = 0.02 per step of optimal progress, the size
# of the approaching reward. Weight 10 (ours_s44) dominated the return and the critic collapsed.
MARGIN_REWARD_SCALE_DEFAULT = 1.0


def validate_margin_config(env_cfg, reward_cfg=None):
    """Return env.margin with defaults; a missing section means main line A is off."""
    settings = dict(MARGIN_DEFAULTS)
    settings.update(env_cfg.get("margin", {}) or {})
    unknown = set(settings) - set(MARGIN_DEFAULTS)
    if unknown:
        raise ValueError("unknown env.margin keys: " + ", ".join(sorted(unknown)))
    model = settings["reachModel"]
    if not isinstance(model, str):
        raise ValueError("env.margin.reachModel must be a string")
    for name in ("reward", "keepTracking", "tokens", "online", "gripperSymmetric"):
        if type(settings[name]) is not bool:
            raise ValueError(f"env.margin.{name} must be a boolean")
    if settings["reachGoal"] not in REACH_GOALS:
        raise ValueError(f"env.margin.reachGoal must be one of {REACH_GOALS}")
    if settings["reachGoal"] == "pose":
        # HITS and the M0 curriculum query T with positions only (B1Z1 features).
        if settings["hits"] not in ("off", False):
            raise ValueError("env.margin.reachGoal = pose does not support HITS (position T only)")
        if settings["curriculum"] != "disabled":
            raise ValueError("env.margin.reachGoal = pose does not support the margin curriculum (position T only)")
    if settings["curriculum"] not in MARGIN_CURRICULUM_MODES:
        raise ValueError(f"env.margin.curriculum must be one of {MARGIN_CURRICULUM_MODES}")
    if settings["potential"] not in MARGIN_POTENTIALS:
        raise ValueError(f"env.margin.potential must be one of {MARGIN_POTENTIALS}")
    for name in ("horizonStep", "clip", "priorTemperature", "frontierMaxSpeedScale",
                 "onlineLearningRate"):
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"env.margin.{name} must be positive and finite")
    for name in ("priorStrength", "deltaStart", "deltaEnd"):
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"env.margin.{name} must be finite")
    if settings["priorStrength"] < 0:
        raise ValueError("env.margin.priorStrength must be nonnegative")
    for name in ("horizonCount", "chunkEnvs", "candidates", "frontierCandidates", "onlineInterval",
                 "onlineUpdates", "onlineBatch", "window", "maxPairSteps"):
        if type(settings[name]) is not int or settings[name] < 1:
            raise ValueError(f"env.margin.{name} must be a positive integer")
    if settings["candidates"] > 30:
        raise ValueError("env.margin.candidates must not exceed the 30 PredictPoint candidates")
    if settings["maxPairSteps"] >= settings["window"]:
        raise ValueError("env.margin.maxPairSteps must be smaller than env.margin.window")
    for name in ("frontierProbability", "onlineFreezeFraction"):
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"env.margin.{name} must be in [0, 1]")
    if not 0 < settings["expectile"] < 1 or not 0 <= settings["onlineEmaDecay"] < 1:
        raise ValueError("env.margin.expectile must be in (0, 1) and onlineEmaDecay in [0, 1)")
    if settings["frontierMaxSpeedScale"] < 1:
        raise ValueError("env.margin.frontierMaxSpeedScale must be at least 1")
    if settings["hits"] is False:
        settings["hits"] = "off"  # an unquoted YAML `off` loads as False
    if settings["hits"] not in HITS_MODES:
        raise ValueError(f"env.margin.hits must be one of {HITS_MODES}")
    for name in ("hitsEngageThreshold", "hitsContactTolerance", "hitsSlipTolerance", "hitsBonusScale",
                 "hitsLuckHorizon", "hitsCellHorizon"):
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"env.margin.{name} must be positive and finite")
    for name in ("hitsReplayCoef", "hitsReplayValueCoef", "hitsNegativeRegretTolerance"):
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"env.margin.{name} must be nonnegative and finite")
    centered = settings["hitsCenteredScale"]
    if isinstance(centered, bool) or not isinstance(centered, (int, float)) or not 0 < centered < 0.5:
        raise ValueError("env.margin.hitsCenteredScale must be in (0, 0.5) so the multiplier stays positive")
    quantile = settings["hitsPostQuantile"]
    if isinstance(quantile, bool) or not isinstance(quantile, (int, float)) or not 0 < quantile < 1:
        raise ValueError("env.margin.hitsPostQuantile must be in (0, 1)")
    for name in ("hitsPostWindow", "hitsProgressWindow", "hitsTopK", "hitsRescoreInterval",
                 "hitsSamplesPerTrajectory", "hitsReplayWarmup", "hitsBinEstimate"):
        if type(settings[name]) is not int or settings[name] < 1:
            raise ValueError(f"env.margin.{name} must be a positive integer")
    cells = settings["hitsCells"]
    if (not isinstance(cells, (list, tuple)) or len(cells) != 4
            or any(type(count) is not int or count < 1 for count in cells)):
        raise ValueError("env.margin.hitsCells must be four positive integers (d0, bearing, radial, tangential)")
    settings["hitsCells"] = list(cells)
    if settings["hitsRank"] not in HITS_RANKS:
        raise ValueError(f"env.margin.hitsRank must be one of {HITS_RANKS}")
    if settings["hitsStepWeight"] not in HITS_STEP_WEIGHTS:
        raise ValueError(f"env.margin.hitsStepWeight must be one of {HITS_STEP_WEIGHTS}")
    bonus = settings["hitsBonus"]
    if bonus not in HITS_BONUS_FORMS:
        raise ValueError(f"env.margin.hitsBonus must be one of {HITS_BONUS_FORMS}")
    if bonus == "auto":
        bonus = settings["hitsBonus"] = "ratio" if settings["hits"] == "bonus" else "none"
    if settings["hits"] in ("off", "log") and bonus != "none":
        raise ValueError("env.margin.hitsBonus changes the reward; use hits = bonus or replay")
    if settings["hits"] == "bonus" and bonus == "none":
        raise ValueError("env.margin.hits = bonus needs hitsBonus = ratio or centered")
    if settings["hits"] == "replay":
        if (reward_cfg or {}).get("only_positive_rewards", False):
            raise ValueError("HITS replay rebuilds returns from reward components; "
                             "it requires only_positive_rewards=False")
        if settings["reward"] and settings["potential"] != "intercept":
            raise ValueError("HITS replay corrects the intercept potential only (env.margin.potential)")
    enabled = bool(model)
    uses = [name for name in ("reward", "tokens", "online") if settings[name]]
    if settings["curriculum"] != "disabled":
        uses.append("curriculum")
    if settings["hits"] != "off":
        uses.append("hits")
    if uses and not enabled:
        raise ValueError("env.margin." + "/".join(uses) + " requires env.margin.reachModel")
    if model.startswith("new:"):
        if model not in ("new:mlp", "new:quasimetric"):
            raise ValueError("env.margin.reachModel new:<kind> supports new:mlp and new:quasimetric")
        if not settings["online"]:
            raise ValueError("an untrained reach model (new:...) requires env.margin.online")
    if model == "analytic" and settings["online"]:
        raise ValueError("the analytic reach model cannot be trained online")
    scale = (reward_cfg or {}).get("scales", {}).get("margin_shaping", 0.0)
    if settings["reward"] != bool(scale):
        raise ValueError("env.margin.reward and a nonzero reward.scales.margin_shaping go together")
    if settings["reward"] and (reward_cfg or {}).get("only_positive_rewards", False):
        raise ValueError("margin shaping requires only_positive_rewards=False")
    return settings


def apply_margin_config(cfg, args):
    """Explicit CLI flags override env.margin; the result is stored back in cfg.

    --margin_reward also sets reward.scales.margin_shaping (default 1.0); with
    --no_margin_keep_tracking it zeroes approaching/base_approaching.
    """
    settings = dict(MARGIN_DEFAULTS)
    settings.update(cfg["env"].get("margin", {}) or {})
    scales = cfg["reward"].setdefault("scales", {})
    model = getattr(args, "reach_model", None)
    if model is not None:
        if model not in ("", "analytic") and not model.startswith("new:"):
            path = Path(model).expanduser()
            if not path.is_file():
                raise ValueError(f"--reach_model file not found: {model}")
            model = str(path.resolve())
        settings["reachModel"] = model
    for key, argument in (("tokens", "margin_tokens"), ("online", "reach_online"), ("reachGoal", "reach_goal"),
                          ("curriculum", "margin_curriculum"), ("keepTracking", "margin_keep_tracking"),
                          ("potential", "margin_potential"), ("hits", "hits"),
                          ("hitsBonusScale", "hits_bonus_scale"), ("hitsBonus", "hits_bonus"),
                          ("hitsReplayCoef", "hits_replay_coef"), ("hitsRank", "hits_rank"),
                          ("hitsStepWeight", "hits_step_weight")):
        value = getattr(args, argument, None)
        if value is not None:
            settings[key] = value
    if getattr(args, "hits", None) is not None and getattr(args, "hits_bonus", None) is None:
        settings["hitsBonus"] = "auto"  # a saved YAML's resolved form follows the new mode
    if getattr(args, "margin_reward", None) is not None:
        settings["reward"] = args.margin_reward
        if args.margin_reward:
            scale = getattr(args, "margin_reward_scale", None)
            scales["margin_shaping"] = MARGIN_REWARD_SCALE_DEFAULT if scale is None else scale
        else:
            scales["margin_shaping"] = 0.0
    elif getattr(args, "margin_reward_scale", None) is not None:
        scales["margin_shaping"] = args.margin_reward_scale
    scales.setdefault("margin_shaping", 0.0)
    if settings["reward"] and not settings["keepTracking"]:
        if cfg["env"].get("posePrior", {}).get("jointApproach"):
            raise ValueError("--no_margin_keep_tracking disables the reward required by --joint_approach")
        # Ablation: margin shaping as the only approach signal (doc section 2).
        scales["approaching"] = 0.0
        scales["base_approaching"] = 0.0
    cfg["env"]["margin"] = settings
    # Store the normalized settings (e.g. hitsBonus auto -> its form) in the run's YAML.
    settings = validate_margin_config(cfg["env"], cfg["reward"])
    cfg["env"]["margin"] = settings
    return settings


# ESRA-v2 (doc/ESRA-v2_具身拦截监督的动态抓取选择_顶会构思方案.md): a spatiotemporal
# grasp attention replacing the actor's GFM, plus privileged interception
# supervision from R-online's search. A missing section means all of it is off.
ESRA_DEFAULTS = {
    "enabled": False,            # actor: ESRA-v2 selector instead of the GFM (D1/Piper, rotation6d)
    "maxHorizon": 0.9,           # s; every EKF horizon used as an actor token must be <= this
    "tokenDim": 32,              # token / query embedding width
    "readoutDim": 32,            # z, the selector output fed to the actor MLP (the GFM gave 6)
    "velocityFloor": 0.15,       # s; required velocity = (p - p_EE) / max(h, velocityFloor)
    # Recompute the token networks in backward. Saved actor activations per 32768-sample
    # minibatch at D1 sizes: 5.6 GB without, 1.8 GB with it (the GFM actor: 3.6 GB).
    "checkpointTokens": False,
    "supervision": False,        # auxiliary losses L_sel, L_tau, L_p (needs env.margin.reachModel)
    "privilegedCritic": False,   # the critic reads the privileged interception block
    "privilegedActor": False,    # simulation upper bound: the actor reads it too (not deployable)
    "auxWeight": 0.1,            # lambda(t) multiplier of the supervised losses
    "selWeight": 1.0,            # relative weights inside auxWeight (0 removes a loss)
    "tauWeight": 1.0,
    "posWeight": 1.0,
    "consWeight": 0.01,          # mu of L_cons (candidate commitment, no labels); with supervision
    "auxGradClip": 0.5,          # clip of the auxiliary gradient before PPO's (0: none)
    "gateMae": 0.3,              # s; held-out MAE of the online T that opens lambda
    "annealEndFraction": 0.8,    # lambda falls linearly from margin.onlineFreezeFraction to 0 here
    "tauClip": 4.5,              # s; clip of the tau* regression target
}


def esra_privileged_block(settings):
    """Whether the critic-only privileged interception block exists."""
    return bool(settings["supervision"] or settings["privilegedCritic"] or settings["privilegedActor"])


def validate_esra_config(env_cfg):
    """Return env.esra with defaults; checks that need the robot, EKF and margin settings."""
    settings = dict(ESRA_DEFAULTS)
    settings.update(env_cfg.get("esra", {}) or {})
    unknown = set(settings) - set(ESRA_DEFAULTS)
    if unknown:
        raise ValueError("unknown env.esra keys: " + ", ".join(sorted(unknown)))
    for name in ("enabled", "checkpointTokens", "supervision", "privilegedCritic", "privilegedActor"):
        if type(settings[name]) is not bool:
            raise ValueError(f"env.esra.{name} must be a boolean")
    for name in ("maxHorizon", "velocityFloor", "gateMae", "tauClip"):
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"env.esra.{name} must be positive and finite")
    for name in ("auxWeight", "selWeight", "tauWeight", "posWeight", "consWeight", "auxGradClip"):
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"env.esra.{name} must be nonnegative and finite")
    for name in ("tokenDim", "readoutDim"):
        if type(settings[name]) is not int or settings[name] < 1:
            raise ValueError(f"env.esra.{name} must be a positive integer")
    end = settings["annealEndFraction"]
    if isinstance(end, bool) or not isinstance(end, (int, float)) or not 0 <= end <= 1:
        raise ValueError("env.esra.annealEndFraction must be in [0, 1]")
    if settings["supervision"] and not settings["enabled"]:
        raise ValueError("env.esra.supervision trains the ESRA-v2 attention; it requires env.esra.enabled")
    margin = env_cfg.get("margin", {}) or {}
    if esra_privileged_block(settings):
        if not margin.get("reachModel"):
            raise ValueError("ESRA supervision and the privileged critic/actor need the interception "
                             "search: set env.margin.reachModel (e.g. --reach_model new:mlp --reach_online)")
        if margin.get("candidates", 30) != 30:
            raise ValueError("ESRA labels index the 30 observed candidates: env.margin.candidates must be 30")
    if settings["enabled"]:
        if env_cfg.get("robotProfile", "b1z1") != "d1_piper_l":
            raise ValueError("env.esra.enabled is implemented for the D1/Piper teacher (--robot_profile d1_piper_l)")
        if env_cfg.get("armOrientationRepresentation", "rpy") != "rotation6d":
            raise ValueError("env.esra.enabled needs armOrientationRepresentation: rotation6d (the EE frame)")
        if env_cfg.get("lastCommands", False):
            raise ValueError("env.esra.enabled needs lastCommands=False (the grasp-candidate layout)")
        prediction = env_cfg.get("posePrediction", {}) or {}
        if not prediction.get("enabled", False):
            raise ValueError("env.esra.enabled needs the relative EKF forecasts (--future_pose_obs)")
        horizons = [float(value) for value in prediction.get("horizons", [])]
        if (not horizons or horizons != sorted(set(horizons)) or horizons[0] <= 0
                or horizons[-1] > settings["maxHorizon"] + 1e-9):
            raise ValueError("env.esra tokens use the EKF horizons: they must be increasing, positive and "
                             f"at most env.esra.maxHorizon ({settings['maxHorizon']} s), e.g. "
                             "--future_pose_horizons 0.30 0.60 0.90")
    return settings


def apply_esra_config(cfg, args):
    """Explicit CLI flags override env.esra; the validated result is stored back in cfg."""
    settings = dict(ESRA_DEFAULTS)
    settings.update(cfg["env"].get("esra", {}) or {})
    for key, argument in (("enabled", "esra"), ("checkpointTokens", "esra_checkpoint_tokens"),
                          ("supervision", "esra_supervision"),
                          ("privilegedCritic", "esra_privileged_critic"),
                          ("privilegedActor", "esra_privileged_actor"),
                          ("auxWeight", "esra_aux_weight"), ("selWeight", "esra_sel_weight"),
                          ("tauWeight", "esra_tau_weight"), ("posWeight", "esra_pos_weight"),
                          ("consWeight", "esra_cons_weight"), ("gateMae", "esra_gate_mae")):
        value = getattr(args, argument, None)
        if value is not None:
            settings[key] = value
    cfg["env"]["esra"] = settings
    settings = validate_esra_config(cfg["env"])
    cfg["env"]["esra"] = settings
    return settings


HYBRID_GRASP_DEFAULTS = {
    "enabled": False,
    "positionLimit": 0.01,      # m, norm of the local translation correction
    "rotationLimitDeg": 10.0,   # norm of the local rotation vector, degrees
    "approachLimit": 0.08,      # m, maximum standoff along the approach axis
    "lockDistance": 0.20,       # m, TCP to object origin
    "closeDistance": 0.20,      # m, distance threshold for a near-object close command
    "correctionStd": 0.5,       # initial Gaussian std for the first six dimensions
    "swingLimitDeg": 0.,        # max change of the selected approach axis, zero disables it
    "executionFeedback": "off", # extra measurements for the correction head
    "actionHead": "dual",       # original correction + direct control, or one shared head
    "speedMode": "off",         # learned scales for the decoded arm increments
}

# A wider workspace does not require six times the initial exploration noise.
HYBRID_WIDE_PROFILE = dict(enabled=True, positionLimit=.06, rotationLimitDeg=60.,
                         approachLimit=.08, lockDistance=.30, closeDistance=.20, correctionStd=.15)
HYBRID_GRASP_WIDE = {**HYBRID_GRASP_DEFAULTS, **HYBRID_WIDE_PROFILE}
EXECUTION_FEEDBACK_MODES = ("off", "rotation", "j5", "both")
HYBRID_ACTION_HEADS = ("dual", "single")
GRASP_ABLATIONS = ("aligned_t", "nearest", "current", "no_lock", "no_pose", "no_pos", "no_rot")
HYBRID_SPEED_WIDTHS = {"off": 0, "independent": 2, "shared": 1, "position": 1, "rotation": 1}
HYBRID_OPTION_ARGS = {"swingLimitDeg": "swing_limit_deg", "executionFeedback": "execution_feedback",
                      "actionHead": "hybrid_action_head", "speedMode": "hybrid_speed_mode"}


def validate_hybrid_grasp_config(env_cfg, enabled=None, *, args=None):
    """Validate after resolving ESRA, the observation layout and action scaling."""
    supplied = env_cfg.get("hybridGrasp", {})
    if not isinstance(supplied, dict) or set(supplied) - set(HYBRID_GRASP_DEFAULTS):
        raise ValueError(f"env.hybridGrasp expects a mapping with keys from {sorted(HYBRID_GRASP_DEFAULTS)}")
    settings = {**HYBRID_GRASP_DEFAULTS, **supplied}
    # Saved recipes predating separate lock and close distances used a single threshold.
    if "closeDistance" not in supplied:
        settings["closeDistance"] = settings["lockDistance"]
    if enabled == "wide":
        settings.update(HYBRID_WIDE_PROFILE)
    elif enabled is not None:
        settings["enabled"] = enabled
    if type(settings["enabled"]) is not bool:
        raise ValueError("env.hybridGrasp.enabled must be a boolean")
    for key, argument in HYBRID_OPTION_ARGS.items():
        requested = getattr(args, argument, None)
        if requested is not None:
            settings[key] = requested
    for key in ("executionFeedback", "speedMode"):
        if settings[key] is False:
            settings[key] = "off"  # PyYAML reads unquoted off as False.
    if settings["executionFeedback"] not in EXECUTION_FEEDBACK_MODES:
        raise ValueError(f"env.hybridGrasp.executionFeedback must be one of {EXECUTION_FEEDBACK_MODES}")
    if settings["executionFeedback"] != "off" and not settings["enabled"]:
        raise ValueError("--execution_feedback requires hybrid grasp")
    if settings["actionHead"] not in HYBRID_ACTION_HEADS:
        raise ValueError(f"env.hybridGrasp.actionHead must be one of {HYBRID_ACTION_HEADS}")
    if settings["actionHead"] == "single" and not settings["enabled"]:
        raise ValueError("--hybrid_action_head single requires hybrid grasp")
    if not isinstance(settings["speedMode"], str) or settings["speedMode"] not in HYBRID_SPEED_WIDTHS:
        raise ValueError(f"env.hybridGrasp.speedMode must be one of {tuple(HYBRID_SPEED_WIDTHS)}")
    if settings["speedMode"] != "off" and not settings["enabled"]:
        raise ValueError("--hybrid_speed_mode requires hybrid grasp")
    swing = settings["swingLimitDeg"]
    if isinstance(swing, bool) or not isinstance(swing, (int, float)) or not math.isfinite(swing) or swing < 0:
        raise ValueError("env.hybridGrasp.swingLimitDeg must be nonnegative and finite")
    if not settings["enabled"] and (getattr(args, "swing_limit_deg", None) is not None or swing):
        raise ValueError("--swing_limit_deg requires hybrid grasp")
    for name in ("positionLimit", "rotationLimitDeg", "approachLimit", "lockDistance",
                 "closeDistance", "correctionStd"):
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"env.hybridGrasp.{name} must be positive and finite")
    if settings["swingLimitDeg"] > settings["rotationLimitDeg"]:
        raise ValueError("env.hybridGrasp.swingLimitDeg must not exceed rotationLimitDeg")
    if settings["correctionStd"] > 1:
        raise ValueError("env.hybridGrasp.correctionStd must be at most 1")
    if settings["enabled"]:
        esra = validate_esra_config(env_cfg)
        if not esra["enabled"]:
            raise ValueError("env.hybridGrasp.enabled requires --esra")
        if esra["supervision"] or esra["privilegedActor"]:
            raise ValueError("hybrid grasp requires --no_esra_supervision and --no_esra_privileged_actor")
        if not env_cfg.get("compactTeacherObs", False):
            raise ValueError("hybrid grasp requires env.compactTeacherObs=true")
        if validate_action_scaling(env_cfg) != "normalized":
            raise ValueError("hybrid grasp requires --action_scaling normalized")
        if env_cfg.get("tsil", {}).get("enabled") or env_cfg.get("margin", {}).get("hits") == "replay":
            raise ValueError("hybrid grasp cannot be combined with TSIL or HITS replay")
    return settings


def apply_hybrid_grasp_config(cfg, args):
    """Keep the original teacher unless enabled explicitly in YAML or on the CLI."""
    env_cfg = cfg["env"]
    enabled = getattr(args, "hybrid_grasp", None)
    settings = validate_hybrid_grasp_config(env_cfg, enabled, args=args)
    if env_cfg.get("armStepControl", "legacy") != "legacy":
        if settings["enabled"] or not env_cfg.get("esra", {}).get("enabled"):
            raise ValueError("--arm_step_control rebase/bounded requires direct-action ESRA without Hybrid")
        if validate_action_scaling(env_cfg) != "normalized":
            raise ValueError("--arm_step_control rebase/bounded requires --action_scaling normalized")
    variant = env_cfg.get("graspAblation")
    if variant == "aligned_t":
        if settings["enabled"] or not env_cfg.get("esra", {}).get("enabled"):
            raise ValueError("aligned_t requires --esra and --hybrid_grasp off")
        if env_cfg.get("posePrior", {}).get("guidance", "off") != "off":
            if validate_action_scaling(env_cfg) != "normalized":
                raise ValueError("--pose_guidance requires --action_scaling normalized")
            if env_cfg.get("tsil", {}).get("enabled") or env_cfg.get("margin", {}).get("hits") == "replay":
                raise ValueError("--pose_guidance requires ESRA PPO without TSIL or HITS replay")
    elif variant is not None and not settings["enabled"]:
        raise ValueError(f"{variant} requires hybrid grasp")
    if settings["enabled"] and getattr(args, "no_feature", False):
        raise ValueError("hybrid grasp requires object features; remove --no_feature")
    if "hybridGrasp" in env_cfg or enabled is not None:
        env_cfg["hybridGrasp"] = settings
    return settings


def _hybrid_grasp_mode(value):
    if value == "wide":
        return value
    if value not in ("on", "off"):
        raise argparse.ArgumentTypeError("expected on, wide or off")
    return value == "on"


def get_parser():
    parser = argparse.ArgumentParser(
        prog="Z1 training",
    )
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--timesteps", type=int, default=24000)
    parser.add_argument("--stop_after", type=int, default=None,
                        help="Stop training after this many steps in this invocation without shortening the --timesteps reward schedule.")
    parser.add_argument("--yaw_curriculum", choices=YAW_CURRICULUM_MODES, default=None,
                        help="Level02 long-box resets for Four2 + Ray V2: adaptive, repeat the original yaw, or off.")
    parser.add_argument("--yaw_curriculum_metrics", action="store_true", default=None,
                        help="Collect long-box diagnostics even when using ordinary random resets.")
    parser.add_argument("--yaw_curriculum_fraction", type=float, default=None)
    parser.add_argument("--yaw_curriculum_offset_deg", type=float, default=None)
    parser.add_argument("--yaw_curriculum_max_episodes", type=int, default=None)
    parser.add_argument("--cfg_file", type=str, default=None,
                        help="Teacher YAML path; defaults to data/cfg/DQ_teacher.yaml.")
    parser.add_argument("--shape_bank", type=str, default=None,
                        help="Override the shape-set NPZ for fresh training (path relative to DQ_high-level). "
                             "Evaluation and resume use the bank saved with the checkpoint.")
    parser.add_argument("--robot_profile", choices=ROBOT_PROFILES, default=None,
                        help="Override env.robotProfile; asset and low-policy defaults come from the selected YAML.")
    parser.add_argument("--low_policy_path", type=str, default=None,
                        help="Override env.low_policy_path (B1 checkpoint or D1/Piper exported ONNX).")
    parser.add_argument("--motion_level", choices=tuple(f"Level0{i}" for i in range(6)), default=None,
                        help="Override env.D1_bench_task_level. D1 Level01 uses a moving table, Level02 a conveyor "
                             "(0.30-0.50 m/s), Level03 uses smooth local vx/vy and yaw motion.")
    parser.add_argument("--level03_preset", choices=tuple(LEVEL03_PRESETS), default=None,
                        help="A named Level03 variant on top of the YAML (D1 only). hard = Level03-H: the carrier "
                             "already cruises at reset, up to 0.5 m/s per axis and 0.7 rad/s with more frequent "
                             "turns, starts 2-3 m away, no stops or reversals.")
    parser.add_argument("--sgs_mode", choices=("disabled", "uniform", "sgs"), default=None,
                        help="Override env.sgs.mode. Enabled modes require a validated reset bank.")
    parser.add_argument("--sgs_bank", type=str, default=None,
                        help="Path to a validated SGS reset bank; does not build a bank.")
    temporal = parser.add_mutually_exclusive_group()
    temporal.add_argument("--tsil", dest="tsil", action="store_true",
                          help="Enable the complete temporal self-imitation teacher method.")
    temporal.add_argument("--no_tsil", dest="tsil", action="store_false")
    parser.set_defaults(tsil=None)
    parser.add_argument("--tsil_micro_batch_size", type=int, default=None,
                        help="Replay GPU chunk size; the full logical batch and optimizer count are unchanged.")
    parser.add_argument("--tsil_screen_batch_size", type=int, default=None,
                        help="Critic screening chunk size; every archived configuration is still visited.")
    parser.add_argument("--success_mode", choices=("legacy", "hold"), default=None,
                        help="Compatibility option: legacy and hold use the same 633_test_pro success rule.")
    grip = parser.add_mutually_exclusive_group()
    grip.add_argument("--stable_grip", action="store_true",
                      help="D1 Level01/02/03: reward bilateral grip, surface clearance and sustained holding.")
    grip.add_argument("--no_stable_grip", dest="stable_grip", action="store_false",
                      help="Use the original height-based lift and hold task.")
    parser.set_defaults(stable_grip=None)
    parser.add_argument("--eval_episodes", type=int, default=2000,
                        help="Number of completed episodes in eval_sgs_teacher.py.")
    parser.add_argument("--eval_output", type=str, default=None,
                        help="Optional JSON result path for strict teacher evaluation.")
    parser.add_argument("--control_freq", type=int, default=None) # how frequent low-level request high-level
    parser.add_argument("--rl_device", type=str, default="cuda:0")
    parser.add_argument("--sim_device", type=str, default="cuda:0")
    parser.add_argument("--graphics_device_id", type=int, default=-1)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="isaacgym")
    parser.add_argument("--wandb_name", type=str, default="isaacgym")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--experiment_dir", type=str, default="experiments")
    parser.add_argument("--debugvis", action="store_true")
    parser.add_argument("--save_image", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--wrist_seg", action="store_true")
    parser.add_argument("--front_only", action="store_true")
    parser.add_argument("--seperate", action="store_true")
    parser.add_argument("--teacher_ckpt_path", type=str, default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--roboinfo", action="store_true")
    parser.add_argument("--actor_history_frames", type=int, default=None,
                        help="Actor frames including current: 3 means [t-2, t-1, t]. Defaults to saved YAML or 1.")
    parser.add_argument("--critic_history_frames", type=int, default=None,
                        help="Critic frames including current. Defaults to saved YAML or 1.")
    parser.add_argument("--no_velocity_obs", action="store_true",
                        help="Remove robot local linear velocity (3D) and object-relative planar velocity (2D) from B1Z1PickMulti teacher observations.")
    parser.add_argument("--velocity_obs", action="store_true",
                        help="Keep those velocity observations even if the YAML sets env.noVelocityObs "
                             "(the DQ-Net teacher input; the D1 YAML removes them).")
    # Not a mutually exclusive group: the last flag wins, so launcher defaults
    # can be overridden by appending the opposite flag.
    parser.add_argument("--critic_time_obs", dest="critic_time_obs", action="store_true",
                        help="Add episode progress (step / maxEpisodeLength) to the teacher critic input only; the actor ignores it.")
    parser.add_argument("--no_critic_time_obs", dest="critic_time_obs", action="store_false",
                        help="Disable the critic episode-progress input, e.g. for an A/B baseline.")
    parser.set_defaults(critic_time_obs=None)
    parser.add_argument("--critic_reward_state", dest="critic_reward_state", action="store_true",
                        help="Give the critic only the hidden variables the rewards depend on: closest "
                             "distance, highest lift, hold counters, lifted flag, command-reward weight.")
    parser.add_argument("--no_critic_reward_state", dest="critic_reward_state", action="store_false")
    parser.set_defaults(critic_reward_state=None)
    parser.add_argument("--approach_shaping", choices=APPROACH_SHAPING_MODES, default=None,
                        help="record: original record-breaking approach/lift rewards. potential: "
                             "potential-based shaping gamma*Phi(s')-Phi(s) on EE distance and lift height.")
    parser.add_argument("--command_reward_schedule", choices=COMMAND_REWARD_SCHEDULES, default=None,
                        help="step: command_reward starts at total_timesteps/2 (original). constant: "
                             "from the first step. ramp: linear over the first 20%% of training.")
    parser.add_argument("--value_clip", dest="value_clip", action="store_true",
                        help="PPO-style clipped value loss (the current default).")
    parser.add_argument("--no_value_clip", dest="value_clip", action="store_false",
                        help="Unclipped value loss, e.g. for the Andrychowicz et al. 2021 ablation.")
    parser.set_defaults(value_clip=None)
    parser.add_argument("--gae_lambda", type=float, default=None,
                        help="GAE lambda (default 0.95).")
    # Main line A: learned time-to-reach T and interception margin M.
    parser.add_argument("--reach_model", type=str, default=None,
                        help="Time-to-reach model: a file from train_reachability.py, 'analytic' "
                             "(baseline B3), or new:mlp / new:quasimetric with --reach_online.")
    parser.add_argument("--margin_reward", dest="margin_reward", action="store_true",
                        help="Potential-based shaping from the earliest interception time, added to "
                             "approaching and base_approaching.")
    parser.add_argument("--no_margin_reward", dest="margin_reward", action="store_false")
    parser.set_defaults(margin_reward=None)
    parser.add_argument("--margin_reward_scale", type=float, default=None,
                        help="reward.scales.margin_shaping with --margin_reward (default 1.0).")
    parser.add_argument("--margin_potential", choices=MARGIN_POTENTIALS, default=None,
                        help="intercept (default): earliest intercept. current_time: minimum T to a "
                             "current grasp. current_distance: nearest current grasp distance / (0.8 m/s). "
                             "slack: clipped margin M. Only the reward potential changes.")
    parser.add_argument("--margin_keep_tracking", dest="margin_keep_tracking", action="store_true",
                        help="Keep approaching/base_approaching with margin shaping (the default).")
    parser.add_argument("--no_margin_keep_tracking", dest="margin_keep_tracking", action="store_false",
                        help="Ablation: zero approaching/base_approaching with margin shaping.")
    parser.set_defaults(margin_keep_tracking=None)
    parser.add_argument("--margin_tokens", dest="margin_tokens", action="store_true",
                        help="Actor and critic GFM attend to per-horizon best-grasp tokens with margins "
                             "(world-frame EKF forecasts, real-obtainable with odometry).")
    parser.add_argument("--no_margin_tokens", dest="margin_tokens", action="store_false")
    parser.set_defaults(margin_tokens=None)
    parser.add_argument("--margin_curriculum", choices=MARGIN_CURRICULUM_MODES, default=None,
                        help="prior: M0 feasibility prior in SGS sampling. frontier: prior plus "
                             "faster-table variants of full_task resets at the M0 frontier.")
    parser.add_argument("--reach_goal", choices=REACH_GOALS, default=None,
                        help="Goal of T: position (default) or pose (6D T: the EE position and rotation; "
                             "the interception search then uses each candidate's TCP orientation).")
    parser.add_argument("--reach_online", dest="reach_online", action="store_true",
                        help="Refine T during training from hindsight pairs (EMA target, frozen later).")
    parser.add_argument("--no_reach_online", dest="reach_online", action="store_false")
    parser.set_defaults(reach_online=None)
    parser.add_argument("--hits", choices=HITS_MODES, default=None,
                        help="HITS: log records hindsight scores from T on the recorded object track; "
                             "bonus (HITS-lite) multiplies the success reward; replay (full HITS) adds "
                             "regret-ranked self-imitation with the reward unchanged. Requires --reach_model.")
    parser.add_argument("--hits_bonus", choices=HITS_BONUS_FORMS, default=None,
                        help="Success multiplier: ratio = 1 + scale * eta (HITS-lite), centered = "
                             "mean-preserving regret bonus, none. Default: ratio for bonus, none otherwise.")
    parser.add_argument("--hits_bonus_scale", type=float, default=None,
                        help="env.margin.hitsBonusScale for the ratio bonus (default 1.0).")
    parser.add_argument("--hits_replay_coef", type=float, default=None,
                        help="env.margin.hitsReplayCoef (default 0.05); 0 trains exactly like PPO.")
    parser.add_argument("--hits_rank", choices=HITS_RANKS, default=None,
                        help="Archive ranking: regret (HITS) or time (cell-TSIL ablation).")
    parser.add_argument("--hits_step_weight", choices=HITS_STEP_WEIGHTS, default=None,
                        help="Replay efficiency: progress (per transition) or trajectory (cell-TSIL).")
    # ESRA-v2 (env.esra). The last of a flag pair wins, so launcher defaults can be overridden.
    parser.add_argument("--esra", dest="esra", action="store_true",
                        help="ESRA-v2 actor: spatiotemporal grasp tokens from the relative EKF "
                             "(<= 0.9 s), an embodied query and a nonlinear readout replace the GFM.")
    parser.add_argument("--no_esra", dest="esra", action="store_false")
    parser.set_defaults(esra=None)
    parser.add_argument("--arm_step_control", choices=ARM_STEP_CONTROLS, default=None,
                        help="D1/Piper arm goal update. Old checkpoints use legacy. "
                             "Rebase and bounded support direct ESRA with optional v3 guidance.")
    parser.add_argument("--pose_prior", choices=POSE_PRIOR_MODES, default=None,
                        help="Direct ESRA with stable grip. Train with an object-conditioned pose discriminator "
                             "(full), ignore orientation (position), omit object features (unconditional), "
                             "or compare with a grasp endpoint (geometry) or approach segment (axis). "
                             "Default follows YAML (off).")
    parser.add_argument("--pose_prior_mapping", choices=POSE_PRIOR_MAPPINGS, default=None,
                        help="Map discriminator scores using AMP or sigmoid(10 * score - ln(4)).")
    parser.add_argument("--pose_prior_reward_mode", choices=POSE_PRIOR_REWARD_MODES, default=None,
                        help="Use absolute scores, compare rotations at the current position (rotation_delta), "
                             "or score each approach step within 40 cm with online success references (stepwise).")
    parser.add_argument("--pose_guidance", choices=POSE_GUIDANCE_MODES, default=None,
                        help="Training-only actor guidance on guarded Step V2. Use four for discriminator "
                             "weights, geometry for fixed weights, position or rotation for one component.")
    parser.add_argument("--pose_guidance_version", choices=POSE_GUIDANCE_VERSIONS, default=None,
                        help="v1 keeps the original actor guidance. All later versions require active "
                             "--pose_guidance with --ray_approach --ray_version v2. v2 uses full wrist "
                             "progress. v3 guides the closing axis and predicts base yaw. v3_static "
                             "omits yaw prediction. v3_gated restores progress gates on the closing axis. "
                             "v3_wrist proposes the full wrist rotation but keeps the V3 jaw checks.")
    parser.add_argument("--pose_guidance_timing", choices=POSE_GUIDANCE_TIMINGS, default=None,
                        help="Four V2 wrist supervision with Ray V2. off keeps the original progress gates. "
                             "adaptive checks all valid candidates, selected checks the Ray candidate, "
                             "and always bypasses both wrist progress gates.")
    parser.add_argument("--pose_guidance_free_axes", action="store_true",
                        help="Allow v3 wrist guidance on remaining unsaturated rotation components.")
    parser.add_argument("--no_pose_guidance_free_axes", dest="pose_guidance_free_axes", action="store_false")
    parser.set_defaults(pose_guidance_free_axes=None)
    parser.add_argument("--joint_approach", dest="joint_approach", action="store_true",
                        help="Replace center approach and pointing with joint V4 position and rotation progress.")
    parser.add_argument("--no_joint_approach", dest="joint_approach", action="store_false")
    parser.add_argument("--ray_approach", action="store_true",
                        help="Include distance to the V4 approach ray in joint progress throughout the approach.")
    parser.add_argument("--no_ray_approach", dest="ray_approach", action="store_false",
                        help="Keep the original joint pose progress without the approach ray.")
    parser.add_argument("--ray_version", choices=RAY_VERSIONS, default=None,
                        help="Only used with --ray_approach. v1 locks a grasp (legacy default). "
                             "v2 selects the lowest joint score with a bounded ray penalty each step.")
    parser.add_argument("--pose_backoff", dest="pose_backoff", action="store_true",
                        help="Mix V4 endpoint and backoff references into stepwise positives within 20 cm.")
    parser.add_argument("--no_pose_backoff", dest="pose_backoff", action="store_false",
                        help="Use only online success references for stepwise positives at every distance.")
    parser.add_argument("--guarded_step", dest="guarded_step", action="store_true",
                        help="Enable stepwise discriminator rewards only for supported object and distance groups.")
    parser.add_argument("--no_guarded_step", dest="guarded_step", action="store_false")
    parser.add_argument("--cold_start_v4", dest="cold_start_v4", action="store_true",
                        help="Use V4 references to start guarded training within 20 cm before enough successes.")
    parser.add_argument("--no_cold_start_v4", dest="cold_start_v4", action="store_false",
                        help="Wait for sufficient online successes before using the V4 mixture.")
    parser.set_defaults(joint_approach=None, ray_approach=None, pose_backoff=None, guarded_step=None, cold_start_v4=None)
    for key, option in POSE_PRIOR_ARGS.items():
        if type(POSE_PRIOR_DEFAULTS[key]) in (int, float):
            parser.add_argument("--" + option, type=type(POSE_PRIOR_DEFAULTS[key]), default=None,
                                help=f"Override env.posePrior.{key} during training.")
    parser.add_argument("--hybrid_grasp", nargs="?", const=True, type=_hybrid_grasp_mode, metavar="on|wide|off",
                        help="Select an ESRA grasp and horizon, then predict a local correction. "
                             "wide selects 6 cm / 60 degrees with earlier grasp lock. Default follows YAML (off).")
    parser.add_argument("--no_hybrid_grasp", dest="hybrid_grasp", action="store_false")
    parser.set_defaults(hybrid_grasp=None)
    parser.add_argument("--grasp_ablation", choices=GRASP_ABLATIONS, default=None,
                        help="Select a Wide ablation or align direct-action ESRA with Wide's rollout scaler.")
    parser.add_argument("--hybrid_action_head", choices=HYBRID_ACTION_HEADS, default=None,
                        help="Use separate pre/post-close action heads (dual, default) or one shared head (single).")
    parser.add_argument("--hybrid_speed_mode", choices=tuple(HYBRID_SPEED_WIDTHS), default=None,
                        help="Learn independent or shared step scales for translation and rotation, "
                             "or scale only position or rotation. Default follows YAML (off).")
    parser.add_argument("--execution_feedback", choices=EXECUTION_FEEDBACK_MODES, default=None,
                        help="Hybrid correction inputs: previous rotation error (rotation), "
                             "lower/upper J5 limit proximity (j5), both, or off (default follows YAML).")
    parser.add_argument("--arm_limit_penalty", type=float, default=None,
                        help="D1/Piper joint-limit penalty magnitude (nonnegative, disabled by default).")
    parser.add_argument("--wheel_table_penalty", type=float, default=None,
                        help="D1/Piper Level02 wheel-to-table collision penalty per control step "
                             "(nonnegative magnitude, disabled by default).")
    parser.add_argument("--wheel_prediction", dest="wheel_prediction_penalty", action="store_const",
                        const=0.10, default=None, help="Level02: penalize predicted wheel approach to a side table.")
    parser.add_argument("--no_wheel_prediction", dest="wheel_prediction_penalty", action="store_const",
                        const=0., help="Disable the Level02 prediction penalty without changing the contact penalty.")
    parser.add_argument("--wheel_prediction_penalty", type=float, default=None,
                        help="Level02 wheel approach penalty magnitude (0 disables it, --wheel_prediction uses 0.10).")
    parser.add_argument("--arm_limit_start_deg", type=float, default=None,
                        help="D1/Piper joint clearance in degrees where the penalty starts (default 10).")
    parser.add_argument("--swing_limit_deg", type=float, default=None,
                        help="Hybrid maximum deviation from the selected grasp approach axis in degrees "
                             "(0 disables the extra limit, twist stays free within the rotation range).")
    parser.add_argument("--esra_checkpoint_tokens", dest="esra_checkpoint_tokens", action="store_true",
                        help="Recompute ESRA's per-token networks in the backward pass (less GPU memory, "
                             "identical results); use it if the PPO update runs out of memory.")
    parser.add_argument("--no_esra_checkpoint_tokens", dest="esra_checkpoint_tokens", action="store_false")
    parser.set_defaults(esra_checkpoint_tokens=None)
    parser.add_argument("--esra_supervision", dest="esra_supervision", action="store_true",
                        help="Privileged interception supervision of the ESRA attention and readout "
                             "(c*, tau*, p* from R-online's search); needs --reach_model.")
    parser.add_argument("--no_esra_supervision", dest="esra_supervision", action="store_false")
    parser.set_defaults(esra_supervision=None)
    parser.add_argument("--esra_privileged_critic", dest="esra_privileged_critic", action="store_true",
                        help="The critic reads tau*, M, p*, c* and the carrier velocity (training only).")
    parser.add_argument("--no_esra_privileged_critic", dest="esra_privileged_critic", action="store_false")
    parser.set_defaults(esra_privileged_critic=None)
    parser.add_argument("--esra_privileged_actor", dest="esra_privileged_actor", action="store_true",
                        help="Simulation upper bound: the actor also reads the privileged block (not deployable).")
    parser.add_argument("--no_esra_privileged_actor", dest="esra_privileged_actor", action="store_false")
    parser.set_defaults(esra_privileged_actor=None)
    parser.add_argument("--esra_aux_weight", type=float, default=None,
                        help="env.esra.auxWeight: lambda multiplier of L_sel, L_tau and L_p (default 0.1).")
    parser.add_argument("--esra_sel_weight", type=float, default=None, help="env.esra.selWeight (0 removes L_sel).")
    parser.add_argument("--esra_tau_weight", type=float, default=None, help="env.esra.tauWeight (0 removes L_tau).")
    parser.add_argument("--esra_pos_weight", type=float, default=None, help="env.esra.posWeight (0 removes L_p).")
    parser.add_argument("--esra_cons_weight", type=float, default=None,
                        help="env.esra.consWeight: weight of the commitment loss L_cons (default 0.01).")
    parser.add_argument("--esra_gate_mae", type=float, default=None,
                        help="env.esra.gateMae: held-out T error (s) that opens the supervision (default 0.3).")
    parser.add_argument("--action_scaling", choices=ACTION_SCALING_MODES, default=None,
                        help="legacy: clip raw policy outputs at the physical limits. "
                             "normalized: clip outputs to [-1, 1], then scale to the limits "
                             "(policy log-std starts at log 0.5). Defaults to the saved YAML or legacy.")
    prediction = parser.add_mutually_exclusive_group()
    prediction.add_argument("--future_pose_obs", dest="future_pose_obs", action="store_true",
                            help="Add EKF future object poses to teacher observations (default horizons: 0.30/0.60 seconds).")
    prediction.add_argument("--no_future_pose_obs", dest="future_pose_obs", action="store_false",
                            help="Disable future pose observations, e.g. for an original teacher checkpoint.")
    parser.set_defaults(future_pose_obs=None)
    parser.add_argument("--future_pose_horizons", type=float, nargs="+", default=None, metavar="SECONDS")
    perception = parser.add_mutually_exclusive_group()
    perception.add_argument("--perception", dest="perception", action="store_true",
                            help="env.perception: simulated D435 cameras (chassis + wrist); measurements only while "
                                 "the object is in view (or held), EKF bridging, a time-since-measurement actor "
                                 "input, the true pose for the critic and a lost-track termination.")
    perception.add_argument("--no_perception", dest="perception", action="store_false",
                            help="Ground-truth object pose at every step (the default).")
    parser.set_defaults(perception=None)
    parser.add_argument("--perception_lost_timeout", type=float, default=None, metavar="SECONDS",
                        help="env.perception.lostTimeout: seconds without a measurement before failure (0: never).")
    parser.add_argument("--perception_invisible_penalty", type=float, default=None,
                        help="Per-step penalty while the object pose is unmeasured "
                             "(sets reward.scales.object_invisible to minus this value).")
    parser.add_argument("--ekf_history", type=int, default=None, help="Rolling history length (default: 5 poses).")
    parser.add_argument("--ekf_q_scale", type=float, default=None)
    parser.add_argument("--ekf_r_scale", type=float, default=None)
    parser.add_argument("--observe_gait_commands", action="store_true")
    parser.add_argument("--small_value_set_zero", action="store_true")
    parser.add_argument("--fixed_base", action="store_true")
    parser.add_argument("--use_tanh", action="store_true")
    parser.add_argument("--reach_only", action="store_true")
    parser.add_argument("--record_video", action="store_true")
    parser.add_argument("--last_commands", action="store_true")
    parser.add_argument("--no_feature", action="store_true")
    parser.add_argument("--mask_arm", action="store_true")
    parser.add_argument("--mlp_stu", action="store_true")
    parser.add_argument("--depth_random", action="store_true")
    parser.add_argument("--pitch_control", action="store_true")
    parser.add_argument("--pred_success", action="store_true")
    parser.add_argument("--near_goal_stop", action="store_true")
    parser.add_argument("--obj_move_prob", type=float, default=0.0)
    parser.add_argument("--rand_control", action="store_true")
    parser.add_argument("--arm_delay", action="store_true")
    parser.add_argument("--rand_cmd_scale", action="store_true")
    parser.add_argument("--rand_depth_clip", action="store_true")
    parser.add_argument("--stop_pick", action="store_true")
    parser.add_argument("--arm_kp", type=int, default=40) # only useful when log data
    parser.add_argument("--arm_kd", type=float, default=2) # only useful when log data
    parser.add_argument("--table_height", type=float, default=None) # only useful when log data
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--num_envs", type=int, default=None,
                        help="Number of environments to create. Overrides the config value.")
    parser.add_argument("--object_name", type=str, default=None,
                        help="Objects of env.asset.asset_multi to train/evaluate DQ_teacher or DQ_stu on: one name "
                             "(e.g. sugar_box), a comma-separated list, or all. Default: every listed object.")
    
    return parser


def get_params(argv=None):
    return get_parser().parse_args(argv)
