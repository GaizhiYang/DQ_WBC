#!/usr/bin/env python3
"""Deterministic per-object evaluation of a D1/Piper teacher on Level01, Level02 or Level03.

Training's "SuccessRate / <object>" curves come from stochastic rollouts. This
script replays one checkpoint with the deterministic policy (the action mean)
on the run's saved task by default. The run directory supplies the YAML
(resets and motion), the objects and the observation/control settings, as with
play_teacher_sgs_ekf.py --task-mode saved. No transition is stored, no PPO
update runs, and the online T is not trained (env.eval).

From any directory, after conda activate dqwbc:
  bash DQ_high-level/eval_level03_multi.sh --run_dir DQ_high-level/DQ_teacher/d1-piper-pick-multi-ekf/esra_6d_nosup_multi30_s44 --checkpoint 25000
  bash DQ_high-level/eval_level03_multi.sh --run_dir PATH --checkpoint 25000 --dry-run
  bash DQ_high-level/eval_level03_multi.sh --run_dir PATH --checkpoint 30000 --motion_level Level01
  bash DQ_high-level/eval_level03_multi.sh --run_dir PATH --checkpoint 25000 --motion_level Level02
To compare runs, loop over --run_dir with the same --checkpoint and settings.
--motion_level Level01 selects the translating tabletop. D1 Level01 evaluations
write to RUN/eval/level01_*.
--motion_level Level02 selects the straight D1 conveyor even for a Level03
checkpoint. D1 Level02 evaluations write to RUN/eval/level02_*.
--level03_preset hard evaluates the checkpoint on Level03-H instead of the run's
saved Level03 (zero-shot when the run was trained on Level03); outputs then go
to RUN/eval/level03h_*. A run trained with the preset replays it by itself.

Test cases. Environment i holds object i % N, the training order. Episodes run
in synchronized waves. Wave w seeds Python, NumPy and torch with --seed + w and
resets every environment. Each environment then finishes exactly one episode
and idles with zero actions until the wave ends. With the same --seed,
--envs_per_object and --episodes_per_object, every checkpoint meets the same
starts and table motions, up to GPU physics nondeterminism.

Per episode (episodes.csv):
  outcome   success, or the failure cause:
              chassis_collision     the chassis touched the table (terminates; revokes success)
              object_fell           object below the table top: it fell or was swept off
              robot_fell            base roll or pitch above 0.8 rad, or base below 0.1 m
              lost_track            env.perception runs only: no measurement for lostTimeout s
              physics_failed        Level02 solver instability, quarantined by the environment
              arm_tracking_fail     any other early termination (the env's EE-height check)
              timeout_dropped       legacy lift detected, never held for holdSteps steps
              timeout_short_grip    stableGrip: grip and clearance verified, hold too short
              timeout_knocked_over  no qualifying grasp; object tipped more than --tip_deg
              timeout_no_grasp      no qualifying grasp and still upright
  table_vy_mps (Level01), belt_vy_mps (D1 Level02)
            signed episode command along world Y, in m/s.
  grip_hold_s, grip_best_s (stableGrip runs only)
            final and longest uninterrupted durations with both opposing finger
            forces and clearance above the support surface. Success follows the saved
            criterion. ever_lifted and first_lift_s still use the legacy lift
            proxy, so a successful low grasp can have ever_lifted=false.
  jaw_error_10cm_deg, jaw_error_5cm_deg, ever_pinched (stableGrip, TCP bank)
            unsigned jaw angle on first entry before or at the first pinch,
            blank if never reached. Pinch uses opposing measured finger forces.
  max_tilt_deg_before_lift
            largest tilt of the object relative to its reset orientation,
            before the first lift. Yaw about the vertical (table turns) does
            not count.
  closure_* first step whose gripper command switches to closing (action < 0,
            the env's own grasp proxy) within --closure_radius of the object
            origin: EE-object relative speed, its horizontal part, the object's
            speed and the distance. This is a proxy for the contact speed, not a
            contact-force measurement.
  base_path_ratio
            base path length / net base displacement (only when the net
            displacement is at least 0.2 m).

Camera visibility:
  Each step checks whether the object origin lies inside a pinhole frustum
  (horizontal/vertical FOV) and depth range of
    - a front camera fixed to the robot base, and
    - a wrist camera fixed to the Piper end_effector (TCP, +z = approach);
  the object counts as visible if either camera sees it (--no_wrist_camera:
  front only). Camera frames use +x as the optical axis, +y left and +z up;
  positive pitch tilts the optical axis down. The defaults are the assumed
  D435 mounts of env.perception (utils/camera_model.py): one on the chassis
  front face, one beside the gripper. Set the real ones with the
  --front_camera_* / --wrist_camera_* options.
  For an ordinary run these are statistics only: its policy observes the
  simulator's object pose, as in training. A run trained with env.perception
  (--perception) uses its own saved cameras instead (the options are ignored):
  its policy sees the simulated measurements, and the episode fails as
  lost_track after lostTimeout seconds without one.
  Arm self-occlusion, detector failures, latency and noise are not modeled.
  Per episode:
    vis_fraction (also _front/_wrist)  share of steps with the object visible
    visible_at_start / visible_at_closure
    first_lost_s                       first step without visibility
    max_gap_s                          longest continuous loss of view, also
                                       split before/after the first closing
    max_unmeasured_s, lost_track       env.perception runs only: the longest
                                       time without a measurement (in-hand
                                       tracking counts as one), as the env's
                                       own loss rule, and whether it ended the
                                       episode
  The summary reports, for each --lost_thresholds value T, the share of
  episodes losing the object for at least T seconds and the success rate if
  such a loss had ended the episode as a failure.

summary.json holds the settings plus per-object and overall aggregates:
  - success rate with a Wilson 95% interval;
  - outcome fractions;
  - success time;
  - stableGrip runs: fraction with a positive verified hold interval
    (grip_with_clearance_rate) and median best hold across all episodes
    (grip_best_median_s);
  - tip-over rate;
  - closure speeds of successful vs failed episodes;
  - camera visibility.
"""

import argparse
import csv
import json
import math
import os
import re
import statistics
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path

from play_teacher_sgs_ekf import resolve_checkpoint
from utils.camera_model import (FRONT_CAMERA_DEFAULTS, WRIST_CAMERA_DEFAULTS,  # noqa: F401 (re-exported)
                                camera_coordinates, camera_settings, cameras_from_perception, in_frustum,
                                make_camera, perception_config, rotate, rpy_matrix)
from utils.config import (LEVEL03_PRESETS, apply_level03_preset, level01_motion_config, level02_conveyor_config,
                          level03_motion_config, level03_reset_config, select_objects, stable_grip_config,
                          validate_stable_grip_task)

SCRIPT_DIR = Path(__file__).resolve().parent

OUTCOMES = ("success", "physics_failed", "chassis_collision", "object_fell", "robot_fell", "lost_track", "arm_tracking_fail",
            "timeout_dropped", "timeout_short_grip", "timeout_knocked_over", "timeout_no_grasp", "other")
# Thresholds of the env's own terminations (check_termination in
# envs/b1z1_base.py and envs/b1z1_pickmulti.py).
OBJECT_FALL_MARGIN = 0.015
ROBOT_TILT_LIMIT = 0.8
ROBOT_MIN_HEIGHT = 0.1
MIN_NET_DISPLACEMENT = 0.2
# Columns of episodes.csv, in order.
RECORD_FIELDS = (
    "wave", "env_id", "slot", "object", "success", "outcome", "steps", "seconds",
    "ever_lifted", "first_lift_s", "max_tilt_deg_before_lift", "tipped_before_lift",
    "min_ee_object_distance_m", "closure_found", "closure_s", "closure_rel_speed_mps",
    "closure_rel_speed_xy_mps", "closure_object_speed_mps", "closure_distance_m",
    "base_path_m", "base_net_m", "base_path_ratio", "hard_failure", "timeout",
    "chassis_collision", "object_fell", "robot_fell",
    "vis_fraction", "vis_front_fraction", "vis_wrist_fraction", "visible_at_start",
    "visible_at_closure", "first_lost_s", "max_gap_s", "max_gap_before_closure_s",
    "max_gap_after_closure_s", "max_unmeasured_s", "lost_track")
JAW_ANGLES = ("jaw_error_10cm_deg", "jaw_error_5cm_deg")
BOX_ERRORS = ("box_jaw_40cm_deg", "box_jaw_20cm_deg", "box_jaw_10cm_deg",
              "box_target_20cm_deg", "box_tracking_20cm_deg")
BOX_FIELDS = ("box_initial_angle_deg", "box_valid", "box_clear", *BOX_ERRORS)
# The assumed D435 mounts of env.perception (utils/camera_model.py): one on the
# chassis front face, one beside the Piper gripper. A run trained with
# --perception is evaluated with its own saved cameras instead (see evaluate()).
DEFAULT_FRONT_CAMERA = {"position": tuple(FRONT_CAMERA_DEFAULTS["position"]),
                        "rpy_deg": tuple(FRONT_CAMERA_DEFAULTS["rpyDeg"]),
                        "fov_deg": tuple(FRONT_CAMERA_DEFAULTS["fovDeg"]),
                        "range_m": tuple(FRONT_CAMERA_DEFAULTS["rangeM"])}
DEFAULT_WRIST_CAMERA = {"position": tuple(WRIST_CAMERA_DEFAULTS["position"]),
                        "rpy_deg": tuple(WRIST_CAMERA_DEFAULTS["rpyDeg"]),
                        "fov_deg": tuple(WRIST_CAMERA_DEFAULTS["fovDeg"]),
                        "range_m": tuple(WRIST_CAMERA_DEFAULTS["rangeM"])}
DEFAULT_LOST_THRESHOLDS = (0.5, 1.0, 1.5)


# ------------------------------------------------------------- pure helpers
def classify_outcome(success, hard_failure, timeout, chassis_collision, object_fell, robot_fell,
                     ever_lifted, tipped, lost_track=False, physics_failed=False, grip_best_s=None):
    """Outcome of one finished episode. As in the env, hard failures win over timeouts.

    lost_track: env.perception ended the episode (no measurement for lostTimeout);
    physical failures seen at the same step take precedence.
    """
    if physics_failed:
        return "physics_failed"
    if success:
        return "success"
    if hard_failure or chassis_collision:
        if chassis_collision:
            return "chassis_collision"
        if object_fell:
            return "object_fell"
        if robot_fell:
            return "robot_fell"
        if lost_track:
            return "lost_track"
        return "arm_tracking_fail"
    if timeout:
        if grip_best_s is not None and grip_best_s > 0:
            return "timeout_short_grip"
        if grip_best_s is None and ever_lifted:
            return "timeout_dropped"
        if tipped:
            return "timeout_knocked_over"
        return "timeout_no_grasp"
    return "other"


def wave_plan(num_objects, envs_per_object, episodes_per_object):
    """Active slots per object in each wave; environment i has slot i // num_objects."""
    if min(num_objects, envs_per_object, episodes_per_object) <= 0:
        raise ValueError("objects, environments per object and episodes per object must be positive")
    plan, left = [], episodes_per_object
    while left > 0:
        plan.append(min(envs_per_object, left))
        left -= plan[-1]
    return plan


def tilt_cosine(quaternion, reference):
    """cos of the tilt between two object orientations (xyzw unit quaternions; NumPy or torch).

    Compares the world up axis seen in each object frame (R^T e_z, the third
    row of R), so a yaw about the world vertical (table turns) is no tilt, even
    for objects that rest on a side (e.g. sugar_box, turned 90 deg about x).
    """
    def world_up_in_object(q):
        x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
        return 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)

    a, b = world_up_in_object(quaternion), world_up_in_object(reference)
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def wilson_interval(successes, episodes, z=1.959963984540054):
    """Wilson score interval of a binomial rate; (None, None) without episodes."""
    if episodes <= 0:
        return None, None
    p = successes / episodes
    denominator = 1 + z * z / episodes
    center = (p + z * z / (2 * episodes)) / denominator
    half = z * math.sqrt(p * (1 - p) / episodes + z * z / (4 * episodes * episodes)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def _present(values):
    return [value for value in values if value is not None and not math.isnan(value)]


def _median(values):
    values = _present(values)
    return statistics.median(values) if values else None


def _mean(values):
    values = _present(values)
    return sum(values) / len(values) if values else None


def _quantile(values, q):
    values = sorted(_present(values))
    if not values:
        return None
    position = q * (len(values) - 1)
    low = math.floor(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def _column(rows, key):
    return [row.get(key) for row in rows]


def visibility_summary(records, lost_thresholds=DEFAULT_LOST_THRESHOLDS):
    """Camera-visibility aggregates over the records that carry visibility fields."""
    rows = [record for record in records if record.get("vis_fraction") is not None]
    if not rows:
        return {"visibility_episodes": 0}
    closures = [record for record in rows if record.get("visible_at_closure") is not None]
    tolerance = 1e-9  # gaps are sums of step durations
    return {
        "visibility_episodes": len(rows),
        "visible_fraction_mean": _mean(_column(rows, "vis_fraction")),
        "visible_front_fraction_mean": _mean(_column(rows, "vis_front_fraction")),
        "visible_wrist_fraction_mean": _mean(_column(rows, "vis_wrist_fraction")),
        "visible_at_start_rate": sum(bool(r["visible_at_start"]) for r in rows) / len(rows),
        "visible_at_closure_rate": (sum(bool(r["visible_at_closure"]) for r in closures) / len(closures)
                                    if closures else None),
        "max_gap_median_s": _median(_column(rows, "max_gap_s")),
        "max_gap_p90_s": _quantile(_column(rows, "max_gap_s"), .9),
        "max_gap_before_closure_p90_s": _quantile(_column(rows, "max_gap_before_closure_s"), .9),
        "max_gap_after_closure_p90_s": _quantile(_column(rows, "max_gap_after_closure_s"), .9),
        "max_unmeasured_p90_s": _quantile(_column(rows, "max_unmeasured_s"), .9),
        "lost_over_rate": {"{:g}".format(threshold): sum(
            r["max_gap_s"] >= threshold - tolerance for r in rows) / len(rows) for threshold in lost_thresholds},
        "success_without_loss_over": {"{:g}".format(threshold): sum(
            bool(r["success"]) and r["max_gap_s"] < threshold - tolerance for r in rows) / len(rows)
            for threshold in lost_thresholds},
    }


def summarize_episodes(records, lost_thresholds=DEFAULT_LOST_THRESHOLDS):
    """Aggregates of a list of episode records (see RECORD_FIELDS)."""
    episodes = len(records)
    successes = sum(bool(record["success"]) for record in records)
    low, high = wilson_interval(successes, episodes)
    counts = {name: 0 for name in OUTCOMES}
    for record in records:
        counts[record["outcome"]] += 1
    closures = [record for record in records if record["closure_found"]]

    def column(rows, key):
        return [row[key] for row in rows]

    def rate(key):
        return sum(bool(record[key]) for record in records) / episodes if episodes else None

    summary = {
        "episodes": episodes,
        "successes": successes,
        "success_rate": successes / episodes if episodes else None,
        "success_rate_ci95": [low, high],
        "outcome_fractions": {name: count / episodes for name, count in counts.items() if count},
        "success_time_mean_s": _mean(column([r for r in records if r["success"]], "seconds")),
        "success_time_median_s": _median(column([r for r in records if r["success"]], "seconds")),
        "ever_lifted_rate": rate("ever_lifted"),
        "tipped_before_lift_rate": rate("tipped_before_lift"),
        "chassis_collision_rate": rate("chassis_collision"),
        "closure_rate": len(closures) / episodes if episodes else None,
        "closure_rel_speed_median_mps": _median(column(closures, "closure_rel_speed_mps")),
        "closure_rel_speed_median_success_mps": _median(
            column([r for r in closures if r["success"]], "closure_rel_speed_mps")),
        "closure_rel_speed_median_failure_mps": _median(
            column([r for r in closures if not r["success"]], "closure_rel_speed_mps")),
        "closure_rel_speed_xy_median_mps": _median(column(closures, "closure_rel_speed_xy_mps")),
        "closure_object_speed_median_mps": _median(column(closures, "closure_object_speed_mps")),
        "closure_distance_median_m": _median(column(closures, "closure_distance_m")),
        "min_ee_object_distance_median_failure_m": _median(
            column([r for r in records if not r["success"]], "min_ee_object_distance_m")),
        "base_path_ratio_median": _median(column(records, "base_path_ratio")),
    }
    if records and "grip_best_s" in records[0]:
        best = column(records, "grip_best_s")
        summary["grip_with_clearance_rate"] = sum(seconds > 0 for seconds in best) / episodes
        summary["grip_best_median_s"] = _median(best)
    if records and "ever_pinched" in records[0]:
        for key in JAW_ANGLES:
            angles = _present(column(records, key))
            summary[key + "_count"] = len(angles)
            summary[key + "_mean"] = _mean(angles)
        pinched = [r for r in records if r["ever_pinched"]]
        summary["pinched_episodes"] = len(pinched)
        summary["successes_after_pinch"] = sum(bool(r["success"]) for r in pinched)
        summary["success_after_pinch"] = (summary["successes_after_pinch"] / len(pinched)
                                          if pinched else None)
    summary.update(visibility_summary(records, lost_thresholds))
    return summary


def summarize(records, object_names, lost_thresholds=DEFAULT_LOST_THRESHOLDS):
    """Per-object and overall aggregates; overall adds the macro (per-object mean) success rate."""
    per_object = {name: summarize_episodes([r for r in records if r["object"] == name], lost_thresholds)
                  for name in object_names}
    overall = summarize_episodes(records, lost_thresholds)
    rates = [entry["success_rate"] for entry in per_object.values() if entry["success_rate"] is not None]
    overall["macro_success_rate"] = sum(rates) / len(rates) if rates else None
    overall["objects_below_0_8"] = sorted(
        name for name, entry in per_object.items()
        if entry["success_rate"] is not None and entry["success_rate"] < 0.8)
    return {"overall": overall, "per_object": per_object}


def _cell(value, digits=2):
    return "-" if value is None else "{:.{}f}".format(value, digits)


def format_table(summary):
    """Per-object table, lowest success first, plus an overall line."""
    def fraction(entry, *names):
        return sum(entry["outcome_fractions"].get(name, 0.) for name in names)

    layout = "{:22s} {:>4s} {:>7s} {:>13s} {:>6s} {:>7s} {:>7s} {:>7s} {:>5s} {:>5s} {:>7s} {:>5s} {:>6s} {:>11s}"
    hold_failure = "short" if "grip_best_median_s" in summary["overall"] else "dropped"
    header = layout.format("object", "n", "success", "95% CI", "time", hold_failure, "knocked", "nograsp", "fell",
                           "lost", "chassis", "other", "tipped", "v_close s/f")
    lines = [header, "-" * len(header)]
    rows = sorted(summary["per_object"].items(),
                  key=lambda item: (item[1]["success_rate"] if item[1]["success_rate"] is not None else 2., item[0]))
    rows.append(("OVERALL", summary["overall"]))
    for name, entry in rows:
        low, high = entry["success_rate_ci95"]
        lines.append(layout.format(
            name[:22], str(entry["episodes"]), _cell(entry["success_rate"], 3),
            "[{}, {}]".format(_cell(low), _cell(high)), _cell(entry["success_time_mean_s"]),
            _cell(fraction(entry, "timeout_dropped", "timeout_short_grip")),
            _cell(fraction(entry, "timeout_knocked_over")),
            _cell(fraction(entry, "timeout_no_grasp")), _cell(fraction(entry, "object_fell")),
            _cell(fraction(entry, "lost_track")), _cell(fraction(entry, "chassis_collision")),
            _cell(fraction(entry, "robot_fell", "physics_failed", "arm_tracking_fail", "other")),
            _cell(entry["tipped_before_lift_rate"]),
            "{}/{}".format(_cell(entry["closure_rel_speed_median_success_mps"]),
                           _cell(entry["closure_rel_speed_median_failure_mps"]))))
    overall = summary["overall"]
    lines.append("macro success (mean over objects): {}; objects below 0.8: {}".format(
        _cell(overall["macro_success_rate"], 3), ", ".join(overall["objects_below_0_8"]) or "none"))
    return "\n".join(lines)


def format_visibility_table(summary, lost_thresholds=DEFAULT_LOST_THRESHOLDS):
    """Per-object camera visibility, least visible first, plus an overall line."""
    keys = ["{:g}".format(threshold) for threshold in lost_thresholds]
    layout = "{:22s} {:>5s} {:>6s} {:>6s} {:>6s} {:>6s} {:>7s} {:>8s}"
    header = layout.format("object", "vis", "front", "wrist", "start", "close", "gap p90", "unmeas90")
    header += "".join(" {:>8s} {:>8s}".format("lost>" + key, "succ<" + key) for key in keys)
    lines = [header, "-" * len(header)]
    rows = [(name, entry) for name, entry in summary["per_object"].items() if entry.get("visibility_episodes")]
    rows.sort(key=lambda item: (item[1]["visible_fraction_mean"], item[0]))
    if summary["overall"].get("visibility_episodes"):
        rows.append(("OVERALL", summary["overall"]))
    for name, entry in rows:
        line = layout.format(
            name[:22], _cell(entry["visible_fraction_mean"]), _cell(entry["visible_front_fraction_mean"]),
            _cell(entry["visible_wrist_fraction_mean"]), _cell(entry["visible_at_start_rate"]),
            _cell(entry["visible_at_closure_rate"]), _cell(entry["max_gap_p90_s"]),
            _cell(entry["max_unmeasured_p90_s"]))
        line += "".join(" {:>8s} {:>8s}".format(_cell(entry["lost_over_rate"][key]),
                                                _cell(entry["success_without_loss_over"][key], 3))
                        for key in keys)
        lines.append(line)
    lines.append("vis/front/wrist: mean share of steps with the object visible; start/close: visible at reset "
                 "and at the first closing; unmeas90: p90 of the longest time without a measurement "
                 "(env.perception runs, in-hand tracking counts); lost>T: episodes that lose the object for at "
                 "least T s; succ<T: success rate if such a loss failed the episode.")
    return "\n".join(lines)


def summarize_long_boxes(records, direction):
    """Keep bad initial impulses visible but out of the directional diagnostic."""
    boxes = [r for r in records if r["box_valid"] is not None]
    rows = [r for r in boxes if r["box_valid"]]
    def rates(group):
        return {"episodes": len(group), "successes": sum(r["success"] for r in group),
                "success_rate": _mean(_column(group, "success"))}
    return {"direction": direction, "invalid": len(boxes) - len(rows), **rates(rows),
            "by_object_and_belt": {
                name: {belt: rates([r for r in rows if r["object"] == name and sign * r["belt_vy_mps"] > 0])
                       for belt, sign in (("-Y", -1), ("+Y", 1))}
                for name in sorted({r["object"] for r in boxes})},
            "pinch_rate": _mean(_column(rows, "ever_pinched")), "clear_rate": _mean(_column(rows, "box_clear")),
            "median_deg": {key: _median(_column(rows, key)) for key in BOX_ERRORS}}


def write_outputs(output_dir, summary_payload, records):
    output_dir = Path(output_dir)
    (output_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n")
    with (output_dir / "episodes.csv").open("w", newline="") as stream:
        fields = RECORD_FIELDS
        if records:
            fields += tuple(key for key in ("table_vy_mps", "belt_vy_mps") if key in records[0])
        if records and "grip_best_s" in records[0]:
            fields += ("grip_hold_s", "grip_best_s")
        if records and "ever_pinched" in records[0]:
            fields += (*JAW_ANGLES, "ever_pinched")
        if records and "box_valid" in records[0]:
            fields += BOX_FIELDS
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({key: ("" if record[key] is None else record[key]) for key in fields})


# ------------------------------------------------------------ run handling
def resolve_run_dir(path):
    """A run directory given from the current directory, DQ_high-level or the repository root."""
    path = Path(path).expanduser()
    candidates = [path] if path.is_absolute() else [Path.cwd() / path, SCRIPT_DIR / path, SCRIPT_DIR.parent / path]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    raise ValueError("Run directory not found: {}".format(path))


def evaluation_task(env_cfg, level03_preset=None, motion_level=None):
    """Describe the effective task, using the same overrides as build_trainer."""
    if motion_level is not None:
        if level03_preset is not None:
            raise ValueError("--motion_level and --level03_preset cannot be combined")
        if env_cfg.get("robotProfile") != "d1_piper_l":
            raise ValueError("--motion_level requires a saved D1/Piper teacher")
        env_cfg = dict(env_cfg, D1_bench_task_level=motion_level)
    if level03_preset is not None:
        env_cfg = apply_level03_preset(deepcopy(env_cfg), level03_preset)
    level = env_cfg.get("D1_bench_task_level", "Level03")
    grip = stable_grip_config(env_cfg)
    d1 = env_cfg.get("robotProfile") == "d1_piper_l"
    if grip["enabled"]:
        validate_stable_grip_task(env_cfg)
    if level != "Level03":
        task = {"task_level": level, "preset": None, "applied_at_evaluation": motion_level is not None}
        if d1 and level == "Level01":
            task["level01Motion"] = level01_motion_config(env_cfg)
        elif d1 and level == "Level02":
            task["level02Conveyor"] = level02_conveyor_config(env_cfg)
    else:
        motion, reset = level03_motion_config(env_cfg), level03_reset_config(env_cfg)
        keys = ("rollingStart", "minSpeed", "maxSpeed", "maxYawRate", "yawAcceleration", "linearAcceleration",
                "straightProbability", "turnHoldTime", "driveDuration", "stopProbability", "reverseProbability")
        task = {"preset": env_cfg.get("level03Preset"),
                "applied_at_evaluation": level03_preset is not None or motion_level is not None,
                "level03Motion": {key: motion[key] for key in keys}, "level03Reset": reset}
    if grip["enabled"]:
        task["stableGrip"] = grip
    return task


def describe_task(task):
    where = "applied at evaluation" if task["applied_at_evaluation"] else "the run's saved settings"
    if "level01Motion" in task:
        description = ("Level01 moving table, {}: world +/-Y, {minSpeed:g}-{maxSpeed:g} m/s, "
                       "constant velocity per episode, no table rotation, "
                       "object yaw +/-{objectYawLimitDeg:g} deg").format(where, **task["level01Motion"])
        surface = "table"
    elif "level02Conveyor" in task:
        description = (
            "Level02 conveyor, {}: world +/-Y, {minSpeed:g}-{maxSpeed:g} m/s, "
            "width {width:g} m, length {length:g} m, entry inset {entryInset:g} m, "
            "table gap {tableGap:g} m, side tables {tableSideWidth:g} m wide, open ends, "
            "side tops {tableDrop:g} m below the belt, power_drill on its side, "
            "surface height {minHeight:g}-{maxHeight:g} m, object yaw +/-{objectYawLimitDeg:g} deg"
        ).format(where, **task["level02Conveyor"])
        yaw_range = task["level02Conveyor"].get("robotYawTowardMotionDeg")
        if yaw_range is not None:
            description += ", base yaw {:g}-{:g} deg toward belt motion".format(*yaw_range)
        else:
            description += ", base yaw +/-15 deg independent of belt motion"
        surface = "belt"
    elif "level03Motion" in task:
        motion, reset = task["level03Motion"], task["level03Reset"]
        name = "Level03-H (preset {})".format(task["preset"]) if task["preset"] == "hard" else (
            "Level03 (preset {})".format(task["preset"]) if task["preset"] else "Level03")
        distance = "start {:g}-{:g} m".format(*reset["distanceRange"]) if reset else "no visible-start reset"
        surface = "table"
        description = "{}, {}: {} start, carrier <= {:g} m/s per axis and {:g} rad/s, stop/reverse {:g}/{:g}, {}".format(
            name, where, "rolling" if motion["rollingStart"] else "standstill", motion["maxSpeed"],
            motion["maxYawRate"], motion["stopProbability"], motion["reverseProbability"], distance)
    else:
        return "{}, {}".format(task["task_level"], where)
    if "stableGrip" in task:
        description += ("\nSuccess: stable grip, opposing finger forces > {forceThreshold:g} N each "
                        "and object bottom >= {clearanceThreshold:g} m above the {surface} "
                        "for {holdSeconds:g} s continuously (legacy lift diagnostic only)").format(
                            surface=surface, **task["stableGrip"])
    return description


def load_run(run_dir, checkpoint, objects=None, level03_preset=None, motion_level=None):
    """Checkpoint, saved YAML, object order and planned timesteps of a saved run."""
    checkpoint = resolve_checkpoint(resolve_run_dir(run_dir), str(checkpoint))
    run_dir = checkpoint.parent.parent
    metadata_path = run_dir / "teacher_run.json"
    if not metadata_path.is_file():
        raise ValueError("teacher_run.json not found in {}".format(run_dir))
    metadata = json.loads(metadata_path.read_text())
    config_path = run_dir / Path(metadata.get("config_file", "DQ_teacher.yaml")).name
    if not config_path.is_file():
        raise ValueError("Saved teacher configuration not found: {}".format(config_path))
    import yaml
    env_cfg = yaml.safe_load(config_path.read_text())["env"]
    arguments = metadata.get("arguments", {})
    if "stableGrip" not in env_cfg and arguments.get("stable_grip"):
        env_cfg["stableGrip"] = {"enabled": True}
    spec = objects or arguments.get("object_name") or "all"
    names = list(select_objects(env_cfg["asset"]["asset_multi"], spec))
    match = re.fullmatch(r"agent_(\d+)\.pt", checkpoint.name)
    task = evaluation_task(env_cfg, level03_preset, motion_level)
    return {"run_dir": run_dir, "checkpoint": checkpoint, "config_path": config_path,
            "objects": names, "planned_timesteps": int(metadata.get("planned_timesteps", 120000)),
            "checkpoint_step": int(match.group(1)) if match else None,
            "saved_task_level": env_cfg.get("D1_bench_task_level"),
            "task_level": motion_level or env_cfg.get("D1_bench_task_level"),
            "robot_profile": env_cfg.get("robotProfile", "b1z1"),
            "max_episode_length": env_cfg.get("maxEpisodeLength"),
            "hold_steps": None if "stableGrip" in task else env_cfg.get("holdSteps"),
            # Resolved env.perception of the run (training stores the CLI overrides in its YAML).
            "perception": perception_config(env_cfg),
            "task": task}


def build_trainer(run, args, num_envs):
    # Isaac Gym must load before torch; the teacher entry point does that.
    from train_multistate_DQ_teacher import get_trainer

    argv = ["--checkpoint", str(run["checkpoint"]), "--task", "B1Z1PickMulti",
            "--object_name", ",".join(run["objects"]), "--num_envs", str(num_envs),
            "--eval_episodes", str(len(run["objects"]) * args.episodes_per_object),
            "--seed", str(args.seed), "--timesteps", str(run["planned_timesteps"]),
            "--rl_device", args.device, "--sim_device", args.device, "--headless"]
    if args.level03_preset is not None:
        argv += ["--level03_preset", args.level03_preset]
    if args.motion_level is not None:
        argv += ["--motion_level", args.motion_level]
    return get_trainer(is_eval=True, strict_eval=False, argv=argv)


# --------------------------------------------------------------- evaluation
def evaluate(trainer, object_names, plan, args):
    """Run the synchronized waves; returns (records, environment facts)."""
    import random

    import numpy as np
    import torch
    from isaacgym.torch_utils import euler_from_quat

    env, agent = trainer.env, trainer.agents
    raw = env._env
    stable_grip = getattr(raw, "stable_grip_enabled", False)
    if getattr(raw, "sgs_enabled", False) or not raw.eval:
        raise RuntimeError("Evaluation needs ordinary resets with SGS disabled (env.eval)")
    if list(raw.obj_list) != list(object_names):
        raise RuntimeError("Environment objects {} differ from the plan {}".format(raw.obj_list, object_names))
    num_objects = len(object_names)
    if env.num_envs != num_objects * args.envs_per_object:
        raise RuntimeError("Expected {} environments, got {}".format(
            num_objects * args.envs_per_object, env.num_envs))

    agent.set_mode("eval")
    agent.policy.deterministic = True
    frozen = {}
    for name in ("_state_preprocessor", "_value_preprocessor", "reward_normalizer"):
        module = getattr(agent, name, None)
        if hasattr(module, "eval"):
            module.eval()
        if hasattr(module, "state_dict"):
            frozen[name] = {key: value.detach().clone() for key, value in module.state_dict().items()}

    device = raw._cube_root_states.device
    n = env.num_envs
    ids = torch.arange(n, device=device)
    slots = ids // num_objects
    cos_tip = math.cos(math.radians(args.tip_deg))
    collision_flag = getattr(raw, "table_chassis_collision", None)
    tracker = getattr(raw, "perception", None)
    if tracker is not None:
        # A run trained with env.perception: its own cameras, masks and loss rule.
        front_camera, wrist_camera = tracker.front_camera, tracker.wrist_camera
    else:
        front_camera = getattr(args, "front_camera", None)
        wrist_camera = getattr(args, "wrist_camera", None) if front_camera is not None else None

    def visibility():
        """(front, wrist) masks: the object origin lies in each camera's frustum and range."""
        point = raw._cube_root_states[:, :3]
        base_position, base_quaternion = raw._robot_root_states[:, :3], raw._robot_root_states[:, 3:7]
        front = in_frustum(camera_coordinates(point, base_position, base_quaternion, front_camera), front_camera)
        if wrist_camera is None:
            return front, torch.zeros_like(front)
        wrist = in_frustum(camera_coordinates(point, raw.ee_pos, raw.ee_orn, wrist_camera), wrist_camera)
        return front, wrist

    records, steps = [], 0
    with torch.no_grad():
        for wave, active_slots in enumerate(plan):
            # Reset randomness depends on the test case, not on the previous
            # policy's episode lengths.
            seed = (args.seed + wave) % (2 ** 32)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            raw.reset_buf.fill_(1)
            states, _ = env.reset()
            completed = slots >= active_slots
            reference = raw._cube_root_states[:, 3:7].clone()
            base_start = raw._robot_root_states[:, :2].clone()
            base_last = base_start.clone()
            path = torch.zeros(n, device=device)
            elapsed = torch.zeros(n, dtype=torch.float64, device=device)
            ever_lifted = torch.zeros(n, dtype=torch.bool, device=device)
            first_lift = torch.full((n,), float("nan"), dtype=torch.float64, device=device)
            min_cos = torch.ones(n, device=device)
            min_distance = torch.full((n,), float("inf"), device=device)
            gripper_open = torch.ones(n, dtype=torch.bool, device=device)
            closure = torch.zeros(n, dtype=torch.bool, device=device)
            closure_time = torch.full((n,), float("nan"), dtype=torch.float64, device=device)
            # relative speed, its horizontal part, object speed, distance
            closure_values = torch.full((n, 4), float("nan"), device=device)
            # Camera visibility: step counts, the current and longest losses of view
            # (also restarted at the first closing), and the first loss.
            visible_start = torch.zeros(n, dtype=torch.bool, device=device)
            if front_camera is not None:
                front, wrist = visibility()
                visible_start = front | wrist
            live_steps = torch.zeros(n, device=device)
            front_steps, wrist_steps, visible_steps = (torch.zeros(n, device=device) for _ in range(3))
            gap = torch.zeros(n, dtype=torch.float64, device=device)
            phase_gap, max_gap, max_gap_before, max_gap_after = (torch.zeros_like(gap) for _ in range(4))
            first_lost = torch.full((n,), float("nan"), dtype=torch.float64, device=device)
            visible_at_closure = torch.zeros(n, dtype=torch.bool, device=device)
            max_unmeasured = torch.zeros_like(gap)  # env.perception: largest time since a measurement
            for _ in range(raw.max_episode_length):
                actions = agent.act(states, timestep=steps, timesteps=trainer.timesteps)[0]
                actions[completed.to(actions.device)] = 0
                states, _, terminated, truncated, _ = env.step(actions)
                steps += 1
                live = ~completed
                step_seconds = float(raw.control_freq_low * raw.dt)
                elapsed[live] += step_seconds
                cube = raw._cube_root_states
                lifted = raw.lifted_object.to(device).bool() & live
                first_lift = torch.where(lifted & ~ever_lifted, elapsed, first_lift)
                ever_lifted |= lifted
                # Keep the legacy reference for tilt and lift diagnostics in both modes.
                resting = live & ~ever_lifted
                min_cos = torch.where(resting, torch.minimum(min_cos, tilt_cosine(cube[:, 3:7], reference)),
                                      min_cos)
                distance = raw.curr_dist
                min_distance = torch.where(live, torch.minimum(min_distance, distance), min_distance)
                closing = raw.actions[:, 6] < 0
                new_closure = live & closing & gripper_open & (distance < args.closure_radius) & ~closure
                if bool(new_closure.any()):
                    relative = raw._rigid_body_vel[:, raw.gripper_idx] - cube[:, 7:10]
                    values = torch.stack((relative.norm(dim=-1), relative[:, :2].norm(dim=-1),
                                          cube[:, 7:10].norm(dim=-1), distance), dim=-1)
                    closure_values[new_closure] = values[new_closure].to(closure_values.dtype)
                    closure_time[new_closure] = elapsed[new_closure]
                closure |= new_closure
                gripper_open = torch.where(live, ~closing, gripper_open)
                base_now = raw._robot_root_states[:, :2]
                path += torch.where(live, (base_now - base_last).norm(dim=-1), torch.zeros_like(path))
                base_last = base_now.clone()
                if front_camera is not None:
                    if tracker is not None:
                        # The env's masks of this step (same cameras and object origin).
                        front, wrist = tracker.visible_front.to(device), tracker.visible_wrist.to(device)
                        age = tracker.age.to(device=device, dtype=max_unmeasured.dtype)
                        max_unmeasured = torch.where(live, torch.maximum(max_unmeasured, age), max_unmeasured)
                    else:
                        front, wrist = visibility()
                    visible = front | wrist
                    lost = live & ~visible
                    live_steps += live.float()
                    front_steps += (live & front).float()
                    wrist_steps += (live & wrist).float()
                    visible_steps += (live & visible).float()
                    first_lost = torch.where(lost & torch.isnan(first_lost), elapsed, first_lost)
                    zero = torch.zeros_like(gap)
                    gap = torch.where(lost, gap + step_seconds, torch.where(live, zero, gap))
                    # The closing step starts the second phase of the split gaps.
                    phase_gap = torch.where(new_closure, zero, phase_gap)
                    phase_gap = torch.where(lost, phase_gap + step_seconds, torch.where(live, zero, phase_gap))
                    max_gap = torch.where(live, torch.maximum(max_gap, gap), max_gap)
                    max_gap_before = torch.where(live & ~closure, torch.maximum(max_gap_before, phase_gap),
                                                 max_gap_before)
                    max_gap_after = torch.where(live & closure, torch.maximum(max_gap_after, phase_gap),
                                                max_gap_after)
                    visible_at_closure = torch.where(new_closure, visible, visible_at_closure)

                finished = (terminated | truncated).reshape(-1).to(device).bool()
                counted = finished & live
                if bool(counted.any()):
                    index = counted.nonzero(as_tuple=False).flatten()
                    robot = raw._robot_root_states[index]
                    roll, pitch, _ = euler_from_quat(robot[:, 3:7])
                    robot_fell = ((roll.abs() > ROBOT_TILT_LIMIT) | (pitch.abs() > ROBOT_TILT_LIMIT)
                                  | (robot[:, 2] < ROBOT_MIN_HEIGHT))
                    object_fell = cube[index, 2] + OBJECT_FALL_MARGIN < raw.table_heights[index]
                    chassis = (collision_flag[index].bool() if collision_flag is not None
                               else torch.zeros_like(object_fell))
                    net = (base_last[index] - base_start[index]).norm(dim=-1)
                    tilt = torch.rad2deg(torch.acos(min_cos[index].clamp(-1., 1.)))
                    columns = {
                        "env_id": index, "success": raw.episode_success[index].bool(),
                        "steps": raw.progress_buf[index], "seconds": elapsed[index],
                        "ever_lifted": ever_lifted[index], "first_lift_s": first_lift[index],
                        "max_tilt_deg_before_lift": tilt, "tipped_before_lift": min_cos[index] < cos_tip,
                        "min_ee_object_distance_m": min_distance[index],
                        "closure_found": closure[index], "closure_s": closure_time[index],
                        "closure_rel_speed_mps": closure_values[index, 0],
                        "closure_rel_speed_xy_mps": closure_values[index, 1],
                        "closure_object_speed_mps": closure_values[index, 2],
                        "closure_distance_m": closure_values[index, 3],
                        "base_path_m": path[index], "base_net_m": net,
                        "hard_failure": raw._terminate_buf[index].bool(),
                        "timeout": raw.timeout_buf[index].bool(),
                        "chassis_collision": chassis, "object_fell": object_fell, "robot_fell": robot_fell}
                    if getattr(raw, "conveyor_cfg", None) is not None:
                        # Signed episode command, distinct from measured object speed at closure.
                        columns["belt_vy_mps"] = raw.vel_line_forward_y_level02[index]
                    elif raw.table_level == "Level01":
                        columns["table_vy_mps"] = raw.vel_line_forward_y[index]
                    if stable_grip:
                        columns["grip_hold_s"] = raw.grip_hold_seconds[index]
                        columns["grip_best_s"] = raw.grip_best_seconds[index]
                    pose_metrics = getattr(raw, "pose_metrics", None)
                    if pose_metrics is not None:
                        columns.update(zip(JAW_ANGLES, pose_metrics.angles[index].unbind(1)))
                        columns["ever_pinched"] = pose_metrics.ever_pinched[index]
                    if hasattr(raw, "physics_failed"):
                        columns["physics_failed"] = raw.physics_failed[index]
                    if getattr(args, "long_box_yaw", None):
                        yaw = raw.yaw_metrics
                        columns["box_initial_angle_deg"] = yaw.start_yaw[index]
                        columns["box_valid"] = raw.yaw_valid[index] & ~raw.physics_failed[index]
                        columns["box_clear"] = yaw.clear[index]
                        columns.update(zip(BOX_ERRORS, yaw.errors[index].unbind(1)))
                    if front_camera is not None:
                        steps_live = live_steps[index].clamp_min(1.)
                        columns.update({
                            "vis_fraction": visible_steps[index] / steps_live,
                            "vis_front_fraction": front_steps[index] / steps_live,
                            "vis_wrist_fraction": wrist_steps[index] / steps_live,
                            "visible_at_start": visible_start[index],
                            "visible_at_closure": visible_at_closure[index],
                            "first_lost_s": first_lost[index], "max_gap_s": max_gap[index],
                            "max_gap_before_closure_s": max_gap_before[index],
                            "max_gap_after_closure_s": max_gap_after[index]})
                    if tracker is not None:
                        columns.update({"max_unmeasured_s": max_unmeasured[index],
                                        "lost_track": raw.perception_lost[index].to(device).bool()})
                    columns = {key: value.detach().cpu().tolist() for key, value in columns.items()}
                    for row in range(len(columns["env_id"])):
                        record = {key: values[row] for key, values in columns.items()}
                        env_id = int(record["env_id"])
                        record.update(wave=wave, env_id=env_id, slot=env_id // num_objects,
                                      object=object_names[env_id % num_objects], steps=int(record["steps"]))
                        for key in ("first_lift_s", "closure_s", "closure_rel_speed_mps", "closure_rel_speed_xy_mps",
                                    "closure_object_speed_mps", "closure_distance_m", "first_lost_s", *JAW_ANGLES,
                                    *BOX_ERRORS, "box_initial_angle_deg"):
                            if record.get(key) is not None and math.isnan(record[key]):
                                record[key] = None
                        if "box_valid" in record and record["object"] not in raw.yaw_metrics.names:
                            record.update(dict.fromkeys(BOX_FIELDS))
                        for key in RECORD_FIELDS:
                            record.setdefault(key, None)  # visibility fields without cameras
                        if front_camera is not None:
                            if not record["closure_found"]:
                                record["visible_at_closure"] = record["max_gap_after_closure_s"] = None
                            if wrist_camera is None:
                                record["vis_wrist_fraction"] = None
                        record["base_path_ratio"] = (record["base_path_m"] / record["base_net_m"]
                                                     if record["base_net_m"] >= MIN_NET_DISPLACEMENT else None)
                        record["outcome"] = classify_outcome(
                            record["success"], record["hard_failure"], record["timeout"],
                            record["chassis_collision"], record["object_fell"], record["robot_fell"],
                            record["ever_lifted"], record["tipped_before_lift"],
                            lost_track=bool(record["lost_track"]), physics_failed=record.pop("physics_failed", False),
                            grip_best_s=record.get("grip_best_s"))
                        records.append(record)
                completed |= finished
                if bool(completed.all()):
                    break
            if not bool(completed.all()):
                raise RuntimeError("An evaluation episode exceeded its configured time limit")

    for name, before in frozen.items():
        after = getattr(agent, name).state_dict()
        if before.keys() != after.keys() or any(not torch.equal(value, after[key]) for key, value in before.items()):
            raise RuntimeError("Evaluation modified the frozen scaler {}".format(name))
    counts = {name: sum(record["object"] == name for record in records) for name in object_names}
    if set(counts.values()) != {args.episodes_per_object}:
        raise RuntimeError("Episodes per object differ from the plan: {}".format(counts))
    facts = {"num_envs": n, "waves": len(plan), "control_steps": steps,
             "max_episode_length": int(raw.max_episode_length),
             "hold_steps": None if stable_grip else int(raw.hold_steps),
             "task_level": raw.table_level, "deterministic_policy": bool(agent.policy.deterministic),
             "scalers_unchanged": True,
             "visibility_source": ("env.perception" if tracker is not None
                                   else "command-line cameras" if front_camera is not None else None),
             "perception": tracker.settings if tracker is not None else None}
    if stable_grip:
        facts["success_mode"] = "stable_grip"
    return records, facts


# ---------------------------------------------------------------------- CLI
def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", type=Path, required=True,
                        help="Training run containing teacher_run.json, its YAML and checkpoints/")
    parser.add_argument("--checkpoint", default="latest",
                        help="latest (default), best, a step number (e.g. 25000), filename or path")
    parser.add_argument("--objects", default=None,
                        help="all, one name or a comma-separated list (default: the run's own objects)")
    parser.add_argument("--episodes_per_object", type=int, default=100)
    parser.add_argument("--long_box_yaw", choices=("toward", "away"),
                        help="Level02 only. Set the three long boxes to matched 45-degree orientations")
    parser.add_argument("--envs_per_object", type=int, default=34,
                        help="Parallel environments per object (default 34: 1020 for 30 objects)")
    parser.add_argument("--seed", type=int, default=2026, help="Wave w resets with seed + w (default 2026)")
    parser.add_argument("--device", default="cuda:0", help="Policy and simulation GPU (default cuda:0)")
    parser.add_argument("--tip_deg", type=float, default=45.,
                        help="Tilt before the first lift that counts as knocked over (default 45)")
    parser.add_argument("--closure_radius", type=float, default=.2,
                        help="EE-object origin distance for a closing event (default 0.2 m, as the env's lift proxy)")
    parser.add_argument("--output_dir", type=Path,
                        help="New directory (default: RUN/eval/<level>_<checkpoint>_seed<seed>_<time>)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the resolved run, objects and waves without loading Isaac Gym")
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--motion_level", choices=("Level01", "Level02", "Level03"),
                      help="Override a D1 run's saved task level (Level01 moving table, Level02 conveyor, Level03 carrier)")
    task.add_argument("--level03_preset", choices=tuple(LEVEL03_PRESETS), default=None,
                      help="Evaluate on a named Level03 variant instead of the run's saved Level03 "
                           "(hard = Level03-H; see train_teacher_d1_piper_ekf.sh --help)")
    cameras = parser.add_argument_group(
        "camera visibility (statistics only; defaults are placeholders until the real mounts are known)")
    front, wrist = DEFAULT_FRONT_CAMERA, DEFAULT_WRIST_CAMERA
    cameras.add_argument("--front_camera_pos", type=float, nargs=3, default=list(front["position"]),
                         metavar=("X", "Y", "Z"), help="In the robot base frame (x forward, z up), metres")
    cameras.add_argument("--front_camera_rpy", type=float, nargs=3, default=list(front["rpy_deg"]),
                         metavar=("ROLL", "PITCH", "YAW"),
                         help="Degrees relative to the base; positive pitch looks down")
    cameras.add_argument("--front_camera_fov", type=float, nargs=2, default=list(front["fov_deg"]),
                         metavar=("H", "V"), help="Horizontal and vertical FOV, degrees")
    cameras.add_argument("--front_camera_range", type=float, nargs=2, default=list(front["range_m"]),
                         metavar=("NEAR", "FAR"), help="Depth range along the optical axis, metres")
    cameras.add_argument("--wrist_camera_pos", type=float, nargs=3, default=list(wrist["position"]),
                         metavar=("X", "Y", "Z"), help="In the end_effector (TCP) frame, +z = approach, metres")
    cameras.add_argument("--wrist_camera_rpy", type=float, nargs=3, default=list(wrist["rpy_deg"]),
                         metavar=("ROLL", "PITCH", "YAW"),
                         help="Degrees relative to the TCP; the default 0 -90 0 looks along the approach axis")
    cameras.add_argument("--wrist_camera_fov", type=float, nargs=2, default=list(wrist["fov_deg"]),
                         metavar=("H", "V"))
    cameras.add_argument("--wrist_camera_range", type=float, nargs=2, default=list(wrist["range_m"]),
                         metavar=("NEAR", "FAR"))
    cameras.add_argument("--no_wrist_camera", action="store_true", help="Front camera only")
    cameras.add_argument("--lost_thresholds", type=float, nargs="+", default=list(DEFAULT_LOST_THRESHOLDS),
                         metavar="SECONDS", help="Loss-of-view durations to report (default 0.5 1.0 1.5)")
    return parser


def describe_camera(camera):
    if camera is None:
        return "none"
    return "on {} at ({:.3f}, {:.3f}, {:.3f}) m, rpy ({:g}, {:g}, {:g}) deg, FOV {:g}x{:g} deg, range {:g}-{:g} m".format(
        camera["parent"], *camera["position"], *camera["rpy_deg"], *camera["fov_deg"], *camera["range_m"])


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.episodes_per_object <= 0 or args.envs_per_object <= 0:
        parser.error("--episodes_per_object and --envs_per_object must be positive")
    if not 0 <= args.seed < 2 ** 32:
        parser.error("--seed must be in [0, 2**32)")
    if not re.fullmatch(r"cuda:\d+", args.device):
        parser.error("--device must be a CUDA device such as cuda:0")
    if not 0 < args.tip_deg < 180 or args.closure_radius <= 0:
        parser.error("--tip_deg must be in (0, 180) and --closure_radius positive")
    if any(not math.isfinite(value) or value <= 0 for value in args.lost_thresholds):
        parser.error("--lost_thresholds must be positive seconds")
    args.lost_thresholds = sorted(set(args.lost_thresholds))
    try:
        args.front_camera = make_camera("base", args.front_camera_pos, args.front_camera_rpy,
                                        args.front_camera_fov, args.front_camera_range)
        args.wrist_camera = None if args.no_wrist_camera else make_camera(
            "end_effector", args.wrist_camera_pos, args.wrist_camera_rpy, args.wrist_camera_fov,
            args.wrist_camera_range)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        run = load_run(args.run_dir, args.checkpoint, args.objects, args.level03_preset, args.motion_level)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    perception = run["perception"]
    env_perception = perception["enabled"]
    if env_perception:
        # The policy acted on these cameras' measurements: evaluate with them.
        args.front_camera, args.wrist_camera = cameras_from_perception(perception)
    names = run["objects"]
    if args.long_box_yaw:
        if run["task_level"] != "Level02" or "stableGrip" not in run["task"] or run["robot_profile"] != "d1_piper_l":
            parser.error("--long_box_yaw requires D1/Piper Level02 with stable grip")
        print("Long boxes at 45 degrees, leading end " + args.long_box_yaw, flush=True)
    plan = wave_plan(len(names), args.envs_per_object, args.episodes_per_object)
    num_envs = len(names) * args.envs_per_object
    if args.output_dir is None:
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
        prefix = "level03h" if run["task"]["preset"] == "hard" else (run["task_level"] or "Level03").lower()
        if args.long_box_yaw:
            prefix += "_" + args.long_box_yaw
        args.output_dir = run["run_dir"] / "eval" / "{}_{}_seed{}_{}".format(
            prefix, run["checkpoint"].stem, args.seed, stamp)
    args.output_dir = args.output_dir.expanduser().resolve()
    print("Checkpoint: {}\nSaved config: {} ({}, {})\nTask: {}\nObjects ({}): {}\n"
          "Environments: {} ({} per object); waves: {}; episodes per object: {}; seed: {}\nOutput: {}".format(
              run["checkpoint"], run["config_path"], run["robot_profile"], run["saved_task_level"],
              describe_task(run["task"]), len(names), ", ".join(names), num_envs, args.envs_per_object, plan,
              args.episodes_per_object, args.seed, args.output_dir), flush=True)
    placeholder = (args.front_camera["position"] == DEFAULT_FRONT_CAMERA["position"]
                   and args.front_camera["rpy_deg"] == DEFAULT_FRONT_CAMERA["rpy_deg"])
    if env_perception:
        source = ("the run's env.perception (its saved YAML; --front_camera_*, --wrist_camera_* and "
                  "--no_wrist_camera are ignored): the policy sees simulated measurements, {}".format(
                      "lost_track after {:g} s without one".format(perception["lostTimeout"])
                      if perception["lostTimeout"] > 0 else "no lost_track termination"))
        note = "\nNote: the run was trained with the assumed D435 mounts (utils/camera_model.py)." if placeholder else ""
    else:
        source = "command line (statistics only: the policy observes the simulator's object pose)"
        note = ("\nNote: these are the assumed D435 mounts (utils/camera_model.py); set the real ones with "
                "--front_camera_* / --wrist_camera_*." if placeholder else "")
    print("Cameras: {}\nFront camera: {}\nWrist camera: {}\nLoss-of-view thresholds: {} s{}".format(
        source, describe_camera(args.front_camera), describe_camera(args.wrist_camera),
        ", ".join("{:g}".format(value) for value in args.lost_thresholds), note), flush=True)
    if args.dry_run:
        return None
    args.output_dir.mkdir(parents=True, exist_ok=False)
    # Asset and low-level policy paths in the saved YAML are relative to DQ_high-level.
    os.chdir(str(SCRIPT_DIR))
    trainer = build_trainer(run, args, num_envs)
    raw = trainer.env._env
    try:
        if run["task_level"] is not None and raw.table_level != run["task_level"]:
            raise RuntimeError("Expected {}, environment loaded {}".format(run["task_level"], raw.table_level))
        if ("stableGrip" in run["task"]) != getattr(raw, "stable_grip_enabled", False):
            raise RuntimeError("Environment success criterion differs from the saved stableGrip setting")
        if args.long_box_yaw:
            raw.enable_yaw_metrics(args.long_box_yaw)
            if not raw.yaw_metrics.slots.numel():
                raise ValueError("--long_box_yaw needs at least one of the three long boxes")
        records, facts = evaluate(trainer, names, plan, args)
    finally:
        if getattr(raw, "viewer", None) is not None:
            raw.gym.destroy_viewer(raw.viewer)
        raw.gym.destroy_sim(raw.sim)
    summary = summarize(records, names, args.lost_thresholds)
    if args.long_box_yaw:
        summary["long_boxes"] = summarize_long_boxes(records, args.long_box_yaw)
        print("Long boxes ({direction}) {successes}/{episodes}, invalid {invalid}".format(
            **summary["long_boxes"]), flush=True)
    payload = {"run_dir": str(run["run_dir"]), "checkpoint": str(run["checkpoint"]),
               "checkpoint_step": run["checkpoint_step"], "objects": names,
               "settings": {"seed": args.seed, "episodes_per_object": args.episodes_per_object,
                            "envs_per_object": args.envs_per_object, "wave_seed": "seed + wave_index",
                            "tip_deg": args.tip_deg, "closure_radius_m": args.closure_radius,
                            "min_net_displacement_m": MIN_NET_DISPLACEMENT, "device": args.device,
                            "cameras": {"front": camera_settings(args.front_camera),
                                        "wrist": camera_settings(args.wrist_camera),
                                        "source": "env.perception" if env_perception else "command line",
                                        "visibility_point": "object root origin",
                                        "placeholder_front_mount": placeholder},
                            "perception": perception if env_perception else None,
                            "task": run["task"],
                            "lost_thresholds_s": args.lost_thresholds},
               "environment": facts, **summary}
    write_outputs(args.output_dir, payload, records)
    print(format_table(summary), flush=True)
    print(format_visibility_table(summary, args.lost_thresholds), flush=True)
    print("Saved {} episodes: {}".format(len(records), args.output_dir), flush=True)
    return payload


if __name__ == "__main__":
    main()
