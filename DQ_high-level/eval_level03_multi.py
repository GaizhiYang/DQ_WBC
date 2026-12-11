#!/usr/bin/env python3
"""Deterministic per-object evaluation of a saved D1/Piper teacher on its own Level03 task.

Training's "SuccessRate / <object>" curves come from stochastic rollouts. This
script replays one checkpoint with the deterministic policy (the action mean)
on the run's saved task. The run directory supplies the YAML (Level03 resets
and table motion), the objects and the observation/control settings, as with
play_teacher_sgs_ekf.py --task-mode saved. No transition is stored, no PPO
update runs, and the online T is not trained (env.eval).

From any directory, after conda activate dqwbc:
  bash DQ_high-level/eval_level03_multi.sh --run_dir DQ_high-level/DQ_teacher/d1-piper-pick-multi-ekf/esra_6d_nosup_multi30_s44 --checkpoint 25000
  bash DQ_high-level/eval_level03_multi.sh --run_dir PATH --checkpoint 25000 --dry-run
To compare runs, loop over --run_dir with the same --checkpoint and settings.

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
              arm_tracking_fail     any other early termination (the env's EE-height check)
              timeout_dropped       lifted at least once, never held for holdSteps steps
              timeout_knocked_over  never lifted; the object tipped more than --tip_deg
              timeout_no_grasp      never lifted and still upright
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

summary.json holds the settings plus per-object and overall aggregates:
  - success rate with a Wilson 95% interval;
  - outcome fractions;
  - success time;
  - tip-over rate;
  - closure speeds of successful vs failed episodes.
"""

import argparse
import csv
import json
import math
import os
import re
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path

from play_teacher_sgs_ekf import resolve_checkpoint
from utils.config import select_objects

SCRIPT_DIR = Path(__file__).resolve().parent

OUTCOMES = ("success", "chassis_collision", "object_fell", "robot_fell", "arm_tracking_fail",
            "timeout_dropped", "timeout_knocked_over", "timeout_no_grasp", "other")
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
    "chassis_collision", "object_fell", "robot_fell")


# ------------------------------------------------------------- pure helpers
def classify_outcome(success, hard_failure, timeout, chassis_collision, object_fell, robot_fell,
                     ever_lifted, tipped):
    """Outcome of one finished episode. As in the env, hard failures win over timeouts."""
    if success:
        return "success"
    if hard_failure or chassis_collision:
        if chassis_collision:
            return "chassis_collision"
        if object_fell:
            return "object_fell"
        if robot_fell:
            return "robot_fell"
        return "arm_tracking_fail"
    if timeout:
        if ever_lifted:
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


def summarize_episodes(records):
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

    return {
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


def summarize(records, object_names):
    """Per-object and overall aggregates; overall adds the macro (per-object mean) success rate."""
    per_object = {name: summarize_episodes([r for r in records if r["object"] == name])
                  for name in object_names}
    overall = summarize_episodes(records)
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

    header = "{:22s} {:>4s} {:>7s} {:>13s} {:>6s} {:>7s} {:>7s} {:>7s} {:>5s} {:>7s} {:>5s} {:>6s} {:>11s}".format(
        "object", "n", "success", "95% CI", "time", "dropped", "knocked", "nograsp", "fell",
        "chassis", "other", "tipped", "v_close s/f")
    lines = [header, "-" * len(header)]
    rows = sorted(summary["per_object"].items(),
                  key=lambda item: (item[1]["success_rate"] if item[1]["success_rate"] is not None else 2., item[0]))
    rows.append(("OVERALL", summary["overall"]))
    for name, entry in rows:
        low, high = entry["success_rate_ci95"]
        lines.append("{:22s} {:4d} {:>7s} {:>13s} {:>6s} {:>7s} {:>7s} {:>7s} {:>5s} {:>7s} {:>5s} {:>6s} {:>11s}".format(
            name[:22], entry["episodes"], _cell(entry["success_rate"], 3),
            "[{}, {}]".format(_cell(low), _cell(high)), _cell(entry["success_time_mean_s"]),
            _cell(fraction(entry, "timeout_dropped")), _cell(fraction(entry, "timeout_knocked_over")),
            _cell(fraction(entry, "timeout_no_grasp")), _cell(fraction(entry, "object_fell")),
            _cell(fraction(entry, "chassis_collision")),
            _cell(fraction(entry, "robot_fell", "arm_tracking_fail", "other")),
            _cell(entry["tipped_before_lift_rate"]),
            "{}/{}".format(_cell(entry["closure_rel_speed_median_success_mps"]),
                           _cell(entry["closure_rel_speed_median_failure_mps"]))))
    overall = summary["overall"]
    lines.append("macro success (mean over objects): {}; objects below 0.8: {}".format(
        _cell(overall["macro_success_rate"], 3), ", ".join(overall["objects_below_0_8"]) or "none"))
    return "\n".join(lines)


def write_outputs(output_dir, summary_payload, records):
    output_dir = Path(output_dir)
    (output_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n")
    with (output_dir / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RECORD_FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow({key: ("" if record[key] is None else record[key]) for key in RECORD_FIELDS})


# ------------------------------------------------------------ run handling
def resolve_run_dir(path):
    """A run directory given from the current directory, DQ_high-level or the repository root."""
    path = Path(path).expanduser()
    candidates = [path] if path.is_absolute() else [Path.cwd() / path, SCRIPT_DIR / path, SCRIPT_DIR.parent / path]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    raise ValueError("Run directory not found: {}".format(path))


def load_run(run_dir, checkpoint, objects=None):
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
    spec = objects or metadata.get("arguments", {}).get("object_name") or "all"
    names = list(select_objects(env_cfg["asset"]["asset_multi"], spec))
    match = re.fullmatch(r"agent_(\d+)\.pt", checkpoint.name)
    return {"run_dir": run_dir, "checkpoint": checkpoint, "config_path": config_path,
            "objects": names, "planned_timesteps": int(metadata.get("planned_timesteps", 120000)),
            "checkpoint_step": int(match.group(1)) if match else None,
            "task_level": env_cfg.get("D1_bench_task_level"),
            "robot_profile": env_cfg.get("robotProfile", "b1z1"),
            "max_episode_length": env_cfg.get("maxEpisodeLength"),
            "hold_steps": env_cfg.get("holdSteps")}


def build_trainer(run, args, num_envs):
    # Isaac Gym must load before torch; the teacher entry point does that.
    from train_multistate_DQ_teacher import get_trainer

    argv = ["--checkpoint", str(run["checkpoint"]), "--task", "B1Z1PickMulti",
            "--object_name", ",".join(run["objects"]), "--num_envs", str(num_envs),
            "--eval_episodes", str(len(run["objects"]) * args.episodes_per_object),
            "--seed", str(args.seed), "--timesteps", str(run["planned_timesteps"]),
            "--rl_device", args.device, "--sim_device", args.device, "--headless"]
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
            for _ in range(raw.max_episode_length):
                actions = agent.act(states, timestep=steps, timesteps=trainer.timesteps)[0]
                actions[completed.to(actions.device)] = 0
                states, _, terminated, truncated, _ = env.step(actions)
                steps += 1
                live = ~completed
                elapsed[live] += float(raw.control_freq_low * raw.dt)
                cube = raw._cube_root_states
                lifted = raw.lifted_object.to(device).bool() & live
                first_lift = torch.where(lifted & ~ever_lifted, elapsed, first_lift)
                ever_lifted |= lifted
                # Tilt counts only while the object rests on the table (before any lift).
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
                    columns = {key: value.detach().cpu().tolist() for key, value in columns.items()}
                    for row in range(len(columns["env_id"])):
                        record = {key: values[row] for key, values in columns.items()}
                        env_id = int(record["env_id"])
                        record.update(wave=wave, env_id=env_id, slot=env_id // num_objects,
                                      object=object_names[env_id % num_objects], steps=int(record["steps"]))
                        for key in ("first_lift_s", "closure_s", "closure_rel_speed_mps", "closure_rel_speed_xy_mps",
                                    "closure_object_speed_mps", "closure_distance_m"):
                            if record[key] is not None and math.isnan(record[key]):
                                record[key] = None
                        record["base_path_ratio"] = (record["base_path_m"] / record["base_net_m"]
                                                     if record["base_net_m"] >= MIN_NET_DISPLACEMENT else None)
                        record["outcome"] = classify_outcome(
                            record["success"], record["hard_failure"], record["timeout"],
                            record["chassis_collision"], record["object_fell"], record["robot_fell"],
                            record["ever_lifted"], record["tipped_before_lift"])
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
             "max_episode_length": int(raw.max_episode_length), "hold_steps": int(raw.hold_steps),
             "task_level": raw.table_level, "deterministic_policy": bool(agent.policy.deterministic),
             "scalers_unchanged": True}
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
    parser.add_argument("--envs_per_object", type=int, default=34,
                        help="Parallel environments per object (default 34: 1020 for 30 objects)")
    parser.add_argument("--seed", type=int, default=2026, help="Wave w resets with seed + w (default 2026)")
    parser.add_argument("--device", default="cuda:0", help="Policy and simulation GPU (default cuda:0)")
    parser.add_argument("--tip_deg", type=float, default=45.,
                        help="Tilt before the first lift that counts as knocked over (default 45)")
    parser.add_argument("--closure_radius", type=float, default=.2,
                        help="EE-object origin distance for a closing event (default 0.2 m, as the env's lift proxy)")
    parser.add_argument("--output_dir", type=Path,
                        help="New directory (default: RUN/eval/level03_<checkpoint>_seed<seed>_<time>)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the resolved run, objects and waves without loading Isaac Gym")
    return parser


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
    try:
        run = load_run(args.run_dir, args.checkpoint, args.objects)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    names = run["objects"]
    plan = wave_plan(len(names), args.envs_per_object, args.episodes_per_object)
    num_envs = len(names) * args.envs_per_object
    if args.output_dir is None:
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
        args.output_dir = run["run_dir"] / "eval" / "level03_{}_seed{}_{}".format(
            run["checkpoint"].stem, args.seed, stamp)
    args.output_dir = args.output_dir.expanduser().resolve()
    print("Checkpoint: {}\nSaved config: {} ({}, {})\nObjects ({}): {}\n"
          "Environments: {} ({} per object); waves: {}; episodes per object: {}; seed: {}\nOutput: {}".format(
              run["checkpoint"], run["config_path"], run["robot_profile"], run["task_level"], len(names),
              ", ".join(names), num_envs, args.envs_per_object, plan, args.episodes_per_object, args.seed,
              args.output_dir), flush=True)
    if run["task_level"] != "Level03":
        print("Note: the saved task level is {}, not Level03.".format(run["task_level"]), flush=True)
    if args.dry_run:
        return None
    args.output_dir.mkdir(parents=True, exist_ok=False)
    # Asset and low-level policy paths in the saved YAML are relative to DQ_high-level.
    os.chdir(str(SCRIPT_DIR))
    trainer = build_trainer(run, args, num_envs)
    raw = trainer.env._env
    try:
        records, facts = evaluate(trainer, names, plan, args)
    finally:
        if getattr(raw, "viewer", None) is not None:
            raw.gym.destroy_viewer(raw.viewer)
        raw.gym.destroy_sim(raw.sim)
    summary = summarize(records, names)
    payload = {"run_dir": str(run["run_dir"]), "checkpoint": str(run["checkpoint"]),
               "checkpoint_step": run["checkpoint_step"], "objects": names,
               "settings": {"seed": args.seed, "episodes_per_object": args.episodes_per_object,
                            "envs_per_object": args.envs_per_object, "wave_seed": "seed + wave_index",
                            "tip_deg": args.tip_deg, "closure_radius_m": args.closure_radius,
                            "min_net_displacement_m": MIN_NET_DISPLACEMENT, "device": args.device},
               "environment": facts, **summary}
    write_outputs(args.output_dir, payload, records)
    print(format_table(summary), flush=True)
    print("Saved {} episodes: {}".format(len(records), args.output_dir), flush=True)
    return payload


if __name__ == "__main__":
    main()
