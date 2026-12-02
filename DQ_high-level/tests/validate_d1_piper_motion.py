#!/usr/bin/env python3
"""Validate the frozen D1/Piper controller in the production PhysX teacher.

Run from any directory with the dqwbc Python (and its lib directory on
LD_LIBRARY_PATH if that conda environment has not been activated)::

    python DQ_high-level/tests/validate_d1_piper_motion.py \
        --seeds 43 44 45 --output-dir /tmp/d1_motion_validation

For a quick check, use ``--seeds 43 --cases turn_pos``. ``--describe`` prints
thresholds; ``--self-test`` validates the analysis on synthetic rigid motion.
Neither option imports Isaac Gym. This script never optimizes either policy.

Every seed runs in a fresh process. Each command starts a new episode, settles
at zero command for 1.28 seconds, then holds its command for 4.8 seconds. Every
physics tick is recorded. Each environment must pass separately; an average
across environments cannot hide a failure. Episode termination is recorded and
fails validation; it never triggers an automatic reset within a command.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "static": (0.0, 0.0, 0.0),
    "turn_pos": (0.0, 0.0, 0.4),
    "turn_neg": (0.0, 0.0, -0.4),
    "forward": (0.2, 0.0, 0.0),
    "combined": (0.2, 0.0, 0.4),
}
# Declared before the friction fix; do not tune these to make a run pass.
LIMITS = {
    "vx_mean_error_m_s": 0.07,
    "vy_mean_abs_m_s": 0.06,
    "yaw_mean_error_rad_s": 0.12,
    "vx_rmse_m_s": 0.12,
    "vy_rmse_m_s": 0.10,
    "yaw_rmse_rad_s": 0.18,
    "static_planar_drift_m": 0.12,
    "zero_yaw_heading_drift_rad": 0.08,
    "pure_turn_planar_drift_m": 0.25,
    "commanded_path_endpoint_error_m": 0.25,
    "yaw_gyro_integral_error_rad": 0.03,
    "quaternion_gyro_integral_error_rad": 0.05,
    "min_height_m": 0.25,
    "max_height_m": 0.65,
    "max_roll_pitch_rad": 0.65,
    "max_ee_error_m": 0.20,
}
COLUMNS = (
    ["root_x", "root_y", "root_z", "qx", "qy", "qz", "qw",
     "vx_world", "vy_world", "vz_world", "wx_world", "wy_world", "wz_world", "ee_error"]
    + [f"action{i}" for i in range(16)]
    + [f"wheel_vel{i}" for i in range(4)]
    + [f"wheel_torque{i}" for i in range(4)]
)


def write_report(path, report):
    """Keep progress reports readable while another process inspects them."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def quat_mul(a, b):
    """Hamilton product of xyzw quaternions with broadcast batch axes."""
    av, bv = a[..., :3], b[..., :3]
    aw, bw = a[..., 3:], b[..., 3:]
    return np.concatenate((aw * bv + bw * av + np.cross(av, bv),
                           aw * bw - np.sum(av * bv, axis=-1, keepdims=True)), axis=-1)


def quat_euler(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def world_to_body(vector, quaternion):
    inverse = quaternion / np.linalg.norm(quaternion, axis=-1, keepdims=True)
    inverse = inverse.copy()
    inverse[..., :3] *= -1
    cross = 2 * np.cross(inverse[..., :3], vector)
    return vector + inverse[..., 3:] * cross + np.cross(inverse[..., :3], cross)


def analyze(initial, data, times, command, done_events, settle_done_events,
            low_dt=0.02, physics_dt=0.005):
    """Analyze [physics ticks, environments, COLUMNS] without importing torch."""
    if not np.isfinite(data).all() or not np.isfinite(initial).all():
        return {"passed": False, "failures": ["nonfinite physics/control data"]}
    root, ee, low_actions = data[:, :, :13], data[:, :, 13], data[:, :, 14:30]
    dt = np.diff(np.r_[0.0, times])
    if not len(times) or np.any(dt <= 0):
        return {"passed": False, "failures": ["invalid physics sample clock"]}
    duration = float(times[-1])
    tail = times > duration / 2 + 1e-6
    q = np.concatenate((initial[None, :, 3:7], root[:, :, 3:7]), axis=0)
    if np.any(np.linalg.norm(q, axis=-1) < 1e-8):
        return {"passed": False, "failures": ["invalid root quaternion"]}
    roll, pitch, yaw = quat_euler(q)
    yaw = np.unwrap(yaw, axis=0)
    omega = np.concatenate((initial[None, :, 10:13], root[:, :, 10:13]), axis=0)
    # Exact ZYX Euler yaw derivative for WORLD angular velocity, not simply wz.
    yawdot = omega[:, :, 2] + np.tan(pitch) * (
        np.cos(yaw) * omega[:, :, 0] + np.sin(yaw) * omega[:, :, 1])
    yaw_integral = np.sum((yawdot[:-1] + yawdot[1:]) * 0.5 * dt[:, None], axis=0)
    yaw_change = yaw[-1] - yaw[0]
    clock = np.r_[0.0, times]
    split = int(np.searchsorted(clock, duration / 2))
    heading_tail = (yaw[-1] - yaw[split]) / (duration - float(clock[split]))
    body_velocity = world_to_body(root[:, :, 7:10], root[:, :, 3:7])
    body_omega = world_to_body(root[:, :, 10:13], root[:, :, 3:7])

    # Independently integrate all three world gyro components into orientation.
    predicted = q[0] / np.linalg.norm(q[0], axis=-1, keepdims=True)
    for k, step_dt in enumerate(dt):
        rotation = (omega[k] + omega[k + 1]) * 0.5 * step_dt
        angle = np.linalg.norm(rotation, axis=-1, keepdims=True)
        scale = np.where(angle > 1e-12,
                         np.sin(angle / 2) / np.maximum(angle, 1e-12), 0.5)
        delta = np.concatenate((rotation * scale, np.cos(angle / 2)), axis=-1)
        predicted = quat_mul(delta, predicted)
        predicted /= np.linalg.norm(predicted, axis=-1, keepdims=True)
    final = q[-1] / np.linalg.norm(q[-1], axis=-1, keepdims=True)
    orientation_error = 2 * np.arccos(np.clip(
        np.abs(np.sum(predicted * final, axis=-1)), 0, 1))

    # Interval quaternion derivatives vs midpoint gyro are reported as well.
    previous = q[:-1].copy()
    previous[..., :3] *= -1
    increment = quat_mul(q[1:], previous)
    increment = np.where(increment[..., 3:] < 0, -increment, increment)
    sine = np.linalg.norm(increment[..., :3], axis=-1, keepdims=True)
    angle = 2 * np.arctan2(sine, np.maximum(increment[..., 3:], 0))
    scale = np.where(sine > 1e-12, angle / np.maximum(sine, 1e-12), 2.0)
    fd_omega = increment[..., :3] * scale / dt[:, None, None]
    gyro_difference = fd_omega - (omega[:-1] + omega[1:]) * 0.5

    vx, _, wz = command
    if abs(wz) > 1e-8:
        expected = np.array([vx / wz * math.sin(wz * duration),
                             vx / wz * (1 - math.cos(wz * duration))])
    else:
        expected = np.array([vx * duration, 0.0])
    cadence_ok = bool(np.all(np.abs(dt - physics_dt) <= max(1e-6, physics_dt * 1e-3)))
    failures = [] if cadence_ok else ["incorrect_physics_sample_cadence"]
    environments = []
    for i in range(root.shape[1]):
        mean_velocity = body_velocity[tail, i, :2].mean(0)
        mean_omega = float(body_omega[tail, i, 2].mean())
        vx_rmse = float(np.sqrt(np.mean((body_velocity[tail, i, 0] - vx) ** 2)))
        vy_rmse = float(np.sqrt(np.mean(body_velocity[tail, i, 1] ** 2)))
        yaw_rmse = float(np.sqrt(np.mean((body_omega[tail, i, 2] - wz) ** 2)))
        displacement = root[-1, i, :3] - initial[i, :3]
        initial_yaw = yaw[0, i]
        local = np.array([
            math.cos(initial_yaw) * displacement[0] + math.sin(initial_yaw) * displacement[1],
            -math.sin(initial_yaw) * displacement[0] + math.cos(initial_yaw) * displacement[1]])
        checks = {
            "no_task_termination": not any(
                i in event["env_ids"] for event in done_events + settle_done_events),
            "vx_mean_tracking": abs(mean_velocity[0] - vx) <= LIMITS["vx_mean_error_m_s"],
            "vy_mean_tracking": abs(mean_velocity[1]) <= LIMITS["vy_mean_abs_m_s"],
            "yaw_mean_tracking": abs(mean_omega - wz) <= LIMITS["yaw_mean_error_rad_s"],
            "heading_rate_tracking": abs(heading_tail[i] - wz) <= LIMITS["yaw_mean_error_rad_s"],
            "vx_rmse": vx_rmse <= LIMITS["vx_rmse_m_s"],
            "vy_rmse": vy_rmse <= LIMITS["vy_rmse_m_s"],
            "yaw_rmse": yaw_rmse <= LIMITS["yaw_rmse_rad_s"],
            "yaw_gyro_integral_consistency": abs(
                yaw_change[i] - yaw_integral[i]) <= LIMITS["yaw_gyro_integral_error_rad"],
            "quaternion_gyro_integral_consistency": (
                orientation_error[i] <= LIMITS["quaternion_gyro_integral_error_rad"]),
            "height": (root[:, i, 2].min() >= LIMITS["min_height_m"]
                       and root[:, i, 2].max() <= LIMITS["max_height_m"]),
            "roll_pitch": max(abs(roll[1:, i]).max(), abs(pitch[1:, i]).max()) <= LIMITS["max_roll_pitch_rad"],
            "ee_tracking": ee[:, i].max() <= LIMITS["max_ee_error_m"],
        }
        if vx == 0:
            key = "static_planar_drift_m" if wz == 0 else "pure_turn_planar_drift_m"
            checks["planar_drift"] = np.linalg.norm(local) <= LIMITS[key]
        else:
            checks["path_endpoint"] = np.linalg.norm(local - expected) <= LIMITS["commanded_path_endpoint_error_m"]
        if wz == 0:
            checks["heading_drift"] = abs(yaw_change[i]) <= LIMITS["zero_yaw_heading_drift_rad"]
        checks = {name: bool(passed) for name, passed in checks.items()}
        failed = [name for name, passed in checks.items() if not passed]
        failures.extend(f"env{i}:{name}" for name in failed)
        integration_checks = ("yaw_gyro_integral_consistency", "quaternion_gyro_integral_consistency")
        environments.append({
            "env_id": i, "passed": not failed, "checks": checks,
            "motion_passed": all(value for name, value in checks.items() if name not in integration_checks),
            "orientation_consistency_passed": all(checks[name] for name in integration_checks),
            "mean_body_vx": float(mean_velocity[0]), "mean_body_vy": float(mean_velocity[1]),
            "mean_body_wz": mean_omega, "vx_rmse": vx_rmse, "vy_rmse": vy_rmse, "yaw_rmse": yaw_rmse,
            "heading_change_rad": float(yaw_change[i]),
            "heading_rate_full": float(yaw_change[i] / duration), "heading_rate_tail": float(heading_tail[i]),
            "yaw_gyro_integral_rad": float(yaw_integral[i]),
            "yaw_gyro_integral_error_rad": float(yaw_change[i] - yaw_integral[i]),
            "quaternion_gyro_integral_error_rad": float(orientation_error[i]),
            "fd_omega_vs_gyro_rmse_rad_s": np.sqrt(np.mean(gyro_difference[:, i, :] ** 2, axis=0)).tolist(),
            "planar_displacement_m": float(np.linalg.norm(local)),
            "displacement_start_heading_xy_m": local.tolist(),
            "expected_path_endpoint_xy_m": expected.tolist(),
            "path_endpoint_error_m": float(np.linalg.norm(local - expected)),
            "height_min": float(root[:, i, 2].min()), "height_max": float(root[:, i, 2].max()),
            "maximum_ee_error": float(ee[:, i].max()),
        })
    return {
        "passed": not failures, "failures": failures, "environments": environments,
        "samples": len(times), "duration_s": duration, "physics_dt_s": physics_dt, "low_dt_s": low_dt,
        "sample_dt_min": float(dt.min()), "sample_dt_max": float(dt.max()), "sample_cadence_passed": cadence_ok,
        "command": list(command), "tail_start_seconds": duration / 2,
        "done_events": done_events, "settle_done_events": settle_done_events,
        "low_action_max": float(np.abs(low_actions).max()),
    }


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[43, 44, 45])
    parser.add_argument("--cases", choices=list(CASES), nargs="+", default=list(CASES))
    parser.add_argument("--steps", type=int, default=30, help="Commanded high-level steps after 8 settling steps.")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/d1_piper_motion_validation")
    parser.add_argument("--cfg-file", default=str(ROOT / "data/cfg/DQ_teacher_d1_piper.yaml"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--one-seed", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--describe", action="store_true", help="Print the fixed cases/thresholds without a simulator.")
    parser.add_argument("--self-test", action="store_true", help="Test the analysis on synthetic rigid motion, CPU only.")
    return parser


def run_seed(args):
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    from isaacgym import gymapi  # Must precede torch, including indirect imports.
    from isaacgym.torch_utils import quat_rotate_inverse
    import torch
    import yaml
    from train_multistate_DQ_teacher import get_trainer

    directory = args.output_dir / f"seed{args.one_seed}"
    directory.mkdir(parents=True, exist_ok=True)
    report = {"seed": args.one_seed, "status": "running", "passed": False,
              "limits": LIMITS, "cases": {}, "no_resets_within_case": True}
    raw, active = None, False
    traces, times, last_time, start_time = [], [], None, 0.0
    try:
        trainer = get_trainer(argv=[
            "--cfg_file", args.cfg_file, "--robot_profile", "d1_piper_l", "--task", "B1Z1PickMulti",
            "--object_name", "sugar_box", "--num_envs", str(args.num_envs), "--timesteps", "120000",
            "--seed", str(args.one_seed), "--rl_device", args.device, "--sim_device", args.device,
            "--motion_level", "Level00", "--control_freq", "8", "--roboinfo", "--no_velocity_obs",
            "--headless", "--future_pose_obs", "--sgs_mode", "disabled", "--no_tsil",
            "--experiment_dir", "/tmp/d1_teacher_tests", "--wandb_name", "strict_motion_regression"])
        env, raw = trainer.env, trainer.env._env
        source_files = ["envs/d1_piper_pickmulti.py", "envs/b1z1_base.py", "utils/d1_piper_policy.py",
                        "utils/d1_piper_robot.py",
                        "data/asset/d1_piper_l/d1_piper_l.urdf"]
        report["source_sha256"] = {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in source_files}
        config_path = Path(args.cfg_file).expanduser().resolve()
        report["configuration_path"] = str(config_path)
        report["source_sha256"]["configuration_yaml"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
        report["policy_sha256"] = hashlib.sha256(Path(raw.low_level_policy.onnx_path).read_bytes()).hexdigest()
        report["runtime"] = {
            "physics_dt_s": float(raw.sim_params.dt),
            "physics_substeps": int(raw.sim_params.substeps),
            "physics_internal_substep_s": float(raw.sim_params.dt) / int(raw.sim_params.substeps),
            "slices_per_cylinder": int(raw.slices_per_cylinder),
            "low_level_period_s": float(raw.dt),
            "control_frequency_inv": int(raw.control_freq_inv),
            "high_level_low_cycles": int(raw.control_freq_low),
            "high_level_period_s": float(raw.dt) * int(raw.control_freq_low),
            "random_control_period": bool(raw.rand_control),
        }
        properties = raw.gym.get_actor_dof_properties(raw.envs[0], raw.robot_handles[0])
        report["joint_friction_readback_env0"] = dict(zip(raw.dof_names, properties["friction"].astype(float).tolist()))
        (directory / "environment.yaml").write_text(yaml.safe_dump(trainer.teacher_config, sort_keys=False))
        original_refresh = raw._refresh_sim_tensors
        wheel_ids = raw.locomotion_ids[[3, 7, 11, 15]]

        def sample_refresh():
            nonlocal last_time
            original_refresh()
            if not active:
                return
            now = float(raw.gym.get_sim_time(raw.sim))
            if last_time is not None and now <= last_time + 1e-9:
                return
            local = quat_rotate_inverse(raw._robot_root_states[:, 3:7], raw.ee_pos - raw.arm_base)
            error = (raw.curr_ee_goal_cart - local).norm(dim=-1, keepdim=True)
            traces.append(torch.cat((raw._robot_root_states[:, :13], error, raw.last_low_actions,
                                     raw._dof_vel[:, wheel_ids], raw.torques[:, wheel_ids]), dim=-1)
                          .detach().cpu().numpy())
            times.append(now - start_time)
            last_time = now

        raw._refresh_sim_tensors = sample_refresh
        action = torch.zeros((args.num_envs, 9), device=raw.device)
        action[:, 6] = -1.0
        with torch.no_grad():
            for name in args.cases:
                active = False
                action[:, 7:] = 0
                raw.reset_buf.fill_(1)
                env.reset()
                settle_done = []
                for step in range(8):
                    _, _, done, _, _ = env.step(action)
                    if done.any():
                        settle_done.append({"step": step, "env_ids": done.flatten().nonzero().flatten().tolist()})
                initial = raw._robot_root_states.cpu().numpy().copy()
                command = CASES[name]
                action[:, 7] = command[0] / raw.cfg['env'].get('baseCommandVelocityLimit',
                                                             .45 if raw.commands_curriculum else .4)
                action[:, 8] = command[2] / 0.6
                traces, times, done_events = [], [], []
                start_time = float(raw.gym.get_sim_time(raw.sim))
                last_time, active = start_time, True
                for step in range(args.steps):
                    _, _, done, _, _ = env.step(action)
                    if done.any():
                        done_events.append({"step": step, "env_ids": done.flatten().nonzero().flatten().tolist()})
                active = False
                data, clock = np.stack(traces), np.array(times)
                np.savez_compressed(directory / (name + "_200hz.npz"), initial_root=initial,
                                    samples=data, times=clock, columns=np.array(COLUMNS))
                result = analyze(initial, data, clock, command, done_events, settle_done,
                                 float(raw.dt), float(raw.sim_params.dt))
                report["cases"][name] = result
                write_report(directory / "summary.json", report)
                print("CASE", args.one_seed, name, "passed", result["passed"],
                      "failures", result["failures"], flush=True)
        report["passed"] = all(case["passed"] for case in report["cases"].values())
        report["status"] = "complete"
    except Exception as exc:
        report["status"] = "error"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_report(directory / "summary.json", report)
        if raw is not None:
            raw.gym.destroy_sim(raw.sim)
    return 0 if report["passed"] else 1


def self_test():
    """Known rigid motion must pass; a stale gyro must fail integration checks."""
    times = np.arange(1, 961) * 0.005
    num_envs = 4
    for name, command in CASES.items():
        vx, _, wz = command
        data = np.zeros((len(times), num_envs, len(COLUMNS)))
        root, yaw = data[:, :, :13], wz * times
        root[:, :, 2] = 0.45
        root[:, :, 5], root[:, :, 6] = np.sin(yaw / 2)[:, None], np.cos(yaw / 2)[:, None]
        root[:, :, 7], root[:, :, 8] = vx * np.cos(yaw)[:, None], vx * np.sin(yaw)[:, None]
        root[:, :, 12] = wz
        if wz:
            root[:, :, 0] = (vx / wz * np.sin(yaw))[:, None]
            root[:, :, 1] = (vx / wz * (1 - np.cos(yaw)))[:, None]
        else:
            root[:, :, 0] = (vx * times)[:, None]
        initial = np.zeros((num_envs, 13))
        initial[:, 2], initial[:, 6], initial[:, 7], initial[:, 12] = 0.45, 1.0, vx, wz
        result = analyze(initial, data, times, command, [], [])
        if not result["passed"]:
            raise AssertionError((name, result["failures"]))
    bad = data.copy()
    bad[:, :, 10:13] = 0
    result = analyze(initial, bad, times, command, [], [])
    if result["passed"] or not any("gyro_integral_consistency" in name for name in result["failures"]):
        raise AssertionError("An inconsistent gyro was not detected")
    print("CPU analysis self-test passed (five ideal motions and inconsistent gyro).")


def main():
    args = get_parser().parse_args()
    if args.describe:
        print(json.dumps({"cases": CASES, "seeds": args.seeds, "limits": LIMITS,
                          "settle_high_steps": 8, "command_high_steps": args.steps, "sampling_hz": 200}, indent=2))
        return
    if args.self_test:
        self_test()
        return
    if args.steps < 8 or args.num_envs < 2:
        raise ValueError("--steps must be >=8 and --num-envs >=2")
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.one_seed is not None:
        raise SystemExit(run_seed(args))
    summary = {"passed": False, "limits": LIMITS, "seeds": {}, "cases": args.cases}
    for seed in args.seeds:
        print("START_SEED", seed, flush=True)
        command = [sys.executable, str(Path(__file__).resolve()), "--one-seed", str(seed),
                   "--cases", *args.cases, "--steps", str(args.steps), "--num-envs", str(args.num_envs),
                   "--device", args.device, "--cfg-file", args.cfg_file, "--output-dir", str(args.output_dir)]
        with (args.output_dir / f"seed{seed}.log").open("w") as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        path = args.output_dir / f"seed{seed}/summary.json"
        result = json.loads(path.read_text()) if path.exists() else {"passed": False, "error": "No child report"}
        result["exit_code"] = completed.returncode
        result["passed"] = bool(result["passed"] and completed.returncode == 0)
        summary["seeds"][str(seed)] = result
        print("FINISH_SEED", seed, "passed", result["passed"], flush=True)
        write_report(args.output_dir / "summary.json", summary)
    reports = list(summary["seeds"].values())
    reference = reports[0].get("source_sha256")
    summary["source_consistent_across_seeds"] = all(report.get("source_sha256") == reference for report in reports)
    summary["passed"] = all(report["passed"] for report in reports) and summary["source_consistent_across_seeds"]
    write_report(args.output_dir / "summary.json", summary)
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
