"""Headless Isaac Gym check of the fixed Piper-L conveyor, without PPO or W&B.

From the dqwbc environment run python DQ_high-level/tests/smoke_fixed_piper_conveyor.py.
By default the open hand stays clear of a sugar box until it leaves the belt.
Use --grasp for a separate scripted interception through the policy's action API.
"""
import argparse
import math
import os
from pathlib import Path
import sys


def check_grasp(env, start, speed):
    """Use known reset velocities to exercise the mechanics, without a trained actor."""
    import torch
    raw = env._env
    dt = raw.dt * raw.control_freq_low
    crossing = (-start[:, 1] / (speed * dt)).round().long()
    active = torch.ones_like(speed, dtype=torch.bool)
    success = torch.zeros_like(active)
    action = start.new_zeros(raw.num_envs, 7)
    angle = torch.zeros_like(speed)
    rotation_step = raw.cfg['env']['eeDeltaRotationLimit']
    for step in range(1, raw.max_episode_length + 1):
        phase = step - crossing
        # Aim ahead, descend as the box enters, then lift with the jaws closed.
        y = ((phase + .45) * dt * speed).clamp(-.06, .08)
        z = torch.full_like(speed, .15)
        z[phase >= -2] = .103
        z[phase >= -1] = .058
        z[phase >= 2] = .31
        target = torch.stack((start[:, 0], y, z), -1)
        action[:, :3] = ((target - raw.curr_ee_goal_cart) / raw.cfg['env']['eeDeltaPositionLimit']).clamp(-1, 1)
        # Start turning toward vertical only on acquisition, then undo on lift.
        desired = (phase < 4).float() * math.radians(30)
        action[:, 4] = ((desired - angle) / rotation_step).clamp(-1., 1.)
        action[:, 6] = torch.where(phase >= 0, -1., 1.)
        _, _, done, _, _ = env.step(action)
        angle += raw.delta_goal_orn[:, 1]
        success |= active & raw.pick_success_recorded
        active &= ~done.flatten().bool()
        if not active.any():
            break
    assert success.any(), "Scripted actions never completed the 20 cm lift and hold"
    print(f"Scripted sugar-box lifts held for {raw.hold_steps} steps: {int(success.sum())}/{raw.num_envs}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--grasp", action="store_true")
    options = parser.parse_args()
    if options.num_envs < 2:
        parser.error("--num-envs must be at least 2 for the partial reset")
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0, str(root))
    from isaacgym import gymapi  # Isaac Gym must precede torch.
    import torch
    from skrl.utils import set_seed
    from train_multistate_DQ_teacher import create_env, get_predict_point
    from utils.config import (apply_esra_config, apply_margin_config, configure_teacher_experiment,
                              get_params, load_cfg, validate_teacher_robot_config)

    set_seed(options.seed)
    args = get_params(["--task", "B1Z1PickMulti", "--headless", "--roboinfo",
                       "--sim_device", options.device, "--rl_device", options.device,
                       "--seed", str(options.seed)])
    args.eval = False
    cfg = configure_teacher_experiment(load_cfg("data/cfg/DQ_teacher_fixed_piper.yaml"), args)
    apply_margin_config(cfg, args)
    validate_teacher_robot_config(cfg, args)
    apply_esra_config(cfg, args)
    settings = cfg["env"]
    assert settings["robotProfile"] == "fixed_piper_l" and settings["D1_bench_task_level"] == "Conveyor"
    settings.update(numEnvs=options.num_envs, totalTimesteps=args.timesteps, wandb=False, useTanh=False)
    if options.grasp:
        # Exercise the full target speed range, including the fastest interceptions.
        settings["conveyor"]["speedRampFraction"] = 0.
    box = settings["asset"]["asset_multi"]["sugar_box"]
    settings["asset"]["asset_multi"] = {"sugar_box": box}
    inputs = get_predict_point(
        cube_predict_info_path="contact_grasp_info_mul", cube_root_states_info_path="30all_nomove_cube_root_states5.pt",
        num_env=options.num_envs, intervel=23, delta_height=.1, object_indices=[box["dict_idx"]])
    env = create_env(cfg, args, *inputs)
    raw = env._env
    try:
        raw.reset_buf.fill_(1)
        obs, _ = env.reset()
        assert obs.shape == (raw.num_envs, env.observation_space.shape[0]) and torch.isfinite(obs).all()
        assert raw.num_dofs == 8 and env.action_space.shape == (7,) and raw.low_level_policy is None
        assert raw.num_critic_state_obs == 7 and raw.esra_frame_layout()['frame_width'] == 263
        assert raw.perception.wrist_only and not raw.perception.measured.any()
        assert not raw.object_pose_predictor.count.any()
        belt_shapes = raw.gym.get_actor_rigid_shape_properties(raw.envs[0], raw.table_handle)
        assert belt_shapes[0].friction == settings["conveyor"]["friction"] == .5
        assert raw.margin_learner is not None and raw.num_esra_obs > 0 and raw.margin_settings["reward"]
        assert tuple(raw.object_pose_predictor.horizons) == (.3, .6, .9)
        base = raw._robot_root_states.clone()
        torch.testing.assert_close(base[:, :3], base.new_tensor(settings["robotStartPose"]).expand_as(base[:, :3]))
        speed = raw.table_commands[:, 1].clone()
        assert settings["conveyor"]["speedRange"] == [.15, .5]
        initial_max = .50 if options.grasp else .25
        assert ((speed >= .15) & (speed <= initial_max)).all() and speed.min() < speed.max()
        start = raw._cube_root_states[:, :3].clone()
        assert (start[:, 1] < base[:, 1]).all()
        future, _ = raw._margin_privileged_future(torch.arange(raw.num_envs, device=raw.device))
        expected = start[:, None, :].expand_as(future).clone()
        expected[:, :, 1] += speed[:, None] * raw.margin_horizons
        torch.testing.assert_close(future, expected, atol=1e-5, rtol=0)
        if options.grasp:
            return check_grasp(env, start, speed)

        actions = base.new_zeros(raw.num_envs, 7)
        predictor, tracker = raw.object_pose_predictor, raw.perception
        start_ee = raw.ee_pos.clone()
        seen = tracker.measured.clone()
        lost = seen.clone()
        reset_checked = False
        max_drift = 0.
        start_time = raw.gym.get_sim_time(raw.sim)
        for step in range(1, raw.max_episode_length + 1):
            # Try to move and close the gripper on every frame with no pose.
            # On visible frames the actor instead commands a stationary open hand.
            missing = ~tracker.measured
            actions.zero_()
            actions[:, 6] = 1.
            actions[missing] = -1.
            frame = raw.obs_buf[:, -raw.esra_frame_layout()['frame_width']:]
            assert torch.equal(frame[:, raw.perception_obs_index], missing.float())
            for block in (frame[:, :6], frame[:, raw.esra_obs_index:raw.critic_time_obs_index],
                          frame[:, -206:-7]):  # forecasts, validity, grasp candidates
                assert not block[missing].any()
            assert not predictor.count[missing].any()
            obs, reward, done, truncated, _ = env.step(actions)
            assert not raw.actions[missing].any() and not raw.action_history_buf[missing, -1].any()
            assert not tracker.visible_front.any()
            assert torch.equal(tracker.measured, tracker.visible_wrist)
            seen |= tracker.measured
            lost |= seen & ~tracker.measured
            if missing.any():
                drift = (raw.ee_pos[missing] - start_ee[missing]).norm(dim=-1).max()
                max_drift = max(max_drift, float(drift))
                assert max_drift < .004 and (raw.gripper_dof_pos[missing, 0] > .049).all()
            assert not raw.episode_sums["lifting"].any() and not raw.episode_sums["pick_hold_progress"].any()
            for value in (obs, reward, raw._dof_pos, raw._cube_root_states, raw.margin_priv_intercept):
                assert torch.isfinite(value).all(), f"Nonfinite output at step {step}"
            torch.testing.assert_close(raw._robot_root_states, base, atol=1e-5, rtol=0)
            torch.testing.assert_close(raw.table_commands[:, 1], speed)
            if done.any() or truncated.any():
                ids = done.flatten().bool()
                assert step > 5 and ids.any() and not raw.timeout_buf[ids].any()
                assert not raw.pick_success_recorded[ids].any()
                assert (raw._cube_root_states[ids, 1] > base[ids, 1]).all(), "Early termination upstream"
                assert reset_checked and seen.all() and lost.any()
                print(f"Conveyor OK: {raw.num_envs} envs, {speed.min():.3f}–{speed.max():.3f} m/s, "
                      f"first exit at step {step}, max stationary TCP drift {1000 * max_drift:.2f} mm")
                break
            if step == 5:
                elapsed = raw.gym.get_sim_time(raw.sim) - start_time
                displacement = raw._cube_root_states[:, :2] - start[:, :2]
                expected_xy = torch.stack((torch.zeros_like(speed), speed * elapsed), -1)
                torch.testing.assert_close(displacement, expected_xy, atol=.015, rtol=0)
            if not reset_checked and predictor.valid.all():
                surviving_history = predictor.poses[1:].clone()
                raw.reset_buf[0] = 1
                obs, _ = env.reset()
                assert torch.isfinite(obs).all() and predictor.count[0] == 0
                assert not tracker.measured[0] and tracker.measured[1:].all()
                reset_checked = True
                seen[0] = False
                start_ee[0] = raw.ee_pos[0]
                torch.testing.assert_close(predictor.poses[1:], surviving_history)
                torch.testing.assert_close(raw.table_commands[1:, 1], speed[1:])
                speed[0] = raw.table_commands[0, 1]
                assert .15 <= speed[0] <= .5 and raw.progress_buf[0] == 0
        else:
            raise AssertionError("No belt exit before the episode limit")
    finally:
        raw.gym.destroy_sim(raw.sim)


if __name__ == "__main__":
    main()
