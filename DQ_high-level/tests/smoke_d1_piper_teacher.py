"""Bounded PhysX control checks for the D1/Piper teacher; no PPO training.

Each mode starts a fresh episode. Unexpected terminations fail instead of being
hidden by automatic resets. --help does not import Isaac Gym or allocate a GPU.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MODES = ('static', 'forward', 'turn', 'ee', 'gripper', 'reset')


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('all',) + MODES, default='all')
    parser.add_argument('--steps', type=int, default=30, help='High-level steps per mode (at least 8).')
    parser.add_argument('--num-envs', type=int, default=4)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=43)
    parser.add_argument('--cfg-file', default=str(ROOT / 'data/cfg/DQ_teacher_d1_piper.yaml'))
    parser.add_argument('--low-policy-path', default=None)
    parser.add_argument('--max-ee-error', type=float, default=.20, help='Cartesian EE error limit, metres.')
    parser.add_argument('--max-roll-pitch', type=float, default=.65, help='Absolute roll/pitch limit, radians.')
    parser.add_argument('--min-base-height', type=float, default=.25)
    parser.add_argument('--max-base-height', type=float, default=.65)
    parser.add_argument('--output', default='/tmp/d1_piper_smoke.json')
    return parser


def clean_json(value):
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def run_modes(smoke, modes):
    """Keep independent mode evidence even when an earlier controller check fails."""
    results = {}
    for mode in modes:
        try:
            results[mode] = smoke.run(mode)
        except Exception as exc:
            result = dict(smoke.report or {})
            result.update(passed=False, error=f'{type(exc).__name__}: {exc}')
            results[mode] = result
    return results


class ControlSmoke:
    def __init__(self, env, options):
        import torch
        from isaacgym.torch_utils import quat_rotate_inverse, euler_from_quat
        self.torch, self.to_local, self.to_rpy = torch, quat_rotate_inverse, euler_from_quat
        self.env, self.raw, self.options = env, env._env, options
        self.report = None

    def require(self, condition, message):
        if not bool(condition):
            raise AssertionError(message)

    def zeros(self):
        actions = self.torch.zeros((self.raw.num_envs, 9), device=self.raw.device)
        actions[:, 6] = -1.  # Keep the initially closed gripper closed.
        return actions

    def ee_local(self):
        return self.to_local(self.raw._robot_root_states[:, 3:7], self.raw.ee_pos - self.raw.arm_base)

    def step(self, actions, label, index):
        torch, raw = self.torch, self.raw
        obs, reward, done, truncated, _ = self.env.step(actions)
        root = raw._robot_root_states
        rpy = torch.stack(self.to_rpy(root[:, 3:7]), -1)
        vx = self.to_local(root[:, 3:7], root[:, 7:10])[:, 0]
        ee_error = (raw.curr_ee_goal_cart - self.ee_local()).norm(dim=-1)
        sample = dict(stage=label, step=index, base_height=root[:, 2].tolist(), base_rpy=rpy.tolist(),
                      base_vx=vx.tolist(), base_wz=root[:, 12].tolist(), command=raw.commands.tolist(),
                      ee_error=ee_error.tolist(), done=done.flatten().tolist())
        self.report['steps_executed'] += 1
        self.report['maximum_ee_error'] = max(self.report['maximum_ee_error'], float(ee_error.max()))
        self.report['maximum_roll_pitch'] = max(self.report['maximum_roll_pitch'], float(rpy[:, :2].abs().max()))
        self.report['minimum_base_height'] = min(self.report['minimum_base_height'], float(root[:, 2].min()))
        coupling_error = raw._dof_pos[:, raw.finger_ids].sum(-1).abs()
        self.report['maximum_gripper_coupling_error'] = max(
            self.report['maximum_gripper_coupling_error'], float(coupling_error.max()))
        self.require((coupling_error < .0002).all(),
                     f'{label}:{index}: finger coupling error exceeds 0.2 mm: {coupling_error.tolist()}')
        if index % 10 == 0 or bool(done.any()) or index == self.options.steps - 1:
            self.report['snapshots'].append(sample)
        for name, tensor in (('observations', obs), ('reward', reward), ('robot state', root),
                             ('joint state', raw._dof_pos), ('joint velocity', raw._dof_vel),
                             ('low-level actions', raw.last_low_actions)):
            self.require(torch.isfinite(tensor).all(), f'{label}:{index}: nonfinite {name}')
        self.require(not (done | truncated).any(), f'{label}:{index}: unexpected termination: {sample}')
        self.require((root[:, 2] >= self.options.min_base_height).all()
                     and (root[:, 2] <= self.options.max_base_height).all(), f'{label}:{index}: unstable base height')
        self.require((rpy[:, :2].abs() <= self.options.max_roll_pitch).all(), f'{label}:{index}: excessive roll/pitch')
        self.require((ee_error <= self.options.max_ee_error).all(),
                     f'{label}:{index}: EE error exceeds {self.options.max_ee_error} m: {ee_error.tolist()}')
        return obs, vx.clone(), root[:, 12].clone()

    def run(self, mode):
        torch, raw = self.torch, self.raw
        self.report = dict(passed=False, steps_executed=0, snapshots=[], maximum_ee_error=0.,
                           maximum_roll_pitch=0., minimum_base_height=self.options.max_base_height,
                           maximum_gripper_coupling_error=0.)
        raw.reset_buf.fill_(1)
        obs, _ = self.env.reset()
        self.require(obs.shape == (raw.num_envs, self.env.observation_space.shape[0]), 'Unexpected observation shape')
        self.require(raw.num_dofs == 24 and raw.last_low_actions.shape == (raw.num_envs, 16), 'Unexpected robot dimensions')
        self.require('gripper' not in raw.dof_names and len(raw.finger_ids) == 2,
                     'Virtual gripper must not be an independent physical DOF')
        tendon_counts = [raw.gym.get_actor_tendon_count(env, actor)
                         for env, actor in zip(raw.envs, raw.robot_handles)]
        self.require(all(count == 1 for count in tendon_counts),
                     f'Every actor requires one native finger constraint: {tendon_counts}')
        self.report['actor_tendon_counts'] = tendon_counts
        for i in range(min(8, self.options.steps)):
            self.step(self.zeros(), 'settle', i)
        if mode == 'reset':
            return self.check_partial_reset()
        start_root = raw._robot_root_states.clone()
        start_ee, start_goal = self.ee_local().clone(), raw.curr_ee_goal_cart.clone()
        actions = self.zeros()
        if mode == 'forward':
            actions[:, 7] = .2 / raw.cfg['env'].get('baseCommandVelocityLimit',
                                                   .45 if raw.commands_curriculum else .4)
        elif mode == 'turn':
            actions[:, 8] = .4 / .6
        vx_samples, wz_samples = [], []
        open_position = None
        for i in range(self.options.steps):
            if mode == 'ee':
                actions[:, 0] = .01 / raw.cfg['env']['eeDeltaPositionLimit'] if i == 0 else 0.
            if mode == 'gripper':
                actions[:, 6] = 1. if i < self.options.steps // 2 else -1.
            _, vx, wz = self.step(actions, mode, i)
            vx_samples.append(vx)
            wz_samples.append(wz)
            if mode == 'gripper':
                opened = raw.gripper_dof_pos.new_tensor(raw.robot_spec.gripper_open)
                expected = opened if actions[0, 6] > 0 else torch.zeros_like(opened)
                self.require(torch.allclose(raw.gripper_dof_pos, expected.expand_as(raw.gripper_dof_pos), atol=1e-6),
                             'Gripper targets violate the single-aperture two-finger contract')
                if i == self.options.steps // 2 - 1:
                    open_position = raw._dof_pos[:, raw.finger_ids].clone()
        elapsed = self.options.steps * raw.control_freq_low * raw.dt
        tail_vx = torch.stack(vx_samples)[self.options.steps // 2:].mean(0)
        tail_wz = torch.stack(wz_samples)[self.options.steps // 2:].mean(0)
        mean_vx, mean_wz = float(tail_vx.mean()), float(tail_wz.mean())
        displacement = self.to_local(start_root[:, 3:7], raw._robot_root_states[:, :3] - start_root[:, :3])
        self.report.update(duration_seconds=elapsed, mean_body_vx=mean_vx, mean_world_wz=mean_wz,
                           tail_window_seconds=[elapsed / 2., elapsed],
                           tail_body_vx_per_env=tail_vx.tolist(), tail_world_wz_per_env=tail_wz.tolist(),
                           local_displacement=displacement.tolist())
        if mode == 'turn':
            start_yaw = self.to_rpy(start_root[:, 3:7])[2]
            end_yaw = self.to_rpy(raw._robot_root_states[:, 3:7])[2]
            yaw_change = torch.atan2(torch.sin(end_yaw - start_yaw), torch.cos(end_yaw - start_yaw))
            self.report.update(yaw_change_rad=yaw_change.tolist(), mean_yaw_change_rad=float(yaw_change.mean()))
        if mode == 'static':
            self.require((displacement[:, :2].norm(dim=-1) < .35).all(), 'Excessive drift at zero velocity command')
        elif mode == 'forward':
            self.require(mean_vx > .03, f'No positive forward velocity response: {mean_vx}')
            self.require(float(displacement[:, 0].mean()) > .02 * elapsed, 'No positive forward displacement')
        elif mode == 'turn':
            self.require(((tail_wz - .4).abs() < .12).all(),
                         f'Tail yaw-rate must track 0.4 +/- 0.12 rad/s in every environment: {tail_wz.tolist()}')
            self.require((tail_vx.abs() < .07).all(),
                         f'In-place turn has excessive forward drift: {tail_vx.tolist()} m/s')
            self.require((yaw_change > .25 * elapsed).all(), 'Measured heading change does not track positive yaw command')
        elif mode == 'ee':
            goal_delta, actual_delta = raw.curr_ee_goal_cart - start_goal, self.ee_local() - start_ee
            self.report.update(ee_goal_delta=goal_delta.tolist(), ee_actual_delta=actual_delta.tolist())
            self.require(torch.allclose(goal_delta[:, 0], torch.full_like(goal_delta[:, 0], .01), atol=1e-5),
                         'EE goal increment was dropped or applied repeatedly')
            self.require(float(actual_delta[:, 0].mean()) > .002, 'Small EE command has no measured response')
        elif mode == 'gripper':
            opened = open_position.new_tensor(raw.robot_spec.gripper_open)
            closed_position = raw._dof_pos[:, raw.finger_ids]
            open_error, close_error = (open_position - opened).abs(), closed_position.abs()
            self.report.update(open_position=open_position.tolist(), closed_position=closed_position.tolist(),
                               maximum_open_error=float(open_error.max()), maximum_close_error=float(close_error.max()))
            self.require((open_error < .0015).all(), 'Gripper open pose error exceeds 1.5 mm')
            self.require((close_error < .0015).all(), 'Gripper closed pose error exceeds 1.5 mm')
        self.report['passed'] = True
        return self.report

    def check_partial_reset(self):
        torch, raw = self.torch, self.raw
        actions = self.zeros()
        actions[1::2, 8] = .4 / .6
        for i in range(8):
            self.step(actions, 'history_warmup', i)
        ids = torch.arange(0, raw.num_envs, 2, device=raw.device)
        keep = torch.arange(1, raw.num_envs, 2, device=raw.device)
        low_before = raw.d1_history.buffer.clone()
        actor_before = self.env._actor_history.buffer.clone()
        quaternion_before = (raw.curr_ee_goal_orn_quat.clone()
                             if hasattr(raw, 'curr_ee_goal_orn_quat') else None)
        raw.reset_buf.zero_()
        raw.reset_buf[ids] = 1
        obs, _ = self.env.reset()
        self.require(torch.equal(raw.d1_history.buffer[keep], low_before[keep]), 'Reset changed surviving low histories')
        self.require(raw.d1_history._fresh[ids].all() and not raw.d1_history._fresh[keep].any(),
                     'Wrong low-history rows marked fresh')
        self.require((raw.last_low_actions[ids] == 0).all(), 'Reset rows retain old low actions')
        actor_after = self.env._actor_history.buffer
        self.require(torch.equal(actor_after[keep], actor_before[keep]), 'Reset changed surviving teacher histories')
        self.require(torch.equal(actor_after[ids], actor_after[ids, -1:].expand_as(actor_after[ids])),
                     'Reset teacher history not filled with the first observation')
        if quaternion_before is not None:
            from isaacgym.torch_utils import quat_from_euler_xyz
            self.require(torch.equal(raw.curr_ee_goal_orn_quat[keep], quaternion_before[keep]),
                         'Partial reset changed surviving quaternion goals')
            rpy = raw.curr_ee_goal_orn_rpy.new_tensor(raw.robot_spec.initial_ee_rpy).expand(len(ids), -1)
            expected = quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2])
            self.require(torch.allclose(raw.curr_ee_goal_orn_quat[ids], expected),
                         'Reset quaternion goals do not match the initial arm pose')
        raw._compute_low_level_observations()
        low_after = raw.d1_history.buffer
        self.require(torch.equal(low_after[ids], low_after[ids, -1:].expand_as(low_after[ids])),
                     'Reset low history retains previous episode frames')
        self.require(torch.equal(low_after[keep, :-1], low_before[keep, 1:]), 'Surviving low history shifted incorrectly')
        self.require(torch.isfinite(obs).all(), 'Nonfinite partial-reset observations')
        self.step(self.zeros(), 'after_partial_reset', 0)
        self.report.update(passed=True, reset_ids=ids.tolist(), surviving_ids=keep.tolist(),
                           low_history_shape=list(low_after.shape), teacher_history_shape=list(actor_after.shape))
        return self.report


def main():
    args = get_parser().parse_args()
    if args.steps < 8 or args.num_envs < 2:
        raise ValueError('--steps must be at least 8 and --num-envs at least 2')
    if not (0 < args.min_base_height < args.max_base_height and args.max_ee_error > 0 and args.max_roll_pitch > 0):
        raise ValueError('Stability limits must be positive and base-height bounds ordered')
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', '')
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    report = dict(passed=False, mode=args.mode, seed=args.seed, num_envs=args.num_envs,
                  steps_per_mode=args.steps, results={})
    raw, smoke, active_mode = None, None, None
    try:
        from isaacgym import gymapi  # Must precede torch, including indirect imports.
        import torch
        from train_multistate_DQ_teacher import get_trainer
        argv = ['--cfg_file', args.cfg_file, '--robot_profile', 'd1_piper_l', '--task', 'B1Z1PickMulti',
                '--object_name', 'sugar_box', '--num_envs', str(args.num_envs), '--timesteps', '120000',
                '--seed', str(args.seed), '--rl_device', args.device, '--sim_device', args.device,
                '--motion_level', 'Level00', '--control_freq', '8', '--roboinfo', '--no_velocity_obs',
                '--headless', '--future_pose_obs', '--sgs_mode', 'disabled', '--no_tsil',
                '--experiment_dir', '/tmp/d1_teacher_tests', '--wandb_name', 'control_smoke']
        if args.low_policy_path:
            argv.extend(('--low_policy_path', args.low_policy_path))
        trainer = get_trainer(argv=argv)
        raw = trainer.env._env
        report.update(dofs=raw.dof_names, low_policy=raw.low_level_policy.onnx_path,
                      observation_width=trainer.env.observation_space.shape[0],
                      initial_joint_order=raw.robot_joint_order.tolist())
        smoke = ControlSmoke(trainer.env, args)
        with torch.no_grad():
            report['results'] = run_modes(smoke, MODES if args.mode == 'all' else (args.mode,))
        report['failed_modes'] = [mode for mode, result in report['results'].items() if not result.get('passed')]
        report['passed'] = not report['failed_modes']
        if report['failed_modes']:
            report['error'] = 'Failed smoke modes: ' + ', '.join(report['failed_modes'])
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        if active_mode is not None and smoke is not None and smoke.report is not None:
            report['results'][active_mode] = smoke.report
        raise
    finally:
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(clean_json(report), indent=2, allow_nan=False) + '\n')
        if raw is not None:
            if getattr(raw, 'viewer', None) is not None:
                raw.gym.destroy_viewer(raw.viewer)
            raw.gym.destroy_sim(raw.sim)
        print(json.dumps(dict(passed=report['passed'], mode=args.mode, output=str(output), error=report.get('error'))))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
