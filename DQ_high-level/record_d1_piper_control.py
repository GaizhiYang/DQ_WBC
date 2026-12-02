#!/usr/bin/env python3
"""Record the D1/Piper turn tracking check with synchronized telemetry.

The default sequence is identical to the control smoke: static and forward
(8 settle + 30 command steps each), then the recorded turn (8 + 30 steps).
Only offscreen cameras and logging are added. No PPO optimization is run.
"""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from tests.smoke_d1_piper_teacher import ControlSmoke, clean_json


@lru_cache(maxsize=8)
def font(size, mono=False):
    from PIL import ImageFont
    name = 'DejaVuSansMono.ttf' if mono else 'DejaVuSans.ttf'
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/' + name, size)


def quaternion_yaw(quaternion):
    x, y, z, w = quaternion
    return math.atan2(2. * (w * z + x * y), 1. - 2. * (y * y + z * z))


def compose_frame(images, sample, total_seconds, settle_seconds, turn_seconds, heading_change):
    """Compose two unmodified simulator views and a telemetry/time overlay."""
    import numpy as np
    from PIL import Image, ImageDraw
    canvas = Image.new('RGB', (1280, 720), (16, 23, 34))
    canvas.paste(Image.fromarray(images[0]), (0, 84))
    canvas.paste(Image.fromarray(images[1]), (640, 84))
    draw = ImageDraw.Draw(canvas)
    light, muted, cyan, gold = (236, 242, 249), (166, 182, 202), (70, 211, 233), (255, 198, 82)
    stage = sample['stage'].upper()
    turn_time = sample['turn_seconds']
    tail = sample['stage'] == 'turn' and turn_time >= turn_seconds / 2. - 1e-6
    draw.text((24, 12), 'D1 + Piper | turn tracking | env 0 of 4', font=font(25), fill=light)
    draw.text((24, 48), f'{stage:6s}  video {sample["time_seconds"]:4.2f}/{total_seconds:4.2f}s'
              f'   turn {turn_time:4.2f}/{turn_seconds:4.2f}s   1x speed / 25 fps',
              font=font(19, True), fill=gold if sample['stage'] == 'turn' else cyan)
    for x, label in ((12, 'OBLIQUE / fixed camera'), (652, 'TOP / fixed camera')):
        draw.rectangle((x - 4, 92, x + 275, 120), fill=(16, 23, 34))
        draw.text((x, 96), label, font=font(16), fill=light)
    draw.rectangle((0, 564, 1280, 720), fill=(16, 23, 34))
    draw.text((24, 576), f'COMMAND   vx {sample["command_vx"]:+.3f} m/s   wz {sample["command_wz"]:+.3f} rad/s',
              font=font(23, True), fill=gold)
    draw.text((24, 612), f'ACTUAL    vx {sample["body_vx"]:+.3f} m/s   wz {sample["world_wz"]:+.3f} rad/s',
              font=font(23, True), fill=cyan)
    draw.text((24, 648), f'Heading change {math.degrees(heading_change):+.2f} deg', font=font(20, True), fill=light)
    draw.text((665, 648), f'Tail {turn_seconds/2.:.2f}s: turn t={turn_seconds/2.:.2f}..{turn_seconds:.2f}s'
              + ('  ACTIVE' if tail else ''), font=font(18), fill=gold if tail else muted)
    x0, x1, y = 24, 1256, 696
    tail_x = x0 + (x1 - x0) * (settle_seconds + turn_seconds / 2.) / total_seconds
    settle_x = x0 + (x1 - x0) * settle_seconds / total_seconds
    draw.rectangle((x0, y, x1, y + 10), fill=(46, 60, 78))
    draw.rectangle((tail_x, y, x1, y + 10), fill=(90, 72, 38))
    progress_x = x0 + (x1 - x0) * min(1., sample['time_seconds'] / total_seconds)
    draw.rectangle((x0, y, progress_x, y + 10), fill=cyan if sample['stage'] != 'turn' else gold)
    draw.line((settle_x, y - 4, settle_x, y + 14), fill=light, width=2)
    draw.line((tail_x, y - 4, tail_x, y + 14), fill=gold, width=2)
    return np.asarray(canvas)


def summarize(low_rows, high_rows, turn_start, turn_end, turn_duration):
    """Separate the original 6.25 Hz endpoint mean from the 50 Hz mean."""
    import numpy as np
    report = {'high_level_sample_hz': 6.25, 'low_level_sample_hz': 50.,
              'tail_start_turn_seconds': turn_duration / 2., 'environments': []}
    for env_id, start in enumerate(turn_start or []):
        low = [row for row in low_rows if row['env_id'] == env_id and row['stage'] == 'turn']
        high = [row for row in high_rows if row['env_id'] == env_id and row['stage'] == 'turn']
        tail_low = [row for row in low if row['turn_seconds'] > turn_duration / 2. + 1e-5]
        # Preserve exactly ControlSmoke's last half of high-level endpoints.
        tail_high = high[len(high) // 2:]
        item = dict(env_id=env_id, low_samples=len(low), high_samples=len(high),
                    low_tail_samples=len(tail_low), high_tail_samples=len(tail_high))
        for key, rows, field in (('mean_wz_high_level_tail', tail_high, 'world_wz'),
                                 ('mean_wz_low_level_tail', tail_low, 'world_wz'),
                                 ('mean_vx_low_level_tail', tail_low, 'body_vx')):
            item[key] = float(np.mean([row[field] for row in rows])) if rows else None
        if low:
            end = low[-1]
            duration = end['turn_seconds']
            yaw = np.unwrap([quaternion_yaw(start[3:7])] + [quaternion_yaw(row['quaternion_xyzw']) for row in low])
            displacement = np.array(end['position_world_m']) - np.array(start[:3])
            heading = quaternion_yaw(start[3:7])
            local = [math.cos(heading) * displacement[0] + math.sin(heading) * displacement[1],
                     -math.sin(heading) * displacement[0] + math.cos(heading) * displacement[1]]
            item.update(actual_turn_duration_seconds=duration, heading_change_rad=float(yaw[-1] - yaw[0]),
                        heading_change_over_duration=float((yaw[-1] - yaw[0]) / duration) if duration > 0 else None,
                        displacement_world_m=displacement.tolist(), displacement_start_heading_xy_m=local,
                        planar_displacement_m=float(np.linalg.norm(displacement[:2])))
        report['environments'].append(item)
    for key in ('mean_wz_high_level_tail', 'mean_wz_low_level_tail', 'mean_vx_low_level_tail',
                'heading_change_over_duration'):
        values = [item[key] for item in report['environments'] if item.get(key) is not None]
        report[key + '_all_envs'] = float(np.mean(values)) if values else None
    report['recorded_low_level_rows'] = len(low_rows)
    report['recorded_high_level_rows'] = len(high_rows)
    return report


class ControlRecorder:
    def __init__(self, raw, output, options):
        from isaacgym import gymapi
        import imageio.v2 as imageio
        import numpy as np
        self.raw, self.output, self.options = raw, output, options
        self.api, self.imageio, self.np = gymapi, imageio, np
        self.low_rows, self.high_rows, self.cameras = [], [], []
        self.start_time, self.turn_time, self.turn_start = None, None, None
        self.stage, self.high_step, self.frames = 'settle', 0, 0
        self.camera_views = None
        self.low_dt = float(raw.dt)
        self.settle_seconds = min(8, options.steps) * raw.control_freq_low * self.low_dt
        self.turn_seconds = options.steps * raw.control_freq_low * self.low_dt
        self.total_seconds = self.settle_seconds + self.turn_seconds
        self.writer = imageio.get_writer(str(output / 'd1_piper_turn.mp4'), fps=25, codec='libx264',
                                        quality=8, macro_block_size=1, pixelformat='yuv420p')
        try:
            for _ in range(2):
                props = gymapi.CameraProperties()
                props.width, props.height, props.horizontal_fov = 640, 480, 58.
                camera = raw.gym.create_camera_sensor(raw.envs[0], props)
                if camera < 0:
                    raise RuntimeError('Unable to create the offscreen recording camera')
                self.cameras.append(camera)
        except Exception:
            self.close()
            raise

    def before_step(self, label, index):
        self.stage, self.high_step = label, index
        if self.start_time is None:
            self.start_time = float(self.raw.gym.get_sim_time(self.raw.sim))
        if label == 'turn' and index == 0:
            self.turn_time = float(self.raw.gym.get_sim_time(self.raw.sim))
            self.turn_start = self.raw._robot_root_states.detach().cpu().tolist()

    def sample(self):
        raw, np = self.raw, self.np
        now = float(raw.gym.get_sim_time(raw.sim))
        elapsed = now - self.start_time
        turn_elapsed = 0. if self.turn_time is None else now - self.turn_time
        root = raw._robot_root_states.detach().cpu().numpy().copy()
        command = raw.commands.detach().cpu().numpy().copy()
        wheel = [3, 7, 11, 15]  # Policy order: FL, FR, RL, RR.
        raw_action = raw.last_low_actions[:, wheel].detach().cpu().numpy().copy()
        velocity = raw._dof_vel[:, raw.locomotion_ids][:, wheel].detach().cpu().numpy().copy()
        torque = raw.torques[:, raw.locomotion_ids][:, wheel].detach().cpu().numpy().copy()
        body_vx = raw._robot_root_states.new_zeros(raw.num_envs)
        from isaacgym.torch_utils import quat_rotate_inverse
        body_vx = quat_rotate_inverse(raw._robot_root_states[:, 3:7], raw._robot_root_states[:, 7:10])[:, 0]
        body_vx = body_vx.detach().cpu().numpy()
        rows = []
        for env_id in range(raw.num_envs):
            row = dict(time_seconds=elapsed, turn_seconds=turn_elapsed, sim_time_seconds=now,
                       stage=self.stage, high_level_step=self.high_step, env_id=env_id,
                       position_world_m=root[env_id, :3].tolist(), quaternion_xyzw=root[env_id, 3:7].tolist(),
                       linear_velocity_world_m_s=root[env_id, 7:10].tolist(),
                       angular_velocity_world_rad_s=root[env_id, 10:13].tolist(),
                       command_vx=float(command[env_id, 0]), command_vy=0., command_wz=float(command[env_id, 2]),
                       body_vx=float(body_vx[env_id]), world_wz=float(root[env_id, 12]),
                       wheel_raw_actions=raw_action[env_id].tolist(), wheel_velocity_rad_s=velocity[env_id].tolist(),
                       wheel_torque_nm=torque[env_id].tolist())
            rows.append(row)
        self.low_rows.extend(rows)
        # Endpoints at .04, .08, ...: 152 frames represent exactly 6.08 s at 25 fps.
        if elapsed + 1e-5 >= (self.frames + 1) / 25.:
            if self.camera_views is None:
                origin = raw.gym.get_env_origin(raw.envs[0])
                self.env_origin = np.array([origin.x, origin.y, origin.z])
                target = root[0, :3].copy() + np.array([.25, 0., -.02])
                eyes = (target + np.array([1.9, -2.7, 1.8]), target + np.array([0., -.15, 3.5]))
                self.camera_views = dict(env_origin_world=self.env_origin.tolist(), target_world=target.tolist(),
                                         eye_world=[eye.tolist() for eye in eyes])
                # Camera locations are environment-local; root-state tensors are world coordinates.
                for camera, eye in zip(self.cameras, eyes):
                    raw.gym.set_camera_location(camera, raw.envs[0], self.api.Vec3(*(eye - self.env_origin)),
                                                self.api.Vec3(*(target - self.env_origin)))
            raw.gym.fetch_results(raw.sim, True)
            raw.gym.step_graphics(raw.sim)
            raw.gym.render_all_camera_sensors(raw.sim)
            images = []
            for camera in self.cameras:
                rgba = raw.gym.get_camera_image(raw.sim, raw.envs[0], camera, self.api.IMAGE_COLOR)
                images.append(np.asarray(rgba).reshape(480, 640, 4)[..., :3].copy())
            initial_yaw = quaternion_yaw(self.turn_start[0][3:7]) if self.turn_start else quaternion_yaw(root[0, 3:7])
            current_yaw = quaternion_yaw(root[0, 3:7])
            heading = math.atan2(math.sin(current_yaw - initial_yaw), math.cos(current_yaw - initial_yaw))
            frame = compose_frame(images, rows[0], self.total_seconds, self.settle_seconds, self.turn_seconds, heading)
            self.writer.append_data(frame)
            if self.frames == 0:
                self.imageio.imwrite(self.output / 'first_frame.png', frame)
            self.imageio.imwrite(self.output / 'preview.png', frame)
            self.frames += 1

    def sample_high(self):
        raw = self.raw
        from isaacgym.torch_utils import quat_rotate_inverse
        vx = quat_rotate_inverse(raw._robot_root_states[:, 3:7], raw._robot_root_states[:, 7:10])[:, 0]
        now = float(raw.gym.get_sim_time(raw.sim))
        for env_id in range(raw.num_envs):
            self.high_rows.append(dict(stage=self.stage, high_level_step=self.high_step, env_id=env_id,
                time_seconds=now - self.start_time, turn_seconds=0. if self.turn_time is None else now - self.turn_time,
                world_wz=float(raw._robot_root_states[env_id, 12]), body_vx=float(vx[env_id])))

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        for camera in self.cameras:
            self.raw.gym.destroy_camera_sensor(self.raw.sim, self.raw.envs[0], camera)
        self.cameras = []


class RecordedSmoke(ControlSmoke):
    def __init__(self, env, options, recorder):
        super().__init__(env, options)
        self.recorder = recorder

    def step(self, actions, label, index):
        self.recorder.before_step(label, index)
        try:
            return super().step(actions, label, index)
        finally:
            self.recorder.sample_high()


def write_csv(path, rows):
    flattened = []
    vector_names = dict(position_world_m=('root_x', 'root_y', 'root_z'),
        quaternion_xyzw=('root_qx', 'root_qy', 'root_qz', 'root_qw'),
        linear_velocity_world_m_s=('root_vx', 'root_vy', 'root_vz'),
        angular_velocity_world_rad_s=('root_wx', 'root_wy', 'root_wz'),
        wheel_raw_actions=tuple(f'wheel_{leg}_raw_action' for leg in ('FL', 'FR', 'RL', 'RR')),
        wheel_velocity_rad_s=tuple(f'wheel_{leg}_velocity_rad_s' for leg in ('FL', 'FR', 'RL', 'RR')),
        wheel_torque_nm=tuple(f'wheel_{leg}_torque_nm' for leg in ('FL', 'FR', 'RL', 'RR')))
    for row in rows:
        flat = {}
        for key, value in row.items():
            if key in vector_names:
                flat.update(zip(vector_names[key], value))
            else:
                flat[key] = value
        flattened.append(flat)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flattened[0]) if flattened else ['time_seconds', 'env_id'])
        writer.writeheader()
        writer.writerows(flattened)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/d1_piper_turn_20261201'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--graphics-device-id', type=int, default=0)
    parser.add_argument('--seed', type=int, default=43)
    parser.add_argument('--steps', type=int, default=30)
    parser.add_argument('--num-envs', type=int, default=4)
    parser.add_argument('--cfg-file', default=str(ROOT / 'data/cfg/DQ_teacher_d1_piper.yaml'))
    parser.add_argument('--low-policy-path', default=None)
    parser.add_argument('--skip-preroll', action='store_true', help='Record isolated turn; changes the default smoke RNG sequence.')
    options = parser.parse_args()
    if options.steps < 8 or options.num_envs < 2:
        parser.error('--steps must be >=8 and --num-envs >=2')
    output = options.output_dir.expanduser()
    output = (ROOT / output if not output.is_absolute() else output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.chdir(ROOT)
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', '')
    options.max_ee_error, options.max_roll_pitch = .20, .65
    options.min_base_height, options.max_base_height = .25, .65
    summary = dict(passed=False, seed=options.seed, num_envs=options.num_envs, steps=options.steps,
                   fps=25, video_size=[1280, 720], playback_speed=1.,
                   sequence=['turn'] if options.skip_preroll else ['static', 'forward', 'turn'], results={})
    raw, recorder, active_mode = None, None, None
    try:
        from isaacgym import gymapi  # Import before torch, including indirect imports.
        import torch
        import yaml
        from train_multistate_DQ_teacher import get_trainer
        argv = ['--cfg_file', options.cfg_file, '--robot_profile', 'd1_piper_l', '--task', 'B1Z1PickMulti',
            '--object_name', 'sugar_box', '--num_envs', str(options.num_envs), '--timesteps', '120000',
            '--seed', str(options.seed), '--rl_device', options.device, '--sim_device', options.device,
            '--motion_level', 'Level00', '--control_freq', '8', '--roboinfo', '--no_velocity_obs',
            '--headless', '--future_pose_obs', '--sgs_mode', 'disabled', '--no_tsil',
            '--experiment_dir', '/tmp/d1_teacher_tests', '--wandb_name', 'control_smoke',
            '--graphics_device_id', str(options.graphics_device_id)]
        if options.low_policy_path:
            argv.extend(('--low_policy_path', options.low_policy_path))
        trainer = get_trainer(argv=argv, enable_camera_sensors=True)
        raw = trainer.env._env
        if raw.enable_camera or raw.camera_test or raw.rand_control or raw.control_freq_low != 8:
            raise AssertionError('Recording must preserve pose-only observations and the fixed 8-step control period')
        policy = Path(raw.low_level_policy.onnx_path)
        summary.update(policy_path=str(policy), policy_sha256=hashlib.sha256(policy.read_bytes()).hexdigest(),
                       policy_stochastic_latent=raw.low_level_policy.stochastic_latent,
                       teacher_argv=argv, graphics_device_id=options.graphics_device_id,
                       low_level_period_seconds=raw.dt, high_level_period_seconds=raw.control_freq_low * raw.dt,
                       physics_period_seconds=raw.sim_params.dt,
                       source_smoke_sha256=hashlib.sha256((ROOT / 'tests/smoke_d1_piper_teacher.py').read_bytes()).hexdigest())
        (output / 'environment.yaml').write_text(yaml.safe_dump(trainer.teacher_config, sort_keys=False))
        from dataclasses import asdict
        (output / 'robot_spec.json').write_text(json.dumps(clean_json(asdict(raw.robot_spec)), indent=2) + '\n')
        smoke = ControlSmoke(trainer.env, options)
        with torch.no_grad():
            if not options.skip_preroll:
                for active_mode in ('static', 'forward'):
                    try:
                        summary['results'][active_mode] = smoke.run(active_mode)
                    except Exception as exc:
                        result = dict(smoke.report or {})
                        result.update(passed=False, error=f'{type(exc).__name__}: {exc}')
                        summary['results'][active_mode] = result
            recorder = ControlRecorder(raw, output, options)
            raw._video_frame_callback = recorder.sample
            smoke = RecordedSmoke(trainer.env, options, recorder)
            active_mode = 'turn'
            try:
                summary['results']['turn'] = smoke.run('turn')
            except Exception as exc:
                result = dict(smoke.report or {})
                result.update(passed=False, error=f'{type(exc).__name__}: {exc}')
                summary['results']['turn'] = result
        summary['failed_modes'] = [mode for mode, result in summary['results'].items() if not result.get('passed')]
        summary['passed'] = not summary['failed_modes']
        if summary['failed_modes']:
            summary['error'] = 'Failed control smoke modes: ' + ', '.join(summary['failed_modes'])
    except Exception as exc:
        summary['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        if raw is not None:
            raw._video_frame_callback = None
        if recorder is not None:
            recorder.close()  # Flush the MP4 before writing a failed smoke result.
            metrics = summarize(recorder.low_rows, recorder.high_rows, recorder.turn_start, None, recorder.turn_seconds)
            original = summary['results'].get('turn', {}).get('mean_world_wz')
            metrics['original_control_smoke_mean_world_wz'] = original
            summary.update(telemetry_metrics=metrics, video_frames=recorder.frames,
                           video_duration_seconds=recorder.frames / 25., camera_views=recorder.camera_views,
                           torque_sampling='applied torque from preceding final physics tick of each 50 Hz interval')
            write_csv(output / 'telemetry_50hz.csv', recorder.low_rows)
            write_csv(output / 'telemetry_high_level.csv', recorder.high_rows)
            (output / 'telemetry_50hz.json').write_text(json.dumps(clean_json(recorder.low_rows), indent=2, allow_nan=False) + '\n')
        (output / 'summary.json').write_text(json.dumps(clean_json(summary), indent=2, allow_nan=False) + '\n')
        if raw is not None:
            if getattr(raw, 'viewer', None) is not None:
                raw.gym.destroy_viewer(raw.viewer)
            raw.gym.destroy_sim(raw.sim)
        print(json.dumps(dict(passed=summary['passed'], output_dir=str(output), error=summary.get('error'))))
    if not summary['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
