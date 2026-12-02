"""Measure current-controller free-space Piper motion, with optional 1x video.

The live ONNX base stands throughout. Only scene spacing/episode length change;
teacher action limits, arm gains, joint-target slew and termination checks stay
at their production values. This measures simulation execution, not a hardware
maximum or loaded-grasp performance.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/d1_piper_arm_speed_20261201')
    parser.add_argument('--num-envs', type=int, default=3)
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--fps', type=int, default=20)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', '')
    from isaacgym import gymapi
    from isaacgym.torch_utils import quat_apply, quat_mul, quat_conjugate, quat_rotate_inverse, euler_from_quat
    import torch
    from train_multistate_DQ_teacher import get_trainer

    cfg = yaml.safe_load((ROOT / 'data/cfg/DQ_teacher_d1_piper.yaml').read_text())
    cfg['env'].update(robotStartDistanceRange=[8., 8.], robotStartPose=[-8., 0., .45],
                      numEnvs=args.num_envs, maxEpisodeLength=400)
    path = out / 'environment.yaml'
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    trainer = get_trainer(argv=[
        '--cfg_file', str(path), '--robot_profile', 'd1_piper_l', '--num_envs', str(args.num_envs),
        '--seed', '20261201', '--task', 'B1Z1PickMulti', '--object_name', 'sugar_box',
        '--motion_level', 'Level00', '--rl_device', 'cuda:0', '--sim_device', 'cuda:0',
        '--graphics_device_id', '0', '--control_freq', '8', '--roboinfo', '--no_velocity_obs',
        '--headless', '--future_pose_obs', '--sgs_mode', 'disabled', '--no_tsil',
        '--experiment_dir', str(out), '--wandb_name', 'scene'], enable_camera_sensors=args.video)
    env, raw = trainer.env, trainer.env._env
    n = raw.num_envs
    state = dict(stage='settle', stage_start=0., start=0., frames=0)
    rows, stages, events = [], [], []
    writer, camera = None, None
    previous = {}
    action = torch.zeros(n, 9, device=raw.device)
    action[:, 6] = -1.
    target = action.new_tensor(raw.robot_spec.initial_ee_position).expand(n, -1).clone()
    rpy = action.new_tensor(raw.robot_spec.initial_ee_rpy)
    from isaacgym.torch_utils import quat_from_euler_xyz
    target_q = quat_from_euler_xyz(rpy[0:1], rpy[1:2], rpy[2:3]).expand(n, -1).clone()
    report = dict(passed=False, protocol=__doc__, num_envs=n,
                  source_config=str(ROOT / 'data/cfg/DQ_teacher_d1_piper.yaml'),
                  gains_kp=raw.d1_arm_kp.tolist(), gains_kd=raw.d1_arm_kd.tolist(),
                  effort_limits_Nm=raw.d1_arm_effort.tolist(),
                  joint_target_velocity_limit_rad_s=cfg['env']['armMaxJointTargetVelocity'],
                  teacher_translation_increment_m=cfg['env']['eeDeltaPositionLimit'],
                  teacher_rotation_increment_rad=cfg['env']['eeDeltaRotationLimit'],
                  teacher_period_s=float(raw.dt*raw.control_freq_low), sample_period_s=float(raw.dt),
                  reach_criterion='position <= 0.01 m and orientation <= 5 deg for 0.20 s continuously',
                  velocity_definition='50 Hz finite difference of R_base^-1*(p_TCP-p_arm_base); world velocity also recorded',
                  source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
                                 ['envs/d1_piper_pickmulti.py', 'utils/d1_piper_ik.py', 'utils/d1_piper_orientation.py']})

    def rotvec(q):
        q = torch.where(q[:, 3:] < 0, -q, q)
        sine = q[:, :3].norm(dim=-1, keepdim=True)
        scale = 2*torch.atan2(sine, q[:, 3:].clamp_min(0))/sine.clamp_min(1e-12)
        return q[:, :3]*torch.where(sine > 1e-6, scale, torch.full_like(scale, 2.))

    def sample():
        now = float(raw.gym.get_sim_time(raw.sim))
        root = raw._robot_root_states
        root_q = root[:, 3:7]
        anchor = root[:, :3] + quat_apply(root_q, root.new_tensor(raw.robot_spec.arm_base_position).expand(n, -1))
        position = quat_rotate_inverse(root_q, raw.ee_pos-anchor)
        orientation = quat_mul(quat_conjugate(root_q), raw.ee_orn)
        seconds = now-state['stage_start']
        dt = now-previous.get('time', now-float(raw.dt))
        local_velocity = (position-previous.get('position', position))/dt
        world_velocity = (raw.ee_pos-previous.get('world_position', raw.ee_pos))/dt
        command_velocity = (raw._arm_position_target-previous.get('joint_target', raw._arm_position_target))/dt
        base_rpy = torch.stack(euler_from_quat(root_q), -1)
        base_rpy = torch.atan2(base_rpy.sin(), base_rpy.cos())
        lower, upper = raw.dof_limits_lower[raw.arm_ids], raw.dof_limits_upper[raw.arm_ids]
        q = raw._dof_pos[:, raw.arm_ids]
        row = dict(stage=state['stage'], time_s=now-state['start'], stage_time_s=seconds,
                   position=position.tolist(), requested_position=raw.curr_ee_goal_cart.tolist(),
                   position_error_m=(position-target).norm(dim=-1).tolist(),
                   tracking_error_m=(position-raw.curr_ee_goal_cart).norm(dim=-1).tolist(),
                   orientation_error_rad=rotvec(quat_mul(target_q, quat_conjugate(orientation))).norm(dim=-1).tolist(),
                   local_velocity_m_s=local_velocity.tolist(), local_speed_m_s=local_velocity.norm(dim=-1).tolist(),
                   world_velocity_m_s=world_velocity.tolist(), world_speed_m_s=world_velocity.norm(dim=-1).tolist(),
                   joint_velocity_rad_s=raw._dof_vel[:, raw.arm_ids].tolist(),
                   joint_target_velocity_rad_s=command_velocity.tolist(), joint_position=q.tolist(),
                   arm_effort_Nm=raw.torques[:, raw.arm_ids].tolist(), base_rpy=base_rpy.tolist(),
                   base_height_m=root[:, 2].tolist(),
                   measured_limit_violation_rad=torch.maximum(lower-q, q-upper).clamp_min(0).max(dim=-1).values.tolist())
        rows.append(row)
        previous.update(time=now, position=position.clone(), world_position=raw.ee_pos.clone(),
                        joint_target=raw._arm_position_target.clone())
        if writer is not None and now-state['start']+1e-6 >= (state['frames']+1)/args.fps:
            from PIL import Image, ImageDraw
            raw.gym.fetch_results(raw.sim, True)
            raw.gym.step_graphics(raw.sim)
            raw.gym.render_all_camera_sensors(raw.sim)
            rgba = raw.gym.get_camera_image(raw.sim, raw.envs[0], camera, gymapi.IMAGE_COLOR)
            canvas = Image.new('RGB', (960, 640), (18, 24, 34))
            canvas.paste(Image.fromarray(np.asarray(rgba).reshape(540, 960, 4)[..., :3]), (0, 100))
            draw = ImageDraw.Draw(canvas)
            draw.text((16, 8), 'D1 + Piper | current controller | 1x real simulation time', font=font, fill='white')
            draw.text((16, 39), '%s  t=%.2fs  stage=%.2fs' % (state['stage'], row['time_s'], seconds),
                      font=font, fill=(80, 220, 235))
            draw.text((16, 69), 'TCP %.3f m/s   error %.1f mm   joint target cap 1 rad/s' %
                      (row['local_speed_m_s'][0], row['position_error_m'][0]*1000), font=font, fill='white')
            frame = np.asarray(canvas)
            writer.append_data(frame)
            state['frames'] += 1
            if state['frames'] == 1:
                imageio.imwrite(out / 'first_frame.png', frame)
            if state['frames'] % args.fps == 0:
                imageio.imwrite(out / 'preview.png', frame)

    try:
        raw.reset_buf.fill_(1)
        env.reset()
        state['start'] = state['stage_start'] = float(raw.gym.get_sim_time(raw.sim))
        if args.video:
            import imageio.v2 as imageio
            from PIL import ImageFont
            font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22)
            writer = imageio.get_writer(str(out / 'arm_speed_1x.mp4'), fps=args.fps,
                                       codec='libx264', quality=8, macro_block_size=1)
            prop = gymapi.CameraProperties()
            prop.width, prop.height, prop.horizontal_fov = 960, 540, 52.
            camera = raw.gym.create_camera_sensor(raw.envs[0], prop)
            base = raw._robot_root_states[0, :3].cpu().numpy()
            eye, focus = base+np.array([1.25, -1.65, .95]), base+np.array([.28, 0., .30])
            raw.gym.set_camera_location(camera, raw.envs[0], gymapi.Vec3(*eye), gymapi.Vec3(*focus))
        raw._video_frame_callback = sample
        # No target writes or injected joint states: all motion uses teacher actions.
        sequence = [('settle', None, 8), ('prepare', [.40, 0., .40], 25),
                    ('extend_15cm', [.55, 0., .40], 20), ('retract_15cm', [.40, 0., .40], 20),
                    ('descend_15cm', [.40, 0., .25], 20), ('descend_15cm_low', [.40, 0., .10], 20),
                    ('lift_15cm', [.40, 0., .25], 20), ('sweep_left_12cm', [.40, .12, .25], 20),
                    ('sweep_right_24cm', [.40, -.12, .25], 25), ('return_center_12cm', [.40, 0., .25], 20)]
        with torch.no_grad():
            for label, xyz, maximum_steps in sequence:
                state['stage'], state['stage_start'] = label, float(raw.gym.get_sim_time(raw.sim))
                first = len(rows)
                if xyz is not None:
                    target[:] = target.new_tensor(xyz)
                    target_q[:] = target_q.new_tensor([0., math.sqrt(.5), 0., math.sqrt(.5)])
                initial = rows[-1]['position'] if rows else target.tolist()
                reached, band_start, first_entry, stable_entry = [None]*n, [None]*n, [None]*n, [None]*n
                for step in range(maximum_steps):
                    action[:, :3] = ((target-raw.curr_ee_goal_cart)/cfg['env']['eeDeltaPositionLimit']).clamp(-1., 1.)
                    delta = rotvec(quat_mul(target_q, quat_conjugate(raw.curr_ee_goal_orn_quat)))
                    action[:, 3:6] = (delta/cfg['env']['eeDeltaRotationLimit']).clamp(-1., 1.)
                    index_before = len(rows)
                    _, _, done, truncated, _ = env.step(action)
                    if bool((done | truncated).any()):
                        events.append(dict(stage=label, step=step, done=(done | truncated).flatten().tolist()))
                        raise RuntimeError('Unexpected task termination: %r' % events[-1])
                    for row in rows[index_before:]:
                        for i in range(n):
                            inside = row['position_error_m'][i] <= .01 and row['orientation_error_rad'][i] <= math.radians(5.)
                            if inside:
                                if first_entry[i] is None:
                                    first_entry[i] = row['stage_time_s']
                                if band_start[i] is None:
                                    band_start[i] = row['stage_time_s']
                                if reached[i] is None and row['stage_time_s']-band_start[i] >= .20-1e-6:
                                    reached[i], stable_entry[i] = row['stage_time_s'], band_start[i]
                            else:
                                band_start[i] = None
                    if label != 'settle' and all(v is not None for v in reached) and step >= 5:
                        break
                part = rows[first:]
                data = []
                for i in range(n):
                    speed = np.array([r['local_speed_m_s'][i] for r in part])
                    dq = np.array([r['joint_velocity_rad_s'][i] for r in part])
                    qtarget = np.array([r['joint_target_velocity_rad_s'][i] for r in part])
                    data.append(dict(env=i, first_band_entry_s=first_entry[i],
                        stable_band_entry_s=stable_entry[i], settled_time_s=reached[i],
                        nominal_displacement_m=float(np.linalg.norm(np.array(target[i].tolist())-initial[i])),
                        peak_tcp_speed_m_s=float(speed.max()), p95_tcp_speed_m_s=float(np.percentile(speed,95)),
                        peak_measured_joint_speed_rad_s=float(np.abs(dq).max()),
                        peak_sampled_joint_target_speed_rad_s=float(np.abs(qtarget).max()),
                        final_position_error_m=part[-1]['position_error_m'][i],
                        final_orientation_error_deg=math.degrees(part[-1]['orientation_error_rad'][i])))
                stages.append(dict(stage=label, measured=label not in ('settle','prepare'),
                                   seconds=part[-1]['stage_time_s'], cases=data))
                print(json.dumps(stages[-1]), flush=True)
                if label != 'settle' and any(v is None for v in reached):
                    raise RuntimeError('Goal did not settle within stage budget: '+label)
        report['passed'] = not events
    except Exception as error:
        report['error'] = '%s: %s' % (type(error).__name__, error)
        raise
    finally:
        raw._video_frame_callback = None
        if writer is not None:
            writer.close()
        report.update(stages=stages, termination_events=events,
                      elapsed_s=float(raw.gym.get_sim_time(raw.sim))-state['start'],
                      video_frames=state['frames'], video_fps=args.fps)
        (out / 'summary.json').write_text(json.dumps(report, indent=2))
        (out / 'trace.json').write_text(json.dumps(rows))
        raw.gym.destroy_sim(raw.sim)


if __name__ == '__main__':
    main()
