"""Scripted static-sugar grasp with the full D1 ONNX base and production arm.

This is a mechanical/control acceptance probe, not a learned-policy success
benchmark. Only fixture initialization writes actor states. The object remains
fully dynamic throughout approach, closure, lift and release.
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
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/d1_static_grasp_20261201')
    parser.add_argument('--device', default='cuda:1')
    parser.add_argument('--graphics-device', type=int, default=1)
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--video-fps', type=int, default=25)
    parser.add_argument('--num-envs', type=int, default=4)
    parser.add_argument('--cfg-file', type=Path, default=ROOT / 'data/cfg/DQ_teacher_d1_piper.yaml')
    parser.add_argument('--kp', type=float, help='Diagnostic gripper gain override, recorded in report')
    parser.add_argument('--offset-z', type=float, default=.01, help='TCP grasp height above initial sugar centre')
    parser.add_argument('--grasp-pitch', type=float, default=180., help='Tool world pitch, degrees')
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', '')
    from isaacgym import gymapi, gymtorch
    import torch
    from isaacgym.torch_utils import quat_apply, quat_mul, quat_conjugate, quat_rotate_inverse, euler_from_quat
    from train_multistate_DQ_teacher import get_trainer

    cfg = yaml.safe_load(args.cfg_file.read_text())
    cfg['env'].update(maxEpisodeLength=800, robotStartDistanceRange=[.60, .60], holdSteps=10000)
    if args.kp is not None:
        cfg['env']['gripperControl']['kp'] = args.kp
    config = args.output / 'environment.yaml'
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    argv = ['--cfg_file', str(config), '--robot_profile', 'd1_piper_l', '--task', 'B1Z1PickMulti',
            '--object_name', 'sugar_box', '--num_envs', str(args.num_envs), '--seed', '1201',
            '--rl_device', args.device, '--sim_device', args.device, '--motion_level', 'Level00',
            '--control_freq', '8', '--roboinfo', '--no_velocity_obs', '--headless', '--future_pose_obs',
            '--sgs_mode', 'disabled', '--no_tsil', '--experiment_dir', str(args.output),
            '--wandb_name', 'scripted_probe', '--graphics_device_id', str(args.graphics_device)]
    trainer = get_trainer(argv=argv, enable_camera_sensors=args.video)
    env, raw = trainer.env, trainer.env._env
    report = dict(passed=False, kind='scripted full-robot mechanical/control probe; no teacher checkpoint',
                  source_config=str(args.cfg_file), command=' '.join(sys.argv), seed=1201,
                  controller=dict(gripper=raw.gripper_control, arm_target_velocity=cfg['env']['armMaxJointTargetVelocity']),
                  diagnostic_overrides=dict(episode_steps=800, hold_steps=10000,
                                            gripper_kp=args.kp, tcp_grasp_z_offset=args.offset_z),
                  low_policy_sha256=hashlib.sha256(Path(raw.low_level_policy.onnx_path).read_bytes()).hexdigest(),
                  source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
                                 ['envs/d1_piper_pickmulti.py', 'utils/d1_piper_robot.py']},
                  object_mass_kg=[raw.gym.get_actor_rigid_body_properties(e, a)[0].mass
                                  for e, a in zip(raw.envs, raw.cube_handles)],
                  protocol='Fixture roots set once before measured settling. No object-state writes, '
                           'external object forces, arm joint-state writes, or attachments during trial. '
                           'ONNX base command vx=vy=wz=0 throughout; production gravity compensation, '
                           'joint PD, IK and coupled aperture motor. Scripted targets use known initial '
                           'object pose; this does not test perception or teacher learning.',
                  stages=[], traces=[], termination_events=[])
    cameras, writer, video_state = [], None, dict(frames=0, stage='setup', start=0.)
    try:
        raw.reset_buf.fill_(1)
        env.reset()
        n = raw.num_envs
        # One controlled fixture per environment. Roots are initialized before
        # measured simulation, then the sugar state is never assigned again.
        distances = torch.linspace(.35, .50, n, device=raw.device)
        raw._robot_root_states.zero_()
        raw._robot_root_states[:, 2] = .45
        raw._robot_root_states[:, 6] = 1.
        raw._table_root_states.zero_()
        raw._table_root_states[:, 0] = distances + .20
        raw._table_root_states[:, 2] = .50
        raw._table_root_states[:, 6] = 1.
        raw._cube_root_states.zero_()
        raw._cube_root_states[:, 0] = distances + .20
        raw._cube_root_states[:, 2] = .55 + .046452 + .001
        raw._cube_root_states[:, 3] = math.sqrt(.5)
        raw._cube_root_states[:, 6] = math.sqrt(.5)
        raw.table_commands.zero_()
        raw.table_commands[:, 4] = .50
        raw.table_heights.fill_(.55)
        actor_ids = torch.cat([raw._robot_actor_ids, raw._table_actor_ids, raw._cube_actor_ids]).to(torch.int32)
        raw.gym.set_actor_root_state_tensor_indexed(raw.sim, gymtorch.unwrap_tensor(raw._root_states),
                                                   gymtorch.unwrap_tensor(actor_ids), actor_ids.numel())
        # Commit this one-time fixture transaction before the ordinary table
        # controller submits another indexed-root upload. PhysX GPU defers the
        # upload until simulate; refreshing/submitting a table-only copy first
        # can otherwise discard pending object initialization.
        raw.gym.simulate(raw.sim)
        raw.gym.fetch_results(raw.sim, True)
        raw._refresh_sim_tensors()
        raw.update_roboinfo()
        raw.initial_yaw_z.zero_()
        initial_object = raw._cube_root_states[:, :3].clone()
        report['fixtures'] = dict(arm_base_to_object_x_m=distances.cpu().tolist(), table_top_m=.55,
                                  object_initial_position=initial_object.cpu().tolist(),
                                  object_initial_quaternion=raw._cube_root_states[:, 3:7].cpu().tolist())
        video_state['start'] = float(raw.gym.get_sim_time(raw.sim))
        if args.video:
            import imageio.v2 as imageio
            from PIL import Image, ImageDraw, ImageFont
            writer = imageio.get_writer(str(args.output / 'static_grasp.mp4'), fps=args.video_fps,
                                       codec='libx264', quality=8, macro_block_size=1)
            for _ in range(2):
                props = gymapi.CameraProperties()
                props.width, props.height, props.horizontal_fov = 640, 480, 55.
                camera = raw.gym.create_camera_sensor(raw.envs[0], props)
                if camera < 0:
                    raise RuntimeError('Could not create offscreen camera')
                cameras.append(camera)
            origin = raw.gym.get_env_origin(raw.envs[0])
            origin = np.array([origin.x, origin.y, origin.z])
            targets = [np.array([.30, 0., .60]), np.array([.55, 0., .65])]
            eyes = [np.array([1.65, -1.9, 1.5]), np.array([.95, -1.0, .95])]
            for camera, eye, target in zip(cameras, eyes, targets):
                raw.gym.set_camera_location(camera, raw.envs[0], gymapi.Vec3(*(eye-origin)),
                                            gymapi.Vec3(*(target-origin)))
            font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 21)

            def record():
                now = float(raw.gym.get_sim_time(raw.sim)) - video_state['start']
                if now + 1e-6 < (video_state['frames'] + 1) / args.video_fps:
                    return
                raw.gym.fetch_results(raw.sim, True)
                raw.gym.step_graphics(raw.sim)
                raw.gym.render_all_camera_sensors(raw.sim)
                canvas = Image.new('RGB', (1280, 560), (20, 25, 35))
                for index, camera in enumerate(cameras):
                    rgba = raw.gym.get_camera_image(raw.sim, raw.envs[0], camera, gymapi.IMAGE_COLOR)
                    image = np.asarray(rgba).reshape(480, 640, 4)[..., :3]
                    canvas.paste(Image.fromarray(image), (index*640, 80))
                draw = ImageDraw.Draw(canvas)
                width = float((raw._dof_pos[0, raw.finger_ids[0]] - raw._dof_pos[0, raw.finger_ids[1]])*1000)
                lift = float((raw._cube_root_states[0, 2] - initial_object[0, 2])*1000)
                force = float(raw.torques[0, raw.finger_ids[0]])
                draw.text((16, 8), 'D1 + Piper | scripted static sugar grasp | full robot ONNX base | 1x', fill='white', font=font)
                draw.text((16, 43), '%s  t=%.2fs  lift=%+.1fmm  opening=%.1fmm  motor=%+.2fN' %
                          (video_state['stage'], now, lift, width, force), fill=(85, 218, 235), font=font)
                frame = np.asarray(canvas)
                writer.append_data(frame)
                video_state['frames'] += 1
                if video_state['frames'] == 1:
                    imageio.imwrite(args.output / 'first_frame.png', frame)
                if video_state['frames'] % args.video_fps == 0:
                    imageio.imwrite(args.output / 'preview.png', frame)
            raw._video_frame_callback = record

        action = torch.zeros(n, 9, device=raw.device)
        action[:, 6] = 1.
        finger_bodies = torch.tensor([raw.body_names_to_idx[x] for x in ['gripper_link1', 'gripper_link2']], device=raw.device)
        active = torch.ones(n, device=raw.device, dtype=torch.bool)
        target_world = None
        target_quat = None
        elapsed = 0.

        def quaternion_step(current, goal, maximum=.05):
            error = quat_mul(goal, quat_conjugate(current))
            error = torch.where(error[:, 3:4] < 0., -error, error)
            sine = error[:, :3].norm(dim=-1, keepdim=True)
            angle = 2*torch.atan2(sine, error[:, 3:4].clamp_min(0.))
            half = torch.minimum(angle, torch.full_like(angle, maximum))*.5
            delta = torch.cat([error[:, :3]/sine.clamp_min(1e-9)*torch.sin(half), torch.cos(half)], -1)
            return quat_mul(delta, current)

        def stage(name, steps, final_world=None, final_quat=None, opening=1., move_step=.012):
            nonlocal elapsed, target_world, target_quat, active
            video_state['stage'] = name
            start_index = len(report['traces'])
            for step in range(steps):
                root_q = raw._robot_root_states[:, 3:7]
                if target_world is None:
                    target_world = quat_apply(root_q, raw.curr_ee_goal_cart) + raw.arm_base
                    local_q = (raw.curr_ee_goal_orn_quat if hasattr(raw, 'curr_ee_goal_orn_quat') else
                               raw.ee_orn.new_tensor([0., math.sin(raw.robot_spec.initial_ee_rpy[1]/2), 0.,
                                                      math.cos(raw.robot_spec.initial_ee_rpy[1]/2)]).expand(n,-1))
                    target_quat = quat_mul(root_q, local_q)
                if final_world is not None:
                    delta = final_world - target_world
                    magnitude = delta.norm(dim=-1, keepdim=True)
                    # Don't advance far ahead of measured TCP during convergence.
                    tracking = (target_world - raw.ee_pos).norm(dim=-1)
                    allowed = (tracking < .04).float().unsqueeze(-1)
                    target_world += delta * (move_step/magnitude.clamp_min(move_step)).clamp(max=1.) * allowed
                if final_quat is not None:
                    target_quat = quaternion_step(target_quat, final_quat)
                raw.curr_ee_goal_cart.copy_(quat_rotate_inverse(root_q, target_world - raw.arm_base))
                local_quat = quat_mul(quat_conjugate(root_q), target_quat)
                if hasattr(raw, 'set_ee_orientation_goal'):
                    raw.set_ee_orientation_goal(local_quat)
                else:
                    raw.curr_ee_goal_orn_rpy.copy_(torch.stack(euler_from_quat(local_quat), -1))
                action[:, 6] = opening
                _, _, done, truncated, _ = env.step(action)
                elapsed += raw.control_freq_low * raw.dt
                event = (done | truncated).flatten().bool() & active
                for index in event.nonzero().flatten().tolist():
                    report['termination_events'].append(dict(env=index, stage=name, step=step, time=elapsed,
                        ik_z_error=float((raw.curr_ee_goal_cart[index,2]-quat_rotate_inverse(
                            raw._robot_root_states[index:index+1,3:7],raw.ee_pos[index:index+1]-raw.arm_base[index:index+1])[0,2]).abs()),
                        object_z=float(raw._cube_root_states[index,2]),
                        table_collision=bool(raw.table_chassis_collision[index]),
                        success=bool(raw.pick_success_recorded[index])))
                active &= ~event
                row = dict(stage=name, step=step, time=elapsed, active=active.cpu().tolist(),
                    object_position=raw._cube_root_states[:,:3].cpu().tolist(),
                    object_quaternion=raw._cube_root_states[:,3:7].cpu().tolist(),
                    ee_position=raw.ee_pos.cpu().tolist(), ee_quaternion=raw.ee_orn.cpu().tolist(),
                    target_world=target_world.cpu().tolist(), target_quaternion=target_quat.cpu().tolist(),
                    position_error=(raw.ee_pos-target_world).norm(dim=-1).cpu().tolist(),
                    orientation_error=(2*torch.acos((raw.ee_orn*target_quat).sum(-1).abs().clamp(0.,1.))).cpu().tolist(),
                    object_lift=(raw._cube_root_states[:,2]-initial_object[:,2]).cpu().tolist(),
                    q=raw._dof_pos[:,raw.arm_ids].cpu().tolist(), joint_target=raw._arm_position_target.cpu().tolist(),
                    arm_effort=raw.torques[:,raw.arm_ids].cpu().tolist(),
                    width=(raw._dof_pos[:,raw.finger_ids[0]]-raw._dof_pos[:,raw.finger_ids[1]]).cpu().tolist(),
                    motor_force=raw.torques[:,raw.finger_ids[0]].cpu().tolist(),
                    coupling_error=raw._dof_pos[:,raw.finger_ids].sum(-1).abs().cpu().tolist(),
                    finger_contact=raw._contact_forces[:,finger_bodies].norm(dim=-1).cpu().tolist(),
                    root=raw._robot_root_states.cpu().tolist())
                report['traces'].append(row)
                if step % 20 == 0 or bool(event.any()):
                    print(name, step, 'z', row['object_lift'], 'err', row['position_error'],
                          'orn', row['orientation_error'], 'active', row['active'], flush=True)
                if not bool(active.all()):
                    # Stop instead of hiding failures through any automatic reset.
                    break
            tail = report['traces'][max(start_index,len(report['traces'])-10):]
            summary = dict(name=name, completed=len(report['traces'])-start_index == steps,
                duration_s=(len(report['traces'])-start_index)*raw.control_freq_low*raw.dt,
                tail_mean_lift_m=np.mean([x['object_lift'] for x in tail],axis=0).tolist(),
                tail_mean_position_error_m=np.mean([x['position_error'] for x in tail],axis=0).tolist(),
                tail_mean_orientation_error_deg=(np.mean([x['orientation_error'] for x in tail],axis=0)*180/math.pi).tolist(),
                tail_mean_motor_force_N=np.mean([x['motor_force'] for x in tail],axis=0).tolist(),
                tail_mean_width_m=np.mean([x['width'] for x in tail],axis=0).tolist())
            report['stages'].append(summary)
            print('STAGE', json.dumps(summary), flush=True)
            return bool(active.all())

        top_quat = torch.tensor([0., math.sin(math.radians(args.grasp_pitch)/2), 0.,
                                math.cos(math.radians(args.grasp_pitch)/2)], device=raw.device).expand(n,-1)
        above = initial_object.clone()
        above[:,2] += .25
        grasp = initial_object.clone()
        grasp[:,2] += args.offset_z
        lifted = grasp.clone()
        lifted[:,2] += .25
        sequence = [('settle', 8, None, None, 1., .012),
                    ('approach', 100, above, top_quat, 1., .012),
                    ('descend', 80, grasp, top_quat, 1., .005),
                    ('close', 25, grasp, top_quat, -1., .005),
                    ('lift', 70, lifted, top_quat, -1., .005),
                    ('hold', 25, lifted, top_quat, -1., .005),
                    ('release', 20, lifted, top_quat, 1., .005)]
        with torch.no_grad():
            for item in sequence:
                if not stage(*item):
                    break
        hold_rows = [r for r in report['traces'] if r['stage']=='hold']
        release_rows = [r for r in report['traces'] if r['stage']=='release']
        report['cases'] = []
        for index in range(n):
            minimum_lift = min((r['object_lift'][index] for r in hold_rows), default=0.)
            release_drop = (hold_rows[-1]['object_position'][index][2]-release_rows[-1]['object_position'][index][2]
                            if hold_rows and release_rows else None)
            success = len(hold_rows)==25 and minimum_lift>.20
            report['cases'].append(dict(env=index, initial_arm_distance_m=float(distances[index]),
                lifted_and_held_20cm_4s=success, minimum_hold_lift_m=minimum_lift,
                release_drop_m=release_drop, maximum_lift_m=max(r['object_lift'][index] for r in report['traces']),
                maximum_motor_force_N=max(abs(r['motor_force'][index]) for r in report['traces']),
                maximum_coupling_error_m=max(r['coupling_error'][index] for r in report['traces'])))
        report['grasp_passed'] = all(c['lifted_and_held_20cm_4s'] for c in report['cases'])
        report['release_confirmed'] = all(c['release_drop_m'] is not None and c['release_drop_m'] > .10
                                          for c in report['cases'])
        report['grasp_hold_passed'] = report['grasp_passed']
        report['release_detached'] = report['release_confirmed']
        report['full_sequence_completed'] = all(s['completed'] for s in report['stages']) and len(report['stages']) == len(sequence)
        # After deliberate opening, a falling object may cross the training
        # task's below-table termination threshold. This is expected evidence
        # of release, not a failed preceding grasp/hold. Keep every raw event.
        report['unexpected_termination_events'] = [event for event in report['termination_events']
            if (event['stage'] != 'release' or event['table_collision'] or event['ik_z_error'] > .20
                or not report['cases'][event['env']]['lifted_and_held_20cm_4s']
                or event['object_z'] + .015 >= report['fixtures']['table_top_m'])]
        report['acceptance'] = ('All fixtures lift >20 cm for the full 4 s hold, with no hard termination '
                                'before deliberate release; reopening causes >10 cm object drop. '
                                'Below-table object termination after release is expected and retained.')
        report['passed'] = (report['grasp_passed'] and report['release_confirmed']
                            and not report['unexpected_termination_events'])
    except Exception as error:
        report['error'] = '%s: %s' % (type(error).__name__, error)
        raise
    finally:
        raw._video_frame_callback = None
        if writer is not None:
            writer.close()
        for camera in cameras:
            raw.gym.destroy_camera_sensor(raw.sim, raw.envs[0], camera)
        report['video_frames'] = video_state['frames']
        report['video_fps'] = args.video_fps if args.video else None
        traces = report.pop('traces')
        (args.output / 'trace.json').write_text(json.dumps(traces))
        (args.output / 'summary.json').write_text(json.dumps(report, indent=2))
        print('SUMMARY', json.dumps(report, indent=2), flush=True)
        raw.gym.destroy_sim(raw.sim)


if __name__ == '__main__':
    main()
