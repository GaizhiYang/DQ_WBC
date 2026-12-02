"""GPU acceptance tests for the Piper single-drive, coupled-finger gripper.

Uses the production MJCF finger subtree, native tendon and motor function.
No state projection/teleport is used during a measured stage. Object/obstacle
poses are changed only between stages to assemble the test fixtures.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def extract_fixture(source, destination):
    """Keep actual production gripper geometry and its native coupling."""
    tree = ET.parse(source).getroot()
    result = ET.Element('mujoco', model='piper_gripper_acceptance')
    ET.SubElement(result, 'compiler', angle='radian', coordinate='local', inertiafromgeom='false')
    assets = copy.deepcopy(tree.find('asset'))
    for mesh in assets.findall('mesh'):
        path = (source.parent / mesh.get('file')).resolve()
        mesh.set('file', os.path.relpath(path, destination.parent))
    result.append(assets)
    world = ET.SubElement(result, 'worldbody')
    body = copy.deepcopy(tree.find(".//body[@name='gripper_base']"))
    if body is None:
        raise ValueError('Production MJCF has no gripper_base body')
    body.set('pos', '0 0 0')
    body.set('quat', '1 0 0 0')
    world.append(body)
    result.append(copy.deepcopy(tree.find('tendon')))
    ET.ElementTree(result).write(destination, encoding='unicode')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/d1_gripper_coupled_20261201')
    parser.add_argument('--asset', type=Path, help='Production MJCF, defaults to robot_spec.asset_file')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--kp', type=float, help='Optional diagnostic aperture KP override')
    parser.add_argument('--kd', type=float, help='Optional diagnostic aperture KD override')
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.asset is not None:
        args.asset = args.asset.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', '')
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    from isaacgym import gymapi, gymtorch  # Must precede torch imports.
    import torch
    from utils.d1_piper_robot import ASSET_PATH, load_d1_piper_spec
    from utils.d1_piper_asset import restore_urdf_body_properties
    from utils.d1_piper_gripper import gripper_motor_effort, configure_gripper_tendon

    spec = load_d1_piper_spec()
    source = args.asset.resolve() if args.asset else ROOT / 'data/asset' / spec.asset_file
    fixture_path = args.output / 'gripper_fixture.xml'
    extract_fixture(source, fixture_path)
    kp = spec.gripper_kp if args.kp is None else args.kp
    kd = spec.gripper_kd if args.kd is None else args.kd
    limit = spec.gripper_effort
    report = dict(passed=False, source_asset=str(source),
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  motor=dict(kp=kp, kd=kd, effort_limit=limit, coordinate='w = q1 - q2',
                             joint_force_mapping='[F, -F]', diagnostic_override=args.kp is not None or args.kd is not None),
                  protocol='Five fixed-base fixtures: horizontal and vertical empty motion, passive asymmetric load, unilateral obstacle, sugar box grip/release.',
                  fixtures=['empty_horizontal', 'empty_vertical', 'passive_load', 'unilateral_obstacle', 'sugar_box'],
                  checks=[], stages={})
    gym = gymapi.acquire_gym()
    params = gymapi.SimParams()
    params.dt, params.substeps = .005, 2
    params.up_axis, params.gravity = gymapi.UP_AXIS_Z, gymapi.Vec3(0, 0, -9.81)
    params.use_gpu_pipeline, params.physx.use_gpu = True, True
    params.physx.solver_type = 1
    params.physx.num_position_iterations = 8
    params.physx.num_velocity_iterations = 0
    params.physx.contact_offset, params.physx.rest_offset = .04, 0.
    params.physx.max_depenetration_velocity = 50.
    sim = gym.create_sim(args.device, -1, gymapi.SIM_PHYSX, params)
    if sim is None:
        raise RuntimeError('Could not create GPU PhysX simulator')
    trace = []
    try:
        options = gymapi.AssetOptions()
        options.fix_base_link, options.collapse_fixed_joints = True, False
        options.disable_gravity = False
        options.override_inertia, options.override_com = False, False
        asset = gym.load_asset(sim, str(args.output), fixture_path.name, options)
        configure_gripper_tendon(gym, asset, spec.tendon_stiffness, spec.tendon_damping)
        names = gym.get_asset_dof_names(asset)
        if set(names) != set(('gripper_joint1', 'gripper_joint2')):
            raise AssertionError('Fixture must contain only the two physical finger joints: %r' % names)
        order = [names.index(name) for name in ('gripper_joint1', 'gripper_joint2')]
        report['dof_names'] = names
        report['native_tendon_count'] = gym.get_asset_tendon_count(asset)
        report['native_tendon_properties'] = [dict(stiffness=t.stiffness, damping=t.damping,
                 limit_stiffness=t.limit_stiffness, rest_length=t.fixed_spring_rest_length,
                 lower=t.fixed_lower_limit, upper=t.fixed_upper_limit,
                 num_joints=t.num_joints) for t in gym.get_asset_tendon_properties(asset)]
        obj_options = gymapi.AssetOptions()
        obj_options.vhacd_enabled, obj_options.override_inertia = True, True
        sugar = gym.load_asset(sim, str(ROOT / 'data/asset/obj_set/sugar_box'), 'model.urdf', obj_options)
        stop_options = gymapi.AssetOptions()
        stop_options.fix_base_link = True
        stop = gym.create_box(sim, .02, .01, .03, stop_options)
        for a, friction in ((asset, .8), (sugar, 2.), (stop, .8)):
            props = gym.get_asset_rigid_shape_properties(a)
            for item in props:
                item.friction = friction
            gym.set_asset_rigid_shape_properties(a, props)
        plane = gymapi.PlaneParams()
        plane.normal = gymapi.Vec3(0, 0, 1)
        gym.add_ground(sim, plane)
        count = 5
        envs, hands, object_ids, object_body_ids, stop_ids = [], [], [], [], []
        finger_body_ids, base_body_ids, masses = [], [], []
        for index in range(count):
            env = gym.create_env(sim, gymapi.Vec3(-1, -1, 0), gymapi.Vec3(1, 1, 2), 3)
            envs.append(env)
            pose = gymapi.Transform()
            pose.p = gymapi.Vec3(0, 0, .6)
            pose.r = (gymapi.Quat(math.sqrt(.5), 0, 0, math.sqrt(.5)) if index == 1
                      else gymapi.Quat(0, math.sqrt(.5), 0, math.sqrt(.5)))
            hand = gym.create_actor(env, asset, pose, 'gripper', index, 1)
            hands.append(hand)
            body_properties = gym.get_actor_rigid_body_properties(env, hand)
            restore_urdf_body_properties(body_properties, gym.get_asset_rigid_body_names(asset), ASSET_PATH)
            gym.set_actor_rigid_body_properties(env, hand, body_properties, False)
            props = gym.get_actor_dof_properties(env, hand)
            props['driveMode'][:] = gymapi.DOF_MODE_EFFORT
            props['stiffness'][:], props['damping'][:], props['friction'][:] = 0., 0., 0.
            props['armature'][:], props['effort'][:], props['velocity'][:] = .001, limit, 3.
            gym.set_actor_dof_properties(env, hand, props)
            initial = np.zeros(2, dtype=gymapi.DofState.dtype)
            initial['pos'][order] = [.05, -.05]
            gym.set_actor_dof_states(env, hand, initial, gymapi.STATE_ALL)
            finger_body_ids.append([gym.find_actor_rigid_body_index(env, hand, name, gymapi.DOMAIN_SIM)
                                    for name in ('gripper_link1', 'gripper_link2')])
            base_body_ids.append(gym.find_actor_rigid_body_index(env, hand, 'gripper_base', gymapi.DOMAIN_SIM))
            obj_pose = gymapi.Transform()
            obj_pose.p, obj_pose.r = gymapi.Vec3(.5, .5, 1.), gymapi.Quat(-.5, -.5, -.5, .5)
            obj = gym.create_actor(env, sugar, obj_pose, 'sugar', index, 0)
            object_ids.append(gym.get_actor_index(env, obj, gymapi.DOMAIN_SIM))
            object_body_ids.append(gym.get_actor_rigid_body_index(env, obj, 0, gymapi.DOMAIN_SIM))
            masses.append(gym.get_actor_rigid_body_properties(env, obj)[0].mass)
            stop_pose = gymapi.Transform()
            # Static obstacles must be placed before scene preparation: a GPU
            # root-state write does not move their PhysX collision geometry.
            stop_pose.p = (gymapi.Vec3(.112, -.015, .6) if index == 3
                           else gymapi.Vec3(-.5, -.5, 1.))
            obstacle = gym.create_actor(env, stop, stop_pose, 'unilateral_stop', index, 0)
            stop_ids.append(gym.get_actor_index(env, obstacle, gymapi.DOMAIN_SIM))
        gym.prepare_sim(sim)
        device = 'cuda:%d' % args.device
        roots = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
        dofs = gymtorch.wrap_tensor(gym.acquire_dof_state_tensor(sim)).view(count, 2, 2)
        contacts = gymtorch.wrap_tensor(gym.acquire_net_contact_force_tensor(sim))
        ids = torch.tensor(order, device=device)
        obj_ids = torch.tensor(object_ids, dtype=torch.int32, device=device)
        obj_bodies = torch.tensor(object_body_ids, device=device)
        stop_ids = torch.tensor(stop_ids, dtype=torch.int32, device=device)
        finger_bodies = torch.tensor(finger_body_ids, device=device)
        base_bodies = torch.tensor(base_body_ids, device=device)
        mass = torch.tensor(masses, device=device)
        target = torch.zeros(count, device=device)
        motor_enabled = torch.ones(count, dtype=torch.bool, device=device)
        external = torch.zeros((gym.get_sim_rigid_body_count(sim), 3), device=device)
        efforts = torch.zeros((count, 2), device=device)
        report.update(dt=params.dt, substeps=params.substeps, sugar_masses=masses)

        def refresh():
            gym.refresh_dof_state_tensor(sim)
            gym.refresh_actor_root_state_tensor(sim)
            gym.refresh_net_contact_force_tensor(sim)

        def check(name, passed, **metrics):
            report['checks'].append(dict(name=name, passed=bool(passed), **metrics))
            print(('PASS ' if passed else 'FAIL ') + name + ' ' + json.dumps(metrics), flush=True)

        def stage(name, steps, sugar_gravity=0., asymmetric_load=0.):
            data = []
            for i in range(steps):
                refresh()
                q, dq = dofs[:, :, 0][:, ids], dofs[:, :, 1][:, ids]
                motor = gripper_motor_effort(q, dq, target, kp, kd, limit)
                motor = torch.where(motor_enabled[:, None], motor, torch.zeros_like(motor))
                efforts.zero_()
                efforts[:, ids] = motor
                efforts[2, order[0]] += asymmetric_load
                external.zero_()
                external[obj_bodies, 2] = mass * 9.81
                external[obj_bodies[4], 2] = (1. - sugar_gravity) * mass[4] * 9.81
                gym.apply_rigid_body_force_tensors(sim, gymtorch.unwrap_tensor(external), None, gymapi.ENV_SPACE)
                gym.set_dof_actuation_force_tensor(sim, gymtorch.unwrap_tensor(efforts))
                gym.simulate(sim)
                gym.fetch_results(sim, True)
                refresh()
                row = dict(stage=name, time_s=(i + 1) * params.dt,
                           q=dofs[:, :, 0][:, ids].cpu().tolist(),
                           dq=dofs[:, :, 1][:, ids].cpu().tolist(),
                           target=target.cpu().tolist(), motor_force=motor.cpu().tolist(),
                           finger_contact=contacts[finger_bodies].norm(dim=-1).cpu().tolist(),
                           base_contact=contacts[base_bodies].norm(dim=-1).cpu().tolist(),
                           object_position=roots[obj_ids.long(), :3].cpu().tolist())
                data.append(row)
            trace.extend(data)
            q = np.asarray([row['q'] for row in data])
            motor = np.asarray([row['motor_force'] for row in data])
            tail = q[len(q) // 2:]
            widths = tail[:, :, 0] - tail[:, :, 1]
            summary = dict(duration_s=steps * params.dt, end_q=q[-1].tolist(),
                           maximum_coupling_error_m=float(np.max(np.abs(q.sum(axis=-1)))),
                           maximum_motor_force_N=float(np.max(np.abs(motor))),
                           maximum_motor_balance_error_N=float(np.max(np.abs(motor.sum(axis=-1)))),
                           tail_width_mean_m=widths.mean(axis=0).tolist(),
                           tail_width_peak_to_peak_m=np.ptp(widths, axis=0).tolist(),
                           tail_max_width_error_m=np.max(np.abs(widths - target.cpu().numpy()), axis=0).tolist(),
                           finger_contact_end=data[-1]['finger_contact'],
                           base_contact_end=data[-1]['base_contact'],
                           object_start=data[0]['object_position'], object_end=data[-1]['object_position'])
            report['stages'][name] = summary
            check(name + '/finite', np.isfinite(q).all() and np.isfinite(motor).all())
            check(name + '/coupling', summary['maximum_coupling_error_m'] < .0002,
                  maximum_error_mm=1000 * summary['maximum_coupling_error_m'])
            check(name + '/single_force', summary['maximum_motor_force_N'] <= limit + 1e-5
                  and summary['maximum_motor_balance_error_N'] < 1e-6,
                  maximum_motor_force_N=summary['maximum_motor_force_N'])
            return data, summary

        refresh()
        for name, width in [('empty_closed', 0.), ('empty_half', .05), ('empty_open', .1), ('return_half', .05)]:
            target.fill_(width)
            _, metrics = stage(name, 160)
            error = max(metrics['tail_max_width_error_m'][:2])
            check(name + '/tracking', error < .001, maximum_error_mm=1000 * error)

        # A force acts on finger 1 only. With motor disabled, movement of the
        # other finger can only come from the native mechanical coupling.
        refresh()
        before = dofs[2, :, 0][ids].cpu().numpy().copy()
        motor_enabled[2] = False
        _, metrics = stage('passive_asymmetric_force', 20, asymmetric_load=.1)
        after = np.asarray(metrics['end_q'][2])
        delta = after - before
        check('passive_load_transmission', delta[0] > .001 and delta[1] < -.001
              and abs(delta.sum()) < .0002,
              finger_displacements_mm=(1000 * delta).tolist(), applied_finger_forces_N=[.1, 0.])
        motor_enabled[2] = True
        stage('recover_half', 160)

        target.fill_(.1)
        stage('open_for_contact', 160)
        refresh()
        # Stop contacts only the negative-Y finger. The positive-Y finger has
        # no obstacle; it must stop because the transmission couples both.
        # Actual sugar box is oriented with its thin edge between the fingers.
        roots[obj_ids[4].long(), :3] = roots.new_tensor([.112 - .00025, .0002795, .6 - .0003995])
        roots[obj_ids[4].long(), 3:7] = roots.new_tensor([-.5, -.5, -.5, .5])
        roots[obj_ids[4].long(), 7:] = 0.
        gym.set_actor_root_state_tensor_indexed(sim, gymtorch.unwrap_tensor(roots),
                                               gymtorch.unwrap_tensor(obj_ids[4:5]), 1)
        target[3:] = 0.
        data, metrics = stage('close_contact_supported', 200)
        tail = data[len(data) // 2:]
        contact = np.asarray([row['finger_contact'][3] for row in tail])
        blocked_q = np.asarray(metrics['end_q'][3])
        check('one_sided_obstruction_couples_free_finger', blocked_q[0] > .005 and blocked_q[1] < -.005
              and contact[:, 0].mean() > .2 and contact[:, 1].mean() < .02,
              final_q_m=blocked_q.tolist(), mean_finger_contact_N=contact.mean(axis=0).tolist())
        check('sugar_contacts_only_fingers', min(metrics['finger_contact_end'][4]) > .2
              and metrics['base_contact_end'][4] < .02,
              finger_contact_N=metrics['finger_contact_end'][4], base_contact_N=metrics['base_contact_end'][4])
        reference_z = metrics['object_end'][4][2]
        for gravity in (1., 2.):
            _, metrics = stage('sugar_hold_%dg' % gravity, 240, sugar_gravity=gravity)
            drop = reference_z - metrics['object_end'][4][2]
            check('sugar_hold_%dg/no_drop' % gravity, abs(drop) < .005, vertical_displacement_m=-drop)

        # Reopen while releasing the external load: gravity must drop the box,
        # proving the fixture is not holding it via a hidden pose overwrite.
        target[3:] = .1
        _, metrics = stage('release', 200, sugar_gravity=1.)
        drop = reference_z - metrics['object_end'][4][2]
        check('release_drops_object', drop > .1, drop_m=drop)
        report['passed'] = all(item['passed'] for item in report['checks'])
    except Exception as error:
        report['error'] = '%s: %s' % (type(error).__name__, error)
        raise
    finally:
        (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
        (args.output / 'trace.json').write_text(json.dumps(trace) + '\n')
        gym.destroy_sim(sim)
    if not report['passed']:
        raise AssertionError('Gripper acceptance failed; see ' + str(args.output / 'summary.json'))
    print('All gripper acceptance checks passed: ' + str(args.output / 'summary.json'), flush=True)


if __name__ == '__main__':
    main()
