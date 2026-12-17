"""GPU PhysX check for lowered sides, flat power drills and open conveyor ends.

Run with the Isaac Gym environment's Python: python tests/smoke_level02_conveyor.py
"""
from math import sqrt
import os
from pathlib import Path
import sys
import tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0, str(root))
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH']
    from isaacgym import gymtorch  # Must precede torch.
    import torch
    from train_multistate_DQ_teacher import get_trainer

    with tempfile.TemporaryDirectory() as directory, torch.no_grad():
        trainer = get_trainer(argv=[
            '--cfg_file', 'data/cfg/DQ_teacher_d1_piper_shapes.yaml', '--robot_profile', 'd1_piper_l',
            '--task', 'B1Z1PickMulti', '--object_name', 'rubiks_cube,power_drill', '--num_envs', '8', '--seed', '44',
            '--rl_device', 'cuda:0', '--sim_device', 'cuda:0', '--motion_level', 'Level02', '--headless',
            '--control_freq', '8', '--roboinfo', '--no_velocity_obs', '--future_pose_obs',
            '--sgs_mode', 'disabled', '--no_tsil', '--experiment_dir', directory, '--wandb_name', 'belt'])
        env = trainer.env._env
        cargo = env._cube_root_states
        ids = torch.arange(env.num_envs, device=env.device)
        cubes, drills = ids[::2], ids[1::2]
        side = ids // 2 % 2  # each cube/drill pair shares a test direction

        def submit(actors):
            env._stage_conveyor()
            actors = torch.cat((env._conveyor_ids, actors.int()))
            env.gym.set_actor_root_state_tensor_indexed(
                env.sim, gymtorch.unwrap_tensor(env._root_states), gymtorch.unwrap_tensor(actors), len(actors))

        def simulate(seconds):
            # Submit cargo only on the first tick. Bypass episode termination
            # so the object can fall past the edge without an automatic reset.
            submit(env._cube_actor_ids)
            for tick in range(round(seconds / env.sim_params.dt)):
                if tick:
                    env.floating_table_control()
                env.gym.simulate(env.sim)
                env.gym.refresh_actor_root_state_tensor(env.sim)
            env.gym.refresh_dof_state_tensor(env.sim)
            assert cargo.isfinite().all()

        def check_flat_drills():
            # World yaw leaves the drill's local +Y axis pointing down.
            x, y, z, w = cargo[drills, 3:7].unbind(-1)
            assert (2 * (x * w + y * z) < -.98).all(), 'power drill lost its flat pose'

        try:
            trainer.env.reset()
            assert env.conveyor_cfg['tableDrop'] == .05
            flat = cargo.new_tensor([-sqrt(.5), 0., 0., sqrt(.5)])
            torch.testing.assert_close(env.init_quat[drills], flat.expand(len(drills), -1))
            torch.testing.assert_close(env.init_height[drills], cargo.new_full((len(drills),), .027043))
            for reset in (ids, ids[:4]):
                env.reset_idx(reset)
                check_flat_drills()
                top = env._wall_centers[:, :, 2] + env._wall_half_extents[:, 2]
                expected_top = env.table_heights - .05
                torch.testing.assert_close(top, expected_top[:, None].expand_as(top))
                # Drop cubes on both sides while the drills ride the moving belt.
                xy = env._wall_centers[cubes, side[cubes], :2]
                resting_z = expected_top[cubes] + env.init_height[cubes]
                cargo[cubes, :2] = xy
                cargo[cubes, 2] = resting_z + .045
                cargo[cubes, 7:] = 0.
                start_y = cargo[drills, 1]
                simulate(.65)
                torch.testing.assert_close(cargo[cubes, :2], xy, atol=.003, rtol=0.)
                torch.testing.assert_close(cargo[cubes, 2], resting_z, atol=.003, rtol=0.)
                check_flat_drills()
                torch.testing.assert_close(cargo[drills, 2], env.table_heights[drills] + env.init_height[drills],
                                           atol=.006, rtol=0.)
                torch.testing.assert_close(cargo[drills, 1] - start_y,
                                           env.vel_line_forward_y_level02[drills] * .65, atol=.02, rtol=0.)

            env.reset_idx(ids)
            direction = side * 2 - 1
            speed = direction * env.vel_line_forward_y_level02.abs()
            edge = env.table_dims.y / 2
            env._conveyor_roots[:, 1] = -speed * env.sim_params.dt
            env._conveyor_roots[:, 8] = speed
            cargo[:, 1] = direction * (edge - .25)
            cargo[:, 8] = speed
            simulate(1.6)
            assert (direction * cargo[:, 1] > edge).all(), 'cargo blocked at an end'
            assert (cargo[:, 2] < env.table_heights - .10).all(), 'cargo failed to fall'

            # Choose the tallest setting so both lowered sides reach the chassis.
            env.conveyor_cfg['minHeight'] = env.conveyor_cfg['maxHeight']
            env.reset_idx(ids)
            robot = env._robot_root_states
            outer_x = env._wall_centers[:, 1, 0] + env._wall_half_extents[1, 0]
            robot[:, 0] = direction * (outer_x + .395)
            robot[:, 1] = 0.
            robot[:, 2] = .45
            robot[:, 3:] = 0.
            robot[:, 5] = direction > 0
            robot[:, 6] = direction < 0
            robot[:, 7] = -.65 * direction
            cargo[:, 2] += 1.  # isolate robot contacts
            submit(torch.cat((env._robot_actor_ids, env._cube_actor_ids)))
            touched = torch.zeros_like(env.table_chassis_collision)
            for tick in range(18):
                if tick:
                    env.floating_table_control()
                env.gym.simulate(env.sim)
                env._refresh_sim_tensors()
                env.update_roboinfo()
                env.check_termination()
                force = env._contact_forces[:, env._d1_chassis_body_ids].norm(dim=-1)
                touched |= (force > .01).any(dim=1) & env.table_chassis_collision
                assert torch.equal(env._terminate_buf.bool(), env.table_chassis_collision)
                assert torch.equal(env.reset_buf.bool(), env.table_chassis_collision)
                assert not env._contact_forces[:, env.table_idx].any(), 'chassis hit the moving belt'
            assert touched.all(), 'expected physical chassis contact on both sides'
            env.reset_idx(ids)
            assert not env.table_chassis_collision.any(), 'reset did not clear chassis contact'
            print('Level02 passed. Drills ride flat, lowered sides support cubes, chassis contact '
                  'triggers reset, and both ends release cargo.')
        finally:
            env.gym.destroy_sim(env.sim)


if __name__ == '__main__':
    main()
