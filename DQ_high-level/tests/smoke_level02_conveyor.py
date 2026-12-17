"""GPU PhysX check for both side tables and both open ends, without PPO or a checkpoint.

Run with the Isaac Gym environment's Python: python tests/smoke_level02_conveyor.py
"""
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
            '--task', 'B1Z1PickMulti', '--object_name', 'rubiks_cube', '--num_envs', '4', '--seed', '44',
            '--rl_device', 'cuda:0', '--sim_device', 'cuda:0', '--motion_level', 'Level02', '--headless',
            '--control_freq', '8', '--roboinfo', '--no_velocity_obs', '--future_pose_obs',
            '--sgs_mode', 'disabled', '--no_tsil', '--experiment_dir', directory, '--wandb_name', 'belt'])
        env = trainer.env._env
        cube = env._cube_root_states
        ids = torch.arange(env.num_envs, device=env.device)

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
            assert cube.isfinite().all()

        try:
            trainer.env.reset()
            for reset in (ids, ids[:2]):
                env.reset_idx(reset)
                # The collision shapes must support cargo even after a partial reset.
                xy = env._wall_centers[ids, ids % 2, :2]
                resting_z = env.table_heights + env.init_height
                cube[:, :2] = xy
                cube[:, 2] = resting_z + .045
                cube[:, 7:] = 0.
                simulate(.65)
                torch.testing.assert_close(cube[:, :2], xy, atol=.003, rtol=0.)
                torch.testing.assert_close(cube[:, 2], resting_z, atol=.003, rtol=0.)

            env.reset_idx(ids)
            direction = (ids % 2) * 2 - 1
            speed = direction * env.vel_line_forward_y_level02.abs()
            edge = env.table_dims.y / 2
            env._conveyor_roots[:, 1] = -speed * env.sim_params.dt
            env._conveyor_roots[:, 8] = speed
            cube[:, 1] = direction * (edge - .25)
            cube[:, 8] = speed
            simulate(1.6)
            assert (direction * cube[:, 1] > edge).all(), 'cargo blocked at an end'
            assert (cube[:, 2] < env.table_heights - .10).all(), 'cargo failed to fall'

            # Approach both side tables facing inward. Keep the object clear
            # of the belt to isolate the robot's contacts during the test.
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
            cube[:, 2] += 1.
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
                assert not env.reset_buf.any(), 'side-table contact ended the episode'
                assert not env._contact_forces[:, env.table_idx].any(), 'chassis hit the moving belt'
            assert touched.all(), 'expected physical chassis contact on both sides'
            print('Level02 passed: both sides support cargo and allow chassis contact, both exits release cargo.')
        finally:
            env.gym.destroy_sim(env.sim)


if __name__ == '__main__':
    main()
