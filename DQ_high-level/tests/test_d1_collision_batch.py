"""Batched chassis detection must retain the eight-box contact decisions."""

import unittest

import torch

from test_d1_table_chassis_collision import environment
from test_sgs_env import quat_apply, quat_mul
from utils.table_collision import conveyor_chassis_contact, table_chassis_contact


def resized_environment(count):
    env = environment()
    for name in ("_table_root_states", "_rigid_body_pos", "_rigid_body_rot", "_contact_forces"):
        value = getattr(env, name)
        repeats = ((count + value.shape[0] - 1) // value.shape[0],) + (1,) * (value.ndim - 1)
        setattr(env, name, value.repeat(repeats)[:count].clone())
    env.num_envs = count
    env._init_table_chassis_collision()
    return env


def eight_box_reference(env):
    """Previous production loop, independent of the new batching/index caches."""
    result = env.table_chassis_collision.clone()
    for body, offset, rotation, half in env._d1_chassis_boxes:
        body_rotation = env._rigid_body_rot[:, body]
        center = env._rigid_body_pos[:, body] + quat_apply(
            body_rotation, offset.expand(env.num_envs, -1))
        orientation = quat_mul(body_rotation, rotation.expand(env.num_envs, -1))
        result |= table_chassis_contact(
            center, orientation, half,
            env._table_root_states[:, :3], env._table_root_states[:, 3:7],
            env._table_half_extents, env._contact_forces[:, body],
            env._table_chassis_rest_offset)
    return result


def conveyor_reference(centers, orientations, half, walls, wall_half, forces, rest):
    """Use the original general-purpose OBB test on every possible pair."""
    result = torch.zeros(centers.size(0), dtype=torch.bool)
    aligned = centers.new_tensor([0., 0., 0., 1.]).expand(centers.size(0), -1)
    for box in range(centers.size(1)):
        for wall in range(walls.size(1)):
            result |= table_chassis_contact(
                centers[:, box], orientations[:, box], half[box],
                walls[:, wall], aligned, wall_half[wall], forces[:, box], rest)
    return result


class ConveyorCollisionTests(unittest.TestCase):
    def walls(self, n):
        centers = torch.tensor([[-.225, 0., 0.], [.225, 0., 0.]]).repeat(n, 1, 1)
        centers[..., 2] = torch.linspace(.0, .3, n)[:, None]
        half = torch.tensor([[.025, 2., .3], [.025, 2., .3]])
        return centers, half

    def test_random_poses_match_all_16_pairs(self):
        n = 1024
        rng = torch.Generator().manual_seed(607)
        walls, wall_half = self.walls(n)
        centers = torch.randn(n, 1, 3, generator=rng) * torch.tensor([.39, 1.7, .42])
        centers = centers + .09 * torch.randn(n, 8, 3, generator=rng)
        rotations = torch.randn(n, 8, 4, generator=rng)
        rotations /= rotations.norm(dim=-1, keepdim=True)
        half = environment()._d1_chassis_half_extents
        forces = torch.randn(n, 8, 3, generator=rng)
        forces[::2] = 0.
        args = (centers, rotations, half, walls, wall_half, forces, .0007)
        reference = conveyor_reference(*args)
        self.assertTrue(reference.any() and not reference.all())
        torch.testing.assert_close(conveyor_chassis_contact(*args), reference)

    def test_task_latches_only_wall_hits_even_when_belt_is_nearby(self):
        env = environment()
        env._update_table_chassis_collision.__func__.__globals__.update(
            conveyor_chassis_contact=conveyor_chassis_contact)
        walls, env._wall_half_extents = self.walls(env.num_envs)
        env._wall_centers = walls
        # Position the front panel at a wall, just outside it, centered in
        # the opening (overlapping the belt), and beyond the open end.
        env._rigid_body_pos[..., 0] = -2.
        front = env.body_names_to_idx["F_face_link"]
        env._rigid_body_pos[:, front] = torch.tensor([
            [-.251, 0., .15], [-.265, 0., .15], [0., 0., .15], [0., 2.1, .15]])
        env._table_root_states[:, :3] = torch.tensor([0., 0., .15])
        env._update_table_chassis_collision()
        self.assertEqual(env.table_chassis_collision.tolist(), [True, False, False, False])
        env._rigid_body_pos[:, front, 0] = -2.
        env._update_table_chassis_collision()
        self.assertEqual(env.table_chassis_collision.tolist(), [True, False, False, False])

    def test_outer_faces_tolerances_and_open_center(self):
        # Each wall faces a different chassis box with a different roll about
        # the wall normal. Other boxes have force but stay in the empty center.
        gaps = torch.tensor([-.001, 0., .000009, .00002, .0015, .0015, .0022, .0028])
        force = torch.tensor([0., 0., 0., 0., .01, .011, 1., 1.])
        n = 2 * len(gaps) + 1
        walls, wall_half = self.walls(n)
        centers = torch.zeros(n, 8, 3)
        centers[:, :, 2] = .2
        rotations = torch.zeros(n, 8, 4)
        rotations[..., 3] = 1.
        half = torch.full((8, 3), .02)
        forces = torch.ones_like(centers)
        for wall in range(2):
            rows = slice(wall * len(gaps), (wall + 1) * len(gaps))
            box, axis = wall * 2 + 1, 0
            direction = -1. if wall % 2 == 0 else 1.
            centers[rows, box, axis] = (walls[rows, wall, axis] + direction *
                                        (wall_half[wall, axis] + half[box, axis] + gaps))
            angle = torch.tensor(wall * .29)
            rotations[rows, box, axis] = angle.sin()
            rotations[rows, box, 3] = angle.cos()
            forces[rows, box] = 0.
            forces[rows, box, axis] = force
        for rest in (0., .0005):
            args = (centers, rotations, half, walls, wall_half, forces, rest)
            expected = [True, True, True, False, False, True, rest > 0., False] * 2 + [False]
            self.assertEqual(conveyor_reference(*args).tolist(), expected)
            self.assertEqual(conveyor_chassis_contact(*args).tolist(), expected)


class D1CollisionBatchTests(unittest.TestCase):
    def test_random_body_and_table_poses_match_eight_box_reference(self):
        env = resized_environment(1024)
        generator = torch.Generator().manual_seed(149)
        # Distinct poses per environment/body expose environment-box flattening
        # mistakes that a single shared chassis orientation would conceal.
        env._rigid_body_pos[:] = torch.randn(env._rigid_body_pos.shape, generator=generator) * .35
        env._rigid_body_rot[:] = torch.randn(env._rigid_body_rot.shape, generator=generator)
        env._rigid_body_rot /= env._rigid_body_rot.norm(dim=-1, keepdim=True)
        env._table_root_states[:, :3] = torch.randn((env.num_envs, 3), generator=generator) * .3
        q = torch.randn((env.num_envs, 4), generator=generator)
        env._table_root_states[:, 3:7] = q / q.norm(dim=-1, keepdim=True)
        env._contact_forces[:] = torch.randn(env._contact_forces.shape, generator=generator)
        env._contact_forces[::2] = 0.
        expected = eight_box_reference(env)
        self.assertTrue(bool(expected.any()))
        self.assertTrue(bool((~expected).any()))
        env._update_table_chassis_collision()
        self.assertTrue(torch.equal(env.table_chassis_collision, expected))

    def test_near_contact_force_thresholds_and_geometry_tolerance_match(self):
        env = resized_environment(12)
        # The front face ends at x=.37975. The original four base boxes remain
        # clear for every case; only the front end panel may supply contact.
        gaps = torch.tensor([-.0001, 0., .000009, .00002, .0015, .0015,
                             .0015, .0015, .0022, .006, .001, .001])
        force = torch.tensor([0., 0., 0., 0., 0., .009, .01, .011, 1., 1., 0., 0.])
        env._table_root_states[:, :3] = torch.tensor([.47975, 0., .03])
        env._table_root_states[:, 0] += gaps
        face = env.body_names_to_idx["F_face_link"]
        env._contact_forces[:, face, 0] = force
        # Forces on another end panel or a wheel must not substitute for force
        # at the front face when it has a positive geometric gap.
        env._contact_forces[10, env.body_names_to_idx["R_face_link"], 0] = 100.
        env._contact_forces[11, env.body_names_to_idx["wheel_link"], 0] = 100.
        expected = eight_box_reference(env)
        self.assertEqual(expected.tolist(),
                         [True, True, True, False, False, False, False, True,
                          False, False, False, False])
        env._update_table_chassis_collision()
        self.assertTrue(torch.equal(env.table_chassis_collision, expected))

    def test_batch_reduction_preserves_latched_hits_per_environment(self):
        env = resized_environment(8)
        env._table_root_states[:, :3] = torch.tensor([3., 0., .03])
        env._table_root_states[1, 0] = .47965
        env._table_root_states[5, 0] = -.47965
        env.table_chassis_collision[3] = True
        expected = eight_box_reference(env)
        self.assertEqual(expected.tolist(), [False, True, False, True, False, True, False, False])
        env._update_table_chassis_collision()
        self.assertTrue(torch.equal(env.table_chassis_collision, expected))
        env._table_root_states[:, 0] = 3.
        env._update_table_chassis_collision()
        self.assertTrue(torch.equal(env.table_chassis_collision, expected))


if __name__ == "__main__":
    unittest.main()
