"""Batched chassis detection must retain the eight-box contact decisions."""

import unittest

import torch

from test_d1_table_chassis_collision import environment
from test_sgs_env import quat_apply, quat_mul
from utils.table_collision import table_chassis_contact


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
