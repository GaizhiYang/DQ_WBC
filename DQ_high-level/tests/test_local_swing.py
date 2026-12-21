"""CPU geometry and PPO replay checks for the candidate-relative approach cone."""
import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from modules.hybrid_grasp import decode_grasp, limit_local_swing
from test_hybrid_grasp import LIMITS, models, states
from utils.config import HYBRID_GRASP_WIDE


LOCAL = dict(HYBRID_GRASP_WIDE, swingLimitDeg=15.)


def raw_rotation(rotation):
    """Invert Wide's radial tanh for known local rotations below 60 degrees."""
    vec = rotation.as_rotvec()
    angle = np.linalg.norm(vec, axis=-1, keepdims=True)
    return torch.from_numpy(vec / angle * np.arctanh(angle / math.radians(60.)))


class LocalSwingTests(unittest.TestCase):
    def test_mixed_swing_and_twist_preserve_azimuth_and_twist(self):
        axis = np.array([.6, -.8, 0.])
        angles = np.array([42., -37., 9., 0., 0.])
        twist = Rotation.from_euler('z', [31., -35., 32., 59., -59.], degrees=True)
        source = Rotation.from_rotvec(np.deg2rad(angles[:, None]) * axis) * twist
        expected = Rotation.from_rotvec(np.deg2rad(angles.clip(-15, 15)[:, None]) * axis) * twist
        q = torch.from_numpy(source.as_quat())
        for sign in (1, -1):
            out = limit_local_swing(sign * q, 15.)
            torch.testing.assert_close(out.norm(dim=1), torch.ones_like(out[:, 0]))
            torch.testing.assert_close(out[2:], sign * q[2:], rtol=0, atol=0)
            np.testing.assert_allclose(Rotation.from_quat(out.numpy()).as_matrix(),
                                       expected.as_matrix(), atol=1e-12)

    def test_cone_follows_each_candidate_in_both_directions_at_any_height(self):
        # Start at 40 degrees from down. Move toward and away from vertical by 45.
        yaw = Rotation.from_euler('z', [0., 90., 180., -38.], degrees=True)
        rest = yaw * Rotation.from_euler('x', 180., degrees=True)
        poses = rest * Rotation.from_euler('y', [40., 40., 0., 67.], degrees=True)
        rotation = torch.from_numpy(poses.as_matrix())
        position = torch.tensor([[.4, 0., z] for z in (-.17, .15, -.09, .08)], dtype=torch.float64)
        sample = torch.zeros(4, 10, dtype=position.dtype)
        sample[:, 3:6] = raw_rotation(Rotation.from_euler('y', [-45., 45., 45., -45.], degrees=True))
        sample[:, 6] = torch.tensor([-1., 0., 1., 2.])
        actions, center, target, point = decode_grasp(
            sample, position, rotation, position, rotation, torch.zeros(4, dtype=torch.bool), LOCAL, LIMITS)
        expected = rest * Rotation.from_euler('y', [25., 55., 15., 52.], degrees=True)
        np.testing.assert_allclose(target.numpy(), expected.as_matrix(), atol=1e-12)
        torch.testing.assert_close(center, position)
        retreat = .08 * sample[:, 6:7].sigmoid()
        torch.testing.assert_close(point, position - retreat * target[:, :, 2])
        error = point - position
        torch.testing.assert_close(actions[:, :3], error / error.abs().amax(1, keepdim=True).clamp_min(.02))

    def test_zero_switch_legacy_geometry_post_controls_and_free_jaw_twist(self):
        sample = torch.linspace(-1., 1., 30, dtype=torch.float64).view(3, 10)
        residual = Rotation.from_euler('xyz', [[45., 0., 20.], [0., 0., -55.], [0., -44., 12.]],
                                       degrees=True)
        sample[:, 3:6] = raw_rotation(residual)
        position = torch.zeros(3, 3, dtype=sample.dtype)
        rotation = torch.eye(3, dtype=sample.dtype).expand(3, -1, -1)
        args = sample, position, rotation, position, rotation, torch.tensor([False, False, True])
        legacy = dict(HYBRID_GRASP_WIDE)
        legacy.pop('swingLimitDeg', None)
        old = decode_grasp(*args, legacy, LIMITS)
        off = decode_grasp(*args, dict(legacy, swingLimitDeg=0.), LIMITS)
        torch.testing.assert_close(off, old, rtol=0, atol=0)
        np.testing.assert_allclose(off[2].numpy(), residual.as_matrix(), atol=1e-12)
        controls, center, target, _ = decode_grasp(*args, LOCAL, LIMITS)
        torch.testing.assert_close(center, old[1])
        torch.testing.assert_close(target[1], old[2][1])
        torch.testing.assert_close(controls[:, 6:], sample[:, 7:].tanh())
        torch.testing.assert_close(controls[2, :6], sample[2, :6].tanh())
        self.assertFalse(torch.allclose(controls[0], old[0][0]))

    def test_active_cone_replays_raw_ppo_sample_and_log_probability(self):
        torch.manual_seed(47)
        pi, _ = models(hybrid=LOCAL, tcp_x_down=True)
        pi.mode = torch.tensor([0, 7, pi.post_mode, 3])
        with torch.no_grad():
            pi.correction.weight.zero_()
            pi.correction.bias[3:6] = torch.tensor([2., 0., .5])
            x = pi._esra_scaler(states(4))
            action, logp, info = pi.act({'states': x})
        order = torch.tensor([2, 3, 1, 0])
        replay = {'states': x[order], 'taken_actions': info['packed'][order]}
        pi.clear()
        a, lp, _ = pi.act(replay)
        torch.testing.assert_close(a, action[order])
        torch.testing.assert_close(lp, logp[order])
        # The same samples without the cone give different pre-close poses but identical likelihoods.
        pi.hybrid_settings = dict(LOCAL, swingLimitDeg=0.)
        _, unbounded_lp, unclipped = pi.act(replay)
        torch.testing.assert_close(unbounded_lp, lp)
        self.assertFalse(torch.allclose(unclipped['target_rotation'][1:], info['target_rotation'][order][1:]))


if __name__ == '__main__':
    unittest.main()
