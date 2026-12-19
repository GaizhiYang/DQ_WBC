"""CPU checks for the Level02 object-to-Piper grasp convention."""
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.piper_mesh import _clearance, _intersections, generate
from utils.config import load_cfg
from utils.conveyor import conveyor_objects


class PiperMeshTests(unittest.TestCase):
    def test_real_jaw_sweeps(self):
        # Raw-frame x is the jaw axis, +z points at the fingertips. For a
        # 40 mm grasp, x=21 mm is intended pad contact. x=40 mm obstructs
        # closure, x=52 mm obstructs approach. A central rear point hits the palm.
        def hits(point):
            return _intersections(np.array([point]), np.zeros((1, 3)), np.eye(3)[None], np.array([0.04]))[
                0
            ].tolist()

        for sign in (-1.0, 1.0):
            self.assertEqual(hits([sign * 0.021, 0.0, 0.015]), [0, 0])
            self.assertEqual(hits([sign * 0.040, 0.0, 0.015]), [0, 1])
            self.assertGreater(hits([sign * 0.052, 0.0, 0.015])[0], 0)
        self.assertGreater(hits([0.0, 0.0, -0.08])[0], 0)
        self.assertEqual(hits([0.0, 0.0, 0.08]), [0, 0])

    def test_open_gripper_clearance(self):
        down = np.diag([1.0, -1.0, -1.0])
        at_table = _clearance(down[None], np.array([[0.0, 0.0, 0.0425]]))
        np.testing.assert_allclose(at_table, 0.0, atol=1e-5)

    def test_drill_is_world_down_and_keeps_asset_frame(self):
        config = Path(__file__).resolve().parents[1] / 'data/cfg/DQ_teacher_d1_piper_shapes26.yaml'
        assets = load_cfg(str(config))['env']['asset']['asset_multi']
        name = 'power_drill'
        result = generate(name, assets[name])
        entry = conveyor_objects(assets)[name]
        rot = Rotation.from_quat(entry['orientation']).as_matrix()
        poses = result['poses']
        R = rot @ poses[:, :3, :3]
        p = poses[:, :3, 3] @ rot.T + [0.0, 0.0, entry['height']]
        self.assertTrue((R[:, 2, 2] < 0).all())
        np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-6)
        np.testing.assert_allclose(_clearance(R, p), result['table_clearance'], atol=1e-6)
        valid = result['collision_free']
        self.assertGreaterEqual(len(np.unique(poses[valid], axis=0)), 30)
        self.assertTrue((result['table_clearance'][valid] > 0.001).all())
        self.assertTrue((result['approach_hits'][valid] == 0).all())
        self.assertTrue((result['closure_hits'][valid] == 0).all())


if __name__ == '__main__':
    unittest.main()
