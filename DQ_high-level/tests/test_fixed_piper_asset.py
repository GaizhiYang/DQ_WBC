"""Check the tabletop arm without importing Isaac Gym."""
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from utils.d1_piper_asset import (ensure_mjcf_asset, generate_mjcf, read_urdf_body_properties,
                                 validate_mjcf_source)
from utils.d1_piper_ik import PiperIK
from utils.d1_piper_robot import (ASSET_PATH, arm_forward_kinematics, load_d1_piper_spec,
                                 load_fixed_piper_spec)


class FixedPiperTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_fixed_piper_spec()
        self.asset = ASSET_PATH.parent.parent / self.spec.asset_file

    def test_export_and_runtime_asset_contain_only_the_piper_subtree_and_tendon(self):
        mobile = ET.parse(ASSET_PATH.with_suffix(".xml"))
        subtree = mobile.find(".//body[@name='piper_base_link']")
        names = [body.get("name") for body in subtree.iter("body")]
        self.assertTrue(set(names).issubset(read_urdf_body_properties(ASSET_PATH)))
        with tempfile.TemporaryDirectory() as directory:
            generated = generate_mjcf(ASSET_PATH, Path(directory) / self.asset.name, fixed_piper=True)
            for asset in (generated, self.asset):
                self.assertTrue(validate_mjcf_source(asset, ASSET_PATH))
                root = ET.parse(asset)
                self.assertEqual([b.get("name") for b in root.iter("body")], names)
                mount = root.find("worldbody/body")
                self.assertEqual(mount.get("name"), self.spec.base_link)
                self.assertEqual(mount.get("pos"), "0 0 0")
                self.assertEqual(mount.get("quat"), "1 0 0 0")
                self.assertEqual(tuple(j.get("name") for j in mount.iter("joint")), self.spec.dof_names)
                meshes = root.findall("asset/mesh")
                self.assertEqual(len(meshes), 11)
                for mesh in meshes:
                    path = (asset.parent / mesh.get("file")).resolve()
                    self.assertEqual(path.parent, ASSET_PATH.parent / "piper_l" / "meshes")
                    self.assertTrue(path.is_file())

    def test_regeneration_and_validation_preserve_the_fixed_mount(self):
        with tempfile.TemporaryDirectory() as directory:
            path = ensure_mjcf_asset(ASSET_PATH, Path(directory) / self.asset.name)
            self.assertTrue(validate_mjcf_source(path))
            for wrong in (ASSET_PATH.with_suffix(".xml").read_text(),
                          self.asset.read_text().replace('pos="0 0 0"', 'pos=".2 0 .09"', 1)):
                path.write_text(wrong)
                with self.assertRaisesRegex(ValueError, "--fixed-piper"):
                    validate_mjcf_source(path)

    def test_arm_only_joint_map_preserves_actuators_and_initializes_open(self):
        spec, mobile = self.spec, load_d1_piper_spec()
        self.assertEqual((spec.num_leg_dofs, spec.num_arm_dofs, spec.num_gripper_dofs), (0, 6, 2))
        self.assertEqual(spec.dof_names, mobile.arm_joint_names + mobile.gripper_joint_names)
        self.assertEqual(spec.arm_base_position, (0., 0., 0.))
        self.assertEqual(spec.default_q[-2:], spec.gripper_open)
        for field in ("lower", "upper", "velocity", "effort", "armature", "stiffness",
                      "damping", "gym_friction_coefficient", "source_static_friction_effort"):
            self.assertEqual(spec.ordered(field, spec.dof_names[::-1]), getattr(mobile, field)[-8:][::-1])
        for q, lower, upper in zip(spec.default_q, spec.lower, spec.upper):
            self.assertTrue(lower <= q <= upper)
        np.testing.assert_allclose(spec.initial_ee_position, (.42, 0., .42), atol=1e-6)
        np.testing.assert_allclose(Rotation.from_euler("xyz", spec.initial_ee_rpy).as_matrix(),
                                   Rotation.from_euler("y", 150, degrees=True).as_matrix(), atol=1e-6)

    def test_legacy_start_preserves_checkpoint_pose(self):
        legacy = load_fixed_piper_spec(raised_start=False)
        np.testing.assert_allclose(legacy.initial_ee_position, (.42, 0., .34), atol=1e-6)
        np.testing.assert_allclose(Rotation.from_euler("xyz", legacy.initial_ee_rpy).as_matrix(),
                                   Rotation.from_euler("y", 160, degrees=True).as_matrix(), atol=1e-6)
        self.assertEqual(legacy.default_q[-2:], self.spec.gripper_open)

    def test_reset_goal_preserves_joint_pose_and_limit_margin(self):
        ik = PiperIK(dtype=torch.float64)
        start = torch.tensor([self.spec.default_q[:6]], dtype=torch.float64)
        target = start.new_tensor([self.spec.initial_ee_position])
        quat = Rotation.from_euler("xyz", self.spec.initial_ee_rpy).as_quat()
        solved = ik.solve(target, start.new_tensor(quat).unsqueeze(0), start)
        torch.testing.assert_close(solved, start, rtol=0., atol=1e-6)
        margin = torch.minimum(start - ik.lower, ik.upper - start)
        self.assertGreater(margin.min().item(), np.deg2rad(10.))

    def test_vertical_grasp_reaches_the_belt_from_the_reset_posture(self):
        ik = PiperIK(dtype=torch.float64)
        # The fingertip extends 42.5 mm along tool Z beyond the TCP.
        targets = torch.tensor([[.42, y, .0425] for y in (-.2, 0., .2)], dtype=torch.float64)
        orientation = targets.new_tensor([0., 1., 0., 0.]).expand(len(targets), -1)
        start = targets.new_tensor(self.spec.default_q[:6]).expand(len(targets), -1)
        solutions = ik.solve(targets, orientation, start)
        self.assertTrue(((solutions >= ik.lower) & (solutions <= ik.upper)).all())
        for row, target in zip(solutions.tolist(), targets.tolist()):
            pos, rpy = arm_forward_kinematics(row)
            np.testing.assert_allclose(pos, target, atol=1e-6)
            np.testing.assert_allclose(Rotation.from_euler("xyz", rpy).as_matrix(),
                                       np.diag([-1., 1., -1.]), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
