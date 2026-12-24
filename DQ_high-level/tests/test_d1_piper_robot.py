"""Validate the D1/Piper assets, physical gripper coordinates, and TCP contract."""

import math
from pathlib import Path
import struct
import unittest
import xml.etree.ElementTree as ET

from utils.d1_piper_robot import (ASSET_PATH, DOF_NAMES, arm_forward_kinematics,
                                 gripper_joint_targets, load_d1_piper_spec)


class D1PiperAssetTests(unittest.TestCase):
    def setUp(self):
        self.spec = load_d1_piper_spec()
        self.root = ET.parse(ASSET_PATH).getroot()

    def test_mesh_dependencies_are_local_complete_and_only_required_meshes_copied(self):
        referenced = {mesh.get('filename') for mesh in self.root.findall('.//mesh')}
        self.assertEqual(len(referenced), 22)
        for name in referenced:
            path = (ASSET_PATH.parent / name).resolve()
            self.assertIn(ASSET_PATH.parent.resolve(), path.parents)
            self.assertTrue(path.is_file(), name)
        copied = {str(path.relative_to(ASSET_PATH.parent))
                  for path in ASSET_PATH.parent.rglob('*')
                  if path.suffix.lower() in ('.stl', '.dae')}
        self.assertEqual(referenced, copied)
        self.assertFalse(list(ASSET_PATH.parent.rglob('*.usd')))

    def test_piper_visuals_use_baked_meshes_and_explicit_shell_colors(self):
        white_links = {'piper_base_link', 'link2', 'link3', 'gripper_base'}
        names = white_links | {'link1', 'link4', 'link5', 'link6', 'flange_link',
                               'gripper_link1', 'gripper_link2'}
        for name in names:
            link = self.root.find("link[@name='%s']" % name)
            visual = link.find('visual')
            filename = visual.find('geometry/mesh').get('filename')
            self.assertTrue(filename.endswith('.stl'), name)
            self.assertNotIn('/dae/', filename)
            # The existing link-local STL already bakes the Collada node transforms.
            self.assertEqual(filename, link.find('collision/geometry/mesh').get('filename'))
            self.assertEqual(visual.find('origin').attrib, link.find('collision/origin').attrib)
            color = tuple(float(x) for x in visual.find('material/color').get('rgba').split())
            expected = (0.92, 0.92, 0.92, 1.) if name in white_links else (0.117647,) * 3 + (1.,)
            self.assertEqual(color, expected, name)

    def test_24_physical_dofs_keep_both_fingers_and_fix_the_virtual_helper(self):
        actual = tuple(j.get('name') for j in self.root.findall('joint') if j.get('type') != 'fixed')
        self.assertEqual(actual, DOF_NAMES)
        self.assertEqual((self.spec.num_leg_dofs, self.spec.num_arm_dofs,
                          self.spec.num_gripper_dofs), (16, 6, 2))
        self.assertFalse(self.root.findall('.//mimic'))
        helper = self.root.find("joint[@name='gripper']")
        self.assertEqual(helper.get('type'), 'fixed')
        self.assertIsNone(helper.find('limit'))
        self.assertNotIn('gripper', self.spec.dof_names)
        self.assertFalse(self.spec.collapse_fixed_joints)
        for joint in self.root.findall('joint'):
            if joint.get('type') == 'fixed':
                self.assertEqual(joint.get('dont_collapse'), 'true')

    def test_helper_frames_have_epsilon_mass_instead_of_importer_fallback_payloads(self):
        for name in ('base_link', 'imu_link', 'end_effector', 'gripper_link'):
            link = self.root.find("link[@name='%s']" % name)
            self.assertAlmostEqual(float(link.find('inertial/mass').get('value')), 1e-4)
            self.assertAlmostEqual(float(link.find('inertial/inertia').get('ixx')), 1e-8)
        self.assertIsNotNone(self.root.find("link[@name='end_effector']"))
        self.assertEqual(self.root.find("joint[@name='end_effector_joint']/origin").get('xyz'), '0.0 0 0.10')

    def test_named_field_mapping_does_not_assume_importer_dof_order(self):
        reversed_names = tuple(reversed(DOF_NAMES))
        self.assertEqual(self.spec.ordered('default_q', reversed_names), tuple(reversed(self.spec.default_q)))
        self.assertEqual(self.spec.joint_indices(reversed_names), tuple(reversed(range(24))))
        for names in (DOF_NAMES[:-1], DOF_NAMES[:-1] + (DOF_NAMES[0],)):
            with self.assertRaises(ValueError):
                self.spec.joint_indices(names)

    def test_actuator_values_and_reset_with_j4_damping_override(self):
        self.assertEqual(self.spec.default_q[16:22], (0., 1., -1.5, 0., .5, 0.))
        self.assertEqual(self.spec.default_q[9], 1.)  # Rear thigh differs from front.
        self.assertEqual(self.spec.effort[:4], (80., 80., 80., 12.))
        self.assertEqual(self.spec.stiffness[16:22], (80., 80., 80., 40., 25., 25.))
        self.assertEqual(self.spec.damping[16:22], (5., 5., 5., 3., 1.5, 1.5))
        self.assertEqual(self.spec.effort[16:22], (20., 20., 15., 10., 10., 10.))
        for q, lower, upper in zip(self.spec.default_q, self.spec.lower, self.spec.upper):
            self.assertLessEqual(lower, q)
            self.assertLessEqual(q, upper)

    def test_default_tcp_matches_independent_source_piper_kinematics_reference(self):
        # Reference evaluated with the original loco-mani PiperKinematics,
        # including its flange-to-end_effector +0.10 m fixed transform.
        expected = (.3019980410766249, 3.956242196370359e-9, .6432544658630296)
        for got, value in zip(self.spec.initial_ee_position, expected):
            self.assertAlmostEqual(got, value, places=12)
        position, rpy = arm_forward_kinematics((.3, .5, -.9, .2, .4, -.1))
        for got, value in zip(position, (.17722712558151316, .07029042267695615, .5123124649743158)):
            self.assertAlmostEqual(got, value, places=12)
        for invalid in ((0.,) * 5, (float('nan'),) + (0.,) * 5):
            with self.assertRaises(ValueError):
                arm_forward_kinematics(invalid)

    def test_gripper_targets_preserve_mimic_signs_limits_and_dq_opening_convention(self):
        self.assertEqual(gripper_joint_targets(-2.), self.spec.gripper_closed)
        self.assertEqual(gripper_joint_targets(2.), self.spec.gripper_open)
        for step in range(101):
            q = gripper_joint_targets(-1. + 2. * step / 100.)
            self.assertAlmostEqual(q[0] + q[1], 0.)
            self.assertAlmostEqual(q[0] - q[1], self.spec.gripper_max_width * step / 100.)
            for value, lo, hi in zip(q, self.spec.lower[-2:], self.spec.upper[-2:]):
                self.assertGreaterEqual(value, lo)
                self.assertLessEqual(value, hi)

    def test_gripper_has_one_aperture_drive_and_no_independent_finger_pd(self):
        self.assertEqual(self.spec.stiffness[-2:], (0., 0.))
        self.assertEqual(self.spec.damping[-2:], (0., 0.))
        self.assertEqual(self.spec.gripper_max_width, .1)
        self.assertEqual(self.spec.gripper_kp, 50.)
        self.assertEqual(self.spec.gripper_kd, 1.5)
        self.assertEqual(self.spec.gripper_effort, 40.)
        self.assertEqual(self.spec.tendon_stiffness, 100000.)
        self.assertEqual(self.spec.tendon_damping, 100.)

    def test_piper_candidate_calibration_preserves_approach_and_matches_finger_closing_axis(self):
        correction = self.spec.grasp_rotation_correction
        # Piper tool +Z is raw candidate +Z approach; Piper +Y is raw +X closing.
        self.assertEqual(tuple(row[2] for row in correction), (0., 0., 1.))
        self.assertEqual(tuple(row[1] for row in correction), (1., 0., 0.))
        x, y, z = (tuple(row[i] for row in correction) for i in range(3))
        cross = (x[1]*y[2]-x[2]*y[1], x[2]*y[0]-x[0]*y[2], x[0]*y[1]-x[1]*y[0])
        self.assertEqual(cross, z)
        # The first finger's local +Z axis becomes tool -Y via Rx(+pi/2).
        joint = self.root.find("joint[@name='gripper_joint1']")
        angle = float(joint.find('origin').get('rpy').split()[0])
        self.assertAlmostEqual(math.sin(angle), 1., places=12)
        self.assertAlmostEqual(math.cos(angle), 0., places=6)

    def test_tcp_is_inside_finger_collision_mesh_grasp_region(self):
        # Finger origin: flange +0.0045 +0.138 m. Rx(+pi/2) maps mesh Y to tool Z.
        for name in ('gripper_link1', 'gripper_link2'):
            path = ASSET_PATH.parent / 'piper_l' / 'meshes' / (name + '.stl')
            data = path.read_bytes()
            count = struct.unpack_from('<I', data, 80)[0]
            self.assertEqual(len(data), 84 + 50 * count)
            local_y = [struct.unpack_from('<fff', data, 84+i*50+12+j*12)[1]
                       for i in range(count) for j in range(3)]
            self.assertLess(.1425 + min(local_y), .10)
            self.assertGreater(.1425 + max(local_y), .10)


if __name__ == '__main__':
    unittest.main()
