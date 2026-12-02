"""Preserve the URDF geometry/kinematics/inertia through native-tendon export."""
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from utils.d1_piper_asset import (DEFAULT_URDF, generate_mjcf,
                                  read_urdf_body_properties, validate_mjcf_source)


def numbers(text):
    return np.asarray([float(value) for value in text.split()])


def urdf_pose(origin):
    if origin is None:
        return np.zeros(3), np.eye(3)
    return (numbers(origin.get('xyz', '0 0 0')),
            Rotation.from_euler('xyz', numbers(origin.get('rpy', '0 0 0'))).as_matrix())


def mjcf_pose(element):
    q = numbers(element.get('quat', '1 0 0 0'))
    return numbers(element.get('pos', '0 0 0')), Rotation.from_quat(q[[1,2,3,0]]).as_matrix()


class D1NativeTendonAssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.output = Path(cls.directory.name) / 'd1.xml'
        generate_mjcf(DEFAULT_URDF, cls.output)
        cls.urdf = ET.parse(DEFAULT_URDF).getroot()
        cls.mjcf = ET.parse(cls.output).getroot()
        cls.bodies = {node.get('name'): node for node in cls.mjcf.findall('.//body')}

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def assert_pose_equal(self, original, converted):
        for source, target in zip(urdf_pose(original), mjcf_pose(converted)):
            np.testing.assert_allclose(source, target, atol=2e-11, rtol=0.)

    def test_every_link_joint_origin_axis_and_limit_survives_conversion(self):
        self.assertEqual(set(self.bodies), {node.get('name') for node in self.urdf.findall('link')})
        for joint in self.urdf.findall('joint'):
            body = self.bodies[joint.find('child').get('link')]
            self.assert_pose_equal(joint.find('origin'), body)
            target = body.find('joint')
            if joint.get('type') == 'fixed':
                self.assertIsNone(target)
            else:
                self.assertEqual(target.get('name'), joint.get('name'))
                self.assertEqual(target.get('type'), 'slide' if joint.get('type') == 'prismatic' else 'hinge')
                np.testing.assert_array_equal(numbers(target.get('axis')), numbers(joint.find('axis').get('xyz')))
                limit = joint.find('limit')
                np.testing.assert_array_equal(numbers(target.get('range')),
                                              [float(limit.get('lower')), float(limit.get('upper'))])

    def test_geometry_collision_masks_mesh_scale_and_visual_colors_are_preserved(self):
        meshes = {mesh.get('name'): mesh for mesh in self.mjcf.findall('asset/mesh')}
        count = 0
        for link in self.urdf.findall('link'):
            name, body = link.get('name'), self.bodies[link.get('name')]
            self.assertEqual(len(body.findall('geom')), len(link.findall('visual'))+len(link.findall('collision')))
            for kind in ('visual', 'collision'):
                for index, node in enumerate(link.findall(kind)):
                    target = body.find("geom[@name='%s_%s%d']" % (name, kind, index))
                    self.assert_pose_equal(node.find('origin'), target)
                    self.assertEqual(target.get('contype'), '0' if kind == 'visual' else '1')
                    self.assertEqual(target.get('conaffinity'), target.get('contype'))
                    geometry = node.find('geometry')[0]
                    self.assertEqual(target.get('type'), geometry.tag)
                    if geometry.tag == 'mesh':
                        mesh = meshes[target.get('mesh')]
                        self.assertEqual((self.output.parent / mesh.get('file')).resolve(),
                                         (DEFAULT_URDF.parent / geometry.get('filename')).resolve())
                        np.testing.assert_array_equal(numbers(mesh.get('scale')), numbers(geometry.get('scale', '1 1 1')))
                    elif geometry.tag == 'box':
                        np.testing.assert_allclose(numbers(target.get('size'))*2., numbers(geometry.get('size')), atol=1e-12)
                    elif geometry.tag == 'cylinder':
                        np.testing.assert_allclose(numbers(target.get('size')),
                                                   [float(geometry.get('radius')), float(geometry.get('length'))/2.], atol=1e-12)
                    if kind == 'collision':
                        self.assertEqual(float(target.get('rgba').split()[-1]), 0.)
                        count += 1
                    elif node.find('material/color') is not None:
                        np.testing.assert_array_equal(numbers(target.get('rgba')), numbers(node.find('material/color').get('rgba')))
        self.assertEqual(count, 31)

    def test_full_inertia_reconstructed_from_mjcf_matches_original_tensor(self):
        # Independent SciPy rotation oracle, including nonzero off-diagonals.
        for link in self.urdf.findall('link'):
            original = link.find('inertial')
            target = self.bodies[link.get('name')].find('inertial')
            matrix = original.find('inertia')
            full = np.array([[float(matrix.get('ixx')), float(matrix.get('ixy')), float(matrix.get('ixz'))],
                             [float(matrix.get('ixy')), float(matrix.get('iyy')), float(matrix.get('iyz'))],
                             [float(matrix.get('ixz')), float(matrix.get('iyz')), float(matrix.get('izz'))]])
            com, rotation = urdf_pose(original.find('origin'))
            full = rotation @ full @ rotation.T
            converted_com, principal_axes = mjcf_pose(target)
            reconstructed = principal_axes @ np.diag(numbers(target.get('diaginertia'))) @ principal_axes.T
            self.assertEqual(float(original.find('mass').get('value')), float(target.get('mass')))
            np.testing.assert_allclose(com, converted_com, atol=1e-12)
            np.testing.assert_allclose(full, reconstructed, atol=1e-12)
        self.assertIs(read_urdf_body_properties(DEFAULT_URDF), read_urdf_body_properties(DEFAULT_URDF))

    def test_stale_source_or_missing_coupling_cannot_pass_runtime_validation(self):
        self.assertTrue(validate_mjcf_source(self.output, DEFAULT_URDF))
        source_copy = Path(self.directory.name) / 'changed.urdf'
        source_copy.write_text(DEFAULT_URDF.read_text()+'\n<!-- changed -->\n')
        with self.assertRaisesRegex(ValueError, 'stale'):
            validate_mjcf_source(self.output, source_copy)
        broken = Path(self.directory.name) / 'broken.xml'
        broken.write_text(self.output.read_text().replace('coef="1"', 'coef="-1"', 1))
        with self.assertRaisesRegex(ValueError, 'incorrect native Piper tendon'):
            validate_mjcf_source(broken, DEFAULT_URDF)
        signature = self.output.read_text()
        signature = signature.replace('<tendon>', '<tendon_removed>').replace('</tendon>', '</tendon_removed>')
        broken.write_text(signature)
        with self.assertRaisesRegex(ValueError, 'incorrect native Piper tendon'):
            validate_mjcf_source(broken, DEFAULT_URDF)


if __name__ == '__main__':
    unittest.main()
