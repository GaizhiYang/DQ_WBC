"""CPU checks against the source teacher's actual randomization draws."""

import ast
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from utils.d1_piper_asset import read_urdf_body_properties
from utils.d1_piper_robot import ASSET_PATH, load_d1_piper_spec
from utils.reference_baseline import randomize_chassis_properties, reference_gripper_opening


REFERENCE = Path(os.environ.get('DQ_REFERENCE_REPO', '/root/gpufree-data/DQ_WBC')) / 'DQ_high-level/envs/b1z1_base.py'
D1_SOURCE = Path(__file__).resolve().parents[1] / 'envs/d1_piper_pickmulti.py'


class Vec3(SimpleNamespace):
    def __init__(self, x=0., y=0., z=0.):
        super().__init__(x=float(x), y=float(y), z=float(z))

    def __iadd__(self, other):
        for axis in 'xyz':
            setattr(self, axis, getattr(self, axis) + getattr(other, axis))
        return self


def vector(value):
    return np.array([getattr(value, axis) for axis in 'xyz'])


def inertia(value):
    return np.array([vector(getattr(value, axis)) for axis in 'xyz'])


def method_node(path, class_name, name):
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == class_name)
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)


def compile_method(node, namespace):
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<source method>', 'exec'), namespace)
    return namespace[node.name]


def chassis_fixture():
    spec = load_d1_piper_spec()
    source = read_urdf_body_properties(ASSET_PATH)
    # Deliberately reverse the body order: randomization must locate names,
    # not transplant B1's hardcoded body index onto another articulation.
    names = list(reversed(source))
    props = []
    for name in names:
        mass, com, tensor = source[name]
        props.append(SimpleNamespace(mass=mass, com=Vec3(*com), inertia=SimpleNamespace(
            **{axis: Vec3(*row) for axis, row in zip('xyz', tensor)})))
    return props, names, source, spec.chassis_body_links


class ReferenceChassisRandomizationTests(unittest.TestCase):
    @unittest.skipUnless(REFERENCE.exists(), 'external reference checkout is not available')
    def test_payload_com_and_numpy_rng_match_source_over_sequential_environments(self):
        source_method = compile_method(
            method_node(REFERENCE, 'B1Z1Base', '_process_rigid_body_props'),
            {'np': np, 'gymapi': SimpleNamespace(Vec3=Vec3)})
        for seed in (0, 44, 1234):
            with self.subTest(seed=seed):
                props, names, source, chassis = chassis_fixture()
                nominal_mass = sum(source[name][0] for name in chassis)
                expected = []
                np.random.seed(seed)
                for env_id in range(17):
                    trunk = SimpleNamespace(mass=nominal_mass, com=Vec3())
                    source_method(None, [None, trunk], env_id)
                    expected.append((trunk.mass - nominal_mass, vector(trunk.com)))
                expected_rng = np.random.get_state()

                np.random.seed(seed)
                for payload, displacement in expected:
                    result = randomize_chassis_properties(deepcopy(props), names, source, chassis)
                    self.assertAlmostEqual(result['payload'], payload, places=13)
                    np.testing.assert_array_equal(result['com_offset'], displacement)
                actual_rng = np.random.get_state()
                self.assertEqual(actual_rng[0], expected_rng[0])
                np.testing.assert_array_equal(actual_rng[1], expected_rng[1])
                self.assertEqual(actual_rng[2:], expected_rng[2:])

    def test_total_payload_combined_com_and_all_inertias_preserve_physical_mapping(self):
        props, names, source, chassis = chassis_fixture()
        original = deepcopy(props)
        source_before = deepcopy(source)
        np.random.seed(44)
        result = randomize_chassis_properties(props, names, source, chassis)
        ids = [names.index(name) for name in chassis]
        before_mass = np.array([original[index].mass for index in ids])
        after_mass = np.array([props[index].mass for index in ids])
        self.assertAlmostEqual(after_mass.sum() - before_mass.sum(), result['payload'])
        np.testing.assert_allclose(after_mass / after_mass.sum(), before_mass / before_mass.sum())

        # Arbitrary fixed translations of the two chassis frames must cancel
        # when checking the aggregate COM displacement.
        origins = np.array([[.2, 0., .03], [-.2, 0., -.01]])
        before_com = np.array([vector(original[index].com) for index in ids]) + origins
        after_com = np.array([vector(props[index].com) for index in ids]) + origins
        before_center = (before_mass[:, None] * before_com).sum(0) / before_mass.sum()
        after_center = (after_mass[:, None] * after_com).sum(0) / after_mass.sum()
        np.testing.assert_allclose(after_center - before_center, result['com_offset'], atol=1e-15)

        for index, name in enumerate(names):
            with self.subTest(body=name):
                if name in chassis:
                    scale = props[index].mass / original[index].mass
                    np.testing.assert_allclose(inertia(props[index].inertia),
                                               inertia(original[index].inertia) * scale)
                    np.testing.assert_allclose(vector(props[index].com) - vector(original[index].com),
                                               result['com_offset'])
                else:
                    self.assertEqual(props[index].mass, original[index].mass)
                    np.testing.assert_array_equal(vector(props[index].com), vector(original[index].com))
                    np.testing.assert_array_equal(inertia(props[index].inertia), inertia(original[index].inertia))
                self.assertEqual(source[name][0], source_before[name][0])
                np.testing.assert_array_equal(source[name][1], source_before[name][1])
                np.testing.assert_array_equal(source[name][2], source_before[name][2])


class ReferenceGripperRandomizationTests(unittest.TestCase):
    @unittest.skipUnless(REFERENCE.exists(), 'external reference checkout is not available')
    def test_normalized_aperture_and_torch_rng_match_original_reset_statement(self):
        reset = method_node(REFERENCE, 'B1Z1Base', '_reset_actors')
        # Execute the source assignment itself, including its in-place float32
        # arithmetic; don't reproduce the new helper as the test oracle.
        draw = next(n for n in reset.body if isinstance(n, ast.AugAssign)
                    and isinstance(n.target, ast.Subscript)
                    and isinstance(n.target.value, ast.Attribute)
                    and n.target.value.attr == 'dof_pos_gripper')
        source_draw = compile(ast.Module(body=[draw], type_ignores=[]), str(REFERENCE), 'exec')
        for count in (0, 1, 4096):
            with self.subTest(count=count):
                env = SimpleNamespace(dof_pos_gripper=torch.full((count, 1), -1.57),
                                      num_gripper_joints=1, device='cpu')
                torch.manual_seed(44)
                exec(source_draw, {'self': env, 'env_ids': torch.arange(count),
                                   'torch_rand_float': lambda lower, upper, shape, device:
                                   (upper - lower) * torch.rand(*shape, device=device) + lower})
                expected = (-env.dof_pos_gripper / (np.pi / 2)).clamp(0., 1.)
                expected_rng = torch.get_rng_state().clone()
                torch.manual_seed(44)
                actual = reference_gripper_opening(count, 'cpu')
                torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
                torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0., atol=0.)
                self.assertEqual(actual.shape, (count, 1))
                self.assertTrue(((actual >= 0.) & (actual <= 1.)).all().item())
                if count == 4096:
                    # Beyond-open source samples accumulate at the physical stop;
                    # the remaining samples span roughly 68% to 100% opening.
                    stopped = (actual == 1.).float().mean().item()
                    self.assertGreater(stopped, .45)
                    self.assertLess(stopped, .55)
                    self.assertGreaterEqual(actual.min().item(), 1.07 / (np.pi / 2))
                    self.assertLess(actual.min().item(), .69)

    def test_coupled_reset_changes_only_requested_fingers_and_obeys_urdf_limits(self):
        method = compile_method(method_node(D1_SOURCE, 'D1PiperPickMulti',
                                            '_randomize_coupled_gripper_reset'), {})
        spec = load_d1_piper_spec()
        q = torch.arange(8 * 24, dtype=torch.float32).reshape(8, 24) / 1000
        original = q.clone()
        env = SimpleNamespace(_dof_pos=q, device='cpu', finger_ids=torch.tensor([22, 23]),
                              robot_spec=spec)
        ids = torch.tensor([3, 0, 7])
        torch.manual_seed(44)
        expected_opening = reference_gripper_opening(len(ids), 'cpu')
        torch.manual_seed(44)
        method(env, ids)
        fingers = q[ids[:, None], env.finger_ids]
        torch.testing.assert_close(fingers, expected_opening * torch.tensor(spec.gripper_open))
        torch.testing.assert_close(fingers.sum(-1), torch.zeros(len(ids)), rtol=0., atol=0.)
        self.assertTrue((fingers >= torch.tensor(spec.lower[-2:])).all().item())
        self.assertTrue((fingers <= torch.tensor(spec.upper[-2:])).all().item())
        untouched = torch.ones_like(q, dtype=torch.bool)
        untouched[ids[:, None], env.finger_ids] = False
        torch.testing.assert_close(q[untouched], original[untouched], rtol=0., atol=0.)


if __name__ == '__main__':
    unittest.main()
