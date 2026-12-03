"""Guard state/RNG compatibility when replacing masked clock updates."""

import ast
import inspect
import textwrap
import unittest
from types import MethodType

import torch

from utils.config import level03_motion_config
from utils.table_motion import RemoteCarDriver, RemoteCarMotion


F2 = dict(minSpeed=.15, linearAcceleration=2., yawAcceleration=3.6,
          driveDuration=[1.5, 3.], throttleUpdateTime=[.2, .5],
          throttleVariation=.30, throttleTrackingGain=.6,
          inputResponseTime=.08, cruiseThrottleRange=[.35, 1.])


def masked_clock_reference():
    # Reconstruct only the four original assignments. Sharing the remaining
    # driver logic avoids duplicating its implementation or pinning golden RNG
    # outputs to one PyTorch version; both paths use the installed RNG runtime.
    masks = dict(phase_time_left="self.phase != self.BRAKE",
                 throttle_time_left="driving", steering_time_left="driving",
                 turn_time_left="driving")
    tree = ast.parse(textwrap.dedent(inspect.getsource(RemoteCarDriver.step)))
    replaced = set()
    for index, node in enumerate(tree.body[0].body):
        call = node.value if isinstance(node, ast.Expr) else None
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
            continue
        target = call.func.value
        if (call.func.attr == "copy_" and isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name) and target.value.id == "self"
                and target.attr in masks):
            statement = "self.{}[{}] -= dt".format(target.attr, masks[target.attr])
            tree.body[0].body[index] = ast.copy_location(ast.parse(statement).body[0], node)
            replaced.add(target.attr)
    assert replaced == set(masks), "reference must restore exactly the four clock updates"
    namespace = dict(RemoteCarDriver.step.__globals__)
    exec(compile(ast.fix_missing_locations(tree), "<masked-clock reference>", "exec"), namespace)
    return namespace["step"]


def tensor_state(motion):
    result = {}
    for prefix, axis in (("y.", motion), ("x.", motion.x_motion)):
        for part, obj in (("", axis), ("driver.", axis.driver)):
            result.update({prefix + part + name: value for name, value in vars(obj).items()
                           if isinstance(value, torch.Tensor)})
    return result


class MotionReplayCompatibilityTests(unittest.TestCase):
    def test_old_and_f2_keep_complete_state_and_random_stream(self):
        reference_step = masked_clock_reference()
        for name, overrides in (("old", {}), ("F2", F2)):
            for probabilities in ((0., 0.), (.2, .3)):
                with self.subTest(config=name, probabilities=probabilities), torch.random.fork_rng(devices=[]):
                    settings = level03_motion_config({"level03Motion": dict(
                        overrides, translationAxes="xy", stopProbability=probabilities[0],
                        reverseProbability=probabilities[1])})
                    reference = RemoteCarMotion(16, "cpu", settings)
                    actual = RemoteCarMotion(16, "cpu", settings)
                    for axis in (reference, reference.x_motion):
                        axis.driver.step = MethodType(reference_step, axis.driver)
                    # Also cover restored BRAKE/PAUSE lanes when the configured
                    # probabilities prohibit new stops; other lanes start cold.
                    for motion in (reference, actual):
                        for axis in (motion, motion.x_motion):
                            axis.driver.initialized[:4] = True
                            axis.driver.phase[:2] = axis.driver.BRAKE
                            axis.driver.phase[2:4] = axis.driver.PAUSE
                            axis.driver.pending_direction[:4] = 1.
                    torch.manual_seed(44)
                    for step in range(600):  # 12 s includes old and F2 cruise renewals.
                        if step in (177, 350):
                            ids = torch.tensor([0, 5, 13])
                            reference.reset(ids)
                            actual.reset(ids)
                        before = torch.get_rng_state()
                        expected_command = reference.step(.02)
                        after = torch.get_rng_state()
                        torch.set_rng_state(before)
                        actual_command = actual.step(.02)
                        self.assertTrue(torch.equal(actual_command, expected_command), step)
                        self.assertTrue(torch.equal(torch.get_rng_state(), after), step)
                        expected_state, actual_state = tensor_state(reference), tensor_state(actual)
                        self.assertEqual(actual_state.keys(), expected_state.keys())
                        for key in expected_state:
                            self.assertTrue(torch.equal(actual_state[key], expected_state[key]),
                                            (step, key))


if __name__ == "__main__":
    unittest.main()
