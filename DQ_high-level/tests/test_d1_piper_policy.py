"""Contract tests against the exported policy and its independent ONNX runtime.

Run with a Python environment containing torch, onnx and onnxruntime:
    python -m unittest discover -s tests -p test_d1_piper_policy.py -v
No Isaac Gym, Isaac Lab or external training package is imported.
"""
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.d1_piper_policy import (
    D1_ACTION_SCALES, D1_DEFAULT_JOINT_POS, D1_JOINT_NAMES, D1_LEG_INDICES,
    D1_WHEEL_INDICES, D1PiperHistory, D1PiperPolicy,
    build_d1_policy_observation, process_d1_actions, clip_d1_motor_effort,
)

DEFAULT_POLICY = Path(
    "/home/hehui/d1_piper_amp_locomani/logs/rsl_rl/d1_piper_dreamwaq_amp_flat/"
    "2026-11-29_21-36-36_fixed_stand_forward/exported/policy.onnx"
)
POLICY = Path(os.environ.get("D1_PIPER_TEST_ONNX", str(DEFAULT_POLICY)))


class ObservationContractTests(unittest.TestCase):
    def test_observation_order_units_and_wheel_position_mask(self):
        default = torch.tensor(D1_DEFAULT_JOINT_POS)
        q = default[None] + torch.arange(16, dtype=torch.float32)[None] / 10
        dq = torch.arange(16, dtype=torch.float32)[None] + 10
        raw = torch.arange(16, dtype=torch.float32)[None] + 20
        angular = torch.tensor([[1., 2., 3.]])
        gravity = torch.tensor([[0., 0., -1.]])
        command = torch.tensor([[.5, -.2, .7]])
        obs = build_d1_policy_observation(angular, gravity, command, q, dq, raw, default)
        self.assertEqual(tuple(obs.shape), (1, 57))
        torch.testing.assert_close(obs[:, :9], torch.cat((angular, gravity, command), dim=-1))
        expected_q = torch.arange(16, dtype=torch.float32)[None] / 10
        expected_q[:, D1_WHEEL_INDICES] = 0
        torch.testing.assert_close(obs[:, 9:25], expected_q)
        torch.testing.assert_close(obs[:, 25:41], dq)  # no B1-style 0.05 scaling
        torch.testing.assert_close(obs[:, 41:], raw)  # unscaled policy output
        self.assertEqual(D1_JOINT_NAMES[0], "FL_hip_joint")
        self.assertEqual(D1_JOINT_NAMES[11], "RL_foot_joint")

    def test_source_noise_is_optional_and_applied_before_term_clip(self):
        n = 64
        q = torch.tensor(D1_DEFAULT_JOINT_POS).repeat(n, 1)
        zeros3, zeros16 = torch.zeros(n, 3), torch.zeros(n, 16)
        args = (zeros3, zeros3, zeros3, q, zeros16, zeros16, D1_DEFAULT_JOINT_POS)
        clean = build_d1_policy_observation(*args)
        noisy = build_d1_policy_observation(*args, noise=True)
        self.assertEqual(torch.count_nonzero(clean).item(), 0)
        self.assertGreater(torch.count_nonzero(noisy[:, 9:25][:, D1_WHEEL_INDICES]).item(), 0)
        maxima = torch.tensor((.2,) * 3 + (.05,) * 3 + (0.,) * 3
                              + (.01,) * 16 + (1.5,) * 16 + (0.,) * 16)
        self.assertTrue(torch.all(noisy.abs() <= maxima).item())
        clipped = build_d1_policy_observation(zeros3 + 500, zeros3, zeros3,
                                             q, zeros16, zeros16, D1_DEFAULT_JOINT_POS)
        torch.testing.assert_close(clipped[:, :3], torch.full((n, 3), 100.))

    def test_history_excludes_current_and_reset_rows_do_not_leak(self):
        history = D1PiperHistory(2)
        for step in range(8):
            obs = torch.stack((torch.full((57,), float(step)),
                               torch.full((57,), float(step + 100))))
            current, previous = history.push(obs, reset_ids=[1] if step == 6 else None)
            torch.testing.assert_close(current, obs)
            expected_first = [max(0, x) for x in range(step - 5, step)]
            actual = previous.reshape(2, 5, 57)
            torch.testing.assert_close(actual[0, :, 0], torch.tensor(expected_first, dtype=torch.float32))
            if step == 6:
                torch.testing.assert_close(actual[1], torch.full((5, 57), 106.))
            elif step == 7:
                torch.testing.assert_close(actual[1], torch.full((5, 57), 106.))
        history.reset()
        _, previous = history.push(torch.full((2, 57), -3.))
        torch.testing.assert_close(previous, torch.full((2, 285), -3.))

    def test_affine_then_clip_and_wheels_are_velocity_targets(self):
        raw = torch.ones(2, 16)
        raw[1] *= 1000
        default = torch.tensor(D1_DEFAULT_JOINT_POS)
        pos, vel = process_d1_actions(raw, default)
        expected = default + torch.tensor(D1_ACTION_SCALES)
        torch.testing.assert_close(pos[0, D1_LEG_INDICES], expected[list(D1_LEG_INDICES)])
        torch.testing.assert_close(pos[:, D1_WHEEL_INDICES], torch.zeros(2, 4))
        torch.testing.assert_close(vel[0, D1_WHEEL_INDICES], torch.full((4,), 5.))
        torch.testing.assert_close(vel[:, D1_LEG_INDICES], torch.zeros(2, 12))
        torch.testing.assert_close(pos[1, D1_LEG_INDICES], torch.full((12,), 100.))
        torch.testing.assert_close(vel[1, D1_WHEEL_INDICES], torch.full((4,), 100.))


    def test_dc_motor_limits_driving_and_braking_over_the_speed_envelope(self):
        # First three are leg motors (80 Nm, 20 rad/s), last three are wheels
        # (12 Nm, 30 rad/s). At maximum speed only braking torque is possible.
        dq = torch.tensor([[0., 10., 20., 0., 15., 30.],
                           [0., -10., -20., 0., -15., -30.]])
        effort = torch.tensor([80., 80., 80., 12., 12., 12.])
        speed = torch.tensor([20., 20., 20., 30., 30., 30.])
        drive = clip_d1_motor_effort(torch.sign(dq + .001) * 1000., dq, effort, speed)
        expected = torch.tensor([[80., 40., 0., 12., 6., 0.],
                                 [80., -40., 0., 12., -6., 0.]])
        torch.testing.assert_close(drive, expected)
        brake = clip_d1_motor_effort(-torch.sign(dq + .001) * 1000., dq, effort, speed)
        expected_brake = torch.tensor([[-80., -80., -80., -12., -12., -12.],
                                       [-80., 80., 80., -12., 12., 12.]])
        torch.testing.assert_close(brake, expected_brake)
        overspeed = clip_d1_motor_effort(torch.zeros(1, 2), torch.tensor([[100., -100.]]),
                                         12., 30.)
        torch.testing.assert_close(overspeed, torch.tensor([[-12., 12.]]))


class OnnxParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import onnx
            import onnxruntime
        except ImportError:
            raise unittest.SkipTest("onnx and onnxruntime required for independent policy validation")
        if not POLICY.is_file():
            raise unittest.SkipTest(f"External D1 export absent: {POLICY}")
        cls.onnx = onnx
        cls.ort = onnxruntime

    def reference_session(self, noise_arrays=None):
        # The original graph has random latent nodes. Supply known noise to BOTH
        # engines, so this checks all real trained weights and reparameterization
        # numerically instead of comparing unrelated random draws.
        model = self.onnx.load(str(POLICY))
        for value in list(model.graph.input) + list(model.graph.output):
            value.type.tensor_type.shape.dim[0].dim_param = "batch"
        counter = 0
        for node in model.graph.node:
            if node.op_type != "RandomNormalLike":
                continue
            name = f"test_noise_{counter}"
            array = np.array(0., dtype=np.float32) if noise_arrays is None else noise_arrays[counter]
            model.graph.initializer.append(self.onnx.numpy_helper.from_array(array, name=name))
            if noise_arrays is None:
                replacement = self.onnx.helper.make_node("Mul", [node.input[0], name], list(node.output))
            else:
                replacement = self.onnx.helper.make_node("Identity", [name], list(node.output))
            node.CopyFrom(replacement)
            counter += 1
        self.assertEqual(counter, 2)
        options = self.ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        return self.ort.InferenceSession(model.SerializeToString(), options,
                                        providers=["CPUExecutionProvider"])

    def test_real_export_stochastic_reparameterization_matches_onnx(self):
        rng = np.random.default_rng(247)
        obs = rng.normal(0, .2, (7, 57)).astype(np.float32)
        past = rng.normal(0, .2, (7, 285)).astype(np.float32)
        noise = [rng.normal(size=(7, width)).astype(np.float32) for width in (16, 3)]
        expected = self.reference_session(noise).run(None, {"obs": obs, "obs_history": past})[0]
        policy = D1PiperPolicy(POLICY)
        self.assertTrue(policy.stochastic_latent)
        with mock.patch("torch.randn_like", side_effect=[torch.from_numpy(x) for x in noise]):
            actual = policy(torch.from_numpy(obs), torch.from_numpy(past))
        np.testing.assert_allclose(actual.numpy(), expected, rtol=3e-5, atol=3e-5)
        torch.manual_seed(9)
        first = policy(torch.from_numpy(obs), torch.from_numpy(past))
        torch.manual_seed(9)
        torch.testing.assert_close(policy(torch.from_numpy(obs), torch.from_numpy(past)), first)
        self.assertFalse(torch.equal(policy(torch.from_numpy(obs), torch.from_numpy(past)), first))

    def test_fixed_batch_export_accepts_multiple_dynamic_batch_sizes(self):
        policy = D1PiperPolicy(POLICY, stochastic_latent=False)
        session = self.reference_session()
        for batch in (1, 13):
            rng = np.random.default_rng(batch)
            obs = rng.normal(0, .2, (batch, 57)).astype(np.float32)
            past = rng.normal(0, .2, (batch, 285)).astype(np.float32)
            expected = session.run(None, {"obs": obs, "obs_history": past})[0]
            actual = policy(torch.from_numpy(obs), torch.from_numpy(past))
            self.assertEqual(tuple(actual.shape), (batch, 16))
            np.testing.assert_allclose(actual.numpy(), expected, rtol=3e-5, atol=3e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_8192_environment_gpu_batch_matches_independent_onnx(self):
        rng = np.random.default_rng(8192)
        obs = rng.normal(0, .2, (8192, 57)).astype(np.float32)
        past = rng.normal(0, .2, (8192, 285)).astype(np.float32)
        policy = D1PiperPolicy(POLICY, device="cuda:0", stochastic_latent=False)
        actual = policy(torch.from_numpy(obs).cuda(), torch.from_numpy(past).cuda())
        self.assertTrue(actual.is_cuda)
        self.assertEqual(tuple(actual.shape), (8192, 16))
        self.assertTrue(all(buffer.is_cuda for buffer in policy.buffers()))
        expected = self.reference_session().run(None, {"obs": obs, "obs_history": past})[0]
        np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=2e-4, atol=1e-4)
        history = D1PiperHistory(8192, device="cuda:0")
        current, preceding = history.push(torch.from_numpy(obs).cuda())
        self.assertTrue(current.is_cuda and preceding.is_cuda)
        self.assertEqual(tuple(preceding.shape), (8192, 285))


if __name__ == "__main__":
    unittest.main()
