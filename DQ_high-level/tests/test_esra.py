"""ESRA-v2 (modules/esra.py, utils/esra_ppo.py): geometry, labels, layout, models and the PPO update.

doc/ESRA-v2_具身拦截监督的动态抓取选择_顶会构思方案.md, sections 4.2 and 4.4-4.6.
Runs on CPU without Isaac Gym, like the other teacher tests.
"""

import copy
import math
from pathlib import Path
import shlex
import subprocess
from types import MethodType, SimpleNamespace
import unittest

import torch
import yaml

from skrl.agents.torch.ppo import PPO
from skrl.memories.torch import RandomMemory
from skrl.resources.preprocessors.torch import RunningStandardScaler

import test_critic_time_obs as critic_time
from test_d1_piper_gripper import METHODS as D1_METHODS
from test_margin import FakeD1Env
from test_sgs_env import method_node, quat_from_euler_xyz
from test_teacher_gfm import Policy, Value
from modules import esra as E
from modules.predictattention import teacher_gfm_kwargs
from modules.reachability import matrix_to_6d, quat_to_matrix
from utils import config as config_utils
from utils.d1_piper_robot import load_d1_piper_spec
from utils.esra_ppo import ESRAPPO, ESRASchedule, ESRAStateScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES, ACTIONS, CANDIDATES = 16, 9, 30
HORIZONS = [0.3, 0.6, 0.9]
ROBOT = 74                                  # D1 _compute_robot_obs without the world pose
PRIV = E.ESRA_PRIVILEGED_WIDTH
FUTURE = 6 * len(HORIZONS) + 1
FRAME = FEATURES + ROBOT + PRIV + 1 + FUTURE + 180 + ACTIONS  # + the critic time channel
TIME_INDEX = -(ACTIONS + 180 + FUTURE + 1)
ESRA_INDEX = TIME_INDEX - PRIV
ESRA_SETTINGS = dict(config_utils.ESRA_DEFAULTS, enabled=True)


def random_rotations(count, generator):
    return E.rpy_to_matrix((torch.rand(count, 3, generator=generator) - .5) * 2 * math.pi)


def layout():
    future = FRAME - ACTIONS - 180 - FUTURE
    return E.validate_esra_layout(dict(
        frame_width=FRAME, object_pose=FEATURES, ee_position=FEATURES + 6, ee_rotation=FEATURES + 9,
        arm_joints=FEATURES + 31, gripper=[FEATURES + 37, 3], commands=[FEATURES + 62, 3],
        future_poses=future, future_valid=future + 18, horizons=HORIZONS,
        grasp_positions=FRAME - ACTIONS - 180, grasp_rotations=FRAME - ACTIONS - 90,
        num_candidates=CANDIDATES, last_action=[FRAME - ACTIONS, ACTIONS]))


def raw_states(batch, frames=2, seed=0):
    """Stacked raw frames with plausible geometry and a valid privileged block."""
    generator = torch.Generator().manual_seed(seed)
    L = layout()
    x = torch.randn(batch, frames, FRAME, generator=generator) * .3
    angle = lambda *shape: (torch.rand(*shape, generator=generator) - .5) * 2 * math.pi
    x[..., L["object_pose"] + 3:L["object_pose"] + 6] = angle(batch, frames, 3)
    x[..., L["ee_rotation"]:L["ee_rotation"] + 6] = matrix_to_6d(
        random_rotations(batch * frames, generator)).reshape(batch, frames, 6)
    future = L["future_poses"]
    x[..., future:future + 18] = x[..., future:future + 18] * .5
    for k in range(len(HORIZONS)):
        x[..., future + 6 * k + 3:future + 6 * k + 6] = angle(batch, frames, 3)
    x[..., L["future_valid"]] = 1.
    x[..., L["grasp_rotations"]:L["grasp_rotations"] + 90] = angle(batch, frames, 90)
    block = FRAME + ESRA_INDEX
    x[..., block] = torch.randint(0, CANDIDATES, (batch, frames), generator=generator).float()
    x[..., block + 1] = torch.rand(batch, frames, generator=generator) * 5.
    x[..., block + PRIV - 1] = (torch.rand(batch, frames, generator=generator) > .3).float()
    return x.reshape(batch, frames * FRAME)


def scaler_for(frames=2, plain=False, seed=1):
    size = frames * FRAME
    if plain:
        scaler = RunningStandardScaler(size, device="cpu")
    else:
        channels = E.stacked_channels(E.esra_geometry_channels(layout()), FRAME, frames)
        scaler = ESRAStateScaler(size, unclipped=channels, device="cpu")
    scaler(raw_states(64, frames, seed=seed), train=True)  # nontrivial statistics
    return scaler


def esra_policy(frames=2, settings=None, attach=True, critic_time=True):
    torch.manual_seed(3)
    esra = dict(ESRA_SETTINGS, **(settings or {}), layout=layout())
    policy = Policy(frames * FRAME, ACTIONS, "cpu", FEATURES, 128, None, None, None,
                    num_future_pose_obs=FUTURE, critic_time_index=TIME_INDEX if critic_time else None,
                    actor_history_frames=frames, critic_history_frames=frames,
                    action_scaling="normalized", esra=esra, esra_index=ESRA_INDEX, esra_width=PRIV)
    if attach:
        policy.attach_state_scaler(scaler_for(frames))
    return policy


def critic(frames=2, privileged=False):
    torch.manual_seed(4)
    esra = dict(ESRA_SETTINGS, privilegedCritic=privileged, layout=layout())
    return Value(frames * FRAME, ACTIONS, "cpu", FEATURES, 128, None, None, None,
                 num_future_pose_obs=FUTURE, critic_time_index=TIME_INDEX, actor_history_frames=frames,
                 critic_history_frames=frames, esra=esra, esra_index=ESRA_INDEX, esra_width=PRIV)


# ------------------------------------------------------------------------ geometry
class GeometryTests(unittest.TestCase):
    def test_rpy_matches_the_isaacgym_euler_convention(self):
        generator = torch.Generator().manual_seed(0)
        rpy = (torch.rand(64, 3, generator=generator) - .5) * 2 * math.pi
        quaternion = quat_from_euler_xyz(*rpy.unbind(-1))
        torch.testing.assert_close(E.rpy_to_matrix(rpy), quat_to_matrix(quaternion), atol=1e-5, rtol=0)
        # The +-pi wrap of the observation describes the same rotation.
        shifted = rpy + torch.tensor([0., 0., 2 * math.pi])
        torch.testing.assert_close(E.rpy_to_matrix(shifted), E.rpy_to_matrix(rpy), atol=1e-5, rtol=0)

    def test_rotation6d_round_trip_and_orthonormalization(self):
        rotation = random_rotations(32, torch.Generator().manual_seed(1))
        torch.testing.assert_close(E.rotation6d_to_matrix(matrix_to_6d(rotation)), rotation, atol=1e-5, rtol=0)
        noisy = E.rotation6d_to_matrix(matrix_to_6d(rotation) * 1.3 + .01)
        torch.testing.assert_close(noisy @ noisy.transpose(-1, -2), torch.eye(3).expand(32, 3, 3),
                                   atol=1e-5, rtol=0)

    def test_tokens_are_the_candidates_on_the_future_object_pose(self):
        generator = torch.Generator().manual_seed(2)
        batch, horizons = 4, 3
        object_position, object_rotation = torch.randn(batch, 3, generator=generator), random_rotations(batch, generator)
        in_object = torch.randn(batch, CANDIDATES, 3, generator=generator) * .1
        in_object_rotation = random_rotations(batch * CANDIDATES, generator).reshape(batch, CANDIDATES, 3, 3)
        grasp_positions = torch.einsum("bij,bcj->bci", object_rotation, in_object) + object_position[:, None]
        grasp_rotations = object_rotation[:, None] @ in_object_rotation
        future_positions = torch.randn(batch, horizons, 3, generator=generator)
        future_rotations = random_rotations(batch * horizons, generator).reshape(batch, horizons, 3, 3)
        positions, rotations = E.spatiotemporal_candidates(object_position, object_rotation, future_positions,
                                                           future_rotations, grasp_positions, grasp_rotations)
        self.assertEqual(positions.shape, (batch, horizons + 1, CANDIDATES, 3))
        expected = torch.einsum("bkij,bcj->bkci", future_rotations, in_object) + future_positions[:, :, None]
        torch.testing.assert_close(positions[:, 0], grasp_positions)
        torch.testing.assert_close(positions[:, 1:], expected, atol=1e-5, rtol=0)
        torch.testing.assert_close(rotations[:, 1:], future_rotations[:, :, None] @ in_object_rotation[:, None],
                                   atol=1e-5, rtol=0)

    def test_token_features_in_the_ee_frame_and_required_velocity(self):
        horizons = torch.tensor([0., .3, .6])
        positions = torch.tensor([1., 0., 0.]).expand(1, 3, 2, 3)
        rotations = torch.eye(3).expand(1, 3, 2, 3, 3)
        yaw = E.rpy_to_matrix(torch.tensor([[0., 0., math.pi / 2]]))
        features = E.token_features(positions, rotations, horizons, torch.zeros(1, 3), yaw,
                                    torch.tensor([False]), velocity_floor=.15, max_horizon=.6)
        self.assertEqual(features.shape, (1, 3, 2, E.TOKEN_FEATURES))
        names = {name: index for index, name in enumerate(E.TOKEN_FEATURE_NAMES)}
        torch.testing.assert_close(features[0, :, 0, names["horizon"]], torch.tensor([0., .5, 1.]))
        # The EE is yawed by 90 deg: a point 1 m along +x lies along -y of the EE frame.
        torch.testing.assert_close(features[0, 1, 0, names["ee_pos_x"]:names["ee_pos_z"] + 1],
                                   torch.tensor([0., -1., 0.]), atol=1e-6, rtol=0)
        # 1 m within max(h, 0.15 s): asinh of 6.67, 3.33 and 1.67 m/s.
        required = features[0, :, 0, names["required_vx"]]
        torch.testing.assert_close(required, torch.asinh(torch.tensor([1 / .15, 1 / .3, 1 / .6])))
        # An invalid forecast marks only the future tokens.
        torch.testing.assert_close(features[0, :, 0, names["valid"]], torch.tensor([1., 0., 0.]))

    def test_query_frame_points_into_frame_a_and_carrier_velocity(self):
        pitch = quat_from_euler_xyz(torch.tensor([0.]), torch.tensor([.3]), torch.tensor([.7]))
        point = torch.tensor([[.5, -.2, .1]])
        expected = quat_to_matrix(pitch).transpose(-1, -2) @ E.yaw_matrix(torch.tensor([.7])) @ point[..., None]
        torch.testing.assert_close(E.query_to_arm_frame(point, torch.tensor([.7]), pitch), expected[..., 0])
        velocity = E.carrier_velocity_in_heading_frame(torch.tensor([[.3, 0.]]), torch.tensor([math.pi / 2]),
                                                       torch.tensor([0.]))
        torch.testing.assert_close(velocity, torch.tensor([[0., .3]]), atol=1e-6, rtol=0)


# -------------------------------------------------------------------------- labels
class LabelTests(unittest.TestCase):
    def test_first_reached_horizon_or_the_last_one(self):
        best = torch.tensor([[-1., -.5, .2, .4], [-2., -1.5, -1., -.5], [0., .1, .2, .3]])
        candidate = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
        index, chosen, reached = E.interception_labels(best, candidate)
        self.assertEqual(index.tolist(), [2, 3, 0])
        self.assertEqual(chosen.tolist(), [2, 7, 8])
        self.assertEqual(reached.tolist(), [True, False, True])

    def test_environment_block_of_the_privileged_search(self):
        class Env(FakeD1Env):
            def _setup_margin_obs(self):
                self.cfg["env"]["esra"] = {"privilegedCritic": True}
                super()._setup_margin_obs()

        env = Env(2, {"tokens": False})
        self.assertEqual(env.num_esra_obs, PRIV)
        # Candidates 0.4 m beyond the object, except candidate 7 at the object.
        env.margin_grasp_in_object[:, :, 0, 3] = .4
        env.margin_grasp_in_object[:, 7, 0, 3] = 0.
        # Pitched base (frame A differs from the yaw-aligned query frame); the second
        # object is far away, so no candidate is reached within the search.
        pitch = quat_from_euler_xyz(torch.tensor([0., 0.]), torch.tensor([.2, .2]), torch.tensor([0., 0.]))
        env._robot_root_states[:, 3:7] = pitch
        env._cube_root_states[1, 0] = 6.  # beyond 4.5 s even at D1's 0.8 m/s
        env.ee_pos[:] = env._cube_root_states[:, :3]
        env._update_margins()
        block = env.esra_obs_buf
        label = E.ESRA_LABEL
        self.assertEqual(block[:, label["candidate"]].tolist(), [7., 7.])
        self.assertEqual(block[:, label["reached"]].tolist(), [1., 0.])
        torch.testing.assert_close(block[:, label["intercept_s"]], env.margin_priv_intercept)
        torch.testing.assert_close(block[:, label["horizon_s"]], torch.tensor([0., 4.5]))
        torch.testing.assert_close(block[:, label["margin_s"]], env.margin_priv.clamp(-2., 2.))
        # p* in frame A: R(q)^T (p_world - arm_base), the frame of the actor's object pose.
        rotation = quat_to_matrix(pitch)
        arm_base = env._robot_root_states[:, :3] + (rotation @ torch.tensor([.2, 0., .09])).squeeze(-1)
        expected = (rotation.transpose(-1, -2) @ (env._cube_root_states[:, :3] - arm_base)[..., None])[..., 0]
        torch.testing.assert_close(block[:, label["target_x"]:label["target_z"] + 1], expected,
                                   atol=1e-5, rtol=0)

    def test_carrier_velocity_channels(self):
        class Env(FakeD1Env):
            def _setup_margin_obs(self):
                self.cfg["env"]["esra"] = {"privilegedCritic": True}
                super()._setup_margin_obs()

        env = Env(1, {"tokens": False})
        env.table_commands[:, 0], env.table_commands[:, 5] = .3, .1  # table yaw pi/2
        env._update_margins()
        label = E.ESRA_LABEL
        torch.testing.assert_close(env.esra_obs_buf[:, label["table_vx"]:label["table_yaw_rate"] + 1],
                                   torch.tensor([[0., .3, .1]]), atol=1e-6, rtol=0)

    def test_no_block_without_a_request(self):
        self.assertEqual(FakeD1Env(1, {"tokens": False}).num_esra_obs, 0)


# -------------------------------------------------------------------------- layout
class LayoutTests(unittest.TestCase):
    def setup_task(self, esra_width):
        task = critic_time.task_with("_setup_obs_and_action_info", base=critic_time.SetupBase)
        task.no_feature, task.num_features = False, 1024
        task.cfg = {"env": {"noVelocityObs": True, "lastCommands": False, "tsil": {"enabled": False},
                            "criticTimeObs": True,
                            "posePrediction": {"enabled": True, "horizons": HORIZONS}}}

        def setup_margin(self):
            self.num_margin_obs, self.num_esra_obs = 0, esra_width

        task._setup_margin_obs = MethodType(setup_margin, task)
        task._setup_obs_and_action_info()
        return task

    def test_block_sits_before_the_other_teacher_blocks(self):
        old, new = self.setup_task(0), self.setup_task(PRIV)
        self.assertIsNone(old.esra_obs_index)
        self.assertEqual(new.esra_obs_index, -(ACTIONS + 180 + FUTURE + 1 + PRIV))
        self.assertEqual(new.critic_time_obs_index, old.critic_time_obs_index)
        self.assertEqual(new.dimensions["num_obs"], old.dimensions["num_obs"] + PRIV)
        self.assertEqual(new.dimensions["removed_dim"], old.dimensions["removed_dim"] + PRIV)

    def test_observation_writes_the_block_at_the_published_index(self):
        class Base:
            def _compute_observations(self, ids):
                return torch.arange(64, dtype=torch.float).expand(len(ids), -1)

        task = critic_time.task_with("_compute_observations", base=Base)
        task.no_feature, task.cfg = False, {"env": {}}
        task.num_critic_time_obs, task.num_esra_obs, task.max_episode_length = 1, PRIV, 100
        task.progress_buf = torch.tensor([10, 20])
        task._robot_root_states = torch.zeros(2, 13)
        task._robot_root_states[:, 6] = 1.
        task.arm_base = torch.zeros(2, 3)
        task.feature_obs = torch.zeros(2, 1024)
        task.obs_buf = torch.zeros(2, 1024 + 58 + PRIV + 1 + 13 + 2 + 180 + 9)
        task.action_history_buf = torch.arange(9, dtype=torch.float).expand(2, 1, -1)
        task.get_grasp_world = lambda pose, ids: (torch.zeros(len(ids), 30, 3), torch.zeros(len(ids), 30, 3))
        task._grasp_observation_rpy = lambda q: torch.zeros_like(q[..., :3])
        task._future_object_observations = lambda ids, pose: torch.full((len(ids), 13), 100.)
        task._tsil_observations = lambda ids: torch.zeros(len(ids), 2)
        block = torch.arange(PRIV, dtype=torch.float)[None] + 500.
        task._esra_observations = lambda ids, like: block.expand(len(ids), -1)
        task._compute_observations(torch.arange(2))
        index = -(ACTIONS + 180 + 2 + 13 + 1 + PRIV)
        torch.testing.assert_close(task.obs_buf[:, index:index + PRIV], block.expand(2, -1))
        torch.testing.assert_close(task.obs_buf[:, index - 1], torch.full((2,), 57.))  # robot block ends
        torch.testing.assert_close(task.obs_buf[:, index + PRIV], torch.tensor([.1, .2]))  # time channel

    def d1_layout(self, **changes):
        attributes = dict(arm_orientation_representation="rotation6d", no_feature=False, num_features=1024,
                          compact_teacher_obs=False, static_feature_size=0,
                          num_future_pose_obs=FUTURE, num_esra_obs=PRIV, num_margin_obs=0,
                          num_critic_state_obs=0, num_critic_time_obs=1, num_tsil_obs=0,
                          num_velocity_obs=0, pose_prediction_horizons=HORIZONS,
                          cfg={"env": {"numActions": ACTIONS, "numObservations": 1318}})
        attributes.update(changes)
        namespace = {"validate_esra_layout": E.validate_esra_layout}
        node = method_node("d1_piper_pickmulti.py", "D1PiperPickMulti", "esra_frame_layout")
        exec(compile(__import__("ast").Module(body=[node], type_ignores=[]), "d1", "exec"), namespace)
        stand_in = type("D1", (), {"esra_frame_layout": namespace["esra_frame_layout"]})
        env = stand_in()
        env.__dict__.update(attributes)
        return env.esra_frame_layout()

    def test_d1_layout_offsets(self):
        L = self.d1_layout()
        self.assertEqual((L["object_pose"], L["ee_position"], L["ee_rotation"], L["arm_joints"]),
                         (1024, 1030, 1033, 1055))
        self.assertEqual((L["gripper"], L["commands"]), ([1061, 3], [1086, 3]))
        self.assertEqual((L["future_poses"], L["future_valid"]), (1110, 1128))
        self.assertEqual((L["grasp_positions"], L["grasp_rotations"], L["last_action"]),
                         (1129, 1219, [1309, ACTIONS]))
        with self.assertRaisesRegex(ValueError, "observation width"):
            self.d1_layout(cfg={"env": {"numActions": ACTIONS, "numObservations": 1319}})
        with self.assertRaisesRegex(ValueError, "rotation6d"):
            self.d1_layout(arm_orientation_representation="rpy")

    def test_fixed_piper_has_no_commands_and_keeps_belt_speed_and_time_critic_only(self):
        for reward_channels in (0, 7):
            with self.subTest(reward_channels=reward_channels):
                self.check_fixed_piper_inputs(reward_channels)

    def check_fixed_piper_inputs(self, reward_channels):
        width, actions = 255 + reward_channels, 7
        future = 49 + reward_channels
        layout = self.d1_layout(fixed_arm=True, compact_teacher_obs=True, static_feature_size=1024,
                                num_critic_state_obs=reward_channels,
                                cfg={"env": {"numActions": actions, "numObservations": 1024 + width}})
        self.assertEqual((layout["arm_joints"], layout["gripper"], layout["commands"]), (15, [21, 1], [28, 0]))
        self.assertEqual((layout["future_poses"], layout["future_valid"], layout["last_action"]),
                         (future, future + 18, [width - 7, 7]))
        env = SimpleNamespace(cfg={"env": {"posePrediction": {"gfmFuturePoses": True},
                                           "esra": dict(ESRA_SETTINGS, privilegedCritic=True)}},
                              esra_frame_layout=lambda: layout, num_future_pose_obs=FUTURE,
                              static_feature_size=1024, actor_history_frames=4, critic_history_frames=4,
                              critic_state_obs_index=48 - width if reward_channels else None,
                              num_critic_state_obs=reward_channels, critic_time_obs_index=future - 1 - width,
                              esra_obs_index=37 - width, num_esra_obs=PRIV)
        obs = torch.randn(3, 1024 + 4 * width)
        obs[:, 1024:].reshape(3, 4, width)[:, :, future + 18] = 1.
        for cls in (Policy, Value):
            model = cls(obs.shape[-1], actions, "cpu", 1024, 128, None, None, None, **teacher_gfm_kwargs(env))
            self.assertEqual(model.net[0].in_features, 412 if cls is Policy else 452 + 4 * reward_channels)
            if cls is Policy:
                model.attach_state_scaler(ESRAStateScaler(obs.shape[-1], unclipped=model.stacked_geometry_channels(),
                                                          device="cpu"))
            state = obs.clone().requires_grad_()
            output = model.compute({"states": state}, "policy" if cls is Policy else "value")[0]
            self.assertEqual(output.shape, (3, actions if cls is Policy else 1))
            output.sum().backward()
            grad = state.grad[:, 1024:].reshape(3, 4, width)
            self.assertEqual(bool(grad[:, :, 37:future].abs().sum()), cls is Value)
            if reward_channels:
                self.assertEqual(bool(grad[:, :, 48:48 + reward_channels].abs().sum()), cls is Value)
            self.assertTrue(grad[:, :, future:future + 19].abs().sum() > 0)

    def test_compact_d1_actor_and_critic_share_one_feature_per_history(self):
        # Same three EKF horizons and privileged critic as esra_pos_nosup_multi30.
        layout = self.d1_layout(compact_teacher_obs=True, static_feature_size=1024,
                                cfg={"env": {"numActions": ACTIONS, "numObservations": 1311}})
        self.assertEqual((layout["frame_width"], layout["object_pose"], layout["arm_joints"]), (287, 0, 27))
        self.assertEqual((layout["gripper"], layout["commands"]), ([33, 1], [56, 2]))
        self.assertEqual((layout["future_poses"], layout["future_valid"], layout["grasp_positions"],
                          layout["grasp_rotations"], layout["last_action"]), (79, 97, 98, 188, [278, 9]))
        env = SimpleNamespace(cfg={"env": {"posePrediction": {"gfmFuturePoses": True},
                                           "esra": dict(ESRA_SETTINGS, privilegedCritic=True)}},
                              esra_frame_layout=lambda: layout, num_future_pose_obs=FUTURE,
                              static_feature_size=1024, actor_history_frames=4, critic_history_frames=4,
                              critic_time_obs_index=TIME_INDEX, esra_obs_index=ESRA_INDEX, num_esra_obs=PRIV)
        kwargs = teacher_gfm_kwargs(env)
        torch.manual_seed(44)
        obs = torch.randn(3, 2172)
        frames = obs[:, 1024:].reshape(3, 4, 287)
        frames[:, :, 97] = 1.
        for cls, input_size in ((Policy, 540), (Value, 580)):
            model = cls(2172, ACTIONS, "cpu", 1024, 128, None, None, None, **kwargs)
            self.assertEqual(model.net[0].in_features, input_size)
            if cls is Policy:
                self.assertEqual(model.esra_selector.query_mlp[0].in_features, 164)
                self.assertEqual(model.esra_label_channels, slice(1952, 1963))
                channels = model.stacked_geometry_channels()
                self.assertEqual(min(channels), 1024)
                self.assertEqual(max(channels), 2162)
                model.attach_state_scaler(ESRAStateScaler(2172, unclipped=channels, device="cpu"))
                model.esra_previous_attention = True
            encoded, mlp = [], []
            model.feature_encoder.register_forward_hook(lambda m, x, y: encoded.append(y))
            model.net.register_forward_pre_hook(lambda m, x: mlp.append(x[0]))
            state = obs.clone().requires_grad_()
            result = model.compute({"states": state}, "policy" if cls is Policy else "value")
            self.assertEqual([e.shape for e in encoded], [(3, 128)])
            offset = 4 * (95 if cls is Policy else 113)
            torch.testing.assert_close(mlp[0][:, offset:offset + 128], encoded[0])
            if cls is Policy:
                self.assertIn("previous_attention", result[2]["esra"])
            result[0].sum().backward()
            self.assertTrue(state.grad[:, :1024].abs().sum() > 0)
            dynamic_grad = state.grad[:, 1024:].reshape(3, 4, 287)
            # All four forecasts stay in both MLPs. Only the critic reads privileged labels and time.
            self.assertTrue((dynamic_grad[:, :, 79:98].abs().sum(dim=(0, 2)) > 0).all())
            self.assertEqual(bool(dynamic_grad[:, :, 67:79].abs().sum() > 0), cls is Value)

    def test_d1_layout_matches_the_production_robot_observation(self):
        count, spec = 2, load_d1_piper_spec()
        order = torch.arange(24).roll(5)
        q = torch.arange(count * 24, dtype=torch.float).reshape(count, 24) / 100.
        actual = torch.empty_like(q)
        actual[:, order] = q
        root = torch.zeros(count, 13)
        root[:, 6] = 1.
        env = SimpleNamespace(num_envs=count, device="cpu", robot_spec=spec, arm_orientation_representation="rotation6d",
                              robot_joint_order=order, _dof_pos=actual, _dof_vel=actual * 0., compact_teacher_obs=False,
                              _robot_root_states=root, _cube_root_states=root.clone(),
                              ee_pos=torch.tensor([[.1, .2, .3]]).repeat(count, 1), ee_orn=root[:, 3:7].clone(),
                              commands=torch.tensor([[.4, .0, .2]]).repeat(count, 1),
                              curr_ee_goal_cart=torch.zeros(count, 3), curr_ee_goal_orn_quat=root[:, 3:7].clone(),
                              curr_ee_goal_orn_rpy=torch.zeros(count, 3), num_velocity_obs=0,
                              gripper_dof_pos=torch.zeros(count, 2))
        obs = D1_METHODS["_compute_robot_obs"](env, torch.arange(count))[:, :-6]
        L, start = self.d1_layout(), 1024
        torch.testing.assert_close(obs[:, L["arm_joints"] - start:L["arm_joints"] - start + 6], q[:, 16:22])
        gripper = obs[:, L["gripper"][0] - start:L["gripper"][0] - start + 3]
        torch.testing.assert_close(gripper, torch.cat((q[:, 22:23] - q[:, 23:24], q[:, 22:]), -1))
        torch.testing.assert_close(obs[:, L["commands"][0] - start:L["commands"][0] - start + 3], env.commands)
        anchor = torch.tensor(spec.arm_base_position)
        torch.testing.assert_close(obs[:, L["ee_position"] - start:L["ee_position"] - start + 3],
                                   env.ee_pos - anchor)
        torch.testing.assert_close(obs[:, L["ee_rotation"] - start:L["ee_rotation"] - start + 6],
                                   torch.tensor([[1., 0., 0., 0., 1., 0.]]).expand(count, -1))
        self.assertEqual(obs.shape[1], ROBOT)

    def test_layout_validation(self):
        good = layout()
        for key, value in (("horizons", [.6, .3]), ("horizons", []), ("grasp_rotations", FRAME - 50),
                           ("commands", [FEATURES + 6, 3])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                E.validate_esra_layout(dict(good, **{key: value}))
        with self.assertRaisesRegex(ValueError, "misses"):
            E.validate_esra_layout({key: value for key, value in good.items() if key != "commands"})


# ------------------------------------------------------------------------- models
class ModelTests(unittest.TestCase):
    def test_actor_width_and_outputs(self):
        policy = esra_policy()
        frame_dim = FRAME - FEATURES + 128 - 180 - (1 + PRIV)  # no per-frame GFM output
        self.assertEqual(policy.actor_frame_dim, frame_dim)
        self.assertEqual(policy.net[0].in_features, 2 * frame_dim + 32)
        self.assertFalse(hasattr(policy, "query_proj"))
        states = policy._esra_scaler(raw_states(5))
        actions, _, outputs = policy.compute({"states": states}, role="policy")
        self.assertEqual(actions.shape, (5, ACTIONS))
        attention = outputs["esra"]["attention"]
        self.assertEqual(attention.shape, (5, 4, CANDIDATES))
        torch.testing.assert_close(attention.sum((1, 2)), torch.ones(5))
        self.assertNotIn("previous_attention", outputs["esra"])
        self.assertEqual(policy.esra_label_channels, slice(FRAME + FRAME + ESRA_INDEX, 2 * FRAME + ESRA_INDEX + PRIV))

    def test_selector_reads_the_unnormalized_geometry_of_the_newest_frame(self):
        policy = esra_policy()
        raw = raw_states(6, seed=5)
        scaler = policy._esra_scaler
        states = scaler(raw)
        _, _, outputs = policy.compute({"states": states}, role="policy")
        L, newest = layout(), raw[:, FRAME:]
        block = lambda key, size: newest[:, L[key]:L[key] + size]
        features = policy.feature_encoder(states[:, FRAME:FRAME + FEATURES])
        expected = policy.esra_selector(
            features, block("object_pose", 6), block("future_poses", 18).reshape(-1, 3, 6),
            newest[:, L["future_valid"]] > .5, block("grasp_positions", 90).reshape(-1, 30, 3),
            block("grasp_rotations", 90).reshape(-1, 30, 3), block("ee_position", 3), block("ee_rotation", 6),
            states[:, FRAME:][:, E.esra_query_channels(L)])
        torch.testing.assert_close(outputs["esra"]["attention"], expected["attention"], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(outputs["esra"]["z"], expected["z"], atol=1e-5, rtol=1e-4)

    def test_privileged_block_reaches_the_actor_only_as_the_upper_bound(self):
        raw = raw_states(4, seed=6)
        changed = raw.clone()
        for frame in range(2):
            start = frame * FRAME + FRAME + ESRA_INDEX
            changed[:, start:start + PRIV] += 3.
        for privileged in (False, True):
            with self.subTest(privileged=privileged):
                policy = esra_policy(settings={"privilegedActor": privileged})
                scaler = policy._esra_scaler
                first = policy.compute({"states": scaler(raw)}, role="policy")[0]
                second = policy.compute({"states": scaler(changed)}, role="policy")[0]
                difference = (first - second).abs().max().item()
                if privileged:
                    self.assertGreater(difference, 1e-6)
                    self.assertEqual(policy.net[0].in_features, 2 * (FRAME - FEATURES + 128 - 181) + 32)
                else:
                    self.assertEqual(difference, 0.)

    def test_actor_needs_the_unclipped_scaler(self):
        policy = esra_policy(attach=False)
        with self.assertRaisesRegex(RuntimeError, "attach_state_scaler"):
            policy.compute({"states": raw_states(2)}, role="policy")
        with self.assertRaisesRegex(ValueError, "ESRAStateScaler"):
            policy.attach_state_scaler(scaler_for(plain=True))

    def test_previous_attention_is_detached_and_on_request(self):
        policy = esra_policy()
        scaler = policy._esra_scaler
        raw = raw_states(3, seed=7)
        policy.esra_previous_attention = True
        output = policy.compute({"states": scaler(raw)}, role="policy")[2]["esra"]
        self.assertFalse(output["previous_attention"].requires_grad)
        # The reset fill repeats the first raw frame. Each stacked position has its
        # own statistics; with equal statistics the two attentions are identical.
        for name in ("running_mean", "running_variance"):
            getattr(scaler, name)[:FRAME] = getattr(scaler, name)[FRAME:]
        repeated = torch.cat((raw[:, FRAME:], raw[:, FRAME:]), dim=-1)
        output = policy.compute({"states": scaler(repeated)}, role="policy")[2]["esra"]
        torch.testing.assert_close(output["previous_attention"], output["attention"].detach())

    def test_critic_reads_the_block_only_when_privileged(self):
        raw = raw_states(4, seed=8)
        changed = raw.clone()
        start = FRAME + FRAME + ESRA_INDEX
        changed[:, start:start + PRIV] += 3.
        for privileged in (False, True):
            with self.subTest(privileged=privileged):
                value = critic(privileged=privileged)
                expected = 2 * (FRAME - FEATURES + 128 - 180 + 6 - (0 if privileged else PRIV))
                self.assertEqual(value.net[0].in_features, expected)
                difference = (value.compute({"states": raw}, role="value")[0]
                              - value.compute({"states": changed}, role="value")[0]).abs().max().item()
                self.assertEqual(difference > 1e-6, privileged)

    def test_token_checkpointing_gives_the_same_values_and_gradients(self):
        torch.manual_seed(0)
        plain = E.ESRASelector(16, 21, HORIZONS)
        recomputed = copy.deepcopy(plain)
        recomputed.checkpoint_tokens = True
        generator = torch.Generator().manual_seed(1)
        inputs = (torch.randn(5, 16, generator=generator), torch.randn(5, 6, generator=generator),
                  torch.randn(5, 3, 6, generator=generator), torch.ones(5, dtype=torch.bool),
                  torch.randn(5, 30, 3, generator=generator), torch.randn(5, 30, 3, generator=generator),
                  torch.randn(5, 3, generator=generator), torch.randn(5, 6, generator=generator),
                  torch.randn(5, 21, generator=generator))
        results = []
        for selector in (plain, recomputed):
            output = selector(*inputs)
            (output["z"].square().sum() + output["attention"].square().sum() + output["tau"].sum()).backward()
            results.append((output, {name: parameter.grad for name, parameter in selector.named_parameters()}))
        (first, first_grad), (second, second_grad) = results
        for key in ("z", "attention", "tau"):
            torch.testing.assert_close(first[key], second[key])
        for name, gradient in first_grad.items():
            torch.testing.assert_close(gradient, second_grad[name], msg=name)
        self.assertGreater(first_grad["token_mlp.0.weight"].abs().sum().item(), 0.)

    def test_kwargs_publish_the_block_and_the_layout(self):
        cfg = {"env": {"posePrediction": {"gfmFuturePoses": True},
                       "esra": dict(ESRA_SETTINGS)}}
        env = SimpleNamespace(cfg=cfg, num_future_pose_obs=FUTURE, num_tsil_obs=0, esra_obs_index=ESRA_INDEX,
                              num_esra_obs=PRIV, esra_frame_layout=layout)
        kwargs = teacher_gfm_kwargs(env)
        self.assertEqual((kwargs["esra_index"], kwargs["esra_width"]), (ESRA_INDEX, PRIV))
        self.assertEqual(kwargs["esra"]["layout"], layout())
        cfg["env"]["esra"] = dict(config_utils.ESRA_DEFAULTS, privilegedCritic=True)
        kwargs = teacher_gfm_kwargs(env)
        self.assertNotIn("layout", kwargs["esra"])
        self.assertNotIn("esra", teacher_gfm_kwargs(SimpleNamespace(cfg={"env": {}})))


# -------------------------------------------------------------------- objectives
class ObjectiveTests(unittest.TestCase):
    @staticmethod
    def output(logits):
        attention = torch.softmax(logits.reshape(len(logits), -1), -1).reshape(logits.shape)
        return {"attention": attention, "horizons": torch.tensor([0., .3, .6, .9]),
                "tau": torch.tensor([1., 1.]), "target": torch.zeros(2, 3)}

    def labels(self, candidate, tau):
        labels = torch.zeros(2, PRIV)
        labels[:, E.ESRA_LABEL["candidate"]] = torch.tensor(candidate, dtype=torch.float)
        labels[:, E.ESRA_LABEL["intercept_s"]] = torch.tensor(tau)
        labels[:, E.ESRA_LABEL["target_x"]] = 2.
        return labels

    def test_selection_regression_and_commitment_terms(self):
        logits = torch.randn(2, 4, CANDIDATES, generator=torch.Generator().manual_seed(0)).requires_grad_(True)
        output = self.output(logits)
        losses, metrics = E.esra_losses(output, self.labels([3, 5], [.5, 3.]), tau_clip=4.5,
                                        previous_attention=output["attention"].detach())
        attention = output["attention"].detach()
        marginal = attention.sum(1)
        # tau* = 0.5 s lies in the window: its nearest token horizon is 0.6 s (index 2).
        expected = (-marginal[[0, 1], [3, 5]].log()).mean() - attention[0, 2, 3].log() / 2
        torch.testing.assert_close(losses["sel"], expected)
        torch.testing.assert_close(losses["tau"], torch.nn.functional.huber_loss(
            torch.tensor([1., 1.]), torch.tensor([.5, 3.])))
        torch.testing.assert_close(losses["pos"], torch.tensor(1.5))  # Huber(2) per sample
        torch.testing.assert_close(losses["cons"], torch.tensor(0.), atol=1e-6, rtol=0)
        self.assertAlmostEqual(metrics["label in token window fraction"].item(), .5)
        losses["sel"].backward()
        self.assertGreater(logits.grad.abs().sum().item(), 0.)

    def test_commitment_penalizes_a_switch(self):
        logits = torch.zeros(2, 4, CANDIDATES)
        logits[:, :, 0] = 5.
        previous = torch.zeros(2, 4, CANDIDATES)
        previous[:, :, 1] = 5.
        previous = torch.softmax(previous.reshape(2, -1), -1).reshape(2, 4, CANDIDATES)
        losses, metrics = E.esra_losses(self.output(logits), None, 4.5, previous)
        self.assertGreater(losses["cons"].item(), 1.)
        self.assertEqual(metrics["candidate switch fraction"].item(), 1.)
        self.assertNotIn("sel", losses)

    def test_lambda_schedule(self):
        values = [E.esra_lambda(step, 100, True, .5, .8) for step in (0, 50, 65, 80, 95)]
        for value, expected in zip(values, (1., 1., .5, 0., 0.)):
            self.assertAlmostEqual(value, expected)
        self.assertEqual(E.esra_lambda(10, 100, False, .5, .8), 0.)
        self.assertEqual(E.esra_lambda(60, 100, True, .5, .5), 0.)


# --------------------------------------------------------------------- scaler
class ScalerTests(unittest.TestCase):
    def test_unclipped_channels_and_checkpoint_format(self):
        scaler = ESRAStateScaler(4, unclipped=[1, 3], device="cpu")
        plain = RunningStandardScaler(4, device="cpu")
        data = torch.tensor([[0., 0., 0., 0.], [.1, .1, .1, .1]])
        scaler(data, train=True)
        plain(data, train=True)
        self.assertEqual(scaler.state_dict().keys(), plain.state_dict().keys())
        torch.testing.assert_close(scaler.running_variance, plain.running_variance)
        outlier = torch.tensor([[100., 100., 100., 100.]])
        normalized = scaler(outlier)
        torch.testing.assert_close(normalized[0, [0, 2]], plain(outlier)[0, [0, 2]])  # clipped at 5
        self.assertGreater(normalized[0, 1].item(), 5.)
        torch.testing.assert_close(scaler.unnormalize(normalized)[0, [1, 3]], torch.tensor([100., 100.]))
        torch.testing.assert_close(scaler(normalized, inverse=True)[0, [1, 3]], torch.tensor([100., 100.]),
                                   rtol=1e-4, atol=1e-3)
        loaded = ESRAStateScaler(4, unclipped=[1, 3], device="cpu")
        loaded.load_state_dict(plain.state_dict())
        with self.assertRaises(ValueError):
            ESRAStateScaler(4, unclipped=[4], device="cpu")


# ------------------------------------------------------------------------- agent
class TinyEnv:
    def __init__(self, settings, learner=None, validation=None, total=100):
        self.cfg = {"env": {"esra": dict(config_utils.ESRA_DEFAULTS, enabled=True, **settings),
                            "margin": {"onlineFreezeFraction": .5}}}
        self.total_timesteps, self.margin_learner = total, learner
        self.margin_validation = validation or {}


def make_agent(agent_class, settings=None, env=None, seed=0):
    frames = 2
    torch.manual_seed(seed)
    models = {"policy": esra_policy(frames, attach=False), "value": critic(frames, privileged=True)}
    channels = E.stacked_channels(E.esra_geometry_channels(layout()), FRAME, frames)
    cfg = dict(rollouts=4, learning_epochs=2, mini_batches=2, learning_rate=1e-3, grad_norm_clip=1.,
               clip_predicted_values=True, value_clip=.2, entropy_loss_scale=0.,
               state_preprocessor=ESRAStateScaler,
               state_preprocessor_kwargs={"size": frames * FRAME, "device": "cpu", "unclipped": channels},
               value_preprocessor=RunningStandardScaler, value_preprocessor_kwargs={"size": 1, "device": "cpu"},
               experiment=dict(write_interval=0, checkpoint_interval=0))
    kwargs = {}
    if agent_class is ESRAPPO:
        kwargs["esra_env"] = env or TinyEnv(settings or {})
    agent = agent_class(models=models, memory=RandomMemory(4, 8, device="cpu"), cfg=cfg,
                        observation_space=frames * FRAME, action_space=ACTIONS, device="cpu", **kwargs)
    if agent_class is not ESRAPPO:
        models["policy"].attach_state_scaler(agent._state_preprocessor)
    agent.init()
    return agent


def run_rollout(agent, start=0, missing=None):
    """Transitions in SequentialTrainer's order (act and record without gradients)."""
    for step in range(start, start + 4):
        states, next_states = raw_states(8, seed=10 + step), raw_states(8, seed=20 + step)
        if missing is not None:
            states[:, agent.missing_pose_index] = missing
            next_states[:, agent.missing_pose_index] = missing
        torch.manual_seed(100 + step)
        with torch.no_grad():
            actions = agent.act(states, step, 100)[0]
            agent.record_transition(states=states, actions=actions,
                                    rewards=torch.randn(8, 1, generator=torch.Generator().manual_seed(step)),
                                    next_states=next_states, terminated=torch.zeros(8, 1, dtype=torch.bool),
                                    truncated=torch.zeros(8, 1, dtype=torch.bool), infos={}, timestep=step,
                                    timesteps=100)
        agent.post_interaction(step, 100)
    return agent


def latest(agent, name):
    return agent.tracking_data[name][-1]


class AgentTests(unittest.TestCase):
    def test_fixed_wrist_skips_ignored_actions_and_keeps_value_targets(self):
        env = TinyEnv({"supervision": True})
        env.perception = SimpleNamespace(wrist_only=True)
        env.perception_obs_index = ESRA_INDEX - 1
        agent = make_agent(ESRAPPO, env=env)
        before_policy = copy.deepcopy(agent.policy.state_dict())
        before_value = copy.deepcopy(agent.value.state_dict())
        run_rollout(agent, missing=torch.ones(8))
        self.assertTrue(all(torch.equal(before_policy[k], v) for k, v in agent.policy.state_dict().items()))
        self.assertTrue(any(not torch.equal(before_value[k], v) for k, v in agent.value.state_dict().items()))
        self.assertEqual(latest(agent, "Loss / Policy loss"), 0.)

        original = agent._esra_objective
        controlled = []

        def check_rows(outputs, states, lam):
            self.assertFalse(states[:, env.perception_obs_index].any())
            controlled.append(len(states))
            return original(outputs, states, lam)

        agent._esra_objective = check_rows
        run_rollout(agent, start=4, missing=torch.arange(8) % 2)
        self.assertEqual(sum(controlled), 4 * 4 * 2)  # visible rows x rollout x epochs
        self.assertTrue(any(not torch.equal(before_policy[k], v) for k, v in agent.policy.state_dict().items()))

    def test_without_supervision_the_update_equals_ppo(self):
        plain = run_rollout(make_agent(PPO))
        # The default consWeight is nonzero: it acts only with supervision.
        esra = run_rollout(make_agent(ESRAPPO, {"supervision": False}))
        for (name, a), (_, b) in zip(plain.policy.state_dict().items(), esra.policy.state_dict().items()):
            self.assertTrue(torch.equal(a, b), name)
        for (name, a), (_, b) in zip(plain.value.state_dict().items(), esra.value.state_dict().items()):
            self.assertTrue(torch.equal(a, b), name)
        self.assertEqual(latest(esra, "ESRA / lambda"), 0.)
        self.assertIn("ESRA / attention entropy (normalized)", esra.tracking_data)
        self.assertIn("ESRA / selection accuracy", esra.tracking_data)  # logged even without supervision
        self.assertFalse(esra.policy.esra_previous_attention)

    def test_supervision_trains_the_selector_and_logs(self):
        unsupervised = run_rollout(make_agent(ESRAPPO, {"supervision": False, "consWeight": 0.}))
        supervised = run_rollout(make_agent(ESRAPPO, {"supervision": True, "auxWeight": 1.}))
        self.assertEqual(latest(supervised, "ESRA / lambda"), 1.)
        self.assertEqual(latest(supervised, "ESRA / gate open"), 1.)
        for name in ("loss sel", "loss tau", "loss pos", "loss cons", "aux grad norm", "tau MAE (s)"):
            self.assertIn("ESRA / " + name, supervised.tracking_data)
        before = unsupervised.policy.esra_selector.tau_head.weight
        self.assertFalse(torch.equal(before, supervised.policy.esra_selector.tau_head.weight))
        # L_cons alone: supervision with the lambda terms at zero.
        commitment = run_rollout(make_agent(ESRAPPO, {"supervision": True, "auxWeight": 0.}))
        self.assertIn("ESRA / loss cons", commitment.tracking_data)
        self.assertTrue(torch.equal(before, commitment.policy.esra_selector.tau_head.weight))

    def test_gate_waits_for_the_online_t_and_latches(self):
        env = TinyEnv({"supervision": True}, learner=object(), validation={"learned_mae": .5})
        agent = make_agent(ESRAPPO, env=env)
        self.assertEqual(agent.esra_lambda(10), 0.)
        env.margin_validation = {"learned_mae": .2}
        self.assertEqual(agent.esra_lambda(12), 1.)
        env.margin_validation = {"learned_mae": .9}
        self.assertEqual(agent.esra_lambda(20), 1.)
        self.assertAlmostEqual(agent.esra_lambda(65), .5)
        state = agent.esra_schedule.state_dict()
        restored = ESRASchedule()
        restored.load_state_dict(state)
        self.assertEqual((restored.gate_open, restored.gate_step), (True, 12))
        self.assertIn("esra_schedule", agent.checkpoint_modules)

    def test_agent_requires_the_esra_actor_and_scaler(self):
        env = TinyEnv({})
        models = {"policy": Policy(FRAME, ACTIONS, "cpu", FEATURES, 128, None, None, None,
                                   num_future_pose_obs=FUTURE), "value": critic(1)}
        with self.assertRaisesRegex(ValueError, "ESRA-v2 actor"):
            ESRAPPO(models=models, cfg={}, observation_space=FRAME, action_space=ACTIONS, device="cpu",
                    esra_env=env)


# ------------------------------------------------------------------ configuration
def d1_config(**esra):
    cfg = config_utils.load_cfg(ROOT / "data/cfg/DQ_teacher_d1_piper.yaml")
    cfg["env"]["robotProfile"] = "d1_piper_l"
    cfg["env"]["posePrediction"]["horizons"] = list(HORIZONS)
    cfg["env"]["margin"]["reachModel"] = "new:mlp"
    cfg["env"]["esra"].update(esra)
    return cfg


class ConfigurationTests(unittest.TestCase):
    def test_yaml_section_equals_the_defaults(self):
        cfg = yaml.safe_load((ROOT / "data/cfg/DQ_teacher_d1_piper.yaml").read_text())
        self.assertEqual(cfg["env"]["esra"], config_utils.ESRA_DEFAULTS)
        self.assertEqual(config_utils.validate_esra_config({}), config_utils.ESRA_DEFAULTS)

    def test_requirements(self):
        valid = d1_config(enabled=True, supervision=True, privilegedCritic=True)
        self.assertTrue(config_utils.validate_esra_config(valid["env"])["supervision"])
        cases = (
            ({"supervision": True}, {}, "requires env.esra.enabled"),
            ({"privilegedCritic": True}, {"reachModel": ""}, "reachModel"),
            ({"enabled": True}, {"horizons": [.6, 1.2]}, "maxHorizon"),
            ({"enabled": True}, {"robotProfile": "b1z1"}, "D1/Piper"),
            ({"enabled": True}, {"rpy": True}, "rotation6d"),
            ({"enabled": True}, {"prediction": False}, "EKF"),
            ({"tokenDim": 0}, {}, "tokenDim"),
            ({"selWeight": -1.}, {}, "selWeight"),
            ({"annealEndFraction": 1.5}, {}, "annealEndFraction"),
            ({"unknown": 1}, {}, "unknown"),
        )
        for esra, change, message in cases:
            with self.subTest(message=message):
                cfg = d1_config(**esra)
                if "reachModel" in change:
                    cfg["env"]["margin"]["reachModel"] = change["reachModel"]
                if "horizons" in change:
                    cfg["env"]["posePrediction"]["horizons"] = change["horizons"]
                if "robotProfile" in change:
                    cfg["env"]["robotProfile"] = change["robotProfile"]
                if "rpy" in change:
                    cfg["env"]["armOrientationRepresentation"] = "rpy"
                if "prediction" in change:
                    cfg["env"]["posePrediction"]["enabled"] = False
                with self.assertRaisesRegex(ValueError, message):
                    config_utils.validate_esra_config(cfg["env"])

    def test_cli_flags_override_the_yaml_and_the_last_flag_wins(self):
        cfg = d1_config()
        args = config_utils.get_params(["--esra", "--esra_supervision", "--esra_privileged_critic",
                                        "--esra_aux_weight", "0.2", "--esra_cons_weight", "0",
                                        "--no_esra_privileged_critic"])
        settings = config_utils.apply_esra_config(cfg, args)
        self.assertTrue(settings["enabled"] and settings["supervision"])
        self.assertFalse(settings["privilegedCritic"])
        self.assertEqual((settings["auxWeight"], settings["consWeight"]), (.2, 0.))
        self.assertEqual(cfg["env"]["esra"], settings)
        self.assertIsNone(config_utils.get_params([]).esra)

    def test_launcher_passes_the_2x2_flags_and_the_token_horizons(self):
        output = subprocess.check_output(
            ["bash", str(ROOT / "train_teacher_d1_piper_ekf.sh"), "--dry-run", "--no-wandb", "--esra",
             "--future_pose_horizons", "0.30", "0.60", "0.90", "--reach_model", "new:mlp", "--reach_online",
             "--esra_privileged_critic", "--esra_supervision", "--margin_reward"], cwd="/tmp", text=True)
        command = next(line[len("Command: "):] for line in output.splitlines() if line.startswith("Command: "))
        args = config_utils.get_params(shlex.split(command)[2:])
        cfg = config_utils.load_cfg(ROOT / args.cfg_file)
        config_utils.configure_teacher_experiment(cfg, args)
        config_utils.apply_pose_prediction_config(cfg, args)
        config_utils.apply_margin_config(cfg, args)
        config_utils.validate_teacher_robot_config(cfg, args)
        settings = config_utils.apply_esra_config(cfg, args)
        self.assertEqual(cfg["env"]["posePrediction"]["horizons"], [.3, .6, .9])
        self.assertTrue(settings["enabled"] and settings["supervision"] and settings["privilegedCritic"])
        self.assertTrue(cfg["env"]["margin"]["reward"])


if __name__ == "__main__":
    unittest.main()
