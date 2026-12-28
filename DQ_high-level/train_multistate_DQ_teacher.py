from isaacgym import gymapi
from isaacgym import gymtorch
from isaacgym.torch_utils import *

import numpy as np
from copy import deepcopy
import torch
import os
import json
import re
from pathlib import Path
from termcolor import cprint
import torch.nn as nn
from skrl.models.torch import Model, GaussianMixin, DeterministicMixin
from skrl.memories.torch import RandomMemory
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.resources.schedulers.torch import KLAdaptiveRL
from skrl.trainers.torch import SequentialTrainer
from skrl.utils import set_seed

from envs import *    #import b1z1_pickmulti.py
from PredictPiontTransform.predictpoint_mul import PredictPoint
from utils.config import (load_cfg, get_params, copy_cfg, configure_teacher_experiment,
                          teacher_run_end, apply_pose_prediction_config, apply_actor_history_config,
                          apply_action_scaling_config, apply_reward_options, apply_margin_config,
                          apply_ee_delta_limits, apply_critic_history_config, saved_history_frames,
                          teacher_robot_start_pose, validate_teacher_robot_config, apply_esra_config,
                          select_objects, apply_velocity_obs_config, apply_perception_config, validate_shape_bank,
                          apply_hybrid_grasp_config, validate_hybrid_grasp_config,
                          stable_grip_config, pose_prior_config, POSE_PRIOR_ARGS, YAW_CURRICULUM_DEFAULTS)
import utils.wrapper as wrapper
import time
from legged_gym.envs.manip_loco.b1z1_config import B1Z1RoughCfg
from modules.predictattention import PredictAttentionSelector, teacher_gfm_kwargs
from modules.hybrid_grasp import HybridGraspMixin
from utils.tsil_checkpoint import (TemporalCheckpointMetadata, read_temporal_checkpoint,
                                   restore_temporal_arguments)
# Re-exported: rollout scripts import get_predict_point from this entry point.
from utils.grasp_candidates import get_predict_point


def checkpoint_step(path, required=False):
    match = re.search(r"_(\d+)\.pt$", str(path))
    if match:
        return int(match.group(1))
    if required:
        raise ValueError("Training resume requires a numbered agent_<step>.pt checkpoint")
    return 0


def restore_eval_arguments(args):
    """Use the saved observation/control flags when evaluating a new-format run."""
    run_dir = Path(args.checkpoint).resolve().parent.parent
    metadata_path = run_dir / "teacher_run.json"
    if not metadata_path.is_file():
        return
    with metadata_path.open() as stream:
        metadata = json.load(stream)
    saved = metadata.get("arguments", {})
    for name in ("roboinfo", "observe_gait_commands", "small_value_set_zero", "no_feature",
                 "mask_arm", "pitch_control", "rand_control", "arm_delay", "rand_cmd_scale",
                 "rand_depth_clip", "stop_pick", "use_tanh", "last_commands", "no_velocity_obs",
                 "velocity_obs", "critic_time_obs", "actor_history_frames", "action_scaling",
                 "critic_reward_state"):
        if name in saved:
            setattr(args, name, saved[name])
    # Frame counts come from the run itself (its saved YAML for older runs, which
    # used one critic frame), never from the YAML passed for evaluation.
    args.actor_history_frames, args.critic_history_frames = saved_history_frames(args.checkpoint)


def teacher_config_path(args, is_eval=False, strict_eval=False):
    if args.cfg_file:
        return args.cfg_file
    if is_eval and args.checkpoint:
        run_dir = Path(args.checkpoint).resolve().parent.parent
        metadata_path = run_dir / "teacher_run.json"
        if metadata_path.is_file():
            with metadata_path.open() as stream:
                config_name = json.load(stream).get("config_file", "DQ_teacher.yaml")
            candidate = run_dir / Path(config_name).name
            if candidate.is_file():
                return str(candidate)
        candidate = run_dir / "DQ_teacher.yaml"
        if candidate.is_file():
            return str(candidate)
    if strict_eval:
        raise ValueError("No saved teacher YAML found beside the checkpoint; specify --cfg_file explicitly")
    if getattr(args, "robot_profile", None) == "d1_piper_l":
        return "data/cfg/DQ_teacher_d1_piper.yaml"
    return "data/cfg/DQ_teacher.yaml"

def create_env(cfg, args, camera_6p_tensor, grasp_cv_tensor, cube_init_tensor ):
    apply_pose_prediction_config(cfg, args)
    history_frames = apply_actor_history_config(cfg, args)
    critic_frames = apply_critic_history_config(cfg, args)
    cfg_terrain = B1Z1RoughCfg()

    cfg["env"]["enableDebugVis"] = args.debugvis
    cfg["env"]["cameraMode"] = "full"
    cfg["env"]["smallValueSetZero"] = args.small_value_set_zero
    if args.last_commands:
        cfg["env"]["lastCommands"] = True
    if args.record_video:
        cfg["record_video"] = True
    if args.control_freq is not None:
        cfg["env"]["controlFrequencyLow"] = int(args.control_freq)
    robot_start_pose = teacher_robot_start_pose(cfg["env"], is_eval=args.eval)
    if cfg["env"].get("robotProfile", "b1z1") == "d1_piper_l":
        from envs.d1_piper_pickmulti import D1PiperPickMulti
        task_class = D1PiperPickMulti
    else:
        task_class = eval(args.task)
    _env = task_class(cfg=cfg, rl_device=args.rl_device, sim_device=args.sim_device,
                         graphics_device_id=args.graphics_device_id, headless=args.headless, 
                         use_roboinfo=args.roboinfo, observe_gait_commands=args.observe_gait_commands, no_feature=args.no_feature, mask_arm=args.mask_arm, pitch_control=args.pitch_control,
                         rand_control=args.rand_control, arm_delay=args.arm_delay, robot_start_pose=robot_start_pose,
                         rand_cmd_scale=args.rand_cmd_scale, rand_depth_clip=args.rand_depth_clip, stop_pick=args.stop_pick, table_height=args.table_height, eval=args.eval,
                         camera_6p_tensor=camera_6p_tensor, grasp_cv_tensor=grasp_cv_tensor, cube_init_tensor=cube_init_tensor, cfg_terrain = cfg_terrain)
    # the step under is just to add some property to _env , just a small extension of _env(B1Z1PickMulti class)
    wrapped_env = wrapper.IsaacGymPreview3Wrapper(_env, actor_history_frames=history_frames,
                                                  critic_history_frames=critic_frames)
    return wrapped_env

def stacked_history_frames(num_observations, actor_history_frames, critic_history_frames):
    """Raw frames per stacked observation: max(actor, critic); each model reads its newest ones."""
    for name, frames in (("actor_history_frames", actor_history_frames),
                         ("critic_history_frames", critic_history_frames)):
        if type(frames) is not int or frames < 1:
            raise ValueError(f"{name} must be a positive integer (including the current frame)")
    stacked = max(actor_history_frames, critic_history_frames)
    if num_observations % stacked:
        raise ValueError("the stacked history frames must evenly divide the observation width")
    return stacked


def init_teacher_history(model, actor_frames, critic_frames, num_features, encode_dim, static_feature_size):
    """New D1 stacks [object, frame_0, ..., frame_N]. Legacy frames each contain the object."""
    if static_feature_size not in (0, num_features):
        raise ValueError("The shared prefix must contain the full object feature")
    model.static_feature_size = static_feature_size
    model.frame_feature_size = num_features - static_feature_size
    model.static_encode_dim = encode_dim if static_feature_size else 0
    history_width = model.num_observations - static_feature_size
    model.stacked_history_frames = stacked_history_frames(history_width, actor_frames, critic_frames)
    model.frame_observations = history_width // model.stacked_history_frames


def margin_token_slice(body_width, notrain_obs_num, num_actions, num_features, margin_index,
                       margin_tokens, margin_token_dim, margin_scalars):
    """Slice of the margin tokens inside the state block, or None without them.

    margin_index counts from the end of the frame (like critic_time_index); the
    block holds margin_scalars values, then margin_tokens x margin_token_dim.
    """
    if margin_index is None:
        return None
    width = margin_scalars + margin_tokens * margin_token_dim
    position = body_width + margin_index + notrain_obs_num + num_actions
    if (num_features <= 0 or margin_tokens <= 0 or margin_token_dim <= 0 or margin_scalars < 0
            or position < 6 or position + width > body_width):
        raise ValueError("margin_index/tokens must point inside the teacher state block")
    return slice(position + margin_scalars, position + width)


def margin_tokens_from(state_block, token_slice, num_tokens, token_dim):
    if token_slice is None:
        return None
    return state_block[..., token_slice].reshape(-1, num_tokens, token_dim)


def gfm_history_inputs(model, states, frames, strip_blocks):
    """GFM over each selected frame. Only the attention queries need a broadcast copy."""
    batch_shape = states.shape[:-1]
    width = model.frame_observations
    history = states[..., -frames * width:]
    if not model.num_features:
        return history
    frame = history.reshape(-1, width)
    body = frame[:, model.frame_feature_size:-model.notrain_obs_num - model.num_actions]
    actions = frame[:, -model.num_actions:]
    candidates = frame[:, -model.notrain_obs_num - model.num_actions:-model.num_actions]
    positions, rotations = candidates.chunk(2, dim=-1)
    grasps = torch.cat((positions.reshape(-1, model.cube_object_num, 3),
                        rotations.reshape(-1, model.cube_object_num, 3)), dim=-1)
    if model.static_feature_size:
        feature = model.feature_encoder(states[..., :model.static_feature_size].reshape(-1, model.num_features))
        query_feature = feature[:, None, :].expand(-1, frames, -1).reshape(-1, model.encode_dim)
    else:
        query_feature = model.feature_encoder(frame[:, :model.num_features])
    selected = model.attention_forward(
        grasps=grasps, obj_feat=query_feature, pose=body[:, :6],
        future_pose_obs=frame[:, model.future_pose_slice] if model.future_pose_dim else None,
        tokens=margin_tokens_from(body, model.margin_token_slice, model.num_tokens, model.token_dim))
    for start, size in strip_blocks:
        body = torch.cat((body[:, :start], body[:, start + size:]), dim=-1)
    if model.static_feature_size:
        dynamic = torch.cat((body, actions, selected), dim=-1).reshape(feature.shape[0], -1)
        combined = torch.cat((dynamic, feature), dim=-1)
    else:
        combined = torch.cat((body, actions, query_feature, selected), dim=-1)
    return combined.reshape(*batch_shape, -1)


# define models (stochastic and deterministic models) using mixins
class Policy(GaussianMixin, Model, PredictAttentionSelector):
    def __init__(self, observation_space, action_space, device, num_features, encode_dim, camera_6p_tensor, grasp_cv_tensor, cube_init_tensor,
                  use_tanh=False, clip_actions=False,
                 clip_log_std=True, min_log_std=-20, max_log_std=2, reduction="sum", deterministic=False,
                 num_future_pose_obs=0, num_tsil_obs=0, critic_time_index=None, actor_history_frames=1,
                 action_scaling="legacy", critic_state_index=None, critic_state_width=0,
                 margin_index=None, margin_tokens=0, margin_token_dim=0, margin_scalars=0,
                 critic_history_frames=1, esra=None, esra_index=None, esra_width=0,
                 critic_truth_index=None, critic_truth_width=0, static_feature_size=0):
        Model.__init__(self, observation_space, action_space, device)
        init_teacher_history(self, actor_history_frames, critic_history_frames,
                             num_features, encode_dim, static_feature_size)
        if action_scaling not in ("legacy", "normalized"):
            raise ValueError("action_scaling must be legacy or normalized")
        # normalized: the environment executes clip(a, -1, 1) * physical limit, so
        # a standard deviation above 1 would exceed the whole executed range.
        normalized_actions = action_scaling == "normalized"
        if normalized_actions:
            max_log_std = min(max_log_std, 0.0)
        self.action_scaling = action_scaling
        self.actor_history_frames = actor_history_frames
        transform_func = torch.distributions.transforms.TanhTransform() if use_tanh else None
        GaussianMixin.__init__(self, clip_actions, clip_log_std, min_log_std, max_log_std, reduction, transform_func=transform_func, deterministic=deterministic)
        # ESRA-v2 (modules/esra.py, env.esra) replaces the GFM of the actor.
        esra = esra or {}
        self.esra_enabled = bool(esra.get("enabled", False))
        if self.esra_enabled:
            if margin_index is not None:
                raise ValueError("ESRA-v2 replaces the GFM; it does not combine with margin tokens")
            # skrl's Model.__init__ reaches PredictAttentionSelector.__init__ through the
            # MRO with its defaults: drop those GFM layers, unused by this actor.
            for name in ("key_proj", "value_proj", "query_proj", "output_proj"):
                self._modules.pop(name, None)
            self.future_pose_dim = self.token_dim = self.num_tokens = 0
        else:
            PredictAttentionSelector.__init__(self, d_model=64, obj_feat_dim=encode_dim or 128,
                                              future_pose_dim=num_future_pose_obs - 1 if num_future_pose_obs else 0,
                                              token_dim=margin_token_dim if margin_index is not None else 0,
                                              num_tokens=margin_tokens if margin_index is not None else 0)

        self.to(device)
        self.num_features = num_features # 1024
        self.encode_dim = encode_dim # 128
        self.cube_object_num = 30  # Candidate grasps per object, not the number of object assets.
        self.notrain_obs_num = 3*self.cube_object_num + 3*self.cube_object_num # 30 cube's pos + rpy feature_num
        # Layout: current state, EKF poses + valid, optional TSIL, grasps, last action.
        # GFM consumes only the poses; skip the forecast block's final valid channel.
        future_end = -(self.notrain_obs_num + self.num_actions + num_tsil_obs)
        self.future_pose_slice = slice(future_end - num_future_pose_obs, future_end - 1)
        # Critic-only channels (episode progress, hidden reward state) are removed
        # from the actor's MLP input; store their positions within that input slice.
        body_width = self.frame_observations - self.frame_feature_size - self.notrain_obs_num - self.num_actions
        self.critic_time_position = None
        if critic_time_index is not None:
            position = body_width + critic_time_index + self.notrain_obs_num + self.num_actions
            if num_features <= 0 or not 6 <= position < body_width:
                raise ValueError("critic_time_index must point inside the teacher state block")
            self.critic_time_position = position
        self.critic_state_position = None
        if critic_state_index is not None:
            position = body_width + critic_state_index + self.notrain_obs_num + self.num_actions
            if (num_features <= 0 or type(critic_state_width) is not int or critic_state_width <= 0
                    or position < 6 or position + critic_state_width > body_width):
                raise ValueError("critic_state_index/width must point inside the teacher state block")
            self.critic_state_position = position
        # Margin tokens go to the GFM only; the margin scalars stay in the MLP input.
        self.margin_token_slice = margin_token_slice(body_width, self.notrain_obs_num, self.num_actions,
                                                     num_features, margin_index, margin_tokens,
                                                     margin_token_dim, margin_scalars)
        # ESRA-v2 privileged interception block: labels of the auxiliary losses and
        # critic input; the actor reads it only as the simulation upper bound.
        self.esra_position = None
        self.esra_label_channels = None
        if esra_index is not None:
            position = body_width + esra_index + self.notrain_obs_num + self.num_actions
            if (num_features <= 0 or type(esra_width) is not int or esra_width <= 0
                    or position < 6 or position + esra_width > body_width):
                raise ValueError("esra_index/width must point inside the teacher state block")
            self.esra_position = position
            # Raw channels of the newest frame in the stacked state (utils/esra_ppo.py).
            start = self.num_observations + esra_index
            self.esra_label_channels = slice(start, start + esra_width)
        # env.perception: the true object pose, for the critic only.
        self.critic_truth_position = None
        if critic_truth_index is not None:
            position = body_width + critic_truth_index + self.notrain_obs_num + self.num_actions
            if (num_features <= 0 or type(critic_truth_width) is not int or critic_truth_width <= 0
                    or position < 6 or position + critic_truth_width > body_width):
                raise ValueError("critic_truth_index/width must point inside the teacher state block")
            self.critic_truth_position = position
        # (position, width), removed from the highest position down so that each
        # cut leaves the earlier positions unchanged.
        blocks = []
        if self.critic_truth_position is not None:
            blocks.append((self.critic_truth_position, critic_truth_width))
        if self.critic_time_position is not None:
            blocks.append((self.critic_time_position, 1))
        if self.critic_state_position is not None:
            blocks.append((self.critic_state_position, critic_state_width))
        if self.margin_token_slice is not None:
            blocks.append((self.margin_token_slice.start, margin_tokens * margin_token_dim))
        if self.esra_position is not None and not esra.get("privilegedActor", False):
            blocks.append((self.esra_position, esra_width))
        blocks.sort(reverse=True)
        if any(low + width > high for (high, _), (low, width) in zip(blocks, blocks[1:])):
            raise ValueError("Critic-only observation channels must not overlap")
        self.critic_only_blocks = tuple(blocks)

        if num_features > 0:
            self.feature_encoder = nn.Sequential(nn.Linear(self.num_features, 512), # input : (envs,1024), output : (envs,512)
                                                  nn.ELU(),
                                                  nn.Linear(512, self.encode_dim),) # input : (envs,512), output : (envs,128)
        critic_only_width = sum(width for _, width in self.critic_only_blocks)
        # Per frame: GFM output (6) or, with ESRA-v2, nothing; ESRA's readout z
        # is computed on the newest frame only and appended once after the frames.
        selector_width = 0 if self.esra_enabled else 6
        self.actor_frame_dim = (body_width + self.num_actions + selector_width - critic_only_width
                                + self.encode_dim - self.static_encode_dim
                                if num_features > 0 else self.frame_observations)
        readout_width = 0
        self.esra_previous_attention = False  # set by ESRAPPO while it needs L_cons
        self.esra_last = None
        object.__setattr__(self, "_esra_scaler", None)  # the agent's preprocessor; not a submodule
        if self.esra_enabled:
            from modules.esra import (ESRASelector, esra_geometry_channels, esra_query_channels,
                                      validate_esra_layout)
            if num_features <= 0:
                raise ValueError("ESRA-v2 needs the object features")
            layout = validate_esra_layout(esra["layout"])
            if layout["frame_width"] != self.frame_observations:
                raise ValueError("ESRA-v2 frame layout does not match the observation frame")
            self.esra_layout = layout
            query_channels = esra_query_channels(layout)
            self.esra_selector = ESRASelector(
                self.encode_dim, len(query_channels), layout["horizons"],
                num_candidates=layout["num_candidates"], token_dim=esra.get("tokenDim", 32),
                readout_dim=esra.get("readoutDim", 32), velocity_floor=esra.get("velocityFloor", .15),
                max_horizon=esra.get("maxHorizon", .9), checkpoint_tokens=esra.get("checkpointTokens", False))
            self.register_buffer("esra_query_channels", torch.tensor(query_channels), persistent=False)
            self.esra_geometry_channels = esra_geometry_channels(layout)
            readout_width = self.esra_selector.readout_dim
        input_width = self.actor_frame_dim * actor_history_frames + self.static_encode_dim + readout_width
        self.net = nn.Sequential(nn.Linear(input_width, 512),
                            nn.ELU(),
                            nn.Linear(512, 256),
                            nn.ELU(),
                            nn.Linear(256, 128),
                            nn.ELU(),
                            nn.Linear(128, self.num_actions)
                            )
        cprint(f"Actor MLP input: {self.actor_frame_dim} x {actor_history_frames} + "
               f"{self.static_encode_dim} static + {readout_width} ESRA = {input_width}", "yellow")

        if normalized_actions:
            # Andrychowicz et al. 2021: start near zero mean with a moderate,
            # state-independent std, here half of each dimension's range.
            self.log_std_parameter = nn.Parameter(torch.full((self.num_actions,), 0.5).log())
            with torch.no_grad():
                self.net[-1].weight.mul_(0.01)
                self.net[-1].bias.zero_()
        else:
            self.log_std_parameter = nn.Parameter(torch.zeros(self.num_actions))

    # ------------------------------------------------------------- ESRA-v2
    def stacked_geometry_channels(self):
        """Absolute scaler indices. Skip the single static prefix on compact D1."""
        return [self.static_feature_size + frame * self.frame_observations + channel
                for frame in range(self.stacked_history_frames) for channel in self.esra_geometry_channels]

    def attach_state_scaler(self, scaler):
        """The agent's state preprocessor (utils/esra_ppo.py: ESRAStateScaler).

        The ESRA actor recovers the unnormalized geometry from it; it stays a
        plain reference, outside this model's parameters and checkpoint.
        """
        if self.esra_enabled:
            channels = torch.tensor(self.stacked_geometry_channels(), device=scaler.running_mean.device)
            mask = getattr(scaler, "unclipped_mask", None)
            if mask is None or not bool(mask[channels].all()):
                raise ValueError("The ESRA-v2 actor needs ESRAStateScaler with its geometry channels unclipped")
        object.__setattr__(self, "_esra_scaler", scaler)

    def _esra_frame(self, states, frame, obj_feat):
        """Selector output for stacked frame `frame` (0 = oldest) of normalized states [B, stacked width]."""
        scaler = self._esra_scaler
        if scaler is None:
            raise RuntimeError("The ESRA-v2 actor needs the agent's state preprocessor (attach_state_scaler)")
        width, layout = self.frame_observations, self.esra_layout
        start = self.static_feature_size + frame * width
        normalized = states[:, start:start + width]
        raw = scaler.unnormalize(normalized, start)
        candidates, horizons = layout["num_candidates"], len(layout["horizons"])

        def block(key, size):
            return raw[:, layout[key]:layout[key] + size]

        return self.esra_selector(
            obj_feat, block("object_pose", 6), block("future_poses", 6 * horizons).reshape(-1, horizons, 6),
            raw[:, layout["future_valid"]] > .5,
            block("grasp_positions", 3 * candidates).reshape(-1, candidates, 3),
            block("grasp_rotations", 3 * candidates).reshape(-1, candidates, 3),
            block("ee_position", 3), block("ee_rotation", 6),
            normalized.index_select(-1, self.esra_query_channels))

    def _compute_esra(self, states, batch_shape):
        """Actor MLP on the newest frames without a selector output, plus ESRA's z of the newest frame."""
        frames, width = self.actor_history_frames, self.frame_observations
        stacked = self.stacked_history_frames
        actor = states[:, -frames * width:].reshape(-1, width)
        state_block = actor[:, self.frame_feature_size:-self.notrain_obs_num - self.num_actions]
        for position, size in self.critic_only_blocks:
            state_block = torch.cat((state_block[:, :position], state_block[:, position + size:]), dim=-1)
        components = [state_block, actor[:, -self.num_actions:]]
        if self.static_feature_size:
            current_feature = self.feature_encoder(states[:, :self.static_feature_size])
        else:
            features = self.feature_encoder(actor[:, :self.num_features])
            components.append(features)
            current_feature = features.reshape(-1, frames, self.encode_dim)[:, -1]
        output = self._esra_frame(states, stacked - 1, current_feature)
        history = torch.cat(components, dim=-1).reshape(-1, self.actor_frame_dim * frames)
        parts = [history, current_feature] if self.static_feature_size else [history]
        inputs = torch.cat([*parts, output["z"]], dim=-1)
        actions = self.net(inputs).reshape(*batch_shape, self.num_actions)
        if self.esra_previous_attention and stacked > 1:
            # sg(alpha_{t-1}) for L_cons. The reset fill repeats the first raw frame,
            # so a pair never spans two episodes (that pair's KL is near 0, not exactly
            # 0: each stacked position has its own normalization statistics).
            with torch.no_grad():
                if self.static_feature_size:
                    previous = current_feature.detach()
                elif frames > 1:
                    previous = features.reshape(-1, frames, self.encode_dim)[:, -2].detach()
                else:
                    offset = (stacked - 2) * width
                    previous = self.feature_encoder(states[:, offset:offset + self.num_features])
                output["previous_attention"] = self._esra_frame(states, stacked - 2, previous)["attention"]
        self.esra_last = {"attention": output["attention"].detach()}
        return actions, self.log_std_parameter, {"esra": output}

    def compute(self, inputs, role):
        batch_shape = inputs["states"].shape[:-1]
        if self.esra_enabled:
            return self._compute_esra(inputs["states"].reshape(-1, inputs["states"].shape[-1]), batch_shape)
        actions = self.net(gfm_history_inputs(self, inputs["states"], self.actor_history_frames,
                                              self.critic_only_blocks))
        return actions, self.log_std_parameter, {}


class HybridGraspPolicy(HybridGraspMixin, Policy):
    """Choose an ESRA grasp and condition the continuous D1 action on it."""


class Value(DeterministicMixin, Model, PredictAttentionSelector):
    def __init__(self, observation_space, action_space, device, num_features, encode_dim, camera_6p_tensor, grasp_cv_tensor, cube_init_tensor,
                 num_future_pose_obs=0, num_tsil_obs=0, critic_time_index=None, actor_history_frames=1,
                 critic_state_index=None, critic_state_width=0,
                 margin_index=None, margin_tokens=0, margin_token_dim=0, margin_scalars=0,
                 critic_history_frames=1, esra=None, esra_index=None, esra_width=0,
                 critic_truth_index=None, critic_truth_width=0, static_feature_size=0):
        # The critic-only indices need no handling here: the value MLP consumes
        # the whole state block, including the progress and reward-state channels
        # and the true object pose of env.perception.
        # The exception is the ESRA privileged block without esra.privilegedCritic.
        # The critic keeps the GFM even with the ESRA-v2 actor.
        Model.__init__(self, observation_space, action_space, device)
        init_teacher_history(self, actor_history_frames, critic_history_frames,
                             num_features, encode_dim, static_feature_size)
        # 1 (every run before criticHistoryFrames): the newest frame only, the original critic.
        self.critic_history_frames = critic_history_frames
        DeterministicMixin.__init__(self)
        PredictAttentionSelector.__init__(self, d_model=64, obj_feat_dim=encode_dim or 128,
                                          future_pose_dim=num_future_pose_obs - 1 if num_future_pose_obs else 0,
                                          token_dim=margin_token_dim if margin_index is not None else 0,
                                          num_tokens=margin_tokens if margin_index is not None else 0)

        self.to(device)

        self.num_features = num_features # 1024
        self.encode_dim = encode_dim # 128
        self.cube_object_num = 30  # Candidate grasps per object, not the number of object assets.
        self.notrain_obs_num = 3*self.cube_object_num + 3*self.cube_object_num # 30 cube's pos + rpy feature_num
        future_end = -(self.notrain_obs_num + self.num_actions + num_tsil_obs)
        self.future_pose_slice = slice(future_end - num_future_pose_obs, future_end - 1)
        # The critic MLP keeps the whole state block, tokens included; its GFM also attends to them.
        body_width = self.frame_observations - self.frame_feature_size - self.notrain_obs_num - self.num_actions
        self.margin_token_slice = margin_token_slice(body_width, self.notrain_obs_num, self.num_actions,
                                                     num_features, margin_index, margin_tokens,
                                                     margin_token_dim, margin_scalars)
        # (position, width) blocks the critic does not read: the ESRA privileged
        # block unless esra.privilegedCritic (it is present for the labels).
        self.critic_strip_blocks = ()
        if esra_index is not None and not (esra or {}).get("privilegedCritic", False):
            position = body_width + esra_index + self.notrain_obs_num + self.num_actions
            if (num_features <= 0 or type(esra_width) is not int or esra_width <= 0
                    or position < 6 or position + esra_width > body_width):
                raise ValueError("esra_index/width must point inside the teacher state block")
            self.critic_strip_blocks = ((position, esra_width),)
        strip_width = sum(width for _, width in self.critic_strip_blocks)

        if num_features > 0:
            self.feature_encoder = nn.Sequential(nn.Linear(self.num_features, 512), # input : (envs,1024), output : (envs,512)
                                                  nn.ELU(),
                                                  nn.Linear(512, self.encode_dim),) # input : (envs,512), output : (envs,128)
        self.critic_frame_dim = (body_width + self.num_actions + 6 - strip_width
                                 + self.encode_dim - self.static_encode_dim
                                 if num_features > 0 else self.frame_observations)
        input_width = self.critic_frame_dim * critic_history_frames + self.static_encode_dim
        self.net = nn.Sequential(nn.Linear(input_width, 512),
                            nn.ELU(),
                            nn.Linear(512, 256),
                            nn.ELU(),
                            nn.Linear(256, 128),
                            nn.ELU(),
                            nn.Linear(128, 1))
        cprint(f"Critic MLP input: {self.critic_frame_dim} x {critic_history_frames} + "
               f"{self.static_encode_dim} static = {input_width}", "yellow")

        self.log_std_parameter = nn.Parameter(torch.zeros(self.num_actions))

    def compute(self, inputs, role):
        values = self.net(gfm_history_inputs(self, inputs["states"], self.critic_history_frames,
                                             self.critic_strip_blocks))
        return values, {}


def get_trainer(is_eval=False, strict_eval=False, argv=None, enable_camera_sensors=False):
    args = get_params(argv)
    args.eval = is_eval
    if strict_eval:
        if not args.checkpoint or args.resume:
            raise ValueError("Strict evaluation requires --checkpoint and does not accept --resume")
    if is_eval and args.checkpoint:
        restore_eval_arguments(args)
    temporal_metadata = None
    if is_eval and args.checkpoint:
        temporal_metadata = read_temporal_checkpoint(args.checkpoint)
        if temporal_metadata is not None:
            restore_temporal_arguments(args, temporal_metadata)
    set_seed(args.seed)
    args.wandb = args.wandb and (not args.eval) and (not args.debug)
    if not is_eval and args.sgs_mode in ("uniform", "sgs") and (args.resume or args.checkpoint):
        raise ValueError("SGS/uniform-bank training starts from scratch; sampler resume is not implemented")
    embedded_config = temporal_metadata is not None and args.cfg_file is None
    file_path = ("data/cfg/DQ_teacher.yaml" if embedded_config else
                 teacher_config_path(args, is_eval=is_eval, strict_eval=strict_eval))
    cfg_file = Path(file_path).name
    
    if args.resume:
        experiment_dir = os.path.join(args.experiment_dir, args.wandb_name)
        checkpoint_dir = os.path.join(experiment_dir, "checkpoints")
        pt_files = os.listdir(checkpoint_dir)
        pt_files = [file for file in pt_files if file.endswith(".pt") and (not file.startswith("best"))]
        # Find the latest checkpoint
        checkpoint_steps = 0
        if len(pt_files) > 0:
            args.checkpoint = os.path.join(checkpoint_dir, sorted(pt_files, key=lambda x: int(x.split("_")[-1].split(".")[0]))[-1])
            checkpoint_steps = int(args.checkpoint.split("_")[-1].split(".")[0])
        cfg_files = os.listdir(experiment_dir)
        cfg_files = [file for file in cfg_files if file.endswith(".yaml")]
        if len(cfg_files) > 0 and args.cfg_file is None:
            cfg_file = cfg_files[0]
            file_path = os.path.join(experiment_dir, cfg_file)
        
        print("Find the latest checkpoint: ", args.checkpoint)
    cprint(f"Training script: {os.path.realpath(__file__)}", "yellow")
    cprint(f"Using config file: {os.path.realpath(file_path)}", "red")
        
    cfg = deepcopy(temporal_metadata["config"]) if embedded_config else load_cfg(file_path)
    # Standalone callers pass their own argv; the environment must not reparse
    # the launcher's CLI to recover the reward/online-learning schedule.
    cfg["env"]["totalTimesteps"] = args.timesteps
    if enable_camera_sensors:
        # Offscreen rollout cameras need a graphics context even without a viewer.
        cfg["enableCameraSensors"] = True
    configure_teacher_experiment(cfg, args, is_eval=is_eval, strict_eval=strict_eval)
    asset = cfg["env"]["asset"]
    if args.shape_bank or "shapeBankSha256" in asset:
        validate_shape_bank(asset)
        cprint(f"Shape bank: {asset['shapeBank']} ({asset['shapeBankSha256']})", "yellow")
    # Record the resolved frame counts in teacher_run.json, not only the CLI values.
    args.actor_history_frames = cfg["env"]["actorHistoryFrames"]
    args.critic_history_frames = cfg["env"]["criticHistoryFrames"]
    cprint(f"Teacher history frames: actor {args.actor_history_frames}, "
           f"critic {args.critic_history_frames}", "yellow")
    if is_eval and cfg["env"]["tsil"]["enabled"] and temporal_metadata is None:
        raise ValueError("TSIL evaluation requires a checkpoint with matching temporal state and normalization")
    prediction_cfg = apply_pose_prediction_config(cfg, args)
    cprint(f"Teacher future pose observations: {prediction_cfg}", "yellow")
    velocity_obs = apply_velocity_obs_config(cfg, args)
    cprint(f"Teacher velocity observations: {'enabled' if velocity_obs else 'disabled'}", "yellow")
    perception = apply_perception_config(cfg, args)
    if perception["enabled"]:
        cprint("Teacher perception (simulated D435 cameras): front {} | wrist {} | in-hand tracking {} | "
               "lost timeout {} s | staleness clip {} s | critic true pose {}".format(
                   perception["frontCamera"], perception["wristCamera"] if perception["wristCamera"]["enabled"]
                   else "off", perception["inHandTracking"], perception["lostTimeout"],
                   perception["stalenessClip"], perception["criticTruePose"]), "yellow")
    else:
        cprint("Teacher perception: ground-truth object pose at every step", "yellow")
    if args.critic_time_obs is not None:
        cfg["env"]["criticTimeObs"] = args.critic_time_obs
    cprint(f"Teacher critic episode-progress input: {'enabled' if cfg['env'].get('criticTimeObs', False) else 'disabled'}", "yellow")
    if args.critic_reward_state is not None:
        cfg["env"]["criticRewardStateObs"] = args.critic_reward_state
    cprint(f"Teacher critic reward-state input: {'enabled' if cfg['env'].get('criticRewardStateObs', False) else 'disabled'}", "yellow")
    reward_options = apply_reward_options(cfg, args)
    cprint(f"Teacher reward options: {reward_options}", "yellow")
    if is_eval and args.checkpoint and args.reach_model is None:
        # A saved run keeps a copy of its T file; use it if the original moved.
        spec = cfg["env"].get("margin", {}).get("reachModel", "")
        saved = Path(args.checkpoint).resolve().parent.parent / "reach_model_initial.pt"
        if (spec and spec != "analytic" and not spec.startswith("new:")
                and not Path(spec).is_file() and saved.is_file()):
            cfg["env"]["margin"]["reachModel"] = str(saved)
    margin_settings = apply_margin_config(cfg, args)
    validate_teacher_robot_config(cfg, args)
    if margin_settings["reachModel"]:
        cprint("Main line A margin: model={reachModel} reward={reward} tokens={tokens} "
               "curriculum={curriculum} online={online}".format(**margin_settings), "yellow")
    # ESRA-v2 (doc/ESRA-v2_具身拦截监督的动态抓取选择_顶会构思方案.md); after the robot,
    # EKF and margin settings it depends on.
    esra_settings = apply_esra_config(cfg, args)
    if esra_settings["enabled"] or esra_settings["privilegedCritic"] or esra_settings["privilegedActor"]:
        cprint("ESRA-v2: actor={enabled} supervision={supervision} privileged critic={privilegedCritic} "
               "privileged actor (upper bound)={privilegedActor}".format(**esra_settings), "yellow")
    # One object, a comma-separated list, or all of asset_multi (also the default).
    multi_obj = select_objects(cfg["env"]["asset"]["asset_multi"], args.object_name)
    cfg["env"]["asset"]["asset_multi"] = multi_obj
    object_indices = [obj["dict_idx"] for obj in multi_obj.values()]
    cprint(f"Using {len(multi_obj)} object asset(s): {', '.join(multi_obj)}", "yellow")
    cfg['env']['wandb'] = args.wandb
    cfg['env']["useTanh"] = args.use_tanh
    action_scaling = apply_action_scaling_config(cfg, args)
    cprint(f"Teacher action scaling: {action_scaling}", "yellow")
    args.arm_step_control = cfg["env"].get("armStepControl", "legacy")
    if args.arm_step_control != "legacy":
        cprint(f"Teacher arm step control: {args.arm_step_control}", "yellow")
    # A saved run's own limits when evaluating its checkpoint (0.02 m / 0.06 rad if it predates them).
    ee_limits = apply_ee_delta_limits(cfg, args.checkpoint if is_eval else None)
    cprint(f"Teacher EE-goal increment limits per step: {ee_limits}", "yellow")
    hybrid_settings = apply_hybrid_grasp_config(cfg, args)
    args.grasp_ablation = cfg["env"].get("graspAblation")
    aligned_esra = args.grasp_ablation == "aligned_t"
    if args.grasp_ablation:
        cprint(f"Teacher grasp ablation: {args.grasp_ablation}", "yellow")
    args.hybrid_grasp = hybrid_settings["enabled"]
    args.hybrid_action_head = hybrid_settings["actionHead"]
    args.hybrid_speed_mode = hybrid_settings["speedMode"]
    args.execution_feedback = hybrid_settings["executionFeedback"]
    grip_settings = stable_grip_config(cfg["env"])
    args.stable_grip = grip_settings["enabled"]
    prior = cfg["env"]["posePrior"]
    # Save the resolved settings in teacher_run.json as well as the experiment YAML.
    for key, flag in POSE_PRIOR_ARGS.items():
        setattr(args, flag, prior[key])
    if args.pose_prior != "off" or args.joint_approach:
        if not esra_settings["enabled"] or args.hybrid_grasp or margin_settings["hits"] == "replay":
            raise ValueError("Pose rewards require direct-action ESRA without Hybrid or HITS replay")
        if not asset.get("shapeBank") or args.no_feature:
            raise ValueError("Pose rewards require a Piper TCP shape bank and object features")
        cprint(f"ESRA pose prior: {prior}", "yellow")
    if args.stable_grip:
        cprint(f"{cfg['env']['D1_bench_task_level']} stable grip: {grip_settings}", "yellow")
    if not is_eval:
        # The run writer intentionally keeps an existing YAML and metadata.
        # Mixing two architectures under the same name would make it unloadable.
        metadata_path = Path(args.experiment_dir) / args.wandb_name / "teacher_run.json"
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text())
            previous = metadata.get("arguments", {})
            if (previous.get("arm_step_control") or "legacy") != args.arm_step_control:
                raise ValueError("RUN_NAME already uses a different arm controller. Use a new run name.")
            if previous.get("grasp_ablation") != args.grasp_ablation:
                raise ValueError("RUN_NAME already uses a different grasp ablation. Use a new run name.")
            if bool(previous.get("hybrid_grasp")) != args.hybrid_grasp:
                raise ValueError("RUN_NAME already belongs to a different hybrid_grasp setting. "
                                 "Use a new run name for the other policy.")
            if args.hybrid_grasp or asset.get("shapeBank") or args.stable_grip or previous.get("stable_grip"):
                saved_cfg = load_cfg(metadata_path.parent / Path(metadata["config_file"]).name)
                old_yaw = {**YAW_CURRICULUM_DEFAULTS, **saved_cfg["env"].get("yawCurriculum", {})}
                new_yaw = cfg["env"].get("yawCurriculum", YAW_CURRICULUM_DEFAULTS)
                if old_yaw != new_yaw and (old_yaw["metrics"] or new_yaw["metrics"]):
                    raise ValueError("RUN_NAME already uses a different yaw curriculum. Use a new run name.")
                saved_prior = pose_prior_config(saved_cfg["env"])
                if (prior["jointApproach"] != saved_prior["jointApproach"] or
                        prior["rayApproach"] != saved_prior["rayApproach"] or
                        (prior["rayApproach"] and any(prior[k] != saved_prior[k]
                                                     for k in ("rayVersion", "rayBeta"))) or
                        (prior["mode"] != "off" or saved_prior["mode"] != "off") and prior != saved_prior):
                    raise ValueError("RUN_NAME already uses a different pose prior. Use a new run name.")
                saved_grip = stable_grip_config(saved_cfg["env"])
                if (args.stable_grip or saved_grip["enabled"]) and (
                        saved_grip != grip_settings or any(
                            saved_cfg["reward"]["scales"].get(k) != cfg["reward"]["scales"].get(k)
                            for k in ("grip", "lifting", "pick_up"))):
                    raise ValueError("RUN_NAME already uses a different grip task. Use a new run name.")
                saved_asset = saved_cfg["env"]["asset"]
                # V4 subsets share a bank hash, but environment IDs map to the
                # selected objects in order. Do not mix their training logs.
                if asset.get("shapeBank") and list(saved_asset["asset_multi"]) != list(multi_obj):
                    raise ValueError("RUN_NAME already uses different objects or a different object order. "
                                     "Choose the original OBJECTS group or a new RUN_NAME.")
                if (saved_asset.get("shapeBank") != asset.get("shapeBank")
                        or saved_asset.get("shapeBankSha256") != asset.get("shapeBankSha256")):
                    raise ValueError("RUN_NAME already uses a different shape bank. Use a new run name.")
                if args.hybrid_grasp and validate_hybrid_grasp_config(saved_cfg["env"]) != hybrid_settings:
                    raise ValueError("RUN_NAME already has different hybrid grasp settings. Use a new run name.")
    if args.hybrid_grasp:
        cprint(f"Teacher hybrid grasp: {hybrid_settings}", "yellow")
    cfg['env']["near_goal_stop"] = args.near_goal_stop
    cfg['env']["obj_move_prob"] = args.obj_move_prob
    if args.debug:
        cfg['env']['numEnvs'] = 34
        
    if args.eval:
        cfg['env']['numEnvs'] = 800 # 34
        cfg["env"]["maxEpisodeLength"] = 100
    if args.checkpoint:
        # Keep the environment's reward and online time-model clocks in sync
        # with the trainer, including forks to a fresh experiment directory.
        cfg["env"]["globalStepCounter"] = checkpoint_step(args.checkpoint, required=not is_eval)

    # Allow the command line to override both the YAML value and the
    # evaluation default above (800 environments).
    if args.num_envs is not None:
        if args.num_envs <= 0:
            raise ValueError("--num_envs must be a positive integer")
        cfg["env"]["numEnvs"] = args.num_envs
    if strict_eval:
        cfg["env"]["numEnvs"] = min(cfg["env"]["numEnvs"], args.eval_episodes)

    """
    To clarify, when capturing images of each object, the images were taken from a car. 
    The z-height of each environment's car was determined by the intervel. 
    To ensure correct camera pose for each cube,
    the intervel needed to be aligned here. This is a legacy issue and will not be used further.
    Since we no longer use the car as a moving base, this intervel has no effect in the subsequent training code; 
    it is only used when initializing the camera pose.
    """

    intervel = 23
    args.intervel = intervel
    cube_predict_info_path = "contact_grasp_info_mul"
    cube_root_states_info_path = "30all_nomove_cube_root_states5.pt"
    if cfg["env"]["asset"].get("shapeBank"):
        # These grasps are already expressed in each object's local frame.
        # No historical camera or recorded table pose is involved.
        camera_6p_tensor = grasp_cv_tensor = cube_init_tensor = None
    else:
        camera_6p_tensor, grasp_cv_tensor, cube_init_tensor = get_predict_point(
            cube_predict_info_path=cube_predict_info_path, cube_root_states_info_path=cube_root_states_info_path,
            num_env=cfg['env']['numEnvs'], intervel=intervel, delta_height=0.1, object_indices=object_indices)
    env_num = cfg['env']['numEnvs']
    cprint(f"env_num is {env_num}", "yellow")
    # Save the selected assets and overrides before the environment mutates cfg.
    experiment_cfg = deepcopy(cfg)
    env = create_env(cfg=cfg, args=args, camera_6p_tensor=camera_6p_tensor, grasp_cv_tensor=grasp_cv_tensor, cube_init_tensor=cube_init_tensor)
    device = env.rl_device
    memory = None if is_eval else RandomMemory(memory_size=24, num_envs=env.num_envs, device=device)
    
    num_features = 0 if args.no_feature else 1024
    encode_dim = 0 if args.no_feature else 128
    models_ppo = {}
    gfm_kwargs = teacher_gfm_kwargs(env)
    policy_cls = HybridGraspPolicy if args.hybrid_grasp else Policy
    if args.hybrid_grasp and args.grasp_ablation:
        from modules.grasp_ablation import ablated_grasp
        policy_cls = ablated_grasp(policy_cls, args.grasp_ablation)
    policy_kwargs = dict(hybrid_settings=hybrid_settings, ee_limits=ee_limits,
                         tcp_x_down=env._env.tcp_x_down) if args.hybrid_grasp else {}
    if args.execution_feedback != "off":
        policy_kwargs["feedback_source"] = env._env.grasp_feedback_state
    models_ppo["policy"] = policy_cls(
        env.observation_space, env.action_space, device, num_features, encode_dim,
        camera_6p_tensor, grasp_cv_tensor, cube_init_tensor, use_tanh=args.use_tanh,
        clip_actions=args.use_tanh, deterministic=args.eval, action_scaling=action_scaling,
        **gfm_kwargs, **policy_kwargs)
    if args.hybrid_grasp:
        env.on_policy_reset = models_ppo["policy"].clear
    models_ppo["value"] = Value(env.observation_space, env.action_space, device, num_features, encode_dim, camera_6p_tensor, grasp_cv_tensor, cube_init_tensor, **gfm_kwargs)
    
    cfg_ppo = deepcopy(PPO_DEFAULT_CONFIG)
    cfg_ppo["rollouts"] = 24  # memory_size
    cfg_ppo["learning_epochs"] = 5
    cfg_ppo["mini_batches"] = 6  # 24 * 8192 / 32768
    cfg_ppo["discount_factor"] = 0.99
    if ((reward_options["approachShaping"] == "potential" or margin_settings["reward"])
            and reward_options["shapingGamma"] != cfg_ppo["discount_factor"]):
        # Potential shaping preserves the optimal policy only with the agent's discount.
        raise ValueError("reward.shapingGamma must equal the PPO discount factor "
                         f"({cfg_ppo['discount_factor']})")
    cfg_ppo["lambda"] = 0.95 if args.gae_lambda is None else args.gae_lambda
    if not 0 <= cfg_ppo["lambda"] <= 1:
        raise ValueError("--gae_lambda must be in [0, 1]")
    cfg_ppo["learning_rate"] = 4.2e-4 ## my change ##
    cfg_ppo["learning_rate_scheduler"] = KLAdaptiveRL
    cfg_ppo["learning_rate_scheduler_kwargs"] = {"kl_threshold": 0.008}
    cfg_ppo["random_timesteps"] = 0
    cfg_ppo["learning_starts"] = 0
    cfg_ppo["grad_norm_clip"] = 1.0
    cfg_ppo["ratio_clip"] = 0.2
    cfg_ppo["value_clip"] = 0.2
    cfg_ppo["clip_predicted_values"] = True if args.value_clip is None else args.value_clip
    cfg_ppo["value_loss_scale"] = 1.0
    cfg_ppo["kl_threshold"] = 0
    cfg_ppo["rewards_shaper"] = None
    cfg_ppo["state_preprocessor"] = RunningStandardScaler
    cfg_ppo["state_preprocessor_kwargs"] = {"size": env.observation_space, "device": device}
    esra_layout = gfm_kwargs.get("esra", {}).get("layout")
    if esra_layout is not None:
        # The ESRA actor un-normalizes its geometry inputs: keep those channels unclipped.
        from utils.esra_ppo import ESRAStateScaler
        cfg_ppo["state_preprocessor"] = ESRAStateScaler
        cfg_ppo["state_preprocessor_kwargs"]["unclipped"] = models_ppo["policy"].stacked_geometry_channels()
        if args.hybrid_grasp or aligned_esra:
            from utils.hybrid_ppo import RolloutScaler
            cfg_ppo["state_preprocessor"] = RolloutScaler
    cfg_ppo["value_preprocessor"] = RunningStandardScaler
    cfg_ppo["value_preprocessor_kwargs"] = {"size": 1, "device": device}
    cfg_ppo["tsil"] = deepcopy(cfg["env"]["tsil"])
    # Log to TensorBoard/W&B every 10 PPO iterations (one rollout per iteration).
    cfg_ppo["experiment"]["write_interval"] = 10 * cfg_ppo["rollouts"]
    cfg_ppo["experiment"]["steps_per_iteration"] = cfg_ppo["rollouts"]
    env._env.sgs_log_interval = cfg_ppo["experiment"]["write_interval"]
    cfg_ppo["experiment"]["checkpoint_interval"] = 5000 ## my change
    if is_eval:
        cfg_ppo["experiment"]["write_interval"] = 0
        cfg_ppo["experiment"]["checkpoint_interval"] = 0
    cfg_ppo["experiment"]["directory"] = args.experiment_dir
    cfg_ppo["experiment"]["experiment_name"] = args.wandb_name
    cfg_ppo["experiment"]["wandb"] = args.wandb
    if args.wandb:
        cfg_ppo["experiment"]["wandb_kwargs"] = {"project": args.wandb_project, "sync_tensorboard": True, "name": args.wandb_name}
        # cfg_ppo["experiment"]["wandb_kwargs"]["resume"] = True
        
    agent_class, agent_kwargs = PPO, {}
    # Only the training memory stores [mode, choice, raw sample, optional feedback]. Both models,
    # the environment and the evaluation agent keep the original 9-D interface.
    memory_action_space = env.action_space
    if args.hybrid_grasp and not is_eval:
        from utils.hybrid_ppo import HybridPPO
        agent_class, agent_kwargs = HybridPPO, {"esra_env": env._env}
        memory_action_space = models_ppo["policy"].packed_width
    elif cfg["env"]["tsil"]["enabled"]:
        from utils.tsil_ppo import TSILPPO
        agent_class, agent_kwargs = TSILPPO, {"tsil_env": env._env}
    elif margin_settings["hits"] == "replay":
        # Full HITS: the baseline PPO plus regret-ranked self-imitation (utils/hits_ppo.py).
        # The actor and its checkpoint keys are unchanged, so evaluation can use plain PPO.
        from utils.hits_ppo import HITSPPO
        agent_class, agent_kwargs = HITSPPO, {"hits_env": env._env}
    elif esra_settings["enabled"] and not is_eval:
        # ESRA-v2: PPO plus the auxiliary interception losses and their schedule
        # (utils/esra_ppo.py); without supervision it trains exactly like PPO.
        from utils.esra_ppo import ESRAPPO
        agent_class, agent_kwargs = ESRAPPO, {"esra_env": env._env}
        if aligned_esra:
            from utils.hybrid_ppo import AlignedESRAPPO
            agent_class = AlignedESRAPPO
    agent = agent_class(models=models_ppo,
            memory=memory,
            cfg=cfg_ppo,
            observation_space=env.observation_space,
            action_space=memory_action_space,
            device=device, **agent_kwargs)
    if esra_layout is not None:
        # Evaluation (plain PPO) needs it too; the scaler's statistics load with the checkpoint.
        models_ppo["policy"].attach_state_scaler(agent._state_preprocessor)
    if is_eval and (args.hybrid_grasp or aligned_esra):
        # Aligned ESRA and Wide inherit ESRAPPO's checkpoint format.
        from utils.esra_ppo import ESRASchedule
        agent.checkpoint_modules["esra_schedule"] = ESRASchedule(device)
    if cfg["env"]["tsil"]["enabled"]:
        agent.checkpoint_modules["tsil_metadata"] = TemporalCheckpointMetadata(
            experiment_cfg, args, env.observation_space.shape[0], env.tsil_time_reference)
    if getattr(env._env, "margin_learner", None) is not None:
        # Online T (EMA target included) travels with each checkpoint, so evaluation
        # rebuilds the actor's margin tokens with the T that training used last.
        agent.checkpoint_modules["reach_learner"] = env._env.margin_learner
    
    # Keep the trainer's rendering setting consistent with the environment.
    # When --headless is omitted, SKRL must call env.render() so the Isaac Gym
    # viewer remains visible and responsive during evaluation.
    cfg_trainer = {"timesteps": args.timesteps, "headless": args.headless}
    if args.checkpoint:
        print("Loading checkpoint: ", args.checkpoint)
        agent.load(args.checkpoint)
        checkpoint_steps = checkpoint_step(args.checkpoint, required=not is_eval)
        if args.record_video:
            experiment_dir = args.checkpoint.split("/")[0]
            wandb_name = args.checkpoint.split("/")[1]
            cfg_trainer["video_name"] = wandb_name +"-"+str(checkpoint_steps)
            cfg_trainer["log_dir"] = experiment_dir
            cfg_trainer["record_video"] = True
        if not args.eval:
            cfg_trainer["initial_timestep"] = checkpoint_steps
            agent.set_running_mode("eval")
    if not is_eval:
        cfg_trainer["timesteps"] = teacher_run_end(
            args.timesteps, cfg_trainer.get("initial_timestep", 0), args.stop_after)
    
    trainer = SequentialTrainer(cfg=cfg_trainer, env=env, agents=agent)
    trainer.teacher_args = args
    trainer.teacher_config = experiment_cfg
    if args.wandb:
        import wandb
        wandb.save(file_path, policy="now")
        wandb.save("envs/b1z1_" + args.task[4:].lower() + ".py", policy="now")
        wandb.save("train_multistate_DQ_teacher.py", policy="now")
        if cfg['env'].get('robotProfile') == 'd1_piper_l':
            for source in ('envs/d1_piper_pickmulti.py', 'utils/d1_piper_policy.py',
                           'utils/d1_piper_robot.py', 'utils/d1_piper_gripper.py',
                           'utils/d1_piper_asset.py', 'data/asset/d1_piper_l/d1_piper_l.xml',
                           'data/asset/d1_piper_l/d1_piper_l.urdf',
                           'data/asset/d1_piper_l/ASSET_MANIFEST.json'):
                wandb.save(source, policy='now')
        if esra_settings["enabled"] or esra_layout is not None:
            for source in ('modules/esra.py', 'utils/esra_ppo.py', 'utils/margin_task.py'):
                wandb.save(source, policy='now')
        if args.pose_prior != "off" or args.joint_approach:
            wandb.save("utils/pose_prior.py", policy="now")
            wandb.save("utils/pose_metrics.py", policy="now")
            if args.ray_approach:
                wandb.save("utils/pose_ray.py", policy="now")
            if args.ray_approach or args.pose_prior_reward_mode == "stepwise":
                wandb.save("utils/pose_backoff.py", policy="now")
            if args.pose_prior_reward_mode == "stepwise":
                wandb.save("utils/pose_samples.py", policy="now")
                if args.guarded_step:
                    wandb.save("utils/guarded_pose_samples.py", policy="now")
                if args.pose_guidance != "off":
                    wandb.save("utils/pose_guidance.py", policy="now")
        if args.hybrid_grasp:
            for source in ('modules/hybrid_grasp.py', 'utils/hybrid_ppo.py'):
                wandb.save(source, policy='now')
        if args.grasp_ablation:
            wandb.save('utils/hybrid_ppo.py' if aligned_esra else 'modules/grasp_ablation.py', policy='now')
        if args.stable_grip:
            for source in ('utils/stable_grip.py', 'utils/grip_clearance.py'):
                wandb.save(source, policy='now')
    if not args.eval:
        if not os.path.exists(os.path.join(args.experiment_dir, args.wandb_name, cfg_file)):
            copy_cfg(file_path, os.path.join(args.experiment_dir, args.wandb_name), cfg=experiment_cfg)
        if not metadata_path.exists():
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            with metadata_path.open("w") as stream:
                json.dump({"arguments": vars(args), "config_file": cfg_file,
                           "planned_timesteps": args.timesteps,
                           "ee_delta_limits": ee_limits,
                           "checkpoint_kind": ("temporal_teacher_evaluation" if
                                               cfg["env"]["tsil"]["enabled"] else "model_only")},
                          stream, indent=2)
        reach_spec = experiment_cfg["env"].get("margin", {}).get("reachModel", "")
        if reach_spec and Path(reach_spec).is_file():
            import shutil
            # Provenance: the exact T file the rewards, tokens and curriculum used.
            shutil.copy2(reach_spec, metadata_path.parent / "reach_model_initial.pt")
        if experiment_cfg["env"]["sgs"]["mode"] != "disabled":
            bank = env.sgs_bank
            bank_metadata = {"fingerprint": bank.fingerprint, "num_configs": bank.num_configs,
                             "bank_path": str(Path(experiment_cfg["env"]["sgs"]["bank_path"]).resolve()),
                             "task_hold_steps": env.hold_steps,
                             "hold_compatibility": env.sgs_hold_compatibility}
            (metadata_path.parent / "bank_metadata.json").write_text(
                json.dumps(bank_metadata, indent=2) + "\n")
    
    return trainer


def finalize_teacher_logging(trainer):
    """Include final reset outcomes, which arrive after the last agent write."""
    env = trainer.env
    if not getattr(env, "sgs_enabled", False):
        return
    env._record_sgs_metrics()
    env._print_sgs_success_rates(force=True)
    agent = trainer.agents
    if agent.write_interval > 0:
        # The main full_task window is recorded at termination; family
        # diagnostics settle at reset. Flush both latest snapshots together.
        snapshots = dict(env.extras.get("success_rate", {}))
        snapshots.update(env.extras.get("scalar_snapshots", {}))
        for key, value in snapshots.items():
            agent.track_data_latest(key, value)
        agent.write_tracking_data(env.global_step_counter, trainer.timesteps)
        agent.writer.flush()


if __name__ == "__main__":
    trainer = get_trainer()
    try:
        trainer.train()
    except KeyboardInterrupt:
        # Preserve the partial logging window when training is interrupted,
        # then propagate the interrupt instead of saving a completed run.
        finalize_teacher_logging(trainer)
        raise
    finalize_teacher_logging(trainer)
    run_dir = Path(trainer.teacher_args.experiment_dir) / trainer.teacher_args.wandb_name
    if trainer.teacher_config["env"]["sgs"]["mode"] != "disabled":
        # Diagnostic history is not a checkpoint for resuming training.
        trainer.env.save_sgs_diagnostics(str(run_dir / "sgs_diagnostics.pt"))
    learner = getattr(trainer.env._env, "margin_learner", None)
    if learner is not None:
        from modules.reachability import save_reach_model
        # The EMA target that produced rewards/tokens; reusable via --reach_model.
        env = trainer.env._env
        save_reach_model(run_dir / "reach_model_final.pt", learner.target, {
            "gripper_body_index": env.gripper_idx, "source": "online",
            "updates": learner.updates, "run": str(run_dir),
            "robot_profile": trainer.teacher_config["env"].get("robotProfile", "b1z1")},
            state_names=env.margin_state_names)
    if trainer.teacher_args.stop_after is not None:
        # This is a model checkpoint for smoke evaluation, not a sampler resume.
        checkpoint_dir = run_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        trainer.agents.save(str(checkpoint_dir / f"agent_{trainer.timesteps}.pt"))
    
