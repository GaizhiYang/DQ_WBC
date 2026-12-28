import numpy as np
import os
import torch
import cv2
from typing import Dict, Any, Tuple, List, Set
from collections import defaultdict
import wandb
from termcolor import cprint    
from tqdm import tqdm

from .b1z1_base import B1Z1Base, reindex_all, reindex_feet, LIN_VEL_X_CLIP, ANG_VEL_YAW_CLIP, torch_rand_int
from utils.low_level_model import ActorCritic
from utils.config import load_cfg, get_params, copy_cfg, validate_reward_options
from utils.conveyor import BELT_FILTER, TABLE_FILTER, conveyor_objects, conveyor_table_boxes
from utils.grasp_candidates import load_shape_inputs
from utils.pick_success import (lifted_grasp_mask, advance_pick_hold, RollingEpisodeSuccess,
                                success_window_size, format_success_summary)
from utils.table_collision import read_chassis_box, table_chassis_contact
from modules.pose_prediction import RollingSE3Predictor
from utils.camera_model import perception_config
from utils.perception import PerceptionTracker
from utils.margin_task import InterceptionMarginMixin
from utils.object_pose import (
    object_pose_in_arm_frame, object_pose_in_teacher_frame, pose_to_rpy_observation,
)
from PredictPiontTransform.predictpoint_mul import PredictPoint
import time

from isaacgym import gymapi
from isaacgym import gymtorch
from isaacgym import gymutil
from isaacgym.torch_utils import *
from torch import Tensor
import torchvision.transforms as transforms

# Critic-only channels (--critic_reward_state): the hidden variables that the
# record-style rewards and the hold reward depend on, absent from the frame.
CRITIC_REWARD_STATE_NAMES = ("closest_dist", "approach_gap", "lift_gap", "hold_progress",
                             "best_hold_progress", "lifted", "command_reward_factor")
# Potential shaping (reward.approachShaping=potential). A slope of 10 per meter
# matches the small-step slope of the original tanh(10 * progress) terms.
SHAPING_SLOPE_PER_M = 10.0
APPROACH_POTENTIAL_RANGE_M = 3.0


class B1Z1PickMulti(B1Z1Base, PredictPoint, InterceptionMarginMixin):
    def __init__(self, cfg_terrain=None, table_height=None,camera_6p_tensor=None, grasp_cv_tensor=None, cube_init_tensor=None, eval=False, *args, **kwargs):
        self.cfg_terrain = cfg_terrain
        self.eval = eval
        self.num_actors = 3
        cprint(f"B1Z1PickMulti is called","cyan")

        B1Z1Base.__init__(self, *args, eval=eval, **kwargs)
        PredictPoint.__init__(self, camera_6p_tensor, grasp_cv_tensor, cube_init_tensor, device=self.device,
                              object_grasps=self.object_grasps)
        # The robot's TCP frame must be final before SGS, TSIL or the
        # interception search (_init_margin) is built from the candidates.
        self._configure_grasp_tool_frame()
        # Standalone rollout tools can supply this through cfg without parsing
        # their own command-line options again as training arguments.
        total_timesteps = self.cfg["env"].get("totalTimesteps")
        if total_timesteps is None:
            total_timesteps = get_params().timesteps
        self.near_goal_stop = self.cfg["env"].get("near_goal_stop", False)
        self.obj_move_prob = self.cfg["env"].get("obj_move_prob", 0.0)
        self.table_heights_fix = table_height
        self.total_timesteps = total_timesteps
        self.train_reward_strict = total_timesteps / 2
        self._init_sgs()
        self._init_tsil()
        # Main line A (env.margin): needs PredictPoint's candidates and the SGS bank.
        self._init_margin()

    def _configure_grasp_tool_frame(self):
        """Candidate TCP correction Rx_rot @ Rz_rot @ Rx_rot (PredictPoint).

        PredictPoint's default is the Z1 tool frame. Another robot overrides
        this hook; replacing the pair after construction reaches the actor's
        candidates but not what construction derived from them.
        """
        if self.grasps_in_tcp_frame:
            raise ValueError("A Piper TCP grasp bank requires the D1/Piper robot profile")

    def _init_tsil(self):
        """Persistent TSIL targets follow configurations, never simulator slots."""
        self.tsil_state = None
        if not self.tsil_enabled:
            return
        from utils.tsil import TemporalState, geometry_descriptors, GEOMETRY_DESCRIPTOR_SCHEMA

        if self.cfg["reward"]["only_positive_rewards"]:
            raise ValueError("TSIL requires only_positive_rewards=False for exact reward relabeling")
        if getattr(self, "reward_options", {}).get("commandRewardSchedule", "step") != "step":
            # TSIL replay re-applies the original half-training command gate.
            raise ValueError("TSIL requires reward.commandRewardSchedule=step")
        if self.enable_camera or self.floating_base or self.obj_move_prob:
            raise ValueError("TSIL requires the nonvisual walking teacher and obj_move_prob=0")
        if not self.sgs_enabled and not self.eval:
            raise ValueError("TSIL training requires the SGS configuration bank")
        if self.sgs_enabled:
            bank = self.sgs_bank
            descriptors = geometry_descriptors(
                bank.tensors["robot_root"], bank.tensors["object_root"],
                bank.tensors["table_height"], bank.tensors["dof_pos"])
            self.tsil_state = TemporalState(
                bank.num_configs, self.tsil_time_reference, device=self.device,
                bank_fingerprint=bank.fingerprint,
                family_ids=bank.tensors["family_id"], descriptors=descriptors,
                descriptor_schema=GEOMETRY_DESCRIPTOR_SCHEMA)
        else:
            # Strict evaluation loads matching checkpoint targets/descriptors
            # into this object before its first ordinary, non-SGS reset.
            self.tsil_state = TemporalState(0, self.tsil_time_reference, device=self.device)

    def _reset_tsil_state(self, env_ids):
        if not getattr(self, "tsil_enabled", False) or len(env_ids) == 0:
            return
        self.tsil_elapsed[env_ids] = 0
        self.tsil_episode_id[env_ids] += 1
        if getattr(self, "sgs_enabled", False):
            from utils.tsil import LOOKUP_CONFIGURATION
            self.tsil_episode_D[env_ids] = self.tsil_state.targets[self.active_config_id[env_ids]]
            self.tsil_lookup_status[env_ids] = LOOKUP_CONFIGURATION
        else:
            from utils.tsil import geometry_descriptors
            descriptor = geometry_descriptors(
                self._robot_root_states[env_ids], self._cube_root_states[env_ids],
                self.table_heights[env_ids], self._dof_pos[env_ids])
            target, status = self.tsil_state.lookup_targets(descriptor, return_status=True)
            self.tsil_episode_D[env_ids] = target
            self.tsil_lookup_status[env_ids] = status

    def _tsil_observations(self, env_ids):
        if not getattr(self, "tsil_enabled", False):
            return self.obs_buf.new_empty((len(env_ids), 0))
        return torch.stack((self.tsil_elapsed[env_ids], self.tsil_episode_D[env_ids]),
                           dim=-1) / self.tsil_time_reference

    def _record_tsil_transition(self):
        """Publish owned pre-reset data; replay never reads mutable env buffers."""
        if not getattr(self, "tsil_enabled", False):
            return
        config_ids = (self.active_config_id if self.sgs_enabled else
                      torch.full_like(self.tsil_episode_id, -1))
        step_seconds = self.control_freq_low * self.dt
        fields = {
            "config_id": config_ids,
            "episode_id": self.tsil_episode_id,
            "elapsed": self.tsil_elapsed,
            "elapsed_before": self.tsil_elapsed - step_seconds,
            "success": self.pick_success,
            "reward_fixed": self.tsil_reward_fixed,
            "reward_command_raw": self.tsil_reward_command_raw,
            "episode_D": self.tsil_episode_D,
        }
        self.extras["tsil"] = {name: value.detach().clone() for name, value in fields.items()}
        self.extras["tsil"]["command_gate"] = self.global_step_counter >= self.train_reward_strict

    def _init_sgs(self):
        """Load one immutable bank; all online sampler state stays on the GPU."""
        from utils.sgs import (ConfigurationBank, SGSSampler, SUPPORTED_FAMILY_PROFILES,
                               validate_task_hold_steps)
        from utils.episode_statistics import RecentEpisodeStatistics

        cfg = self.cfg["env"].get("sgs", {})
        self.sgs_enabled = cfg.get("mode", "disabled") != "disabled"
        if not self.sgs_enabled:
            return
        if len(self.obj_list) != 1 or self.table_level not in ("Level02", "Level03"):
            raise ValueError("SGS requires a single object and Level02 or Level03")
        if self.enable_camera or self.floating_base or self.obj_move_prob:
            raise ValueError("SGS requires the nonvisual walking teacher and obj_move_prob=0")
        expected_metadata = {
            "object_name": self.obj_list[0],
            "robot_asset": self.cfg["env"]["asset"]["assetFileRobot"],
            "num_dofs": self.num_dofs,
            "num_bodies": self._rigid_body_pos.shape[1],
            "lifted_threshold": self.lifted_success_threshold,
            "table_level": self.table_level,
            "physical_validation": {"passed": True},
        }
        if self.table_level == "Level03":
            if self.cfg["env"].get("margin", {}).get("curriculum", "disabled") != "disabled":
                raise ValueError("Level03 SGS does not support the Level02 margin prior/frontier curriculum")
            # ConfigurationBank validates the exact reset mode against its
            # physical profile: legacy sampled intent or ordinary full-task reset.
        self.sgs_bank = ConfigurationBank.load(
            cfg.get("bank_path", ""), device=self.device,
            expected_metadata=expected_metadata)
        if self.table_level == "Level03":
            from utils.sgs_level03 import validated_bank_motion_config
            bank_motion = validated_bank_motion_config(
                self.sgs_bank.metadata.get("level03_motion_config"))
            for name in sorted(bank_motion.keys() | self.level03_motion_cfg.keys()):
                if bank_motion.get(name) != self.level03_motion_cfg.get(name):
                    raise ValueError("bank metadata mismatch: level03_motion_config." + name)
        self.sgs_hold_compatibility = validate_task_hold_steps(
            self.sgs_bank.metadata, self.hold_steps)
        physical = self.sgs_bank.metadata.get("physical_validation", {})
        profile = physical.get("validation_profile")
        self.sgs_family_names = self.sgs_bank.family_names
        if (profile not in SUPPORTED_FAMILY_PROFILES
                or self.sgs_family_names != SUPPORTED_FAMILY_PROFILES[profile]):
            raise ValueError("SGS requires supported validation profile and family_names")
        if "near_goal" in self.sgs_family_names and not torch.allclose(
                self.init_height, torch.full_like(self.init_height,
                                                 self.sgs_bank.metadata["object_init_height_m"]),
                atol=1e-6, rtol=0):
            raise ValueError("SGS object_init_height_m does not match the task object")
        expected_size = cfg.get("bank_size")
        if expected_size is not None and (type(expected_size) is not int or expected_size <= 0):
            raise ValueError("SGS bank_size must be null (automatic) or a positive integer")
        if expected_size is not None and self.sgs_bank.num_configs != expected_size:
            raise ValueError("SGS bank_size does not match the loaded bank")
        num_families = len(self.sgs_family_names)
        families = torch.bincount(self.sgs_bank.tensors["family_id"], minlength=num_families)
        if (self.sgs_bank.num_configs % num_families
                or not bool(((families > 0) & (families == self.sgs_bank.num_configs // num_families)).all())):
            raise ValueError("SGS requires equal nonempty reset families")
        self.sgs_sampler = SGSSampler(
            self.sgs_bank.num_configs, history_size=cfg.get("history_size", 100),
            target_success_rate=cfg.get("target_success", 0.5),
            concentration=cfg.get("kappa", 1.0), temperature=cfg.get("temperature", 2.0),
            epsilon=cfg.get("epsilon", 1e-4), p_init=cfg.get("p_init", 0.0),
            seed=self.cfg.get("seed", 43), device=self.device, mode=cfg["mode"])
        self.active_config_id = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self._sgs_pending_done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._sgs_pending_reset = torch.zeros_like(self._sgs_pending_done)
        self._sgs_has_pending_reset = False
        self._sgs_natural_reset = False
        self.sgs_family_episodes = torch.zeros(num_families, dtype=torch.long, device=self.device)
        self.sgs_family_successes = torch.zeros(num_families, dtype=torch.long, device=self.device)
        self.sgs_family_samples = torch.zeros(num_families, dtype=torch.long, device=self.device)
        # Display-only windows, independent of the per-configuration SGS history.
        self.recent_episode_stats = RecentEpisodeStatistics(
            num_families, device=self.device, family_window=100)
        self.sgs_aborted = torch.zeros((), dtype=torch.long, device=self.device)
        print("SGS bank:", self.sgs_bank.num_configs, "configurations;",
              self.sgs_bank.fingerprint, "; device:", self.device,
              "; bank hold_steps:", self.sgs_bank.metadata["hold_steps"],
              "; task hold_steps:", self.hold_steps,
              "; compatibility:", self.sgs_hold_compatibility)

    def reset(self):
        # Trainer reset() follows a real terminal transition. Direct reset_idx()
        # cancels a trial and must not add a fabricated failure to its history.
        if not getattr(self, "sgs_enabled", False):
            return super().reset()
        self._sgs_natural_reset = True
        try:
            return super().reset()
        finally:
            self._sgs_natural_reset = False

    def _reset_sgs_envs(self, env_ids):
        if len(env_ids) == 0:
            return
        old_ids = self.active_config_id[env_ids]
        started = old_ids >= 0
        completed = started & self._sgs_pending_done[env_ids] & self._sgs_natural_reset
        # Faster-table frontier episodes (margin curriculum) are not outcomes of
        # their bank configuration: keep them out of SGS and the family windows.
        frontier = (self._margin_record_frontier(env_ids, completed)
                    if getattr(self, "margin_enabled", False) else torch.zeros_like(completed))
        finished_envs = env_ids[completed]
        bank_completed = completed & ~frontier
        done_envs, done_ids = env_ids[bank_completed], old_ids[bank_completed]
        successes = self.episode_success[done_envs]
        self.sgs_sampler.observe(done_ids, successes, step=self.global_step_counter)
        done_families = self.sgs_bank.tensors["family_id"][done_ids]
        self.sgs_family_episodes.scatter_add_(0, done_families, torch.ones_like(done_ids))
        self.sgs_family_successes.scatter_add_(0, done_families, successes.long())
        # Within each family, same-step completions use env_ids order (normally
        # ascending environment ID) to break ties at the window boundary.
        self.recent_episode_stats.record(done_families, successes)
        self.sgs_aborted += (started & ~completed).sum()
        # Success counters were already updated by check_termination, exactly
        # once at completion, independently of the reset sampler.
        self.episode_counter[env_ids] = self.episode_counter[env_ids].clamp_min(0)
        self.episode_counter[finished_envs] += 1
        self.episode_step_sum[finished_envs] += self.one_epoch_step[finished_envs]
        self.one_epoch_step[env_ids] = 0

        if getattr(self, "margin_enabled", False):
            self._refresh_margin_prior()  # the M0 prior follows the decreasing delta
        new_ids = self.sgs_sampler.sample(len(env_ids))
        self.active_config_id[env_ids] = new_ids
        self._sgs_pending_done[env_ids] = False
        state = self.sgs_bank.batch(new_ids)
        if getattr(self, "margin_enabled", False):
            state = self._margin_apply_frontier(env_ids, state)
        self.sgs_family_samples.scatter_add_(0, state["family_id"], torch.ones_like(new_ids))

        # Only clear episode/controller history. Do not invoke the old reset's
        # global simulate(): an asynchronous reset must not advance other trials.
        B1Z1Base._reset_env_tensors(self, env_ids)
        self._reset_pick_state(env_ids)
        # A bank can jump directly into a grasp. Keep its controller/cache
        # isolation intact while sharing task progress and success rules.
        for name in ("actions", "gait_indices", "clock_inputs", "gait_wait_timer",
                     "is_walking", "low_obs_history_buf", "action_data_history_buf",
                     "states_history_buf", "timeout_buf", "foot_contacts_from_sensor",
                     "force_sensor_tensor", "_contact_forces"):
            value = getattr(self, name, None)
            if value is not None:
                value[env_ids] = 0
        if "table_change_interval" in state:
            self.rand_change_step[env_ids] = state["table_change_interval"].long()
        else:
            self.rand_change_step[env_ids] = torch.randint(40, 60, (len(env_ids),), device=self.device)
        self.surpass_dist_flag[env_ids] = True

        self._robot_root_states[env_ids] = state["robot_root"]
        self._table_root_states[env_ids] = state["table_root"]
        self._cube_root_states[env_ids] = state["object_root"]
        self._dof_pos[env_ids] = state["dof_pos"]
        self._dof_vel[env_ids] = state["dof_vel"]
        self._last_dof_vel[env_ids] = state["dof_vel"]
        self.curr_ee_goal_cart[env_ids] = state["ee_goal_cart"]
        self.curr_ee_goal_orn_rpy[env_ids] = state["ee_goal_orn_rpy"]
        self.gripper_dof_pos[env_ids] = state["gripper_target"]
        self.gripper_dof_vel[env_ids] = 0
        self.table_heights[env_ids] = state["table_height"]
        self.table_commands[env_ids] = 0
        self.table_commands[env_ids, 4] = state["table_height"] - self.table_dimz / 2
        if self.table_level == "Level03":
            from utils.sgs_level03 import restore_motion
            restore_motion(self.level03_motion, state, env_ids)
        else:
            self.vel_line_forward_y_level02[env_ids] = state["table_vy"]
            self.lin_circle_select[env_ids] = state["rotation_enabled"]
            self.vel_angular_yaw[env_ids] = state["table_yaw_rate"]
        # Isaac Gym GPU permits one call per state setter between simulate()
        # calls. The next table-control upload commits these roots and DOFs in
        # one batch; otherwise its table-only upload can discard this reset.
        self._sgs_pending_reset[env_ids] = True
        self._sgs_has_pending_reset = True
        # Isaac Gym updates forward kinematics at simulate(). Restore validated
        # caches for the first observation and first IK call, without stepping.
        self._rigid_body_state.view(self.num_envs, -1, 13)[env_ids] = state["rigid_body_state"]
        self.ee_j_eef[env_ids] = state["ee_jacobian"]
        self._update_base_yaw_quat()
        self.update_roboinfo()
        self.last_ee_pos[env_ids] = quat_rotate_inverse(
            self._robot_root_states[env_ids, 3:7], self.ee_pos[env_ids] - self.arm_base[env_ids])
        self.ee_goal_global_cart[env_ids] = quat_apply(
            self._robot_root_states[env_ids, 3:7], state["ee_goal_cart"]) + self.arm_base[env_ids]
        local_orn = quat_from_euler_xyz(*state["ee_goal_orn_rpy"].unbind(-1))
        self.ee_goal_global_orn_quat[env_ids] = quat_mul(
            self._robot_root_states[env_ids, 3:7], local_orn)
        # Use the same distance/height history initialization as an ordinary
        # reset's final refresh, without advancing any environment's physics.
        self._update_curr_dist()
        if getattr(self, "approach_shaping", "record") == "potential":
            self._reset_shaping_potential(env_ids)
        if self.object_pose_predictor is not None:
            # SGS bypasses the ordinary reset path. Seed the restored A-frame pose
            # before observations, without carrying history across episodes.
            self.object_pose_predictor.reset(env_ids)
            self.object_pose_predictor.push(
                self._current_object_pose_in_arm_frame(env_ids), self.gym.get_sim_time(self.sim), env_ids)
        self._reset_perception(env_ids)
        if getattr(self, "tsil_enabled", False):
            self._reset_tsil_state(env_ids)
        # After every restored cache: T's state, margins, tokens and Phi(s_0).
        if getattr(self, "margin_enabled", False):
            self._reset_margin_state(env_ids)
        self._compute_observations(env_ids)
        self._record_sgs_metrics()

    def _record_sgs_metrics(self):
        metrics = self.sgs_sampler.metrics(
            step=self.global_step_counter, family_id=self.sgs_bank.tensors["family_id"],
            num_families=len(self.sgs_family_names))
        recent = self.recent_episode_stats
        for i, name in enumerate(self.sgs_family_names):
            metrics["success_" + name] = recent.family_successes[i] / recent.family_count[i].clamp_min(1)
            metrics["successes_" + name] = recent.family_successes[i]
            metrics["sample_fraction_" + name] = self.sgs_family_samples[i] / self.sgs_family_samples.sum().clamp_min(1)
            metrics["episodes_" + name] = recent.family_count[i]
        metrics["aborted"] = self.sgs_aborted
        self.extras["SGS"] = metrics
        # Transfer scalar diagnostics together. Float64 preserves large integer
        # episode counters when combining them with floating-point diagnostics.
        values = torch.stack([value.double() for value in metrics.values()]).detach().cpu().tolist()
        snapshots = {"SGS / " + name: value for name, value in zip(metrics, values)}
        # Keep the old SGS tags, and expose discoverable success-rate curves.
        # No completed episodes means unknown, not an observed zero success rate.
        for name in self.sgs_family_names:
            episodes = snapshots["SGS / episodes_" + name]
            if episodes > 0:
                snapshots["SuccessRate / " + name] = snapshots["SGS / successes_" + name] / episodes
        if getattr(self, "margin_enabled", False):
            self._margin_sgs_snapshots(snapshots)
        self.extras.setdefault("success_rate", {}).update(snapshots)
        # Window counts and ratios use the latest snapshot, rather than the
        # logger's ordinary mean over the writing window.
        self.extras["scalar_snapshots"] = snapshots
        self._print_sgs_success_rates()

    def _print_sgs_success_rates(self, force=False):
        step = self.global_step_counter
        last_step = getattr(self, "_sgs_last_print_step", None)
        interval = getattr(self, "sgs_log_interval", 24)
        if not force and last_step is not None and step - last_step < interval:
            return
        snapshots = self.extras.get("scalar_snapshots", {})
        if not snapshots:
            return
        parts = []
        for name in self.sgs_family_names:
            successes = int(snapshots["SGS / successes_" + name])
            episodes = int(snapshots["SGS / episodes_" + name])
            rate = f"{100. * successes / episodes:.2f}%" if episodes else "N/A"
            parts.append(f"{name}={rate} ({successes}/{episodes})")
        suffix = " final" if force else ""
        tqdm.write(f"[SGS step={step}{suffix}] SuccessRate (each family last 100): "
                   + " | ".join(parts))
        self._sgs_last_print_step = step

    def save_sgs_diagnostics(self, path):
        """Export per-configuration statistics; this is not a training resume."""
        if not getattr(self, "sgs_enabled", False):
            return
        from pathlib import Path
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "kind": "sgs_diagnostics_not_training_resume",
            "global_step": self.global_step_counter,
            "bank_fingerprint": self.sgs_bank.fingerprint,
            "bank_metadata": self.sgs_bank.metadata,
            "task_hold_steps": self.hold_steps,
            "hold_compatibility": getattr(self, "sgs_hold_compatibility", "exact"),
            "mode": self.sgs_sampler.mode,
            "family_id": self.sgs_bank.tensors["family_id"].cpu(),
            "success_rate": self.sgs_sampler.success_rates().cpu(),
            "history_count": self.sgs_sampler.count.cpu(),
            "visits_total": self.sgs_sampler.visits_total.cpu(),
            "probability": self.sgs_sampler.probabilities().cpu(),
            "family_samples": self.sgs_family_samples.cpu(),
            "family_episodes": self.sgs_family_episodes.cpu(),
            "family_successes": self.sgs_family_successes.cpu(),
            "recent_family_window": self.recent_episode_stats.family_window,
            "recent_family_episodes": self.recent_episode_stats.family_count.cpu(),
            "recent_family_successes": self.recent_episode_stats.family_successes.cpu(),
        }, output)

    def update_roboinfo(self):
        super().update_roboinfo()
        base_obj_dis = self._cube_root_states[:, :2] - self.arm_base[:, :2]
        self.base_obj_dis = torch.norm(base_obj_dis, dim=-1)
        
    def _setup_obs_and_action_info(self):
        self.tsil_enabled = self.cfg["env"].get("tsil", {}).get("enabled", False)
        self.num_tsil_obs = 2 if self.tsil_enabled else 0
        self.tsil_time_indices = (-191, -190) if self.tsil_enabled else ()
        if self.tsil_enabled and (self.no_feature or self.cfg["env"].get("lastCommands", False)):
            raise ValueError("TSIL observations require object features and lastCommands=False")
        self.pose_prediction_cfg = self.cfg["env"].get("posePrediction", {})
        prediction_enabled = self.pose_prediction_cfg.get("enabled", False)
        if prediction_enabled and (self.no_feature or self.cfg["env"].get("lastCommands", False)):
            raise ValueError("Future pose observations require object features and lastCommands=False")
        self.pose_prediction_horizons = self.pose_prediction_cfg.get("horizons", [0.30, 0.60])
        self.num_future_pose_obs = 6 * len(self.pose_prediction_horizons) + 1 if prediction_enabled else 0
        self.num_velocity_obs = 0 if self.cfg["env"].get("noVelocityObs", False) else 5
        removed_velocity_dim = 5 - self.num_velocity_obs
        # Episode progress for the critic only: the time limit ends episodes as
        # true terminals, so the value of a state depends on the steps left.
        critic_time_obs = self.cfg["env"].get("criticTimeObs", False)
        if not isinstance(critic_time_obs, bool):
            raise ValueError("env.criticTimeObs must be a boolean")
        if critic_time_obs and (self.no_feature or self.cfg["env"].get("lastCommands", False)):
            raise ValueError("Critic time observations require object features and lastCommands=False")
        self.num_critic_time_obs = 1 if critic_time_obs else 0
        critic_reward_state = self.cfg["env"].get("criticRewardStateObs", False)
        if not isinstance(critic_reward_state, bool):
            raise ValueError("env.criticRewardStateObs must be a boolean")
        if critic_reward_state and (self.no_feature or self.cfg["env"].get("lastCommands", False)):
            raise ValueError("Critic reward-state observations require object features and lastCommands=False")
        self.num_critic_state_obs = len(CRITIC_REWARD_STATE_NAMES) if critic_reward_state else 0
        # Main line A actor block (margin tokens); zero width unless env.margin.tokens.
        # Method-level test stand-ins may lack the mixin; they keep the old layout.
        if hasattr(self, "_setup_margin_obs"):
            self._setup_margin_obs()
        else:
            self.num_margin_obs = 0
            self.num_esra_obs = 0
        # Simulated cameras (env.perception, utils/perception.py): an actor channel with
        # the time since the last pose measurement, and a critic-only true object pose.
        self.perception_cfg = perception_config(self.cfg["env"])
        self.perception_enabled = self.perception_cfg["enabled"]
        if self.perception_enabled:
            if self.no_feature or self.cfg["env"].get("lastCommands", False):
                raise ValueError("env.perception requires object features and lastCommands=False")
            if self.cfg["env"].get("robotProfile", "b1z1") != "d1_piper_l":
                raise ValueError("env.perception is implemented for the D1/Piper teacher")
        self.num_perception_obs = 1 if self.perception_enabled else 0
        self.num_truth_obs = 6 if self.perception_enabled and self.perception_cfg["criticTruePose"] else 0
        teacher_extra_obs = (self.num_future_pose_obs + self.num_tsil_obs + self.num_critic_time_obs
                             + self.num_critic_state_obs + self.num_margin_obs
                             + getattr(self, "num_esra_obs", 0) + self.num_perception_obs + self.num_truth_obs)
        # Student states already exclude both velocities, so their size stays fixed.
        super()._setup_obs_and_action_info(
            removed_dim=9+30*6+2-removed_velocity_dim+teacher_extra_obs,
            num_action=9,
            num_obs=38+30*6+2+self.num_features-1-removed_velocity_dim+teacher_extra_obs,
        )
        # The channel sits just before the forecast block, so the forecast and
        # TSIL indices, which count from the end, keep their positions.
        self.critic_time_obs_index = (
            -(self.cfg["env"]["numActions"] + 30*6 + self.num_tsil_obs
              + self.num_future_pose_obs + 1) if critic_time_obs else None)
        # The reward-state block sits just before the time channel (or before the
        # forecast block without it), so all existing end-relative indices stay put.
        self.critic_state_obs_index = (
            -(self.cfg["env"]["numActions"] + 30*6 + self.num_tsil_obs + self.num_future_pose_obs
              + self.num_critic_time_obs + self.num_critic_state_obs) if critic_reward_state else None)
        # The margin block sits before the reward-state block, keeping every index above.
        self.margin_obs_index = (
            -(self.cfg["env"]["numActions"] + 30*6 + self.num_tsil_obs + self.num_future_pose_obs
              + self.num_critic_time_obs + self.num_critic_state_obs + self.num_margin_obs)
            if self.num_margin_obs else None)
        # ESRA-v2 critic-only privileged block, before the margin block (same reason).
        esra_width = getattr(self, "num_esra_obs", 0)
        self.esra_obs_index = (
            -(self.cfg["env"]["numActions"] + 30*6 + self.num_tsil_obs + self.num_future_pose_obs
              + self.num_critic_time_obs + self.num_critic_state_obs + self.num_margin_obs + esra_width)
            if esra_width else None)
        # Perception blocks, before the ESRA block (same reason): the actor's
        # staleness channel, then (further front) the critic-only true pose.
        perception_tail = (self.cfg["env"]["numActions"] + 30*6 + self.num_tsil_obs + self.num_future_pose_obs
                           + self.num_critic_time_obs + self.num_critic_state_obs + self.num_margin_obs
                           + esra_width)
        self.perception_obs_index = (-(perception_tail + self.num_perception_obs)
                                     if self.num_perception_obs else None)
        self.critic_truth_obs_index = (-(perception_tail + self.num_perception_obs + self.num_truth_obs)
                                       if self.num_truth_obs else None)

        
    def _extra_env_settings(self):
        self.multi_obj = self.cfg["env"]["asset"]["asset_multi"]
        if self.conveyor_cfg is not None:
            self.multi_obj = conveyor_objects(self.multi_obj)
        self.obj_list = list(self.multi_obj.keys())
        self.obj_height = [self.multi_obj[obj]["height"] for obj in self.obj_list]
        self.obj_orn = [self.multi_obj[obj]["orientation"] for obj in self.obj_list]
        self.obj_scale = [self.multi_obj[obj]["scale"] for obj in self.obj_list]
        obj_dir = os.path.join(self.cfg["env"]["asset"]["assetRoot"], self.cfg["env"]["asset"]["assetFileObj"])
        self.object_grasps = None
        self.grasps_in_tcp_frame = False
        self.tcp_x_down = False
        shape_bank = self.cfg["env"]["asset"].get("shapeBank")
        if shape_bank:
            self.features, self.object_grasps, frame, self.tcp_x_down = load_shape_inputs(
                shape_bank, self.obj_list, self.cfg["env"]["numEnvs"], return_frame=True, return_tcp_x_down=True)
            self.grasps_in_tcp_frame = frame == "piper_tcp"
            self.num_features = 0 if self.no_feature else self.features.shape[1]
        elif not self.no_feature:
            features = []
            for obj_name in self.obj_list:
                feature_path = os.path.join(obj_dir, obj_name, "features.npy")
                feature = np.load(feature_path, allow_pickle=True)
                features.append(feature)
            assert len(features) == len(self.obj_list)
            self.features = np.concatenate(features, axis=0) 
            self.num_features = self.features.shape[1]
        else:
            self.num_features = 0

    def _init_tensors(self):
        """Add extra tensors for cube and table
        """
        super()._init_tensors()
        # T2 reward options; missing keys keep the original rewards.
        self.reward_options = validate_reward_options(self.cfg["reward"])
        self.approach_shaping = self.reward_options["approachShaping"]
        # Previous-state potentials [approach, lift] for gamma * Phi(s') - Phi(s).
        self.shaping_potential_prev = torch.zeros((self.num_envs, 2), device=self.device)
        if self.tsil_enabled:
            self.tsil_time_reference = float(
                self.max_episode_length * self.control_freq_low_init * self.dt)
            self.tsil_elapsed = torch.zeros(self.num_envs, device=self.device)
            self.tsil_episode_D = torch.full_like(self.tsil_elapsed, self.tsil_time_reference)
            self.tsil_episode_id = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
            # Per-reset diagnostics are ephemeral; querying never mutates the
            # checkpoint's targets, descriptors, or success flags.
            self.tsil_lookup_status = torch.full_like(self.tsil_episode_id, -1)
            self.tsil_reward_fixed = torch.zeros_like(self.tsil_elapsed)
            self.tsil_reward_command_raw = torch.zeros_like(self.tsil_elapsed)
        
        self._table_root_states = self._root_states.view(self.num_envs, self.num_actors, self._actor_root_state.shape[-1])[..., 1, :]
        self._initial_table_root_states = self._table_root_states.clone()
        self._initial_table_root_states[:, 7:13] = 0.0
        
        self._cube_root_states = self._root_states.view(self.num_envs, self.num_actors, self._actor_root_state.shape[-1])[..., 2, :]
        self._initial_cube_root_states = self._cube_root_states.clone()
        self._initial_cube_root_states[:, 7:13] = 0.0

        self.object_pose_predictor = None
        self.future_object_obs = torch.zeros((self.num_envs, self.num_future_pose_obs), device=self.device)
        if self.num_future_pose_obs:
            self.object_pose_predictor = RollingSE3Predictor(
                self.num_envs, self.device,
                history=self.pose_prediction_cfg.get("history", 5),
                horizons=self.pose_prediction_horizons,
                q_scale=self.pose_prediction_cfg.get("qScale", 1.0),
                r_scale=self.pose_prediction_cfg.get("rScale", 0.01),
            )
        # Simulated cameras: measurement dropouts bridged by the EKF (or the last
        # measurement without it); see utils/perception.py.
        self.perception = (PerceptionTracker(self.num_envs, self.device, self.perception_cfg)
                           if self.perception_enabled else None)
        self.perception_lost = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        
        self._table_actor_ids = self.num_actors * torch.arange(self.num_envs, device=self.device, dtype=torch.long) + 1
        self._cube_actor_ids = self.num_actors * torch.arange(self.num_envs, device=self.device, dtype=torch.long) + 2
        if self.conveyor_cfg is not None:
            self._conveyor_roots = self._initial_table_root_states.clone()
            self._conveyor_faces = self._conveyor_roots.new_tensor([[0, 0, 0, 1], [1, 0, 0, 0]])
            self._conveyor_face = 0
            self._wall_centers = self._root_states.view(self.num_envs, self.num_actors, 13)[:, 3:, :3]
            # Re-submit the stationary sides alongside the belt. On the GPU
            # a reset-only upload can leave a fixed collider inactive.
            self._conveyor_ids = torch.cat((self._table_actor_ids, self._robot_actor_ids + 3,
                                            self._robot_actor_ids + 4)).int()
            self._wall_half_extents = self._root_states.new_tensor(
                [size for _, size in self._wall_boxes]) * .5
            self.mask_step_change = torch.zeros_like(self.lin_circle_select)
        
        self.table_idx = self.gym.find_actor_rigid_body_index(self.envs[0], self.table_handles[0], "box", gymapi.DOMAIN_ENV)
        self._init_table_chassis_collision()
        
        self.lifted_success_threshold = self.cfg["env"]["liftedSuccessThreshold"]
        self.lifted_init_threshold = self.cfg["env"]["liftedInitThreshold"]
        self.base_object_distace_threshold = self.cfg["env"]["baseObjectDisThreshold"] # default 0.6
        self.lifted_object = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.pick_success = torch.zeros_like(self.lifted_object)
        self.pick_success_recorded = torch.zeros_like(self.lifted_object)
        self.pick_hold_progress = torch.zeros_like(self.lifted_object)
        self.best_pick_counter = torch.zeros_like(self.pick_counter)
        self.success_window = RollingEpisodeSuccess(window_size=success_window_size(len(self.obj_list)))
        self.episode_outcome_recorded = torch.zeros_like(self.lifted_object)
        
        self.highest_object = -torch.ones(self.num_envs, device=self.device, dtype=torch.float)
        self.curr_height = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        
        self.random_angle = torch.as_tensor(np.array([0, 1.5708, -1.5708]), device=self.device, dtype=torch.float)
        self.lifted_now = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        if self.pred_success:
            self.predlift_success_counter = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        # SGS and evaluation read the same latched outcome as the original task.
        self.episode_success = self.pick_success_recorded

    def _init_table_chassis_collision(self):
        """Match the physical trunk box, excluding the arm, gripper and legs."""
        asset = self.cfg["env"]["asset"]
        half, offset, rotation = read_chassis_box(
            os.path.join(asset["assetRoot"], asset["assetFileRobot"]))
        actor_body_idx = self.body_names_to_idx["trunk"]
        self.chassis_idx = self.gym.find_actor_rigid_body_index(
            self.envs[0], self.robot_handles[0], "trunk", gymapi.DOMAIN_ENV)
        if self.chassis_idx < 0:
            raise ValueError("table/chassis reset requires the trunk rigid body")
        self._chassis_half_extents = self._table_root_states.new_tensor(half)
        self._chassis_box_offset = self._table_root_states.new_tensor(offset).expand(self.num_envs, -1)
        self._chassis_box_rotation = self._table_root_states.new_tensor(rotation).expand(self.num_envs, -1)
        self._table_half_extents = self._table_root_states.new_tensor(
            [self.table_dims.x / 2, self.table_dims.y / 2, self.table_dims.z / 2])
        shape_range = self.gym.get_actor_rigid_body_shape_indices(
            self.envs[0], self.robot_handles[0])[actor_body_idx]
        robot_shapes = self.gym.get_actor_rigid_shape_properties(self.envs[0], self.robot_handles[0])
        table_shapes = self.gym.get_actor_rigid_shape_properties(self.envs[0], self.table_handles[0])
        self._table_chassis_rest_offset = (
            max(shape.rest_offset for shape in robot_shapes[shape_range.start:shape_range.start + shape_range.count])
            + max(shape.rest_offset for shape in table_shapes))
        self.table_chassis_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _update_table_chassis_collision(self):
        # Called after every gym.simulate(), not just the high-level action:
        # a transient hit remains a hard failure until this episode is reset.
        q = self._rigid_body_rot[:, self.chassis_idx]
        center = self._rigid_body_pos[:, self.chassis_idx] + quat_apply(q, self._chassis_box_offset)
        rotation = quat_mul(q, self._chassis_box_rotation)
        self.table_chassis_collision |= table_chassis_contact(
            center, rotation, self._chassis_half_extents,
            self._table_root_states[:, :3], self._table_root_states[:, 3:7],
            self._table_half_extents, self._contact_forces[:, self.chassis_idx],
            self._table_chassis_rest_offset)

    def _create_extra(self, env_i):
        self.env_ptr = self.envs[env_i]
        col_group = env_i
        col_filter = 0
        i = env_i

        obj_idx = i % len(self.obj_list)
        obj_asset = self.ycb_asset_list[obj_idx]
        obj_height = self.obj_height[obj_idx]

        table_pos = [0.0, 0.0 if self.conveyor_cfg is not None else 2.0, self.table_dims.z / 2]
        surface = table_pos[-1] + self.table_dims.z / 2
        self.table_heights[i] = surface

        table_start_pose = gymapi.Transform()
        table_start_pose.p = gymapi.Vec3(*table_pos)
        table_start_pose.r = gymapi.Quat(0, 0, 0, 1)
        self.table_start_pose = table_start_pose
        surface_filter = BELT_FILTER if self.conveyor_cfg is not None else col_filter
        self.table_handle = self.gym.create_actor(self.env_ptr, self.table_asset, table_start_pose, "table", col_group, surface_filter, 1)
        if self.conveyor_cfg is not None:
            self.gym.set_rigid_body_color(self.env_ptr, self.table_handle, 0,
                                          gymapi.MESH_VISUAL, gymapi.Vec3(0.12, 0.22, 0.26))

        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(0.0, 2.0, 0.5)  # initial position
        pose.r = gymapi.Quat(0, 0, 0.7071, -0.7071)  # initial orientation

        self.cube_start_pose = gymapi.Transform()
        self.cube_start_pose.p.x = table_start_pose.p.x 
        self.cube_start_pose.p.y = table_start_pose.p.y 
        self.cube_start_pose.p.z = surface + obj_height
        if self.conveyor_cfg is not None and self.obj_list[obj_idx] == "power_drill":
            self.cube_start_pose.r = gymapi.Quat(*self.obj_orn[obj_idx])

        self.cube_handle = self.gym.create_actor(self.env_ptr, obj_asset, self.cube_start_pose, "cube", col_group, col_filter, 2)

        if self.conveyor_cfg is not None:
            # Keep the original robot, belt, object actor and body order.
            top = surface - self.conveyor_cfg["tableDrop"]
            for j, ((dx, dy), size) in enumerate(self._wall_boxes):
                pose = gymapi.Transform()
                pose.p = gymapi.Vec3(table_pos[0] + dx, table_pos[1] + dy, top - size[2] / 2)
                side = self.gym.create_actor(self.env_ptr, self._side_asset, pose,
                                             f"side_table_{j}", col_group, TABLE_FILTER, 1)
                self.gym.set_rigid_body_color(self.env_ptr, side, 0, gymapi.MESH_VISUAL, gymapi.Vec3(.56, .60, .63))

        self.cube_indices[i] = self.gym.get_actor_index(self.env_ptr, self.cube_handle, gymapi.DOMAIN_SIM)

        self.cube_handles.append(self.cube_handle)
        self.table_handles.append(self.table_handle)

        if not self.no_feature:
            self.feature_obs[i, :] = self.features[obj_idx, :]
        self.init_height[i] = obj_height
        self.init_quat[i, :] = torch.tensor(self.obj_orn[obj_idx], device=self.device)

        ## create camera fixed in the floating table ## just when self.camera_test is True to debug  or to catch the image for grasp point prediction 
        if self.camera_test:
            fix_camera_handle = self._create_fix_cameras(self.env_ptr,self.table_handle,i)
            self.fix_camera_handles.append(fix_camera_handle)

            


    def _create_envs(self):
        asset_root = self.cfg["env"]["asset"]["assetRoot"]
        asset_file_ycb = self.cfg["env"]["asset"]["assetFileObj"]

        self.table_heights = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        # table
        self.table_dimz = 0.1
        self.table_dims = gymapi.Vec3(0.2, 0.2, self.table_dimz)
        table_options = gymapi.AssetOptions()
        if self.conveyor_cfg is not None:
            self.table_dims = gymapi.Vec3(self.conveyor_cfg["width"], self.conveyor_cfg["length"], self.table_dimz)
            self._wall_boxes = conveyor_table_boxes(self.conveyor_cfg)
            self.num_actors = 5  # robot, moving belt, object, two fixed side tables
            fixed = gymapi.AssetOptions()
            fixed.fix_base_link = True
            self._side_asset = self.gym.create_box(self.sim, *self._wall_boxes[0][1], fixed)
            # A dynamic surface with imposed tangential velocity gives PhysX
            # real friction contacts, including slip and release at the edge.
            table_options.disable_gravity = True
            table_options.linear_damping = 0.0
        table_options.fix_base_link = False
        table_options.density = 50000
        self.table_asset = self.gym.create_box(self.sim, self.table_dims.x, self.table_dims.y, self.table_dims.z, table_options)
        table_rigid_shape_props = self.gym.get_asset_rigid_shape_properties(self.table_asset)
        table_rigid_shape_props[0].friction = 2.0
        self.gym.set_asset_rigid_shape_properties(self.table_asset, table_rigid_shape_props)


        # cube 
        ycb_opts = gymapi.AssetOptions()
        ycb_opts.use_mesh_materials = True
        ycb_opts.vhacd_enabled = True
        ycb_opts.override_inertia = True
        ycb_opts.override_com = False
        ycb_opts.mesh_normal_mode = gymapi.COMPUTE_PER_VERTEX
        ycb_opts.disable_gravity = False  
        ycb_opts.fix_base_link = False    

        self.ycb_asset_list = []
        cprint(f"############## len(self.obj_list) is {len(self.obj_list)} ################" ,"yellow")
        for i in range(len(self.obj_list)):
            name = self.obj_list[i]
            file_path = self.multi_obj[name].get("urdf", asset_file_ycb + name + "/model.urdf")
            ycb_asset = self.gym.load_asset(self.sim, asset_root, file_path, ycb_opts)

            ycb_asset_props = self.gym.get_asset_rigid_shape_properties(ycb_asset)
            ######## important: because that cube's ycb_asset_props's obj(index) don't just have one ,you may look up to the .obj not just .urdf ######
            for i in range(len(ycb_asset_props)):
                ycb_asset_props[i].friction = 2.0

            self.gym.set_asset_rigid_shape_properties(ycb_asset, ycb_asset_props)
            self.ycb_asset_list.append(ycb_asset)

        self.table_handles, self.cube_handles = [], []
        self.cube_positions = np.zeros((self.num_envs, 2))  # store cube position
        self.cube_angles = np.zeros(self.num_envs)  # store cube angle
        self.cube_speeds = np.zeros(self.num_envs)    

        self.cube_indices = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)

        if not self.no_feature:
            self.feature_obs = torch.zeros(self.num_envs, self.num_features, device=self.device, dtype=torch.float)
            self.features = torch.tensor(self.features, device=self.device, dtype=torch.float)
        
        self.init_height = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        self.init_quat = torch.zeros(self.num_envs, 4, device=self.device, dtype=torch.float)
        

        super()._create_envs()
        


            
    def _record_episode_outcomes(self):
        """Publish the latest complete-task outcomes before step returns infos.

        The window holds 1000 episodes, or about 100 per object with more than
        ten objects (utils/pick_success.py: success_window_size).

        A reset is not itself an outcome. Only actual terminal steps enter the
        window, once per episode, including failures and timeouts. Simultaneous
        completions have no temporal order; ascending env ID breaks that tie.
        SGS contributes only full_task starts; ordinary resets all qualify.
        """
        finished = (self.reset_buf.bool() & ~self.episode_outcome_recorded
                    & (self.progress_buf > 0))
        env_ids = finished.nonzero(as_tuple=False).flatten()
        if env_ids.numel() == 0:
            return
        # All terminal episodes have been handled, even when their starting
        # configuration excludes them from the baseline comparison metric.
        self.episode_outcome_recorded[env_ids] = True
        sgs_enabled = getattr(self, "sgs_enabled", False)
        if sgs_enabled:
            config_ids = self.active_config_id[env_ids]
            family_ids = self.sgs_bank.tensors["family_id"]
            valid = (config_ids >= 0) & (config_ids < family_ids.numel())
            env_ids = env_ids[valid]
            full_task_id = self.sgs_bank.family_names.index("full_task")
            env_ids = env_ids[family_ids[config_ids[valid]] == full_task_id]
            frontier = getattr(self, "margin_frontier_active", None)
            if frontier is not None:
                # Sped-up tables are curriculum variants, not the bank's full task.
                env_ids = env_ids[~frontier[env_ids]]
        outcomes = torch.stack((env_ids % len(self.obj_list),
                                self.pick_success_recorded[env_ids].long()), dim=1)
        self.success_window.extend(outcomes.cpu().tolist())
        if getattr(self, 'pose_metrics', None) is not None:
            self.pose_metrics.finish(env_ids, self.pick_success_recorded)
        if getattr(self, 'yaw_metrics', None) is not None:
            valid = self.yaw_valid[env_ids] & ~self.physics_failed[env_ids]
            self.yaw_metrics.finish(env_ids[valid], self.pick_success_recorded)
            if self.yaw_curriculum is not None:
                self.yaw_curriculum.finish(env_ids, self.pick_success_recorded, valid)
        pool = getattr(getattr(self, 'pose_prior', None), 'pool', None)
        if pool is not None:
            # Keep normal failures and timeouts as policy controls. A damaged
            # simulator state supplies neither a positive nor a control sample.
            valid_ids = env_ids
            if hasattr(self, 'physics_failed'):
                valid_ids = env_ids[~self.physics_failed[env_ids].bool()]
            pool.finish(valid_ids, self.pick_success_recorded)
        # Replace the snapshot so object-specific rates disappear when their
        # last sample leaves the global window. Logging is independent of W&B.
        metrics = self.success_window.metrics(self.obj_list)
        self.extras["success_rate"] = metrics
        if len(self.obj_list) == 1:
            print({"success_rate": metrics, "window_size": self.success_window.window_size,
                   "scope": "full_task" if sgs_enabled else "ordinary_reset"})
        else:
            self._print_object_success_rates(metrics)

    def _print_object_success_rates(self, metrics, force=False):
        """One line per logging interval. With many objects, the per-step metrics
        dict (three entries per object) would flood stdout; TensorBoard keeps them all."""
        step = self.global_step_counter
        last_step = getattr(self, "_success_last_print_step", None)
        if not force and last_step is not None and step - last_step < getattr(self, "sgs_log_interval", 24):
            return
        tqdm.write(f"[Success step={step} window={self.success_window.window_size}] "
                   + format_success_summary(metrics, self.obj_list))
        self._success_last_print_step = step

    def compute_reward(self):
        super().compute_reward()
        # Some optional rewards can also terminate an episode. Record the final
        # done state, after all rewards, and before the trainer receives infos.
        self._record_episode_outcomes()

    def _reset_envs(self, env_ids):
        if getattr(self, "sgs_enabled", False):
            self._reset_sgs_envs(env_ids)
            return
        super()._reset_envs(env_ids)
        if len(env_ids) > 0:
            self.episode_step_sum[env_ids] += self.one_epoch_step[env_ids]
            self.one_epoch_step[env_ids] = 0.0
            if getattr(self, "margin_enabled", False):
                # The base reset restores the EE goal after its observation; recompute
                # the margin from the complete initial state, then the observation.
                self._reset_margin_state(env_ids)
                self._compute_observations(env_ids)
                

                
    def _reset_objs(self, env_ids):
        if len(env_ids)==0:
            return
        
        self._cube_root_states[env_ids] = self._initial_cube_root_states[env_ids]
        self._cube_root_states[env_ids,0] = self.cube_start_pose.p.x
        self._cube_root_states[env_ids,1] = self.cube_start_pose.p.y
        self._cube_root_states[env_ids,3] = self.cube_start_pose.r.x
        self._cube_root_states[env_ids,4] = self.cube_start_pose.r.y
        self._cube_root_states[env_ids,5] = self.cube_start_pose.r.z
        self._cube_root_states[env_ids,6] = self.cube_start_pose.r.w
        self._cube_root_states[env_ids,7:13] = 0.0
        self._cube_root_states[env_ids,2] = self.table_heights[env_ids] + self.init_height[env_ids]
        
        motion = self.conveyor_cfg or self.level01_motion_cfg
        yaw_limit = np.deg2rad(motion["objectYawLimitDeg"]) if motion is not None else np.pi / 12.0
        rand_yaw_box = torch_rand_float(-yaw_limit, yaw_limit, (len(env_ids), 1), device=self.device).squeeze(1)
        zero = torch.zeros_like(rand_yaw_box)
        # Left multiplication rotates about world z, preserving the object's support face.
        self._cube_root_states[env_ids, 3:7] = quat_mul(
            quat_from_euler_xyz(zero, zero, rand_yaw_box), self.init_quat[env_ids])
        self._cube_root_states[env_ids, 7:13] = 0.
        
    def _reset_table(self, env_ids):
        if len(env_ids)==0:
            return
        
        self._table_root_states[env_ids] = self._initial_table_root_states[env_ids]
        self._table_root_states[env_ids,0] = self.table_start_pose.p.x
        self._table_root_states[env_ids,1] = self.table_start_pose.p.y
        self._table_root_states[env_ids,3] = self.table_start_pose.r.x
        self._table_root_states[env_ids,4] = self.table_start_pose.r.y
        self._table_root_states[env_ids,5] = self.table_start_pose.r.z
        self._table_root_states[env_ids,6] = self.table_start_pose.r.w
        visible_start = (getattr(self, "level03_reset_cfg", None)
                         if self.table_level == "Level03" else None)
        if visible_start is not None:
            low, high = visible_start["tableYawRangeDeg"]
            yaw = torch_rand_float(low * np.pi / 180., high * np.pi / 180.,
                                   (len(env_ids), 1), device=self.device).squeeze(1)
            zero = torch.zeros_like(yaw)
            self._table_root_states[env_ids, 3:7] = quat_from_euler_xyz(zero, zero, yaw)

        # Sample the top surface height. The actor root is at the box centre.
        low, high = 0.5, 0.6
        if self.conveyor_cfg is not None:
            low, high = self.conveyor_cfg["minHeight"], self.conveyor_cfg["maxHeight"]
        surface = torch_rand_float(low, high, (len(env_ids), 1), device=self.device).squeeze(1)
        self.table_commands[env_ids, 4] = surface - self.table_dimz / 2.0
        self._table_root_states[env_ids, 2] = self.table_commands[env_ids, 4]
        self.table_heights[env_ids] = self.table_commands[env_ids, 4] + self.table_dimz / 2.0

    
    def _reset_actors(self, env_ids):
        self._reset_table(env_ids)
        self._reset_objs(env_ids)
        super()._reset_actors(env_ids)

        return
    
    def _reset_pick_state(self, env_ids):
        """Reset task progress identically for ordinary and bank initial states."""
        if hasattr(self, "table_chassis_collision"):
            self.table_chassis_collision[env_ids] = False
        self.lifted_object[env_ids] = 0
        self.lifted_now[env_ids] = False
        self.pick_success[env_ids] = False
        self.pick_success_recorded[env_ids] = False
        self.episode_outcome_recorded[env_ids] = False
        self.pick_hold_progress[env_ids] = False
        self.best_pick_counter[env_ids] = 0
        self.curr_height[env_ids] = 0.
        self.highest_object[env_ids] = -1.

    def _start_conveyor(self, env_ids):
        """Start the object upstream, abreast of the robot, at belt speed."""
        vy = self.vel_line_forward_y_level02[env_ids]
        self.lin_circle_select[env_ids] = False
        self.vel_angular_yaw[env_ids] = 0.
        self.table_commands[env_ids, :4] = 0.
        self.table_commands[env_ids, 1] = vy
        self.table_commands[env_ids, 5] = 0.

        center_y = self._table_root_states[env_ids, 1]
        entry_y = center_y - vy.sign() * (self.table_dims.y / 2 - self.conveyor_cfg["entryInset"])
        self._robot_root_states[env_ids, 1] = entry_y
        self._cube_root_states[env_ids, 1] = entry_y
        # Some collision meshes extend a few mm below their nominal support
        # height. Avoid a depenetration impulse without changing lift thresholds.
        self._cube_root_states[env_ids, 2] += 0.005
        self._cube_root_states[env_ids, 8] = vy

        # Reset supplies the level, unrotated pose and sampled height. Back
        # up by one tick so integration ends at the fixed center every time.
        self._conveyor_roots[env_ids] = self._table_root_states[env_ids]
        self._conveyor_roots[env_ids, 1] = center_y - vy * self.sim_params.dt
        self._conveyor_roots[env_ids, 8] = vy
        # The fixed sides never flip or translate with the belt. Sink the
        # unused height below the ground plane, keeping the exposed sides solid.
        side_top = self.table_heights[env_ids, None] - self.conveyor_cfg["tableDrop"]
        self._wall_centers[env_ids, :, 2] = side_top - self._wall_half_extents[:, 2]

    def _start_rolling_carrier(self, env_ids):
        """Level03 rollingStart: the carrier already cruises at reset and the object moves with it.

        The base reset left the motion at rest; start it mid-drive, then give the
        table its velocity (rotated into the world by its sampled yaw, as in
        floating_table_control) and the object the matching rigid-body velocity
        v + omega x r, so the first physics steps do not jerk the object.
        """
        self.level03_motion.start_rolling(env_ids)
        local = self.level03_motion.velocity()[env_ids]  # [n, 3]: local vx, vy, yaw rate
        self.table_commands[env_ids, 0:2] = local[:, :2]
        self.table_commands[env_ids, 5] = local[:, 2]
        planar = torch.cat((local[:, :2], torch.zeros_like(local[:, :1])), dim=-1)
        linear = quat_rotate(self._table_root_states[env_ids, 3:7], planar)
        linear[:, 2] = 0.
        yaw_rate = local[:, 2]
        self._table_root_states[env_ids, 7:10] = linear
        self._table_root_states[env_ids, 10:12] = 0.
        self._table_root_states[env_ids, 12] = yaw_rate
        lever = self._cube_root_states[env_ids, :2] - self._table_root_states[env_ids, :2]
        self._cube_root_states[env_ids, 7] = linear[:, 0] - yaw_rate * lever[:, 1]
        self._cube_root_states[env_ids, 8] = linear[:, 1] + yaw_rate * lever[:, 0]
        self._cube_root_states[env_ids, 9:12] = 0.
        self._cube_root_states[env_ids, 12] = yaw_rate

    def _reset_env_tensors(self, env_ids):
        super()._reset_env_tensors(env_ids)
        if self.table_level == "Level03" and self.level03_motion_cfg["rollingStart"]:
            self._start_rolling_carrier(env_ids)

        robot_ids_int64 = self._robot_actor_ids[env_ids]
        table_ids_int64 = self._table_actor_ids[env_ids]
        if hasattr(self, "_conveyor_roots"):
            self._start_conveyor(env_ids)
            # This reset calls simulate() for the whole scene. Re-anchor ALL
            # belts in the same upload, but only reset selected robots/objects.
            self._stage_conveyor()
            table_ids_int64 = self._conveyor_ids.long()
        cube_ids_int64 = self._cube_actor_ids[env_ids]
        multi_ids_int64 = torch.cat([robot_ids_int64, table_ids_int64, cube_ids_int64], dim=0)
        multi_ids_int32 = multi_ids_int64.to(torch.int32)
        robot_ids_int32 = robot_ids_int64.to(torch.int32)
        
        self.gym.set_dof_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self._dof_state),
                                                    gymtorch.unwrap_tensor(robot_ids_int32), len(robot_ids_int64))
        self.gym.set_actor_root_state_tensor_indexed(self.sim, gymtorch.unwrap_tensor(self._root_states),
                                                        gymtorch.unwrap_tensor(multi_ids_int32), len(multi_ids_int64))
        self.gym.simulate(self.sim)
        self._refresh_sim_tensors()
        self.render()

        self._reset_pick_state(env_ids)
        if getattr(self, "approach_shaping", "record") == "potential":
            # Distances were refreshed by the simulate() above: Phi(s_0).
            self._reset_shaping_potential(env_ids)
        if self.object_pose_predictor is not None:
            # super()._reset_envs computes observations immediately after this
            # method. Clear old history BEFORE that first new-episode observation.
            self.object_pose_predictor.reset(env_ids)
            self.object_pose_predictor.push(
                self._current_object_pose_in_arm_frame(env_ids), self.gym.get_sim_time(self.sim), env_ids)
        self._reset_perception(env_ids)
        if getattr(self, "tsil_enabled", False):
            self._reset_tsil_state(env_ids)
        return

    def _reset_perception(self, env_ids):
        """New episode: the object is acquired at the reset (the initial measurement)."""
        if getattr(self, "perception", None) is None:
            return
        self.perception.reset(env_ids, self._current_object_pose_in_arm_frame(env_ids),
                              self.gym.get_sim_time(self.sim))
        self.perception_lost[env_ids] = False

    def _update_perception(self):
        """Camera visibility, dropout-aware EKF update and the actor's pose estimate."""
        root = self._robot_root_states
        front, wrist = self.perception.visibility(self._cube_root_states[:, :3], root[:, :3], root[:, 3:7],
                                                  self.ee_pos, self.ee_orn)
        # The env's grasp proxy (lifted_grasp_mask without the height): the gripper is
        # commanded closed within 0.2 m, so the pose follows the gripper (inHandTracking).
        holding = (self.actions[:, 6] < 0) & (self.curr_dist < 0.2)
        self.perception.update(self.gym.get_sim_time(self.sim), self._current_object_pose_in_arm_frame(),
                               front, wrist, holding, self.object_pose_predictor)
    
    def _refresh_sim_tensors(self):
        super()._refresh_sim_tensors()
        self._update_curr_dist()
        if hasattr(self, "table_chassis_collision"):
            self._update_table_chassis_collision()
    
    def _update_curr_dist(self):
        # d_s = self.ee_pos - self._cube_root_states[:, :3]
        d = torch.norm(self.ee_pos - self._cube_root_states[:, :3], dim=-1)
        self.curr_dist[:] = d
        self.closest_dist = torch.where(self.closest_dist < 0, self.curr_dist, self.closest_dist)
        
        self.curr_height[:] = self._cube_root_states[:, 2] - self.table_heights - self.init_height
        self.highest_object = torch.where(self.highest_object < 0, self.curr_height, self.highest_object)

    def _current_object_pose_in_arm_frame(self, env_ids=None):
        """Measure xyz/xyzw relative to the arm anchor and full current body rotation."""
        robot = self._robot_root_states if env_ids is None else self._robot_root_states[env_ids]
        obj = self._cube_root_states if env_ids is None else self._cube_root_states[env_ids]
        # Compute from current roots, including immediately after an ordinary
        # reset when the cached arm_base may still belong to the previous state.
        offset = robot.new_tensor([0.3, 0., 0.09]).expand(robot.shape[0], -1)
        arm_base = quat_apply(robot[:, 3:7], offset) + robot[:, :3]
        return object_pose_in_arm_frame(obj[:, :3], obj[:, 3:7], arm_base, robot[:, 3:7])

    def _update_object_pose_prediction(self):
        if getattr(self, "perception", None) is not None:
            # Only camera (or in-hand) measurements reach the EKF; forecasts count
            # from the current time, also during a dropout.
            self._update_perception()
        elif self.object_pose_predictor is not None:
            # Fit relative object motion from A-frame measurements at each sample,
            # including changes caused by the robot's own translation and rotation.
            self.object_pose_predictor.push(
                self._current_object_pose_in_arm_frame(), self.gym.get_sim_time(self.sim))
            self.object_pose_predictor.predict()
        # Main line A: margins of the post-step state, before termination and rewards.
        if getattr(self, "margin_enabled", False):
            self._margin_step_update()

    def _future_object_observations(self, env_ids, current_object_obs):
        if self.object_pose_predictor is None:
            return self.future_object_obs[env_ids]
        horizons = len(self.pose_prediction_horizons)
        future = self.object_pose_predictor.future_poses[env_ids]
        # Forecasts already describe relative poses in A. Only change the
        # quaternion representation to RPY; do not transform them a second time.
        encoded = pose_to_rpy_observation(future.reshape(-1, 7)).reshape(-1, horizons, 6)
        valid = self.object_pose_predictor.valid[env_ids]
        encoded = torch.where(valid[:, None, None], encoded, current_object_obs[:, None, :])
        self.future_object_obs[env_ids] = torch.cat((encoded.flatten(1), valid[:, None].to(encoded.dtype)), dim=-1)
        return self.future_object_obs[env_ids]

    def _grasp_observation_rpy(self, quaternion):
        # Preserve the orientation feature order used by existing B1 checkpoints.
        return quat_to_euler_zyx(quaternion)

    def _compute_observations(self, env_ids=None):
        if env_ids is None:
            env_ids = to_torch(np.arange(self.num_envs), device=self.device, dtype=torch.long)

        obs = super()._compute_observations(env_ids)
        
        if not self.no_feature:
            if self.cfg["env"].get("lastCommands", False):
                self.obs_buf[env_ids] = torch.cat([self.feature_obs[env_ids, :], obs, self.command_history_buf[env_ids, -1]], dim=-1)
            else:
                ####### grasp predict #######
                grasp_predict_world_pos,grasp_predict_world_rpy = self.get_grasp_world(obs[...,-6:], env_ids)

                ####### related pose ########
                grasp_global_rot = quat_from_euler_xyz(grasp_predict_world_rpy[...,0],grasp_predict_world_rpy[...,1],grasp_predict_world_rpy[...,2])
                base_quat = self._robot_root_states[env_ids, 3:7]  # [num_envs, 4], base quaternion
                base_quat = base_quat.unsqueeze(1).repeat(1, grasp_global_rot.shape[1], 1)  # [num_env, n, 4] ， base quaternion
                base_quat_conj = quat_conjugate(base_quat)   # Inverse of base quaternion
                #  Compute local quaternion: q_local = q_base^(-1) * q_global
                ee_grasp_local_orn_quat = quat_mul(base_quat_conj, grasp_global_rot)
                grasp_predict_local_rpy = self._grasp_observation_rpy(ee_grasp_local_orn_quat)
                ####### related pose ########

                ####### related orientation ########
                # base_quat = self._robot_root_states[env_ids, 3:7]  # [num_envs, 4], base quaternion
                arm_base = self.arm_base[env_ids].unsqueeze(1).repeat(1, grasp_global_rot.shape[1], 1)
                relative_pos = grasp_predict_world_pos - arm_base
                grasp_predict_local_pos = quat_rotate_inverse_batched(base_quat, relative_pos)
                grasp_predict_local_pos[..., 2] = torch.clip(grasp_predict_local_pos[..., 2],
                    *self.cfg['env'].get('eeGoalZRange', [-0.6, 0.6]))
                ####### related orientation ########

                ####### grasp predict #######

                grasp_predict_world_pos_flat = grasp_predict_local_pos.view(grasp_predict_local_pos.shape[0], -1) ## [num_env,3*object_num]
                grasp_predict_world_rpy_flat = grasp_predict_local_rpy.view(grasp_predict_local_rpy.shape[0], -1) ## [num_env,3*object_num]
                future_obs = self._future_object_observations(env_ids, obs[:, :6])
                temporal_obs = self._tsil_observations(env_ids)
                # Critic-only elapsed fraction of the step limit: 0 at reset, 1 at timeout.
                critic_time_obs = (
                    self.progress_buf[env_ids, None].to(obs.dtype) / self.max_episode_length
                    if getattr(self, "num_critic_time_obs", 0) else obs.new_empty((len(env_ids), 0)))
                # Critic-only hidden reward state, placed just before the time channel.
                critic_state_obs = (
                    self._critic_reward_state(env_ids).to(obs.dtype)
                    if getattr(self, "num_critic_state_obs", 0) else obs.new_empty((len(env_ids), 0)))
                # Actor-visible margin tokens (EKF-based), placed before the critic-only blocks.
                margin_obs = (self._margin_observations(env_ids, obs) if getattr(self, "num_margin_obs", 0)
                              else obs.new_empty((len(env_ids), 0)))
                # ESRA-v2 privileged interception block (critic-only), before the margin block.
                esra_obs = (self._esra_observations(env_ids, obs) if getattr(self, "num_esra_obs", 0)
                            else obs.new_empty((len(env_ids), 0)))
                # Perception: the actor's staleness channel before the ESRA block and,
                # in front of it, the critic-only true object pose in frame A.
                tracker = getattr(self, "perception", None)
                perception_obs = (tracker.staleness(env_ids).to(obs.dtype)
                                  if tracker is not None and self.num_perception_obs
                                  else obs.new_empty((len(env_ids), 0)))
                truth_obs = (pose_to_rpy_observation(self._current_object_pose_in_arm_frame(env_ids)).to(obs.dtype)
                             if getattr(self, "num_truth_obs", 0) else obs.new_empty((len(env_ids), 0)))
                obs_new = torch.cat([obs[...,:-6],truth_obs,perception_obs,esra_obs,margin_obs,critic_state_obs,critic_time_obs,future_obs,temporal_obs,grasp_predict_world_pos_flat,grasp_predict_world_rpy_flat],dim = -1)

                self.obs_buf[env_ids] = torch.cat([self.feature_obs[env_ids, :], obs_new, self.action_history_buf[env_ids, -1]], dim=-1) # self.action_history_buf: [num_env,3,9], obs: [num_env, 61]

        else:
            if self.cfg["env"].get("lastCommands", False):
                self.obs_buf[env_ids] = torch.cat([obs, self.command_history_buf[env_ids, -1]], dim=-1)
            else:
                self.obs_buf[env_ids] = torch.cat([obs, self.action_history_buf[env_ids, -1]], dim=-1)
    
    def _compute_robot_obs(self, env_ids=None):
        if env_ids is None:
            robot_root_state = self._robot_root_states
            table_root_state = self._table_root_states
            cube_root_state = self._cube_root_states
            body_pos = self._rigid_body_pos
            body_rot = self._rigid_body_rot
            body_vel = self._rigid_body_vel
            body_ang_vel = self._rigid_body_ang_vel
            dof_pos = self._dof_pos
            dof_vel = self._dof_vel
            commands = self.commands
            table_dim = torch.tensor([0.6, 1.0, self.table_dimz]).repeat(self.num_envs, 1).to(self.device)
            base_quat_yaw = self.base_yaw_quat
            spherical_center = self.get_ee_goal_spherical_center()
            ee_goal_cart = self.curr_ee_goal_cart
            ee_goal_orn_rpy = self.curr_ee_goal_orn_rpy
        else:
            robot_root_state = self._robot_root_states[env_ids] 
            table_root_state = self._table_root_states[env_ids] 
            cube_root_state = self._cube_root_states[env_ids] 
            body_pos = self._rigid_body_pos[env_ids]
            body_rot = self._rigid_body_rot[env_ids]
            body_vel = self._rigid_body_vel[env_ids]
            body_ang_vel = self._rigid_body_ang_vel[env_ids]
            dof_pos = self._dof_pos[env_ids]
            dof_vel = self._dof_vel[env_ids]
            commands = self.commands[env_ids]
            # table_dim = torch.tensor([0.6, 1.0, self.table_dimz]).repeat(len(env_ids), 1).to(self.device)
            table_dim = torch.tensor([self.table_dims.x, self.table_dims.y, self.table_dims.z]).repeat(len(env_ids), 1).to(self.device) ## my change _table_dim
            base_quat_yaw = self.base_yaw_quat[env_ids]
            spherical_center = self.get_ee_goal_spherical_center()[env_ids]
            ee_goal_cart = self.curr_ee_goal_cart[env_ids]
            ee_goal_orn_rpy = self.curr_ee_goal_orn_rpy[env_ids]
            cube_vel = cube_root_state[:, 7:10]
            cube_angular = cube_root_state[:, 10:]
            cube_vel_local = quat_rotate_inverse(base_quat_yaw, cube_vel)
            cube_angular_local = quat_rotate_inverse(base_quat_yaw, cube_angular)
            ee_goal_global_cart = self.ee_goal_global_cart[env_ids]
            ee_goal_orn_quat = self.ee_goal_global_orn_quat[env_ids]
        
        obs = compute_robot_observations(robot_root_state, table_root_state, cube_root_state, body_pos,
                                         body_rot, body_vel, body_ang_vel, dof_pos, dof_vel, base_quat_yaw, spherical_center, commands, self.gripper_idx, table_dim,
                                         ee_goal_cart, ee_goal_orn_rpy, ee_goal_global_cart, ee_goal_orn_quat, self.use_roboinfo, self.floating_base)
        if self.num_velocity_obs == 0:
            # Tail: robot velocity (3), relative object velocity (2), world pose (6).
            # Keep the world pose for get_grasp_world; remove velocities, not zero them.
            obs = torch.cat([obs[..., :-11], obs[..., -6:]], dim=-1)
        
        return obs
    
    def step(self, actions: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Step the physics of the environment.

        Args:
            actions: actions to apply
        Returns:
            Observations, rewards, resets, info
            Observations are dict of observations (currently only one member called 'obs')
        """
        cmd_dim = 2
        pred_dim = 1 if self.pred_success else 0
        if self.near_goal_stop:
            self.extras["replaced_action"] = torch.clone(actions)
            ############### when the end-effector and the object 's distance is lower than 0.6m , the action will not to be applied. ############
            self.extras["replaced_action"][self.base_obj_dis < 0.6, -(cmd_dim+pred_dim):-pred_dim] = 0.0 # enforced these cmd to be 0
            # if not self.enable_camera:
            actions = self.extras["replaced_action"]
        
        # Randomly change the object position in a small probability (like 0.1)
        obj_move_prob = torch_rand_float(0, 1, (self.num_envs, 1), device=self.device).squeeze()
        changed_env_ids = torch.range(0, self.num_envs-1, dtype=int, device=self.device)[obj_move_prob < self.obj_move_prob] # This is a tensor with the length of env_nums
        self.now_env_ids = changed_env_ids
        self._reset_objs(changed_env_ids)

        self.extras["lifted_now"] = self.lifted_now.unsqueeze(-1)*2-1 # This is for the lifted results from the last step, exactly what we want. Lifted = 1, unlifted = -1
        res = super().step(actions)
        if getattr(self, "tsil_enabled", False):
            self._record_tsil_transition()
        if getattr(self, "hits_mode", "off") == "replay":
            self._record_hits_transition()
        if getattr(self, "sgs_enabled", False):
            self._sgs_pending_done.copy_(self.reset_buf.bool())
            self._print_sgs_success_rates()

        pred_lift = actions[...,-1] > 0
        if self.pred_success and (actions.shape[-1] == (self.action_space.shape[-1]+1)):
            pred_true = (self.lifted_now == pred_lift)
            self.predlift_success_counter = torch.where(pred_true, self.predlift_success_counter + 1, self.predlift_success_counter)

        ####### obeserve the velocity ###############
        # _rb_states = self.gym.acquire_rigid_body_state_tensor(self.sim)
        # rb_states = gymtorch.wrap_tensor(_rb_states)
        ####################################################
        
        return res
    
    def check_termination(self):
        super().check_termination()

        # Keep the legacy lift signal for approach/margin shaping and diagnostics.
        cube_height = self._cube_root_states[:, 2]
        box_pos = self._cube_root_states[:, :3]
        d1 = torch.norm(box_pos - self.ee_pos, dim=-1)
        self.lifted_now[:] = lifted_grasp_mask(
            cube_height, self.table_heights, self.init_height, d1,
            self.actions[:, 6], self.lifted_success_threshold)
        self.lifted_object[:] = self.lifted_now

        z_cube = self._cube_root_states[:, 2]
        # cube_falls = (z_cube < (self.table_heights + 0.03 / 2 - 0.05))
        cube_falls = z_cube+0.015 < self.table_heights # Fall or model glitch
        self._terminate_buf[:] |= cube_falls
        if getattr(self, "perception", None) is not None:
            # Lost track: no camera or in-hand measurement for longer than lostTimeout.
            self.perception_lost[:] = self.perception.lost()
            self._terminate_buf[:] |= self.perception_lost
        
        if self.enable_camera and self.cfg["env"].get("cameraVisibilityReset", True):
            robot_head_dir = quat_apply(self.base_yaw_quat, torch.tensor([1., 0., 0.], device=self.device).repeat(self.num_envs, 1))
            cube_dir = self._cube_root_states[:, :3] - self._robot_root_states[:, :3]
            cube_dir[:, 2] = 0
            cube_dir = cube_dir / torch.norm(cube_dir, dim=-1).unsqueeze(-1)
            # check if dot product is negative
            deviate_much = torch.sum(robot_head_dir * cube_dir, dim=-1) < 0. 
            fov_camera_pos = self._robot_root_states[:, :3] + quat_apply(self._robot_root_states[:, 3:7], torch.tensor(self.cfg["sensor"]["onboard_camera"]["position"], device=self.device).repeat(self.num_envs, 1))
            too_close_table = (fov_camera_pos[:, 0] > 0.)
            
            self._terminate_buf[:] |= deviate_much | too_close_table

        # Resolve hard failures before awarding success. Yaw alone does not
        # terminate the task; its optional shaping penalty is separate.
        if hasattr(self, "physics_failed"):
            self.extras.setdefault("diagnostics", {})["PhysX / failed environments per step"] = (
                self.physics_failed.sum())
            self._terminate_buf[:] |= self.physics_failed
            self.pick_success_recorded[self.physics_failed] = False
            self.lifted_object[self.physics_failed] = False
            self.lifted_now[self.physics_failed] = False
        if hasattr(self, "table_chassis_collision"):
            self._terminate_buf[:] |= self.table_chassis_collision
            # episode_success aliases this tensor; a collision cannot be counted
            # as success even if a previous callback already latched completion.
            self.pick_success_recorded[self.table_chassis_collision] = False
        self.reset_buf[:] |= self._terminate_buf
        if getattr(self, "stable_grip_enabled", False):
            count, best_count, progress, success = self._advance_stable_grip()
        else:
            count, best_count, progress, success = advance_pick_hold(
                self.lifted_object, self._terminate_buf.bool(), self.pick_counter,
                self.best_pick_counter, self.pick_success_recorded, self.hold_steps)
        self.pick_counter[:] = count
        self.best_pick_counter[:] = best_count
        self.pick_hold_progress[:] = progress
        self.pick_success[:] = success
        self.pick_success_recorded |= success
        self.success_counter[success] += 1
        self.success_onetime_counter[success & self.surpass_dist_flag] += 1
        self.reset_buf[:] |= self.pick_success_recorded
        # The last allowed step may complete the task. Hard failures still win.
        self.timeout_buf[:] &= ~(self.pick_success_recorded | self._terminate_buf.bool())

    # --------------------------------- reward functions ---------------------------------
    
    def _yaw_deviation(self):
        yaw = euler_from_quat(self._robot_root_states[:, 3:7])[2]
        return torch.abs(yaw - self.initial_yaw_z)

    def _reward_limit_yaw_rotation_penalty(self):
        delta_yaw = self._yaw_deviation()
        reward = torch.where(delta_yaw > np.deg2rad(60.0),
                             -torch.tanh(delta_yaw), torch.zeros_like(delta_yaw))
        return reward, reward

    # def _reward_gripper_grasp_expect_reward(self):
    #     reward = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
    #     mask = self.curr_dist < 0.1
    #     torch.abs(self._cube_root_states[:, 8]) > 0.1
    #     return reward,reward

    # def _reward_standpick(self):    # for when the ee approach the cube and encourage the robot to stand statically to grasp, but may not be suitable for aynamic grasping
    #     reward = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
    #     reward[(self.base_obj_dis < self.base_object_distace_threshold) & (self.commands[:, 0] < LIN_VEL_X_CLIP)] = 1.0
    #     if self.global_step_counter < self.train_reward_strict:
    #         reward = 0.
    #     return reward, reward
    
    def _reward_grasp_base_height(self):
        reward, _ = self._reward_base_height()
        # Repeating an interrupted hold must not earn its shaping reward again.
        reward *= self.pick_hold_progress
        
        return reward, reward
    
    def _reward_object_invisible(self):
        """1 while the object pose is unmeasured (env.perception); a negative scale penalizes it."""
        if getattr(self, "perception", None) is None:
            reward = torch.zeros(self.num_envs, device=self.device)
        else:
            reward = (~self.perception.measured).float()
        return reward, reward

    def _reward_approaching(self):
        """Reward approaching until the object is grasped at the target height."""
        if getattr(self, "approach_shaping", "record") == "potential":
            reward = self._potential_difference(0)
            return reward, reward
        reward, _ = super()._reward_approaching()
        reward *= ~self.lifted_object
        return reward, reward

    def _reward_lifting(self):
        if getattr(self, "approach_shaping", "record") == "potential":
            reward = self._potential_difference(1)
            return reward, reward
        return super()._reward_lifting()

    def _shaping_potential(self, env_ids=None):
        """[N, 2] potentials Phi = [approach, lift], each in [0, SLOPE * range].

        Non-negative potentials make a termination never pay a shaping bonus:
        the terminal step's difference is -Phi(s) <= 0.
        """
        distance = self.curr_dist if env_ids is None else self.curr_dist[env_ids]
        height = self.curr_height if env_ids is None else self.curr_height[env_ids]
        approach = APPROACH_POTENTIAL_RANGE_M - distance.clamp(0., APPROACH_POTENTIAL_RANGE_M)
        lift = height.clamp(0., self.lifted_success_threshold)
        return SHAPING_SLOPE_PER_M * torch.stack((approach, lift), dim=-1)

    def _reset_shaping_potential(self, env_ids):
        if len(env_ids):
            self.shaping_potential_prev[env_ids] = self._shaping_potential(env_ids)

    def _potential_difference(self, column):
        """gamma * Phi(s') - Phi(s), with Phi(terminal) = 0 (Ng et al. 1999).

        Episodes end here as true terminals (success, failure, or the time
        limit seen by the critic), so the shaped return differs from the
        original one only by -Phi(s_0), which no action can change.
        """
        current = self._shaping_potential()[:, column]
        terminal = self.reset_buf.bool()
        gamma = self.reward_options["shapingGamma"]
        reward = gamma * torch.where(terminal, torch.zeros_like(current), current) \
            - self.shaping_potential_prev[:, column]
        self.shaping_potential_prev[:, column] = current
        return reward

    def _critic_reward_state(self, env_ids):
        """[N, 7] hidden reward state for the critic only (CRITIC_REWARD_STATE_NAMES).

        approaching pays only when the EE beats its closest distance so far,
        lifting only when the object beats its highest height, and the hold
        reward counts consecutive lifted steps. None of these is in the frame.
        """
        closest = self.closest_dist[env_ids].clamp_min(0.)
        approach_gap = (self.curr_dist[env_ids] - closest).clamp_min(0.)
        if getattr(self, "stable_grip_enabled", False):
            grip = self._grip
            lift_gap = (grip.best_lift[env_ids] - grip.lift[env_ids]) * grip.height
            hold = (grip.hold_seconds[env_ids] / grip.duration).clamp(max=1.)
            best_hold = (grip.best_seconds[env_ids] / grip.duration).clamp(max=1.)
            lifted = grip.valid[env_ids].float()
        else:
            highest = self.highest_object[env_ids]
            # A fresh episode has no height record yet (-1); its gap is zero.
            lift_gap = torch.where(highest < 0, torch.zeros_like(highest),
                                   (highest - self.curr_height[env_ids]).clamp_min(0.))
            hold = self.pick_counter[env_ids].float() / self.hold_steps
            best_hold = self.best_pick_counter[env_ids].float() / self.hold_steps
            lifted = self.lifted_object[env_ids].float()
        command = torch.full_like(closest, float(self._command_reward_factor()))
        return torch.stack((closest, approach_gap, lift_gap, hold, best_hold, lifted, command), dim=-1)
    
    def _reward_base_approaching(self):
        rew, _ = super()._reward_base_approaching(self._cube_root_states[:, :3])
        return rew, rew
    
    def _reward_command_reward(self):
        rew, _ = super()._reward_command_reward(self._cube_root_states[:, :3])
        return rew, rew
    
    # def _reward_command_penalty(self):
    #     rew, _ = super()._reward_command_penalty(self._cube_root_states[:, :3])
    #     return rew, rew
    
    def _reward_ee_orn(self):
        rew, _ = super()._reward_ee_orn(self._cube_root_states[:, :3])
        return rew, rew
    
    def _reward_base_dir(self):
        rew, _ = super()._reward_base_dir(self._cube_root_states[:, :3])
        return rew, rew
    
    # --------------------------------- reward functions ---------------------------------
    


# --------------------------------- jit functions ---------------------------------

@torch.jit.script
def compute_robot_observations(robot_root_state, table_root_state, cube_root_state, body_pos, 
                               body_rot, body_vel, body_ang_vel, dof_pos, dof_vel, base_quat_yaw, spherical_center, commands, gripper_idx, table_dim, 
                               ee_goal_cart, ee_goal_orn_rpy, ee_goal_global_cart, ee_goal_orn_quat, use_roboinfo, floating_base) :
    # type: (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, Tensor, Tensor, Tensor, Tensor, Tensor,bool, bool) ->  torch.Tensor
    cube_pos = cube_root_state[:, :3]
    cube_orn = cube_root_state[:, 3:7]
    cube_rpy = torch.stack(euler_from_quat(cube_orn), dim=-1) # rot-squen: x-y-z
    cube_vel = cube_root_state[:, 7:10]
    cube_angular = cube_root_state[:, 10:]
    car_mainbody_vel = table_root_state[:, 7:10]
    car_mainbody_angular = table_root_state[:, 10:]
    
    ee_pos = body_pos[..., gripper_idx, :]
    ee_rot = body_rot[..., gripper_idx, :]
    ee_vel = body_vel[..., gripper_idx, :]
    ee_ang_vel = body_ang_vel[..., gripper_idx, :]
    # box pos and orientation  3+4=7
    # dof pos + vel  6+6=12
    # ee state  13
    if use_roboinfo:
        dof_pos = dof_pos[..., :]
        dof_vel = dof_vel[..., :-1] * 0.05
        if not floating_base:
            dof_pos = reindex_all(dof_pos)
            dof_vel = reindex_all(dof_vel)
    else:
        dof_pos = dof_pos[..., 12:-1] # arm_dof_pos
        dof_vel = dof_vel[..., 12:-1] # arm_dof_vel
    
    base_quat = robot_root_state[:, 3:7]
    arm_base_local = torch.tensor([0.3, 0.0, 0.09], device=robot_root_state.device).repeat(robot_root_state.shape[0], 1) ## have to change if change robot model
    arm_base = quat_apply(base_quat, arm_base_local) + robot_root_state[:, :3]
    
    object_pose_obs = object_pose_in_teacher_frame(cube_pos, cube_orn, arm_base, base_quat)
    cube_pos_local = object_pose_obs[:, :3]
    cube_orn_local_rpy = object_pose_obs[:, 3:]
    cube_vel_local = quat_rotate_inverse(base_quat_yaw, cube_vel)
    cube_angular_local = quat_rotate_inverse(base_quat_yaw, cube_angular) 
    car_mainbody_vel_local = quat_rotate_inverse(base_quat_yaw, car_mainbody_vel)
    car_mainbody_angular_local = quat_rotate_inverse(base_quat_yaw, car_mainbody_angular)
    car_mainbody_vel_local[...,0] = -car_mainbody_vel[...,1]
    car_mainbody_vel_local[...,1] = car_mainbody_vel[...,0]
    car_mainbody_angular_local[...,0] = -car_mainbody_angular[...,1]
    car_mainbody_angular_local[...,0] = car_mainbody_angular[...,0]
    
    table_pos_local = quat_rotate_inverse(base_quat_yaw, table_root_state[:, :3] - spherical_center)
    table_orn_local = quat_mul(quat_conjugate(base_quat_yaw), table_root_state[:, 3:7])
    table_dim_local = quat_rotate_inverse(base_quat_yaw, table_dim)

    ee_pos_local = quat_rotate_inverse(base_quat, ee_pos - arm_base)
    ee_rot_local = quat_mul(quat_conjugate(base_quat), ee_rot)
    ee_rot_local_rpy = torch.stack(euler_from_quat(ee_rot_local), dim=-1)
    
    robot_vel_local = quat_rotate_inverse(base_quat_yaw, robot_root_state[:, 7:10])
    cube_vel_local = cube_vel_local - robot_vel_local
    cube_vel_local = cube_vel_local[...,:2]
    
    obs = torch.cat((cube_pos_local, cube_orn_local_rpy, ee_pos_local, ee_rot_local_rpy, dof_pos, dof_vel,
                     commands, ee_goal_cart, ee_goal_orn_rpy, robot_vel_local ,cube_vel_local ,cube_pos, cube_rpy), dim=-1) ## 61 + 6
    obs_have_cube_vel = torch.cat((cube_pos_local, cube_orn_local_rpy, car_mainbody_vel_local, car_mainbody_angular_local, ee_pos_local, ee_rot_local_rpy, dof_pos, dof_vel,
                     commands, ee_goal_cart, ee_goal_orn_rpy, robot_vel_local), dim=-1) # if have robo_info: have total 67 dim, if not, have 67-24 dim

    return obs
