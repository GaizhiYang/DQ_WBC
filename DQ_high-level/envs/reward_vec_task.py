from .vec_task import VecTask
import torch
import torch.nn.functional as F
import numpy as np
from isaacgym.torch_utils import *

COMMAND_SMOOTH_THRESHOLD=0.2 ## my add ##my change

class RewardVecTask(VecTask):
    # --------------------------------- reward functions ---------------------------------
    def _reward_approaching(self):
        # Change the reward function to be based on the distance between the gripper and the cube
        dist_delta = self.closest_dist - self.curr_dist
        self.closest_dist = torch.minimum(self.closest_dist, self.curr_dist)

        dist_delta = torch.clip(dist_delta, 0., 10.)
        reward = torch.tanh(10.0 * dist_delta)      
        return reward, reward
    
    def _reward_reach(self): # no use
        goal_dist = torch.norm(self.ee_pos - self._cube_root_states[:, :3], dim=-1)
        reached_now = goal_dist < 0.08
        reward = torch.where(reached_now, torch.ones_like(self.reset_buf, dtype=torch.float), torch.zeros_like(self.reset_buf, dtype=torch.float))
        self.reset_buf = torch.where(reached_now, torch.ones_like(self.reset_buf), self.reset_buf)
        return reward, reward
    
    def _reward_lifting(self):
        height_delta = self.curr_height - self.highest_object # this curr_height refer to the cube lifted away from the table, if the cube don't be lifed, this arg won't change
        self.highest_object = torch.maximum(self.highest_object, self.curr_height)
        height_delta = torch.clip(height_delta, 0., 10.)
        lifting_rew = torch.tanh(10.0 * height_delta)
        
        reward = torch.where(self.lifted_object, torch.zeros_like(lifting_rew), lifting_rew)
        
        return reward, reward
    
    def _reward_pick_up(self):
        if getattr(self, "reference_baseline", False):
            from utils.reference_baseline import pick_up_reward
            return pick_up_reward(self)
        # Success/counting/termination are updated once by check_termination,
        # independently of whether this reward is enabled and in train or eval.
        reward = self.pick_success.to(dtype=torch.float)
        if getattr(self, "tsil_enabled", False):
            # The goal is soft: slow successes retain their original task
            # success label and receive a multiplier in [1, 2].
            reward = reward * (1.0 + (self.tsil_episode_D /
                                      self.tsil_elapsed.clamp_min(1e-8)).clamp(max=1.0))
        if getattr(self, "hits_mode", "off") != "off":
            # HITS: scores from T on the recorded object track (utils/hits.py).
            # hitsBonus none (log, and replay by default) leaves the reward unchanged.
            eta = self._hits_pick_up_efficiency()
            factor = self._hits_reward_multiplier(eta)
            if factor is not None:
                reward = reward * factor
        return reward, reward
    
    def _reward_acc_penalty(self):
        arm_vel = self._dof_vel[:, -(6 + self.num_gripper_joints):-self.num_gripper_joints]
        last_arm_vel = self._last_dof_vel[:, -(6 + self.num_gripper_joints):-self.num_gripper_joints]
        penalty = torch.norm(arm_vel - last_arm_vel, dim=-1) / self.dt
        reward = 1 - torch.exp(-penalty)
        return reward, reward
    
    def _reward_command_reward(self, obj_pos):
        base_obj_dis = obj_pos[:, :2] - self.arm_base[:, :2]
        base_obj_dis = torch.norm(base_obj_dis, dim=-1)
        
        reward = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        reward[base_obj_dis < COMMAND_SMOOTH_THRESHOLD] = torch.exp(-torch.abs(self.commands[:, 0]))[base_obj_dis < COMMAND_SMOOTH_THRESHOLD] # linear vel smooth 
        if getattr(self, "tsil_enabled", False):
            # Capture before the training curriculum gate, without invoking
            # reward functions a second time during recording or replay.
            self.tsil_reward_command_raw.copy_(
                reward * self.reward_scales.get("command_reward", 0.0))
        if getattr(self, "hits_mode", "off") == "replay":
            # Ungated for HITS replay returns, which apply the current gate.
            self.hits_reward_command_raw.copy_(
                reward * self.reward_scales.get("command_reward", 0.0))

        reward = reward * self._command_reward_factor()

        return reward, reward

    def _command_reward_factor(self):
        """Training-phase weight of command_reward in [0, 1] (reward.commandRewardSchedule).

        step:     0 before total_timesteps / 2, then 1 (the original switch)
        constant: 1 from the first step
        ramp:     rises linearly to 1 over the first commandRewardRampFraction of training
        """
        reward_cfg = self.cfg.get("reward", {})
        schedule = reward_cfg.get("commandRewardSchedule", "step")
        if schedule == "constant":
            return 1.0
        if schedule == "ramp":
            ramp_steps = reward_cfg.get("commandRewardRampFraction", 0.2) * self.total_timesteps
            return min(1.0, self.global_step_counter / ramp_steps) if ramp_steps > 0 else 1.0
        return 0.0 if self.global_step_counter < self.train_reward_strict else 1.0

    # def _reward_command_penalty(self, obj_pos):
    #     # penalty = torch.where(torch.norm(self.ee_pos - self._cube_root_states[:, :3], dim=-1) < 0.1, torch.norm(self.commands[:, :3], dim=-1), \
    #     #     torch.zeros_like(self.reset_buf, device=self.device, dtype=torch.float)) # gripper and object
        
    #     base_obj_dis = obj_pos[:, :2] - self.arm_base[:, :2]
    #     base_obj_dis = torch.norm(base_obj_dis, dim=-1)
        
    #     penalty = torch.where(base_obj_dis < COMMAND_SMOOTH_THRESHOLD, torch.norm(self.commands[:, :1], dim=-1), \  # pitch angualr vel
    #         torch.zeros_like(self.reset_buf, device=self.device, dtype=torch.float)) # gripper and object
        
    #     if self.global_step_counter < self.train_reward_strict:
    #         penalty = 0.
    #     else:
    #         pass
    #         # cube_height = self._cube_root_states[:, 2]
    #         # box_pos = self._cube_root_states[:, :3]
    #         # d1 = torch.norm(box_pos - self.ee_pos, dim=-1)
    #         # lifted_now = torch.logical_and(((cube_height - self.table_heights) > self.lifted_init_threshold), d1 < 0.1)
    #         # penalty[lifted_now] = 0.
            
    #     return penalty, penalty
    
    def _reward_action_penalty(self):
        penalty = torch.norm(self.actions, dim=-1)
        rew = 1 - torch.exp(-10.*penalty)
        return rew, penalty
    
    def _reward_gripper_rate(self):
        diff = torch.norm(self.actions[:, 6:7] - self.last_actions[:, 6:7], dim=-1)
        rew = diff # 1 - torch.exp(-10.*diff)
        if self.global_step_counter < self.train_reward_strict:
            rew = 0

        return rew, diff
    
    def _reward_action_rate(self):
        diff = torch.norm(self.actions[:, 7:9] - self.last_actions[:, 7:9], dim=-1)
        rew = diff # 1 - torch.exp(-10.*diff)

        return rew, diff
    
    def _reward_ee_orn(self, obj_pos):
        ee_x_dir = torch.tensor([1., 0., 0.], device=self.device).repeat(self.num_envs, 1)
        ee_x_dir_world = quat_apply(self.ee_orn, ee_x_dir)
        obj_dir = obj_pos - self.ee_pos
        obj_dist = torch.norm(obj_dir, dim=-1)
        
        far_obj = obj_dist >= 0.01
        rew = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        obj_dir_unit = obj_dir[far_obj] / obj_dist[far_obj].unsqueeze(-1)
        # rew[far_obj] = torch.abs(torch.abs(torch.sum(ee_x_dir_world[far_obj] * obj_dir_unit, dim=-1)) - 1)
        rew[far_obj] = F.cosine_similarity(ee_x_dir_world[far_obj], obj_dir_unit)
        
        return rew, rew
    
    def _reward_base_approaching(self, obj_pos):
        base_obj_dis = obj_pos[:, :2] - self.arm_base[:, :2]
        base_obj_dis = torch.norm(base_obj_dis, dim=-1)
        delta_dis = torch.abs(base_obj_dis - self.base_object_distace_threshold)
        reward = torch.tanh(-10*delta_dis) + 1
        
        return reward, reward
    
    def _reward_base_dir(self, obj_pos): # cube's pos
        base_x_dir = torch.tensor([1., 0., 0.], device=self.device).repeat(self.num_envs, 1)
        base_x_dir_world = quat_apply(self.base_yaw_quat, base_x_dir) 
        obj_dir = obj_pos - self._robot_root_states[:, :3]
        if getattr(self, "reference_baseline", False):
            obj_dir[:, :2] = 0.  # Preserve the reference teacher's original implementation.
        else:
            obj_dir[:, 2] = 0.  # Compare heading with the horizontal direction to the object.
        obj_dist = torch.norm(obj_dir, dim=-1)
        
        safe_dis = obj_dist >= 0.01
        obj_dir_unit = obj_dir[safe_dis] / obj_dist[safe_dis].unsqueeze(-1) 
        rew = torch.zeros(self.num_envs, device=self.device, dtype=torch.float)
        rew[safe_dis] = F.cosine_similarity(base_x_dir_world[safe_dis], obj_dir_unit)
        
        return rew, rew
    
    # def _reward_table_contact_penalty(self):
    #     table_contact_force = torch.norm(self._contact_forces[:, self.table_idx], dim=-1)
    #     reward = torch.zeros_like(self.reset_buf, device=self.device, dtype=torch.float)
    #     reward[table_contact_force > 5] = -1.
    #     return table_contact_force, table_contact_force
    
    def _reward_rad_penalty(self):
        radius = torch.norm(self.curr_ee_goal_cart, dim=-1)
        limit = 0.9
        rew = torch.exp(-torch.abs(radius - limit) / 0.15)
        return rew, rew
    
    def _reward_base_ang_pen(self):
        base_ang_vel = quat_rotate_inverse(self._robot_root_states[:, 3:7], self._robot_root_states[:, 10:13])
        rew = torch.norm(base_ang_vel, dim=-1)
        return rew, rew
    
    def _update_base_yaw_quat(self):
        base_yaw = euler_from_quat(self._robot_root_states[:, 3:7])[2]
        self.base_yaw_euler = torch.cat([torch.zeros(self.num_envs, 2, device=self.device), base_yaw.view(-1, 1)], dim=1)
        self.base_yaw_quat = quat_from_euler_xyz(torch.tensor(0), torch.tensor(0), base_yaw)
        
    def _reward_base_height(self):
        # Penalize base height away from target
        base_height = torch.mean(self._robot_root_states[:, 2].unsqueeze(1), dim=1)
        reward = torch.exp(-torch.abs(base_height - self.cfg['reward']['base_height_target']))
        return reward, base_height
