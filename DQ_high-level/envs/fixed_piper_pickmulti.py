"""Table-mounted Piper-L picking free rigid bodies from a straight conveyor."""
import math
from pathlib import Path
import tempfile

from isaacgym import gymapi, gymtorch
import torch

from .b1z1_pickmulti import CRITIC_REWARD_STATE_NAMES
from .d1_piper_pickmulti import D1PiperPickMulti
from utils.conveyor import conveyor_speed_range, workbench_urdf
from utils.d1_piper_robot import load_fixed_piper_spec


class FixedPiperPickMulti(D1PiperPickMulti):
    fixed_arm = True
    low_action_dim = 0
    load_robot_spec = staticmethod(load_fixed_piper_spec)
    # Conservative planar bound from the Piper chain including its TCP.
    margin_reach_overrides = {'base_speed': 0., 'yaw_rate': 0., 'arm_reach': .85}
    # Extra belt material keeps the entire working length covered on every wrap.
    belt_period = .10

    def _create_envs(self):
        # Preserve the shared robot / carrier / object indices. The fourth actor
        # is the static workbench supporting the arm, beside the moving belt.
        self.num_actors = 4
        self.belt = self.cfg['env']['conveyor']
        self.object_yaw_range = tuple(map(math.radians, self.belt['yawRangeDeg']))
        x, y, z = self.robot_start_pose
        self.table_size = (self.belt['width'], self.belt['length'] + self.belt_period, .06)
        self.table_position = (x + self.belt['centerX'], y, z - self.table_size[2] / 2)
        options = gymapi.AssetOptions()
        options.fix_base_link = True
        # Both roller covers belong to the fixed workbench. Only the belt
        # between the covers touches the load. No extra actors or contacts.
        with tempfile.TemporaryDirectory() as directory:
            asset = Path(directory) / 'workbench.urdf'
            asset.write_text(workbench_urdf(
                self.belt, z, self.table_size[2], self.belt_period, self.sim_params.dt))
            self.bench_asset = self.gym.load_asset(self.sim, directory, asset.name, options)
        self.bench_pose = gymapi.Transform()
        self.bench_pose.p = gymapi.Vec3(x, y, 0.)
        super()._create_envs()
        self.init_quat = torch.nn.functional.normalize(self.init_quat, dim=-1)

    def _create_extra(self, env_i):
        super()._create_extra(env_i)
        env = self.envs[env_i]
        self.gym.create_actor(env, self.bench_asset, self.bench_pose, 'workbench', env_i, 0, 3)
        self.gym.set_rigid_body_color(env, self.table_handle, 0, gymapi.MESH_VISUAL,
                                      gymapi.Vec3(.15, .26, .32))

    def _init_table_chassis_collision(self):
        # No chassis. Arm, gripper, object and workbench still have PhysX contacts.
        self._belt_ids = self._table_actor_ids.to(torch.int32)

    def _reset_actors(self, env_ids):
        self._dof_pos[env_ids] = self._initial_dof_pos[env_ids]
        self._dof_vel[env_ids] = 0.
        self.gripper_dof_pos[env_ids] = self._dof_pos[env_ids][:, self.finger_ids]
        self.update_roboinfo()

        bounds = conveyor_speed_range(self.belt, self.global_step_counter, self.total_timesteps, self.eval)
        speed = self.table_commands.new_empty(len(env_ids)).uniform_(*bounds)
        self.table_commands[env_ids, 1] = speed
        self.table_commands[env_ids, 4] = self.table_position[2]
        self._table_root_states[env_ids] = self._initial_table_root_states[env_ids]
        self._table_root_states[env_ids, 8] = speed
        self._reset_objs(env_ids)

    def _reset_objs(self, env_ids):
        if not len(env_ids):
            return
        # Rotate about world Z, keeping the asset's support face and height.
        super()._reset_objs(env_ids, yaw_range=self.object_yaw_range)
        sample = self._cube_root_states.new_empty(len(env_ids))
        dx = self.belt['xJitter']
        self._cube_root_states[env_ids, 0] = self.table_position[0] + sample.uniform_(-dx, dx)
        self._cube_root_states[env_ids, 1] = self.table_position[1] + sample.uniform_(*self.belt['startYRange'])
        self._cube_root_states[env_ids, 8] = self.table_commands[env_ids, 1]

    def floating_table_control(self):
        # Let PhysX advance the belt between wraps. Pinning its centre each
        # tick fights static friction and slows down the load. Only the belt
        # is driven, so the object can slip, stop or leave it when grasped.
        lower = self.table_position[1] - self.belt_period / 2
        phase = (self._table_root_states[:, 1] - lower).remainder_(self.belt_period)
        self._table_root_states.copy_(self._initial_table_root_states)
        self._table_root_states[:, 1] = lower + phase
        self._table_root_states[:, 8] = self.table_commands[:, 1]
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self._root_states),
            gymtorch.unwrap_tensor(self._belt_ids), len(self._belt_ids))

    def check_termination(self):
        super().check_termination()
        # The far end is beyond the arm's reach. Finish misses without waiting
        # for the object to topple off the edge or the episode to time out.
        downstream = self._cube_root_states[:, 1] >= self.table_position[1] + self.belt['length'] / 2
        missed = downstream & ~self.lifted_now
        self._terminate_buf[:] |= missed
        self.reset_buf[:] |= missed
        self.timeout_buf[:] &= ~missed

    def _update_object_pose_prediction(self):
        super()._update_object_pose_prediction()
        if self.perception is not None:
            # Actions used the previous measurement. Log that hold separately
            # from the detection that will drive the next policy decision.
            metrics = self.extras.setdefault("diagnostics", {})
            metrics["Perception / measured fraction"] = self.perception.measured.float().mean()
            metrics["Perception / hold fraction"] = self._holding_for_pose.float().mean()
            metrics["Perception / lost after motion fraction"] = (
                ~self.perception.measured & ~self._holding_for_pose).float().mean()

    def _fixed_grasp_settings(self):
        # Keep saved tasks without this block and potential-based shaping intact.
        if getattr(self, 'approach_shaping', 'record') == 'record':
            return self.cfg['reward'].get('fixedGrasp')
        return None

    def _reset_pick_state(self, env_ids):
        super()._reset_pick_state(env_ids)
        if self._fixed_grasp_settings() is not None:
            # Zero is the object's resting height. The inherited -1 sentinel
            # would let the next physics refresh set a record without a grasp.
            self.highest_object[env_ids] = 0.

    def _reward_approaching(self):
        reward, _ = super()._reward_approaching()
        settings = self._fixed_grasp_settings()
        if settings is not None:
            # The conveyor itself closes much of the distance to the TCP.
            fade = settings['approachFadeDistance']
            weight = (fade - self.curr_dist) / (fade - settings['approachFullDistance'])
            reward *= weight.clamp(settings['approachMinWeight'], 1.)
            if hasattr(self, '_holding_for_pose'):
                # The belt can set a distance record while motion is inhibited.
                reward.masked_fill_(self._holding_for_pose, 0.)
        return reward, reward

    def _grasp_height(self, settings, env_ids=slice(None)):
        near = self.curr_dist[env_ids] < settings['liftDistance']
        closed = self.actions[env_ids, 6] < 0
        height = self.curr_height[env_ids].clamp(0., self.lifted_success_threshold)
        return torch.where(near & closed, height, 0.)

    def _reward_lifting(self):
        settings = self._fixed_grasp_settings()
        if settings is None:
            return super()._reward_lifting()
        # Include the step crossing the target, then cap the record there.
        best = torch.maximum(self.highest_object, self._grasp_height(settings))
        reward = torch.tanh(10. * (best - self.highest_object))
        self.highest_object.copy_(best)
        return reward, reward

    def _command_reward_factor(self):
        # No base command on this robot. Keep its critic channel at zero
        # throughout training, including the mobile task's halfway switch.
        return 0.

    def _critic_reward_state(self, env_ids):
        state = super()._critic_reward_state(env_ids)
        settings = self._fixed_grasp_settings()
        if settings is not None:
            height = self._grasp_height(settings, env_ids)
            gap = (self.highest_object[env_ids] - height).clamp_min(0.)
            state[:, CRITIC_REWARD_STATE_NAMES.index('lift_gap')] = gap
        return state

    def _reward_pick_hold_progress(self):
        # advance_pick_hold only flags new consecutive-hold records.
        reward = self.pick_hold_progress.float()
        return reward, reward
