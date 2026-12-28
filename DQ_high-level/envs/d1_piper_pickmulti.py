"""D1 wheeled quadruped + Piper-L teacher task using the exported DreamWaQ actor.

The high-level task/rewards are shared with B1Z1PickMulti. Robot state, the
locomotion actor contract, and arm/gripper control are explicitly name-mapped.
"""
import math
import torch
import torch.nn.functional as F
from pathlib import Path
from isaacgym import gymapi
from isaacgym.torch_utils import (quat_apply, quat_rotate_inverse, quat_mul,
                                 quat_conjugate, euler_from_quat, quat_from_euler_xyz)

from .b1z1_pickmulti import B1Z1PickMulti
from modules.esra import validate_esra_layout
from utils.config import ee_delta_limits, pose_prior_config, validate_stable_grip_task
from utils.object_pose import object_pose_in_arm_frame, pose_to_rpy_observation
from utils.table_collision import (read_chassis_boxes, table_chassis_contact,
                                   conveyor_chassis_contact, conveyor_wheel_contact,
                                   conveyor_wheel_prediction)
from utils.conveyor import set_conveyor_robot_filters
from utils.d1_piper_robot import ASSET_PATH, load_d1_piper_spec
from utils.d1_piper_asset import (read_urdf_body_properties, read_wheel_cylinders, restore_urdf_body_properties,
                                 validate_mjcf_source)
from utils.d1_piper_gripper import (gripper_motor_effort, gripper_control_settings,
                                   configure_gripper_tendon)
from utils.d1_piper_orientation import rotation_6d, integrate_rotation_vector
from utils.d1_piper_policy import (D1PiperPolicy, D1PiperHistory,
                                  build_d1_policy_observation, process_d1_actions,
                                  clip_d1_motor_effort)

# R-online's reach floor needs an upper bound of the EE's reach from the arm
# base: Piper-L reaches 0.85 m in the plane and 0.97 m in 3D (FK over its limits).
PIPER_REACH_BOUND = 1.0


def unsupported_margin_features(margin):
    """env.margin features not ported to D1/Piper; R-online itself (reachModel,
    online T, shaping) is supported."""
    margin = margin or {}
    if not margin.get('reachModel', ''):
        return []
    unsupported = []
    if margin.get('tokens', False):
        unsupported.append('margin tokens')
    if margin.get('curriculum', 'disabled') != 'disabled':
        unsupported.append('the margin curriculum')
    if margin.get('hits', 'off') not in ('off', False):
        unsupported.append('HITS')
    return unsupported


class D1PiperPickMulti(B1Z1PickMulti):
    collapse_fixed_joints = False
    replace_cylinder_with_capsule = False  # Wheel cylinders must remain wheels.
    # Source PhysX 5 uses analytic cylinders. Gym tessellates them: 32 sides
    # reduce wheel contact discretization while keeping 64 vertices per hull
    # and 32 per cap, within the GPU convex-contact limits.
    slices_per_cylinder = 32
    robot_collision_filter = 1  # Source Isaac Lab articulation disables self collisions.
    recompute_robot_inertia = False  # Preserve the supplied URDF inertia tensors.
    randomize_gripper_reset = False  # Reset must satisfy the mechanical coupling.
    low_action_dim = 16
    ee_body_name = 'end_effector'
    wrist_body_name = 'link6'
    flange_body_name = 'flange_link'

    def __init__(self, *args, **kwargs):
        self.robot_spec = load_d1_piper_spec()
        self._source_body_properties = read_urdf_body_properties(ASSET_PATH)
        cfg = kwargs['cfg']
        settings = cfg['env']
        self.pose_prior = None
        self.pose_metrics = None
        self.yaw_curriculum = None
        self.yaw_metrics = None
        self.eval_box_direction = None
        self.joint_approach = None
        prior = pose_prior_config(settings)
        if prior['jointApproach']:
            cfg['reward']['scales']['ee_orn'] = 0.
        use_prior = prior['mode'] != 'off' and not kwargs.get('eval', False)
        if use_prior:
            # The per-episode limit applies AFTER weighting, inside PosePrior.step.
            cfg['reward']['scales']['pose_prior'] = 1.
        self.stable_grip_enabled = settings.get('stableGrip', {}).get('enabled', False)
        if self.stable_grip_enabled:
            validate_stable_grip_task(settings)
        self.arm_limit_start_rad = math.radians(cfg['reward'].get('armLimitStartDeg', 10.))
        if not math.isfinite(self.arm_limit_start_rad) or self.arm_limit_start_rad <= 0:
            raise ValueError('reward.armLimitStartDeg must be finite and positive')
        if not cfg['reward']['scales'].get('arm_limit', 0.) <= 0.:
            raise ValueError('reward.scales.arm_limit must be non-positive')
        for key in ('wheel_table', 'wheel_prediction'):
            scale = cfg['reward']['scales'].get(key, 0.)
            if not math.isfinite(scale) or scale > 0.:
                raise ValueError(f'reward.scales.{key} must be non-positive and finite')
            if scale and settings.get('D1_bench_task_level') != 'Level02':
                raise ValueError(f'reward.scales.{key} requires the Level02 conveyor')
        self.arm_orientation_representation = settings.get('armOrientationRepresentation', 'rpy')
        if self.arm_orientation_representation not in ('rpy', 'rotation6d'):
            raise ValueError('armOrientationRepresentation must be rpy or rotation6d')
        self.arm_step_control = settings.get('armStepControl', 'legacy')
        if self.arm_step_control not in ('legacy', 'rebase', 'bounded'):
            raise ValueError('armStepControl must be legacy, rebase or bounded')
        if self.arm_step_control != 'legacy' and self.arm_orientation_representation != 'rotation6d':
            raise ValueError('Arm step control needs rotation6d')
        self.gripper_control = gripper_control_settings(settings.get('gripperControl', {}), self.robot_spec)
        if (settings.get('sgs', {}).get('mode', 'disabled') != 'disabled'
                or settings.get('tsil', {}).get('enabled', False)
                or settings.get('floatingBase', False)
                or cfg.get('sensor', {}).get('enableCamera', False)):
            raise ValueError('D1/Piper teacher currently requires ordinary pose observations, no SGS/TSIL/floating base')
        unsupported = unsupported_margin_features(settings.get('margin', {}))
        if unsupported:
            raise ValueError('D1/Piper supports R-online, but not ' + ', '.join(unsupported))
        # R-online geometry (utils/margin_task.py): the query frame sits at the
        # Piper mount; the reach floor uses Piper's reach bound.
        self.margin_arm_base_offset = tuple(self.robot_spec.arm_base_position)
        self.margin_reach_overrides = {'arm_reach': PIPER_REACH_BOUND}
        kwargs['num_gripper_dof'] = 2
        kwargs['observe_gait_commands'] = False
        kwargs['mask_arm'] = False
        super().__init__(*args, **kwargs)
        if self.stable_grip_enabled and self.grasps_in_tcp_frame:
            from utils.pose_metrics import GraspPoseMetrics
            self.pose_metrics = GraspPoseMetrics(
                self.T_grasp_in_obj, self.obj_list, self.success_window.window_size,
                track_delta=use_prior and prior['rewardMode'] == 'rotation_delta',
                track_stepwise=use_prior and prior['rewardMode'] == 'stepwise',
                track_arm=self.arm_orientation_representation == 'rotation6d',
                init_quat=self.init_quat)
        yaw = settings.get('yawCurriculum', {})
        if yaw.get('metrics') and not kwargs.get('eval', False):
            self.enable_yaw_metrics()
            if yaw['mode'] != 'off':
                from utils.yaw_curriculum import YawCurriculum
                self.yaw_curriculum = YawCurriculum(self.num_envs, self.obj_list, yaw, self.device,
                                                    seed=cfg.get('seed', 44))
        if use_prior:
            from utils.pose_prior import PosePrior
            if not self.stable_grip_enabled or not self.grasps_in_tcp_frame or self.no_feature:
                raise ValueError('Pose prior needs stable grip and a Piper TCP shape bank with features')
            self.pose_prior = PosePrior(prior, self.features, self.T_grasp_in_obj,
                                        object_names=self.obj_list, shape_bank=settings['asset'].get('shapeBank'))
        if prior['jointApproach']:
            if not self.stable_grip_enabled or not self.grasps_in_tcp_frame:
                raise ValueError('Joint approach requires stable grip and a Piper TCP shape bank')
            if prior['rayApproach']:
                from utils.pose_ray import RayApproach
                self.joint_approach = RayApproach(
                    self.T_grasp_in_obj, *ee_delta_limits(settings), settings=prior, names=self.obj_list,
                    support=getattr(self.pose_prior, 'backoff_support', None),
                    shape_bank=settings['asset'].get('shapeBank'))
            else:
                from utils.pose_prior import JointApproach
                self.joint_approach = JointApproach(self.T_grasp_in_obj, *ee_delta_limits(settings))
        if abs(self.dt - .02) > 1e-8:
            raise ValueError('D1 ONNX policy requires a 0.02 s low-level period')

    def _configure_grasp_tool_frame(self):
        # Install the same convention for the actor and reach search before
        # _init_margin. TCP banks already have +Y along the jaw opening.
        self.Rx_rot = torch.eye(3, device=self.device)
        if getattr(self, 'grasps_in_tcp_frame', False):
            self.Rz_rot = torch.eye(3, device=self.device)
        else:
            self.Rz_rot = torch.tensor(self.robot_spec.grasp_rotation_correction, device=self.device)

    def _setup_obs_and_action_info(self):
        if not self.use_roboinfo:
            raise ValueError('D1/Piper teacher requires --roboinfo')
        super()._setup_obs_and_action_info()
        # Relative to B1's 19 positions, 18 velocities and three commands.
        # Compact D1 keeps 12 leg + 6 arm angles, aperture, all 22 velocities
        # and (vx, wz). A saved run without the flag retains its original layout.
        self.compact_teacher_obs = self.cfg['env'].get('compactTeacherObs', False)
        self.static_feature_size = self.num_features if self.compact_teacher_obs else 0
        extra = 3 if self.compact_teacher_obs else 10
        for key in ('numObservations', 'img_numObservations'):
            self.cfg['env'][key] += extra + (6 if self.arm_orientation_representation == 'rotation6d' else 0)

    def _set_default_joint_angles_dict(self):
        return dict(zip(self.robot_spec.dof_names, self.robot_spec.default_q))

    def _process_rigid_body_props(self, props, i):
        # Gym's MJCF importer ignores the inertial-frame quaternion. Restore
        # full URDF tensors before simulation; keep recomputeInertia=False.
        return restore_urdf_body_properties(props, self.body_names, self._source_body_properties)

    def _load_robot_asset(self, asset_root, asset_file, asset_options):
        validate_mjcf_source(Path(asset_root) / asset_file, ASSET_PATH)
        asset = super()._load_robot_asset(asset_root, asset_file, asset_options)
        if self.conveyor_cfg is not None:
            shapes = self.gym.get_asset_rigid_shape_properties(asset)
            set_conveyor_robot_filters(self.gym.get_asset_rigid_body_names(asset),
                                       self.gym.get_asset_rigid_body_shape_indices(asset), shapes)
            self.gym.set_asset_rigid_shape_properties(asset, shapes)
            self.robot_collision_filter = -1  # retain asset per-shape masks in create_actor
        self.gripper_constraint = configure_gripper_tendon(
            self.gym, asset, self.gripper_control['couplingStiffness'],
            self.gripper_control['couplingDamping'])
        return asset

    def _configure_robot_dof_properties(self, properties):
        spec = self.robot_spec
        properties['driveMode'][:] = gymapi.DOF_MODE_EFFORT
        properties['stiffness'][:] = 0.
        properties['damping'][:] = 0.
        for field in ('effort', 'velocity', 'armature'):
            properties[field][:] = spec.ordered(field, self.dof_names)
        grip_limit = getattr(self, 'gripper_control', {}).get('effortLimit', spec.gripper_effort)
        for name in spec.gripper_joint_names:
            properties['effort'][self.dof_names.index(name)] = grip_limit
        # Sim 5 friction=0.589 means 0.589 Nm of static breakaway effort.
        # Gym friction=0.589 scales the transmitted spatial force and severely
        # brakes the legs. The source static term is recorded in robot_spec;
        # this backend omits it because Gym exposes no equivalent effort field.
        properties['friction'][:] = spec.ordered('gym_friction_coefficient', self.dof_names)
        # Source DelayedPD actuators have zero delay. Apply PD + gravity torque
        # explicitly and clip their SUM. Fingers use one separate aperture drive.

    def _load_low_level_model(self, **kwargs):
        self.num_priv = 0
        self.num_proprio = 57
        self.history_len = 5
        self.num_gripper_joints = 2
        self.robot_joint_order = torch.tensor(
            self.robot_spec.joint_indices(self.dof_names), device=self.device)
        self.locomotion_ids = self.robot_joint_order[:16]
        self.arm_ids = self.robot_joint_order[16:22]
        self.finger_ids = self.robot_joint_order[22:]
        self.d1_default_q = torch.tensor(self.robot_spec.default_q[:16], device=self.device)
        self.d1_kp = torch.tensor(self.robot_spec.stiffness[:16], device=self.device)
        self.d1_kd = torch.tensor(self.robot_spec.damping[:16], device=self.device)
        self.d1_effort = torch.tensor(self.robot_spec.effort[:16], device=self.device)
        self.d1_velocity = torch.tensor(self.robot_spec.velocity[:16], device=self.device)
        self.d1_arm_kp = torch.tensor(self.robot_spec.stiffness[16:22], device=self.device)
        self.d1_arm_kd = torch.tensor(self.robot_spec.damping[16:22], device=self.device)
        self.d1_arm_effort = torch.tensor(self.robot_spec.effort[16:22], device=self.device)
        self.d1_history = D1PiperHistory(self.num_envs, self.device)
        return D1PiperPolicy(self.cfg['env']['low_policy_path'], device=self.device)

    def _init_tensors(self):
        super()._init_tensors()
        if any(i < 0 for i in (self.gripper_idx, self.wrist_idx, self.flange_idx)):
            raise ValueError('D1/Piper fixed TCP/wrist links were not retained by the importer')
        self.gripper_dof_pos[:] = self._dof_pos[:, self.finger_ids]
        self.curr_ee_goal_cart[:] = self.curr_ee_goal_cart.new_tensor(self.robot_spec.initial_ee_position)
        self.curr_ee_goal_orn_rpy[:] = self.curr_ee_goal_orn_rpy.new_tensor(self.robot_spec.initial_ee_rpy)
        if self.arm_orientation_representation == 'rotation6d':
            rpy = self.curr_ee_goal_orn_rpy
            self.curr_ee_goal_orn_quat = quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2])
        self.init_ee_goal_cart = self.curr_ee_goal_cart.clone()
        self.torque_limits[:] = self.torque_limits.new_tensor(self.robot_spec.ordered('effort', self.dof_names))
        self._init_arm_control()
        if self.stable_grip_enabled:
            from utils.grip_clearance import build_collision_hulls
            from utils.stable_grip import StableGrip
            self._grip_fingers = torch.tensor(
                [self.body_names_to_idx[name] for name in ('gripper_link1', 'gripper_link2')],
                device=self.device)
            self._grip_hulls = build_collision_hulls(self.cfg['env']['asset'], self.multi_obj, self.device)
            self._grip = StableGrip(self.num_envs, self.device, self.cfg['env']['stableGrip'], self.dt)
            self.grip_hold_seconds = self._grip.hold_seconds
            self.grip_best_seconds = self._grip.best_seconds
        if self.conveyor_cfg is not None:
            self.physics_failed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self._failed_ids = self.physics_failed.nonzero().flatten()
            # Keep one coherent pre-action frame, including the TCP/body views
            # consumed by the EKF, rewards and arm controller.
            self._physics_frame = tuple(t.view(self.num_envs, -1) for t in (
                self._root_states, self._dof_state, self._rigid_body_state))
            self._before_action = tuple(t.clone() for t in self._physics_frame)

    def _reset_pick_state(self, env_ids):
        super()._reset_pick_state(env_ids)
        if self.stable_grip_enabled:
            self._grip.reset(env_ids)
        if getattr(self, 'pose_prior', None) is not None:
            self.pose_prior.reset(env_ids)
        if getattr(self, 'pose_metrics', None) is not None:
            self.pose_metrics.reset(env_ids)

    def _advance_stable_grip(self):
        """Use the end-of-action contact sample, once after all hard failure checks."""
        from utils.grip_clearance import clearance
        opening_axis = quat_apply(self.ee_orn, self.ee_orn.new_tensor([0., 1., 0.]).expand(self.num_envs, -1))
        forces = self._contact_forces.index_select(1, self._grip_fingers)
        force_y = (forces * opening_axis[:, None, :]).sum(-1)
        height = clearance(self._cube_root_states, self.table_heights, self._grip_hulls)
        success = self._grip.update(force_y, height, self.control_freq_low,
                                    self._terminate_buf.bool(), self.pick_success_recorded)
        if getattr(self, 'pose_metrics', None) is not None:
            if self.pose_metrics.track_arm:
                self.pose_metrics.record_arm(self)
            self.pose_metrics.observe(self._cube_root_states, self.ee_pos, self.ee_orn,
                                      self._grip.pinched, step_seconds=self.control_freq_low * self.dt)
            if getattr(self, 'yaw_metrics', None) is not None:
                self.yaw_metrics.observe(self)
        diagnostics = self.extras.setdefault('diagnostics', {})
        diagnostics['Grip / bilateral fraction'] = self._grip.pinched.float().mean()
        diagnostics['Grip / held clear fraction'] = self._grip.valid.float().mean()
        diagnostics['Grip / mean hold seconds'] = self.grip_hold_seconds.mean()
        # Preserve the generic consecutive-sample counters for diagnostics only.
        count = torch.where(self._grip.valid, self.pick_counter + 1, 0)
        return count, torch.maximum(count, self.best_pick_counter), count > self.best_pick_counter, success

    def _reward_approaching(self):
        if getattr(self, 'joint_approach', None) is None:
            return super()._reward_approaching()
        reward = self.joint_approach.step(self._cube_root_states, self.ee_pos, self.ee_orn,
                                          self._grip.pinched, self.reset_buf, table_heights=self.table_heights)
        return reward, reward

    def _reward_pose_prior(self):
        # check_termination has already updated bilateral contact for this frame.
        reward = self.pose_prior.step(self._cube_root_states, self.ee_pos, self.ee_orn,
                                      self._grip.pinched, self.reset_buf,
                                      self.extras.setdefault('diagnostics', {}))
        if self.pose_metrics is not None:
            self.pose_metrics.record_reward(reward)
        return reward, reward

    def _reward_grip(self):
        # compute_reward scales the first return value in place.
        return self._grip.grip_gain.clone(), self._grip.grip_gain

    def _reward_lifting(self):
        if self.stable_grip_enabled:
            return self._grip.lift_gain.clone(), self._grip.lift_gain
        return super()._reward_lifting()

    def _guard_conveyor_physics(self):
        """Stop a divergent articulation before another controller/solver tick."""
        roots, dofs, bodies = self._physics_frame
        # A solver blow-up can pass 1000 rad/s in one tick, several ticks
        # before NaN. This is far outside even the wheel velocity limits.
        # Apply the threshold only to velocities, never accumulated angles.
        peak = torch.maximum(roots.view(self.num_envs, -1, 13)[..., 7:].abs().amax((1, 2)),
                             self._dof_vel.abs().amax(1))
        valid = ((peak < 1000.) & torch.isfinite(roots.abs().amax(1))
                 & torch.isfinite(dofs.abs().amax(1)) & torch.isfinite(bodies.abs().amax(1))
                 & torch.isfinite(self._contact_forces.abs().amax(dim=(1, 2))))
        self._failed_ids = ids = (self.physics_failed | ~valid).nonzero().flatten()
        if not ids.numel():
            return
        new = ids[~self.physics_failed[ids]]
        if new.numel():
            sample = new[:8]
            # Only synchronize detailed diagnostics for a newly failed row.
            fields = {"roots": roots, "dofs": dofs, "bodies": bodies, "contact": self._contact_forces}
            maxima = {key: tensor[sample].flatten(1).abs().amax(1).tolist()
                      for key, tensor in fields.items()}
            print(f"[PhysX] Level02 env_step={self.global_step_counter} failed={new.numel()} "
                  f"env={sample.tolist()} max_abs_velocity={peak[sample].tolist()} max_abs={maxima}", flush=True)
            self.physics_failed[new] = True
        # Keep the failed rows at their last pre-action state until the
        # trainer resets them. The next belt upload restores PhysX as well.
        for current, previous in zip(self._physics_frame, self._before_action):
            current[ids] = previous[ids]
        self._contact_forces[ids] = 0.
        self._last_dof_vel[ids] = self._dof_vel[ids]

    def _compute_low_level_observations(self):
        q = self._robot_root_states[:, 3:7]
        angular = quat_rotate_inverse(q, self._robot_root_states[:, 10:13])
        gravity = quat_rotate_inverse(q, q.new_tensor([0., 0., -1.]).expand(self.num_envs, -1))
        command = self.commands.clone()
        command[:, 1] = 0.  # Teacher commands are vx/pitch/wz; ONNX expects vx/vy/wz.
        obs = build_d1_policy_observation(
            angular, gravity, command, self._dof_pos[:, self.locomotion_ids],
            self._dof_vel[:, self.locomotion_ids], self.last_low_actions, self.d1_default_q)
        self.low_obs_buf, self.d1_obs_history = self.d1_history.push(obs)

    def _infer_low_level_actions(self):
        return self.low_level_policy(self.low_obs_buf, self.d1_obs_history)

    def _compute_torques(self, actions):
        position, velocity = process_d1_actions(actions, self.d1_default_q)
        q, dq = self._dof_pos[:, self.locomotion_ids], self._dof_vel[:, self.locomotion_ids]
        tau = self.d1_kp * (position - q) + self.d1_kd * (velocity - dq)
        tau = clip_d1_motor_effort(tau, dq, self.d1_effort, self.d1_velocity)
        result = torch.zeros_like(self._dof_pos)
        result[:, self.locomotion_ids] = tau
        target = self._d1_position_targets[:, self.arm_ids]
        tau_arm = (self.d1_arm_kp * (target - self._dof_pos[:, self.arm_ids])
                   - self.d1_arm_kd * self._dof_vel[:, self.arm_ids])
        tau_arm += self._arm_gravity_compensation()
        result[:, self.arm_ids] = torch.maximum(
            torch.minimum(tau_arm, self.d1_arm_effort), -self.d1_arm_effort)
        grip = self.gripper_control
        width_target = self.gripper_dof_pos[:, 0] - self.gripper_dof_pos[:, 1]
        result[:, self.finger_ids] = gripper_motor_effort(
            self._dof_pos[:, self.finger_ids], self._dof_vel[:, self.finger_ids],
            width_target, grip['kp'], grip['kd'], grip['effortLimit'])
        if hasattr(self, '_failed_ids') and self._failed_ids.numel():
            # Gravity compensation also uses the solver's current Jacobian.
            result[self._failed_ids] = 0.
        return result

    def _init_arm_control(self):
        """Cache invariant arm control data after simulator tensors exist."""
        self._arm_position_target = self._dof_pos[:, self.arm_ids].clone()
        self._arm_target_episode = self.episode_counter.clone()
        from utils.d1_piper_ik import PiperIK
        self._piper_ik = PiperIK(
            device=self.device, dtype=self._dof_pos.dtype,
            damping=self.cfg['env'].get('armIkDamping', .02),
            fallback_iterations=self.cfg['env'].get('armIkFallbackIterations', 8))
        self._arm_ik_cache_step = None
        self._arm_ik_solution = self._arm_position_target.clone()
        self._arm_joint_body_ids = torch.tensor(
            [self.body_names_to_idx['link%d' % i] for i in range(1, 7)], device=self.device)
        # The arm bodies are identical across environments: this subclass does
        # not randomize body masses or COMs. Read properties once, never at a
        # simulation step. Joint/link order is taken from the importer by name.
        names = ['link%d' % i for i in range(1, 7)] + [
            'flange_link', 'end_effector', 'gripper_base', 'gripper_link',
            'gripper_link1', 'gripper_link2']
        ids = [self.body_names_to_idx[name] for name in names]
        properties = self.gym.get_actor_rigid_body_properties(self.envs[0], self.robot_handles[0])
        max_mass_error = max_com_error = max_inertia_error = 0.
        for name, prop in zip(self.body_names, properties):
            mass, com, inertia = self._source_body_properties[name]
            max_mass_error = max(max_mass_error, abs(prop.mass - mass))
            for i, axis in enumerate('xyz'):
                max_com_error = max(max_com_error, abs(getattr(prop.com, axis) - com[i]))
                for j, second_axis in enumerate('xyz'):
                    max_inertia_error = max(max_inertia_error,
                        abs(getattr(getattr(prop.inertia, axis), second_axis) - inertia[i, j]))
        self.d1_asset_verification = dict(body_count=len(properties),
            max_mass_error=float(max_mass_error), max_com_error=float(max_com_error),
            max_inertia_error=float(max_inertia_error))
        if max_mass_error > 1e-5 or max_com_error > 1e-6 or max_inertia_error > 1e-6:
            raise ValueError('MJCF rigid-body properties do not match source URDF: %r' % self.d1_asset_verification)
        self._arm_gravity_body_ids = torch.tensor(ids, device=self.device)
        self._arm_body_masses = self._dof_pos.new_tensor([properties[i].mass for i in ids])
        self._arm_body_com = self._dof_pos.new_tensor([
            [properties[i].com.x, properties[i].com.y, properties[i].com.z] for i in ids])
        self._arm_gravity_acceleration = self._dof_pos.new_tensor([
            self.sim_params.gravity.x, self.sim_params.gravity.y, self.sim_params.gravity.z])

    def control_ik(self, dpose):
        # Floating-base Jacobians prepend six base columns. Select by joint name,
        # recomputing the selection after each refresh (index_select is a copy).
        J = self.jacobian_whole[:, self.gripper_idx, :6, :].index_select(-1, self.arm_ids + 6)
        JT = J.transpose(1, 2)
        damping = self.cfg['env'].get('armIkDamping', .02)
        return (JT @ torch.linalg.solve(J @ JT + damping ** 2 * torch.eye(6, device=self.device), dpose)).squeeze(-1)

    def _arm_gravity_compensation(self):
        """Return six arm gravity feed-forward torques, in joint1..joint6 order.

        Use the angular columns of the full articulation Jacobian to obtain
        each revolute joint's world axis and descendant mask. Construct the COM
        linear Jacobian as axis x (body COM - joint pivot); this works regardless
        of whether a PhysX build reports its linear Jacobian at the COM or link
        origin. The body origin of each arm joint's child is its URDF pivot.
        This is -sum(J_com.T @ m*g), with no friction or feedback torque added.
        """
        ids = self._arm_gravity_body_ids
        body_q = self._rigid_body_rot[:, ids]
        com_local = self._arm_body_com.unsqueeze(0).expand(self.num_envs, -1, -1)
        com_world = self._rigid_body_pos[:, ids] + quat_apply(
            body_q.reshape(-1, 4), com_local.reshape(-1, 3)).reshape(self.num_envs, -1, 3)
        pivots = self._rigid_body_pos[:, self._arm_joint_body_ids]
        axes = self.jacobian_whole[:, ids, 3:6, :].index_select(-1, self.arm_ids + 6).transpose(-1, -2)
        lever = com_world[:, :, None, :] - pivots[:, None, :, :]
        linear_jacobian = torch.cross(axes, lever, dim=-1)
        force = -self._arm_body_masses[:, None] * self._arm_gravity_acceleration
        return (linear_jacobian * force[None, :, None, :]).sum(dim=(1, 3))

    def _previous_arm_target(self):
        """New episodes start from reset joints, never the previous episode's command."""
        lower, upper = self.dof_limits_lower[self.arm_ids], self.dof_limits_upper[self.arm_ids]
        q = self._dof_pos[:, self.arm_ids].clamp(min=lower, max=upper)
        fresh = self._arm_target_episode != self.episode_counter
        return torch.where(fresh[:, None], q, self._arm_position_target)

    def arm_step_anchor(self):
        """The supervisor and controller start at the same sent joint target."""
        previous = self._previous_arm_target()
        return previous, *self._piper_ik.step_anchor(previous)

    def get_all_pos_targets(self, ee_goal_cart, ee_goal_orn_quat):
        # Goals live in piper_base_link. Reconstruct their world pose every
        # physics tick; the arm must follow the moving chassis, not a stale
        # world target captured at the beginning of a teacher step.
        self.update_roboinfo()
        root_q = self._robot_root_states[:, 3:7]
        local_quat = getattr(self, 'curr_ee_goal_orn_quat', None)
        if local_quat is None:
            rpy = self.curr_ee_goal_orn_rpy
            local_quat = quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2])
        self.ee_goal_global_cart = quat_apply(root_q, self.curr_ee_goal_cart) + self.arm_base
        self.ee_goal_global_orn_quat = quat_mul(root_q, local_quat)
        lower, upper = self.dof_limits_lower[self.arm_ids], self.dof_limits_upper[self.arm_ids]
        velocity = self.cfg['env'].get('armMaxJointTargetVelocity', 1.0)
        # Full branch selection is needed only once per teacher action. FK/IK
        # coordinates are attached to the base, so chassis motion does not
        # invalidate this joint solution between physics substeps.
        step = getattr(self, 'global_step_counter', None)
        if step is None or self._arm_ik_cache_step != step:
            previous = self._previous_arm_target()
            self._arm_step_start = previous
            if self.arm_step_control == 'legacy':
                self._arm_ik_solution = self._piper_ik.solve(
                    self.curr_ee_goal_cart, local_quat, previous)
                self._arm_step_solution = self._arm_ik_solution
            else:
                # Keep the unprojected IK for branch diagnostics. The full
                # teacher-step budget is spent only once, never per substep.
                budget = velocity * self.dt * self.control_freq_low
                self._arm_step_solution, self._arm_ik_solution = self._piper_ik.step_target(
                    self.curr_ee_goal_cart, local_quat, previous, budget, self.arm_step_control)
            self._arm_ik_cache_step = step
        else:
            previous = self._arm_position_target
        # The branch-aware solver never bypasses actuator limits or jumps the
        # simulated arm to a solution: retain the source's 1 rad/s target slew.
        max_step = velocity * self.sim_params.dt
        target = previous + (self._arm_step_solution - previous).clamp(-max_step, max_step)
        self._arm_position_target.copy_(torch.maximum(torch.minimum(target, upper), lower))
        self._arm_target_episode.copy_(self.episode_counter)
        result = torch.zeros_like(self._dof_pos)
        result[:, self.arm_ids] = self._arm_position_target
        result[:, self.finger_ids] = self.gripper_dof_pos
        self._d1_position_targets = result
        return result

    def set_ee_orientation_goal(self, quaternion, env_ids=None):
        """Set an absolute arm-frame xyzw goal for scripted control/reset.

        In the new interface the quaternion is authoritative; RPY is retained
        only for legacy tooling and is never used to construct 6D observations.
        """
        ids = slice(None) if env_ids is None else env_ids
        self._arm_ik_cache_step = None
        quaternion = F.normalize(quaternion, dim=-1)
        if self.arm_orientation_representation == 'rotation6d':
            self.curr_ee_goal_orn_quat[ids] = quaternion
        self.curr_ee_goal_orn_rpy[ids] = torch.stack(euler_from_quat(quaternion), -1)

    def pre_physics_step(self, action_tensor):
        if getattr(self, 'pose_metrics', None) is not None:
            self.pose_metrics.begin_step(self.ee_orn)
        if hasattr(self, 'wheel_table_collision'):
            # One penalty per high-level action, even for a brief 5 ms impact.
            self.wheel_table_collision.zero_()
        if hasattr(self, '_physics_frame'):
            for previous, current in zip(self._before_action, self._physics_frame):
                previous.copy_(current)
        if self.arm_step_control != 'legacy':
            # Re-anchor once, immediately BEFORE applying this action. Leave
            # the requested goal intact afterward for the height safety check.
            _, position, orientation = self.arm_step_anchor()
            self.curr_ee_goal_cart.copy_(position)
            self.curr_ee_goal_orn_quat.copy_(orientation)
        # Keep the shared translation, aperture, velocity and action-history
        # contract. Replace only Euler-angle accumulation for the new D1 actor.
        position, orientation = super().pre_physics_step(action_tensor)
        if hasattr(self, '_wheel_prediction'):
            # Commands now include clipping, the small-command dead zone and any stop.
            # Capture the initial gap once, before the first physics substep.
            wheels = self._wheel_body_ids
            self._wheel_prediction = conveyor_wheel_prediction(
                self._rigid_body_pos.index_select(1, wheels),
                self._rigid_body_rot.index_select(1, wheels),
                self._wheel_cylinders, self._wall_centers, self._wall_half_extents,
                self._robot_root_states[:, 3:7], self.commands[:, 0])
        self._arm_ik_cache_step = None
        if self.arm_orientation_representation == 'rotation6d':
            self.set_ee_orientation_goal(integrate_rotation_vector(
                self.curr_ee_goal_orn_quat, self.delta_goal_orn))
            orientation = quat_mul(self._robot_root_states[:, 3:7], self.curr_ee_goal_orn_quat)
            self.ee_goal_global_orn_quat = orientation.clone()
        return position, orientation

    def set_gripper(self):
        opening = (self.actions[:, 6:7].clamp(-1., 1.) + 1.) * .5
        self.gripper_dof_pos[:] = opening * opening.new_tensor(self.robot_spec.gripper_open)

    def _reset_actors(self, env_ids):
        if hasattr(self, 'wheel_table_collision'):
            self.wheel_table_collision[env_ids] = False
        if hasattr(self, '_wheel_prediction'):
            self._wheel_prediction[env_ids] = 0.
        if hasattr(self, 'physics_failed'):
            self.physics_failed[env_ids] = False
        super()._reset_actors(env_ids)
        if self.table_level == "Level01":
            # Start together to avoid an impulse from a stationary object on a moving table.
            # After reset only the table is driven. Contact determines the object's motion.
            vy = self.vel_line_forward_y[env_ids]
            self.table_commands[env_ids, :3] = 0.
            self.table_commands[env_ids, 1] = vy
            self.table_commands[env_ids, 5] = 0.
            self._table_root_states[env_ids, 7:13] = 0.
            self._table_root_states[env_ids, 8] = vy
            self._cube_root_states[env_ids, 8] = vy
        # The B1 reset jitters a revolute gripper by 0.5 rad; Piper is prismatic.
        self._dof_pos[env_ids[:, None], self.finger_ids] = self._initial_dof_pos[env_ids[:, None], self.finger_ids]
        self.gripper_dof_pos[env_ids] = self._dof_pos[env_ids[:, None], self.finger_ids]
        self.d1_history.reset(env_ids)

    def enable_yaw_metrics(self, eval_direction=None):
        from utils.yaw_metrics import YawMetrics
        if self.pose_metrics is None or self.table_level != 'Level02':
            raise ValueError("Long-box metrics need Level02 stable grip and a TCP-frame grasp bank")
        if eval_direction is not None and (not self.eval or eval_direction not in ('toward', 'away')):
            raise ValueError("Fixed long-box directions are only supported at evaluation")
        self.eval_box_direction = eval_direction
        self.yaw_metrics = YawMetrics(self.pose_metrics)
        self.yaw_valid = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

    def _start_conveyor(self, env_ids):
        if self.yaw_curriculum is not None:
            # Restore the scene BEFORE deriving belt velocity, entry and wall positions.
            self.yaw_curriculum.apply(self, env_ids)
        elif self.eval_box_direction is not None:
            self.yaw_metrics.set_eval_orientation(env_ids, self._cube_root_states,
                                                   self.vel_line_forward_y_level02, self.eval_box_direction)
        super()._start_conveyor(env_ids)

    def _reset_env_tensors(self, env_ids):
        super()._reset_env_tensors(env_ids)
        if not hasattr(self, '_failed_ids') or not self._failed_ids.numel():
            return
        # Reset integrates the whole scene. A failure on a newly initialized
        # row must never return the preceding episode's frame as a fresh start.
        retry = env_ids[self.physics_failed[env_ids]]
        if retry.numel():
            self._reset_actors(retry)
            super()._reset_env_tensors(retry)
            if self.physics_failed[env_ids].any():
                bad = env_ids[self.physics_failed[env_ids]]
                raise FloatingPointError(f"Level02 PhysX failed again on reset env={bad[:8].tolist()}")

    def _reset_envs(self, env_ids):
        if getattr(self, 'yaw_curriculum', None) is not None:
            # A physics retry must replay the same plan, not consume a second trial.
            self.yaw_curriculum.begin_reset(env_ids)
        super()._reset_envs(env_ids)
        if len(env_ids):
            # After tensor refresh and any reset retry, capture the actual
            # initial pose, not the target command or the first action's result.
            if getattr(self, 'joint_approach', None) is not None:
                self.joint_approach.reset(env_ids, self._cube_root_states, self.ee_pos, self.ee_orn,
                                          table_heights=self.table_heights)
            if getattr(self, 'pose_metrics', None) is not None:
                self.pose_metrics.set_initial_pose(env_ids, self._cube_root_states)
            if getattr(self, 'yaw_metrics', None) is not None:
                # Bad first-frame vertical impulses must not seed a difficult scene.
                self.yaw_valid[env_ids] = self._cube_root_states[env_ids, 9].abs() <= 1.
                roles = self.yaw_curriculum.role if self.yaw_curriculum is not None else None
                self.yaw_metrics.reset(env_ids, self._cube_root_states,
                                       self.vel_line_forward_y_level02, roles)
            self._arm_ik_cache_step = None
            self.curr_ee_goal_cart[env_ids] = self.curr_ee_goal_cart.new_tensor(self.robot_spec.initial_ee_position)
            self.curr_ee_goal_orn_rpy[env_ids] = self.curr_ee_goal_orn_rpy.new_tensor(self.robot_spec.initial_ee_rpy)
            if self.arm_orientation_representation == 'rotation6d':
                rpy = self.curr_ee_goal_orn_rpy[env_ids]
                self.set_ee_orientation_goal(quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2]), env_ids)
            self.init_ee_goal_cart = self.curr_ee_goal_cart.clone()
            self.update_roboinfo()
            if getattr(self, 'margin_enabled', False):
                # The shared reset computed T's state and Phi(s_0) with the B1 EE
                # goal; recompute them from Piper's initial goal.
                self._refresh_margin_reset(env_ids)
            self._compute_observations(env_ids)

    def update_roboinfo(self):
        root = self._robot_root_states
        offset = root.new_tensor(self.robot_spec.arm_base_position).expand(self.num_envs, -1)
        self.arm_base = quat_apply(root[:, 3:7], offset) + root[:, :3]
        if hasattr(self, '_cube_root_states'):
            self.base_obj_dis = (self._cube_root_states[:, :2] - self.arm_base[:, :2]).norm(dim=-1)

    def _current_object_pose_in_arm_frame(self, env_ids=None):
        root = self._robot_root_states if env_ids is None else self._robot_root_states[env_ids]
        obj = self._cube_root_states if env_ids is None else self._cube_root_states[env_ids]
        anchor = quat_apply(root[:, 3:7], root.new_tensor(self.robot_spec.arm_base_position).expand(len(root), -1)) + root[:, :3]
        return object_pose_in_arm_frame(obj[:, :3], obj[:, 3:7], anchor, root[:, 3:7])

    def _compute_robot_obs(self, env_ids=None):
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        root, obj = self._robot_root_states[ids], self._cube_root_states[ids]
        q = root[:, 3:7]
        anchor = quat_apply(q, q.new_tensor(self.robot_spec.arm_base_position).expand(len(ids), -1)) + root[:, :3]
        tracker = getattr(self, 'perception', None)
        if tracker is None:
            object_pose = pose_to_rpy_observation(object_pose_in_arm_frame(obj[:, :3], obj[:, 3:7], anchor, q))
            world_pose = obj[:, :7]
        else:
            # env.perception: the measured pose or, during a dropout, the EKF estimate
            # (frame A). Mapping it back through the current base pose makes the
            # candidates (get_grasp_world) follow the estimate too.
            estimate = tracker.estimate[ids]
            object_pose = pose_to_rpy_observation(estimate)
            world_pose = torch.cat((anchor + quat_apply(q, estimate[:, :3]), quat_mul(q, estimate[:, 3:7])), -1)
        ee_quat = quat_mul(quat_conjugate(q), self.ee_orn[ids])
        if self.arm_orientation_representation == 'rotation6d':
            ee_orientation = rotation_6d(ee_quat)
            goal_orientation = rotation_6d(self.curr_ee_goal_orn_quat[ids])
        else:
            ee_orientation = torch.stack(euler_from_quat(ee_quat), -1)
            goal_orientation = self.curr_ee_goal_orn_rpy[ids]
        ee = torch.cat((quat_rotate_inverse(q, self.ee_pos[ids] - anchor), ee_orientation), -1)
        physical_q = self._dof_pos[ids][:, self.robot_joint_order]
        # The former dummy DOF is a derived measurement, never a separate motor
        # or the commanded opening. Contact-blocked jaws remain observable.
        width = physical_q[:, 22:23] - physical_q[:, 23:24]
        commands = self.commands[ids]
        if self.compact_teacher_obs:
            # Policy order per leg is hip, thigh, calf, wheel. The velocity
            # block below deliberately retains the four wheel speeds.
            leg_q = physical_q[:, :16].unflatten(1, (4, 4))[:, :, :3].flatten(1)
            observed_q = torch.cat((leg_q, physical_q[:, 16:22], width), -1)
            commands = commands[:, ::2]
        else:
            observed_q = torch.cat((physical_q[:, :22], width, physical_q[:, 22:]), -1)
        blocks = [object_pose, ee, observed_q,
                  self._dof_vel[ids][:, self.robot_joint_order[:22]] * .05,
                  commands, self.curr_ee_goal_cart[ids], goal_orientation]
        if self.num_velocity_obs:
            velocity = quat_rotate_inverse(self.base_yaw_quat[ids], root[:, 7:10])
            relative = quat_rotate_inverse(self.base_yaw_quat[ids], obj[:, 7:10]) - velocity
            blocks.extend((velocity, relative[:, :2]))
        blocks.append(pose_to_rpy_observation(world_pose))  # Used only to transform grasp candidates.
        return torch.cat(blocks, -1)

    def esra_frame_layout(self):
        """Offsets within one history frame, excluding any shared object prefix."""
        if self.arm_orientation_representation != 'rotation6d':
            raise ValueError('ESRA-v2 needs armOrientationRepresentation: rotation6d')
        if self.no_feature or not self.num_future_pose_obs:
            raise ValueError('ESRA-v2 needs object features and the relative EKF forecasts')
        env = self.cfg['env']
        start = self.num_features - self.static_feature_size
        frame = env['numObservations'] - self.static_feature_size
        actions = env['numActions']
        # Object (6), TCP (9), legs, arm, gripper, joint velocities (22),
        # base commands and TCP goal (9). Derive query offsets in that order.
        legs, fingers, commands = (12, 1, 2) if self.compact_teacher_obs else (16, 3, 3)
        arm_start = start + 6 + 9 + legs
        gripper_start = arm_start + 6
        command_start = gripper_start + fingers + 22
        robot_end = command_start + commands + 9
        extras = (getattr(self, 'num_esra_obs', 0) + self.num_margin_obs + self.num_critic_state_obs
                  + self.num_critic_time_obs + self.num_future_pose_obs + self.num_tsil_obs
                  + getattr(self, 'num_perception_obs', 0) + getattr(self, 'num_truth_obs', 0))
        if robot_end + self.num_velocity_obs + extras + 180 + actions != frame:
            raise ValueError('ESRA-v2 frame layout does not match the D1 observation width')
        horizons = [float(value) for value in self.pose_prediction_horizons]
        future = frame - actions - 180 - self.num_tsil_obs - self.num_future_pose_obs
        return validate_esra_layout(dict(
            frame_width=frame, object_pose=start, ee_position=start + 6, ee_rotation=start + 9,
            arm_joints=arm_start, gripper=[gripper_start, fingers], commands=[command_start, commands],
            future_poses=future, future_valid=future + 6 * len(horizons), horizons=horizons,
            grasp_positions=frame - actions - 180, grasp_rotations=frame - actions - 90,
            num_candidates=30, last_action=[frame - actions, actions]))

    def _grasp_observation_rpy(self, quaternion):
        # Object/forecast/candidate features keep the shared attention layout;
        # the measured and commanded TCP use the separate continuous 6D path.
        shape = quaternion.shape[:-1]
        return torch.stack(euler_from_quat(quaternion.reshape(-1, 4)), -1).reshape(*shape, 3)

    def _init_table_chassis_collision(self):
        self.chassis_idx = self.body_names_to_idx['base_link']
        self.table_chassis_collision = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # The end panels and central connectors are separate fixed bodies with
        # their own physical colliders. Checking only F/R_base_link misses a
        # front-panel impact while the base boxes are still clear of the table.
        chassis_links = ('F_base_link', 'R_base_link', 'F_face_link', 'R_face_link',
                         'F_locking_link', 'R_locking_link')
        self._d1_chassis_boxes = []
        for name, half, offset, rotation in read_chassis_boxes(ASSET_PATH, chassis_links):
            idx = self.body_names_to_idx[name]
            self._d1_chassis_boxes.append((
                idx, self._table_root_states.new_tensor(offset),
                self._table_root_states.new_tensor(rotation),
                self._table_root_states.new_tensor(half)))
        bodies, offsets, rotations, halves = zip(*self._d1_chassis_boxes)
        self._d1_chassis_body_ids = torch.tensor(bodies, dtype=torch.long, device=self.device)
        self._d1_chassis_offsets = torch.stack(offsets)
        self._d1_chassis_rotations = torch.stack(rotations)
        self._d1_chassis_half_extents = torch.stack(halves)
        self._table_half_extents = self._table_root_states.new_tensor([self.table_dims.x / 2, self.table_dims.y / 2, self.table_dims.z / 2])
        self._table_chassis_rest_offset = 0.
        if not hasattr(self, '_wall_centers'):
            return
        prediction = self.reward_scales.get('wheel_prediction', 0.)
        if self.reward_scales.get('wheel_table', 0.) or prediction:
            if prediction:
                self._wheel_prediction = self._table_root_states.new_zeros(self.num_envs)
            names = self.robot_spec.foot_links
            self._wheel_body_ids = torch.tensor([self.body_names_to_idx[name] for name in names],
                                                device=self.device, dtype=torch.long)
            self._wheel_cylinders = self._table_root_states.new_tensor(read_wheel_cylinders(ASSET_PATH, names))
            # Actor order is robot, moving belt, object, then the two fixed sides.
            wall_ids = [self.gym.find_actor_rigid_body_index(self.envs[0], 3 + j, 'box', gymapi.DOMAIN_ENV)
                        for j in range(len(self._wall_boxes))]
            if min(wall_ids) < 0 or len(set(wall_ids)) != len(wall_ids):
                raise ValueError('Missing distinct Level02 side-table bodies')
            self._wall_body_ids = torch.tensor(wall_ids, device=self.device, dtype=torch.long)
            self.wheel_table_collision = torch.zeros_like(self.table_chassis_collision)

    def _update_table_chassis_collision(self):
        # All boxes still run at every physics tick. Batch their transforms and
        # SAT checks to avoid eight separate CUDA launch chains at 200 Hz.
        ids = self._d1_chassis_body_ids
        count = ids.numel()
        body_rotation = self._rigid_body_rot.index_select(1, ids).reshape(-1, 4)
        offsets = self._d1_chassis_offsets.unsqueeze(0).expand(self.num_envs, -1, -1).reshape(-1, 3)
        rotations = self._d1_chassis_rotations.unsqueeze(0).expand(self.num_envs, -1, -1).reshape(-1, 4)
        centers = self._rigid_body_pos.index_select(1, ids).reshape(-1, 3) + quat_apply(body_rotation, offsets)
        orientations = quat_mul(body_rotation, rotations)
        forces = self._contact_forces.index_select(1, ids)
        if hasattr(self, "_wall_centers"):
            if hasattr(self, 'wheel_table_collision'):
                wheels = self._wheel_body_ids
                self.wheel_table_collision |= conveyor_wheel_contact(
                    self._rigid_body_pos.index_select(1, wheels),
                    self._rigid_body_rot.index_select(1, wheels),
                    self._wheel_cylinders, self._wall_centers, self._wall_half_extents,
                    self._contact_forces.index_select(1, wheels),
                    self._contact_forces.index_select(1, self._wall_body_ids))
            self.table_chassis_collision |= conveyor_chassis_contact(
                centers.view(self.num_envs, count, 3), orientations.view(self.num_envs, count, 4),
                self._d1_chassis_half_extents, self._wall_centers, self._wall_half_extents,
                forces, self._table_chassis_rest_offset)
            return
        half_extents = self._d1_chassis_half_extents[None, :, None, :].expand(
            self.num_envs, -1, -1, -1).reshape(-1, 1, 3)
        table_centers = self._table_root_states[:, None, :3].expand(-1, count, -1).reshape(-1, 3)
        table_rotations = self._table_root_states[:, None, 3:7].expand(-1, count, -1).reshape(-1, 4)
        contacts = table_chassis_contact(
            centers, orientations, half_extents, table_centers, table_rotations,
            self._table_half_extents, forces.reshape(-1, 3), self._table_chassis_rest_offset)
        self.table_chassis_collision |= contacts.reshape(self.num_envs, count).any(dim=1)

    def _reward_wheel_table(self):
        # compute_reward applies the negative scale once. Wheel contact alone
        # does not trigger the separate chassis-collision termination.
        hit = self.wheel_table_collision.float()
        self.extras.setdefault("diagnostics", {})["Wheel table / contact step fraction"] = hit.mean()
        return hit, self.wheel_table_collision

    def _reward_wheel_prediction(self):
        # compute_reward multiplies the returned tensor in place. Keep raw cost intact.
        active = self._wheel_prediction > 0.
        diagnostics = self.extras.setdefault("diagnostics", {})
        diagnostics["Wheel table / prediction step fraction"] = active.float().mean()
        if not self.reward_scales.get("wheel_table", 0.):
            diagnostics["Wheel table / contact step fraction"] = self.wheel_table_collision.float().mean()
        return self._wheel_prediction.clone(), active

    def _reward_ee_orn(self):
        forward = quat_apply(self.ee_orn, self.ee_orn.new_tensor([0., 0., 1.]).expand(self.num_envs, -1))
        direction = self._cube_root_states[:, :3] - self.ee_pos
        reward = F.cosine_similarity(forward, direction, dim=-1)
        return reward, reward

    def grasp_feedback_state(self):
        """World-frame xyzw rotations and measured J5 lower/upper proximity, in that order."""
        j5 = self.arm_ids[4:5]
        q = self._dof_pos.index_select(1, j5)
        margins = torch.cat((q - self.dof_limits_lower[j5], self.dof_limits_upper[j5] - q), dim=1)
        proximity = (1. - margins / self.arm_limit_start_rad).clamp(0., 1.)
        return self._robot_root_states[:, 3:7], self.ee_orn, proximity

    def _reward_arm_limit(self):
        """Penalize measured J1-J6 proximity on every teacher step, including lift and hold."""
        q = self._dof_pos[:, self.arm_ids]
        gap = torch.minimum(q - self.dof_limits_lower[self.arm_ids],
                            self.dof_limits_upper[self.arm_ids] - q)
        # compute_reward applies the negative weight once. Sum so simultaneous
        # near-limit joints add up, and saturate at the physical stop.
        depth = (1. - gap / self.arm_limit_start_rad).clamp_(0., 1.)
        return depth.square().sum(-1), (gap < self.arm_limit_start_rad).any(-1).float()

    def _reward_acc_penalty(self):
        penalty = (self._dof_vel[:, self.arm_ids] - self._last_dof_vel[:, self.arm_ids]).norm(dim=-1) / self.dt
        reward = 1. - torch.exp(-penalty)
        return reward, reward
