"""D1 wheeled quadruped + Piper-L teacher task using the exported DreamWaQ actor.

The high-level task/rewards are shared with B1Z1PickMulti. Robot state, the
locomotion actor contract, and arm/gripper control are explicitly name-mapped.
"""
import torch
import torch.nn.functional as F
from pathlib import Path
from isaacgym import gymapi
from isaacgym.torch_utils import (quat_apply, quat_rotate_inverse, quat_mul,
                                 quat_conjugate, euler_from_quat, quat_from_euler_xyz,
                                 quat_to_euler_zyx)

from .b1z1_pickmulti import B1Z1PickMulti
from modules.esra import validate_esra_layout
from utils.object_pose import object_pose_in_arm_frame, pose_to_rpy_observation
from utils.table_collision import read_chassis_boxes, table_chassis_contact
from utils.d1_piper_robot import ASSET_PATH, load_d1_piper_spec, resolve_arm_target_frame
from utils.d1_piper_asset import (read_urdf_body_properties, restore_urdf_body_properties,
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
        self._reference_chassis_randomization = []
        self._reference_gripper_kp_scales = []
        cfg = kwargs['cfg']
        settings = cfg['env']
        resolve_arm_target_frame(settings)
        self.arm_orientation_representation = settings.get('armOrientationRepresentation', 'rpy')
        if self.arm_orientation_representation not in ('rpy', 'rotation6d'):
            raise ValueError('armOrientationRepresentation must be rpy or rotation6d')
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
        if abs(self.dt - .02) > 1e-8:
            raise ValueError('D1 ONNX policy requires a 0.02 s low-level period')
        # Candidates use Contact-GraspNet +Z approach; Piper TCP uses +Z too.
        # The inherited Rx/Rz correction is specific to the Z1 tool frame.
        self.Rx_rot = torch.eye(3, device=self.device)
        self.Rz_rot = torch.tensor(self.robot_spec.grasp_rotation_correction, device=self.device)

    def _setup_obs_and_action_info(self):
        if not self.use_roboinfo:
            raise ValueError('D1/Piper teacher requires --roboinfo')
        super()._setup_obs_and_action_info()
        # Reference B1 observes every physical joint position. D1 has five
        # additional positions and four additional nongripper velocities.
        # Keep the derived aperture only in the existing D1/ESRA interface.
        joint_extra = 9 if self.cfg['env'].get('referenceBaseline', False) else 10
        for key in ('numObservations', 'img_numObservations'):
            self.cfg['env'][key] += joint_extra + (6 if self.arm_orientation_representation == 'rotation6d' else 0)

    def _set_default_joint_angles_dict(self):
        return dict(zip(self.robot_spec.dof_names, self.robot_spec.default_q))

    def _process_rigid_body_props(self, props, i):
        # Gym's MJCF importer ignores the inertial-frame quaternion. Restore
        # full URDF tensors before simulation; keep recomputeInertia=False.
        props = restore_urdf_body_properties(props, self.body_names, self._source_body_properties)
        if self.reference_baseline:
            from utils.reference_baseline import randomize_chassis_properties
            self._reference_chassis_randomization.append(randomize_chassis_properties(
                props, self.body_names, self._source_body_properties, self.robot_spec.chassis_body_links))
        return props

    def _load_robot_asset(self, asset_root, asset_file, asset_options):
        validate_mjcf_source(Path(asset_root) / asset_file, ASSET_PATH)
        asset = super()._load_robot_asset(asset_root, asset_file, asset_options)
        self.gripper_constraint = configure_gripper_tendon(
            self.gym, asset, self.gripper_control['couplingStiffness'],
            self.gripper_control['couplingDamping'])
        return asset

    def _configure_robot_dof_properties(self, properties):
        spec = self.robot_spec
        if self.reference_baseline:
            # The parent already drew U[2,5] for the reference revolute gripper.
            # Preserve its relative gain variation around 3.5, in Piper's N/m.
            self._reference_gripper_kp_scales.append(float(properties['stiffness'][-1]) / 3.5)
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
        if self.cfg['env'].get('referenceBaseline', False):
            # The reference's first reset observes zero goal buffers before
            # restoring its robot-specific initial pose in _reset_envs.
            self.curr_ee_goal_cart.zero_()
            self.curr_ee_goal_orn_rpy.zero_()
        self._init_arm_control()
        self._gripper_kp = self.gripper_control['kp']
        if self.reference_baseline:
            self._gripper_kp = self._dof_pos.new_tensor(self._reference_gripper_kp_scales) * self._gripper_kp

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
            width_target, self._gripper_kp, grip['kd'], grip['effortLimit'])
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
        # The arm bodies are identical across environments: only the chassis
        # receives reference mass/COM randomization. Read once, never at a
        # simulation step. Joint/link order is taken from the importer by name.
        names = ['link%d' % i for i in range(1, 7)] + [
            'flange_link', 'end_effector', 'gripper_base', 'gripper_link',
            'gripper_link1', 'gripper_link2']
        ids = [self.body_names_to_idx[name] for name in names]
        properties = self.gym.get_actor_rigid_body_properties(self.envs[0], self.robot_handles[0])
        max_mass_error = max_com_error = max_inertia_error = 0.
        for name, prop in zip(self.body_names, properties):
            mass, com, inertia = self._source_body_properties[name]
            if self.reference_baseline and name in self.robot_spec.chassis_body_links:
                randomization = self._reference_chassis_randomization[0]
                mass *= randomization['mass_scale']
                com = com + randomization['com_offset']
                inertia = inertia * randomization['mass_scale']
            max_mass_error = max(max_mass_error, abs(prop.mass - mass))
            for i, axis in enumerate('xyz'):
                max_com_error = max(max_com_error, abs(getattr(prop.com, axis) - com[i]))
                for j, second_axis in enumerate('xyz'):
                    max_inertia_error = max(max_inertia_error,
                        abs(getattr(getattr(prop.inertia, axis), second_axis) - inertia[i, j]))
        self.d1_asset_verification = dict(body_count=len(properties),
            max_mass_error=float(max_mass_error), max_com_error=float(max_com_error),
            max_inertia_error=float(max_inertia_error))
        if self.reference_baseline:
            self.d1_asset_verification['chassis_randomization'] = dict(
                payload_range=[0., 15.], com_offset_range=[-.1, .1],
                bodies=list(self.robot_spec.chassis_body_links),
                actual_payload_range=[min(r['payload'] for r in self._reference_chassis_randomization),
                                      max(r['payload'] for r in self._reference_chassis_randomization)])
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

    def get_all_pos_targets(self, ee_goal_cart, ee_goal_orn_quat):
        self.update_roboinfo()
        root_q = self._robot_root_states[:, 3:7]
        world_target = resolve_arm_target_frame(self.cfg['env']) == 'world'
        if world_target:
            # Retain the previous fixed-world behavior for saved runs that
            # selected it. A moving chassis changes the local IK target.
            local_position = quat_rotate_inverse(root_q, ee_goal_cart - self.arm_base)
            local_quat = quat_mul(quat_conjugate(root_q), ee_goal_orn_quat)
            self.ee_goal_global_cart = ee_goal_cart.clone()
            self.ee_goal_global_orn_quat = ee_goal_orn_quat.clone()
        else:
            # Original Piper control: one body-frame goal and IK solution per
            # teacher action. Its world pose follows the moving chassis.
            local_position = self.curr_ee_goal_cart
            local_quat = getattr(self, 'curr_ee_goal_orn_quat', None)
            if local_quat is None:
                rpy = self.curr_ee_goal_orn_rpy
                local_quat = quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2])
            self.ee_goal_global_cart = quat_apply(root_q, local_position) + self.arm_base
            self.ee_goal_global_orn_quat = quat_mul(root_q, local_quat)
        q = self._dof_pos[:, self.arm_ids]
        lower, upper = self.dof_limits_lower[self.arm_ids], self.dof_limits_upper[self.arm_ids]
        fresh = self._arm_target_episode != self.episode_counter
        previous = torch.where(fresh[:, None], torch.maximum(torch.minimum(q, upper), lower),
                               self._arm_position_target)
        # Only body-attached goals permit a per-teacher-step IK cache. The
        # fixed world goal has a different local pose each tick.
        step = getattr(self, 'global_step_counter', None)
        if world_target or step is None or self._arm_ik_cache_step != step:
            self._arm_ik_solution = self._piper_ik.solve(
                local_position, local_quat, previous)
            self._arm_ik_cache_step = step
        # The branch-aware solver never bypasses actuator limits or jumps the
        # simulated arm to a solution: retain Piper's 1 rad/s target slew.
        max_step = self.cfg['env'].get('armMaxJointTargetVelocity', 1.0) * self.sim_params.dt
        target = previous + (self._arm_ik_solution - previous).clamp(-max_step, max_step)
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
        # Keep the shared translation, aperture, velocity and action-history
        # contract. Replace only Euler-angle accumulation for the new D1 actor.
        position, orientation = super().pre_physics_step(action_tensor)
        self._arm_ik_cache_step = None
        if self.arm_orientation_representation == 'rotation6d':
            self.set_ee_orientation_goal(integrate_rotation_vector(
                self.curr_ee_goal_orn_quat, self.delta_goal_orn))
            orientation = quat_mul(self._robot_root_states[:, 3:7], self.curr_ee_goal_orn_quat)
            self.ee_goal_global_orn_quat = orientation.clone()
        return position, orientation

    def set_gripper(self):
        if getattr(self, 'cfg', {}).get('env', {}).get('referenceBaseline', False):
            # The reference teacher chooses open/closed by sign, including zero
            # as open. Keep Piper's physical finger coordinates and coupling.
            opening = (self.actions[:, 6:7] >= 0).to(self.actions.dtype)
        else:
            opening = (self.actions[:, 6:7].clamp(-1., 1.) + 1.) * .5
        self.gripper_dof_pos[:] = opening * opening.new_tensor(self.robot_spec.gripper_open)

    def _reset_actors(self, env_ids):
        super()._reset_actors(env_ids)
        if not self.reference_baseline:
            self._dof_pos[env_ids[:, None], self.finger_ids] = self._initial_dof_pos[env_ids[:, None], self.finger_ids]
        self.gripper_dof_pos[env_ids] = self._dof_pos[env_ids[:, None], self.finger_ids]
        self.d1_history.reset(env_ids)

    def _randomize_coupled_gripper_reset(self, env_ids):
        # Called at the source reset's random-draw position, before table motion.
        from utils.reference_baseline import reference_gripper_opening
        opening = reference_gripper_opening(len(env_ids), self.device)
        self._dof_pos[env_ids[:, None], self.finger_ids] = opening * opening.new_tensor(self.robot_spec.gripper_open)

    def _reset_envs(self, env_ids):
        super()._reset_envs(env_ids)
        if len(env_ids):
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
            if not getattr(self, 'cfg', {}).get('env', {}).get('referenceBaseline', False):
                self._compute_observations(env_ids)
            # Reference reset observes first, then restores the next EE goal.
            # Retain that ordering while restoring Piper's own initial pose.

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
        if getattr(self, 'cfg', {}).get('env', {}).get('referenceBaseline', False):
            # Original DQ-Net observes XY in the yaw-only arm-origin frame,
            # absolute object height, and object RPY relative to robot yaw.
            # The arm mount offset is the sole robot-specific frame change.
            yaw_q = self.base_yaw_quat[ids]
            object_position = quat_rotate_inverse(yaw_q, obj[:, :3] - anchor)
            object_position[:, 2] = obj[:, 2]
            object_quaternion = quat_mul(quat_conjugate(yaw_q), obj[:, 3:7])
            object_pose = torch.cat((object_position,
                torch.stack(euler_from_quat(object_quaternion), -1)), -1)
        else:
            object_pose = pose_to_rpy_observation(object_pose_in_arm_frame(obj[:, :3], obj[:, 3:7], anchor, q))
        ee_quat = quat_mul(quat_conjugate(q), self.ee_orn[ids])
        if self.arm_orientation_representation == 'rotation6d':
            ee_orientation = rotation_6d(ee_quat)
            goal_orientation = rotation_6d(self.curr_ee_goal_orn_quat[ids])
        else:
            ee_orientation = torch.stack(euler_from_quat(ee_quat), -1)
            goal_orientation = self.curr_ee_goal_orn_rpy[ids]
        ee = torch.cat((quat_rotate_inverse(q, self.ee_pos[ids] - anchor), ee_orientation), -1)
        physical_q = self._dof_pos[ids][:, self.robot_joint_order]
        if getattr(self, 'cfg', {}).get('env', {}).get('referenceBaseline', False):
            observed_q = physical_q
        else:
            # The ordinary D1 interface also measures aperture. Reference B1
            # has only physical joint positions, so does not duplicate it.
            width = physical_q[:, 22:23] - physical_q[:, 23:24]
            observed_q = torch.cat((physical_q[:, :22], width, physical_q[:, 22:]), -1)
        blocks = [object_pose, ee, observed_q,
                  self._dof_vel[ids][:, self.robot_joint_order[:22]] * .05,
                  self.commands[ids], self.curr_ee_goal_cart[ids], goal_orientation]
        if self.num_velocity_obs:
            velocity = quat_rotate_inverse(self.base_yaw_quat[ids], root[:, 7:10])
            relative = quat_rotate_inverse(self.base_yaw_quat[ids], obj[:, 7:10]) - velocity
            blocks.extend((velocity, relative[:, :2]))
        blocks.append(pose_to_rpy_observation(obj[:, :7]))  # Used only to transform grasp candidates.
        return torch.cat(blocks, -1)

    # Width of _compute_robot_obs without the velocities and the world pose:
    # object pose 6, EE 3 + 6D, observed joints 25, joint velocities 22,
    # commands 3, EE goal 3 + 6D (rotation6d).
    ROBOT_OBS_WIDTH = 74

    def esra_frame_layout(self):
        """Frame offsets of the ESRA-v2 actor inputs (modules/esra.py: validate_esra_layout).

        A raw frame is [object features, _compute_robot_obs without the world
        pose, critic-only/margin blocks, EKF forecasts + validity, TSIL, the 30
        candidates' positions then RPY, last action]. Robot-block offsets follow
        _compute_robot_obs: observed joints are 16 legs, 6 arm joints, the
        measured width and the 2 finger joints.
        """
        if self.arm_orientation_representation != 'rotation6d':
            raise ValueError('ESRA-v2 needs armOrientationRepresentation: rotation6d')
        if self.no_feature or not self.num_future_pose_obs:
            raise ValueError('ESRA-v2 needs object features and the relative EKF forecasts')
        env = self.cfg['env']
        start, actions, frame = self.num_features, env['numActions'], env['numObservations']
        extras = (getattr(self, 'num_esra_obs', 0) + self.num_margin_obs + self.num_critic_state_obs
                  + self.num_critic_time_obs + self.num_future_pose_obs + self.num_tsil_obs)
        if start + self.ROBOT_OBS_WIDTH + self.num_velocity_obs + extras + 180 + actions != frame:
            raise ValueError('ESRA-v2 frame layout does not match the D1 observation width')
        horizons = [float(value) for value in self.pose_prediction_horizons]
        future = frame - actions - 180 - self.num_tsil_obs - self.num_future_pose_obs
        return validate_esra_layout(dict(
            frame_width=frame, object_pose=start, ee_position=start + 6, ee_rotation=start + 9,
            arm_joints=start + 31, gripper=[start + 37, 3], commands=[start + 62, 3],
            future_poses=future, future_valid=future + 6 * len(horizons), horizons=horizons,
            grasp_positions=frame - actions - 180, grasp_rotations=frame - actions - 90,
            num_candidates=30, last_action=[frame - actions, actions]))

    def _grasp_observation_rpy(self, quaternion):
        if getattr(self, 'cfg', {}).get('env', {}).get('referenceBaseline', False):
            # Preserve the reference GFM's candidate [yaw, pitch, roll] order,
            # including its normalization and singularity convention.
            return quat_to_euler_zyx(quaternion)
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
        half_extents = self._d1_chassis_half_extents[None, :, None, :].expand(
            self.num_envs, -1, -1, -1).reshape(-1, 1, 3)
        table_centers = self._table_root_states[:, None, :3].expand(-1, count, -1).reshape(-1, 3)
        table_rotations = self._table_root_states[:, None, 3:7].expand(-1, count, -1).reshape(-1, 4)
        forces = self._contact_forces.index_select(1, ids).reshape(-1, 3)
        contacts = table_chassis_contact(
            centers, orientations, half_extents, table_centers, table_rotations,
            self._table_half_extents, forces, self._table_chassis_rest_offset)
        self.table_chassis_collision |= contacts.reshape(self.num_envs, count).any(dim=1)

    def _reward_ee_orn(self):
        forward = quat_apply(self.ee_orn, self.ee_orn.new_tensor([0., 0., 1.]).expand(self.num_envs, -1))
        direction = self._cube_root_states[:, :3] - self.ee_pos
        reward = F.cosine_similarity(forward, direction, dim=-1)
        return reward, reward

    def _reward_acc_penalty(self):
        penalty = (self._dof_vel[:, self.arm_ids] - self._last_dof_vel[:, self.arm_ids]).norm(dim=-1) / self.dt
        reward = 1. - torch.exp(-penalty)
        return reward, reward
