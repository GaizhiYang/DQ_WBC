"""Behavior retained from the reference DQ-Net teacher for controlled comparisons.

These deliberately preserve its original motion clock and lift/hold semantics,
including the training reward starting at hold step 15 and evaluation ending on
the first lift. They are opt-in via ``env.referenceBaseline``.
"""

import numpy as np
import torch
from utils.pick_success import advance_pick_hold, lifted_grasp_mask


def randomize_chassis_properties(props, body_names, source, chassis_names):
    """Map the reference trunk randomization onto D1's two fixed chassis links.

    Add the same *total* payload, distributed by nominal chassis mass, and move
    both COMs by the same sampled displacement. PhysX's reference
    recomputeInertia=True scales inertia by new_mass / old_mass; apply that
    explicitly so MJCF's incorrect imported arm inertias stay restored.
    """
    payload = np.random.uniform(0., 15.)
    displacement = np.random.uniform([-.1, -.1, -.1], [.1, .1, .1], size=(3,))
    mass = sum(source[name][0] for name in chassis_names)
    scale = (mass + payload) / mass
    for name in chassis_names:
        prop = props[body_names.index(name)]
        prop.mass *= scale
        for axis, delta in zip('xyz', displacement):
            setattr(prop.com, axis, getattr(prop.com, axis) + delta)
            row = getattr(prop.inertia, axis)
            for column in 'xyz':
                setattr(row, column, getattr(row, column) * scale)
    return dict(payload=float(payload), mass_scale=float(scale), com_offset=displacement.tolist())


def reference_gripper_opening(count, device):
    """Map Z1's near-open reset to a mechanically valid Piper aperture.

    The source resets to -1.57 + U[-.5,.5] radians with limits [-pi/2, 0].
    Preserve one draw per environment and the normalized opening distribution;
    clamp the source's beyond-open values at Piper's physical stop.
    """
    source_position = -1.57 + torch.rand((count, 1), device=device) - .5
    return (-source_position / (np.pi / 2)).clamp(0., 1.)


def table_command_level03(env):
    """Reference piecewise-constant local XY/yaw command, called per physics step."""
    env.num_steps_to_change_mode[...] += 1
    changed = (env.num_steps_to_change_mode %
               (env.rand_change_step * 6 * env.increase_to_change_step) == 0)
    env.increase_to_change_step[changed] += 1
    env.mask_step_change = changed
    count = changed.sum().item()
    env.rand_change_step[changed] = torch.randint(40, 60, (count,), device=env.device)
    env.vel_line_forward_y_level03[changed] = torch.rand(count, device=env.device) * -.424 + .212
    env.vel_line_forward_x[changed] = torch.rand(count, device=env.device) * -.424 + .212
    env.vel_angular_yaw[changed] = torch.rand(count, device=env.device) * -.6 + .3
    # The unused Z draw is retained to match the reference RNG consumption.
    env.vel_line_z[changed] = torch.rand(count, device=env.device) * -.0008 / 7 * 8 + .0004 / 7 * 8
    env.table_commands[:, 0] = env.vel_line_forward_x
    env.table_commands[:, 1] = env.vel_line_forward_y_level03
    env.table_commands[:, 5] = env.vel_angular_yaw
    env.table_commands[:, 2] = 0


def check_pick_termination(env):
    """Reference lift/drop predicates; base failures have already been checked."""
    height = env._cube_root_states[:, 2]
    distance = torch.norm(env._cube_root_states[:, :3] - env.ee_pos, dim=-1)
    lifted_now = ((height - env.table_heights > .03 / 2 + env.lifted_success_threshold)
                  & (distance < .2))
    dropped = ~lifted_now & env.lifted_object
    env.reset_buf[:] |= dropped
    env.lifted_now[:] = lifted_now
    env.lifted_object[:] = ((height - env.table_heights - env.init_height > env.lifted_success_threshold)
                            & (distance < .2))
    falls = height + .015 < env.table_heights
    env.reset_buf[:] |= falls
    env._metric_pick_failure[:] = env._terminate_buf.bool() | falls | dropped


def pick_up_reward(env):
    """Reference reward and its internal counters, independent of reported success."""
    if env.global_step_counter < 1 or env.eval:
        first_lift = env.lifted_object
        env.success_counter[first_lift] += 1
        env.success_onetime_counter[first_lift & env.surpass_dist_flag] += 1
        reward = env.lifted_object.float()
        env.reset_buf = torch.where(env.lifted_object, torch.ones_like(env.reset_buf), env.reset_buf)
    else:
        first_lift = env.lifted_object & (env.pick_counter < 1)
        env.success_counter[first_lift] += 1
        env.pick_counter = torch.where(env.lifted_object, env.pick_counter + 1,
                                       torch.zeros_like(env.pick_counter))
        reward = (env.pick_counter >= 15).float()
        env.reset_buf = torch.where(env.pick_counter >= env.hold_steps,
                                    torch.ones_like(env.reset_buf), env.reset_buf)
    return reward, reward


def update_hold_statistics(env):
    """Passively apply this repository's strict hold metric to reference rollouts.

    These counters never feed the reference reward or termination. In particular,
    an open-gripper lift may earn reference rewards but is not a reported success.
    Call after all rewards (which can terminate) and before recording outcomes.
    Reference evaluation ends on the first lift: with hold_steps > 1, those
    episodes cannot complete this strict metric. This hook does not change that
    evaluation behavior; it measures the requested training rollouts passively.
    """
    distance = torch.norm(env._cube_root_states[:, :3] - env.ee_pos, dim=-1)
    lifted = lifted_grasp_mask(env._cube_root_states[:, 2], env.table_heights,
                               env.init_height, distance, env.actions[:, 6],
                               env.lifted_success_threshold)
    failed = env._metric_pick_failure
    env.pick_success_recorded[failed] = False
    count, best, progress, success = advance_pick_hold(
        lifted, failed, env._metric_pick_counter, env._metric_best_pick_counter,
        env.pick_success_recorded, env.hold_steps)
    env._metric_pick_counter[:] = count
    env._metric_best_pick_counter[:] = best
    env.pick_hold_progress[:] = progress
    env.pick_success[:] = success
    env.pick_success_recorded |= success
