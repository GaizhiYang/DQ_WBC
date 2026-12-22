"""Counterfactual Level02 evaluations only. The on-disk policy and environment stay unchanged."""
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path.cwd() / 'DQ_high-level'))
import eval_level03_multi as ev
import train_multistate_DQ_teacher as teacher
from modules import hybrid_grasp as hg
from utils.d1_piper_ik import quat_to_matrix
import torch

evaluate, load = ev.evaluate, teacher.load_cfg
variant = os.environ["WIDE_PROBE"]
frozen = {"normal": slice(0, 0), "position": slice(0, 3), "rotation": slice(3, 6),
          "horizon": slice(0, 0), "lead": slice(0, 0),
          "light": slice(0, 0), "kp100": slice(0, 0)}[variant]

if variant == "light":
    # Change the inertial load of three actors before prepare_sim. Preserve
    # geometry and COM, and scale the whole inertia tensor with the mass.
    from envs.d1_piper_pickmulti import D1PiperPickMulti
    create = D1PiperPickMulti._create_extra

    def lighten(self, i):
        result = create(self, i)
        name = self.obj_list[i % len(self.obj_list)]
        if name in ("conditioner", "repellent", "power_drill"):
            args = self.envs[i], self.cube_handles[i]
            props = self.gym.get_actor_rigid_body_properties(*args)
            assert len(props) == 1 and abs(props[0].mass - .5) < 1e-5
            b = props[0]
            inertia = b.inertia
            for key in "xyz":
                column = getattr(inertia, key)
                for axis in "xyz":
                    setattr(column, axis, .2 * getattr(column, axis))
                setattr(inertia, key, column)
            b.inertia = inertia
            b.mass = .1
            self.gym.set_actor_rigid_body_properties(*args, props, recomputeInertia=False)
            check = self.gym.get_actor_rigid_body_properties(*args)[0]
            assert abs(check.mass - .1) < 1e-5 and abs(check.inertia.x.x - inertia.x.x) < 1e-7
        return result

    D1PiperPickMulti._create_extra = lighten


def small(path):
    cfg = load(path)
    cfg["sim"]["physx"].update(default_buffer_size_multiplier=4., max_gpu_contact_pairs=524288)
    return cfg


@torch.no_grad()
def probe(trainer, names, plan, args):
    wrapper, policy = trainer.env, trainer.agents.policy
    env = wrapper._env
    assert len(plan) == 1 and env.eval and env.table_level == "Level02"
    assert not policy.single_head and policy.deterministic and policy.execution_feedback == "both"
    assert policy.post_mode == 31 and env.hold_steps == 10
    if variant == "kp100":
        assert env.gripper_control["kp"] == 50.
        env.gripper_control = dict(env.gripper_control, kp=100.)
    mass = [env.gym.get_actor_rigid_body_properties(e, c)[0].mass
            for e, c in zip(env.envs, env.cube_handles)]
    print("ACTORS", list(zip(env.obj_list, np.round(mass[:len(names)], 4))), env.gripper_control, flush=True)
    frames = {}

    def log(key, value):
        frames.setdefault(key, []).append(value.detach().clone())

    n, device = env.num_envs, env.device
    act, decode = policy.act, hg.decode_grasp
    first = torch.zeros((n, 6), device=device)
    seen_post = torch.zeros(n, dtype=torch.bool, device=device)
    fingers = [env.body_names_to_idx["gripper_link1"], env.body_names_to_idx["gripper_link2"]]
    arms = env.arm_ids
    lo, hi = env.dof_limits_lower[arms], env.dof_limits_upper[arms]

    def intervene(sample, position, rotation, command_p, command_r, post, settings, limits):
        # FREE->LOCKED is determined after decode. Save the last FREE sample,
        # i.e. the one which actually selected the candidate that was locked.
        seen_post.logical_or_(post)
        active = (policy.mode > 0) & ~seen_post
        first.copy_(torch.where((policy.mode == 0)[:, None], sample[:, :6], first))
        log("eligible", active)
        actual = sample.clone()
        actual[:, frozen] = torch.where(active[:, None], first[:, frozen], sample[:, frozen])
        log("applied", actual)
        return decode(actual, position, rotation, command_p, command_r, post, settings, limits)

    if variant in ("horizon", "lead"):
        # During the first locked segment force t=0 or t=0.3 for the locked ID.
        select = policy._select
        seconds = 0. if variant == "horizon" else .3
        slot = (policy.esra_selector.horizons == seconds).nonzero().flatten().item()

        def current(tokens, query, valid, mode, saved_choice):
            assert saved_choice is None
            choice = select(tokens, query, valid, mode, None)[0]
            active = (mode > 0) & (mode < policy.post_mode) & ~seen_post
            if variant == "lead":
                active = active & valid
            forced = torch.where(active, slot * policy.grasp_count + choice % policy.grasp_count, choice)
            return select(tokens, query, valid, mode, forced)

        policy._select = current

    def instrument(*a, **kw):
        u, lp, info = act(*a, **kw)
        log("u", u)
        log("mode", info["mode"])
        log("next", policy.mode)
        log("choice", info["choice"])
        log("horizon", info["horizon"])
        log("tcp", torch.cat([env.ee_pos, env.ee_orn], 1))
        log("cube", env._cube_root_states)
        log("base", env._robot_root_states)
        q = env._dof_pos[:, arms]
        log("gap", torch.rad2deg(torch.minimum(q-lo, hi-q)))
        world = quat_to_matrix(env._robot_root_states[:, 3:7])
        log("candidate", world @ info["candidate_rotation"])
        log("target", world @ info["target_rotation"])
        return u, lp, info

    reward = env.compute_reward

    def measure():
        # After the simulation, before any reset.
        result = reward()
        log("endtcp", torch.cat([env.ee_pos, env.ee_orn], 1))
        log("endobj", env._cube_root_states)
        log("width", env._dof_pos[:, env.finger_ids[0]] - env._dof_pos[:, env.finger_ids[1]])
        log("requested", env.gripper_dof_pos[:, 0] - env.gripper_dof_pos[:, 1])
        force = env._contact_forces[:, fingers]
        log("proj", (force * quat_to_matrix(env.ee_orn)[:, None, :, 1]).sum(-1))
        log("dt", env.ee_pos.new_tensor(float(env.control_freq_low * env.dt)))
        return result

    policy.act, hg.decode_grasp, env.compute_reward = instrument, intervene, measure
    result = evaluate(trainer, names, plan, args)
    np.savez(Path(args.output_dir) / "trace.npz", mass=mass, **{k: torch.stack(v).cpu().numpy() for k, v in frames.items()})
    return result


teacher.load_cfg = small
ev.evaluate = probe
ev.main()
