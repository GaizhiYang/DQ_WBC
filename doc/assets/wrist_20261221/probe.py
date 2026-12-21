"""Read-only checkpoint replay with optional command interventions, simulation only."""
import math, os, sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "DQ_high-level"))
import eval_level03_multi as ev
import train_multistate_DQ_teacher as tt
from modules import hybrid_grasp as hg
from utils.d1_piper_ik import quat_to_matrix as rot
import torch
import numpy as np

tag = os.environ["PROBE"]
assert tag in ("base", "cap", "postcap", "hold", "tilt", "caplocal", "capnorot", "capchoices", "capmean")
base_eval, base_cfg, act0, decode0 = ev.evaluate, tt.load_cfg, hg.HybridGraspMixin.act, hg.decode_grasp


def cfg(path):
    c = base_cfg(path)
    c["sim"]["physx"].update(default_buffer_size_multiplier=4.0, max_gpu_contact_pairs=524288)
    return c


def cpu(x):
    return x.detach().cpu().numpy().copy()


def tilt(r):
    return torch.acos((-r[:, 2, 2]).clamp(-1, 1)) * 180 / math.pi


@torch.no_grad()
def instrument(trainer, names, plan, args):
    env = trainer.env
    raw = env._env
    assert raw.eval and len(plan) == 1 and raw.table_level == "Level02"
    reset, step = env.reset, env.step
    col = raw._update_table_chassis_collision
    ik = raw._piper_ik
    solve, branches = ik.solve, ik.branches
    margin = math.radians(5)

    def gap(q):
        return torch.minimum(q - ik.lower, ik.upper - q)

    counts = torch.zeros((raw.num_envs, 5), device=raw.device)
    logs = []
    alternatives = []
    fields = {}

    def reset2():
        result = reset()
        np.savez(
            args.output_dir / "starts.npz",
            q=cpu(raw._dof_pos),
            height=cpu(raw.table_heights),
            belt=cpu(raw.vel_line_forward_y_level02),
            obj=cpu(raw._cube_root_states),
            body=cpu(raw._robot_root_states),
        )
        return result

    def col2():
        col()
        q = raw._dof_pos[:, raw.arm_ids]
        near = gap(q) < margin
        either = near.any(dim=1)
        counts[:, 0] += either
        counts[:, 1] += near[:, 4]
        counts[:, 2] += near[:, 5]
        counts[:, 3] += gap(q).min(1).values < math.radians(1)
        counts[:, 4] += 1

    def br(*args):
        q, valid = branches(*args)
        fields["exact"] = valid.any(1)
        fields["has_margin"] = (valid & (gap(q).amin(-1) >= margin)).any(1)
        return q, valid

    def solver(*args):
        q = solve(*args)
        fields["ik_near"] = gap(q).amin(1) < margin
        if "cap" in tag:
            m = math.radians(float(os.getenv("CAP", "8")))
            limited = torch.maximum(torch.minimum(q[:, 4:], ik.upper[4:] - m), ik.lower[4:] + m)
            if tag == "postcap":
                limited = torch.where(fields["post"][:, None], limited, q[:, 4:])
            q[:, 4:] = limited
        return q

    def decode(sample, p, r, cmd, cmd_r, post, settings, limits):
        if tag == "caplocal":
            settings = dict(settings, swingLimitDeg=15.0)
        elif tag == "capnorot":
            # Only the pre-close local rotation. Keep position, retreat and POST.
            settings = dict(settings, rotationLimitDeg=0.0)
        elif tag == "capmean":
            # Same state and chosen horizon. Remove only the selected ID's direct
            # effect on the rotation head, not the actual candidate frame.
            sample = sample.clone()
            sample[:, 3:6] = torch.where(post[:, None], sample[:, 3:6], mean_rotation)
        a, c, t, w = decode0(sample, p, r, cmd, cmd_r, post, settings, limits)
        arm = rot(raw._robot_root_states[:, 3:7])
        fields.update(
            post=post,
            swing=torch.acos((r[:, :, 2] * t[:, :, 2]).sum(1).clamp(-1, 1)) * 180 / math.pi,
            nominal=tilt(arm @ r),
            goal=tilt(arm @ t),
            cmd=tilt(arm @ cmd_r),
            tcp=tilt(rot(raw.ee_orn)),
            qdeg=gap(raw._dof_pos[:, raw.arm_ids]).amin(1) * 180 / math.pi,
        )
        if "tilt" in tag:
            z = (arm @ t)[:, :, 2]
            axis = torch.stack((z[:, 1], -z[:, 0], torch.zeros_like(z[:, 0])), dim=1)
            axis = axis / axis.norm(dim=1, keepdim=True).clamp_min(1e-7)
            angle = math.radians(1) * (float(os.getenv("ANGLE", "35")) - fields["goal"]).clamp_min(0)
            change = rot(
                torch.cat((axis * torch.sin(angle[:, None] / 2), torch.cos(angle[:, None] / 2)), dim=1)
            )
            corrected = arm.transpose(1, 2) @ change @ arm @ t
            turn = hg._toward(
                hg.rotation_vector(corrected @ cmd_r.transpose(1, 2)), limits["eeDeltaRotationLimit"]
            )
            a[:, 3:6] = torch.where(((angle > 0) & ~post)[:, None], turn, a[:, 3:6])
        if "hold" in tag:
            a[post, 3:6] = 0
        return a, c, t, w

    def act(self, inputs, role="policy"):
        nonlocal mean_rotation
        if tag == "capmean":
            assert self.deterministic and self.tcp_x_down
            ctx, tokens, query, valid, *_ = self._encode_hybrid(inputs["states"])
            selector = self.esra_selector
            mode = self.mode if self.mode is not None else torch.zeros_like(valid, dtype=torch.long)
            choice = self._select(tokens, query, valid, mode, None)[0]
            keys, _ = selector.score_tokens(tokens, selector.score_query(query))
            idx = torch.arange(len(ctx), device=ctx.device)
            h = choice // self.grasp_count
            z = selector.readout(selector.value_mlp(keys[idx, h]))
            expanded = ctx[:, None].expand(-1, self.grasp_count, -1)
            all_means = self.correction(self.net[:-1](torch.cat([expanded, z], -1).flatten(0, 1)))
            mean_rotation = all_means.reshape(len(ctx), self.grasp_count, -1)[:, :, 3:6].mean(1)
        a, b, info = act0(self, inputs, role)
        if tag == "capmean":
            torch.testing.assert_close(info["choice"], choice)
        fields["mode"] = info["mode"]
        fields["close"] = a[:, 6] < 0
        if tag == "capchoices":
            # Re-evaluate the residual head on each ID in this exact state at the
            # same horizon. Diagnostic only: do not send these controls to Gym.
            assert self.deterministic and self.tcp_x_down
            ctx, tokens, query, _, _, rotations, _, _, _ = self._encode_hybrid(inputs["states"])
            selector = self.esra_selector
            keys, _ = selector.score_tokens(tokens, selector.score_query(query))
            idx = torch.arange(len(ctx), device=ctx.device)
            h = info["choice"] // self.grasp_count
            z = selector.readout(selector.value_mlp(keys[idx, h]))
            expanded = ctx[:, None].expand(-1, self.grasp_count, -1)
            raw_mean = self.correction(self.net[:-1](torch.cat([expanded, z], -1).flatten(0, 1)))
            delta = hg.bounded_vector(
                raw_mean[:, 3:6], math.radians(self.hybrid_settings["rotationLimitDeg"])
            )
            ident = delta.new_tensor([0.0, 0.0, 0.0, 1.0]).expand(len(delta), 4)
            residual = hg.quat_to_matrix(hg.integrate_rotation_vector(ident, delta))
            r = rotations[idx, h]
            arm = rot(raw._robot_root_states[:, 3:7])
            nominal = arm[:, None] @ r
            target = nominal @ residual.reshape_as(r)
            angles = torch.stack([tilt(t.flatten(0, 1)).view(len(ctx), -1) for t in (nominal, target)], -1)
            alternatives.append(cpu(angles))
            fields["choice"] = info["choice"]
        return a, b, info

    def step2(action):
        counts.zero_()
        result = step(action)
        logs.append(cpu(torch.cat([counts, torch.stack([v.float() for v in fields.values()], 1)], 1)))
        return result

    mean_rotation = None
    env.reset, env.step = reset2, step2
    hg.HybridGraspMixin.act = act
    hg.decode_grasp = decode
    raw._update_table_chassis_collision = col2
    ik.solve, ik.branches = solver, br
    result = base_eval(trainer, names, plan, args)
    if alternatives:
        np.savez(args.output_dir / "alternatives.npz", angles=np.stack(alternatives))
    np.savez(
        args.output_dir / "probe.npz", x=np.stack(logs), keys=["near", "j5", "j6", "edge", "ticks", *fields]
    )
    return result


tt.load_cfg = cfg
ev.evaluate = instrument
ev.main()
