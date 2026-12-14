"""Read-only probes around eval_level03_multi. Never feed recorded poses to either network."""
from types import SimpleNamespace


FIELDS = ("closure_candidate_m", "pre_lead_m", "pre_dt_s", "early_speed_xy_mps",
          "start_object_x", "start_object_y", "start_object_z")


def annotate(records, waves, grasps):
    import torch
    from modules.reachability import grasp_positions_world

    for wave, (seconds, poses) in enumerate(waves):
        rows = [r for r in records if r["wave"] == wave]
        poses = torch.stack(poses).cpu()  # frames x environments x (EE xyz, object xyz + xyzw)
        idx = min(range(len(seconds)), key=lambda i: abs(seconds[i] - .60))
        closures, times, earlier = [], [], []
        for r in rows:
            env_id = r["env_id"]
            for key in FIELDS:
                r[key] = None
            start = poses[0, env_id, 3:6]
            r.update(zip(FIELDS[-3:], start.tolist()))
            if seconds[idx] > 0 and r["seconds"] >= seconds[idx] - 1e-6:
                r["early_speed_xy_mps"] = float((poses[idx, env_id, 3:5] - start[:2]).norm()) / seconds[idx]
            if not r["closure_found"]:
                continue
            current = min(range(len(seconds)), key=lambda i: abs(seconds[i] - r["closure_s"]))
            if abs(seconds[current] - r["closure_s"]) > 1e-6 or current == 0:
                raise ValueError("Closing event and measured trajectory are not synchronized")
            prior = min(range(current), key=lambda i: abs(seconds[i] - seconds[current] + .30))
            closures.append(r)
            times.append(current)
            earlier.append(prior)
        if not closures:
            continue
        ids = [r["env_id"] for r in closures]
        pair = torch.stack((poses[earlier, ids], poses[times, ids]), dim=1)
        goals = grasp_positions_world(pair[..., 3:6], pair[..., 6:10], grasps[ids])
        distance = (goals[:, 1] - pair[:, 1, None, :3]).norm(dim=-1)
        nearest, choice = distance.min(-1)
        # At the earlier sample, compare distances to the same candidate now vs at closure.
        g = goals[torch.arange(len(choice)), :, choice]
        d = (g - pair[:, :1, :3]).norm(dim=-1)
        for j, r in enumerate(closures):
            r["closure_candidate_m"] = float(nearest[j])
            dt = seconds[times[j]] - seconds[earlier[j]]
            if abs(dt - .30) <= .10:
                r["pre_lead_m"] = float(d[j, 0] - d[j, 1])
                r["pre_dt_s"] = dt


def install(ev):
    import torch
    original = ev.evaluate

    def measured(trainer, names, plan, args):
        env, waves = trainer.env, []
        raw = env._env

        def snapshot():
            return torch.cat((raw.ee_pos, raw._cube_root_states[:, :7]), dim=-1)

        def reset():
            result = env.reset()
            waves.append(([0.], [snapshot()]))
            return result

        def step(actions):
            result = env.step(actions)
            seconds, poses = waves[-1]
            seconds.append(seconds[-1] + float(raw.control_freq_low * raw.dt))
            poses.append(snapshot())
            return result

        probe = SimpleNamespace(_env=raw, num_envs=env.num_envs, reset=reset, step=step)
        view = SimpleNamespace(env=probe, agents=trainer.agents, timesteps=trainer.timesteps)
        records, facts = original(view, names, plan, args)
        if len(waves) != len(plan):
            raise ValueError("Unexpected evaluation waves")
        annotate(records, waves, raw.T_grasp_in_obj[:, :30].detach().cpu())
        return records, facts

    ev.evaluate = measured
    ev.RECORD_FIELDS += FIELDS
