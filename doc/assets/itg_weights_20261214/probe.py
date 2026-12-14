"""Add read-only trace capture to eval_level03_multi.py for one full wave.

Run from DQ_high-level in the simulator environment. Use a NEW output directory.
python ../doc/assets/itg_weights_20261214/probe.py --run_dir DQ_teacher/d1-piper-pick-multi-ekf/esra_pos_nosup_compact_multi30_s44 --checkpoint 5000 --seed 2026 --episodes_per_object 34 --envs_per_object 34 --output_dir /tmp/new_replay/5000
"""
import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import eval_level03_multi as ev


def instrument(code):
    def insert(anchor, snippet):
        nonlocal code
        if code.count(anchor) != 1:
            raise RuntimeError(f"Check evaluator version. Expected one occurrence of {anchor!r}")
        code = code.replace(anchor, snippet + '\n' + anchor)

    insert('    records, steps = [], 0', '''
    if len(plan) != 1 or args.episodes_per_object != args.envs_per_object:
        raise ValueError("Use one full wave, with equal episodes_per_object and envs_per_object")
    if not raw.eval or raw.margin_goal != "position" or raw.margin_learner is None:
        raise ValueError("This probe expects a learned position ITG checkpoint")
    names = ("approaching", "base_approaching", "margin_shaping", "ee_orn")
    scales = np.array([raw.reward_scales.get(k, 0.) for k in names])
    print("audit reward scales", raw.reward_scales, flush=True)

    def grab():
        r, o = raw._robot_root_states, raw._cube_root_states
        return torch.cat((raw.ee_pos, r[:, :7], o[:, :3], o[:, 7:10],
                          raw.closest_dist[:, None], raw.margin_priv_intercept[:, None],
                          raw.curr_dist[:, None], raw.margin_phi_prev[:, None], raw.arm_base,
                          raw._table_root_states[:, :3]), dim=1)

    def sums():
        # A zero-weight term can be absent from episode_sums.
        zero = torch.zeros_like(raw.curr_dist)
        return torch.stack([raw.episode_sums.get(k, zero) for k in names], dim=-1)
''')
    insert('            for _ in range(raw.max_episode_length):', '''
            frames, flags, parts, dts = [grab()], [], [], []''')
    insert('                states, _, terminated, truncated, _ = env.step(actions)', '''
                old_parts = sums()''')
    insert('                if bool(new_closure.any()):', '''
                frames.append(grab())
                flags.append(torch.stack((live, lifted, new_closure), -1))
                dts.append(step_seconds)
                parts.append(sums() - old_parts)''')
    insert('            if not bool(completed.all()):', '''
            if bool(completed.all()):
                np.savez_compressed(args.output_dir / ("trace_%d.npz" % wave),
                    x=torch.stack(frames).cpu().numpy(), flags=torch.stack(flags).cpu().numpy(),
                    terms=torch.stack(parts).cpu().numpy(), names=np.array(names),
                    dt=np.array(dts), scales=scales)''')
    return code


if __name__ == "__main__":
    source = instrument(inspect.getsource(ev.evaluate))
    exec(compile(source, str(ev.__file__), 'exec'), ev.__dict__)
    ev.main()
