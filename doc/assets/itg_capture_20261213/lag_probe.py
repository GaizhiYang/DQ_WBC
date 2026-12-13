"""One-time actuator-delay experiment for the D1 + Piper-L simulator at a907473.

Run from DQ_high-level with run_lag.sh. Only the in-memory evaluation process
is instrumented. The policy, PPO, object motion, scoring and disk sources are unchanged.
"""
import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import eval_level03_multi as ev


def inject(src, anchor, extra):
    assert src.count(anchor) == 1, anchor
    return src.replace(anchor, extra + '\n' + anchor)


src = inject(inspect.getsource(ev.evaluate), '    records, steps = [], 0', '''
    assert args.envs_per_object % 4 == 0 and min(plan) == args.envs_per_object
    assert abs(raw.sim_params.dt - .005) < 1.e-7 and not raw.floating_base
    assert abs(raw.dt - raw.control_freq_inv * raw.sim_params.dt) < 1.e-7
    namespace = raw._compute_torques.__func__.__globals__
    original_effort = namespace["gripper_motor_effort"]
    original_set = raw.set_gripper
    probe = {"running": False}
    def aperture():
        left, right = raw.finger_ids
        return raw._dof_pos[:,left] - raw._dof_pos[:,right]
    def set_aperture():
        if not probe["running"]:
            return original_set()
        p = probe
        p["calls"] += 1
        old = raw.gripper_dof_pos[:,0] - raw.gripper_dof_pos[:,1]
        original_set()
        new = raw.gripper_dof_pos[:,0] - raw.gripper_dof_pos[:,1]
        closing = raw.actions[:,6] < 0
        d = (raw.ee_pos - raw._cube_root_states[:,:3]).norm(dim=1)
        hit = (~completed) & ~p["triggered"] & p["open"] & closing & (d < .2)
        p["open"] = ~closing
        p["triggered"] |= hit
        p["hit"] = hit
        p["old"] = old
        p["age"] = 0
        p["hold"] = torch.where(hit, p["delay"], 0)
        fields = (elapsed, d, old, new, aperture(), raw._cube_root_states[:,7:10].norm(dim=1),
                  torch.full_like(old, raw.control_freq_low * raw.dt))
        for dst, v in zip(p["values"], fields):
            dst.copy_(torch.where(hit, v, dst))
    def motor(q, dq, target_width, kp, kd, effort_limit):
        if not probe["running"]:
            return original_effort(q, dq, target_width, kp, kd, effort_limit)
        p = probe
        mask = p["hold"] > p["age"]
        actual = torch.where(mask, p["old"], target_width)
        p["age"] += 1
        p["applied"].add_(mask)
        return original_effort(q, dq, actual, kp, kd, effort_limit)
    raw.set_gripper = set_aperture
    namespace["gripper_motor_effort"] = motor
    print("LAG 5 ms physics ticks, blocked allocation, one near-closing edge only",flush=True)
''')
src = inject(src, '            for _ in range(raw.max_episode_length):', '''
            # Separate RNG for assignment, no draws from simulator generators.
            rng = np.random.default_rng(905710 + wave)
            levels = np.repeat(np.array([0,8,16,24]), args.envs_per_object // 4)
            allocation = np.column_stack([rng.permutation(levels) for _ in object_names]).reshape(n)
            delay = torch.as_tensor(allocation, device=device)
            probe.update(running=True, triggered=torch.zeros_like(closure),
                         open=torch.ones_like(closure), delay=delay, applied=torch.zeros_like(delay),
                         values=torch.full((8,n), float("nan"),device=device,dtype=torch.float64))
            initial = torch.cat([raw._robot_root_states[:,:7],raw._cube_root_states[:,:7],
                                 raw._table_root_states[:,:7]],dim=1).clone()
            clock=[]
''')
src = inject(src, '                states, _, terminated, truncated, _ = env.step(actions)', '''
                probe["calls"] = 0
''')
src = inject(src, '                steps += 1', '''
                assert probe["calls"] == 1
                assert probe["age"] == raw.control_freq_low * raw.control_freq_inv >= 24
                clock.append(probe["age"])
                end_width = probe["values"][-1]
                end_width.copy_(torch.where(probe["hit"], aperture(), end_width))
''')
src = inject(src, '    for name, before in frozen.items():', '''
            probe["running"] = False
            assert torch.equal(probe["applied"], delay * probe["triggered"])
            np.savez_compressed(args.output_dir / ("wave_%d.npz"%wave),
                t=probe["values"].cpu().numpy(), delay_ticks=allocation, dt=raw.sim_params.dt,
                ticks=np.array(clock), init=initial.cpu().numpy(),
                applied=probe["applied"].cpu().numpy(),
                cols=["pre_s","origin_m","old_target_m","new_target_m","width_pre_m",
                      "speed_mps","cycle_s","width_post_m"])
            print("LAG wave done", wave, "triggered", int(probe["triggered"].sum()), flush=True)
    raw.set_gripper = original_set
    namespace["gripper_motor_effort"] = original_effort
''')
exec(compile(src, str(Path(ev.__file__)), 'exec'), ev.__dict__)
ev.main()

