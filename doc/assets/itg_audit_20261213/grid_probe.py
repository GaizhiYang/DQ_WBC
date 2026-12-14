"""Headless, no-training grid audit for position ITG. Start via run_grid.sh.
Reuse eval_level03_multi.evaluate and the same EMA model. The extra queries
never replace an action, a reward, a model parameter, or a policy input.
"""
import inspect
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import eval_level03_multi as ev

def insert(src, before, lines):
    assert src.count(before) == 1, before
    return src.replace(before, lines + "\n" + before)

code = inspect.getsource(ev.evaluate)
code = insert(code, '    records, steps = [], 0', '''
    from modules.reachability import planar_carrier_future, query_frame, yaw_from_quat
    assert raw.eval and raw.margin_goal == "position" and raw.num_margin_tokens == 0
    assert raw.margin_learner is not None
    h = torch.arange(61, device=device) * .075
    assert torch.allclose(h[::4], raw.margin_horizons)
    h[::4] = raw.margin_horizons
    def sample(idx):
        tab, obj = raw._table_root_states[idx], raw._cube_root_states[idx]
        vel, rate = raw._margin_table_twist(idx)
        origin, yaw = query_frame(raw._robot_root_states[idx,:3], raw._robot_root_states[idx,3:7], raw.margin_arm_offset)
        state = raw._margin_reach_state(idx)
        pos, rot = planar_carrier_future(obj[:,:3], obj[:,3:7], tab[:,:3], yaw_from_quat(tab[:,3:7]), vel, rate, h)
        times, _ = raw._margin_times(raw._margin_query_model(), state, origin, yaw, pos, rot, idx)
        t, c = times.min(-1)
        return torch.cat((h[None,:]-t, c.float(), raw.margin_priv_intercept[idx,None],
                          raw.margin_phi_prev[idx,None], (raw.ee_pos[idx]-obj[:,:3]).norm(dim=-1,keepdim=True)), dim=-1)
    def collect(live):
        out = torch.full((n,125), float("nan"), device=device)
        for idx in ids[live].split(160):
            if idx.numel(): out[idx] = sample(idx)
        return out
''')
code = insert(code, '            for _ in range(raw.max_episode_length):', '''
            frames = [collect(~completed)]
            events = []''')
code = insert(code, '                if bool(new_closure.any()):', '''
                frames.append(collect(live))
                events.append(torch.stack((live,lifted,new_closure),dim=-1))''')
code = insert(code, '            if not bool(completed.all()):', '''
            x = torch.stack(frames).cpu().numpy()
            f = torch.stack(events).cpu().numpy()
            print("grid probe wave", wave, "active transitions", f[:,:,0].sum(), flush=True)
            np.savez_compressed(args.output_dir / ("grid_%d.npz" % wave), h=h.cpu().numpy(),
                         m=x[:,:,:61], cand=np.nan_to_num(x[:,:,61:122],nan=255).astype(np.uint8),
                         tau=x[:,:,122], phi=x[:,:,123], dist=x[:,:,124], flags=f)''')
exec(compile(code, str(ev.__file__), 'exec'), ev.__dict__)
ev.main()
