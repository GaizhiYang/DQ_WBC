"""Instrument only evaluation. Store 5 ms rigid body states before resets."""
from collections import deque
from pathlib import Path
import runpy
import sys
import numpy as np

sys.path.insert(0, str(Path.cwd() / "DQ_high-level"))
import eval_level03_multi as ev
from isaacgym import gymapi
import torch

base_eval = ev.evaluate


def instrument(trainer, names, plan, args):
    raw = trainer.env._env
    n = raw.num_envs
    wheel = [raw.body_names.index(x + "_foot") for x in ("FL", "FR", "RL", "RR")]
    wall = [raw.gym.find_actor_rigid_body_index(raw.envs[0], i, "box", gymapi.DOMAIN_ENV) for i in (3, 4)]
    print("MONITOR", wheel, wall, raw._contact_forces.shape, raw.control_freq_inv, flush=True)
    assert wall == [raw._contact_forces.shape[1] - 2, raw._contact_forces.shape[1] - 1]
    ids = torch.tensor(wheel, device=raw.device)
    assert raw.control_freq_inv == 4 and np.isclose(raw.sim_params.dt, 0.005)
    previous = raw._update_table_chassis_collision
    video = raw._video_frame_callback
    reset = trainer.env.reset
    tail = deque(maxlen=4)
    f = open(args.output_dir / "wheel.bin", "wb")

    def init():
        res = reset()
        np.savez(
            args.output_dir / "table.npz",
            walls=raw._wall_centers.cpu().numpy(),
            half=raw._wall_half_extents.cpu().numpy(),
            lower=raw.dof_limits_lower[raw.arm_ids].cpu().numpy(),
            upper=raw.dof_limits_upper[raw.arm_ids].cpu().numpy(),
            names=np.array([raw.dof_names[i] for i in raw.arm_ids.tolist()]),
        )
        return res

    def sample():
        previous()
        pack = torch.cat(
            (
                raw._rigid_body_pos.index_select(1, ids),
                raw._rigid_body_rot.index_select(1, ids),
                raw._contact_forces.index_select(1, ids),
            ),
            2,
        )
        tail.append(
            torch.cat(
                (
                    pack.reshape(n, -1),
                    raw._contact_forces[:, -2:].reshape(n, -1),
                    raw._dof_pos.index_select(1, raw.arm_ids),
                    raw.table_chassis_collision[:, None].float(),
                    raw.ee_pos,
                    raw.ee_orn,
                    raw._cube_root_states[:, :3],
                ),
                1,
            )
        )

    def block():
        assert len(tail) == 4
        torch.stack(list(tail)).cpu().numpy().tofile(f)
        tail.clear()
        video()

    trainer.env.reset = init
    raw._update_table_chassis_collision = sample
    raw._video_frame_callback = block
    result = base_eval(trainer, names, plan, args)
    f.close()
    return result


ev.evaluate = instrument
runpy.run_path("doc/assets/shapes26_hard_20261219/sweep.py", run_name="__main__")
