"""Opt-in commands for the 45-object ITG paper. Nothing runs in GPU mode unless requested."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DQ = HERE.parents[2] / "DQ_high-level"
OUT = Path(os.environ.get("ITG_ROOT", DQ/"DQ_teacher/itg_shapes45")).expanduser().resolve()
sys.path.insert(0, str(DQ))

# All EKF arms use the same three forecast horizons. P = shaping without privileged critic.
FORECAST = "--future_pose_horizons 0.30 0.60 0.90"
T = "--reach_model new:mlp --reach_online --reach_goal position"
PRIV = "--esra_privileged_critic"
REWARD = "--margin_reward --margin_keep_tracking"
BASE = f"--esra {T} {PRIV}"
FULL = f"{BASE} {REWARD}"
GROUPS = {
    "ITG": FULL, "B": BASE+" --no_margin_reward", "C": "", "E": "--esra",
    "A": f"{T} {PRIV} {REWARD}", "P": f"--esra {T} {REWARD}",
    "DQ1": "", "DQ4V": "--actor_history_frames 4 --critic_history_frames 4 --velocity_obs",
    "DIST": FULL, "DIST2": FULL, "NS": FULL, "ONE": FULL, "FD": FULL, "AR": FULL,
    "ANA": f"--esra --reach_model analytic --no_reach_online --reach_goal position {PRIV} {REWARD}",
    "V": BASE+" --no_margin_reward", "VR": FULL, "MEAN": FULL, "NOW": FULL,
    "POSE": FULL.replace("goal position", "goal pose"), "SUP": FULL+" --esra_supervision",
    "SLACK": FULL+" --margin_potential slack",
    "HALF": FULL+" --margin_reward_scale 0.5", "DOUBLE": FULL+" --margin_reward_scale 2",
    "WEAK": FULL, "WEAK0": BASE+" --no_margin_reward",
    "VIS": FULL+" --perception", "VIS0": BASE+" --no_margin_reward --perception",
}
ALT = {"DIST", "DIST2", "NS", "ONE", "FD", "AR"}
HARD8 = "pitcher power_drill book_holder_3 lipton_tea sugar_box plate_holder phillips_screwdriver plastic_banana".split()


def directory(group, seed, smoke):
    return OUT / (("smoke_" if smoke else "") + f"{group}_s{seed}")


def resolve(group, seed, smoke):
    from utils import config
    run = directory(group, seed, smoke)
    dq = group.startswith("DQ")
    script = "train_teacher_d1_piper_" + ("baseline" if dq else "ekf") + ".sh"
    flags = ("" if dq else FORECAST+" ") + GROUPS[group]
    env = dict(os.environ, PYTHON_BIN=sys.executable, OBJECTS="shapes", TIMESTEPS="120000",
               NUM_ENVS="90" if smoke else "8192", SEED=str(seed),
               EXPERIMENT_DIR=str(OUT), RUN_NAME=run.name)
    cmd = ["bash", script, "--dry-run", "--no-wandb", *flags.split(),
           "--stop_after", "24" if smoke else "30000"]
    out = subprocess.check_output(cmd, text=True, env=env)
    argv = shlex.split(out.split("Command: ", 1)[1])[2:]
    a = config.get_params(argv)
    cfg = config.load_cfg(a.cfg_file)
    config.configure_teacher_experiment(cfg, a)
    pred = config.apply_pose_prediction_config(cfg, a)
    vel = config.apply_velocity_obs_config(cfg, a)
    perception = config.apply_perception_config(cfg, a)
    if a.critic_time_obs is not None:
        cfg["env"]["criticTimeObs"] = a.critic_time_obs
    config.apply_reward_options(cfg, a)
    m = config.apply_margin_config(cfg, a)
    config.validate_teacher_robot_config(cfg, a)
    e = config.apply_esra_config(cfg, a)
    asset = cfg["env"]["asset"]
    names = config.select_objects(asset["asset_multi"], a.object_name)
    scales = cfg["reward"]["scales"]
    history = 1 if group == "DQ1" else 4
    if not (cfg["env"]["actorHistoryFrames"] == cfg["env"]["criticHistoryFrames"] == history
            and cfg["env"]["criticTimeObs"] == (not dq)
            and perception["enabled"] == (group in ("VIS", "VIS0"))
            and e["enabled"] == (group not in ("DQ1", "DQ4V", "C", "A"))
            and e["supervision"] == (group == "SUP")
            and e["privilegedCritic"] == (group not in ("DQ1", "DQ4V", "C", "E", "P"))
            and m["reward"] == (group not in ("DQ1", "DQ4V", "C", "E", "B", "V", "WEAK0", "VIS0"))
            and m["online"] == (group not in ("DQ1", "DQ4V", "C", "E", "ANA"))
            and a.seed == seed and a.num_envs == (90 if smoke else 8192)
            and a.stop_after == (24 if smoke else 30000) and m["candidates"] == 30):
        raise ValueError("Experiment group or training budget differs from the paper recipe")
    if not (len(names) == 45 and set(HARD8) <= names.keys() and cfg["env"]["compactTeacherObs"]
            and Path(asset["shapeBank"]).is_file() and cfg["env"]["holdSteps"] == 10
            and (scales["approaching"], scales["base_approaching"], scales["grasp_base_height"]) == (.5, .01, 0.)
            and cfg["reward"]["approachShaping"] == "record" and not e["privilegedActor"]
            and not m["tokens"] and m["keepTracking"] and m["horizonCount"] == 16 and m["horizonStep"] == .3
            and (not pred["enabled"] if dq else pred["enabled"] and pred["horizons"] == [.3,.6,.9])
            and a.timesteps == 120000 and a.motion_level == "Level03" and vel == (group == "DQ4V")):
        raise ValueError("D1 paper recipe changed. Check the resolved settings before running.")
    if group in ALT and not (e["privilegedCritic"] and m["reward"] and m["reachGoal"] == "position"):
        raise ValueError("A potential control needs the full position critic")
    effective = dict(actor=group if group in ("MEAN", "NOW") else ("set" if e["enabled"] else "GFM"),
                     frames=history, velocity=vel, camera=perception["enabled"], supervision=e["supervision"],
                     T=m["reachModel"] or "off", online=m["online"],
                     critic_block="velocity" if group in ("V", "VR") else ("full" if e["privilegedCritic"] else "off"),
                     goal=m["reachGoal"], priv=e["privilegedCritic"], alpha=scales["margin_shaping"],
                     phi=(group if group in ALT else m["potential"]) if m["reward"] else "off",
                     approach=.25 if group in ("WEAK", "WEAK0") else .5)
    print(group, seed, effective, flush=True)
    return argv, run, effective, asset


def reward_time(group, state, times, goals, horizons, model):
    """Seconds from the reward path only. Reuse the full search grid without changing its labels."""
    import torch
    from modules.reachability import intercept_time
    if group == "NS":
        return times[:, 0].amin(-1)
    if group == "ONE":
        # One update of a time-to-arrival fixed point. Nearest sample on the 0.3 s grid.
        h0 = times[:, 0].amin(-1)
        k = (horizons[None] - h0[:, None]).abs().argmin(-1)
        return times.amin(-1).gather(1, k[:, None]).squeeze(1)
    if group == "AR":
        g = goals.flatten(1, 2)
        analytic = torch.maximum(model.analytic_estimate(state, g), model.lower_bound(state, g))
        best = horizons[None] - analytic.reshape_as(times).amin(-1)
        return intercept_time(best, horizons, model.limits.max_time)
    if group not in ("DIST", "DIST2", "FD"):
        raise ValueError(group)
    distance = (goals[:, 2 if group == "FD" else 0] - state[:, None, :3]).norm(dim=-1).amin(-1)
    return distance / (.4 if group == "DIST2" else .8)


def install(group):
    """Process-local interventions. Keep trained and evaluated actor computations identical."""
    import torch
    from modules.esra import ESRASelector, ESRA_LABEL
    from utils.margin_task import InterceptionMarginMixin as M
    if group in ALT:
        original_times = M._margin_times

        @torch.no_grad()
        def capture(self, model, state, origin, yaw, obj_pos, obj_quat, ids):
            if self.num_margin_tokens or self.margin_goal != "position":
                raise ValueError("Expected only privileged position queries")
            times, goals = original_times(self, model, state, origin, yaw, obj_pos, obj_quat, ids)
            if not hasattr(self, "_paper_seconds"):
                self._paper_seconds = torch.full_like(self.margin_priv_intercept, float("nan"))
            self._paper_seconds[ids] = reward_time(group, state, times, goals, self.margin_horizons, model)
            return times, goals

        def phi(self, env_ids=None):
            ids = self.margin_all_ids if env_ids is None else env_ids
            limit = self.margin_intercept_max_time
            p = 1. - self._paper_seconds[ids].clamp(0., limit) / limit
            return torch.where(self.lifted_object[ids], torch.ones_like(p), p)

        M._margin_times, M._margin_potential = capture, phi
    if group in ("V", "VR"):
        rows = M._esra_privileged_rows
        idx = [ESRA_LABEL[k] for k in ("table_vx", "table_vy", "table_yaw_rate")]

        def velocity_only(self, *args, **kwargs):
            full = rows(self, *args, **kwargs)
            result = torch.zeros_like(full)
            result[:, idx] = full[:, idx]
            return result

        M._esra_privileged_rows = velocity_only
    if group in ("NOW", "MEAN"):
        attend = ESRASelector._attend

        def pool(self, features, query_hidden, temperature):
            if group == "NOW":
                # Keep the raw EKF observation and the selector size, mask only its future keys.
                logits, _, _ = attend(self, features, query_hidden, temperature)
                first = torch.softmax(logits[:, :1] / temperature, dim=-1)
                a = torch.cat([first, torch.zeros_like(logits[:, 1:])], dim=1)
            else:
                logits = features.new_zeros(features.shape[:-1])
                a = torch.full_like(logits, 1. / (logits.shape[1] * logits.shape[2]))
            keys = self.token_mlp(features) + self.horizon_embedding[None, :, None, :]
            return logits, a, torch.einsum("bhc,bhcd->bd", a, self.value_mlp(keys))

        ESRASelector._attend = pool
    if group in ("WEAK", "WEAK0"):
        from utils import config
        load = config.load_cfg

        def weaker(file_path):
            cfg = load(file_path)
            cfg["reward"]["scales"]["approaching"] = .25
            return cfg

        config.load_cfg = weaker


def gpu_environment():
    # Isaac Gym loads libpython dynamically. Set the library path before the interpreter starts.
    lib = str(Path(sys.prefix) / "lib")
    if os.environ.get("LD_LIBRARY_PATH", "").split(":")[0] != lib:
        os.environ["LD_LIBRARY_PATH"] = lib + (":" + os.environ["LD_LIBRARY_PATH"]
                                               if os.environ.get("LD_LIBRARY_PATH") else "")
        os.execv(sys.executable, [sys.executable, "-Bu", str(Path(__file__).resolve()), *sys.argv[1:]])
    import isaacgym  # must precede torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train", "eval"))
    parser.add_argument("group", choices=[*GROUPS, "ALL"])
    parser.add_argument("seed", nargs="?", type=int, default=44)
    parser.add_argument("--smoke", action="store_true", help="90 envs, 24 steps, separate run")
    parser.add_argument("--hard", action="store_true", help="Level03-H evaluation only")
    parser.add_argument("--step", type=int, default=None, help="checkpoint, default 25000 or smoke 24")
    parser.add_argument("--dry-run", action="store_true")
    opts = parser.parse_args()
    if opts.group == "ALL" and opts.action != "check":
        parser.error("ALL is only for checking recipes")
    if opts.action != "eval" and (opts.hard or opts.step is not None):
        parser.error("--step and --hard are evaluation options")
    if opts.action != "check" and not opts.dry_run:
        gpu_environment()
    os.chdir(DQ)
    for group in (GROUPS if opts.group == "ALL" else [opts.group]):
        run = directory(group, opts.seed, opts.smoke)
        if opts.action == "eval":
            import eval_level03_multi as ev
            step = opts.step if opts.step is not None else (24 if opts.smoke else 25000)
            tag = ("hard" if opts.hard else "level03") + f"_{step}_e2026"
            args = ["--run_dir", str(run), "--checkpoint", str(step), "--seed", "2026",
                    "--episodes_per_object", "1" if opts.smoke else "100",
                    "--envs_per_object", "1" if opts.smoke else "20",
                    "--device", os.environ.get("RL_DEVICE", "cuda:0"),
                    "--output_dir", str(run/"eval"/tag)]
            if opts.hard:
                args += ["--level03_preset", "hard"]
            if opts.dry_run:
                args += ["--dry-run"]
            else:
                install(group)
                import measure
                measure.install(ev)
            ev.main(args)
            return
        argv, run, effective, asset = resolve(group, opts.seed, opts.smoke)
        if opts.group != "ALL":
            print("Base launcher arguments:", shlex.join(argv), flush=True)
            print("Run:", run, flush=True)
        if opts.action == "train" and not opts.dry_run:
            install(group)
            run.mkdir(parents=True, exist_ok=False)
            manifest = dict(group=group, training_seed=opts.seed, smoke=opts.smoke, controls=effective,
                            argv=argv, objects=list(asset["asset_multi"]),
                            script_sha256=hashlib.sha256((HERE/"run.py").read_bytes()).hexdigest(),
                            bank_sha256=hashlib.sha256(Path(asset["shapeBank"]).read_bytes()).hexdigest())
            (run/"itg_variant.json").write_text(json.dumps(manifest, indent=2)+"\n")
            sys.argv = ["train_multistate_DQ_teacher.py", *argv]
            runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
