"""Level02 Wide ablations. Use this entry for BOTH training and evaluation."""
import argparse
import os
from pathlib import Path
import runpy
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile

SCRIPT = Path(__file__).resolve()
HIGH = SCRIPT.parents[3] / "DQ_high-level"
# Gaussian slots kept before close. The post-close head is never ablated.
KEEP = {"no_pose": [6, 7, 8, 9], "no_pos": list(range(3, 10)),
        "no_rot": [0, 1, 2, 6, 7, 8, 9]}
VARIANTS = (*KEEP, "nearest", "current", "no_lock", "aligned_t")
V2_VARIANTS = {f"{key}_v2": key for key in VARIANTS}
ANGLE_BASELINES = ("wide", "wide_v1", "wide_v2", "t")


def install(variant):
    """Install only for the current process, before importing the teacher."""
    if variant == "aligned_t":
        from utils import esra_ppo
        from utils.hybrid_ppo import RolloutScaler

        class AlignedPPO(esra_ppo.ESRAPPO):
            def _update(self, timestep, timesteps):
                super()._update(timestep, timesteps)
                self._state_preprocessor.observe_rollout(self.memory.get_tensor_by_name("states"))

        esra_ppo.ESRAStateScaler = RolloutScaler
        esra_ppo.ESRAPPO = AlignedPPO
        return

    import torch
    from modules import hybrid_grasp as h

    class AblatedGrasp(h.HybridGraspMixin):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # A mismatched evaluator must fail strict checkpoint loading.
            self.register_buffer("ablation_" + variant, torch.tensor(1))
            if variant in ("no_pos", "no_pose"):
                self.hybrid_settings["positionLimit"] = 0.
            if variant in ("no_rot", "no_pose"):
                self.hybrid_settings["rotationLimitDeg"] = 0.
            if variant == "no_lock":
                self.hybrid_settings["lockDistance"] = 0.

        def _select(self, tokens, query, valid, mode, saved_choice):
            if variant == "current":
                valid = valid & (mode == self.post_mode)
            if variant == "nearest":
                # token_features: p(3), R(6), horizon(1), TCP-relative p(3).
                # During replay the original index is already in the action.
                near = (tokens[:, 0, :, 10:13].norm(dim=-1).argmin(1)
                        if saved_choice is None else saved_choice % self.grasp_count)
                mode = torch.where(mode == h.FREE, near + 1, mode)
            return super()._select(tokens, query, valid, mode, saved_choice)

        def act(self, inputs, role="policy"):
            controls, logp, info = super().act(inputs, role)
            if variant in KEEP:
                # Zero limits remove the physical effect. Marginalize the same
                # slots in both rollout and replay so they cannot change PPO ratios.
                keep = KEEP[variant]
                mu = info["mean"][:, keep]
                std = self.pre_log_std[keep].clamp(-20., 0.).exp()
                raw = info["packed"][:, 2:][:, keep].detach()
                lp = torch.distributions.Normal(mu, std, validate_args=False).log_prob(raw)
                info["log_c"] = torch.where(info["mode"] == self.post_mode,
                                            info["log_c"], lp.sum(1))
                logp = (info["log_d"] + info["log_c"])[:, None]
            return controls, logp, info

    h.HybridGraspMixin = AblatedGrasp


def angles(run, variant, dry_run):
    """Repeat the archived 9-object protocol in an isolated results directory."""
    root = HIGH.parent
    source = root / "doc/assets/shapes26_hard_20261219"
    if not dry_run and not (run / "checkpoints/agent_30000.pt").is_file():
        raise FileNotFoundError(run / "checkpoints/agent_30000.pt")
    work = run / "angles_preview" if dry_run else Path(tempfile.mkdtemp(prefix="angles_", dir=run))
    names = ("sugar_box,plastic_banana,power_drill,pitcher,blue_tea_box,lipton_tea,"
             "book_holder_3,phillips_screwdriver,clear_box")
    print("Results:", work, flush=True)
    for mode, yaw, offset in (("front", 0, 0), ("left", 12, 0), ("right", -12, 0), ("offset", 0, 15)):
        cmd = [sys.executable, "-Bu", str(SCRIPT), "_launch", variant,
               str(source / "sweep.py"), "--run_dir", str(run), "--checkpoint", "30000",
               "--motion_level", "Level02", "--seed", "33101", "--objects", names,
               "--envs_per_object", "144", "--episodes_per_object", "144",
               "--device", os.environ.get("RL_DEVICE", "cuda:0"), "--output_dir", str(work / mode)]
        print(mode, yaw, offset, shlex.join(cmd), flush=True)
        if dry_run:
            continue
        env = dict(os.environ, SWEEP=mode, HEADING=str(yaw), OFFSET=str(offset), WANDB_MODE="disabled")
        log = work / (mode + ".log")
        with log.open("w") as out:
            subprocess.run(cmd, cwd=root, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
        warnings = ("overflow", "out of memory", "illegal memory", "dropped contacts",
                    "buffer too small", "lost contacts", "increase the buffer", "cuda error", "physx error")
        if any(w in log.read_text().lower() for w in warnings):
            raise RuntimeError(f"Check simulation warnings in {log}")
    if not dry_run:
        reduce_angles(source, work)


def reduce_angles(source, work):
    # The existing reducers write beside their own source. Keep the original CSVs intact.
    for script in ("extract.py", "stats.py"):
        shutil.copy2(source / script, work)
    subprocess.run([sys.executable, "-B", "extract.py", "front", "left", "right", "offset"],
                   cwd=work, check=True)
    subprocess.run([sys.executable, "-B", "-c", "import stats as s; "
                    "s.combine({m:s.read(s.G/(m+'.csv.gz')) for m in s.TRIALS})"], cwd=work, check=True)
    print((work / "rotate90.csv").read_text())


def summarize(root):
    import csv, json, statistics
    from collections import Counter
    from datetime import datetime
    from pathlib import Path

    hard = ['sugar_box', 'lipton_tea', 'phillips_screwdriver', 'plastic_banana', 'power_drill', 'pitcher']
    results = {}
    def rate(rows, key='success'):
        return 100 * sum(r[key] == 'True' for r in rows) / len(rows)

    for run in sorted(root.glob('d1-piper-pick-shapes26-*/*_level02_shapes26_s*')):
        for f in sorted(run.glob('eval/level02_agent_30000_seed2026_*/episodes.csv'), reverse=True):
            meta = json.loads(f.with_name('summary.json').read_text())
            if meta['checkpoint_step'] != 30000 or meta['environment']['task_level'] != 'Level02':
                continue
            s = meta['settings']
            if (s['seed'], s['episodes_per_object'], s['envs_per_object']) != (2026, 100, 20):
                continue
            with f.open() as stream:
                rows = list(csv.DictReader(stream))
            counts = Counter(r['object'] for r in rows)
            if len(counts) != 26 or set(counts.values()) != {100} or not set(hard) <= counts.keys():
                continue
            difficult = [r for r in rows if r['object'] in hard]
            other = [r for r in rows if r['object'] not in hard]
            out = {'全部': rate(rows), '难6': rate(difficult), '其余20': rate(other),
                   '难6近距闭爪': rate(difficult, 'closure_found'), '难6抬起': rate(difficult, 'ever_lifted')}
            for obj in hard + sorted(set(counts) - set(hard)):
                out[obj] = rate([r for r in rows if r['object'] == obj])
            results[run.name] = out, str(f)
            break

    if not results:
        raise SystemExit('没有找到完整的 30k 标准评估，请先完成训练并执行 bash DQ_high-level/level02.sh eval。')
    dest = Path('level02_shapes26_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '.csv')
    with dest.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        keys = list(next(iter(results.values()))[0])
        writer.writerow(['实验', *keys, '来源'])
        print('实验', *keys[:5])
        for name, (out, src) in results.items():
            values = [round(out[k], 2) for k in keys]
            writer.writerow([name, *values, src])
            print(name, *values[:5])
    print(dest)
    for key in keys[:3]:
        diff = []
        for seed in (44, 45, 46):
            w, t = [results.get(f'{p}_current_time_level02_shapes26_s{seed}') for p in ('hybrid_wide', 'esra_aligned')]
            if w and t:
                diff.append(w[0][key] - t[0][key])
        if len(diff) == 3:
            print(f'{key} W 减 aligned_t，44/45/46 分别为 {[round(x, 2) for x in diff]}，'
                  f'平均 {statistics.mean(diff):+.2f} ± {statistics.stdev(diff):.2f} 个百分点')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "eval", "angles", "summarize"))
    parser.add_argument("variant", nargs="?", choices=(*VARIANTS, *V2_VARIANTS, *ANGLE_BASELINES))
    parser.add_argument("--seed", type=int, default=44, help="training seed / run selector")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--eval-seed", type=int, default=2026)
    parser.add_argument("--envs-per-object", type=int, default=20)
    parser.add_argument("--episodes-per-object", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    a = parser.parse_args()
    if a.action == "summarize":
        return summarize(HIGH / "DQ_teacher")
    if not a.variant:
        parser.error("Choose a variant")
    if a.variant in ANGLE_BASELINES and a.action != "angles":
        parser.error(f"Use the regular shell launchers for training and evaluating {a.variant}")
    # The bank determines the run directory. The same ablation must be installed
    # during training, evaluation and angle sweeps for either version.
    variant = V2_VARIANTS.get(a.variant, a.variant)
    prefix = {"aligned_t": "esra_aligned", "aligned_t_v2": "esra_aligned_v2",
              "wide": "hybrid_wide", "wide_v1": "hybrid_wide_v1",
              "wide_v2": "hybrid_wide_v2", "t": "esra"}.get(a.variant, f"hybrid_wide_{a.variant}")
    name = f"{prefix}_current_time_level02_shapes26_s{a.seed}"
    os.chdir(HIGH)
    parent = os.environ.get("EXPERIMENT_DIR") or "DQ_teacher/d1-piper-pick-shapes26-ekf"
    run = Path(parent) / name
    print(f"Variant = {a.variant}    run = {run}", flush=True)
    # Isaac Gym needs the environment's shared libraries before Python starts.
    paths = [sysconfig.get_paths()["purelib"] + "/torch/lib", sys.prefix + "/lib",
             os.environ.get("LD_LIBRARY_PATH", "")]
    os.environ["LD_LIBRARY_PATH"] = ":".join(filter(None, paths))
    if a.action == "angles":
        if a.steps != 30000:
            parser.error("The angle protocol uses checkpoint 30000")
        return angles(run.resolve(), variant, a.dry_run)
    if a.action == "train":
        # Reuse the production launcher's complete defaults and option ordering.
        flags = ("--motion_level Level02 --esra --future_pose_horizons 0.30 0.60 0.90 "
                 "--reach_model new:mlp --reach_online --reach_goal position "
                 "--esra_privileged_critic --margin_reward --margin_potential current_time "
                 "--hybrid_grasp wide --esra_checkpoint_tokens --stop_after").split()
        flags.append(str(a.steps))
        if a.variant in V2_VARIANTS:
            flags.extend(["--shape_bank", "data/asset/d1_shapes/inputs_v2.npz"])
        if variant == "aligned_t":
            flags[flags.index("wide")] = "off"
        if a.no_wandb:
            flags.append("--no-wandb")
        env = dict(os.environ, OBJECTS="shapes26", SEED=str(a.seed), RUN_NAME=name,
                   TIMESTEPS="120000", PYTHON_BIN=sys.executable)
        cmd = subprocess.check_output(["bash", "train_teacher_d1_piper_ekf.sh", "--dry-run", *flags],
                                      env=env, text=True)
        argv = shlex.split(cmd.split("Command: ")[-1])[1:]
        if not argv or argv[0] != "train_multistate_DQ_teacher.py":
            raise RuntimeError("Unexpected teacher launcher output")
        if not a.dry_run:
            if run.exists():
                parser.error(f"{run} exists. Use a fresh EXPERIMENT_DIR or seed.")
            run.mkdir(parents=True)
            shutil.copy2(SCRIPT, run / "ablation.py")
    else:
        argv = ["eval_level03_multi.py", "--run_dir", str(run), "--motion_level", "Level02",
                "--checkpoint", str(a.steps), "--seed", str(a.eval_seed),
                "--envs_per_object", str(a.envs_per_object),
                "--episodes_per_object", str(a.episodes_per_object),
                "--device", os.environ.get("RL_DEVICE", "cuda:0")]
    print(shlex.join(argv), flush=True)
    if a.dry_run:
        return
    os.execv(sys.executable, [sys.executable, "-u", str(SCRIPT),
                              "_launch", variant, *argv])


if __name__ == "__main__":
    if sys.argv[1:2] == ["_launch"]:
        sys.path.insert(0, str(HIGH))
        from isaacgym import gymapi  # noqa: F401  import before torch
        if sys.argv[2] in VARIANTS:
            install(sys.argv[2])
        sys.argv = sys.argv[3:]
        runpy.run_path(sys.argv[0], run_name="__main__")
    else:
        main()
