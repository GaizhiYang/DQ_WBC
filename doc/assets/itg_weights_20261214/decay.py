"""Opt-in, fresh Compact D1 experiment. The standard launcher supplies all teacher arguments."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

START, END = 9600, 15360
INITIAL = {"approaching": 0.5, "base_approaching": 0.01}


def weights(step, final):
    if step <= START:
        return INITIAL.copy()
    if step >= END:
        return final.copy()
    fraction = (step - START) / (END - START)
    return {k: v + (final[k] - v) * fraction for k, v in INITIAL.items()}


def install(trainer, final):
    # The teacher multiplies each component by the live scale on every step.
    scales = trainer.env._env.reward_scales
    agent = trainer.agents
    original = agent.pre_interaction
    if any(scales[k] != v for k, v in {**INITIAL, "margin_shaping": 1.0}.items()):
        raise ValueError("Unexpected initial scales: " + str(scales))

    def scheduled(timestep, timesteps):
        original(timestep=timestep, timesteps=timesteps)
        current = weights(timestep + 1, final)
        scales.update(current)
        if (timestep + 1) % 240 == 0:
            for name, value in current.items():
                agent.writer.add_scalar("Tracking scale / " + name, value, timestep + 1)

    agent.pre_interaction = scheduled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Launch training. Default is a dry run.")
    parser.add_argument("--end-weight", type=float, choices=(0.05, 0.10, 0.50), default=0.05)
    parser.add_argument("--base-end", type=float, choices=(0.005, 0.01), default=0.01)
    parser.add_argument("--no-wandb", action="store_true")
    opts = parser.parse_args()
    final = dict(approaching=opts.end_weight, base_approaching=opts.base_end)
    seed = int(os.getenv("SEED", "44"))
    name = f"esra_pos_nosup_compact_decay_a{opts.end_weight:g}_b{opts.base_end:g}_multi30_s{seed}"
    env = dict(os.environ, OBJECTS="all", TIMESTEPS="120000", RUN_NAME=name, SEED=str(seed))
    env["LD_LIBRARY_PATH"] = os.environ.get("ITG_SHELL_LD_LIBRARY_PATH", "")
    # The repository default now uses the separate _rew experiment's reward mix.
    saved = "DQ_teacher/d1-piper-pick-multi-ekf/esra_pos_nosup_compact_multi30_s44/DQ_teacher_d1_piper.yaml"
    cmd = ["bash", "train_teacher_d1_piper_ekf.sh", "--dry-run", "--cfg_file", saved, "--esra",
           "--future_pose_horizons", "0.30", "0.60", "0.90", "--reach_model", "new:mlp",
           "--reach_online", "--reach_goal", "position", "--esra_privileged_critic",
           "--margin_reward", "--margin_keep_tracking", "--stop_after", "30000"]
    if opts.no_wandb:
        cmd.append("--no-wandb")
    output = subprocess.check_output(cmd, env=env, text=True)
    argv = shlex.split(output.split("Command: ", 1)[1])[2:]
    sys.path.insert(0, str(Path.cwd()))
    from utils import config
    args = config.get_params(argv)
    cfg = config.load_cfg(args.cfg_file)
    config.configure_teacher_experiment(cfg, args)
    config.apply_reward_options(cfg, args)
    margin = config.apply_margin_config(cfg, args)
    esra = config.apply_esra_config(cfg, args)
    if not (cfg["env"]["compactTeacherObs"] and margin["keepTracking"] and margin["reward"]
            and esra["enabled"] and not esra["supervision"] and esra["privilegedCritic"]
            and cfg["reward"]["approachShaping"] == "record"
            and cfg["reward"]["scales"]["grasp_base_height"] == .5
            and all(cfg["reward"]["scales"][k] == v for k, v in {**INITIAL, "margin_shaping": 1.0}.items())):
        raise ValueError("Compact ITG recipe changed. Check the baseline first.")
    run = Path(args.experiment_dir) / args.wandb_name
    schedule = dict(start=START, end=END, initial=INITIAL, final=final, kind="linear", step_origin=1)
    print("Teacher arguments", shlex.join(argv))
    print("Tracking schedule", json.dumps(schedule))
    print("Output", run.resolve())
    if not opts.train:
        print("Dry run only. Pass --train to launch.")
        return
    if run.exists():
        raise FileExistsError(f"Use a fresh output directory. Already exists: {run}")
    from train_multistate_DQ_teacher import get_trainer, finalize_teacher_logging
    from modules.reachability import save_reach_model
    trainer = get_trainer(argv=argv)
    install(trainer, final)
    (run / "tracking_schedule.json").write_text(json.dumps(schedule, indent=2) + "\n")
    try:
        trainer.train()
    finally:
        finalize_teacher_logging(trainer)
    raw = trainer.env._env
    learner = raw.margin_learner
    save_reach_model(run / "reach_model_final.pt", learner.target, {
        "gripper_body_index": raw.gripper_idx, "source": "online", "updates": learner.updates,
        "run": str(run), "robot_profile": trainer.teacher_config["env"]["robotProfile"]},
        state_names=raw.margin_state_names)
    trainer.agents.save(str(run / "checkpoints" / f"agent_{trainer.timesteps}.pt"))


if __name__ == "__main__":
    main()
