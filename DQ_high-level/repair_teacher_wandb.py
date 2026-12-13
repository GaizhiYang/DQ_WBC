#!/usr/bin/env python3
"""Repair an ended teacher W&B run from its original TensorBoard scalars.

Compare every (TensorBoard step, metric) against unsampled remote history, then
append only missing or different values to the same run. W&B's internal step
is independent of TensorBoard's global_step; iteration remains the chart axis.
No trainer configuration, event files, checkpoints, or media are uploaded.
"""

import argparse
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import tempfile
import time


def atomic_json(path, value):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent),
                                         prefix="." + path.name + ".", delete=False) as output:
            temporary = Path(output.name)
            json.dump(value, output, indent=2, ensure_ascii=False, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


@contextmanager
def repair_lock(run_dir):
    with (run_dir / ".wandb_repair.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another W&B repair already owns this training directory") from None
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def event_snapshot(run_dir):
    snapshot = {}
    for path in sorted(run_dir.glob("events.out.tfevents.*")):
        stat = path.stat()
        snapshot[path.name] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if not snapshot:
        raise ValueError("No TensorBoard event files found in --run_dir")
    return snapshot


def load_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    accumulator = EventAccumulator(str(run_dir), size_guidance={"scalars": 0},
                                   purge_orphaned_data=False)
    accumulator.Reload()
    scalars = {}
    for tag in accumulator.Tags()["scalars"]:
        for event in accumulator.Scalars(tag):
            scalars.setdefault(event.step, {})[tag] = event.value
    if not scalars:
        raise ValueError("TensorBoard contains no scalar metrics")
    for step, metrics in scalars.items():
        iteration = metrics.get("iteration")
        if iteration is None or not math.isfinite(iteration):
            raise ValueError("TensorBoard step %s has no finite iteration metric" % step)
        if "global_step" in metrics and metrics["global_step"] != step:
            raise ValueError("TensorBoard global_step metric disagrees with its event step")
    return scalars


def equivalent(left, right):
    if left == right:
        return True
    if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
        return False
    return ((math.isnan(left) and math.isnan(right)) or
            math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-8))


def read_remote(wandb, target, expected_name, tags, require_inactive=True):
    # New Api instances avoid cached run metadata after resume/finish.
    run = wandb.Api().run(target)
    if run.name != expected_name:
        raise ValueError("Remote run name %r differs from teacher_run.json name %r" %
                         (run.name, expected_name))
    if require_inactive and run.state == "running":
        raise RuntimeError("The target W&B run is running; stop its writer before repair")
    values = {}
    rows = 0
    # Do not supply keys: sparse native rows contain just one metric, so an
    # all-keys filter would discard them. scan_history is unsampled.
    for row in run.scan_history(page_size=1000):
        rows += 1
        step = row.get("global_step")
        if (not isinstance(step, (int, float)) or not math.isfinite(step) or
                int(step) != step):
            continue
        for tag in tags.intersection(row):
            # JSON null does not constitute a recorded scalar value.
            if row[tag] is not None:
                values[int(step), tag] = row[tag]
    return values, {"history_rows": rows, "state": run.state, "url": run.url}


def compare_scalars(local, remote):
    pending = {}
    missing = mismatched = matched = 0
    for step, metrics in sorted(local.items()):
        for tag, value in metrics.items():
            key = (step, tag)
            if key not in remote:
                missing += 1
            elif not equivalent(value, remote[key]):
                mismatched += 1
            else:
                matched += 1
                continue
            pending.setdefault(step, {})[tag] = value
    report = {"matched_scalar_values": matched, "missing_scalar_values": missing,
              "mismatched_scalar_values": mismatched, "steps_to_repair": len(pending),
              "first_step_to_repair": min(pending) if pending else None,
              "last_step_to_repair": max(pending) if pending else None}
    return pending, report


def repair(run_dir, run_id, project, entity, wandb=None, sleep=time.sleep,
           verify_attempts=5):
    """Repair and verify; injectable SDK/sleep keep tests fully offline."""
    run_dir = Path(run_dir).expanduser().resolve()
    if not run_dir.is_dir():
        raise ValueError("--run_dir is not a directory")
    if verify_attempts < 1:
        raise ValueError("verify_attempts must be positive")
    metadata = json.loads((run_dir / "teacher_run.json").read_text())
    arguments = metadata.get("arguments", {})
    expected_name = arguments.get("wandb_name")
    if not expected_name:
        raise ValueError("teacher_run.json must contain arguments.wandb_name")
    for key, requested in (("wandb_project", project), ("wandb_entity", entity)):
        if arguments.get(key) and arguments[key] != requested:
            raise ValueError("Requested target disagrees with teacher_run.json " + key)
    if wandb is None:
        import wandb

    target = "/".join((entity, project, run_id))
    audit_path = run_dir / "wandb_repair.json"
    with repair_lock(run_dir):
        state = {"run_id": run_id, "project": project, "entity": entity,
                 "run_name": expected_name, "source_directory": str(run_dir),
                 "method": "tensorboard_scalar_repair", "status": "auditing",
                 "started_at": time.time(), "uploaded_batches": 0}
        atomic_json(audit_path, state)
        try:
            snapshot = event_snapshot(run_dir)
            local = load_scalars(run_dir)
            tags = set().union(*(metrics.keys() for metrics in local.values()))
            state["source"] = {"events": snapshot, "scalar_tags": len(tags),
                               "steps": len(local),
                               "scalar_values": sum(map(len, local.values())),
                               "first_global_step": min(local),
                               "last_global_step": max(local),
                               "last_iteration": local[max(local)]["iteration"]}
            remote, info = read_remote(wandb, target, expected_name, tags)
            pending, before = compare_scalars(local, remote)
            state["before"] = dict(before, **info)
            state["status"] = "uploading" if pending else "verifying"
            atomic_json(audit_path, state)
            print("Audit: %d missing, %d different scalar values across %d steps" %
                  (before["missing_scalar_values"], before["mismatched_scalar_values"],
                   len(pending)), flush=True)
            if event_snapshot(run_dir) != snapshot:
                raise RuntimeError("TensorBoard changed during audit; repair only an ended trainer")
            if pending:
                # Do not pass name/config: preserve the original run metadata.
                run = wandb.init(id=run_id, project=project, entity=entity,
                                 resume="must", mode="online", dir=str(run_dir),
                                 sync_tensorboard=False,
                                 settings=wandb.Settings(disable_git=True, disable_code=True,
                                                         x_disable_stats=True))
                try:
                    run.define_metric("iteration")
                    run.define_metric("*", step_metric="iteration", step_sync=True)
                    for step, metrics in pending.items():
                        payload = dict(metrics, iteration=local[step]["iteration"],
                                       global_step=step)
                        # Never pass step=global_step: resumed W&B _step may
                        # already be far larger and would silently drop data.
                        run.log(payload)
                        state["uploaded_batches"] += 1
                except BaseException:
                    run.finish(exit_code=1)
                    raise
                run.finish()
                state["status"] = "verifying"
                atomic_json(audit_path, state)

            for attempt in range(1, verify_attempts + 1):
                # finish() has returned, but run-state indexing can lag behind
                # history visibility. Only the initial audit guards writers.
                remote, info = read_remote(wandb, target, expected_name, tags,
                                           require_inactive=False)
                remaining, after = compare_scalars(local, remote)
                state["after"] = dict(after, **info)
                state["verification_attempts"] = attempt
                state["updated_at"] = time.time()
                atomic_json(audit_path, state)
                if not remaining:
                    break
                if attempt < verify_attempts:
                    print("Waiting 10s for remote history visibility (%d values remain)" %
                          (after["missing_scalar_values"] + after["mismatched_scalar_values"]),
                          flush=True)
                    sleep(10)
            if remaining:
                raise RuntimeError("Remote verification failed; see wandb_repair.json")
            if event_snapshot(run_dir) != snapshot:
                raise RuntimeError("TensorBoard changed during repair; uploaded snapshot is not final")
            state.update(status="verified", finished_at=time.time())
            atomic_json(audit_path, state)
            print("Verified %d scalar values across %d TensorBoard steps: %s" %
                  (state["source"]["scalar_values"], len(local), info["url"]), flush=True)
            return state
        except BaseException as error:
            state.update(status="error", error=str(error), updated_at=time.time())
            atomic_json(audit_path, state)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--project", default="isaacgym")
    parser.add_argument("--entity", required=True)
    args = parser.parse_args(argv)
    repair(args.run_dir, args.run_id, args.project, args.entity)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
