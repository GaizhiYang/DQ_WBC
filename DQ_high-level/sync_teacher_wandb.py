#!/usr/bin/env python3
"""Upload an existing teacher TensorBoard run without changing its trainer.

For a running trainer, use --train_pid PID; the latest TensorBoard step stays
buffered until the next step appears, so a partially written metric batch is
never committed early. When that process exits, the final batch is flushed.
For a completed run, use --once without --train_pid to upload all written data.
This process uses CPU-only TensorBoard readers and does not import torch.
"""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import tempfile
import time
import uuid


def atomic_json(path, value):
    path = Path(path)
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
def exclusive_sync_lock(run_dir):
    with (Path(run_dir) / ".wandb_sync.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another W&B synchronizer already owns this training directory") from None
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def process_identity(pid):
    """Return Linux process start ticks, or None for exited/zombie processes."""
    if pid is None:
        return None
    try:
        # comm may contain spaces or ')'; the final ') ' terminates field 2.
        fields = Path("/proc/%d/stat" % pid).read_text().rsplit(") ", 1)[1].split()
        return None if fields[0] in ("Z", "X") else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


class ScalarStream:
    """Incrementally group scalar records by their original TensorBoard step."""

    def __init__(self, run_dir, uploaded_step=-1):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        self.accumulator = EventAccumulator(str(run_dir), size_guidance={"scalars": 0},
                                            purge_orphaned_data=False)
        self.uploaded_step = int(uploaded_step)
        self.offsets = {}
        self.pending = {}
        self.max_step = self.uploaded_step

    def reload(self):
        self.accumulator.Reload()
        for tag in self.accumulator.Tags()["scalars"]:
            events = self.accumulator.Scalars(tag)
            offset = self.offsets.get(tag, 0)
            if len(events) < offset:
                raise RuntimeError("TensorBoard scalar history unexpectedly shrank: " + tag)
            for event in events[offset:]:
                if event.step > self.uploaded_step:
                    self.pending.setdefault(event.step, {})[tag] = event.value
                    self.max_step = max(self.max_step, event.step)
            self.offsets[tag] = len(events)

    def flush(self, run, final=False):
        """Publish complete groups; preserve the exact recorded iteration value."""
        sent = []
        for step in sorted(self.pending):
            if not final and step >= self.max_step:
                break
            metrics = self.pending[step]
            run.log(metrics, step=step)
            del self.pending[step]
            self.uploaded_step = step
            sent.append(step)
        return sent


def synchronize(run, stream, state, state_path, is_alive, poll_seconds=10., once=False,
                stop_requested=lambda: False, sleep=time.sleep):
    """Drive the reader; injectable lifecycle functions keep CPU tests offline."""
    while True:
        # Check before Reload: if the trainer exits while we read, one more pass
        # must collect its shutdown flush before committing the final batch.
        alive = is_alive()
        stream.reload()
        sent = stream.flush(run, final=not alive)
        state.update(last_uploaded_step=stream.uploaded_step,
                     last_seen_step=stream.max_step, updated_at=time.time(),
                     train_running=alive, status="running")
        if sent:
            print("Uploaded TensorBoard steps %d..%d (%d batches)" %
                  (sent[0], sent[-1], len(sent)), flush=True)
        atomic_json(state_path, state)
        if not alive or once or stop_requested():
            # A one-shot snapshot of a live writer deliberately leaves its
            # newest step buffered. A resumed synchronizer will reread it.
            state["status"] = "snapshot" if alive else "finished"
            atomic_json(state_path, state)
            return
        sleep(poll_seconds)


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--train_pid", type=int,
                        help="Trainer PID, required unless --once is used")
    parser.add_argument("--project", default="isaacgym")
    parser.add_argument("--entity")
    parser.add_argument("--poll_seconds", type=float, default=10.)
    parser.add_argument("--once", action="store_true",
                        help="Upload a completed run once; no trainer PID is required")
    return parser


def main(argv=None):
    parser = get_parser()
    args = parser.parse_args(argv)
    if not args.once and args.train_pid is None:
        parser.error("--train_pid is required for continuous synchronization")
    if args.train_pid is not None and args.train_pid <= 0:
        parser.error("--train_pid must be positive")
    if not (0. < args.poll_seconds < float("inf")):
        parser.error("--poll_seconds must be finite and positive")
    run_dir = args.run_dir.expanduser().resolve()
    if not run_dir.is_dir():
        parser.error("--run_dir is not a directory")
    if not list(run_dir.glob("events.out.tfevents.*")):
        parser.error("No TensorBoard event file exists in --run_dir")
    state_path = run_dir / "wandb_sync.json"
    with exclusive_sync_lock(run_dir):
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        if state.get("project", args.project) != args.project:
            raise ValueError("Existing wandb_sync.json belongs to a different project")
        if args.entity and state.get("entity") and state["entity"] != args.entity:
            raise ValueError("Existing wandb_sync.json belongs to a different entity")
        metadata_path = run_dir / "teacher_run.json"
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        arguments = metadata.get("arguments", {})
        if arguments.get("wandb", False):
            raise ValueError("The teacher already enabled W&B; do not attach a second uploader")
        start_time = process_identity(args.train_pid)
        # If this PID was already captured for this run, retain its identity;
        # a recycled PID must not prolong synchronization of a finished trainer.
        if state.get("train_pid") == args.train_pid and state.get("train_start_ticks") is not None:
            start_time = state["train_start_ticks"]
        state.update(run_id=state.get("run_id") or uuid.uuid4().hex[:8],
                     project=args.project, run_name=arguments.get("wandb_name", run_dir.name),
                     train_pid=args.train_pid, train_start_ticks=start_time,
                     method="tensorboard_scalar_sidecar", status="initializing",
                     updated_at=time.time())
        atomic_json(state_path, state)
        import wandb
        run = wandb.init(
            project=args.project, entity=args.entity or state.get("entity"),
            id=state["run_id"], name=state["run_name"], resume="allow", dir=str(run_dir),
            sync_tensorboard=False,
            settings=wandb.Settings(disable_git=True, disable_code=True, x_disable_stats=True),
            config={"teacher_arguments": arguments, "log_source": "tensorboard_import",
                    "teacher_log_sync": {"method": "tensorboard_scalar_sidecar",
                                         "source_directory": str(run_dir)}})
        interrupted = [False]
        previous_handlers = {}
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[sig] = signal.signal(sig, lambda signum, frame: interrupted.__setitem__(0, True))
        try:
            run.define_metric("iteration")
            run.define_metric("*", step_metric="iteration", step_sync=True)
            # The server-restored SDK cursor wins over local state. A crash can
            # leave the JSON ahead of records actually committed remotely.
            uploaded_step = int(run.step) - 1
            state.update(url=run.url, entity=run.entity, last_uploaded_step=uploaded_step,
                         status="running")
            atomic_json(state_path, state)
            print("W&B run: " + str(run.url), flush=True)
            stream = ScalarStream(run_dir, uploaded_step=uploaded_step)
            alive = lambda: start_time is not None and process_identity(args.train_pid) == start_time
            synchronize(run, stream, state, state_path, alive, args.poll_seconds,
                        args.once, stop_requested=lambda: interrupted[0])
            run.finish()
            state.update(status="finished" if not alive() else "snapshot", updated_at=time.time())
            atomic_json(state_path, state)
        except BaseException:
            state.update(status="error", updated_at=time.time())
            atomic_json(state_path, state)
            run.finish(exit_code=1)
            raise
        finally:
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
