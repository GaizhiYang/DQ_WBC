"""Exercise incremental imports with real TensorBoard files and a fake W&B run."""
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from sync_teacher_wandb import (ScalarStream, exclusive_sync_lock, main,
                                process_identity, synchronize)


class FakeRun:
    url = "https://example.invalid/isaacgym/runs/test-run"
    entity = "test-entity"

    def __init__(self, step=0):
        self.step = step
        self.records = []
        self.definitions = []
        self.finished = []

    def log(self, data, step):
        if step < self.step:
            raise AssertionError("W&B would reject this stale history step")
        self.records.append((step, dict(data)))
        self.step = step + 1

    def define_metric(self, *args, **kwargs):
        self.definitions.append((args, kwargs))

    def finish(self, exit_code=0):
        self.finished.append(exit_code)


class TeacherWandbSyncTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name)
        self.writer = EventFileWriter(str(self.path))

    def tearDown(self):
        self.writer.close()
        self.directory.cleanup()

    def write(self, step, **metrics):
        for tag, value in metrics.items():
            self.writer.add_event(Event(wall_time=time.time(), step=step,
                                        summary=Summary(value=[Summary.Value(tag=tag, simple_value=value)])))
        self.writer.flush()

    def test_live_partial_batch_is_buffered_until_next_step(self):
        self.write(24, iteration=1., loss=.5)
        self.write(48, iteration=2.)
        stream, run = ScalarStream(self.path), FakeRun()
        stream.reload()
        self.assertEqual(stream.flush(run), [24])
        self.assertEqual(run.records, [(24, {"iteration": 1., "loss": .5})])
        self.write(48, loss=.25)
        self.write(72, iteration=3., loss=.125)
        stream.reload()
        self.assertEqual(stream.flush(run), [48])
        self.assertEqual(run.records[-1], (48, {"iteration": 2., "loss": .25}))
        self.assertEqual(stream.flush(run, final=True), [72])
        stream.reload()
        self.assertEqual(stream.flush(run, final=True), [])

    def test_process_exit_reloads_and_flushes_the_final_batch(self):
        self.write(24, iteration=1.)
        stream, run = ScalarStream(self.path), FakeRun()
        alive = iter([True, False])
        state = {}
        synchronize(run, stream, state, self.path / "wandb_sync.json",
                    is_alive=lambda: next(alive), poll_seconds=.01,
                    sleep=lambda seconds: self.write(24, loss=.5))
        self.assertEqual(run.records, [(24, {"iteration": 1., "loss": .5})])
        saved = json.loads((self.path / "wandb_sync.json").read_text())
        self.assertEqual(saved["last_uploaded_step"], 24)
        self.assertEqual(saved["status"], "finished")

    def test_once_resumes_from_sdk_cursor_and_preserves_original_metadata(self):
        for step in (24, 48, 72):
            self.write(step, iteration=step / 24., loss=step / 24.)
        metadata = {"arguments": {"wandb": False, "wandb_name": "original-teacher", "seed": 44}}
        metadata_path = self.path / "teacher_run.json"
        metadata_path.write_text(json.dumps(metadata))
        original = metadata_path.read_bytes()
        (self.path / "wandb_sync.json").write_text(json.dumps(
            {"run_id": "existing-id", "project": "isaacgym", "last_uploaded_step": 720}))
        # The server has only committed through 48, despite the stale JSON's 720.
        run, init_kwargs = FakeRun(step=49), {}

        def initialize(**kwargs):
            init_kwargs.update(kwargs)
            return run

        fake_wandb = SimpleNamespace(init=initialize, Settings=lambda **kwargs: kwargs)
        with patch.dict("sys.modules", {"wandb": fake_wandb}):
            self.assertEqual(main(["--run_dir", str(self.path), "--once"]), 0)
        self.assertEqual(run.records, [(72, {"iteration": 3., "loss": 3.})])
        self.assertEqual(run.finished, [0])
        self.assertEqual(metadata_path.read_bytes(), original)
        self.assertFalse(init_kwargs["config"]["teacher_arguments"]["wandb"])
        self.assertEqual(init_kwargs["config"]["log_source"], "tensorboard_import")
        self.assertEqual(init_kwargs["id"], "existing-id")
        self.assertEqual(init_kwargs["resume"], "allow")
        self.assertFalse(init_kwargs["sync_tensorboard"])
        self.assertEqual(init_kwargs["settings"],
                         {"disable_git": True, "disable_code": True, "x_disable_stats": True})
        saved = json.loads((self.path / "wandb_sync.json").read_text())
        self.assertEqual(saved["last_uploaded_step"], 72)
        self.assertEqual(saved["url"], run.url)

    def test_exclusive_lock_rejects_second_uploader_and_releases(self):
        with exclusive_sync_lock(self.path):
            with self.assertRaisesRegex(RuntimeError, "already owns"):
                with exclusive_sync_lock(self.path):
                    self.fail("A second uploader obtained the lock")
        with exclusive_sync_lock(self.path):
            pass

    def test_live_process_identity_and_dead_pid(self):
        self.assertIsNotNone(process_identity(os.getpid()))
        self.assertEqual(process_identity(os.getpid()), process_identity(os.getpid()))
        self.assertIsNone(process_identity(None))
        self.assertIsNone(process_identity(2147483647))


if __name__ == "__main__":
    unittest.main()
