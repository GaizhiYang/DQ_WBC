"""Offline regression tests for repairing sparse native W&B history."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from repair_teacher_wandb import compare_scalars, read_remote, repair, repair_lock


class FakeWandb:
    def __init__(self, rows=(), name="teacher", state="crashed", visible=True):
        self.rows = list(rows)
        self.name = name
        self.state = state
        self.visible = visible
        self.init_calls = []
        self.logged = []
        self.definitions = []
        self.scan_calls = 0
        self.finished = []

    def Api(self):
        return SimpleNamespace(run=self.remote_run)

    def remote_run(self, target):
        self.target = target
        return SimpleNamespace(name=self.name, state=self.state,
                               url="https://example.invalid/" + target,
                               scan_history=self.scan_history)

    def scan_history(self, page_size):
        # Deliberately reject a keys argument, matching sparse-row hazards.
        self.scan_calls += 1
        return iter(self.rows)

    def Settings(self, **kwargs):
        return kwargs

    def init(self, **kwargs):
        self.init_calls.append(kwargs)
        self.step = max((r.get("_step", -1) for r in self.rows), default=-1) + 1
        return self

    def define_metric(self, *args, **kwargs):
        self.definitions.append((args, kwargs))

    def log(self, payload):
        # Deliberately reject explicit step=, which would lose old TB steps.
        self.logged.append(dict(payload))
        if self.visible:
            self.rows.append(dict(payload, _step=self.step))
        self.step += 1

    def finish(self, exit_code=0):
        self.finished.append(exit_code)
        self.state = "finished" if exit_code == 0 else "failed"


class RepairTeacherWandbTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name)
        self.metadata_path = self.path / "teacher_run.json"
        self.metadata_path.write_text(json.dumps({"arguments": {
            "wandb": True, "wandb_name": "teacher", "wandb_project": "isaacgym"}}))
        self.original_metadata = self.metadata_path.read_bytes()
        self.event_path = self.path / "events.out.tfevents.synthetic"
        self.event_path.write_text("unaltered event source")
        self.local = {2520: {"iteration": 105., "loss": .4, "success": .6},
                      2544: {"iteration": 106., "loss": .3, "success": .7},
                      2568: {"iteration": 107., "loss": .2, "success": .8}}

    def tearDown(self):
        self.directory.cleanup()

    def execute(self, fake, **kwargs):
        with patch("repair_teacher_wandb.load_scalars", return_value=self.local):
            return repair(self.path, "original-id", "isaacgym", "entity",
                          wandb=fake, **kwargs)

    def native_rows(self):
        return [{"_step": 14700, "global_step": 2520, "iteration": 105., "loss": .4},
                {"_step": 14701, "global_step": 2520, "iteration": 105., "success": .6},
                {"_step": 14702, "global_step": 2544, "iteration": 106., "loss": .3}]

    def test_sparse_partial_iteration_internal_steps_and_idempotent_rerun(self):
        fake = FakeWandb(self.native_rows())
        state = self.execute(fake)
        self.assertEqual(fake.logged, [
            {"success": .7, "iteration": 106., "global_step": 2544},
            {"iteration": 107., "loss": .2, "success": .8, "global_step": 2568}])
        self.assertEqual(state["before"]["missing_scalar_values"], 4)
        self.assertEqual(state["after"]["matched_scalar_values"], 9)
        self.assertEqual(state["status"], "verified")
        self.assertEqual(fake.init_calls[0]["id"], "original-id")
        self.assertEqual(fake.init_calls[0]["resume"], "must")
        self.assertEqual(fake.init_calls[0]["mode"], "online")
        self.assertFalse(fake.init_calls[0]["sync_tensorboard"])
        self.assertNotIn("name", fake.init_calls[0])
        self.assertNotIn("config", fake.init_calls[0])
        self.assertEqual(self.metadata_path.read_bytes(), self.original_metadata)
        self.assertEqual(self.event_path.read_text(), "unaltered event source")
        rerun = self.execute(fake)
        self.assertEqual(rerun["uploaded_batches"], 0)
        self.assertEqual(len(fake.init_calls), 1)
        self.assertEqual(len(fake.logged), 2)
        self.assertEqual(fake.scan_calls, 4)

    def test_last_remote_value_wins_and_precision_is_tolerated(self):
        fake = FakeWandb([{"global_step": 2520, "loss": .9},
                          {"global_step": 2520, "loss": .40000001},
                          {"global_step": 2520, "success": None}])
        remote, _ = read_remote(fake, "entity/isaacgym/original-id", "teacher",
                                {"loss", "success", "iteration"})
        pending, report = compare_scalars(self.local, remote)
        self.assertNotIn("loss", pending[2520])
        self.assertEqual(report["matched_scalar_values"], 1)
        self.assertEqual(report["missing_scalar_values"], 8)
        fake.rows.append({"global_step": 2520, "loss": .8})
        remote, _ = read_remote(fake, "target", "teacher", {"loss"})
        _, report = compare_scalars(self.local, remote)
        self.assertEqual(report["mismatched_scalar_values"], 1)

    def test_wrong_name_and_running_target_are_rejected_before_init(self):
        for fake, message in ((FakeWandb(name="another"), "differs"),
                              (FakeWandb(state="running"), "running")):
            with self.subTest(message=message):
                with self.assertRaisesRegex((ValueError, RuntimeError), message):
                    self.execute(fake)
                self.assertFalse(fake.init_calls)
                self.assertEqual(json.loads((self.path / "wandb_repair.json").read_text())
                                 ["status"], "error")

    def test_failed_remote_verification_is_not_reported_as_success(self):
        fake = FakeWandb(self.native_rows(), visible=False)
        waits = []
        with self.assertRaisesRegex(RuntimeError, "verification failed"):
            self.execute(fake, verify_attempts=3, sleep=waits.append)
        self.assertEqual(waits, [10, 10])
        state = json.loads((self.path / "wandb_repair.json").read_text())
        self.assertEqual(state["status"], "error")
        self.assertEqual(state["verification_attempts"], 3)
        self.assertEqual(state["after"]["missing_scalar_values"], 4)

    def test_verification_tolerates_our_finish_state_indexing_delay(self):
        fake = FakeWandb(self.native_rows())

        def finish(exit_code=0):
            fake.finished.append(exit_code)
            fake.state = "running"

        fake.finish = finish
        state = self.execute(fake)
        self.assertEqual(state["status"], "verified")
        self.assertEqual(state["after"]["missing_scalar_values"], 0)

    def test_source_change_during_audit_prevents_upload(self):
        fake = FakeWandb(self.native_rows())
        scan = fake.scan_history

        def mutate_source(page_size):
            self.event_path.write_text("changed while trainer still writes")
            return scan(page_size)

        fake.scan_history = mutate_source
        with self.assertRaisesRegex(RuntimeError, "changed during audit"):
            self.execute(fake)
        self.assertFalse(fake.init_calls)

    def test_exclusive_lock_rejects_duplicate_repair(self):
        with repair_lock(self.path):
            with self.assertRaisesRegex(RuntimeError, "already owns"):
                with repair_lock(self.path):
                    self.fail("duplicate repair acquired the lock")
        with repair_lock(self.path):
            pass


if __name__ == "__main__":
    unittest.main()
