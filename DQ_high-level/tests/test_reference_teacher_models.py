"""Compare the port with the user's original DQ-Net source, without Isaac Gym.

Set DQNET_REFERENCE_ROOT to another checkout when the reference is not at its
original local path. These source-oracle checks skip when it is unavailable.
"""

import ast
import importlib.util
import os
from pathlib import Path
import unittest

import torch
import torch.nn as nn
from skrl.models.torch import Model, GaussianMixin, DeterministicMixin


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(os.environ.get("DQNET_REFERENCE_ROOT", "/root/gpufree-data/DQ_WBC"))


def load_teacher_models(root):
    """Execute only the real model classes, avoiding the simulator entry point."""
    selector_path = root / "modules/predictattention.py"
    spec = importlib.util.spec_from_file_location("reference_test_selector", selector_path)
    selector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(selector)
    source = root / "train_multistate_DQ_teacher.py"
    names = {"Policy", "Value", "stacked_history_frames", "margin_token_slice", "margin_tokens_from"}
    nodes = [node for node in ast.parse(source.read_text()).body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    namespace = dict(torch=torch, nn=nn, Model=Model, GaussianMixin=GaussianMixin,
                     DeterministicMixin=DeterministicMixin,
                     PredictAttentionSelector=selector.PredictAttentionSelector,
                     cprint=lambda *a, **kw: None)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    return namespace["Policy"], namespace["Value"]


def resolved_ppo_literals(source, reference_baseline=False):
    """Evaluate the actual PPO configuration block with harmless class tokens."""
    tree = ast.parse(source.read_text())
    trainer = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                   and node.name == "get_trainer")
    nodes = []
    for node in trainer.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        # Inspect the subscript base without requiring Python 3.9's ast.unparse.
        base = node.targets[0]
        while isinstance(base, ast.Subscript):
            base = base.value
        if isinstance(node.targets[0], ast.Subscript) and isinstance(base, ast.Name) and base.id == "cfg_ppo":
            nodes.append(node)
    from types import SimpleNamespace
    namespace = {
        "cfg_ppo": {"experiment": {}},
        "cfg": {"env": {"referenceBaseline": reference_baseline, "tsil": {"enabled": False}}},
        "args": SimpleNamespace(gae_lambda=None, value_clip=None, experiment_dir="runs",
                                wandb_name="test", wandb=False),
        "env": SimpleNamespace(observation_space=1283), "device": "cpu",
        "KLAdaptiveRL": "KLAdaptiveRL", "RunningStandardScaler": "RunningStandardScaler",
        "deepcopy": __import__("copy").deepcopy,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    return namespace["cfg_ppo"]


@unittest.skipUnless((REFERENCE / "DQ_high-level/train_multistate_DQ_teacher.py").is_file(),
                     "DQ-Net reference checkout is not available")
class ReferenceTeacherParityTests(unittest.TestCase):
    def test_legacy_single_frame_actor_and_critic_match_reference_initialization_forward_and_gradients(self):
        reference = load_teacher_models(REFERENCE / "DQ_high-level")
        current = load_teacher_models(ROOT)
        for model_index in (0, 1):
            for state_width in (40, 70):
                with self.subTest(model=model_index, state_width=state_width):
                    width = 1024 + state_width + 180 + 9
                    args = (width, 9, "cpu", 1024, 128, None, None, None)
                    torch.manual_seed(44)
                    expected = reference[model_index](*args)
                    torch.manual_seed(44)
                    actual = current[model_index](*args)
                    self.assertEqual(set(expected.state_dict()), set(actual.state_dict()))
                    for key, value in expected.state_dict().items():
                        torch.testing.assert_close(actual.state_dict()[key], value, rtol=0, atol=0)
                    states = torch.randn(3, width)
                    ref_output = expected.compute({"states": states}, "policy" if model_index == 0 else "value")[0]
                    output = actual.compute({"states": states}, "policy" if model_index == 0 else "value")[0]
                    torch.testing.assert_close(output, ref_output, rtol=0, atol=0)
                    output.square().mean().backward()
                    ref_output.square().mean().backward()
                    for name, parameter in expected.named_parameters():
                        actual_parameter = dict(actual.named_parameters())[name]
                        if parameter.grad is None:
                            self.assertIsNone(actual_parameter.grad)
                        else:
                            torch.testing.assert_close(actual_parameter.grad, parameter.grad, rtol=0, atol=0)

    def test_reference_profile_preserves_all_explicit_ppo_hyperparameters(self):
        expected = resolved_ppo_literals(REFERENCE / "DQ_high-level/train_multistate_DQ_teacher.py")
        actual = resolved_ppo_literals(ROOT / "train_multistate_DQ_teacher.py", reference_baseline=True)
        for key, value in expected.items():
            if key == "experiment":
                for name, setting in value.items():
                    self.assertEqual(actual[key][name], setting, name)
            else:
                self.assertEqual(actual[key], value, key)
        ordinary = resolved_ppo_literals(ROOT / "train_multistate_DQ_teacher.py")
        self.assertEqual(ordinary["experiment"]["write_interval"], 240)


if __name__ == "__main__":
    unittest.main()
