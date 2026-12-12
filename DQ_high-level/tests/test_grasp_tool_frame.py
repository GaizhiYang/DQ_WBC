"""The interception search must use the TCP frame of the actor's candidates.

Until 2026-12-12, D1 replaced PredictPoint's Z1 correction (Rx_rot, Rz_rot) only
after the parent constructor had cached it for the search, so every 6D search
(--reach_goal pose) queried grasps 120 deg off the Piper candidates the actor
sees. The structural checks parse the sources and need neither torch nor Isaac
Gym; the numeric check runs both production paths at h = 0 when torch exists.
"""

import ast
import math
from pathlib import Path
import sys
import unittest

try:
    import torch
except ImportError:  # the structural checks below do not need it
    torch = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TOOL_FRAME = ("Rx_rot", "Rz_rot")
HOOK = "_configure_grasp_tool_frame"


def parse(path):
    return ast.parse((ROOT / path).read_text())


def class_node(module, name):
    return next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == name)


def method(cls, name):
    return next((node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name), None)


def dotted(node):
    """'self._init_margin' for a Name/Attribute chain, else None (no ast.unparse on Python 3.8)."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = dotted(node.value)
        return None if base is None else base + "." + node.attr
    return None


def assigned_self_attributes(function):
    """Names X of every self.X = ... (also augmented or annotated) inside a function."""
    names = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        else:
            continue
        for target in targets:
            for element in ast.walk(target):
                if (isinstance(element, ast.Attribute) and isinstance(element.value, ast.Name)
                        and element.value.id == "self"):
                    names.add(element.attr)
    return names


class ToolFrameOrderTests(unittest.TestCase):
    def test_the_tool_frame_is_final_before_anything_is_built_from_the_candidates(self):
        init = method(class_node(parse("envs/b1z1_pickmulti.py"), "B1Z1PickMulti"), "__init__")
        calls = [dotted(statement.value.func) for statement in init.body
                 if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)]
        order = ("PredictPoint.__init__", "self." + HOOK, "self._init_sgs", "self._init_tsil",
                 "self._init_margin")
        for name in order:
            self.assertEqual(calls.count(name), 1, name)
        positions = [calls.index(name) for name in order]
        self.assertEqual(positions, sorted(positions))

    def test_only_the_hook_replaces_the_tool_frame(self):
        hooks = {}
        for path in sorted((ROOT / "envs").glob("*.py")):
            for cls in (node for node in parse(path.relative_to(ROOT)).body if isinstance(node, ast.ClassDef)):
                for function in (node for node in cls.body if isinstance(node, ast.FunctionDef)):
                    written = assigned_self_attributes(function) & set(TOOL_FRAME)
                    if function.name == HOOK:
                        hooks[cls.name] = written
                    else:
                        self.assertFalse(written, "{}.{} in {} replaces the TCP frame outside {}".format(
                            cls.name, function.name, path.name, HOOK))
        self.assertEqual(hooks.get("D1PiperPickMulti"), set(TOOL_FRAME))
        self.assertEqual(hooks.get("B1Z1PickMulti"), set())  # Z1 keeps PredictPoint's pair

    def test_the_search_reads_the_live_correction_and_nothing_caches_it(self):
        module = parse("utils/margin_task.py")
        live = method(class_node(module, "InterceptionMarginMixin"), "margin_grasp_correction")
        self.assertIsNotNone(live)
        self.assertIn("property", [dotted(decorator) for decorator in live.decorator_list])
        read = {node.attr for node in ast.walk(live) if isinstance(node, ast.Attribute)}
        self.assertTrue(set(TOOL_FRAME) <= read)
        for path in [ROOT / "utils/margin_task.py"] + sorted((ROOT / "envs").glob("*.py")):
            for function in (node for node in ast.walk(parse(path.relative_to(ROOT)))
                             if isinstance(node, ast.FunctionDef)):
                self.assertNotIn("margin_grasp_correction", assigned_self_attributes(function),
                                 "{} caches the correction in {}".format(path.name, function.name))


def rpy_matrix(rpy):
    """decompose_pose_to_xyz_rpy(order='xyz') inverts R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    roll, pitch, yaw = rpy.unbind(-1)
    cr, sr, cp, sp, cy, sy = roll.cos(), roll.sin(), pitch.cos(), pitch.sin(), yaw.cos(), yaw.sin()
    return torch.stack([
        torch.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1),
        torch.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1),
        torch.stack([-sp, cp * sr, cp * cr], -1)], -2)


def d1_hook():
    """D1PiperPickMulti._configure_grasp_tool_frame as written, without importing Isaac Gym."""
    path = ROOT / "envs/d1_piper_pickmulti.py"
    node = method(class_node(ast.parse(path.read_text()), "D1PiperPickMulti"), HOOK)
    namespace = {"torch": torch}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), "exec"),
         namespace)
    return namespace[HOOK]


@unittest.skipIf(torch is None, "needs torch")
class SearchMatchesActorTests(unittest.TestCase):
    def test_d1_search_rotation_equals_the_actor_candidate_at_h0(self):
        from PredictPiontTransform.predictpoint_mul import PredictPoint
        from modules.reachability import grasp_rotations_world, quat_to_matrix
        from utils.d1_piper_robot import load_d1_piper_spec
        from utils.margin_task import InterceptionMarginMixin

        class Probe(InterceptionMarginMixin):
            pass

        probe = Probe()
        probe.device = "cpu"
        probe.robot_spec = load_d1_piper_spec()
        # PredictPoint's Z1 pair, then the D1 hook: the order of the env constructor.
        probe.Rx_rot = torch.tensor([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
        probe.Rz_rot = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        z1 = probe.margin_grasp_correction.clone()
        d1_hook()(probe)

        generator = torch.Generator().manual_seed(0)
        quats = torch.nn.functional.normalize(torch.randn(6, 4, generator=generator), dim=-1)  # xyzw
        grasp_in_object = torch.eye(4).repeat(6, 9, 1, 1)
        grasp_in_object[..., :3, :3] = quat_to_matrix(
            torch.nn.functional.normalize(torch.randn(6, 9, 4, generator=generator), dim=-1))
        grasp_in_object[..., :3, 3] = .1 * torch.randn(6, 9, 3, generator=generator)
        object_transform = torch.eye(4).repeat(6, 1, 1)
        object_transform[:, :3, :3] = quat_to_matrix(quats)
        object_transform[:, :3, 3] = torch.randn(6, 3, generator=generator)

        # Actor: PredictPoint.get_grasp_world composes object @ grasp, then the
        # decomposition applies the live TCP pair; the observation carries rpy.
        _, rpy = PredictPoint.decompose_pose_to_xyz_rpy(
            probe, (object_transform[:, None] @ grasp_in_object).contiguous(), order="xyz")
        actor = rpy_matrix(rpy)
        search = grasp_rotations_world(quats[:, None], grasp_in_object, probe.margin_grasp_correction)[:, 0]
        torch.testing.assert_close(search, actor, atol=1e-5, rtol=0)
        # Piper TCP: the candidate's +Z approach axis is kept.
        torch.testing.assert_close(search[..., 2], (object_transform[:, None, :3, :3]
                                                    @ grasp_in_object[..., :3, :3])[..., 2], atol=1e-5, rtol=0)

        # The Z1 copy the search kept before the fix: 120 deg off every candidate.
        stale = grasp_rotations_world(quats[:, None], grasp_in_object, z1)[:, 0]
        cosine = ((stale.transpose(-1, -2) @ actor).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
        torch.testing.assert_close(torch.acos(cosine.clamp(-1., 1.)),
                                   torch.full_like(cosine, 2 * math.pi / 3), atol=1e-4, rtol=0)


if __name__ == "__main__":
    unittest.main()
