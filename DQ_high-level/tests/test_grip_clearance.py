"""Level02 object clearance against raw collision vertices, without Isaac Gym."""
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from tools.shape_pointnet import triangles
from utils.config import load_cfg
from utils.conveyor import conveyor_objects
from utils.grip_clearance import build_collision_hulls, clearance


HIGH = Path(__file__).resolve().parents[1]


class GripClearanceTests(unittest.TestCase):
    def test_all_level02_objects_against_transformed_triangles(self):
        cfg = load_cfg(HIGH / "data/cfg/DQ_teacher_d1_piper_shapes.yaml")["env"]["asset"]
        objects = conveyor_objects(cfg["asset_multi"])
        hulls = build_collision_hulls(cfg, objects, "cpu")
        self.assertEqual(hulls.shape[:2], (45, 3))
        self.assertEqual(hulls.dtype, torch.float32)
        resting = torch.zeros(len(objects), 13)
        resting[:, 2] = torch.tensor([entry["height"] for entry in objects.values()])
        resting[:, 3:7] = torch.tensor([entry["orientation"] for entry in objects.values()])
        self.assertLess(clearance(resting, 0., hulls).abs().max().item(), .005)
        rng = np.random.default_rng(44)
        n = 45 * 2 + 13
        rotations = Rotation.random(n, random_state=rng)
        states = torch.zeros(n, 13)
        states[:, :3] = torch.tensor(rng.uniform(0, 1, (n, 3)))
        states[:, 3:7] = torch.tensor(rotations.as_quat())
        belt = torch.linspace(.3, .6, n)
        expected = np.empty(n)
        for i, (name, entry) in enumerate(objects.items()):
            path = HIGH / cfg["assetRoot"] / entry.get("urdf", f"obj_set/{name}/model.urdf")
            part = ET.parse(path).find("link/collision")
            mesh = part.find("geometry/mesh")
            vertices = triangles(path.parent / mesh.get("filename")).reshape(-1, 3)
            vertices *= np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            origin = part.find("origin")
            if origin is not None:
                vertices += np.fromstring(origin.get("xyz"), sep=" ")  # shipped offsets are translations
            for j in range(i, n, len(objects)):
                world = rotations[j].apply(vertices) + states[j, :3].numpy()
                expected[j] = world[:, 2].min() - belt[j].item()
        for count in (1, 45, n):
            actual = clearance(states[:count], belt[:count], hulls)
            np.testing.assert_allclose(actual.numpy(), expected[:count], atol=2e-7, rtol=0)

    def test_urdf_scale_rotation_and_nonzero_padding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tetra.obj").write_text(
                "v 0 1 0\nv 1 1 0\nv 0 2 0\nv 0 1 1\nf 1 2 3\nf 1 3 4\nf 2 3 4\nf 1 4 2\n")
            mesh = '<geometry><mesh filename="tetra.obj" scale="0.01 0.02 0.03"/></geometry>'
            first = f'<collision><origin xyz="0 0 0.04" rpy="{np.pi/2} 0 0"/>{mesh}</collision>'
            other = f'<collision><origin xyz="0 0 -0.05"/>{mesh}</collision>'
            for name, parts in (("one", first), ("two", first + other)):
                (root / f"{name}.urdf").write_text(f"<robot><link>{parts}</link></robot>")
            asset = {"assetRoot": str(root), "assetFileObj": "obj_set/"}
            objects = {"z": {"urdf": "one.urdf", "scale": .2}, "a": {"urdf": "two.urdf"}}
            hulls = build_collision_hulls(asset, objects, "cpu")
        self.assertGreater(hulls.size(-1), 4)
        states = torch.zeros(3, 13)
        states[:, 6] = 1.
        states[:, 2] = .5
        torch.testing.assert_close(clearance(states, torch.full((3,), .5), hulls),
                                   torch.tensor([.06, -.05, .06]))


if __name__ == "__main__":
    unittest.main()
