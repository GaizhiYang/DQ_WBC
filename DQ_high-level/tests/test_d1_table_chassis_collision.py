"""Regressions for omitted D1 end-panel/connector contacts, without Isaac Gym."""

from collections import Counter
import math
from pathlib import Path
import tempfile
from types import MethodType, SimpleNamespace
import unittest
import xml.etree.ElementTree as ET

import torch

from utils.table_collision import read_chassis_boxes, table_chassis_contact
from test_sgs_env import source_method, quat_apply, quat_mul, quat_from_euler_xyz


ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "data/asset/d1_piper_l/d1_piper_l.urdf"
CHASSIS_LINKS = ("F_base_link", "R_base_link", "F_face_link", "R_face_link",
                 "F_locking_link", "R_locking_link")


def environment(asset=ASSET, table_size=(.2, .2, .1)):
    """Independent fixture of the fixed D1 link frames, deliberately shuffled."""
    names = ["arm_link", "R_face_link", "F_base_link", "wheel_link", "base_link",
             "R_locking_link", "F_face_link", "R_base_link", "F_locking_link"]
    env = SimpleNamespace(num_envs=4, device="cpu", body_names_to_idx={
        name: index for index, name in enumerate(names)},
        table_dims=SimpleNamespace(**dict(zip(("x", "y", "z"), table_size))))
    env._table_root_states = torch.zeros(4, 13)
    env._table_root_states[:, 0] = 3.
    env._table_root_states[:, 6] = 1.
    env._rigid_body_pos = torch.zeros(4, len(names), 3)
    env._rigid_body_rot = torch.zeros(4, len(names), 4)
    env._rigid_body_rot[..., 3] = 1.
    env._contact_forces = torch.zeros_like(env._rigid_body_pos)
    # These world-space link poses come from the URDF joint chain, independently
    # of the collider reader under test. Rear panel/connector frames face back.
    for name, x in (("F_base_link", .1875), ("R_base_link", -.1875),
                    ("F_face_link", .375), ("R_face_link", -.375),
                    ("F_locking_link", .0005), ("R_locking_link", -.0005)):
        env._rigid_body_pos[:, env.body_names_to_idx[name], 0] = x
    for name in ("R_face_link", "R_locking_link"):
        env._rigid_body_rot[:, env.body_names_to_idx[name]] = torch.tensor(
            [0., 0., math.sin(3.14159 / 2), math.cos(3.14159 / 2)])
    for name in ("_init_table_chassis_collision", "_update_table_chassis_collision"):
        method = source_method("d1_piper_pickmulti.py", "D1PiperPickMulti", name)
        method.__globals__.update(ASSET_PATH=asset, read_chassis_boxes=read_chassis_boxes,
                                  table_chassis_contact=table_chassis_contact)
        setattr(env, name, MethodType(method, env))
    env._init_table_chassis_collision()
    return env


def base_boxes_contact(env):
    """Evaluate just the old four monitored boxes to establish the regression."""
    result = torch.zeros(4, dtype=torch.bool)
    base_ids = {env.body_names_to_idx[name] for name in CHASSIS_LINKS[:2]}
    for body, offset, rotation, half in env._d1_chassis_boxes:
        if body not in base_ids:
            continue
        q = env._rigid_body_rot[:, body]
        result |= table_chassis_contact(
            env._rigid_body_pos[:, body] + quat_apply(q, offset.expand(4, -1)),
            quat_mul(q, rotation.expand(4, -1)), half,
            env._table_root_states[:, :3], env._table_root_states[:, 3:7],
            env._table_half_extents, env._contact_forces[:, body], 0.)
    return result


class D1ChassisCollisionTests(unittest.TestCase):
    def test_all_six_chassis_bodies_and_eight_source_boxes_are_monitored(self):
        env = environment()
        inverse = {index: name for name, index in env.body_names_to_idx.items()}
        counts = Counter(inverse[box[0]] for box in env._d1_chassis_boxes)
        self.assertEqual(counts, {"F_base_link": 2, "R_base_link": 2,
                                  "F_face_link": 1, "R_face_link": 1,
                                  "F_locking_link": 1, "R_locking_link": 1})
        parsed = read_chassis_boxes(ASSET, CHASSIS_LINKS)
        source = ET.parse(ASSET).getroot()
        expected = []
        for name in CHASSIS_LINKS:
            for collision in source.find("link[@name='%s']" % name).findall("collision"):
                size = [float(x) / 2 for x in collision.find("geometry/box").get("size").split()]
                offset = [float(x) for x in collision.find("origin").get("xyz").split()]
                expected.append((name, size, offset, [0., 0., 0., 1.]))
        self.assertEqual(parsed, expected)

    def test_front_and_rear_panel_contacts_were_missed_by_base_only_detection(self):
        env = environment()
        env._table_root_states[:, :3] = torch.tensor([
            [.47965, 0., .03], [-.47965, 0., .03],
            [.48275, 0., .03], [.47965, 0., .141]])
        self.assertFalse(bool(base_boxes_contact(env).any()))
        env._update_table_chassis_collision()
        self.assertEqual(env.table_chassis_collision.tolist(), [True, True, False, False])
        # Contacts stay latched if the low-level controller separates before
        # the teacher's next termination check.
        env._table_root_states[:, 0] = 3.
        env._update_table_chassis_collision()
        self.assertEqual(env.table_chassis_collision.tolist(), [True, True, False, False])

    def test_both_central_connectors_are_detected_without_base_contact(self):
        # A small table fixture isolates each connector from the overlapping
        # opposite connector and the lower chassis boxes.
        env = environment(table_size=(.002, .002, .002))
        env._table_root_states[:, :3] = torch.tensor([
            [.028, 0., .04], [-.028, 0., .04], [0., 0., .09], [0., .08, 0.]])
        self.assertFalse(bool(base_boxes_contact(env).any()))
        env._update_table_chassis_collision()
        self.assertEqual(env.table_chassis_collision.tolist(), [True, True, False, False])

    def test_near_contact_uses_the_contacting_panel_force(self):
        env = environment()
        env._table_root_states[:, :3] = torch.tensor([.48125, 0., .03])  # 1.5 mm gap
        for name in ("wheel_link", "arm_link"):
            env._contact_forces[:, env.body_names_to_idx[name]] = 1000.
        env._contact_forces[2, env.body_names_to_idx["F_face_link"], 0] = -1.
        env._contact_forces[3, env.body_names_to_idx["R_face_link"], 0] = 1.
        env._update_table_chassis_collision()
        self.assertEqual(env.table_chassis_collision.tolist(), [False, False, True, False])

    def test_world_translation_and_roll_pitch_yaw_preserve_panel_contacts(self):
        env = environment()
        env._table_root_states[:, :3] = torch.tensor([
            [.47965, 0., .03], [-.47965, 0., .03],
            [.48275, 0., .03], [.47965, 0., .141]])
        common = quat_from_euler_xyz(torch.tensor([.7]), torch.tensor([-.45]), torch.tensor([1.2]))
        shift = torch.tensor([10., -4., 2.])
        body_q = common[:, None].expand_as(env._rigid_body_rot)
        env._rigid_body_pos = quat_apply(body_q, env._rigid_body_pos) + shift
        env._rigid_body_rot = quat_mul(body_q, env._rigid_body_rot)
        env._table_root_states[:, :3] = quat_apply(common.expand(4, -1), env._table_root_states[:, :3]) + shift
        env._table_root_states[:, 3:7] = common
        env._update_table_chassis_collision()
        self.assertEqual(env.table_chassis_collision.tolist(), [True, True, False, False])

    def test_collision_local_rotation_is_used_with_actual_body_pose(self):
        env = environment(table_size=(.002, .002, .002))
        env._table_root_states[:, :3] = torch.tensor([.425, 0., .04])
        env._update_table_chassis_collision()
        self.assertFalse(bool(env.table_chassis_collision.any()))
        with tempfile.TemporaryDirectory() as directory:
            asset = Path(directory) / "rotated_panel.urdf"
            tree = ET.parse(ASSET)
            tree.find("link[@name='F_face_link']/collision/origin").set("rpy", "0 0 %.16f" % (math.pi / 2))
            tree.write(asset)
            rotated = environment(asset, table_size=(.002, .002, .002))
            rotated._table_root_states.copy_(env._table_root_states)
            rotated._update_table_chassis_collision()
            self.assertTrue(bool(rotated.table_chassis_collision.all()))

    def test_missing_empty_or_nonbox_chassis_link_cannot_silently_be_omitted(self):
        for name in ("missing_link", "base_link", "FL_foot"):
            with self.subTest(link=name), self.assertRaises(ValueError):
                read_chassis_boxes(ASSET, [name])


if __name__ == "__main__":
    unittest.main()
