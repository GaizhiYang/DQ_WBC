"""CPU contract for the combined D1 geometry set. No GPU or downloaded weights needed."""
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import yaml

from PredictPiontTransform.predictpoint_mul import PredictPoint
from utils import config
from utils.d1_piper_robot import load_d1_piper_spec
from utils.grasp_candidates import get_predict_point, load_shape_inputs

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / 'data/cfg/DQ_teacher_d1_piper_shapes.yaml'
RECIPE = yaml.safe_load(SPEC.read_text())
ASSET = config.load_cfg(SPEC)['env']['asset']
OBJECTS = ASSET['asset_multi']
BANK = ROOT / ASSET['shapeBank']


class ShapeTests(unittest.TestCase):
    def test_level02_v4_subset_with_added_objects_and_original_frames(self):
        spec = SPEC.with_name('DQ_teacher_d1_piper_shapes28.yaml')
        names = yaml.safe_load(spec.read_text())['objects']
        self.assertEqual(len(set(names)), 28)
        self.assertEqual((names[0], names[9], names[-1]), ('toothpaste_1', 'sugar_box', 'rubiks_cube'))
        self.assertIn('suger_2', names)
        for selection, count in [('', 28), ('shapes28', 28), ('shapes26', 26), ('shapes', 45)]:
            with self.subTest(selection=selection):
                text = subprocess.check_output(
                    ['bash', str(ROOT / 'level02.sh'), 'v4', 'esra_step', '--dry-run'],
                    cwd='/tmp', text=True, env=dict(os.environ, OBJECTS=selection, SEED='44',
                                                   EXPERIMENT_DIR='', RUN_NAME=''))
                args = config.get_params(shlex.split(text.split('train_multistate_DQ_teacher.py ', 1)[1]))
                cfg = config.configure_teacher_experiment(config.load_cfg(ROOT / args.cfg_file), args)
                asset = cfg['env']['asset']
                selected = config.select_objects(asset['asset_multi'], args.object_name)
                self.assertEqual(len(selected), count)
                self.assertTrue(args.wandb_name.endswith(f'_level02_shapes{count}_s44'))
                self.assertTrue(args.experiment_dir.endswith(f'-shapes{count}-ekf'))
                if count == 28:
                    self.assertEqual(list(selected), names)
                    self.assertEqual(selected, {name: OBJECTS[name] for name in names})
                    self.assertEqual(asset['shapeBank'], 'data/asset/d1_shapes/inputs_v4_45.npz')
        with tempfile.TemporaryDirectory() as folder:
            config.copy_cfg(spec, folder, cfg=config.load_cfg(spec))
            saved = config.load_cfg(Path(folder) / spec.name)
            self.assertEqual(list(saved['env']['asset']['asset_multi']), names)

    def test_shapes26_keeps_original_grasps_features_and_object_frames(self):
        names = RECIPE['keep']
        self.assertEqual(len(names), 26)
        expected = config.load_cfg(SPEC)
        expected['env']['asset']['asset_multi'] = {name: OBJECTS[name] for name in names}
        for launcher, tag in [('ekf', 'ekf'), ('baseline', 'dqnet')]:
            script = ROOT / f'train_teacher_d1_piper_{launcher}.sh'
            text = subprocess.check_output(
                ['bash', str(script), '--dry-run', '--motion_level', 'Level02'],
                cwd='/tmp', env=dict(os.environ, OBJECTS='shapes26', EXPERIMENT_DIR=''), text=True)
            args = config.get_params(shlex.split(text.partition('Command: ')[2])[2:])
            self.assertEqual(args.experiment_dir, f'DQ_teacher/d1-piper-pick-shapes26-{tag}')
            self.assertEqual(args.object_name, 'all')
            cfg = config.load_cfg(ROOT / args.cfg_file)
            self.assertEqual(cfg, expected)
            self.assertEqual(list(cfg['env']['asset']['asset_multi']), names)
            with tempfile.TemporaryDirectory() as folder:
                config.copy_cfg(args.cfg_file, folder, cfg=cfg)
                saved = config.load_cfg(Path(folder) / Path(args.cfg_file).name)
                self.assertEqual(saved, expected)
        features, poses = load_shape_inputs(BANK, names, 2 * len(names))
        with np.load(BANK, allow_pickle=False) as data:
            for i, name in enumerate(names):
                np.testing.assert_array_equal(features[i:i+1], data['feature/' + name])
                np.testing.assert_array_equal(poses[i].numpy(), data['grasp/' + name])
        self.assertTrue(torch.equal(poses[:26], poses[26:]))

    def test_representatives_cover_both_sources_once(self):
        assets = ROOT / ASSET['assetRoot']
        source = {(folder, d.name) for folder in ('obj_set', 'unseen_obj_set')
                  for d in (assets / folder).iterdir() if d.is_dir()}
        kept = {(entry.get('source', 'obj_set'), name) for name, entry in OBJECTS.items()}
        self.assertEqual(len(kept), 45)
        self.assertEqual(len(set(e['dict_idx'] for e in OBJECTS.values())), 45)
        self.assertEqual(source - kept,
                         {('obj_set', n) for n in ('clear_box_1', 'shampoo', 'orange_cup',
                                                   'blue_cup', 'yellow_bowl', 'pink_tea_box')} |
                         {('unseen_obj_set', n) for n in ('bleach_cleanser', 'blue_moon', 'glue_1',
                          'shampoo', 'suger_2', 'yellow_cup', 'blue_plate', 'flat_screwdriver')})
        self.assertEqual(len({hashlib.sha256((assets / folder / name / 'textured.obj').read_bytes()).digest()
                              for folder, name in kept}), 45)

    def test_mesh_references_origin_and_spawn(self):
        for name, entry in OBJECTS.items():
            with self.subTest(name=name):
                path = ROOT / ASSET['assetRoot'] / entry.get('urdf', f'obj_set/{name}/model.urdf')
                tree = ET.parse(path)
                for tag in ('visual', 'collision'):
                    node = tree.find('link/' + tag)
                    mesh = path.parent / node.find('geometry/mesh').get('filename')
                    self.assertTrue(mesh.is_file())
                    origin = node.find('origin')
                    offset = np.fromstring(origin.get('xyz'), sep=' ') if origin is not None else np.zeros(3)
                    np.testing.assert_allclose(offset, entry.get('offset', np.zeros(3)))
                if 'urdf' in entry:
                    vertices = np.array([l.split()[1:4] for l in mesh.read_text().splitlines()
                                         if l.startswith('v ')], dtype=float)
                    placed = Rotation.from_quat(entry['orientation']).apply(vertices + offset)
                    self.assertAlmostEqual(placed[:, 2].min() + entry['height'], .0001, delta=2e-6)

    def test_inputs_and_environment_order(self):
        names = list(OBJECTS)
        features, poses = load_shape_inputs(BANK, names, 91)
        self.assertEqual(np.unique(features, axis=0).shape, (45, 1024))
        self.assertEqual(tuple(poses.shape), (91, 30, 4, 4))
        self.assertTrue(torch.equal(poses[:46], poses[45:]))
        subset = ['tomato_can', 'sugar_box', 'plastic_lemon']
        sub_feat, sub_pose = load_shape_inputs(BANK, subset, 7)
        raw = PredictPoint(None, None, None, object_grasps=sub_pose)
        for i in range(7):
            k = names.index(subset[i % 3])
            np.testing.assert_array_equal(sub_feat[i % 3], features[k])
            torch.testing.assert_close(raw.T_grasp_in_obj[i], poses[k])
        with np.load(BANK, allow_pickle=False) as data:
            for name in RECIPE['add']:
                w = data['width/' + name]
                self.assertEqual(w.shape, (30,))
                self.assertTrue(((w > 0) & (w < .10)).all(), name)
                self.assertEqual(len(np.unique(data['grasp/' + name], axis=0)), 30, name)

    def test_original_contacts_preserved_after_rebasing(self):
        names = RECIPE['keep']
        with patch('os.getcwd', return_value=str(ROOT)):
            inputs = get_predict_point(cube_predict_info_path='contact_grasp_info_mul',
                                       cube_root_states_info_path='30all_nomove_cube_root_states5.pt',
                                       object_indices=[OBJECTS[n]['dict_idx'] for n in names],
                                       num_env=len(names), intervel=23, delta_height=.1)
        original = PredictPoint(*inputs).T_grasp_in_obj
        _, current = load_shape_inputs(BANK, names, len(names))
        for i, name in enumerate(names):
            original[i, :, :3, 3] += torch.tensor(OBJECTS[name].get('offset', [0., 0., 0.]))
        torch.testing.assert_close(original, current, atol=2e-6, rtol=0)

    def test_all_candidate_transforms_in_piper_frame(self):
        _, poses = load_shape_inputs(BANK, list(OBJECTS), len(OBJECTS))
        predictor = PredictPoint(None, None, None, object_grasps=poses)
        predictor.Rx_rot = torch.eye(3)
        predictor.Rz_rot = torch.tensor(load_d1_piper_spec().grasp_rotation_correction)
        reference = Rotation.from_quat([item['orientation'] for item in OBJECTS.values()])
        positions = np.tile([.15, .26, .55], (len(OBJECTS), 1))
        for yaw in (0., .24, -.25):
            rot = Rotation.from_euler('z', yaw) * reference
            state = torch.tensor(np.column_stack([positions, rot.as_euler('xyz')]), dtype=torch.float)
            xyz, rpy = predictor.get_grasp_world(state, torch.arange(len(OBJECTS)))
            actual = Rotation.from_euler('xyz', rpy.flatten(0, 1).numpy()).as_matrix()
            expected = rot.as_matrix()[:, None] @ poses.numpy()[:, :, :3, :]
            np.testing.assert_allclose(xyz, positions[:, None] + expected[..., 3], atol=1e-6)
            np.testing.assert_allclose(actual.reshape(len(OBJECTS), 30, 3, 3),
                                       expected[..., :3] @ predictor.Rz_rot.numpy(), atol=1e-4)

    def test_both_launchers_and_saved_config(self):
        for launcher in ('ekf', 'baseline'):
            script = ROOT / ('train_teacher_d1_piper_' + launcher + '.sh')
            text = subprocess.check_output(['bash', str(script), '--dry-run', '--no-wandb'],
                                           cwd='/tmp', env=dict(os.environ, OBJECTS='shapes'), text=True)
            cmd = shlex.split(text.partition('Command: ')[2])
            self.assertEqual(cmd[cmd.index('--object_name')+1], 'all')
            self.assertEqual(ROOT / cmd[cmd.index('--cfg_file')+1], SPEC)
        resolved = config.load_cfg(SPEC)
        original = config.load_cfg(SPEC.with_name(RECIPE['shapeSetFor']))
        self.assertEqual(resolved['reward'], original['reward'])
        self.assertEqual(len(original['env']['asset']['asset_multi']), 30)
        with tempfile.TemporaryDirectory() as folder:
            config.copy_cfg(SPEC, folder, cfg=resolved)
            self.assertEqual(config.load_cfg(Path(folder)/SPEC.name), resolved)
