"""Export a standalone D1/Piper Level02 candidate viewer without Isaac Gym.

From the repo root, using the dqwbc environment for the first Python:
  npm install --prefix /tmp/d1viewer three@0.169.0
  python DQ_high-level/tools/visualize_d1_grasps.py --three /tmp/d1viewer/node_modules/three
Add --shape-bank data/asset/d1_shapes/inputs_v2.npz for the 26 training objects.
Pass --browser-python /path/to/python (with playwright and Chrome) to embed
rendered thumbnails and produce the PNGs. No network is used by the viewer.
"""
import argparse
import base64
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPEC = ROOT / "data/cfg/DQ_teacher_d1_piper_shapes.yaml"
TRAIN_SPEC = SPEC.with_name("DQ_teacher_d1_piper_shapes26.yaml")
OUTPUT = ROOT.parent / "doc/assets/d1_shapes45_grasps"
# Same displacement as B1Z1PickMulti._start_conveyor, before the physics step.
RESET_LIFT = 0.005
LABELS = dict(
    green_bowl="绿碗", sugar_box="白糖盒", potato_chip_1="薯片筒", plastic_peach="塑料桃",
    plastic_banana="塑料香蕉", green_cup="绿色杯子", magic_clean="清洁喷雾", power_drill="电钻",
    soap_dish="肥皂盒", pitcher="水壶", blue_tea_box="蓝色茶叶盒", mug="马克杯",
    lipton_tea="立顿茶盒", plastic_lemon="塑料柠檬", plastic_apple="塑料苹果",
    plate_holder="盘架", book_holder_3="书立", blue_moon="蓝月亮洗衣液", plastic_orange="塑料橙子",
    bleach_cleanser="漂白清洁剂", phillips_screwdriver="十字螺丝刀", doraemon_bowl="卡通碗",
    cleanser="清洁剂", bowl="碗", clear_box="透明盒", suger_1="糖果罐 1", conditioner="护发素",
    glue_1="胶水瓶 1", glue_2="胶水瓶 2", grey_plate="灰色盘子", repellent="驱蚊剂",
    suger_2="糖果罐 2", suger_3="糖果罐 3", can="罐头", mini_claw_hammer_1="迷你羊角锤",
    plastic_pear="塑料梨", plastic_plum="塑料李子", poker_1="扑克牌", pudding_box="布丁盒",
    rubiks_cube="魔方", soap="肥皂", square_plate_1="方盘", stapler_1="订书机",
    tomato_can="番茄罐头", toothpaste_1="牙膏")


def pack(value):
    data = json.dumps(value, separators=(',', ':'), allow_nan=False).encode()
    return base64.b64encode(gzip.compress(data, compresslevel=3, mtime=0)).decode()


def load_data(shape_bank=None):
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from utils.config import load_cfg, select_objects
    from utils.conveyor import conveyor_objects
    from utils.d1_piper_robot import load_d1_piper_spec
    from utils.grasp_candidates import load_shape_inputs
    from PredictPiontTransform.predictpoint_mul import PredictPoint
    from grasp_mesh import gripper_meshes, object_mesh

    env = load_cfg(TRAIN_SPEC if shape_bank else SPEC)['env']
    asset = env['asset']
    if shape_bank:
        asset['shapeBank'] = str(Path(shape_bank).expanduser())
    objects = conveyor_objects(select_objects(asset['asset_multi'], 'all'))
    root = ROOT / asset['assetRoot']
    bank = ROOT / asset['shapeBank']
    names = list(objects)
    _, poses = load_shape_inputs(bank, names, 8192)
    n = len(names)
    torch.testing.assert_close(poses[n:], poses[:-n], atol=0, rtol=0)
    poses = poses[:n]
    # Use the actual D1 correction, not the Z1 default. Check every candidate
    # against the teacher's world-frame decomposition, including the side-lying drill.
    predictor = PredictPoint(None, None, None, object_grasps=poses)
    predictor.Rx_rot = torch.eye(3)
    predictor.Rz_rot = torch.tensor(load_d1_piper_spec().grasp_rotation_correction)
    correction = np.eye(4)
    correction[:3, :3] = predictor.Rz_rot.numpy()
    tcp = poses.numpy() @ correction
    rests = Rotation.from_quat([entry['orientation'] for entry in objects.values()])
    heights = np.array([entry['height'] for entry in objects.values()])
    placed = rests.as_matrix()[:, None] @ tcp[:, :, :3, :]
    placed[:, :, 2, 3] += heights[:, None] + RESET_LIFT
    for yaw in (0., 1.13, -2.38):
        yaw_rot = Rotation.from_euler('z', yaw)
        xyz = np.zeros((n, 3))
        xyz[:, 2] = heights + RESET_LIFT
        state = torch.tensor(np.c_[xyz, (yaw_rot * rests).as_euler('xyz')], dtype=torch.float32)
        pos, rpy = predictor.get_grasp_world(state, torch.arange(n))
        ref = yaw_rot.as_matrix() @ placed
        np.testing.assert_allclose(pos.numpy(), ref[..., 3], atol=1.e-6)
        rot = Rotation.from_euler('xyz', rpy.reshape(-1, 3).numpy()).as_matrix()
        np.testing.assert_allclose(rot.reshape(n, -1, 3, 3), ref[..., :3], atol=1.e-4)

    rows, meshes = [], []
    with np.load(bank, allow_pickle=False) as data:
        # The Piper bank records the simulated hold aperture. Legacy geometry
        # entries instead store distance between contacts on the mesh.
        hold_width = all('screen/success/' + name in data.files for name in names)
        for i, (name, entry) in enumerate(objects.items()):
            urdf = entry.get('urdf', asset['assetFileObj'] + name + '/model.urdf')
            widths = data.get('width/' + name)
            raw = poses[i].numpy()
            np.testing.assert_array_equal(raw, data['grasp/' + name])
            _, first, inverse = np.unique(raw, axis=0, return_index=True, return_inverse=True)
            rows.append(dict(name=name, label=LABELS[name], idx=entry['dict_idx'], urdf=urdf,
                             h=heights[i], q=rests[i].as_quat().tolist(),
                             width=None if widths is None else widths.tolist(),
                             first=first[inverse].reshape(-1).tolist(),
                             local=tcp[i].reshape(-1, 16).tolist(), az=placed[i, :, 2, 2].tolist(),
                             z=placed[i, :, 2, 3].tolist()))
            meshes.append(pack(object_mesh(root / urdf)))
    print('Loaded', n, 'objects.', 'TCP +Z pointing up:', (placed[..., 2, 2] > 0).sum(),
          'Flanges below belt at reset:', (placed[..., 2, 3] < .1 * placed[..., 2, 2]).sum())
    return dict(objects=rows, meshes=meshes, holdWidth=hold_width, hand=pack(gripper_meshes(root / asset['assetFileRobot'])),
                sha=hashlib.sha256(bank.read_bytes()).hexdigest(), path=asset['shapeBank'],
                lift=RESET_LIFT, yaw=env['level02Conveyor']['objectYawLimitDeg'],
                belt=env['level02Conveyor']['width'], correction=correction.tolist())


def export_csv(data, path):
    import numpy as np
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        width_name = 'sim_hold_width_m' if data['holdWidth'] else 'contact_span_m'
        writer.writerow(['object', 'label', 'dict_idx', 'k', 'first_identical_k', 'source',
                         width_name, 'reset_tcp_z_m', 'reset_flange_z_m', 'approach_z'] +
                        [f'{frame}_{r}{c}' for frame in ('object_T_grasp', 'object_T_tcp')
                         for r in range(4) for c in range(4)])
        for obj in data['objects']:
            for k, local in enumerate(obj['local']):
                raw = np.array(local).reshape(4, 4) @ np.transpose(data['correction'])
                z, az = obj['z'][k], obj['az'][k]
                writer.writerow([obj['name'], obj['label'], obj['idx'], k, obj['first'][k],
                                 'geometry' if obj['width'] else 'Contact-GraspNet',
                                 obj['width'][k] if obj['width'] else '', z, z - .1 * az, az,
                                 *raw.ravel(), *local])


def document(three, data, thumbnails):
    def js_url(relative):
        return 'data:text/javascript;base64,' + base64.b64encode((three / relative).read_bytes()).decode()
    mapping = dict(three=js_url('build/three.module.min.js'),
                   orbit=js_url('examples/jsm/controls/OrbitControls.js'))
    robot = ROOT / 'data/asset/d1_piper_l'
    licenses = '\n'.join((loc / file).read_text() for loc, file in
                         [(three, 'LICENSE'), (robot, 'NOTICE'), (robot, 'LICENSE')])
    template = Path(__file__).with_name('grasp_viewer.html').read_text()
    return (template.replace('__IMPORTS__', json.dumps(dict(imports=mapping)))
            .replace('__LICENSE__', licenses).replace('__THUMBS__', json.dumps(thumbnails))
            .replace('__DATA__', json.dumps(data, separators=(',', ':'), allow_nan=False)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--three', type=Path, default=Path('node_modules/three'))
    parser.add_argument('--shape-bank', type=Path,
                        help='Show the shapes26 training set from this NPZ (relative to DQ_high-level or absolute).')
    parser.add_argument('--out', type=Path, help='Output directory. Defaults to a separate folder for each bank.')
    parser.add_argument('--browser-python', type=Path)
    args = parser.parse_args()
    if args.out is None:
        args.out = OUTPUT.with_name('d1_shapes26_' + args.shape_bank.stem) if args.shape_bank else OUTPUT
    data = load_data(args.shape_bank)
    args.out.mkdir(parents=True, exist_ok=True)
    export_csv(data, args.out / 'poses.csv')
    page = args.out / 'index.html'
    page.write_text(document(args.three, data, []))
    if args.browser_python:
        proc = subprocess.run([str(args.browser_python), __file__, '--render', str(page.resolve())],
                              check=True, stdout=subprocess.PIPE)
        thumbnails = json.loads(proc.stdout)
        assert len(thumbnails) == len(data['objects'])
        page.write_text(document(args.three, data, thumbnails))
    print(page)


def render(page):
    # Optional separate interpreter lets the training environment stay unchanged.
    import shutil
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=shutil.which('google-chrome'),
                                     args=['--enable-unsafe-swiftshader'])
        tab = browser.new_page(viewport={'width': 1460, 'height': 918}, device_scale_factor=1.5)
        tab.on('pageerror', lambda error: print(error, file=sys.stderr))
        tab.goto(page.as_uri())
        tab.wait_for_function('window.renderGallery !== undefined')
        thumbs = tab.evaluate('window.renderGallery()')
        tab.locator('#atlas').screenshot(path=str(page.with_name('overview.png')),
                                         style='#closeAtlas { display:none }')
        tab.locator('#closeAtlas').click()
        tab.wait_for_function('document.body.dataset.loaded === "green_bowl"')
        tab.screenshot(path=str(page.with_name('preview.png')))
        tab.locator('#compare').click()
        with tab.expect_download() as event:
            tab.locator('#saveSheet').click()
        event.value.save_as(page.with_name('green_bowl_30.png'))
        browser.close()
        print(json.dumps(thumbs))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--render']:
        render(Path(sys.argv[2]))
    else:
        main()
