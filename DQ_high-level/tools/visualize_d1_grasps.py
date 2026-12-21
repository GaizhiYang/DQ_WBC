"""Export a standalone D1/Piper Level02 candidate viewer without Isaac Gym.

From the repo root, using the dqwbc environment for the first Python:
  npm install --prefix /tmp/d1viewer three@0.169.0
  python DQ_high-level/tools/visualize_d1_grasps.py --three /tmp/d1viewer/node_modules/three
Add --shape-bank data/asset/d1_shapes/inputs_v2.npz for the 26 training objects.
Use --shape-bank data/asset/d1_shapes/inputs_v2_45.npz for the extended bank.
Use --shape-bank data/asset/d1_shapes/inputs_v3_45.npz for all 45 oblique sets.
Use --shape-bank data/asset/d1_shapes/inputs_v3_45_tcp.npz for native Piper TCP poses.
Use --shape-bank data/asset/d1_shapes/inputs_v4_45.npz for the mixed, re-screened set.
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
    from utils.grasp_candidates import grasp_frame, load_shape_inputs
    from PredictPiontTransform.predictpoint_mul import PredictPoint
    from grasp_mesh import _buffer, gripper_meshes, object_mesh
    from tools.piper_mesh import _mesh

    env = load_cfg(SPEC)['env']
    tilt_bounds = None
    bank_path = Path(shape_bank or env['asset']['shapeBank']).expanduser()
    bank = ROOT / bank_path
    with np.load(bank, allow_pickle=False) as saved:
        frame = grasp_frame(saved)
        tcp_x_down = bool(saved.get('metadata/tcp_x_down', False))
        mixed = str(saved.get('metadata/version', '')) == 'v4_mixed'
        if mixed and (frame != 'piper_tcp' or not tcp_x_down):
            raise ValueError("V4 Mixed requires native Piper TCP poses and metadata/tcp_x_down")
        names = {key[6:] for key in saved.files if key.startswith('grasp/')}
        if names != set(env['asset']['asset_multi']):
            env = load_cfg(TRAIN_SPEC)['env']
            if names != set(env['asset']['asset_multi']):
                raise ValueError("Expected the full Level02 45- or 26-object grasp set")
        if 'metadata/tilt_bounds_deg' in saved:
            tilt_bounds = saved['metadata/tilt_bounds_deg'].tolist()
    asset = env['asset']
    objects = conveyor_objects(select_objects(asset['asset_multi'], 'all'))
    root = ROOT / asset['assetRoot']
    names = list(objects)
    _, poses = load_shape_inputs(bank, names, 8192)
    n = len(names)
    torch.testing.assert_close(poses[n:], poses[:-n], atol=0, rtol=0)
    poses = poses[:n]
    # Native TCP banks already include the tool rotation. Only legacy banks
    # need the D1 correction before checking the teacher's world transforms.
    predictor = PredictPoint(None, None, None, object_grasps=poses)
    predictor.grasps_in_tcp_frame = frame == 'piper_tcp'
    predictor.Rx_rot = torch.eye(3)
    predictor.Rz_rot = (torch.eye(3) if frame == 'piper_tcp' else
                        torch.tensor(load_d1_piper_spec().grasp_rotation_correction))
    correction = np.eye(4)
    correction[:3, :3] = predictor.Rz_rot.numpy()
    tcp = poses.numpy() @ correction
    rests = Rotation.from_quat([entry['orientation'] for entry in objects.values()])
    heights = np.array([entry['height'] for entry in objects.values()])
    placed = rests.as_matrix()[:, None] @ tcp[:, :, :3, :]
    placed[:, :, 2, 3] += heights[:, None] + RESET_LIFT
    # World Z component of TCP +X after the object's resting rotation.
    # Yaw around world Z does not affect this signed elevation.
    x_elevation = np.degrees(np.arcsin(np.clip(placed[..., 2, 0], -1, 1)))
    if tcp_x_down and np.any(x_elevation > 0):
        i, k = np.unravel_index(x_elevation.argmax(), x_elevation.shape)
        raise ValueError(f"metadata/tcp_x_down violated by {names[i]}[{k}]: "
                         f"TCP +X elevation {x_elevation[i, k]:+.6f}° above the belt")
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
        hold_width = tcp_x_down or all('screen/success/' + name in data.files for name in names)
        for i, (name, entry) in enumerate(objects.items()):
            urdf = entry.get('urdf', asset['assetFileObj'] + name + '/model.urdf')
            widths = data.get('width/' + name)
            raw = poses[i].numpy()
            np.testing.assert_array_equal(raw, data['grasp/' + name])
            if mixed:
                source = data['source/bank/' + name]
                index = data['source/index/' + name]
                passed = data['screen/success/' + name]
                if (source.shape != (len(raw),) or index.shape != source.shape
                        or source.dtype.kind not in 'iu' or index.dtype.kind not in 'iu'
                        or not np.isin(source, [2, 3, 4]).all() or (index < 0).any()):
                    raise ValueError(f"{name}: invalid V4 source or original index")
                if (passed.shape != (len(raw), 3) or not (passed == 1).all()
                        or widths is None or widths.shape != source.shape
                        or not np.isfinite(widths).all() or (widths <= 0).any()):
                    raise ValueError(f"{name}: V4 requires three successful trials and a measured aperture per pose")
                # Comparing cosines avoids float32 angle error near a vertical approach.
                angles = data['screen/tilt_deg/' + name].astype(np.float64)
                np.testing.assert_allclose(-placed[i, :, 2, 2], np.cos(np.deg2rad(angles)), atol=1.e-6)
            elif tilt_bounds and ('screen/tilt_deg/' + name in data.files or not tcp_x_down):
                tilt = np.degrees(np.arccos(np.clip(-placed[i, :, 2, 2], -1, 1)))
                np.testing.assert_allclose(tilt, data['screen/tilt_deg/' + name], atol=1.e-4)
            _, first, inverse = np.unique(raw, axis=0, return_index=True, return_inverse=True)
            rows.append(dict(name=name, label=LABELS[name], idx=entry['dict_idx'], urdf=urdf,
                             h=heights[i], q=rests[i].as_quat().tolist(),
                             width=None if widths is None else widths.tolist(),
                             first=first[inverse].reshape(-1).tolist(),
                             local=tcp[i].reshape(-1, 16).tolist(), az=placed[i, :, 2, 2].tolist(),
                             z=placed[i, :, 2, 3].tolist(), tcpXElevationDeg=x_elevation[i].tolist()))
            if mixed:
                rows[-1].update(sourceBank=source.tolist(), sourceIndex=index.tolist(),
                                isTop=(-placed[i, :, 2, 2] >= np.cos(np.deg2rad(30))).tolist())
            mesh = object_mesh(root / urdf)
            if tilt_bounds or mixed:
                # The screen uses the URDF collision triangles. Their extent can
                # differ from the textured visual even before convex decomposition.
                _, triangles = _mesh(name, entry)
                p, index = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
                mesh['collision'] = dict(p=_buffer(p), i=_buffer(index, '<u4'))
            meshes.append(pack(mesh))
    print('Loaded', n, 'objects.', 'TCP +Z pointing up:', (placed[..., 2, 2] > 0).sum(),
          'Flanges below belt at reset:', (placed[..., 2, 3] < .1 * placed[..., 2, 2]).sum())
    return dict(objects=rows, meshes=meshes, holdWidth=hold_width, hand=pack(gripper_meshes(root / asset['assetFileRobot'])),
                sha=hashlib.sha256(bank.read_bytes()).hexdigest(), path=str(bank_path), graspFrame=frame,
                tcpXDown=tcp_x_down, v4Mixed=mixed, tiltBounds=tilt_bounds, lift=RESET_LIFT,
                yaw=env['level02Conveyor']['objectYawLimitDeg'],
                belt=env['level02Conveyor']['width'], correction=correction.tolist())


def export_csv(data, path):
    import numpy as np
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        width_name = 'sim_hold_width_m' if data['holdWidth'] else 'contact_span_m'
        extra = ['source_bank', 'source_index', 'top_grasp'] if data['v4Mixed'] else []
        writer.writerow(['object', 'label', 'dict_idx', 'k', 'first_identical_k', 'source',
                         width_name, 'reset_tcp_z_m', 'reset_flange_z_m', 'approach_z'] +
                        [f'{frame}_{r}{c}' for frame in ('object_T_grasp', 'object_T_tcp')
                         for r in range(4) for c in range(4)] + ['tilt_from_down_deg', 'tcp_x_elevation_deg'] + extra)
        for obj in data['objects']:
            for k, local in enumerate(obj['local']):
                raw = np.array(local).reshape(4, 4) @ np.transpose(data['correction'])
                z, az = obj['z'][k], obj['az'][k]
                writer.writerow([obj['name'], obj['label'], obj['idx'], k, obj['first'][k],
                                 'geometry' if obj['width'] else 'Contact-GraspNet',
                                 obj['width'][k] if obj['width'] else '', z, z - .1 * az, az,
                                 *raw.ravel(), *local, np.degrees(np.arccos(np.clip(-az, -1, 1))),
                                 obj['tcpXElevationDeg'][k]] +
                                ([obj['sourceBank'][k], obj['sourceIndex'][k], obj['isTop'][k]] if extra else []))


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
                        help='Show a Piper training bank (relative to DQ_high-level or absolute).')
    parser.add_argument('--out', type=Path, help='Output directory. Defaults to a separate folder for each bank.')
    parser.add_argument('--browser-python', type=Path)
    args = parser.parse_args()
    data = load_data(args.shape_bank)
    if args.out is None:
        n = len(data['objects'])
        args.out = OUTPUT.with_name(f'd1_shapes{n}_' + args.shape_bank.stem) if args.shape_bank else OUTPUT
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
