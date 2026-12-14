"""Build the offline D1 shape set. Run from DQ_high-level with a pinned PointNet checkpoint."""
import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

import shape_pointnet as pn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPEC = ROOT / 'data/cfg/DQ_teacher_d1_piper_shapes.yaml'
ASSETS = ROOT / 'data/asset'


def centered_urdf(source, offset, target):
    """Keep baseLink at the volume centroid. Preserve the source mesh/material files."""
    tree = ET.parse(source / 'model.urdf')
    for tag in ('visual', 'collision'):
        node = tree.find('link/' + tag)
        mesh = node.find('geometry/mesh')
        filename = mesh.get('filename')
        # The two Y_UP DAE meshes have the same vertex coordinates as textured.obj.
        if filename.endswith('.dae'):
            filename = 'textured.obj'
        mesh.set('filename', '../' + (source / filename).relative_to(ASSETS).as_posix())
        origin = ET.Element('origin', xyz=' '.join(map(str, offset)), rpy='0 0 0')
        origin.tail = "\n      "
        node.insert(0, origin)
    tree.write(target, encoding='utf-8', xml_declaration=True)


def opposing_contacts(tri, thin):
    """Approximate antipodal surface contacts on the actual mesh, in metres."""
    rng = np.random.default_rng(44)
    normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    area = np.linalg.norm(normal, axis=1)
    ids = rng.choice(len(tri), 60000 if thin else 16000, p=area/area.sum())
    u, v = np.sort(rng.random((2, len(ids))), axis=0)
    points = (tri[ids]*np.stack((u, v-u, 1-v), axis=1)[:, :, None]).sum(1)
    normals = normal[ids]/area[ids, None]
    tree = cKDTree(points)
    # Look across the object along inward normals, then test the actual two
    # surface normals and the chord. No random poses or duplicated padding.
    depths = np.arange(.002, .015, .001) if thin else np.arange(.006, .101, .004)
    samples = points[:, None] - normals[:, None]*depths[None, :, None]
    _, other = tree.query(samples, distance_upper_bound=.003)
    i, j = np.nonzero(other < len(points))
    i, j = np.unique(np.sort(np.column_stack([i, other[i, j]]), axis=1), axis=0).T
    delta = points[j] - points[i]
    width = np.linalg.norm(delta, axis=1)
    x = delta / np.maximum(width[:, None], 1e-10)
    quality = np.minimum((-normals[i]*x).sum(1), (normals[j]*x).sum(1))
    ok = (width >= (.0015 if thin else .004)) & (width < .096) & (quality > .78)
    return points, ((points[i]+points[j])/2)[ok], x[ok], width[ok], quality[ok]


def geometry(tri, entry):
    """Propose 30 diverse jaw poses. +X joins contacts, +Z points into the grasp."""
    rot = Rotation.from_quat(entry['orientation']).as_matrix()
    span = np.ptp(tri @ rot.T, axis=(0, 1))
    thin_rim = span[2] < .03 and min(span[:2]) > .12
    cloud, centers, jaw, widths, quality = opposing_contacts(tri @ rot.T, thin_rim)
    # Approach from above and from either side. Project onto the plane normal
    # to the jaw axis so tilted contact pairs still yield a proper rotation.
    side = np.cross(jaw, [0, 0, 1])
    down = np.cross(jaw, -side)
    options = []
    for approach in (down, side + .22*down, -side + .22*down):
        approach = approach / np.maximum(np.linalg.norm(approach, axis=1, keepdims=True), 1e-10)
        tool_y = np.cross(approach, jaw)
        # Keep the distal pads above the tabletop, accounting for jaw tilt.
        bottom = (entry['height'] + centers[:, 2] - np.minimum(.05, widths/2 + .006)*np.abs(jaw[:, 2])
                  - .006*np.abs(tool_y[:, 2]) + .006*approach[:, 2])
        valid = (bottom > .001) & (np.abs(jaw[:, 2]) < .75)
        score = quality - 1.4*np.linalg.norm(centers, axis=1) - .03*approach[:, 2]
        candidates = np.flatnonzero(valid)
        order = candidates[np.argsort(-score[candidates])[:450]]
        # Discourage occluded fingertips, and palms inside tall objects.
        for i in order:
            R = np.stack((jaw[i], tool_y[i], approach[i]), axis=1)
            local = (cloud - centers[i]) @ R
            x, y, z = np.abs(local[:, 0]), np.abs(local[:, 1]), local[:, 2]
            fingers = ((y < .005) & (z > -.06) & (z < .005)
                       & (x > widths[i]/2 + .002) & (x < .058))
            palm = (x < .054) & (y < .018) & (z < -.074) & (z > -.117)
            penalty = .25*min(1., fingers.sum()/15.) + .35*min(1., palm.sum()/15.)
            options.append((i, R, score[i]-penalty))
    if len(options) < 30:
        raise ValueError(f'Only {len(options)} valid grasp proposals')
    ids = np.array([o[0] for o in options])
    poses = np.stack([o[1] for o in options])
    score = np.array([o[2] for o in options])
    # Greedy coverage on contact centre, jaw axis (modulo sign), and approach.
    separation = np.ones(len(score))
    selected = []
    for _ in range(30):
        k = np.argmax(score + .12*separation)
        selected.append(k)
        dp = np.linalg.norm(centers[ids]-centers[ids[k]], axis=1)/.025
        dx = 1.-np.abs(poses[:, :, 0] @ poses[k, :, 0])
        dz = 1.-poses[:, :, 2] @ poses[k, :, 2]
        separation = np.minimum(separation, dp + 2*dx + dz)
        score[k] = -np.inf
    transforms = np.tile(np.eye(4), (30, 1, 1))
    transforms[:, :3, :3] = rot.T @ poses[selected]
    transforms[:, :3, 3] = centers[ids[selected]] @ rot
    return transforms.astype(np.float32), widths[ids[selected]].astype(np.float32)


def build(weights_path):
    import os
    from utils.grasp_candidates import get_predict_point
    from PredictPiontTransform.predictpoint_mul import PredictPoint

    os.chdir(ROOT)
    recipe = yaml.safe_load(SPEC.read_text())
    output = ROOT / recipe['shapeBank']
    output.parent.mkdir(parents=True, exist_ok=True)
    weights = pn.load_weights(weights_path)
    original = yaml.safe_load((SPEC.parent / recipe['shapeSetFor']).read_text())['env']['asset']['asset_multi']
    indices = [original[name]['dict_idx'] for name in recipe['keep']]
    inputs = get_predict_point(cube_predict_info_path='contact_grasp_info_mul',
                               cube_root_states_info_path='30all_nomove_cube_root_states5.pt',
                               object_indices=indices, num_env=len(indices), intervel=23, delta_height=.1)
    existing = PredictPoint(*inputs).T_grasp_in_obj.numpy()
    bank = {}
    for index, name in enumerate(recipe['keep'] + list(recipe['add'])):
        entry = recipe['add'].get(name, {})
        source = ASSETS / entry.get('source', 'obj_set') / name
        mesh = source / 'textured.obj'
        bank['feature/' + name] = pn.extract(mesh, weights)
        if entry:
            if 'offset' in entry:
                centered_urdf(source, entry['offset'], output.parent / (name + '.urdf'))
            tri = pn.triangles(mesh) + np.asarray(entry.get('offset', [0., 0., 0.]))
            poses, widths = geometry(tri, entry)
            bank['width/' + name] = widths
            print(name, 'mesh contacts (mm)', round(1000*widths.min(), 2), round(1000*widths.max(), 2))
        else:
            poses = existing[index].copy()
            if name in recipe.get('recenter', {}):
                offset = recipe['recenter'][name]['offset']
                centered_urdf(source, offset, output.parent / (name + '.urdf'))
                poses[:, :3, 3] += np.asarray(offset)
        bank['grasp/' + name] = poses
    np.savez_compressed(output, **bank)
    print(output, 'objects:', len(recipe['keep']) + len(recipe['add']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True, help=pn.URL)
    build(parser.parse_args().weights)
