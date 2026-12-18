"""Pack D1 object visuals and the articulated Piper gripper for the grasp viewer.

All lengths are in metres. Buffer fields are base64 little-endian float32
(positions and UVs) or uint32 (triangle indices).
"""
import base64
from io import BytesIO
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def _buffer(array, dtype='<f4'):
    return base64.b64encode(np.asarray(array, dtype=dtype).tobytes()).decode('ascii')


def _texture(mtl):
    filename = next(line.split(maxsplit=1)[1].strip() for line in mtl.read_text().splitlines()
                    if line.strip().startswith('map_Kd '))
    output = BytesIO()
    with Image.open(mtl.parent / filename) as image:
        image.thumbnail((768, 768), Image.Resampling.LANCZOS)
        image.convert('RGB').save(output, 'JPEG', quality=90)
    return 'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode('ascii')


def object_mesh(urdf: Path):
    """Load the single textured visual from a D1 shape URDF in its object frame."""
    urdf = Path(urdf)
    visual = ET.parse(urdf).find('link/visual')
    mesh = visual.find('geometry/mesh')
    obj = urdf.parent / mesh.get('filename')
    vertices, uv, faces = [], [], []
    # The 45 D1 OBJs are triangulated with independent, one-based v/vt/vn
    # indices. Split shared vertices at UV seams before creating the GPU index.
    pairs = {}
    with obj.open() as stream:
        for line in stream:
            if line.startswith('v '):
                vertices.append(line.split()[1:4])
            elif line.startswith('vt '):
                uv.append(line.split()[1:3])
            elif line.startswith('mtllib '):
                mtl = obj.parent / line.split(maxsplit=1)[1].strip()
            elif line.startswith('f '):
                _, a, b, c = line.split()
                for corner in (a, b, c):
                    v, t, _ = corner.split('/')
                    faces.append(pairs.setdefault((int(v) - 1, int(t) - 1), len(pairs)))
    vi, ti = np.array(list(pairs)).T
    p = np.array(vertices, dtype=float)[vi] * np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
    origin = visual.find('origin')
    if origin is not None:
        rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')
        xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        p = Rotation.from_euler('xyz', rpy).apply(p) + xyz
    return dict(p=_buffer(p), uv=_buffer(np.array(uv, dtype=float)[ti]),
                i=_buffer(faces, '<u4'), tex=_texture(mtl))


def _pose(node):
    """MJCF stores wxyz, whereas scipy uses xyzw."""
    transform = np.eye(4)
    quat = np.fromstring(node.get('quat', '1 0 0 0'), sep=' ')
    transform[:3, :3] = Rotation.from_quat(np.roll(quat, -1)).as_matrix()
    transform[:3, 3] = np.fromstring(node.get('pos', '0 0 0'), sep=' ')
    return transform


def _stl(path):
    # Binary STL records hold normal, three vertices and attribute count.
    record = np.dtype([('normal', '<f4', 3), ('triangle', '<f4', (3, 3)), ('attribute', '<u2')])
    triangles = np.fromfile(path, dtype=record, offset=84)['triangle']
    return np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)


def gripper_meshes(mjcf: Path):
    """Base, finger 1 and finger 2 at zero aperture in the Piper TCP frame.

    To display an aperture w, translate each returned mesh by axis * w in
    TCP coordinates. The training model couples q1 = +w/2 and q2 = -w/2.
    """
    mjcf = Path(mjcf)
    tree = ET.parse(mjcf)
    flange = tree.find(".//body[@name='flange_link']")
    base = flange.find("body[@name='gripper_base']")
    tcp_from_base = np.linalg.inv(_pose(flange.find("body[@name='end_effector']"))) @ _pose(base)
    result = []
    for name, ratio in [('gripper_base', 0.), ('gripper_link1', .5), ('gripper_link2', -.5)]:
        body = base if not ratio else base.find(f"body[@name='{name}']")
        pose = tcp_from_base if not ratio else tcp_from_base @ _pose(body)
        axis = np.zeros(3)
        if ratio:
            axis = ratio * pose[:3, :3] @ np.fromstring(body.find('joint').get('axis'), sep=' ')
        geom = body.find(f"geom[@name='{name}_visual0']")
        mesh = tree.find(f"asset/mesh[@name='{geom.get('mesh')}']")
        vertices, indices = _stl(mjcf.parent / mesh.get('file'))
        vertices = vertices * np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
        transform = pose @ _pose(geom)
        p = vertices @ transform[:3, :3].T + transform[:3, 3]
        result.append(dict(p=_buffer(p), i=_buffer(indices, '<u4'), axis=axis.tolist()))
    return result
