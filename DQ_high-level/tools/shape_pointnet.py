"""CPU-only PointNet global features for OBJ assets (numpy).

Checkpoint and protocol https://huggingface.co/torch-pointcloud/pointnet.modelnet40.jiawei-ren
ModelNet40 weights (Apache-2.0, Jiawei Ren et al., ModelNet-C), converted by
torch-pointcloud. Implementation follows architecture at arthurdjn/pytorch-pointcloud
0ffb538dcb2d65b671001c6c2e2649b17c4607f4, models/pointnet.py and layers/tnet.py.
New feature space. Do not mix with the old DQ-WBC feature files.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

URL = ('https://huggingface.co/torch-pointcloud/pointnet.modelnet40.jiawei-ren/'
       'resolve/5a8d19dab6e031ba8daed747ab11d12572450636/model.safetensors')
SHA256 = 'db9ed60476c78dfc60ed294d3d644e4b149d054b96902cd6ece09599dcca0762'


def load_weights(path):
    """Decode only the verified model's fixed F32 parameters, without pickle."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError('PointNet weight checksum mismatch')
    start = 8 + int.from_bytes(raw[:8], 'little')
    weights = {}
    for key, item in json.loads(raw[8:start]).items():
        if item.get('dtype') == 'F32':
            left, right = item['data_offsets']
            weights[key] = np.frombuffer(raw[start+left:start+right], dtype='<f4').reshape(item['shape'])
    return weights


def forward(points, weights):
    """Single normalized (N,3) cloud, global 1024-vector before the MLP head."""
    def linear(x, key):
        return x @ weights[key + '.weight'].T + weights[key + '.bias']

    def norm(x, key):
        return ((x - weights[key + '.running_mean']) / np.sqrt(weights[key + '.running_var'] + 1.e-5)
                * weights[key + '.weight'] + weights[key + '.bias'])

    def mlp(x, key, layers):
        for i in range(layers):
            x = linear(x, key + '.lins.' + str(i))
            x = np.maximum(norm(x, key + '.norms.' + str(i) + '.module'), 0.)
        return x

    def tnet(x, key):
        k = x.shape[1]
        h = mlp(x, key + '.local_nn', 3).max(0, keepdims=True)
        h = mlp(h, key + '.global_nn', 2)
        matrix = linear(h, key + '.transform').reshape(k, k)
        return x @ (matrix + np.eye(k, dtype=np.float32))

    x = tnet(np.asarray(points, dtype=np.float32), 'encoder.stnet')
    x = tnet(mlp(x, 'encoder.mlp1', 1), 'encoder.ftnet')
    x = linear(mlp(x, 'encoder.mlp2', 1), 'encoder.mlp2.lins.1')
    return norm(x, 'encoder.out_norm.module').max(0, keepdims=True)


def triangles(path):
    vertices, faces = [], []
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.startswith('v '):
                vertices.append([float(v) for v in line.split()[1:4]])
            elif line.startswith('f '):
                ids = [int(s.split('/')[0]) for s in line.split()[1:]]
                ids = [i-1 if i>0 else len(vertices)+i for i in ids]
                for i in range(1, len(ids)-1):
                    faces.append((ids[0], ids[i], ids[i+1]))
    return np.asarray(vertices, dtype=np.float64)[faces]


def sample_clouds(tri, votes=4):
    """Seeded, uniform-by-surface-area barycentric samples. Object-local axes."""
    rng = np.random.default_rng(20261214)
    a, b, c = tri.transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b-a, c-a), axis=1)
    for _ in range(votes):
        selected = rng.choice(len(a), 1024, p=area/area.sum())
        u, v = np.sort(rng.random((1024, 2)), axis=1).T
        pts = (tri[selected] * np.stack([u, v-u, 1.-v], axis=1)[:, :, None]).sum(1)
        pts -= pts.mean(0)
        yield (pts / np.linalg.norm(pts, axis=1).max()).astype(np.float32)


def extract(path, weights):
    values = [forward(pts, weights) for pts in sample_clouds(triangles(path))]
    feature = np.mean(values, axis=0).astype('<f4')
    if feature.shape != (1, 1024) or not np.isfinite(feature).all():
        raise ValueError('Invalid PointNet feature for ' + str(path))
    return feature
