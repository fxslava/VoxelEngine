"""CPU angular capture of Distribution Asset geometry, with no editor or GPU.

Directions point to the viewer or source. One sweep returns arrays indexed
[view, light] and [view]. See docs/w153-optics.md for units and assumptions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import cbor2
import numpy as np

LUMA = np.array([.2126, .7152, .0722])
TAU = 2*np.pi


def source_key(doc):
    """Exclude atlas, footprint, paint, and lighting. Include all capture inputs."""
    m = doc['models'][0]
    h = hashlib.sha256(struct.pack('<II11f', m['w'], m['h'], *doc['pivot'],
                                   *doc['rotation'], *doc['offset'], doc['scale'], doc['cutoff']))
    h.update(m['vertices'])
    h.update(m['color'])
    return h.hexdigest()


def rotation(axis, angle):
    a, b = (axis+1) % 3, (axis+2) % 3
    mat = np.eye(3)
    mat[a, a] = mat[b, b] = np.cos(angle)
    mat[a, b], mat[b, a] = -np.sin(angle), np.sin(angle)
    return mat


def patch(doc, seed):
    """Transformed expanded triangle list for the default 3 by 4 one-metre patch."""
    m = doc['models'][0]
    v = np.frombuffer(m['vertices'], '<f4').reshape(-1, 12)
    rgb = np.frombuffer(m['vertices'], 'u1').reshape(-1, 48)[:, 40:44]/255.
    tex = np.frombuffer(m['color'], 'u1').reshape(m['h'], m['w'], 4)/255.
    tex[..., :3] *= tex[..., 3:]
    x, y, z = np.radians(doc['rotation'])
    R = rotation(1, y) @ rotation(0, x) @ rotation(2, z)
    p = (v[:, :3]-doc['pivot'])*doc['scale'] @ R.T + doc['offset']
    n = v[:, 4:7] @ R.T
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.e-12)

    def rand():
        nonlocal seed
        seed = (1664525*seed+1013904223) & 0xffffffff
        return (seed >> 8)/16777216.-.5

    models = []
    for i in range(12):
        x = (i % 3+.5+rand()*.9)/3-.5
        z = (i//3+.5+rand()*.9)/4-.5
        r = rotation(1, -TAU*rand())
        q = p @ r.T*(1+rand()*.3) + [x, 0, z]
        models.append(np.column_stack([q, n @ r.T, v[:, 8:10], rgb]))
    return np.array(models).reshape(-1, 3, 12), tex, doc['cutoff']


def sample(tex, uv):
    h, w = tex.shape[:2]
    uv = np.clip(uv*[w, h]-.5, 0, [w-1, h-1])
    x, y = uv.astype(np.int32).T
    u, v = (uv-np.column_stack([x, y])).T
    x1, y1 = np.minimum(x+1, w-1), np.minimum(y+1, h-1)
    out = ((1-u[:, None])*tex[y, x]+u[:, None]*tex[y, x1])*(1-v[:, None])
    out += ((1-u[:, None])*tex[y1, x]+u[:, None]*tex[y1, x1])*v[:, None]
    out[:, :3] /= np.maximum(out[:, 3:], 1.e-10)
    return out


class Capture:
    def __init__(self, cluster, direction, size):
        tri, tex, cutoff = cluster
        self.size, self.axis = size, direction
        right = np.cross([0, 1, 0], direction)
        right /= np.linalg.norm(right)
        proj = np.column_stack([right, np.cross(direction, right)])
        q = tri[..., :3] @ proj
        self.origin = q.min(axis=(0, 1))
        self.pitch = np.ptp(q, axis=(0, 1)).max()/(size-1)
        self.proj = proj/self.pitch
        self.origin = .5-self.origin/self.pitch
        q = q/self.pitch+self.origin
        # Expand each triangle's integer bounding box, then test edge functions
        # and the source texture before selecting the nearest surface.
        lo = np.ceil(q.min(axis=1)-.5).astype(int)
        extent = np.maximum(0, np.floor(q.max(axis=1)-.5).astype(int)+1-lo)
        counts = extent.prod(axis=1)
        ids = np.repeat(np.arange(len(tri)), counts)
        offsets = np.arange(len(ids))-np.repeat(counts.cumsum()-counts, counts)
        x = offsets % extent[ids, 0]+lo[ids, 0]
        y = offsets // extent[ids, 0]+lo[ids, 1]
        a, b = (q[:, 1:]-q[:, :1]).transpose(1, 2, 0)
        dx, dy = x+.5-q[ids, 0, 0], y+.5-q[ids, 0, 1]
        det = (a[0]*b[1]-a[1]*b[0])[ids]
        safe = np.where(abs(det) > 1.e-10, det, 1.)
        u = (dx*b[1, ids]-dy*b[0, ids])/safe
        v = (dy*a[0, ids]-dx*a[1, ids])/safe
        mask = (abs(det) > 1.e-10) & (u >= 0) & (v >= 0) & (u+v <= 1)
        weights = np.column_stack([1-u[mask]-v[mask], u[mask], v[mask]])
        attributes = np.einsum('ni,nij->nj', weights, tri[ids[mask]])
        color = sample(tex, attributes[:, 6:8])*attributes[:, 8:12]
        opaque = (color[:, 3] >= cutoff) & (attributes[:, 1] >= 0.)
        ix = (x[mask]+size*y[mask])[opaque]
        depth = attributes[opaque, :3] @ direction
        self.depth = np.full(size**2, -np.inf)
        self.owner = np.full(size**2, -1, dtype=int)
        np.maximum.at(self.depth, ix, depth)
        front = np.where(self.depth[ix] == depth)[0]
        winners = np.full(size**2, -1, dtype=int)
        np.maximum.at(winners, ix[front], front)
        winners = winners[winners >= 0]
        ids = ids[mask][opaque][winners]
        self.owner[ix[winners]] = ids
        self.instance = ids//(len(tri)//12)
        self.ids = ids
        surface = attributes[opaque][winners]
        self.p = surface[:, :3]
        self.n = surface[:, 3:6]
        self.n /= np.maximum(1.e-12, np.linalg.norm(self.n, axis=1, keepdims=True))
        self.n[(self.n @ direction) < 0] *= -1
        self.rgb = color[opaque][winners, :3]
        if not len(winners):
            raise ValueError('Empty capture, increase --size or check source')
        self.area = len(winners)*self.pitch**2

    def query(self, points, bias):
        xy = np.floor(points @ self.proj+self.origin).astype(int)
        outside = ((xy < 0) | (xy >= self.size)).any(axis=1)
        ix = np.where(outside, 0, xy[:, 0]+self.size*xy[:, 1])
        blocked = ~outside & (self.depth[ix] > points @ self.axis + bias*self.pitch)
        return np.where(blocked, self.owner[ix], -1)


def directions(elevations, angles, phase):
    mu = np.repeat((np.arange(elevations)+.5)/elevations, angles)
    phi = np.tile((np.arange(angles)+phase)*TAU/angles, elevations)
    r = np.sqrt(1-mu**2)
    return np.column_stack([r*np.cos(phi), mu, r*np.sin(phi)])


def acquire(doc, seed, size, elevations, angles, phases, transmission):
    cluster = patch(doc, seed)
    views, lights = [directions(elevations, angles, p) for p in phases]
    count = len(lights)
    shadows = [Capture(cluster, light, size) for light in lights]
    components = np.zeros((count, count, 5), dtype=float)
    area, substrate, colors = [], [], []
    g = (np.arange(size)+.5)/size-.5
    grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    ground = np.column_stack([grid[:, 0], np.zeros(len(grid)), grid[:, 1]])
    for i, view in enumerate(views):
        hit = Capture(cluster, view, size)
        area.append(hit.area)
        substrate.append((hit.query(ground, 0) < 0).mean())
        colors.append(hit.rgb.mean(axis=0))
        luminosity = hit.rgb @ LUMA
        luminosity /= max(1.e-9, luminosity.sum())
        for j, shadow in enumerate(shadows):
            blockers = shadow.query(hit.p, .8)
            blocked = (blockers >= 0) & (blockers != hit.ids)
            others = blocked & (blockers//(len(cluster[0])//12) != hit.instance)
            ndl = hit.n @ lights[j]
            visible = luminosity*~blocked
            components[i, j] = (visible @ np.maximum(ndl, 0),
                                transmission*(visible @ np.maximum(-ndl, 0)),
                                (blocked & ~others).mean(), others.mean(),
                                luminosity @ (np.maximum(ndl, 0)+transmission*np.maximum(-ndl, 0)))
    return dict(views=views, lights=lights, area=np.array(area), substrate=np.array(substrate),
                albedo=np.array(colors), diffuse=components[..., 0], transmission=components[..., 1],
                self_shadow=components[..., 2], inter_shadow=components[..., 3],
                unshadowed=components[..., 4])


SETTINGS = dict(train=(749, 6, 10, (0, .5)), test=(13007, 5, 9, (.23, .84)))


def capture(inputs, folder, size):
    if not (64 <= size <= 512):
        raise ValueError('Use 64 to 512 pixels')
    folder.mkdir(parents=True, exist_ok=True)
    for path in sorted(inputs.glob('*.isodist')):
        doc = cbor2.loads(path.read_bytes())
        name = doc['uri'].removeprefix('dist://')
        if not name.replace('-', '').replace('_', '').isalnum():
            raise ValueError('Invalid URI')
        transmission = 0. if name == 'Rock' else .38
        key = source_key(doc)
        for split, (seed, rows, cols, phases) in SETTINGS.items():
            dst = folder/f'{name}-{split}.npz'
            if dst.exists():
                with np.load(dst) as prior:
                    if (prior['key'] == key and prior['size'] == size and
                            prior['version'] == 1 and prior['uri'] == doc['uri']):
                        continue
                raise ValueError(f'Incompatible prior acquisition at {dst}')
            results = acquire(doc, seed, size, rows, cols, phases, transmission)
            with dst.open('xb') as f:
                np.savez_compressed(f, **results, uri=doc['uri'], key=key, size=size,
                                    version=1, seed=seed, leaf_transmission=transmission)
            print(dst, flush=True)

def install(report, inputs, output):
    """Publish measured CBOR v3 assets to a new private library."""
    data = json.loads(report.read_text())
    if data['model'] != 'vista-h4-half-angle-v1':
        raise ValueError('Unsupported response model')
    assets = []
    for path in sorted(inputs.glob('*.isodist')):
        doc = cbor2.loads(path.read_bytes())
        fitted = data['assets'][doc['uri']]
        if doc['version'] != 3 or fitted['key'] != source_key(doc):
            raise ValueError(f'Expected matching v3 source for {path}')
        c = np.asarray(fitted['response'], dtype=float)
        if c.shape != (4,) or not ((c >= 0) & (c <= 8)).all():
            raise ValueError('Invalid fit')
        doc['footprint']['response'] = c.tolist()
        assets.append((path.name, doc))
    if not assets:
        raise ValueError('Empty library')
    output.mkdir(parents=True, exist_ok=False)
    for name, doc in assets:
        with (output/name).open('xb') as stream:
            cbor2.dump(doc, stream)
        if cbor2.loads((output/name).read_bytes()) != doc:
            raise ValueError(f'Profile did not survive round trip for {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    measure = actions.add_parser('capture')
    measure.add_argument('inputs', type=Path)
    measure.add_argument('folder', type=Path)
    measure.add_argument('--size', type=int, default=128)
    fit = actions.add_parser('fit')
    fit.add_argument('folder', type=Path)
    write = actions.add_parser('install')
    write.add_argument('report', type=Path)
    write.add_argument('inputs', type=Path)
    write.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.action == 'capture':
        capture(args.inputs, args.folder, args.size)
    elif args.action == 'fit':
        from vista_optics_fit import evaluate
        evaluate(args.folder)
    else:
        install(args.report, args.inputs, args.output)


if __name__ == '__main__':
    main()
