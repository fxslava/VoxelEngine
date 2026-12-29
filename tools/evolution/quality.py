"""Audit packed Wave 12.1 replay outputs. Usage: quality.py ROOT prefix dataset

All fractions are on [0,1]. Height is normalized, relief is the zero-mean
4x4x4 height field, and spatial frequencies are within-page DFT bins.
The captured jobs have no geometric normals. Project gradients onto three
orthogonal test surfaces using the lighting pass's default unit bump gain.
Seam errors compare the jump across each same-LOD face to the original jump.
No metric or threshold in this file grants permission to replace a reference.
"""
from pathlib import Path
import argparse
import json
import numpy as np


def stats(out, key, values):
    a = np.abs(values)
    out[key + '_mean'] = float(a.mean())
    out[key + '_p95'] = float(np.percentile(a, 95))
    out[key + '_p99'] = float(np.percentile(a, 99))
    out[key + '_max'] = float(a.max())


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def norm(x):
    return np.sqrt(np.sum(x*x, axis=-1))


def unpack(raw, n):
    if len(raw) != n * 1280:
        raise ValueError(f'Expected {n} pages, got {len(raw)} bytes')
    words = np.frombuffer(raw, '<u4', count=256*n).reshape(-1, 4)
    packed = words.view('u1')
    rgb = (packed[:, :3].astype(float) / 255.) ** 2.2
    grad = (packed[:, 4:7].astype(float) - 128.) * (4./127.)
    ao = packed[:, 7].astype(float)/255.
    w = packed[:, 8:12].astype(float)/255.
    weight = np.column_stack((np.maximum(0., 1.-w.sum(axis=1)), w))
    h = np.frombuffer(raw, '<f4', offset=n*1024).astype(float)
    invalid = (~np.isfinite(h) | (h < 0) | (h > 1) | (packed[:, 3] >= 36)
               | (packed[:, 4:7] == 0).any(axis=1) | (w.sum(axis=1) > 257.01/255.))
    return dict(words=words, rgb=rgb, grad=grad, ao=ao, weights=weight, pal=packed[:, 3],
                h=np.clip(np.nan_to_num(h), 0., 1.), nonfinite=int((~np.isfinite(h)).sum()),
                corrupt=int(invalid.sum()))


def lab(rgb):
    # Linear sRGB to CIELAB under the D65 white point.
    xyz = rgb @ np.array([[.4124564, .2126729, .0193339],
                          [.3575761, .7151522, .1191920],
                          [.1804375, .0721750, .9503041]])
    x = xyz / [.95047, 1., 1.08883]
    a, b, c = np.where(x > (6./29)**3, np.cbrt(x), (29./6)**2*x/3 + 4./29).T
    return np.column_stack((116*b-16, 500*(a-b), 200*(b-c)))


def normal(samples, axis):
    influence = samples['weights'].sum(axis=1)
    v = -samples['grad'] * influence[:, None]
    v[:, axis] = 1.
    return v / norm(v)[:, None]


def edges(jobs):
    index = {tuple(key): i for i, key in enumerate(jobs[:, :4])}
    if len(index) != len(jobs) or not np.array_equal(jobs[:, 4], np.arange(len(jobs))):
        raise ValueError('Expected unique keys with compact slot addresses')
    pairs = []
    for axis in range(3):
        stride = 4**axis
        lo = np.arange(64)
        lo = lo[(lo // stride) % 4 == 0]
        for key, i in index.items():
            neighbor = list(key)
            neighbor[axis] += 1
            j = index.get(tuple(neighbor))
            if j is not None:
                pairs.append((64*i + lo + 3*stride, 64*j + lo))
    if not pairs:
        raise ValueError('Dataset has no adjacent page faces')
    return np.concatenate(pairs, axis=1)


def spectrum(h):
    f = np.fft.fftn(h.reshape(-1, 4, 4, 4), axes=(1, 2, 3), norm='ortho')
    radial = sum(a*a for a in np.meshgrid(*([np.fft.fftfreq(4)*4]*3)))
    power = np.abs(f)**2
    return np.stack([power[:, radial == k].sum(axis=1)
                     for k in np.unique(radial) if k > 0], axis=1)


def histogram(ids):
    return np.bincount(ids, minlength=256) / len(ids)


def audit(ref, cur, faces, different):
    a, b = faces
    result = dict(samples=len(ref['h']), different_bytes=different,
                  nonfinite=cur['nonfinite'], corrupt=cur['corrupt'], face_pairs=len(a)//16)
    changed = (ref['words'] != cur['words']).any(axis=1) | (ref['h'] != cur['h'])
    result['changed_fraction'] = float(changed.mean())
    result['changed_pages'] = int(changed.reshape(-1, 64).any(axis=1).sum())
    rgb = cur['rgb'] - ref['rgb']
    delta = lab(cur['rgb']) - lab(ref['rgb'])
    stats(result, 'delta_e76', norm(delta))
    stats(result, 'albedo', rgb)
    result['albedo_rmse'] = rms(rgb)
    stats(result, 'ao', cur['ao'] - ref['ao'])
    result['ao_bias'] = float(cur['ao'].mean() - ref['ao'].mean())
    result['ao_rmse'] = rms(cur['ao'] - ref['ao'])
    h = cur['h'] - ref['h']
    stats(result, 'height', h)
    result['height_rmse'] = rms(h)
    angles = []
    for axis in range(3):
        chord = norm(normal(cur, axis) - normal(ref, axis))
        angles.append(np.degrees(2*np.arcsin(np.minimum(chord/2., 1.))))
    stats(result, 'normal_deg', np.asarray(angles))
    result['gradient_rmse'] = rms(cur['grad'] - ref['grad'])
    stats(result, 'seam_height', h[a] - h[b])
    stats(result, 'seam_delta_e76', norm(delta[a] - delta[b]))
    for key in ('ao', 'grad'):
        d = cur[key] - ref[key]
        stats(result, 'seam_' + key, d[a] - d[b])
    for key in ('pal', 'weights'):
        x, y = ref[key], cur[key]
        if key == 'weights':
            x, y = x.argmax(axis=1), y.argmax(axis=1)
        result[key + '_mismatch'] = float(np.mean(x != y))
        result[key + '_tv'] = float(.5 * np.abs(histogram(x) - histogram(y)).sum())
    result['cell_mismatch'] = float(np.mean(cur['words'][:, 3] != ref['words'][:, 3]))
    result['mask_mismatch'] = float(np.mean(cur['words'][:, 2] != ref['words'][:, 2]))
    base = ref['h'].reshape(-1, 64)
    new = cur['h'].reshape(-1, 64)
    amplitude = np.ptp(base, axis=1)
    # A flat reference page has no local denominator. Keep a separate counter
    # and bound division by the FP32 unit roundoff scale at normalized 1.
    scale = np.maximum(amplitude, np.finfo('f4').eps)
    stats(result, 'height_relative', (new-base) / scale[:, None])
    result['flat_pages_changed'] = int(((amplitude == 0) & (base != new).any(axis=1)).sum())
    result['relief_rmse'] = rms((new-new.mean(axis=1, keepdims=True))
                                - (base-base.mean(axis=1, keepdims=True)))
    result['relief_range_mae'] = float(np.mean(np.abs(np.ptp(new, axis=1)-amplitude)))
    p0, p1 = spectrum(base), spectrum(new)
    result['spectrum_relative_l1'] = float(np.abs(p0-p1).sum() / max(p0.sum(), 1.e-20))
    result['spectrum_energy_change'] = float((p1.sum()-p0.sum()) / max(p0.sum(), 1.e-20))
    # Compare in-page directional differences and second differences. These
    # retain phase information that a radial power spectrum discards.
    for order, name in [(1, 'slope'), (2, 'curvature')]:
        u = base.reshape(-1, 4, 4, 4)
        v = new.reshape(-1, 4, 4, 4)
        x = np.concatenate([np.diff(u, order, axis=i).ravel() for i in (1, 2, 3)])
        y = np.concatenate([np.diff(v, order, axis=i).ravel() for i in (1, 2, 3)])
        result[name + '_relative_rmse'] = rms(x-y) / max(rms(x), 1.e-12)
        result[name + '_sign_mismatch'] = float((np.sign(x) != np.sign(y)).mean())
    # Compare palette separation between original geological regions even
    # when a candidate changes its own weight labels. A change to a previously
    # distinguishable pair that completely merges its distributions is flagged.
    # Partial losses are reported as ratios for review, with no arbitrary gate.
    groups = ref['weights'].argmax(axis=1)
    ids = np.unique(groups)
    distances = []
    for sample in (ref, cur):
        palettes = [histogram(sample['pal'][groups == i]) for i in ids]
        distances.append(np.array([.5*np.abs(x-y).sum() for i, x in enumerate(palettes)
                                   for y in palettes[:i]]))
    d0, d1 = distances
    retained = d1[d0 > 0] / d0[d0 > 0]
    result['material_classes'] = len(ids)
    result['palette_separation'] = float(d1.mean()) if d1.size else 0.
    result['min_separation_ratio'] = float(retained.min()) if retained.size else 1.
    result['differentiation_lost'] = int((retained == 0).any() or
        len(np.unique(cur['weights'].argmax(axis=1))) < len(ids))
    return result


def compare(root, prefix, dataset):
    jobs = np.fromfile(root / (dataset + '.bin'), '<i4').reshape(-1, 28)
    faces = edges(jobs)
    raw = (root / f'{prefix}-Ref.raw').read_bytes()
    ref = unpack(raw, len(jobs))
    if ref['corrupt']:
        raise ValueError('Invalid reference samples')
    exact = audit(ref, ref, faces, 0)
    out = {}
    for path in sorted(root.glob(f'{prefix}-*.raw')):
        name = path.stem[len(prefix)+1:]
        data = path.read_bytes()
        if data == raw:
            out[name] = exact
        else:
            cur = unpack(data, len(jobs))
            diff = int(np.count_nonzero(np.frombuffer(raw, 'u1') != np.frombuffer(data, 'u1')))
            out[name] = audit(ref, cur, faces, diff)
    (root / f'{prefix}-quality.json').write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('prefix')
    cli.add_argument('dataset')
    args = cli.parse_args()
    compare(args.root, args.prefix, args.dataset)
