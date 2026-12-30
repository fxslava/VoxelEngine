"""Check a batch against its parent assets. Requires cbor2 and numpy."""
import argparse
import json
from pathlib import Path

import cbor2
import numpy as np


def check_stats(f, rgba):
    stats = f['stats']
    alpha = rgba[..., 3]
    rgb = rgba[..., :3]
    size = f['resolution']
    avg = (rgb * alpha[..., None]).sum(axis=(0, 1)) / alpha.sum()
    variance = ((rgb-avg)**2 * alpha[..., None]).sum(axis=(0, 1)) / alpha.sum()
    dx = np.diff(alpha, axis=1) * size / f['extentX']
    dz = np.diff(alpha, axis=0) * size / f['extentZ']
    energy = ((alpha-alpha.mean())**2).sum()
    freq = np.sqrt(((dx**2).sum() + (dz**2).sum()) / energy) / (2*np.pi) if energy else 0
    side = np.sqrt(f['extentX'] * f['extentZ']) / (1+2*f['padding'])
    assert np.allclose(stats['meanAlbedo'], avg)
    assert np.allclose(stats['variance'], variance)
    assert np.isclose(stats['coverage'], alpha.mean())
    assert np.isclose(stats['clusterSize'], side)
    assert np.isclose(stats['frequency'], freq)


def check_ground(f):
    """Ground visibility has unit area weight even at transparent texels."""
    n = f['resolution']
    assert f['vistaRevision'] == 1
    def visibility(mip, size):
        return np.frombuffer(mip['vista'], 'u1').reshape(size, size, 4)[..., 0]
    base = visibility(f['mips'][0], n)
    alpha = np.frombuffer(f['mips'][0]['color'], 'u1').reshape(n, n, 4)[..., 3]
    for level, mip in enumerate(f['mips'][1:], 1):
        step = 1 << level
        side = n // step
        reference = base.reshape(side, step, side, step).mean(axis=(1, 3))
        assert np.abs(visibility(mip, side)-reference).max() <= .5
    return np.count_nonzero((alpha == 0) & (base < 255))


def verify(source, output, require_stats=False, require_ground=False):
    occluded_soil = 0
    originals = {}
    for path in source.glob('*.isodist'):
        d = cbor2.loads(path.read_bytes())
        originals[d['uri']] = d
    report = json.loads((output / 'footprints.json').read_text())
    assert originals and len(originals) == len(report)
    for entry in report:
        uri = entry['uri']
        before = originals.pop(uri)
        after = cbor2.loads((output / (uri[7:] + '.isodist')).read_bytes())
        assert after['version'] in (2, 3) and after['uri'] == uri
        # Camera-facing/crossed/multi-view billboards and all meshes remain
        # byte-for-byte reusable. The capture has its own allocation and UVs.
        for key in ('pivot', 'rotation', 'offset', 'scale', 'models',
                    'mode', 'views', 'cutoff', 'inheritance', 'tint'):
            assert after[key] == before[key], (uri, key)
        f = after['footprint']
        assert f['revision'] == 1 and f['source'] == entry['source']
        assert f['extentX'] > 0 and f['extentZ'] > 0
        if after['version'] == 3:
            occluded_soil += check_ground(f)
        elif require_ground:
            raise AssertionError(f"{uri} is missing v3 visibility")
        size = f['resolution']
        assert len(f['mips']) == size.bit_length()
        assert len(entry['coverage']) == len(f['mips'])
        reference = None
        for mip, expected in zip(f['mips'], entry['coverage']):
            rgba = np.frombuffer(mip['color'], 'u1').reshape(size, size, 4) / 255.
            normal = np.frombuffer(mip['normals'], 'u1').reshape(size, size, 4) / 127.5 - 1
            depth = np.frombuffer(mip['depth'], '<f4').reshape(size, size)
            alpha = rgba[:, :, 3]
            active = alpha > 0
            assert abs(alpha.mean() - expected) < 1e-6
            assert np.allclose(np.linalg.norm(normal[active, :3], axis=1), 1., atol=.008)
            assert ((0 <= depth) & (depth <= 1)).all()
            color = (rgba[:, :, :3] * alpha[:, :, None]).mean(axis=(0, 1))
            if reference is None:
                reference = (alpha.mean(), color)
                assert active.any() and not active.all(), uri
                assert ((0 < alpha) & (alpha < 1)).any()
                if require_stats or 'stats' in f:
                    assert entry['stats'] == f['stats']
                    check_stats(f, rgba)
            # Two independent UNORM roundings, including the 1x1 mip.
            assert abs(alpha.mean() - reference[0]) <= 1/255.
            assert np.max(abs(color - reference[1])) <= 2/255.
            size //= 2
        print(uri, entry['instances'], 'instances, mean alpha', round(reference[0], 5))
    assert not originals
    if require_ground:
        assert occluded_soil > 0, "No independent occlusion under transparent texels"
        print(occluded_soil, "transparent texels with ground occlusion")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--require-stats', action='store_true')
    parser.add_argument('--require-ground', action='store_true')
    args = parser.parse_args()
    verify(args.source, args.output, args.require_stats, args.require_ground)
