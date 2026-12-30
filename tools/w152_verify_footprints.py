"""Check a batch against its parent assets. Requires cbor2 and numpy."""
import argparse
import json
from pathlib import Path

import cbor2
import numpy as np


def verify(source, output):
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
        assert after['version'] == 2 and after['uri'] == uri
        # Camera-facing/crossed/multi-view billboards and all meshes remain
        # byte-for-byte reusable. The capture has its own allocation and UVs.
        for key in ('pivot', 'rotation', 'offset', 'scale', 'models',
                    'mode', 'views', 'cutoff', 'inheritance', 'tint'):
            assert after[key] == before[key], (uri, key)
        f = after['footprint']
        assert f['revision'] == 1 and f['source'] == entry['source']
        assert f['extentX'] > 0 and f['extentZ'] > 0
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
            # Two independent UNORM roundings, including the 1x1 mip.
            assert abs(alpha.mean() - reference[0]) <= 1/255.
            assert np.max(abs(color - reference[1])) <= 2/255.
            size //= 2
        print(uri, entry['instances'], 'instances, mean alpha', round(reference[0], 5))
    assert not originals


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    verify(args.source, args.output)
