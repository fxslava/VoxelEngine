"""Export one standalone, offline angular comparison from held-out NPZ captures."""
import argparse
from base64 import b64encode
import json
from pathlib import Path

import numpy as np

from vista_optics import Capture, SETTINGS, cbor2, patch, source_key


def pack(data, dtype='u1'):
    return b64encode(np.asarray(data, dtype=dtype).tobytes()).decode('ascii')


def specimen(doc, folder, fitted):
    name = doc['uri'][7:]
    seed, rows, cols, phases = SETTINGS['test']
    cluster = patch(doc, seed)
    with np.load(folder/f'{name}-test.npz') as source:
        size = int(source['size'])
        if (str(source['key']) != fitted['key'] or source_key(doc) != fitted['key'] or
                int(source['seed']) != seed or size > 256 or size % 8):
            raise ValueError('Use the same input geometry and a 256² or smaller acquisition')
        lights = [Capture(cluster, axis, size) for axis in source['lights']]
        views = []
        for i in range(0, rows*cols, cols):
            camera = Capture(cluster, source['views'][i], size)
            indices = np.where(camera.owner >= 0)[0]
            factors = []
            for light in lights:
                caster = light.query(camera.p, .8)
                visible = (caster < 0) | (caster == camera.ids)
                cosine = camera.n @ light.axis
                gain = np.maximum(cosine, 0)+source['leaf_transmission']*np.maximum(-cosine, 0)
                factors.append(gain*visible)
            reference = (source['diffuse']+source['transmission'])[i]
            # Recheck the re-render and the decoded silhouette against the
            # original acquisition before embedding the compact image data.
            w = camera.rgb @ [.2126, .7152, .0722]
            assert np.allclose(np.array(factors) @ w/w.sum(), reference)
            assert np.array_equal(camera.owner[indices], camera.ids)
            views.append(dict(pixels=pack(indices, '<u2'), rgb=pack(np.rint(camera.rgb*255)),
                              factors=pack(np.rint(np.array(factors)*255)), reference=reference.tolist(),
                              area=float(source['area'][i]), coverage=float(1-source['substrate'][i])))
        return dict(name=name, size=size, views=views, c=fitted['response'],
                    offset=(phases[1]-phases[0])*360/cols)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', type=Path)
    p.add_argument('folder', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    report = json.loads((args.folder/'report.json').read_text())
    data = []
    for name in ('TallGrass', 'FloweringGrass', 'Fern'):
        doc = cbor2.loads((args.inputs/f'{name}.isodist').read_bytes())
        data.append(specimen(doc, args.folder, report['assets'][doc['uri']]))
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    with args.output.open('x', encoding='utf8') as out:
        out.write(template.replace('/*CAPTURES*/', json.dumps(data, separators=(',', ':'))))


if __name__ == '__main__':
    main()
