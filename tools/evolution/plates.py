"""Generate and render material sections. Run plates.py ROOT prepare, replay
plates with GEO_SAVE_RAW set and prefix plate, then plates.py ROOT render.

These are flat orthographic sections through editable Mountain material,
not terrain screenshots. Each full-resolution pixel trilinearly resolves
eight generated samples. Neighbor pages cover all Detail directions up to
four samples including the diagonal quality mode. Albedo, packed gradient,
support and AO come exclusively from the GPU. Use the same light, unit bump,
ambient, direct and specular terms as isolated lighting.hlsl at defaults.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import struct
import numpy as np
from PIL import Image

PIXELS = 256
GAIN = 32
# name, signed material LOD, tilt away from horizontal
SECTIONS = [
    ('Bedrock', -2, 0), ('Granite', -3, 90), ('Mixed', -2, 37),
    ('Talus', -3, 0), ('Gravel', -3, 37), ('Sand', -4, 0),
]
CORNERS = list(itertools.product((0, 1), repeat=3))
HALO = [d for d in itertools.product((-1, 0, 1), repeat=3) if 0 in d]


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def plane(section):
    tilt = np.radians(section['tilt'])
    normal = np.array([0., np.cos(tilt), np.sin(tilt)])
    down = np.array([0., -np.sin(tilt), np.cos(tilt)])
    xy = ((np.arange(PIXELS) + .5)/PIXELS - .5) * section['span_samples']
    q = (section['centre_grid'] + xy[:, None, None] * down
         + xy[None, :, None] * np.array([1., 0., 0.]))
    return q, normal


def prepare(root):
    sites = json.loads((root / 'sites.json').read_text())
    job = (root / 'p2048.bin').read_bytes()[:112]
    ox, oy, oz, step = struct.unpack_from('<4f', job, 80)
    for span in range(72, 39, -2):
        keys = set()
        sections = []
        for i, (name, lod, tilt) in enumerate(SECTIONS):
            pitch = step*2**lod
            grid = (np.array(sites[name]) - [ox, oy, oz]) / pitch
            section = dict(site=name, xyz=sites[name], tilt=tilt, lod=lod,
                           centre_grid=grid.tolist(), span_samples=span, metres=pitch*span,
                           pixel_origin=[PIXELS*(i % 3), PIXELS*(i // 3)])
            sections.append(section)
            q, _ = plane(section)
            # X is independent of the row and YZ are independent of the column.
            x = np.floor(q[0, :, 0]).astype(int)
            yz = np.floor(q[:, 0, 1:]).astype(int)
            xs = set(x//4) | set((x+1)//4)
            rows = {tuple(p) for d in itertools.product((0,1), repeat=2) for p in (yz+d)//4}
            keys.update((x0+a, y+b, z+c, lod) for x0 in xs for y, z in rows for a, b, c in HALO)
        if len(keys) <= 6500:
            break
    else:
        raise ValueError('Too many pages')
    jobs = b''.join(struct.pack('<4iI', *key, i) + job[20:]
                    for i, key in enumerate(sorted(keys, key=lambda k: k[::-1])))
    meta = dict(sections=sections, pages=len(keys), tile_px=PIXELS,
                jobs_sha256=hashlib.sha256(jobs).hexdigest(),
                description='Orthographic Mountain material sections, trilinear sampling with halo, '
                            'positive Y for horizontal sections, positive Z for vertical. '
                            'Tilt is degrees from horizontal. Synthetic page keys at captured sites '
                            'use the original grid and seed. Not full terrain renders.')
    (root / 'plates.bin').write_bytes(jobs)
    (root / 'plates.json').write_text(json.dumps(meta, indent=2))
    print(len(keys), 'pages', span, 'samples wide', meta['jobs_sha256'])


def taps(section, lookup):
    q, normal = plane(section)
    base = np.floor(q).astype(np.int32)
    frac = q-base
    fetch = []
    # Dense indirection only for this small window. Missing taps fail closed.
    origin = base.min((0, 1))//4
    size = (base.max((0, 1))+1)//4 - origin + 1
    table = np.full(tuple(size), -1, np.int32)
    for (x, y, z, lod), slot in lookup.items():
        if lod != section['lod']:
            continue
        p = np.array([x, y, z]) - origin
        if np.all((p >= 0) & (p < size)):
            table[tuple(p)] = slot
    for d in CORNERS:
        point = base + np.array(d, np.int32)
        slot = table[tuple(np.moveaxis(point//4 - origin, 2, 0))]
        if np.any(slot < 0):
            raise ValueError(f'Missing page at {section["site"]}')
        index = 64*slot + (point % 4) @ np.array([1, 4, 16], np.int32)
        weight = np.prod(np.where(d, frac, 1.-frac), axis=2)
        fetch.append((index, weight[:, :, None]))
    return normal, fetch


def shade(cache, samples):
    geometric, fetch = cache
    resolved = np.zeros((PIXELS, PIXELS, 11))
    for index, weight in fetch:
        resolved += samples[index] * weight
    gradient = resolved[:, :, 3:6]
    ao = np.maximum(.001, resolved[:, :, 6:7])
    gain = np.maximum(1., resolved[:, :, 7:].sum(axis=-1, keepdims=True))
    tangent = gradient - geometric * (gradient @ geometric)[:, :, None]
    normal = unit(geometric - gain*tangent)
    az, el = np.radians([-44., 37.])
    light = np.array([np.sin(az)*np.cos(el), np.sin(el), np.cos(az)*np.cos(el)])
    nl = np.maximum(0., normal @ light)[:, :, None]
    spec = np.maximum(0., normal @ unit(light + geometric))[:, :, None] ** 22
    base = resolved[:, :, :3]
    linear = base * ao * [.38, .411, .459] + (base + .04*spec) * nl * [1.05, 1., .945]
    return np.clip(linear, 0., 1.) ** (1./2.2)


def image(raw, pages, cache):
    if len(raw) != pages * 1280:
        raise ValueError('Wrong replay buffer size')
    encoded = np.frombuffer(raw, 'u1', count=pages*1024).reshape(-1, 16)
    samples = np.empty((len(encoded), 11))
    samples[:, :3] = (encoded[:, :3] / 255.)**2.2
    samples[:, 3:6] = (encoded[:, 4:7] - 128.) * (4./127.)
    samples[:, 6:] = encoded[:, 7:12] / 255.
    tiles = [shade(c, samples) for c in cache]
    return np.vstack((np.hstack(tiles[:3]), np.hstack(tiles[3:])))


def save(path, values):
    Image.fromarray(np.rint(np.clip(values, 0., 1.)*255.).astype('u1')).save(path)


def render(root):
    meta = json.loads((root / 'plates.json').read_text())
    jobs = (root / 'plates.bin').read_bytes()
    if hashlib.sha256(jobs).hexdigest() != meta['jobs_sha256']:
        raise ValueError('Changed plate keys')
    lookup = {tuple(j[:4]): j[4] for j in np.frombuffer(jobs, '<i4').reshape(-1, 28)}
    cache = [taps(section, lookup) for section in meta['sections']]
    ref = (root / 'plate-Ref.raw').read_bytes()
    reference = image(ref, meta['pages'], cache)
    candidates = {}
    for path in sorted(root.glob('plate-*.raw')):
        name = path.stem[len('plate-'):]
        raw = path.read_bytes()
        atlas = reference if raw == ref else image(raw, meta['pages'], cache)
        delta = np.abs(atlas-reference)
        save(root / f'plate-{name}.png', atlas)
        save(root / f'plate-{name}-diff.png', delta*GAIN)
        changed = np.any(np.rint(atlas*255.) != np.rint(reference*255.), axis=-1)
        candidates[name] = dict(raw_sha256=hashlib.sha256(raw).hexdigest(),
                                changed_pixels=int(changed.sum()),
                                mean_abs=float(delta.mean()), max_abs=float(delta.max()))
        print(name, candidates[name], flush=True)
    meta.update(candidates=candidates, amplification=GAIN,
                lighting='Orthographic. Default isolated geology lighting, unit exposure, '
                         'azimuth -44 deg, elevation 37 deg. Clamp linear values then gamma '
                         '1/2.2. Difference is absolute display-space RGB before rounding, '
                         'amplified and clamped. Changed pixels count after rounding.')
    (root / 'plate-render.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('mode', choices=['prepare', 'render'])
    args = cli.parse_args()
    (prepare if args.mode == 'prepare' else render)(args.root)
