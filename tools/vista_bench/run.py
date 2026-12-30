"""Compile and drive tools/evolution/replay.cpp with Vista-specific jobs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import struct
import sys
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
VARIANTS = {
    'Ref': ['REFERENCE'],
    'Generate': [],                   # Identical receiver to Ref
    'Cluster': ['CLUSTER'],
    'Grain': ['GRAIN'],
    'AO': ['AO'],
    'Normal': ['NORMAL'],
    'Reflectance': ['REFLECTANCE'],
    'Table': ['REFLECTANCE','TABLE'],
    'StatisticalTable': ['COMPLETE','TABLE'],
    'Palette4': ['PALETTE', 'BINS=4'],
    'Palette8': ['PALETTE'],
    'Palette16': ['PALETTE', 'BINS=16'],
    'Statistical': ['COMPLETE'],
    'Projected': ['COMPLETE', 'PROJECTED'],
}
SPECIES = ['ShortGrass', 'DryGrass', 'FloweringGrass']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantiles(fp, n):
    if fp.get('palette'):
        colors = np.asarray(fp['palette'], dtype=np.float64)
    else:
        colors = np.frombuffer(fp['mips'][0]['color'], 'u1').reshape(-1, 4) / 255.
    colors = colors[colors[:, 3] > 0]
    colors = colors[np.argsort(colors[:, :3] @ [.2126, .7152, .0722], kind='stable')]
    # Exact linear mean over each equal-probability bin, splitting boundary weights.
    edges = colors[:, 3].cumsum()
    edges /= edges[-1]
    cdf = np.r_[0., edges]
    signal = np.vstack([np.zeros(3), (np.diff(cdf)[:, None]*colors[:, :3]).cumsum(axis=0)])
    return n*np.diff(np.array([np.interp(np.linspace(0, 1, n+1), cdf, col)
                               for col in signal.T]).T, axis=0)


def prepare(library, output, pages, optics=None):
    import cbor2
    if not 256 <= pages <= 16384:
        raise ValueError('Use 256..16384 pages')
    jobs = bytearray(112*pages)
    for slot in range(pages):
        # Signed XZ patch of one physical LOD, with 64 test samples per brick.
        struct.pack_into('<4iI', jobs, slot*112, slot % 128 - 64, 0, slot//128 - pages//256, 1, slot)
        struct.pack_into('<4f', jobs, slot*112+80, 0., 0., 0., 1/64.)
    # Three active species double as the mask (3) of replay's empty legacy
    # field directory. Keep bytes 80..143 zero. Byte 64 is replay's page count.
    data = bytearray(4288 + 48 + 3*28*16)
    struct.pack_into('<If', data, 0, 3, .24)
    struct.pack_into('<I', data, 4240, 1)
    manifest = {}
    for i, name in enumerate(SPECIES):
        path = library/(name+'.isodist')
        doc = cbor2.loads(path.read_bytes())
        fp = doc['footprint']
        stats = fp['stats']
        row = 144+i*128
        struct.pack_into('<4f', data, row+32, -100., 100., .85, 1.15)
        struct.pack_into('<2f', data, row+48, fp['width'], fp['depth'])
        struct.pack_into('<2f', data, row+72, doc['minScale'], doc['maxScale'])
        struct.pack_into('<f', data, row+104, stats['coverage'])
        struct.pack_into('<4f', data, 4288+16*i, *fp.get('response', [.68,.16,.24,.18]))
        for n in [4, 8, 16]:
            for b, color in enumerate(quantiles(fp, n)):
                struct.pack_into('<3f', data, 4336+448*i+16*(n-4+b), *color)
        manifest[name] = dict(sha256=digest(path), version=doc['version'])
        if not i:
            side = fp['resolution']
            mip = fp['mips'][0]
            packed = np.empty((side*side, 3), dtype='<u4')
            packed[:, 0] = np.frombuffer(mip['color'], '<u4')
            packed[:, 1] = np.frombuffer(mip['normals'], '<u4')
            if 'vista' in mip:
                packed[:, 2] = np.frombuffer(mip['vista'], '<u4')
            else:
                # Explicit v2 control. No ground occlusion is implied by alpha.
                packed[:, 2] = 0x00a8ffff
            struct.pack_into('<II', data, 4256, side, side)
            data.extend(packed.tobytes())
            manifest[name].update(side=side, measured_channels='vista' in mip)
    if optics:
        sys.path.insert(0, str(HERE.parent))
        from vista_optics_fit import isotropic, nnls, features, y
        struct.pack_into('<I', data, 4264, len(data))
        for i, name in enumerate(SPECIES):
            source = optics/(name+'-train.npz')
            with np.load(source) as train:
                response = y(train)
                c = nnls(features(train, 'h4'), response)
                lut = isotropic(response).astype('<f2')
            if lut.shape != (6,6,10) or not np.isfinite(lut).all():
                raise ValueError('Unexpected LUT for '+name)
            struct.pack_into('<4f', data, 4288+16*i, *c)
            data.extend(lut.tobytes())
            manifest[name]['optics'] = digest(source)
    (output/'jobs.bin').write_bytes(jobs)
    (output/'fields.bin').write_bytes(data)
    return manifest


def build(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    ids = list(dict.fromkeys(['Ref', *(args.variants or VARIANTS)]))
    tables = [k for k in ids if 'TABLE' in VARIANTS[k]]
    if not args.optics:
        if tables and args.variants:
            raise ValueError('Table variants require --optics')
        ids = [k for k in ids if k not in tables]
    if len(ids) < 2:
        raise ValueError('Provide at least one candidate')
    assets = prepare(args.library, root, args.pages, args.optics)
    source = REPO/'tools/evolution/replay.cpp'
    subprocess.run(['cl','/nologo','/O2','/EHsc','/std:c++17',source,
                    '/Foreplay.obj','/Fereplay.exe','d3d12.lib','dxgi.lib'], cwd=root, check=True)
    hashes = {}
    for name in ids:
        folder = root/name
        folder.mkdir()
        for stage in ['Bake', 'Detail']:
            defines = VARIANTS[name].copy()
            if not any(k.startswith('BINS=') for k in defines):
                defines.append('BINS=8')
            obj = folder/(stage+'.dxil')
            subprocess.run(['dxc','-E',stage,'-T','cs_6_2','-O3','-WX','-Qstrip_reflect',
                            '-I',REPO/'src/shaders', *['-D'+k for k in defines],
                            '-Fo',obj,HERE/'vista.hlsl'], cwd=root, check=True)
            hashes[str(obj.relative_to(root))] = digest(obj)
    for name in ['jobs.bin','fields.bin','replay.exe']:
        hashes[name] = digest(root/name)
    revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    meta = dict(commit=revision, pages=args.pages, assets=assets, variants=ids,
                shader=digest(HERE/'vista.hlsl'), replay=digest(source), hashes=hashes,
                includes={p.name:digest(p) for p in (REPO/'src/shaders').glob('*.hlsli')
                          if p.stem.startswith(('geo','vista'))})
    (root/'bench.json').write_text(json.dumps(meta,indent=2))


def check_response(values, raw, pages, name, fields):
    # Reconstruct both response forms independently at sparse probe directions.
    probes = np.arange(0, pages*64, max(1, pages//4))
    moments = np.memmap(raw, '<f4', 'r', offset=pages*1024, shape=(pages,37))
    weights = moments[probes//64, :3] * [.55,.32,.13]
    weights /= weights.sum(axis=1,keepdims=True)
    light = values[probes, 1:].astype('f8')
    k = (probes//64//128 - pages//256)*4 + probes%64//16
    z = np.mod((k+.81)*(1/32)*.7, 1.)-.5
    view = np.column_stack([np.full_like(z, -.8), np.full_like(z, .15), z])
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    if name == 'Reflectance':
        coeff = np.memmap(fields, '<f4', 'r', offset=4288, shape=(3,4))
        cosine = np.einsum('ij,ij->i',light,view)
        basis = np.column_stack([light[:,1],np.ones_like(z),np.maximum(0.,-cosine)**4,
                                 (.5+.5*cosine)**2])
        expected = np.sum(basis*(weights@coeff), axis=1)
    else:
        offset = int(np.memmap(fields, '<u4', 'r', offset=4264, shape=1)[0])
        lut = np.memmap(fields, '<f2', 'r', offset=offset, shape=(3,6,6,10))
        phi = np.arctan2(light[:,2],light[:,0])-np.arctan2(view[:,2],view[:,0])
        position = np.column_stack([np.clip(6*view[:,1]-.5,0,5),
                                    np.clip(6*light[:,1]-.5,0,5),phi*5/np.pi-.5])
        base = np.floor(position).astype(int)
        delta = position-base
        expected = np.zeros_like(z)
        for bit in np.ndindex(2,2,2):
            i,j,k = ((base+bit) % [6,6,10]).T
            coefficient = (weights*lut[:,i,j,k].T).sum(axis=1)
            expected += np.prod(np.where(bit,delta,1.-delta),axis=1)*coefficient
    error = float(np.max(abs(expected-values[probes,0])))
    if not np.isfinite(error) or error > 2e-4:
        raise ValueError(f'{name} transfer error {error}')
    return error


def validate(raw, pages, name, fields):
    values = np.fromfile(raw, '<f4', count=pages*256).reshape(-1, 4)
    if values.shape != (pages*64, 4) or not np.isfinite(values).all() or np.ptp(values) == 0:
        raise ValueError('Non-finite or empty result for '+name)
    if name == 'Generate':
        scratch = np.fromfile(raw, '<f4', count=pages*37, offset=pages*1024).reshape(pages,37)
        if not (np.all(scratch[:, :3] > 0) and np.all(scratch[:,3:32] == 0)):
            raise ValueError('Unexpected active layer moments')
    if name == 'AO' and (values[:, :2].min() < .269 or values[:, :2].max() > 1.001):
        raise ValueError('AO outside visibility bounds')
    if name == 'Normal' and not np.allclose(np.linalg.norm(values[:, :3],axis=1), 1., atol=.0001):
        raise ValueError('Invalid normal')
    if name in ('Statistical','StatisticalTable','Projected') and values.min() < 0:
        raise ValueError('Negative light or roughness')
    stats = dict(mean=values.mean(axis=0,dtype='f8').tolist(),
                 sha256=hashlib.sha256(values).hexdigest())
    if name in ('Reflectance','Table'):
        stats['peak_transfer_error'] = check_response(values,raw,pages,name,fields)
    return stats


def measure(args):
    root = args.output.resolve()
    meta = json.loads((root/'bench.json').read_text())
    for file, signature in meta['hashes'].items():
        if digest(root/file) != signature:
            raise ValueError('Stale benchmark input '+file)
    ids = meta['variants']
    if args.rounds < 4 or args.rounds % 2:
        raise ValueError('Use an even count of at least four rounds')
    env = dict(os.environ, GEO_ADAPTER=args.adapter, GEO_PAIR_SEED='153', GEO_SAVE_RAW='1')
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        prefix = Path(tmp)/'test'
        with (root/'timings.csv').open('x') as csvfile, (root/'device.log').open('x') as log:
            subprocess.run([root/'replay.exe','jobs',str(args.rounds),'1',prefix,*ids], cwd=root,
                           stdout=csvfile, stderr=log, check=True, env=env)
        rows = list(csv.DictReader((root/'timings.csv').open()))
        results = {}
        for name in ids:
            subset = [r for r in rows if r['id']==name]
            if sorted(int(r['round']) for r in subset) != list(range(-2, args.rounds)):
                raise ValueError('Missing samples for '+name)
            if any(int(r['unstable_bytes']) for r in subset):
                raise ValueError('Unwritten bytes or nondeterministic output for '+name)
            stats = validate(Path(f'{prefix}-{name}.raw'), meta['pages'], name, root/'fields.bin')
            for stage in ['bake','detail','total']:
                samples = [float(r[stage+'_us']) for r in subset if int(r['round'])>=0]
                stats[stage+'_us'] = statistics.median(samples)
                stats[stage+'_p95_us'] = float(np.percentile(samples,95))
            results[name] = stats
            print(f"{name:<16} {stats['bake_us']:8.2f} us bake   {stats['detail_us']:8.2f} us resolve")
        if 'Generate' in results and results['Ref']['sha256'] != results['Generate']['sha256']:
            raise ValueError('Mismatched write controls')
    summary = dict(pages=meta['pages'], rounds=args.rounds, device=(root/'device.log').read_text(),
                   samples_per_dispatch=meta['pages']*64, results=results)
    (root/'summary.json').write_text(json.dumps(summary,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    a = commands.add_parser('build')
    a.add_argument('output', type=Path)
    a.add_argument('library', type=Path)
    a.add_argument('--optics', type=Path, help='Vista optics training directory')
    a.add_argument('--pages', type=int, default=8192)
    a.add_argument('--variants', nargs='+', choices=VARIANTS)
    a.set_defaults(run=build)
    b = commands.add_parser('measure')
    b.add_argument('output', type=Path)
    b.add_argument('--rounds', type=int, default=24)
    b.add_argument('--adapter', default='RTX 5070')
    b.set_defaults(run=measure)
    args = parser.parse_args()
    args.run(args)
