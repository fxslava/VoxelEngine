"""Pair two completed vg821_run full/time captures. Run outside GPU measurements."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def distribution(values):
    samples = sorted(values)
    if not samples:
        return None
    return dict(n=len(samples), p50=samples[(len(samples)-1)//2],
                p95=samples[math.ceil(.95*len(samples))-1], maximum=samples[-1])


def identify(meta, path):
    # Ignore machine-specific paths, retain camera, toggles, action script
    # contents and frame count. Quality/environment differences are listed
    # separately so pressure controls can still be paired.
    command = meta['command'][1:]
    for key in ('--profile-dump', '--capture-dir', '--terrain-script'):
        if key in command:
            i = command.index(key)
            del command[i:i+2]
    script = path/'actions.json'
    return command, json.loads(script.read_text()) if script.exists() else None


def analyze(path):
    meta = json.loads((path/'run.json').read_text())
    if meta['code'] != 0:
        raise ValueError(f'Failed replay in {path}')
    log = (path/'engine.log').read_text(encoding='utf-8-sig', errors='replace')
    logged = re.findall(r'DX12 terrain stride (\d+) bytes', log)
    stride = int(meta['env'].get('ISOLITH_VERTEX_BYTES', logged[0] if logged else 60))
    if (stride != 60 and not logged) or any(int(v) != stride for v in logged):
        raise ValueError(f'Vertex stride not confirmed in {path}')
    stages = defaultdict(Counter)
    ticks = {}
    for row in rows(path/'compute.csv'):
        tick = int(row['frame'])
        ticks[tick] = row
        stages[row['stage']][tick] += float(row['duration_us'])/1000
    if not ticks:
        raise ValueError(f'Missing compute timestamps in {path}')
    graphics = 'Render_Voxel_Shells_And_Tiles'
    for row in rows(path/'timeline.csv'):
        if row['lane'].startswith('GPU Graphics') and row['name'] == graphics:
            stages[graphics][int(row['frame'])+1] += (int(row['end_us'])-int(row['begin_us']))/1000

    signature = {tick: hashlib.sha256() for tick in ticks}
    payload = {k: Counter() for k in ('emission', 'emit_caps', 'copy_survivors')}
    live, submitted = Counter(), Counter()
    for row in rows(path/'compute.csv.pages.csv'):
        tick = int(row['frame'])
        if row['kind'] == 'waiting':
            continue
        valid = int(row['offset']) < 0xfffffffe
        fields = [row[k] for k in ('lod', 'x', 'y', 'z', 'revision', 'kind', 'body', 'draw')]
        signature[tick].update((','.join(fields) + f',{int(valid)}\n').encode())
        if not valid:
            continue
        body, draw = int(row['body']), int(row['draw'])
        live[tick] += max(body, draw)
        submitted[tick] += draw
        if int(ticks[tick]['reuse']):
            continue
        if row['kind'] == 'survivor':
            # Wave 8.2.1 copies every runnable survivor, including
            # equal-offset runs in the opposite half.
            legacy = body if int(row['previous_offset']) < 0xfffffffe else 0
            copied = int(row.get('copied', legacy))
            if not 0 <= copied <= body:
                raise ValueError(f'Invalid survivor count at {tick}')
            payload['copy_survivors'][tick] += copied * stride
        else:
            payload['emission'][tick] += body * stride
        payload['emit_caps'][tick] += max(0, draw-body) * stride
    for tick in ticks:
        if live[tick] != int(ticks[tick]['emitted']):
            raise ValueError(f'Body + cap count disagrees with GPU in {path}, tick {tick}')

    lod = {}
    if (path/'lod.csv').exists():
        for row in rows(path/'lod.csv'):
            lod[int(row['frame'])+1] = tuple(int(row[k]) for k in
                ['width', 'height', 'phase', 'terrain', 'untagged'] + [f'lod{i}' for i in range(11)])
    lighting = {}
    for key in ('shadowMs', 'giMs'):
        values = [float(v) for v in re.findall(r'\[Lighting\].*?\b' + key + r' (\S+)', log)]
        lighting[key] = distribution(v for v in values if v >= 0)
    info = dict(revision=meta['revision'], editor_sha256=meta['sha256'], scene=meta['scene'],
                stride=stride, peak_pair_view_bytes=2*stride*max(int(r['capacity']) for r in ticks.values()),
                peak_live_bytes=stride*max(live.values(), default=0), sampled_lighting_ms=lighting,
                ticks=len(ticks))
    return dict(info=info, meta=meta, signature={k:v.digest() for k,v in signature.items()},
                lod=lod, stages=stages, payload=payload, submitted=submitted)


def summarize(run, ticks):
    stages = run['stages']
    logical = {}
    for name, sizes in run['payload'].items():
        total = sum(sizes[t] for t in ticks)
        ms = sum(stages[name][t] for t in ticks)
        logical[name] = dict(bytes=total, stage_ms=ms,
                             payload_GB_s=total/(ms*1e6) if ms else None)
    stage_ms = {k:distribution(v[t] for t in ticks if t in v) for k,v in stages.items()}
    return dict(logical=logical, stage_ms=stage_ms,
                indirect_vertices=sum(run['submitted'][t] for t in ticks))


def images(a, b, same, raster):
    from PIL import Image, ImageChops
    result = []
    for tick in sorted(set(a) & set(b)):
        with Image.open(a[tick]) as left, Image.open(b[tick]) as right:
            if left.size != right.size:
                raise ValueError(f'Capture size differs at {tick}')
            delta = ImageChops.difference(left.convert('RGB'), right.convert('RGB'))
            r, g, blue = delta.split()
            peak = ImageChops.lighter(ImageChops.lighter(r,g), blue)
            hist = delta.histogram()
            pixels = delta.width * delta.height
            result.append(dict(frame_png=tick, same_draw_history=same.get(tick),
                               same_lod_histogram=raster.get(tick),
                               changed_pixels=pixels-peak.histogram()[0], pixels=pixels,
                               max_abs_channel=peak.getextrema()[1],
                               mean_abs_channel=sum((i%256)*v for i,v in enumerate(hist))/(3*pixels),
                               rms_channel=(sum((i%256)**2*v for i,v in enumerate(hist))/(3*pixels))**.5))
    return result


def compare(left, right):
    a, b = analyze(left), analyze(right)
    if identify(a['meta'], left) != identify(b['meta'], right):
        raise ValueError('Different camera, replay script or command settings')
    ea, eb = (r['meta']['env'] for r in (a,b))
    changed = {k:[ea.get(k), eb.get(k)] for k in sorted(ea.keys() | eb.keys())
               if ea.get(k) != eb.get(k) and not k.endswith(('_TRACE','_TIMELINE'))}
    def equal(key):
        return {t:a[key][t] == b[key][t] for t in a[key].keys() & b[key].keys()}
    same = equal('signature')
    if not same:
        raise ValueError('No common geometry ticks')
    matched = [t for t in same if same[t]]
    raster = equal('lod')
    files = [{int(p.stem[6:]):p for p in path.glob('frame-*.png') if p.stem[6:].isdigit()} for path in (left,right)]
    return dict(left=a['info'], right=b['info'], settings_changed=changed,
                common_ticks=len(same), matched_draw_ticks=len(matched),
                different_draw_ticks=sorted(t for t in same if not same[t]),
                common_raster_frames=len(raster),
                different_lod_histograms=sorted(t for t in raster if not raster[t]),
                common=[summarize(r,same) for r in (a,b)],
                matched=[summarize(r,matched) for r in (a,b)],
                unpaired_images=sorted(files[0].keys() ^ files[1].keys()),
                images=images(*files,same,raster) if all(files) else [],
                notes=['Each array uses left then right. Frame PNG N joins geometry tick N and raster frame N-1.',
                       'Matched ticks require identical ordered page keys, revisions, jobs, body sizes, draws and validity. Mask bits and vertex data are unavailable.',
                       'Payload rates divide logical bytes by elapsed GPU stages. Copies count one direction. No hardware throughput or occupancy is inferred.',
                       'Terrain pass includes G-buffer and enabled shadow/GI capture. Lighting log samples are sparse, delayed and cover each whole run.',
                       'RGB8 differences can include temporal history, lighting, asynchronous refinement and camera effects.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    parser.add_argument('--output', '-o', type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.left, args.right)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    print(args.output, report['matched_draw_ticks'], '/', report['common_ticks'],
          'matched ticks,', len(report['images']), 'image pairs')
