"""Audit Wave 9 receipts and write a relative, offline viewer. Run from a resolved checkout.

python -B tools/w9_report.py ../reports [--inputs out/dev/src/editor/inputs.json]
The report reads original scene descriptors and the saved payloads. It never runs the editor.
"""
import argparse
import csv
import hashlib
from html import escape
import json
from pathlib import Path
import re
import statistics

import numpy as np
from PIL import Image

from cine_perf import parse_events


def check(ok, context):
    if not ok:
        raise ValueError(f'Wave 9 evidence mismatch: {context}')


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def log(path):
    return (path/'engine.log').read_text(encoding='utf-8-sig', errors='replace')


def receipt(folder, backend='dx12'):
    run = load(folder/'run.json')
    env, text = run['env'], log(folder)
    check(run['ok'] and run['exitCode'] == 0 and not run['errors'], folder)
    check('Frame limit reached' in text and 'RTX 5070' in text, folder)
    check(('DX12 Compute |' if backend == 'dx12' else 'CUDA Manager') in text, folder)
    check(env['ISOLITH_PRESET'] == '9' and env['ISOLITH_QUALITY'] == '2', folder)
    check(run['command'][2] == backend and run['events']['GPU frame']['n'] > 0, folder)
    return run


def generation(folder):
    saved = load(folder/'saved.scene')
    snap = saved['voxelSnapshot']
    check(re.fullmatch('[a-f0-9]{16}', snap['id']), folder)
    check(saved['voxelMasks']['snapshot'] and saved['voxelMasks']['file'] == 'masks.vvm', folder)
    return saved, folder/'saved.layers'/snap['id']


def verify_scenes(root, inputs, manifest):
    assets = inputs['assets']
    check(manifest['inputOids'] == {k: v['oid'] for k, v in assets.items()}, 'input IDs')
    originals = {k: Path(v['source']) for k, v in assets.items() if k.endswith('.scene')}
    originals.update({p.as_posix(): p for p in Path('tests/fixtures').rglob('*.scene')})
    check(originals.keys() == manifest['scenes'].keys(), 'inventory')
    for tag in ('base-limit', 'scenes'):
        failure = load(root/tag/'CraterLandscape/run.json')
        check(not failure['ok'] and '128 nodes' in str(failure['errors']), tag)
    result = []
    for key, src in sorted(originals.items()):
        meta = manifest['scenes'][key]
        name = ('fixture-' if key.startswith('tests/') else '') + Path(key).stem
        tag = {'CraterLandscape': 'extended', 'MountainCaves': 'check'}.get(name, 'scenes')
        folder = root/tag/name
        first, second = receipt(folder), receipt(folder/'reopen')
        check(first['command'][4] == key and second['command'][4] == str(folder/'saved.scene'), name)
        check('--save-scene: wrote' in log(folder), name)
        for directory in (folder, folder/'reopen'):
            with Image.open(directory/'frame-45.png') as image:
                image.verify()
        target = root/'converted'/key
        converted, original = load(target), load(src)
        binding = converted.pop('voxelMasks')
        check(converted == original and binding['file'] == meta['dataset'], name)
        check(sha(src) == meta['inputSha256'] and sha(target) == meta['outputSha256'], name)
        saved, gen = generation(folder)
        check(saved['voxelMasks']['channelNames'] == binding['channelNames'], name)
        # Editor serialization may materialize defaults or migrate legacy nodes.
        # Check identities and component retention without assuming entity order.
        by_id = {e['uuid']: e for e in saved['entities']}
        check(len(by_id) == len(saved['entities']), name)
        for e in original['entities']:
            check(e.keys() <= by_id[e['uuid']].keys(), (name, e['uuid']))
        snapshot = original.get('voxelSnapshot', {})
        for rev in ('revision', 'terrainRevision'):
            check(snapshot.get(rev, 0) == saved['voxelSnapshot'].get(rev, 0), (name, rev))
        files = saved['voxelSnapshot']['files']
        layers = {Path(k).name: k for k in meta['sidecars'] if k.endswith(('.voxel', '.vta', '.vxd'))}
        check(set(files) == set(layers) | {'masks.vvm'}, name)
        expected = {}
        for file, k in layers.items():
            expected[file] = manifest['inputOids'].get(k) or manifest['localDependencies'][k]['sha256']
        expected['masks.vvm'] = sha(target.with_name(binding['file']))
        hashes = {}
        for file, digest in expected.items():
            check((gen/file).stat().st_size == files[file]['bytes'], (name, file, 'length'))
            hashes[file] = sha(gen/file)
            check(hashes[file] == digest, (name, file, 'SHA-256'))
        result.append(dict(name=name, run=folder.relative_to(root).as_posix(), exe=first['exe'],
                           entities=len(original['entities']), savedEntities=len(by_id),
                           dataset=meta['dataset'], sidecars=meta['sidecars'], hashes=hashes,
                           gpuMs=[run['events']['GPU frame']['median'] for run in (first, second)]))
    return result


def sculpt(root):
    folder = root/'sculpt/MountainCaves'
    other = root/'intersection/MountainCaves'
    for f in (folder, folder/'reopen', other):
        receipt(f)
    check(load(folder/'actions.json') == load(other/'actions.json') == load(Path('tools/w9_sculpt.json')), folder)
    saved, gen = generation(folder)
    check(saved['voxelSnapshot']['terrainRevision'] == 293, folder)
    check(sha(gen/'masks.vvm') == sha(root/'converted/assets/scenes/Mountain.L2.vvm'), folder)
    heights = re.findall(r'\[TerrainRay\].*result 0 point \S+ (\S+) ', log(folder))
    check(len(heights) == 2 and float(heights[0])-float(heights[1]) > 1, folder)
    rows = []
    for action in load(folder/'actions.json'):
        if action['op'] != 'capture':
            continue
        label, frame = action['label'], action['atFrame']+1
        check(f'[ModelCapture] {label} frame {frame}' in log(folder), label)
        image = f'frame-{frame}.png'
        with Image.open(folder/image) as shot, Image.open(other/image) as diag:
            roi = np.asarray(shot)[328:392, 608:672, :3]
            rgb = np.asarray(diag)[328:392, 608:672, :3].mean(axis=(0, 1))
            mean = float(roi.mean())
        expected = {'raised': 0, 'excavated': 2, 'redo': 2}.get(label, 1)
        check(rgb.argmax() == expected and (mean > 200 if expected == 1 else mean == 0), label)
        rows.append(dict(label=label, frame=frame, gray=mean, rgb=rgb.tolist()))
    with Image.open(folder/'reopen/frame-490.png') as reopened:
        check(np.asarray(reopened)[328:392, 608:672, :3].max() == 0, 'reopened excavation')
    return dict(captures=rows, heights=list(map(float, heights)))


def residency(root):
    results = {}
    for case in ('L2/Mountain', 'L3/Mountain', 'rgba/Mountain', 'overlay/Mountain',
                 'overlay/MountainCaves', 'pressure/Mountain'):
        path = root/case
        receipt(path)
        with (path/'masks.csv').open() as stream:
            rows = [{k: int(v) for k,v in row.items()} for row in csv.DictReader(stream)]
        for i, row in enumerate(rows):
            check(row['frame'] == i and row['errors'] == 0 and row['resident'] <= row['capacity'] and
                  row['resident'] + row['evictions'] == row['uploads'] <= row['misses'], (case, i))
        last = rows[-1]
        check(last['resident'] == last['capacity'] and last['uploads'] == last['misses'], case)
        first = next(r['frame'] for r in rows if r['resident'] == r['capacity'])
        results[case] = dict(last, firstFull=first)
        if 'pressure' in case:
            check(last['evictions'] and last['cache_hits'] and last['cache_evictions'], case)
            results[case]['passes'] = [
                {k: rows[end][k] - rows[start][k] for k in ('uploads', 'cache_hits', 'cache_reads', 'evictions')}
                for start, end in [(54, 117), (117, 180), (180, 244)]]
    return results


def flights(root):
    results = []
    for scene in ('Mountain', 'MountainCaves'):
        for case in ('control', 'off', 'control2', 'off2', 'overlay', 'final-control', 'final-off', 'final-overlay'):
            folder = root/case/scene
            if case.startswith('final-') and not (folder/'run.json').exists():
                continue
            run = receipt(folder)
            check(load(folder/'actions.json') == load(root/'control'/scene/'actions.json'), folder)
            summary = (folder/'profile.csv').read_text()
            check('frames 120 (125..244)' in summary and 'dropped events 0' in summary, folder)
            events = parse_events(folder/'profile.csv.frames.csv', 50)
            check(events['GPU frame'] == run['events']['GPU frame'], folder)
            overlay = events.get('Pass VoxelMask_Overlay')
            check(bool(overlay) == ('overlay' in case), folder)
            results.append(dict(scene=scene, case=case, exe=run['exe'], cpuAvg=float(summary.splitlines()[1].split()[3]),
                                gpu=events['GPU frame'], overlay=overlay))
    return results


def table(headers, data):
    heading = ''.join(f'<th>{escape(x)}</th>' for x in headers.split('|'))
    rows = ''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in data)
    return f'<div class="scroll"><table><thead><tr>{heading}</tr></thead><tbody>{rows}</tbody></table></div>'


def link(path, label):
    return f'<a href="../{escape(path)}">{escape(label)}</a>'


def picture(path, label):
    return f'<a href="../{path}"><img loading="lazy" src="../{path}" alt="{label}"></a>'


def compare(title, left, right, labels='L2 · L3'):
    return f"""<figure><figcaption>{title}<b>{labels}</b></figcaption>
    <div class="wipe"><img loading="lazy" src="../{right}" alt="Right comparison">
    <img loading="lazy" src="../{left}" alt="Left comparison"><i></i>
    <input aria-label="{title} split" type="range" min="0" max="100" value="50"
           oninput="this.parentNode.style.setProperty('--pos',this.value+'%')"></div></figure>"""


STYLE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Wave 9 · Virtual voxel masks</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:32px 4vw 80px;max-width:1390px;background:#10181a;color:#ecf0ea;
font:16px/1.5 system-ui,sans-serif}h1{font-size:clamp(34px,5vw,68px);letter-spacing:-.05em;line-height:1;margin:18px 0}
h2{font-size:30px;letter-spacing:-.03em;margin:48px 0 8px;padding-top:24px;border-top:1px solid #485450}
p{max-width:84ch;color:#bacdc7}a,b,strong{color:#8ce5b5}a{text-underline-offset:4px}nav{display:flex;flex-wrap:wrap;gap:22px}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid #354442;padding:9px 10px;white-space:nowrap}td:first-child,th:first-child{text-align:left}
th{font-weight:500;color:#91aaa2}tbody tr:hover{background:#20312e}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:20px}
figure{margin:8px 0}figcaption{display:flex;justify-content:space-between;margin-bottom:8px}
img{display:block;width:100%;height:auto}.wipe{position:relative;--pos:50%}.wipe img+img{position:absolute;inset:0;
clip-path:inset(0 calc(100% - var(--pos)) 0 0)}.wipe i{position:absolute;left:var(--pos);top:0;bottom:0;
width:2px;background:white}.wipe i:after{content:"↔";position:absolute;top:50%;background:white;color:black;
transform:translate(-50%,-50%);border-radius:100%;font:bold 20px/32px system-ui;width:32px;text-align:center}
input{position:absolute;inset:0;width:100%;height:100%;margin:0;opacity:0;cursor:ew-resize}
.wipe:focus-within{outline:2px solid #8ce5b5}.strip{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}
summary{cursor:pointer;color:#8ce5b5}small{color:#c3d4c8}code{color:#e8c794}
</style><body><strong>ISOLITH &nbsp; / &nbsp; WAVE 9 &nbsp; / &nbsp; DX12 RELEASE</strong>
<h1>Virtual voxel masks</h1><p>GeForce RTX 5070 · 1280 × 720 · Cinematic · Terrain profile set to Authored</p>
<nav><a href="#visual">Compare</a><a href="#edits">Sculpt</a><a href="#quality">Compression</a>
<a href="#memory">Residency</a><a href="#flight">Flights</a><a href="#scenes">Scenes</a>
<a href="audit.json">Audit JSON</a></nav>"""


def render(root, report, manifest, fidelity):
    out = [STYLE]
    add = out.append
    add('<h2 id="visual">Mountain at two resolutions</h2><p>Drag a divider to compare the same camera. '
        'The left side uses the finer L2 grid. The last comparison isolates the BC7 path at L2.</p>')
    pairs = [('Mountain · overlay', 'L2/Mountain', 'L3/Mountain'),
             ('MountainCaves · overlay', 'L2/MountainCaves', 'L3/MountainCaves'),
             ('Mountain · steep slope', 'steep2/Mountain', 'steep3/Mountain'),
             ('Mountain · close grayscale', 'near2/Mountain', 'near3/Mountain'),
             ('Mountain · codec check', 'near2/Mountain', 'rgba/Mountain')]
    for title, a, b in pairs:
        left, right = receipt(root/a), receipt(root/b)
        check(left['command'][13:21] == right['command'][13:21], title)
        add(compare(title, a+'/frame-135.png', b+'/frame-135.png',
                    'BC7 · RGBA8' if b.startswith('rgba') else 'L2 · L3'))
    add('<h2>Underground transition</h2><div class="grid">')
    receipt(root/'cave/MountainCaves')
    for action in load(root/'cave/MountainCaves/actions.json'):
        if action['op'] == 'capture':
            label = escape(action['label'].capitalize())
            add(f'<figure><figcaption>{label}</figcaption>' +
                picture(f"cave/MountainCaves/frame-{action['atFrame']+1}.png", label)+'</figure>')
    add('</div><h2 id="edits">A stationary field through six edits and checks</h2>')
    a, b = report['sculpt']['heights']
    add(f'<p>MountainCaves · 1 m vertical tolerance. A downward ray at X −105.47, Z 19.53 hit Y {a:.6f} m '
        f'before excavation and {b:.6f} m afterward. The surface dropped {a-b:.6f} m. Each pair shows '
        'grayscale weight and the attachment diagnostic. Green is attached, red is above tolerance and blue '
        'is below. Values are mean grayscale bytes in the center 64 × 64 pixels.</p>')
    for item in report['sculpt']['captures']:
        label, frame = item['label'].capitalize(), item['frame']
        add(f'<figure><figcaption>{label} · frame {frame}<b>{item["gray"]:.3f} / 255</b></figcaption><div class="strip">')
        for case in ('sculpt', 'intersection'):
            add(picture(f'{case}/MountainCaves/frame-{frame}.png', label+' '+case))
        add('</div></figure>')
    add('<p>Revision 293 retained the original mask SHA-256. The reopened excavation still measured zero '
        'throughout the center square.</p>')
    add(compare('Excavation retained', 'sculpt/MountainCaves/frame-490.png',
                'sculpt/MountainCaves/reopen/frame-490.png', 'Saved · reopened'))
    add('<h2 id="quality">Storage and quality</h2>')
    add(f'<p>Conversion took {manifest["seconds"]:.4f} s including {manifest["sourceSeconds"]:.4f} s for source '
        'processing. Each LOD time includes rasterization, diagnostics and the BC7 file. The reference writes '
        'are included in the total. Full-file bytes include index, support and surface heights.</p>')
    add(table('LOD|Pitch m|Seconds|Pages|Occupied cells|BC7 B|RGBA8 B|Weight MAE|Within 1 m|Steep within 1 m',
              [[name, d['pitch'], f'{d["seconds"]:.4f}', f'{d["pages"]:,}', f'{d["occupiedFraction"]:.2%}',
                f'{d["bytes"]:,}', f'{d["rgba8Bytes"]:,}', f'{d["weightMaeL0"]:.6f}', f'{d["within1m"]:.4%}',
                f'{d["steepWithin1m"]:.4%}'] for name,d in manifest['datasets'].items() if name.startswith('Mountain.')]))
    add('<p>Prefer L2. Its complete center lattice has lower mean weight error and better steep-slope attachment. '
        'Each steep subset spans at least three Y cells in that grid. Neither conservative shell missed an active '
        'L0 sample. These bake checks precede compression, mesh LOD and runtime residency.</p>')
    scores = []
    for case in ('Mountain.L2', 'Mountain.L3', 'independent_ramps', 'independent_noise'):
        data = fidelity[case]
        raw = data['raw']
        v = data.get('supported_only', raw)
        def metric(values):
            return values[0] if case.startswith('Mountain') else statistics.mean(values)
        scores.append([case, f'{metric(v["mae"]):.6f}',
                       *(f'{metric(v["thresholds_u8"][t]["error_rate"]):.4%}' for t in ('26','64','128','192')),
                       f'{raw["empty_texels_with_leak"]:,} / {raw["empty_texels"]:,}',
                       f'{sum(raw["zero_samples_with_leak"]):,} / {sum(raw["zero_samples"]):,}'])
    add(table('BC7 vs RGBA8|MAE|Error ≥26|≥64|≥128|≥192|Empty leaks|Zero lane leaks', scores))
    add('<p>Mountain errors cover supported R samples. Synthetic errors average four independent channels. '
        'Leak counts use all raw samples, before the support test. Mode 6 protects fully empty texels in these '
        'fixtures but shares interpolation indices across channels. Keep RGBA8 available for independent masks. '
        +link('fidelity.json','Per-channel measurements')+'</p>')
    add('<h2 id="memory">Streaming and memory</h2>')
    add(table('Trace|Full frame|Resident|Capacity|GPU B|Staging B|CPU index B|LRU B|Requests|GPU evictions|LRU evictions',
              [[link(k+'/masks.csv', k), d['firstFull'], *(f'{d[field]:,}' for field in
              ('resident','capacity','gpu_bytes','staging_bytes','index_bytes','cache_bytes','misses','evictions','cache_evictions'))]
               for k,d in report['residency'].items()]))
    add('<p>The GPU allocation includes the hash directory. Staging and CPU directory/cache allocations are '
        'separate. Planning scratch and process overhead are excluded. Full frame is the first zero-based '
        'frame at capacity. The traces show no read errors. Orange marks pending pages under pressure.</p>')
    add(table('4,096 slots|Uploads|GPU evictions|CPU hits|Page reads',
              [[label, d['uploads'],d['evictions'],d['cache_hits'],d['cache_reads']] for label,d in
               zip(('Outbound · 55–117','Return · 118–180','Repeat · 181–244'), report['residency']['pressure/Mountain']['passes'])]))
    add('<p>Counts include settling after each flight segment. The cold process first loads its initial pool '
        'before this table. The return and repeat reuse the same caches. The OS disk cache was uncontrolled.</p>')
    add('<div class="strip">'+picture('pressure/Mountain/frame-85.png','Outbound residency')+
        picture('pressure/Mountain/frame-210.png','Repeat residency')+'</div>')
    add('<h2 id="flight">Flight timing</h2><p>Each run follows the same 245-frame route. The profiler retained '
        'frames 125–244. GPU spans require complete scene, thumbnail and UI timestamps. Control uses the '
        'baseline executable. Off uses a migrated scene with visualization disabled. Compare within each pair '
        'because CPU pacing changed between sessions.</p>')
    values = []
    refs = {}
    for d in report['flights']:
        scene, case = d['scene'], d['case']
        gpu = d['gpu']
        if 'control' in case:
            refs[scene] = d
        delta = '—'
        if 'off' in case:
            delta = f'{gpu["median"]/refs[scene]["gpu"]["median"]-1:+.2%}'
        values.append([link(f'{case}/{scene}/run.json', scene), case, d['exe'][:8], gpu['n'],
                       f'{d["cpuAvg"]:.4f}', f'{gpu["median"]:.4f}', f'{gpu["p95"]:.4f}', delta,
                       f'{d["overlay"]["median"]:.5f}' if d['overlay'] else '—'])
    add(table('Scene|Run|EXE SHA|GPU n|CPU avg ms|GPU p50 ms|GPU p95 ms|Off Δ p50|Mask p50 ms', values))
    add('<p>The off runs contain no mask pass. The first Mountain pair slowed materially and the second changed '
        'little. The measured variation leaves a regression-free performance claim unresolved. Mask p50 includes '
        'the complete overlay pass. No isolated texture-sampling timestamp was recorded.</p>')
    add('<h2 id="scenes">Scene migration</h2>')
    add(f'<p>{len(report["scenes"])} scenes and fixtures rendered, saved and reopened. Each conversion retained '
        'all original JSON fields. Saved snapshots retained source entity IDs and component keys. The audit '
        'matched every VVM and stored terrain/voxel payload against its source SHA-256. Open and reopen GPU '
        'medians are smoke samples. They include save work and are unsuitable for regression comparisons.</p>')
    add(table('Scene|Dataset|Entities in → out|Stored layers|Open GPU ms|Reopen GPU ms|EXE SHA',
              [[link(s['run']+'/run.json', s['name']), escape(s['dataset']), f'{s["entities"]} → {s["savedEntities"]}',
                len(s['hashes'])-1, f'{s["gpuMs"][0]:.3f}', link(s['run']+'/reopen/run.json',f'{s["gpuMs"][1]:.3f}'),
                s['exe'][:8]] for s in report['scenes']]))
    add('<p>CraterLandscape hit the 128-node limit on '+link('base-limit/CraterLandscape/run.json','baseline')+
        ' and the first candidate. The extended run retained all 1,682 entities. Legacy rock_smoke added a '
        'procedural layer and union. The two voxelized scenes depend on pinned local frozen layers. '
        'Runs used different executable revisions. File verification establishes data retention, not identical '
        'lighting or rendered pixels at every camera.</p>')
    add('<p>'+link('native3.log','491 native tests passed')+' · '+link('cuda-smoke.log','CUDA smoke checks passed')+
        ' on Mountain and MountainCaves with masks disabled. '
        +link('converted/migration.json','Scene, source and dataset inventory')+'</p></body></html>')
    return '\n'.join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', type=Path)
    parser.add_argument('--inputs', type=Path, default=Path('out/dev/src/editor/inputs.json'))
    parser.add_argument('--name', default='review', help='New subdirectory of reports')
    args = parser.parse_args()
    root = args.reports.resolve()
    check(re.fullmatch('[a-zA-Z0-9_-]+', args.name), 'review directory')
    dest = root/args.name
    if dest.exists():
        raise FileExistsError(dest)
    manifest = load(root/'converted/migration.json')
    fidelity = load(root/'fidelity.json')
    for name in ('Mountain.L2', 'Mountain.L3'):
        d = manifest['datasets'][name]
        check(d['missedSupportL0'] == 0 and d['pages'] == fidelity[name]['pages'], name)
        for file in (d, d['reference']):
            check(sha(root/'converted/assets/scenes'/file['file']) == file['sha256'], file['file'])
    native = (root/'native3.log').read_text(encoding='utf8', errors='replace')
    check('[  PASSED  ] 491 tests.' in native and '[  FAILED  ]' not in native, 'native tests')
    check((root/'cuda-smoke.log').read_text().count('True 0 []') == 2, 'CUDA smoke')
    cuda = {s:receipt(root/'cuda'/s, 'cuda')['exe'] for s in ('Mountain', 'MountainCaves')}
    report = dict(conversionCommit=manifest['commit'], cuda=cuda, sculpt=sculpt(root),
                  residency=residency(root), flights=flights(root),
                  scenes=verify_scenes(root, load(args.inputs), manifest))
    html = render(root, report, manifest, fidelity)
    for path in re.findall(r'(?:src|href)="\.\./([^"]+)"', html):
        check((root/path).is_file(), path)
    dest.mkdir()
    (dest/'audit.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    (dest/'index.html').write_text(html, encoding='utf8')
    print(dest/'index.html', len(report['scenes']), 'scene snapshots verified')


if __name__ == '__main__':
    main()
