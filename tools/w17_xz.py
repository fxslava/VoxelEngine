"""Replay only the audited D sweep in modes 3, 7 and 1. Use the integration benchmark lock."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time

from w17_hierarchy import HOME, SLOT, pose, prepare, read, sky, sweep, write

ROOT = Path(__file__).resolve().parents[1]
MODES = {1: 'XYZ surface + XYZ grain', 3: 'XZ surface + XYZ grain', 7: 'XZ surface + XZ grain'}
WINDOW = range(1001, 1201)
COUNTS = ('generated', 'geological_pages', 'geology_skipped', 'surface_pages', 'sheet_pages',
          'vista_pages', 'vista_sheet_pages', 'surface_evaluations')
MATCH = ('requested', 'hits', 'generated', 'camera_jobs', 'current_jobs', 'support_jobs',
         'geological_pages', 'geology_skipped', 'surface_pages', 'vista_pages', 'refreshed',
         'generator', 'surface_mask_bytes', 'stack_bytes', 'refinement', 'octaves')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def launch(mode, out):
    out.mkdir()
    # Same recipe, input map and first sweep as w17_hierarchy.run('D').
    # Keep the demo scene, preferences and vegetation launchers untouched.
    scene, table, tile = prepare('HybridVegetation', out)
    doc = read(scene)
    doc['proceduralMaterials']['colors'][0]['enabled'] = False
    doc['virtualMaterial']['vegetation'] = True
    write(scene, doc)
    actions = out/'actions.json'
    write(actions, [sky(1, 14), *sweep(1000)])
    cfg = dict(PROFILE='integrated', PRESET=9, QUALITY=2, EV=0, VSYNC=0, CAMERA_LIGHT=0,
               ASSET_MAP=table, GEO_DIRECT=1, GEO_EVAL=0, VG_ALLOCATOR=2, MESH_MIB=512,
               FIXED_REPLAY=1, GRASS_MODE=0, GRASS_VOXEL=1, GRASS_REAL=1, GRASS_REFINEMENT=1,
               DISTRIBUTIONS=HOME/'assets/distributions', VEGETATION_TILE=tile,
               MATERIAL_TRACE=out/'materials.csv', COATING=1, SPATIAL_PAIRS=1,
               BAKE_AUDIT=1, BAKE_AUDIT_END=1200, SURFACE_EXECUTION=mode)
    settings = {'ISOLITH_'+k: str(v) for k, v in cfg.items()}
    env = {k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(APPDATA=str(out), LOCALAPPDATA=str(out), TMP=str(out), TEMP=str(out))
    env.update(settings)
    cmd = list(map(str, [HOME/'EditorDx12.exe', '--no-splash', '--scene', scene,
                         '--headless-size', 960, 540, '--headless-camera', *pose[:3],
                         '--headless-pitch', pose[3], '--headless-pivot', pose[4],
                         '--terrain-script', actions, '--exit-after-frame', 1206]))
    write(out/'run.json', dict(command=cmd, settings=settings, scene_sha256=digest(scene),
                               actions_sha256=digest(actions)))
    print(out, MODES[mode], flush=True)
    with (out/'console.log').open('xb') as console:
        run = subprocess.run(cmd, cwd=HOME, env=env, stdout=console, stderr=console, timeout=360)
    shutil.copyfile(HOME/'logs/engine.log', out/'engine.log')
    run.check_returncode()


def inspect(mode, out):
    log = (out/'engine.log').read_text(encoding='utf8', errors='replace')
    if ('Frame limit reached' not in log or re.search(r'\[error\]|\[critical\]|ok=false', log)
            or 'graph assets/materials/Mountain.isograph' not in log):
        raise RuntimeError(f'Incomplete scene or graph in {out}')
    adapter = re.search(r'\[DX12\] (.+? vendor=.*)', log)
    keys = set(re.findall(r'\[Graph\] ready \S+ \d+ (?:hit|miss) (\S+) [\d.]+ ms mode=0\b', log))
    if not adapter or len(keys)!=1:
        raise ValueError(f'Expected one adapter and one published graph in {out}')
    with (out/'materials.csv').open(newline='') as f:
        rows = {int(r['frame']):r for r in csv.DictReader(f) if int(r['frame']) in WINDOW}
    if set(rows)!=set(WINDOW):
        raise ValueError(f'Incomplete audit window in {out}')
    for i, r in rows.items():
        n = int(r['generated'])
        sheets = int(r['sheet_pages'])
        if (int(r['graph_active'])!=1 or int(r['refreshed']) or int(r['feedback_overflow'])
                or n!=int(r['geological_pages'])+int(r['geology_skipped'])
                or n!=int(r['vista_pages']) or (mode==1 and sheets)
                or int(r['vista_sheet_pages'])!=(sheets if mode==7 else 0)):
            raise ValueError(f'Unexpected workload in {out} frame {i}')
    if mode!=1 and not any(int(r['sheet_pages']) for r in rows.values()):
        raise ValueError(f'No sheet pages in {out}')
    return rows, (adapter[1], keys.pop())


def stage(r):
    g = float(r['geology_replay_us'])
    s = float(r['substrate_replay_us'])
    return dict(bake=float(r['camera_bake_us'])+float(r['edit_bake_us']),
                classification_and_geology=g, substrate=s, surface_difference=s-g,
                vista=float(r['vista_replay_us']), detail=float(r['shared_detail_us']))


def compare(runs):
    # Require equal admissions and equal projected counts before comparing
    # times. A frame with no work still belongs in the alignment report.
    unmatched, active = [], []
    for i in WINDOW:
        a,b,c = (runs[m][i] for m in (1,3,7))
        if any(a[k]!=b[k] or a[k]!=c[k] for k in MATCH):
            unmatched.append(i)
            continue
        removed = int(a['surface_evaluations'])-int(b['surface_evaluations'])
        if (b['sheet_pages']!=c['sheet_pages'] or b['surface_evaluations']!=c['surface_evaluations']
                or removed!=48*int(b['sheet_pages'])):
            raise ValueError(f'Inconsistent evaluation counts in frame {i}')
        if int(a['generated']):
            active.append(i)
    large = [i for i in active if int(runs[1][i]['generated'])>=512]
    if len(large)<10:
        raise ValueError('Too few matched productive frames. Review admission counters.')
    result = dict(window=[WINDOW[0], WINDOW[-1]], unmatched_frames=unmatched)
    for label, frames in [('productive', active), ('at_least_512', large)]:
        counts = {m:{k:sum(int(row[i][k]) for i in frames) for k in COUNTS}
                  for m,row in runs.items()}
        times = {m:[stage(rows[i]) for i in frames] for m,rows in runs.items()}
        stages = times[1][0].keys()
        totals = {m:{k:round(sum(r[k] for r in values),3) for k in stages}
                  for m,values in times.items()}
        pairs = {}
        for old,new in [(1,3),(3,7),(1,7)]:
            stats = {}
            for k in stages:
                ds = [b[k]-a[k] for a,b in zip(times[old], times[new])]
                stats[k] = dict(total_us=round(sum(ds),3), median_us=round(statistics.median(ds),3),
                                faster=sum(d<0 for d in ds), tied=sum(d==0 for d in ds))
            pairs[f'{new}_minus_{old}'] = stats
        result[label] = dict(frames=len(frames), counts=counts, totals_us=totals, paired=pairs)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--order', choices=('371','173'), default='371',
                        help='Use 173 for a reverse-order repeat.')
    args = parser.parse_args()
    lease = read(SLOT.with_suffix('.lease.json'))
    if (ROOT.name!='integration' or lease['state'].lower()!='benchmarking'
            or lease['session']!=os.environ.get('CODEX_THREAD_ID')):
        raise RuntimeError('Run in integration under the owning session benchmark lock')
    revision = subprocess.check_output(['git','-C',ROOT,'rev-parse','HEAD'],text=True).strip()
    if read(HOME/'inputs.json')['commit']!=revision:
        raise ValueError('Resolve development inputs at HEAD before benchmarking')
    report = SLOT/'reports'/f'xz-{time.time_ns()}'
    report.mkdir()
    meta = dict(commit=revision, exe_sha256=digest(HOME/'EditorDx12.exe'), order=args.order,
                modes=MODES, graph_sha256=digest(HOME/'assets/materials/Mountain.isograph'))
    write(report/'manifest.json', meta)
    runs, configurations = {}, set()
    for item in args.order:
        out,mode = report/item,int(item)
        launch(mode, out)
        runs[mode], identity = inspect(mode, out)
        run = read(out/'run.json')
        configurations.add((*identity,run['scene_sha256'],run['actions_sha256']))
    if len(configurations)!=1:
        raise ValueError('Adapter, shader, scene or camera path changed across modes')
    result = compare(runs)
    adapter, key, _, _ = configurations.pop()
    write(report/'summary.json', dict(**meta, adapter=adapter, key=key, **result))
    print(report/'summary.json', result['at_least_512']['paired'],flush=True)


if __name__=='__main__':
    main()
