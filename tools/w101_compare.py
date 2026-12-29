"""Compare two stationary Mountain sweeps from w9_run.run with grass profiling.

python -B tools/w101_compare.py before after --output report --warmup 50
Each run directory holds off, 64k, 256k, 1m subdirectories. Keep readbacks,
screenshots, timeline and the DXC wave probe in separate diagnostic runs.
"""
import argparse
import json
from pathlib import Path
import re
from cine_perf import parse_events
from w10_trace import profile

CASES = {'off': 0, '64k': 65536, '256k': 262144, '1m': 1048576}
STAGES = ['reset and acquire', 'HiZ', 'placement', 'visibility', 'geometry',
          'compaction', 'transitions and votes', 'indirect raster', 'LOD0',
          'LOD1', 'LOD2', 'feedback and release']


def read_case(folder, case, warmup):
    run = json.loads((folder/'run.json').read_text(encoding='utf-8-sig'))
    command, env = run['command'], run['env']
    if not run['ok'] or '--capture-dir' in command or '--terrain-script' in command:
        raise ValueError(f'{folder} needs a successful stationary timing run')
    if any(key.endswith(('_TRACE', '_DUMP', '_TIMELINE')) for key in env):
        raise ValueError(f'{folder} contains a diagnostic capture')
    if any(env.get('ISOLITH_GRASS_'+k, '0') != '0' for k in ('WAVE_PROBE','PIPELINE')):
        raise ValueError(f'{folder} has extra diagnostic queries')
    mode = env.get('ISOLITH_GRASS_MODE', '0')
    if mode != ('3' if CASES[case] else '0') or env.get('ISOLITH_GRASS_PROFILE') != '1':
        raise ValueError(f'{folder} needs profiled grass mode {case}')
    # Keep every argument except the executable and the profile output name.
    args = command[1:]
    args[args.index('--profile-dump')+1] = 'profile.csv'
    common = {k:v for k,v in env.items() if not k.startswith('ISOLITH_GRASS_')}
    quality = {key:env.get('ISOLITH_GRASS_'+key) for key in
               'MAX_PATCHES DENSITY DISTANCE LOD0 LOD1 THIN_START THIN_FLOOR THIN_POWER '
               'REAL RADIUS BLADES0 BLADES1 BLADES2 POOL_MIB0 POOL_MIB1 POOL_MIB2'.split()}
    log = (folder/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    adapter = re.search(r'DX12 Compute \| (.+?) \|', log)
    if not adapter:
        raise ValueError(f'{folder} lacks DX12 adapter identification')
    memory = [int(n) for n in re.findall(r'DXGI local (\d+) MiB', log)]
    path = folder/'profile.csv.frames.csv'
    frame = parse_events(path,warmup)['GPU frame']
    timings = profile(path,warmup)
    report = dict(exe=run['exe'], env=env, common=common, args=args, adapter=adapter[1],
                  frame=frame, times=timings, quality=quality,
                  sampled_dxgi_local_mib=max(memory,default=None))
    if CASES[case]:
        layout = re.search(r'\[Grass\] chunks=\d+ patches=(\d+) (.+?) geometryBytes=(\d+) source=VVM',log)
        if not layout or int(layout[1]) != CASES[case]:
            raise ValueError(f'{folder} lacks the requested VVM configuration')
        report.update(layout=layout[2],geometry_mib=int(layout[3])/1048576)
        for key in ['grass_gpu']+['Grass '+name for name in STAGES]:
            if not timings.get(key) or timings[key]['n'] != frame['n']:
                raise ValueError(f'{folder} has incomplete GPU timestamps for {key}')
    elif timings['grass_gpu']:
        raise ValueError(f'{folder} submitted grass in the off control')
    return report


def compare(before,after,warmup):
    data = {}
    for case in CASES:
        left, right = [read_case(root/case,case,warmup) for root in (before,after)]
        data[case] = [left,right]
        for key in ('common','args','adapter'):
            if not left[key] == right[key] == data['off'][0][key]:
                raise ValueError(f'{case} has mismatched {key}')
        for key in ('quality','layout'):
            if case != 'off' and left[key] != right[key]:
                raise ValueError(f'{case} has mismatched {key} {left[key]} vs {right[key]}')
    return data


def markdown(data,warmup):
    control = data['off'][0]
    args,env = control['args'],control['common']
    def argument(flag,count=1):
        first = args.index(flag)+1
        return ' '.join(args[first:first+count])
    lines = ['# Mountain GPU comparison','',
             f"{data['off'][0]['adapter']} · DX12 · frame numbers ≥ {warmup}. "
             'All times are in milliseconds. Each pair shows before → after. '
             'The frame spans the first to last top-level graphics timestamp.','',
             f"Viewport {argument('--headless-size',2)}, camera ({argument('--headless-camera',3)}), "
             f"pitch {argument('--headless-pitch')}, pivot {argument('--headless-pivot')}, "
             f"preset {env['ISOLITH_PRESET']}, quality {env['ISOLITH_QUALITY']}, "
             f"camera light {env['ISOLITH_CAMERA_LIGHT']}, EV {env['ISOLITH_EV']}.",'',
             '| Patches | Frames | GPU median | GPU p95 | Grass median | Grass p95 | Grass change | Geometry MiB | DXGI local peak MiB |',
             '|---|---|---|---|---|---|---|---|---|']
    for case,pair in data.items():
        def both(get,fmt='.3f'):
            return ' → '.join(format(get(r),fmt) if get(r) is not None else '—' for r in pair)
        row = [case,both(lambda r:r['frame']['n'],'d'),both(lambda r:r['frame']['median']),
               both(lambda r:r['frame']['p95'])]
        if CASES[case]:
            a,b = [r['times']['grass_gpu']['p50'] for r in pair]
            row.extend([both(lambda r:r['times']['grass_gpu']['p50']),
                        both(lambda r:r['times']['grass_gpu']['p95']),
                        f'{(b/a-1):+.1%}',both(lambda r:r['geometry_mib'])])
        else:
            row.extend(['—']*4)
        lines.append('| '+' | '.join(row+[both(lambda r:r['sampled_dxgi_local_mib'],'d')])+' |')
    lines.extend(['','## Grass stage medians','',
                  '| Stage | 64k | 256k | 1m |','|---|---|---|---|'])
    for stage in STAGES:
        cells = [' → '.join(f"{r['times']['Grass '+stage]['p50']:.3f}" for r in pair)
                 for case,pair in data.items() if CASES[case]]
        lines.append('| '+' | '.join([stage]+cells)+' |')
    lines.extend(['','LOD draws are nested inside indirect raster. Compute stages include their trailing UAV barriers. '
                  'Stage medians need not sum to the pass median. Geometry is logical storage. '
                  'DXGI covers the whole process and reports the largest logged sample.','',
                  '## Matched grass settings',''])
    for case,pair in data.items():
        if CASES[case]:
            lines.append(f"- {case} `{pair[0]['layout']}`")
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before',type=Path)
    parser.add_argument('after',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--warmup',type=int,default=50)
    args = parser.parse_args()
    data = compare(args.before,args.after,args.warmup)
    report = markdown(data,args.warmup)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'comparison.md').write_text(report,encoding='utf-8')
    (args.output/'comparison.json').write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    print(args.output/'comparison.md')


if __name__ == '__main__':
    main()
