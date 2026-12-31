"""Run under isolith_slot.ps1 benchmark in an integration checkout.
Each comparison uses the real editor, original geology, and its production page budgets.
Use --visual separately from timing runs. Use --roundtrip with G for a standalone save.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time
from w151_metrics import SCOPES, timings

root = Path(__file__).resolve().parents[1]
slot = root.parent
home = root / 'out/dev/src/editor'
exe = home / 'EditorDx12.exe'
SCOPES.update({'Deferred composition':'composition', 'Lighting_Pass':'lighting',
               'Material_Residency':'material', 'Material GPU planning':'planning'})
labels = {
    'X':'Field A, original volume',
    'Y':'Field B, fine explicit volume',
    'A':'Geology',
    'B':'Single planar soil',
    'C':'Single triplanar soil',
    'D':'Three triplanar soil scales, linear',
    'E':'Three triplanar soil scales, height',
    'L':'Three triplanar scales, linear across projections, scales and materials',
    'F':'Three triplanar scales, two height-blended materials',
    'G':'Hybrid during field editing and excavation',
    'R':'Independent reopening of G',
}
pose = [-105.47, 34.2, 14.0, .5, 7]


def write(path, data):
    with path.open('x', encoding='utf8') as dst:
        json.dump(data, dst, indent=2)


def variant(template, case, token):
    """Only topology or graph parameters change. All variants retain real set assets."""
    graph = json.loads(template)
    graph['id'] = f'w17-{token}-{case}'
    if case in 'BCDE':
        keep = {'out', 'Soil1'} if case in 'BC' else {'out','Soil','variation','Soil0','Soil1','Soil2'}
        graph['nodes'] = [n for n in graph['nodes'] if n['id'] in keep]
        graph['edges'] = [e for e in graph['edges'] if e['from'] in keep and e['to'] in keep]
        graph['edges'].append({'from':'Soil1' if case in 'BC' else 'Soil',
                               'output':'result','to':'out','input':'m'})
    for node in graph['nodes']:
        if case in 'BCDL' and node['type'] in ('Material.Triplanar','Material.Height','Material.Scales'):
            node['values']['contrast'] = 0
        if case == 'B' and node['type'] == 'Material.Triplanar':
            node['values']['planar'] = 1
    return graph


def route(case, frames, visual):
    capture = lambda label,f: dict(op='capture',label=label,atFrame=f)
    if case == 'R':
        return [], frames
    if case == 'G':
        actions = [capture('coating',frames-4)] if visual else []
        actions += [
            dict(op='voxel',atFrame=frames,dabs=[dict(tool='subtract',center=[-105.47,29.8,21],
                                                       radius=2.8,strength=1,hardness=1)])]
        if visual:
            actions += [capture('cut',frames+54)]
        actions += [
            dict(op='undo',atFrame=frames+60), dict(op='redo',atFrame=frames+82),
            dict(op='fieldDab',field='Surface / rock',center=[-104,31,18],radius=1.25,
                 value=[.78,.5,1,.5],strength=1,atFrame=frames+102),
            dict(op='fieldUndo',atFrame=frames+116), dict(op='fieldRedo',atFrame=frames+128)]
        return actions, frames+153
    if visual:
        return [capture(case,frames-4)], frames
    # Feed the camera planner fresh requests on a fixed, reproducible short track.
    actions = []
    start = frames // 2
    for f in range(start,frames-4,max(1,frames//180)):
        x = pose[0] + 4*math.sin((f-start)*math.pi/(frames-start-5))
        actions.append(dict(op='teleport',eye=[x,*pose[1:3]],pitch=pose[3],atFrame=f))
    return actions,frames


def reduce(out, case, frames, log, visual):
    with (out/'materials.csv').open(newline='') as src:
        rows = sorted(csv.DictReader(src),key=lambda row:int(row['frame']))
    live = [r for r in rows if int(r['graph_active']) == int(case!='A')]
    if len(live)<8 or case!='A' and '[Surface]' not in log:
        raise ValueError('Too few frames on requested PSO. Check engine.log and increase --frames.')
    data = {'first_active':int(live[0]['frame']), 'last_active':int(live[-1]['frame']),
            'adapter':re.findall(r'\[DX12\] ([^\r\n]+vendor=[^\r\n]+)', log)[-1],
            'dxil':[{'hit':h=='hit','key':k,'ms':float(ms)} for h,k,ms in
                    re.findall(r'\[Graph\] ready \S+ \d+ (hit|miss) (\S+) ([.\d]+) ms',log)]}
    if case == 'G':
        for op in ('voxel','undo','redo'):
            if not re.search(r'\[TerrainScript\] \d+ '+op+r' ok=true',log):
                raise ValueError(f'Missing {op} result')
        for op in ('fieldDab','fieldUndo','fieldRedo'):
            if '[FieldScript] '+op+' frame ' not in log:
                raise ValueError(f'Missing {op} result')
    if visual:
        images = {name:f'frame-{n}.png' for name,n in re.findall(r'\[ModelCapture\] (\S+) frame (\d+)',log)}
        if case!='R' and (not images or not all((out/image).is_file() for image in images.values())):
            raise ValueError('Missing capture')
        data['captures'] = images
        return data
    live = [r for r in live if int(r['frame']) > (frames if case=='G' else frames//2)]
    baked = [r for r in live if int(r['generated'])>0]
    pages = sum(int(r['generated']) for r in baked)
    us = sum(float(r['camera_bake_us'])+float(r['edit_bake_us']) for r in baked)
    if not pages or us<=0:
        raise ValueError('No timed page work in active window')
    samples = timings(out)
    window = [samples[int(r['frame'])-1] for r in live]
    data.update(samples=len(live),pages=pages,bake_us=us,us_per_page=us/pages,
                million_texels_per_second=64*pages/us,
                detail_us=sum(float(r['shared_detail_us']) for r in live),
                invalidated=sum(int(r['invalidated']) for r in live),
                refreshed=sum(int(r['refreshed']) for r in live),
                max_visible_edit_latency_frames=max(int(r['visible_latency_frames']) for r in live),
                uncovered_pixels=None,
                bytes={k:max(int(r[k]) for r in live) for k in
                       ('decoded_bytes','height_bytes','surface_bytes','surface_mask_bytes','index_bytes')},
                median_ms={k:statistics.median(row[k] for row in window if k in row)
                           for k in ('gpu','cpu','composition','lighting','planning','material')
                           if any(k in row for row in window)})
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cases', default='ABCDEFG')
    cli.add_argument('--fields', action='store_true',
                     help='Compare field storage and capture the three graph pairs on one fixture.')
    cli.add_argument('--frames', type=int, default=1050)
    cli.add_argument('--visual', action='store_true')
    cli.add_argument('--roundtrip', action='store_true')
    cli.add_argument('--width', type=int, default=768)
    cli.add_argument('--profile', choices=['integrated','auto','authored'], default='integrated')
    args = cli.parse_args()
    if args.fields:
        if args.frames<1050:
            cli.error('Allow at least 1050 frames for the field trace')
        args.visual=args.roundtrip=True
        args.cases='G' if args.cases=='G' else 'XYFCDLG'
    if (args.frames<36 or args.width<320 or not args.cases or set(args.cases)-set('ABCDELFGXY')
            or len(set(args.cases))!=len(args.cases)):
        cli.error('Use distinct letters A-G or L, at least 36 frames and 320 pixels.')
    lease = json.loads(slot.with_suffix('.lease.json').read_text(encoding='utf-8-sig'))
    if (lease['state'].lower()!='benchmarking' or lease['session']!=os.environ.get('CODEX_THREAD_ID')
            or root.name!='integration'):
        raise RuntimeError('Run under the active integration lease benchmark lock')
    revision = subprocess.check_output(['git','-C',root,'rev-parse','HEAD'],text=True).strip()
    if json.loads((home/'inputs.json').read_text())['commit']!=revision:
        raise ValueError('Re-resolve development inputs at HEAD')
    scene = 'assets/scenes/Mountain.scene'
    if (home/scene).exists():
        raise ValueError('Local scene shadows the verified Mountain input')
    token = str(time.time_ns())
    report = slot/'reports'/('W17-'+token)
    report.mkdir(parents=True)
    template = (home/'assets/materials/Mountain.isograph').read_text(encoding='utf-8-sig')
    assets = home/'assets/materials'/('W17-'+token)
    assets.mkdir()
    print(report, flush=True)
    summary = {'commit':revision, 'exe_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),
               'scope':'All costs include geology. G measures edits. GPU frame times include tracing. '
                       'No hardware texture traffic counters. Visual exports excluded from timing.',
               'cases':{}}
    for case in args.cases+('R' if args.roundtrip and 'G' in args.cases else ''):
        out = report/case
        out.mkdir()
        (out/'prefs').mkdir()
        env = {k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
        env.update(TMP=str(out), TEMP=str(out), APPDATA=str(out/'prefs'), LOCALAPPDATA=str(out/'prefs'))
        cfg = dict(ASSET_MAP=home/'assets.tsv',PROFILE=args.profile,QUALITY=2,CAMERA_LIGHT=0,VG_ALLOCATOR=2,
                   GEO_DIRECT=1,FIXED_REPLAY=1,VSYNC=0,MATERIAL_TRACE=out/'materials.csv')
        if case not in 'AR':
            path = assets/(case+'.isograph')
            write(path,variant(template,case,token))
            cfg.update(COATING=1,COATING_GRAPH=path.relative_to(home).as_posix())
        actions,frames = route(case,args.frames,args.visual)
        if args.fields:
            cfg['FIELD_CASE']={'X':'A','Y':'B','G':'D','R':'D'}.get(case,'C')
            if case=='G':
                # After the clean-cut capture, deliberately paint below the
                # original sheet on the floor of the excavated sphere.
                dab=next(a for a in actions if a['op']=='fieldDab')
                dab.update(center=[-105.47,27.,21.],radius=.85)
            if case in 'XYFCDL':
                # Finish the camera track well before export, with an exact
                # return to the starting eye for all three image pairs.
                track,_=route(case,args.frames-120,False)
                actions=track+[dict(op='teleport',eye=pose[:3],pitch=pose[3],atFrame=args.frames-116)]+actions
        saved = report/'G'/'Excavated.scene'
        cmd = [exe,'--no-splash','--scene',saved if case=='R' else scene,
               '--headless-size',args.width,args.width*9//16,'--headless-camera',*pose[:3],
               '--headless-pitch',pose[3],'--headless-pivot',pose[4],
               '--exit-after-frame',frames,'--profile-dump',out/'profile.csv']
        if actions:
            write(out/'actions.json',actions)
            cmd += ['--terrain-script',out/'actions.json']
        if args.visual and case!='R':
            cmd += ['--capture-dir',out]
            cfg.update(REVIEW_EXPORT=1,GRASS_MODE=0,GEO_VEGETATION=0)
        if args.roundtrip and case=='G':
            cmd += ['--save-after',frames-6,'--save-scene',saved]
        cmd = list(map(str,cmd))
        settings = {'ISOLITH_'+k:str(v) for k,v in cfg.items()}
        env.update(settings)
        write(out/'run.json',dict(command=cmd,settings=settings))
        print(case,labels[case],flush=True)
        with (out/'console.log').open('xb') as log:
            run = subprocess.run(cmd,cwd=home,env=env,stdout=log,stderr=log,timeout=480)
        for name in ('engine.log','dx12-session.log','dx12-errors.log'):
            source = home/'logs'/name
            if source.is_file():
                shutil.copyfile(source,out/name)
        message = (out/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
        if run.returncode or 'Frame limit reached' not in message or re.search(r'\[error\]|\[critical\]|ok=false',message):
            raise RuntimeError(f'Check {out} after exit {run.returncode}')
        if case not in 'AR' and cfg['COATING_GRAPH'] not in message:
            raise RuntimeError('Requested graph did not publish. Check engine.log.')
        if args.roundtrip and case=='G':
            doc = json.loads(saved.read_text(encoding='utf-8-sig'))
            stack = doc['proceduralMaterials']
            if len(stack['surfaces'])!=2 or stack['surfaceGraph']!=cfg['COATING_GRAPH']:
                raise ValueError('Incomplete surface snapshot')
        result = reduce(out,case,args.frames,message,args.visual)
        if args.fields:
            result['field_case']=cfg['FIELD_CASE']
            result['fields']=[dict(id=int(i),pitch_m=float(p),tiles=int(t),overrides=int(o),
                                   ram=int(r),backing=int(b))
                              for i,p,t,o,r,b in re.findall(
                r'\[FieldCase\] id=(\d+) pitch=(\S+) tiles=(\d+) overrides=(\d+) ram=(\d+) backing=(\d+)',message)]
            if len(result['fields'])!=2:
                raise ValueError('Expected two loaded masks')
            if case in 'XYF':
                with (out/'materials.csv').open(newline='') as trace:
                    rows=[r for r in csv.DictReader(trace) if args.frames-120 > int(r['frame']) >= args.frames*2//3]
                if not all(int(r['graph_active']) and not int(r['refreshed']) for r in rows):
                    raise ValueError('Unexpected shader activation or refresh in field trace')
                work=[r for r in rows if int(r['generated'])]
                count=sum(int(r['generated']) for r in work)
                cost=sum(float(r['camera_bake_us'])+float(r['edit_bake_us']) for r in work)
                result['camera']=dict(pages=count,us_per_page=cost/count,frames=len(rows),
                                      mask_bytes=max(int(r['surface_mask_bytes']) for r in rows))
            if case=='G':
                dab=re.search(r'\[FieldDab\] id=(\d+) us=(\S+) overrides=(\d+) ram=(\d+) backing=(\d+)',message)
                if not dab or int(dab[3])<=0:
                    raise ValueError('No localized volume painting in hybrid run')
                result['paint']=dict(id=int(dab[1]),us=float(dab[2]),overrides=int(dab[3]),
                                     ram=int(dab[4]),backing=int(dab[5]))
                with (out/'materials.csv').open(newline='') as trace:
                    edits=[r for r in csv.DictReader(trace) if args.frames+102<=int(r['frame'])<=args.frames+153]
                result['paint']['mask_bytes']=max(int(r['surface_mask_bytes']) for r in edits)
                result['paint']['invalidated_pages']=[int(r['invalidated']) for r in edits if int(r['invalidated'])]
                result['paint']['max_visible_latency_frames']=max(int(r['visible_latency_frames']) for r in edits)
            if case=='R':
                dab=summary['cases']['G']['paint']
                if not any(f['id']==dab['id'] and f['overrides']==dab['overrides'] and f['tiles']
                           for f in result['fields']):
                    raise ValueError('Reopened field does not retain the original sheet and edited pages')
        result['label'] = labels[case]
        write(out/'measures.json',result)
        summary['cases'][case] = result
        print(json.dumps(result), flush=True)
    write(report/'summary.json',summary)


if __name__=='__main__':
    main()
