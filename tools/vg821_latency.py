"""Native single-scene, single-stroke replay latency audit.

python -B tools/vg821_latency.py path/to/suite path/to/results
Each replay needs events.csv, timeline.csv, compute.csv, compute.csv.pages.csv
and engine.log. For a fixed view include lod.csv and <replay>Control/lod.csv.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from analyze_wave41 import dist, records, table
from analyze_sculpt_families import lineage


def read(path):
    with path.open(newline='', encoding='utf-8-sig') as source:
        yield from csv.DictReader(source)


def elapsed(start, end):
    return round((end-start)/1000, 4) if None not in (start, end) else None


def terrain_times(passes):
    return passes.get('GBuffer terrain', passes.get('Render_Voxel_Shells_And_Tiles', (None, None)))


def endpoints(frame, start, graphics, presents):
    passes = graphics[frame]
    terrain = terrain_times(passes)[1]
    tonemap = passes.get('Tonemap_Pass', (None, None))[1]
    present = presents[frame]
    return dict(terrain_end_us=terrain,tonemap_end_us=tonemap,present_return_us=present,
                input_to_terrain_ms=elapsed(start, terrain), input_to_tonemap_ms=elapsed(start, tonemap),
                input_to_present_ms=elapsed(start, present), present_to_tonemap_ms=elapsed(present, tonemap))


def center_response(folder, control, first, graphics, presents, samples):
    if not (control/'lod.csv').exists() or not (folder/'lod.csv').exists():
        return dict(status='no paired raster trace')
    start = int(first['input_frame'])
    if (control/'engine.log').exists() and '[SculptPreview]' in (control/'engine.log').read_text(errors='replace'):
        return dict(status='control contains edits')
    idle = {int(row['frame']): row for row in read(control/'lod.csv')}
    edited = {int(row['frame']): row for row in read(folder/'lod.csv')}
    distances = {}
    for f in sorted(edited.keys() & idle.keys()):
        a, b = edited[f], idle[f]
        if any(a[k] != b[k] for k in ('width', 'height', 'phase')):
            return dict(status='unmatched raster size or temporal phase')
        if min(float(a['centerMarker']), float(b['centerMarker'])) <= 1.5:
            continue
        pa, pb = ([float(row['center'+k]) for k in 'XYZ'] for row in (a,b))
        distances[f] = math.dist(pa,pb)
        samples.append(dict(case=folder.name, frame=f, displacement_m=distances[f], center=pa,
                            idle_center=pb, marker=a['centerMarker'], idle_marker=b['centerMarker']))
    if not all(f in distances for f in range(start-8,start)):
        return dict(status='missing pre-input terrain samples')
    noise = max(distances[f] for f in range(start-8,start))
    if noise > .01:
        return dict(status='unmatched pre-input center', noise_m=noise)
    threshold = max(.01, 3*noise)
    for f, delta in distances.items():
        if f >= start and delta > threshold and distances.get(f+1, 0) > threshold:
            return dict(status='sustained displacement', input_frame=start, changed_frame=f, frames=f-start,
                        noise_m=noise, displacement_m=delta, threshold_m=threshold,
                        **endpoints(f,int(first['input_us']),graphics,presents))
    return dict(status='no sustained change in paired interval',noise_m=noise)


def summarize(rows):
    changed = [r for r in rows if r['changed']]
    columns = sorted({k for r in rows for k in r if k.endswith(('_ms','_frames'))})
    return dict(inputs=len(rows),changed=len(changed),matches=Counter(r['match'] for r in changed),
                matched_lod=Counter(r['lod'] for r in changed if 'lod' in r),
                metrics={k: dist([r[k] for r in rows if r.get(k) is not None]) for k in columns})


def center_pages(folder):
    """Reconstruct the spatial owner from the G-buffer, before any UI overlay.

    Near seams a cap or adjacent cell may supply the pixel, so omit boundary
    ties. This is pixel evidence with inferred ownership, not a primitive ID.
    """
    run=json.loads((folder/'run.json').read_text())
    scene='assets/scenes/'+run['scene']+'.scene'
    asset=Path(__file__).resolve().parents[1]/scene
    manifest=run.get('env',{}).get('ISOLITH_ASSET_MAP')
    if manifest:
        inputs=dict(line.split('\t',1) for line in Path(manifest).read_text(encoding='utf8').splitlines())
        asset=Path(inputs[scene])
    world=json.loads(asset.read_text())['voxelWorld']
    lo=world['worldMin']
    width=(world['worldMax'][0]-lo[0])/world['gridX']
    points={}
    for r in read(folder/'lod.csv'):
        lod=round((float(r['centerMarker'])-2)*16)-1
        if not 0<=lod<11:
            continue
        pos=[(float(r['center'+k])-a)/(width*(1<<lod)) for k,a in zip('XYZ',lo)]
        if min(abs(v-round(v)) for v in pos)<1e-5:
            continue
        points[int(r['frame'])]=(lod,*map(math.floor,pos))
    return points


def analyze(folder, log, previews, control, inputs, samples):
    by_rev = {int(r['revision']): r for r in previews}
    if len(by_rev) != len(previews):
        raise ValueError(f'{folder}: ambiguous revision namespace')
    graphics, stages, marks = defaultdict(dict), {}, defaultdict(dict)
    timers = defaultdict(Counter)
    workers = defaultdict(dict)
    for r in read(folder/'timeline.csv'):
        f = int(r['frame'])
        lane,name = r['lane'],r['name']
        a,b = int(r['begin_us']),int(r['end_us'])
        if lane == 'GPU Graphics (D3D12)':
            graphics[f][name] = a,b
        if lane == 'Brush':
            workers[int(r['value'])][name] = a,b
        if lane == 'Marker':
            marks[f][name] = a
            if name == 'Geometry tick' and int(r['value']) != f+1:
                raise ValueError(f'{folder}: requires one geometry tick per frame')
        if name in ('Stage refresh','Stage admission'):
            stages[f,int(r['value'])] = a,b
        if lane in ('GPU Brush','GPU Sampler') or name in ('Brush fence','Sampler fence'):
            timers[f][lane if lane.startswith('GPU') else name] += b-a

    compute = defaultdict(dict)
    for row in read(folder/'compute.csv'):
        f = int(row['frame'])-1
        compute[f][row['stage']] = float(row['start_us']),float(row['end_us'])
    presents, published, queue, proof = [], {}, {}, {}
    ticks = {}
    with (folder/'events.csv').open('rb') as stream:
        next(stream)
        for line in stream:
            us,ev,l,x,y,z,s,v = line.rstrip().split(b',')
            if ev == b'present':
                presents.append(int(us))
            elif ev == b'preview':
                published[int(v)] = int(us)
            elif ev == b'gpuTick':
                producing = int(v)-1
            elif ev == b'vistaPlan':
                ticks[len(presents)] = int(v)
            elif ev in (b'gpuDraw', b'vistaRefresh', b'vistaAdd'):
                key = tuple(map(int,(l,x,y,z)))
                if ev == b'gpuDraw':
                    proof[producing,key] = (int(s),int(v))
                else:
                    queue[len(presents),key] = int(us),int(s),int(v)

    # Track every dispatched page identity through later survivor draws.
    # An empty slice, a cap alone, and a CPU selection do not qualify.
    wanted = {k for p in previews for k in lineage((0,*map(int,p['center_key'].split(','))))}
    points = center_pages(folder)
    dispatch, draws, empty = {}, defaultdict(list), defaultdict(list)
    for r in read(folder/'compute.csv.pages.csv'):
        k = tuple(int(r[c]) for c in ('lod','x','y','z'))
        if k not in wanted:
            continue
        f,slot,v = int(r['frame'])-1,int(r['slot']),int(r['revision'])
        identity = k,slot,v
        if r['kind'] in ('add','refresh'):
            dispatch[identity] = f
            if int(r['offset']) == 0xffffffff and not int(r['body']) and not int(r['draw']):
                empty[k].append((f,v,slot))
        if v not in by_rev or not int(r['body']) or not int(r['draw']):
            continue
        if proof.get((f,k)) != (slot,v):
            raise ValueError(f'{folder}: missing indirect proof for {k} at {f}')
        draws[k].append((f,v,k,slot,dispatch[identity],int(r['draw'])))

    ends = {g['stroke']:int(g['time_us']) for g in records(log,'SculptGesture')
            if g.get('event') in ('release','cancel')}
    rows = []
    for v,p in by_rev.items():
        start,frame = int(p['input_us']),int(p['input_frame'])
        pub = published[v]
        mode = ('Shift-Smooth' if p['tool']=='smooth' else 'Height' if p['mode']=='height'
                else 'Clay subtraction' if p['invert']=='true' else 'Clay Build')
        pick,author,publish = [workers[v][stage] for stage in ('Pick','Author','Publish')]
        if not (start <= pick[0] <= pick[1] == author[0] <= author[1] == publish[0] <= pub <= publish[1]):
            raise ValueError(f'{folder}: invalid worker interval for revision {v}')
        row = dict(case=folder.name, brush=mode, stroke=p['stroke'], revision=v, input_frame=frame,
                   input_us=start, pick_begin_us=pick[0], author_begin_us=author[0], publish_begin_us=publish[0],
                   preview_us=pub, worker_done_us=publish[1], center=p['center_key'],changed=int(p['fine'])>0,
                   match='unmatched' if int(p['fine']) else 'unchanged',
                   input_to_preview_ms=elapsed(start,pub),
                   input_to_author_complete_ms=elapsed(start,int(p['published_us'])))
        for key in ('queue','pick','stage','dispatch','filter','preview','sample_wait','dispatch_wait'):
            row['author_'+key+'_ms'] = int(p[key+'_us'])/1000
        for timer in ('GPU Brush','GPU Sampler','Brush fence','Sampler fence'):
            row[timer.lower().replace(' ','_')+'_ms'] = timers[frame][timer]/1000

        # The same stroke may have superseded the original revision on the
        # exact center page or covering ancestor. Keep that class separate.
        center = (0,*map(int,p['center_key'].split(',')))
        candidates = [d for key in lineage(center) for d in draws[key]
                      if d[0] >= frame and d[1] >= v and by_rev[d[1]]['stroke']==p['stroke']
                      and d[4] >= frame]
        if candidates and row['changed']:
            pixel=next((d for d in sorted(candidates) if points.get(d[0])==d[2]),None)
            if pixel:
                frame_id,pixel_rev,pixel_key,*_=pixel
                stamp=terrain_times(graphics[frame_id])[1]
                row.update(pixel_revision=pixel_rev,pixel_key=pixel_key,
                           pixel_match='exact' if pixel_rev==v else 'coalesced',
                           pixel_delay_frames=frame_id-frame,input_to_pixel_ms=elapsed(start,stamp))
            f,rev,key,slot,bake,vertices = min(candidates)
            stamp,rank,bits = queue[bake,key]
            stage_start,stage_end = stages[bake,slot]
            plan = marks[bake]['Residency plan']
            submit = marks[bake]['Compute submit']
            gpu = compute[bake]
            gpu_start = min(a for a,b in gpu.values())
            gpu_end = max(b for a,b in gpu.values())
            terrain_begin = terrain_times(graphics[f])[0]
            match = 'exact' if v==rev else 'coalesced'
            row.update(match=match,cover_revision=rev,key=key,lod=key[0],slot=slot,vertices=vertices,
                       bake_frame=bake,draw_frame=f,draw_delay_frames=f-frame,rank=rank,
                       priority=bits>>24&255,focus_grant=bool(bits&64),plan_epoch=ticks[bake],
                       wait_frames=ticks[bake]-(bits>>32) if bits>>32 else None,
                       plan_us=plan,schedule_us=stamp,stage_us=stage_start,compute_submit_us=submit,
                       gpu_begin_us=gpu_start,gpu_end_us=gpu_end,terrain_begin_us=terrain_begin,
                       preview_to_submit_ms=elapsed(pub,submit), input_to_compute_end_ms=elapsed(start,gpu_end),
                       preview_to_plan_ms=elapsed(pub,plan),plan_to_grant_ms=elapsed(plan,stamp),
                       grant_to_stage_ms=elapsed(stamp,stage_start),stage_ms=elapsed(stage_start,stage_end),
                       stage_to_submit_ms=elapsed(stage_end,submit),submit_to_gpu_ms=elapsed(submit,gpu_start),
                       compute_ms=elapsed(gpu_start,gpu_end),compute_to_terrain_ms=elapsed(gpu_end,terrain_begin),
                       before_release=presents[f]<ends.get(p['stroke'],0),
                       **endpoints(f,start,graphics,presents))
            for stage,(a,b) in gpu.items():
                row['compute_'+stage+'_ms'] = elapsed(a,b)
        elif row['changed']:
            measurements = [(f,rev,slot) for f,rev,slot in empty[center] if f>=frame and rev>=v
                            and rev in by_rev and by_rev[rev]['stroke']==p['stroke']]
            if measurements:
                f,rev,slot = min(measurements)
                row.update(first_empty_frame=f,empty_revision=rev,empty_slot=slot)
        rows.append(row)
    inputs.extend(rows)
    first = next((p for p in previews if int(p['fine'])),None)
    result = summarize(rows)
    result['center_page_matches']=Counter(r.get('pixel_match','unproven') for r in rows if r['changed'])
    result['presents'] = len(presents)
    result['unmatched_with_empty_measurement'] = sum('empty_revision' in r for r in rows)
    result['suspended_inputs'] = records(log, 'SculptGap')
    result['first_input'] = rows[0]
    result['before_release'] = sum(r.get('before_release', False) for r in rows)
    result['unique_draw_frames'] = len({r['draw_frame'] for r in rows if 'draw_frame' in r})
    result['by_brush'] = {name:summarize([r for r in rows if r['brush']==name])
                          for name in sorted({r['brush'] for r in rows})}
    result['by_match'] = {name:summarize([r for r in rows if r['match']==name])
                          for name in ('exact','coalesced')}
    if first:
        result['center'] = center_response(folder,control,first,graphics,presents,samples)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--controls',type=Path,help='Optional separate root for matched CaseControl runs')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    inputs,samples,cases = [],[],{}
    for path in sorted(args.suite.glob('*/engine.log')):
        folder = path.parent
        log = path.read_text(encoding='utf-8-sig',errors='replace')
        previews = records(log,'SculptPreview')
        if not previews or not (folder/'compute.csv.pages.csv').exists():
            continue
        control = (args.controls or args.suite)/(folder.name+'Control')
        cases[folder.name] = analyze(folder,log,previews,control,inputs,samples)
        print(folder.name,cases[folder.name]['matches'],cases[folder.name].get('center'))
    if not cases:
        raise ValueError('No instrumented sculpt replay found')
    table(args.out/'latency-events.csv',inputs)
    table(args.out/'center.csv',samples)
    report = dict(cases=cases, notes=[
        'Exact requires a nonzero GPU body and indirect draw on the input center page or covering ancestor.',
        'Coalesced is a later revision of the same stroke on a page covering that input center. Neither proves pixel identity.',
        'Only the first sustained paired center displacement is a direct surface response. An evolving stroke cannot isolate every dab.',
        'Calibrated GPU pass endpoints and CPU Present return are independent. None measures display scanout.',
        'Times use milliseconds. Nearest-rank p50, p95 and max omit unobserved values. Nested stages overlap.',
        'The scheduling timestamp is the recorded Vista nomination at grant time. Preview is the terrain publication event.',
        'Compute durations cover the full producing batch. Empty, unmatched and unchanged inputs are retained in the event file.'])
    (args.out/'latency.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
