"""Reduce completed locked replays. All byte counts are logical unless marked as allocations."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import json
import math
import shutil
import statistics

from analyze_vg_allocator import analyze
from analyze_sculpt_families import inspect
from analyze_wave41 import table, records
from vg821_latency import analyze as latency
from vg821_path import export
from vg821_stats import windows
from vg83_vertices import rows, compare


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')


def dist(seq):
    values = sorted(seq)
    if not values:
        return [None]*3
    return [round(v, 4) for v in (statistics.median(values), values[math.ceil(.95*len(values))-1], values[-1])]


def micro(root):
    output = []
    proof = (root/'whole/proof.txt').read_bytes()
    for key in ['whole','1','2','4','8','16','32','64','flat','packed','verify']:
        p = root/key
        if (p/'proof.txt').read_bytes() != proof:
            raise ValueError(f'Fingerprint mismatch at {key}')
        values = defaultdict(list)
        trials = Counter()
        for r in rows(p/'stages.csv'):
            t = int(r['trial'])
            if not 2 <= t < 11:
                continue
            trials[t] += float(r['us'])
            values[r['stage']].append(float(r['us']))
            if r['stage']=='density':
                for field in ('submit_us','record_us'):
                    values[field].append(float(r[field]))
        if len(trials)!=9:
            raise ValueError('Missing trials')
        n = int(key) if key.isdigit() else 64
        us, p95, peak = dist(trials.values())
        output.append(dict(mode=key, width=n, dispatches=4*(64//n)+4,
                           groups_density=281*n, groups_cells=128*n, groups_scan=n,
                           scratch=int(r['scratch']), upload=int(r['upload']), vertices=int(r['vertices']),
                           median_us=us,p95_us=p95,max_us=peak,pages_s=round(64e6/us),
                           vertices_s=round(int(r['vertices'])*1e6/us),
                           triangles_s=round(int(r['vertices'])*1e6/(3*us)),
                           **{k:dist(v)[0] for k,v in values.items()}))
    return output


def formats(root):
    data=[]
    for mode in ('60','24','48','16','32','mixed','repeat'):
        folder=root/mode
        totals=Counter()
        emission=[]
        for r in rows(folder/'stages.csv'):
            trial=int(r['trial'])
            if 2 <= trial < 11:
                totals[trial]+=float(r['us'])
                if r['stage']=='emission':
                    emission.append(float(r['us']))
        median,p95,peak=dist(emission)
        size=int(r['stride'])*int(r['vertices'])
        data.append(dict(mode=mode,stride=int(r['stride']),bytes=size,emission_us=median,
                         p95_us=p95,max_us=peak,batch_us=dist(totals.values())[0],
                         logical_GB_s=round(size/median/1000,3),
                         positions=(folder/'proof.txt').read_text().splitlines()[3]))
    if len({r['positions'] for r in data})!=1:
        raise ValueError('Different positions')
    return data


def reduce_case(p, dest):
    meta = json.loads((p/'run.json').read_text())
    if meta['code'] or not (p/'times.json').exists():
        raise ValueError(f'Unfinished replay {p}')
    dest.mkdir(parents=True, exist_ok=True)
    for name in ('run.json','times.json','actions.json','engine.log','compute.csv','lod.csv'):
        if (p/name).exists():
            shutil.copyfile(p/name,dest/name)
    report = dict(case=p.name, mode=p.parent.name, trace=meta['trace'],
                  instrument=json.loads((p/'times.json').read_text())['CPU total'])
    if not (p/'compute.csv').exists():
        return report
    summary = analyze(p/'compute.csv',dest)
    a = {int(r['frame']):r for r in rows(dest/'allocator.csv')}
    stages, last, gaps = defaultdict(dict), None, []
    dispatches, groups = Counter(), Counter()
    jobs = Counter()
    submit, main, mem, queued = {}, {}, Counter(), {}
    env = meta['env']
    widths = {k:int(env.get('ISOLITH_'+k+'_BATCH',0)) for k in ('DENSITY','MESH')}
    for r in rows(p/'timeline.csv'):
        n = int(r['frame'])+1
        name = r['name']
        if r['lane']=='Main' and name=='Frame':
            main[n] = (int(r['end_us'])-int(r['begin_us']))/1000
        if name=='Compute submit':
            submit[n] = int(r['begin_us'])
        if name=='Compute ready queued':
            queued[n] = int(r['begin_us'])
        if name.endswith(' bytes') or name=='Frame grants':
            mem[name] = max(mem[name], int(r['value']))
    for r in rows(p/'compute.csv.pages.csv'):
        if r['kind']=='waiting':
            continue
        n = int(r['frame'])
        jobs[n,'live'] += 1
        jobs[n,r['kind']] += 1
        if int(r['offset'])>=0xfffffffe or int(a[n]['reuse']):
            continue
        if r['kind']!='survivor':
            jobs[n,'emitted'] += int(r['body'])
        jobs[n,'emitted'] += max(0,int(r['draw'])-int(r['body']))
    domain = {'density':281, 'classify':128, 'emission':128, 'scan':1}
    details = []
    for r in rows(p/'compute.csv'):
        n = int(r['frame'])
        name = r['stage']
        incoming = int(r['incoming'])
        if name=='density' and last is not None:
            gaps.append((int(r['gpu_begin'])-last)*1e3/int(r['gpu_hz']))
        last = int(r['gpu_end'])
        stages[n][name] = float(r['duration_us'])/1000
        if name=='diagnostics' or (name=='density' and not incoming):
            continue
        if name in domain:
            pages = incoming
            width = widths['DENSITY' if name=='density' else 'MESH'] or incoming
            mult = domain[name]
        else:
            pages = jobs[n,'survivor' if name=='copy_survivors' else 'live']
            width, mult = max(1,pages), 1
        for first in range(0,max(1,pages),width):
            batch = min(pages-first,width)
            count = 1 if name in ('allocation','compaction') else mult*batch
            groups[name] += count
            dispatches[name] += 1
            details.append(dict(tick=n,stage=name,first=first,pages=batch,groups=count))
    table(dest/'dispatches.csv',details)
    # Include the last submission even if the exit frame lacks a CPU endpoint.
    if set(queued)!=set(a):
        raise ValueError(f'Incomplete submit markers {p}')
    duration = (max(queued.values())-min(queued.values()))/1e6
    incoming = sum(int(r['incoming']) for r in a.values())
    vertices = sum(jobs[n,'emitted'] for n in a)
    def total(k):
        return sum(int(r[k]) for r in a.values())
    def peak(k):
        return max(int(r[k]) for r in a.values())
    def ms(key):
        return dist(v[key] for n,v in stages.items() if key in v and (key!='density' or int(a[n]['incoming'])))
    density = sum(s['density'] for n,s in stages.items() if int(a[n]['incoming']))
    mc = sum(s.get(k,0) for s in stages.values() for k in ('classify','scan','emission'))
    # Throughput runs from first to last submission. Count work for ticks 2..N.
    timed_pages=incoming-int(a[1]['incoming'])
    timed_vertices=vertices-jobs[1,'emitted']
    # Storage-backed intermediate writes. Excludes UAV readbacks, cap scratch and all cache effects.
    report['payload'] = dict(density_writes=143748*incoming,
         classify_reads=1048576*incoming,cell_stores=(73728 if env.get('ISOLITH_PACK_CELLS')=='1' else 131072)*incoming,
         scan_block_stores=(128+128+1)*4*incoming,copy_amplification=total('copy_bytes')/max(1,vertices*peak('stride')))
    report.update(submit_span_s=duration,frames=len(a),frame_ms=dist(main[k] for k in main if k in a),
                  compute_ms=dist(sum(s.values()) for s in stages.values()),
                  submit_us=dist(queued[n]-v for n,v in submit.items() if n in queued),
                  compute_gap_ms=dist(gaps),pages=incoming,vertices=vertices,
                  pages_s=round(timed_pages/duration),vertices_s=round(timed_vertices/duration),
                  triangles_s=round(timed_vertices/(3*duration)),density_us_page=round(1000*density/max(1,incoming),3),
                  mc_us_page=round(1000*mc/max(1,incoming),3),
                  dispatches=dispatches,groups=groups,memory=mem,
                  pair=peak('pair_bytes'),scratch=peak('scratch_bytes'),stride=peak('stride'),
                  stages={k:ms(k) for k in summary['stage_us']},
                  additions=sum(jobs[n,'add'] for n in a), refreshes=sum(jobs[n,'refresh'] for n in a),
                  copies=total('copy_bytes'), writes=vertices*peak('stride'),
                  reservations=total('reservations_changed'),relocations=total('survivor_offset_changes'),
                  relocated_bytes=total('relocated_bytes'),fallbacks=total('packed'),holes=peak('holes_bytes'),
                  slack=peak('internal_bytes'),uncovered=total('uncovered'),pressure=sum(int(r['minimum_lod'])>0 for r in a.values()))
    report['per_frame']=[[n,round(main.get(n,0),3),round(sum(stages[n].values()),3),
                          int(a[n]['incoming']),int(a[n]['copy_bytes']),int(a[n]['emitted'])]
                         for n in a]
    report['windows'] = {key:dist(main[n] for n in main if first<=n-1<=last)
                         for key,first,last in windows(p.name,len(a))}
    if (p/'events.csv').exists():
        raster=list(rows(p/'lod.csv'))
        if not raster or any((r['width'],r['height'])!=('1280','720') for r in raster):
            raise ValueError(f'Unexpected raster resolution {p}')
        losses=[int(r['lost']) for r in raster if r['sameView']=='1' and int(r['lost'])>0]
        report['coverage']=dict(samples=len(raster),aligned=sum(r['sameView']=='1' for r in raster),
                                lost_frames=len(losses),max_loss=max(losses,default=0),
                                lod_pixels=[sum(int(r[f'lod{i}']) for r in raster) for i in range(11)])
        with (p/'events.csv').open() as stream:
            report['evictions'] = sum(',evict,' in s for s in stream)
        log=(p/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
        previews=records(log,'SculptPreview')
        if previews:
            limit=int(env.get('ISOLITH_VG_SCULPT',env.get('ISOLITH_VG_REFRESH',8)))
            audit=inspect(p,dest/'family',p/'compute.csv.pages.csv',focus_limit=limit)
            report['audit']={k:audit[k] for k in ('problems','allocation_errors','counts')}
            inputs,samples=[],[]
            stats=latency(p,log,previews,p.parent/(p.name+'Control'),inputs,samples)
            save(dest/'latency.json',stats)
            table(dest/'inputs.csv',inputs)
            report['matches']=stats['matches']
            for name in ('input_to_terrain_ms','input_to_pixel_ms','input_to_preview_ms','preview_to_submit_ms'):
                report[name]=dist(r[name] for r in inputs if r.get(name) is not None and r['changed'])
        for shot in p.glob('frame-*.png'):
            if shot.stem[6:].isdigit():
                shutil.copyfile(shot,dest/shot.name)
    return report

def timeline(paths, out,workers):
    catalog = []
    jobs = []
    for mode in sorted({p.parent.name for p in paths}):
        reports = [p for p in paths if p.parent.name==mode]
        folder = out/'detail'/mode
        inputs = [row for p in reports if (folder/p.name/'inputs.csv').exists()
                  for row in rows(folder/p.name/'inputs.csv')]
        if inputs:
            table(folder/'latency-events.csv',inputs)
        for p in reports:
            key=mode+'-'+p.name
            if not (out/'paths'/(key+'.js')).exists():
                jobs.append((p,out/'paths',key))
            catalog.append(key)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(export,*job) for job in jobs]
        for task in futures:
            task.result()
    (out/'paths/catalog.js').write_text('const catalog='+json.dumps(catalog)+';')
    html = Path(__file__).with_name('vg821_path.html').read_text(encoding='utf8')
    html = html.replace('08.02.01','08.03').replace('Gap 83','Height focus')
    html = html.replace("for(let i=f;i<=last;i++)if(d.samples[i]){",
                        "let nextLabel=0;for(let i=f;i<=last;i++)if(d.samples[i]){")
    html = html.replace("if(last-f<16||i%5===0)ctx.fillText",
                        "if(xx>=nextLabel && xx<W-72 && (last-f<16||i%5===0)) {nextLabel=xx+78;ctx.fillText")
    html = html.replace("toFixed(1),xx,15)", "toFixed(1),xx,15)}")
    html = html.replace('<nav>', '<nav><a href="index.html">Gallery</a><label>Reference<select id="a"></select></label>'
                        '<label>Candidate<select id="b"></select></label>')
    html = html.replace("['before','after','final']","[...new Set([$('a').value,$('b').value])]")
    html = html.replace("function load(){", """function load(){
 const modes=catalog.filter(k=>k.endsWith('-'+$('route').value)).map(k=>k.split('-')[0]);
 for(const id of ['a','b']){
  const e=$(id), prior=e.value || (id=='a'?'Repeat':'NoShot');
  e.innerHTML=modes.map(m=>'<option>'+m+'</option>').join('');
  const standard=id=='a'?'Control':'Combined';
  e.value=modes.includes(prior)?prior:modes.includes(standard)?standard:modes[id=='a'?0:modes.length-1];
  e.onchange=load;
 }""")
    (out/'Timeline.html').write_text(html,encoding='utf8')


def reduce_one(job):
    p,root,out,quick=job
    mode = p.parent.name
    dest = out/'detail'/mode/p.name
    done=dest/'summary.json'
    if not done.exists() or 'per_frame' not in done.read_text() and (p/'compute.csv').exists():
        report=reduce_case(p,dest)
        report['images'] = sorted(int(f.stem[6:]) for f in dest.glob('frame-*.png'))
        save(done,report)
    r=json.loads(done.read_text())
    print(mode,p.name,r.get('frame_ms'),r.get('input_to_terrain_ms'),round(r.get('copies',0)/1e9,3),
          r.get('uncovered'),flush=True)
    reference=root/'live/Control'/p.name
    if mode!='Control' and (reference/'compute.csv').exists() and (p/'compute.csv').exists() and not quick:
        pair=dest/'pair.json'
        if not pair.exists():
            save(pair,compare(reference,p))
        comparison=json.loads(pair.read_text())
        r['paired']=comparison['matched_draw_ticks']
        r['raster_diff']=len(comparison['different_lod_histograms'])
        r['images_diff']=comparison['images']
    return r


def build(root,out,quick,workers):
    out.mkdir(parents=True,exist_ok=True)
    data = micro(root/'micro')
    table(out/'micro.csv', data)
    format_data=formats(root/'formats') if (root/'formats').exists() else []
    if format_data:
        table(out/'formats.csv',format_data)
    shutil.copyfile(root/'pool/policies.csv',out/'policies.csv')
    for kind in ('micro','formats','failed','debug','repro'):
        # Keep failures and extra diagnostic runs apart from the timed cohort.
        for receipt in (root/kind).rglob('run.json'):
            p=receipt.parent
            dest=out/'evidence'/p.relative_to(root)
            dest.mkdir(parents=True,exist_ok=True)
            for name in ('run.json','engine.log','console.log','times.json','compute.csv','lod.csv','timeline.csv'):
                if (p/name).exists():
                    shutil.copyfile(p/name,dest/name)
            for proof in p.glob('*/proof.txt'):
                sub=dest/proof.parent.name
                sub.mkdir(exist_ok=True)
                for name in ('proof.txt','stages.csv','fixture.scene'):
                    shutil.copyfile(proof.with_name(name),sub/name)
    for test in root.glob('*.log'):
        if test.stem.startswith(('density','mesh')):
            shutil.copyfile(test,out/'evidence'/test.name)
    for name in ('native','slots','python-tests'):
        if (root.parent/(name+'.log')).exists():
            shutil.copyfile(root.parent/(name+'.log'),out/'evidence'/(name+'.log'))
    cases = sorted(r.parent for r in (root/'live').glob('*/*/run.json'))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(reduce_one,[(p,root,out,quick) for p in cases]))
    if quick:
        return
    table(out/'overview.csv', [dict(mode=r['mode'],case=r['case'],trace=r['trace'],
          profile_median=r['instrument']['median'],profile_p95=r['instrument']['p95'],
          **{k:r[k] for k in ['frame_ms','compute_ms','input_to_terrain_ms','input_to_pixel_ms',
          'copies','writes','pages_s','vertices_s','triangles_s','uncovered','pressure','pair','scratch',
          'reservations','relocations','evictions','paired'] if k in r}) for r in results])
    timeline([p for p in cases if (p/'events.csv').exists()],out,workers)
    save(out/'runs.json',results)
    html=Path(__file__).with_name('vg83_gallery.html').read_text(encoding='utf8')
    (out/'index.html').write_text(html.replace('/*DATA*/',json.dumps([results,data,format_data])),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--workers',type=int,default=3,choices=range(1,7))
    a=parser.parse_args()
    build(a.reports,a.out,a.quick,a.workers)
