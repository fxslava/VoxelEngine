"""Read the matched w12_pool.py logs, validate accounting and emit a self-contained review."""
import argparse
import collections
import csv
import json
from pathlib import Path
import re
from w12_pool import BUDGETS, FRAMES, settings
from w12_residency import PHASES, frame_ms, route, stats

MIB=1024**2
FEEDBACK=(65536+5)*4
WINDOWS=PHASES+[('route',1,125),('feedback',3,125),('tail_a',126,157),('tail_b',158,FRAMES),('tail',126,FRAMES),
               ('all',1,FRAMES)]


def read(folder,name):
    with (folder/name).open() as source:
        return list(csv.DictReader(source))


def counters(rows):
    for r in rows:
        for key in r:
            r[key]=float(r[key]) if key=='gpu_us' else int(r[key])
        r['feedback_bytes']=FEEDBACK
        r['jobs_bytes']=112*r['generated']
        r['repair_bytes']=16*r['detail_pages']
        r['patch_bytes']=24*r['index_patches']
        r['field_bytes']=r['traffic_bytes']-FEEDBACK-r['jobs_bytes']-r['repair_bytes']-r['patch_bytes']
        assert r['field_bytes']>=0 and r['active']<=r['pool_slots'] and r['generated']<=1536
        assert r['hits']+r['generated']+r['pending']==r['requested']
        assert r['visible_pixels']==r['exact_pixels']+r['fallback_pixels']+r['uncovered_pixels']
    rows.sort(key=lambda r:r['frame'])
    assert [r['frame'] for r in rows]==list(range(1,FRAMES+1))
    return rows


def memory(mib,log,rows):
    slots=mib*MIB//1280//256*256
    buckets=1<<(2*slots-1).bit_length()
    payload=dict(pool=1024*slots,height=256*slots,table=16+16*buckets+4*slots)
    expected=dict(pool_slots=slots,decoded_bytes=payload['pool'],height_bytes=payload['height'],
                  index_bytes=payload['table'],latent_bytes=4)
    for k,v in expected.items():
        assert all(r[k]==v for r in rows), (k,v,rows[0][k])
    match=re.search(r'\[Geology\] allocation pool=(\d+) height=(\d+) table=(\d+)',log)
    if not match:
        raise ValueError('Missing DX12 allocation record')
    alloc=dict(zip(payload,map(int,match.groups())))
    assert all(alloc[k]>=v for k,v in payload.items())
    # DX12 runs use a 2- or 3-frame upload ring. Infer its depth by reconciling
    # the exact high watermarks for all grow-only 64 KiB-aligned staging buffers.
    peak=max(r['scratch_bytes'] for r in rows)
    for depth in (2,3):
        fixed=dict(feedback_hash=65536*8,feedback_list=FEEDBACK,readback=depth*(FEEDBACK+16),
                   jobs=depth*112*2048)
        dynamic={}
        for k in ('field_bytes','patch_bytes','repair_bytes'):
            dynamic[k]=sum(((max(r[k] for r in rows[i::depth])+65535)//65536)*65536 for i in range(depth))
        if sum(fixed.values())+sum(dynamic.values())==peak:
            break
    else:
        raise ValueError(f'Staging does not reconcile with {peak} scratch bytes')
    return dict(mib=mib,slots=slots,buckets=buckets,payload=payload,allocation=alloc,
                padding={k:alloc[k]-v for k,v in payload.items()},
                unspent=mib*MIB-alloc['pool']-alloc['height'],scratch=peak,
                ring=depth,fixed=fixed,staging=dynamic,
                cpu_peak=max(r['cpu_metadata_bytes'] for r in rows),
                cpu_first=rows[0]['cpu_metadata_bytes'],peak_active=max(r['active'] for r in rows),
                payload_active=max(r['active'] for r in rows)*1280)


def phase(rows,profile,spans,a,b):
    r=rows[a-1:b]
    sums={k:sum(row[k] for row in r) for k in (
        'visible_pixels','exact_pixels','fallback_pixels','uncovered_pixels','generated','detail_pages',
        'evicted','invalidated','refreshed','feedback_overflow','index_patches','traffic_bytes',
        'feedback_bytes','jobs_bytes','patch_bytes','repair_bytes','field_bytes','gpu_us')}
    distribution={k:stats([row[k] for row in r]) for k in (
        'active','generated','gpu_us','requested','pending','capacity_deficit','exact_requests','exact_hits',
        'detail_pages','index_patches','traffic_bytes','cpu_metadata_bytes','evicted')}
    coverage={k:sums[k+'_pixels']/sums['visible_pixels'] for k in ('exact','fallback','uncovered')}
    gpu=collections.defaultdict(list)
    gpu['GPU frame']=[ms for frame,ms in spans.items() if a<=frame<=b]
    for event in profile:
        f=int(event['frame'])+1
        if not a<=f<=b:
            continue
        if event['lane']=='GPU Graphics (D3D12)' and f in spans and event['scope'] in (
                'Material_Residency','Material feedback','Material pixel coverage','Material decode',
                'Material index publication','Geology gradients and AO','Lighting_Pass'):
            gpu[event['scope']].append(float(event['duration_ms']))
        if event['lane']=='CPU' and event['scope']=='Frame':
            gpu['CPU frame'].append(float(event['duration_ms']))
    return dict(frames=[a,b],totals=sums,stats=distribution,coverage=coverage,
                timing_ms={k:stats(v) for k,v in gpu.items() if v},
                dispatch_us_per_page=sums['gpu_us']/sums['generated'] if sums['generated'] else None)


def analyze(root,mib):
    folder=root/f'pool{mib}'/'Mountain'
    run=json.loads((folder/'run.json').read_text())
    assert run['ok'] and json.loads((folder/'actions.json').read_text())==route()
    flags=settings(mib,Path(run['env']['ISOLITH_GEO_FIELDS']))
    flags['ISOLITH_SECTION_TRACE']=str(Path(run['env']['ISOLITH_MATERIAL_TRACE']).with_name('section.csv'))
    assert flags.items()<=run['env'].items()
    material=counters(read(folder,'materials.csv'))
    geometry=read(folder,'section.csv')
    assert [int(r['tick']) for r in geometry]==list(range(1,FRAMES+1))
    profile=read(folder,'profile.csv.frames.csv')
    spans=frame_ms(profile)
    log=(folder/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    phases={name:phase(material,profile,spans,a,b) for name,a,b in WINDOWS}
    return dict(exe=run['exe'],seconds=run['seconds'],memory=memory(mib,log,material),phases=phases,
                geometry_max_uncovered=max(int(r['uncovered']) for r in geometry),
                geometry_end={k:int(geometry[-1][k]) for k in ('fills_total','evictions_total','refreshes_total')})


def render(all_runs):
    doc=['''<!doctype html><meta charset="utf-8"><title>Wave 12 · Physical material pools</title>
<style>
body{background:#101a21;color:#e8f1f3;font:16px/1.5 Segoe UI,sans-serif;max-width:1180px;margin:4vw auto;padding:0 3vw}
h1{font-size:38px;line-height:1.15}h2{font-size:23px;margin-top:3rem}h3{font-weight:500}p{color:#b4c7ce;max-width:96ch}
div{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:.75em .4em;text-align:right;border-bottom:1px solid #394852}
th{font-size:14px;color:#99b2bf}td:first-child,th:first-child{text-align:left}td:first-child,a{color:#6bdaac}strong{padding-right:2em}
</style>
<p>ISOLITH &nbsp; / &nbsp; WAVE 12 &nbsp; / &nbsp; INTEL UHD 630</p>
<h1>Mountain · physical pool sweep</h1>
<p>DX12 · 1280 × 720 · Granite fields · 1,536 pages per frame. Each fresh launch replays the same 125 frames through flight, a camera cut, a voxel edit and a return. Two further 32-frame windows hold the final pose. All five runs include a diagnostic GPU pass for per-pixel coverage. Timings include this overhead.</p>''']

    def table(headers,formatter):
        doc.append('<div><table><tr><th>MiB</th>'+''.join(f'<th>{h}</th>' for h in headers)+'</tr>')
        for mib,d in all_runs.items():
            items=formatter(d['memory'],d['phases'])
            assert len(items)==len(headers)
            doc.append(f'<tr><td>{mib}</td>'+''.join(f'<td>{x}</td>' for x in items)+'</tr>')
        doc.append('</table></div>')

    def mb(x):
        return f'{x/MIB:,.3f}'

    def timing(p,k='GPU frame'):
        r=p['timing_ms'].get(k)
        return f"{r['p50']:.3f} / {r['p95']:.3f}" if r else '—'

    doc.append('<h2>Cold and steady GPU frames</h2><p>Durations in ms. Cold covers frames 1–12, steady covers 126–189. A short cold interval makes P95 and P99 coincide. The final column counts uncovered geometry pages at the worst tick.</p>')
    table(['Cold P50','Cold P95','Cold P99','Steady P50','Steady P95','Steady P99','Geometry gaps'],
          lambda m,p:[f"{p[key]['timing_ms']['GPU frame'][stat]:.3f}" for key in ('cold','tail') for stat in ('p50','p95','p99')]
                     +[str(all_runs[m['mib']]['geometry_max_uncovered'])])
    doc.append('<h2>Repeated final view</h2><p>GPU median / P95 in ms. A covers frames 126–157 and B covers 158–189. Counts use complete GPU spans. Asynchronous queries can omit trailing frames.</p>')
    table(['GPU n<br>A / B','Frame A','Frame B','Residency A','Residency B','Lighting A','Lighting B'],
        lambda m,p:[' / '.join(str(p[k]['timing_ms']['GPU frame']['n']) for k in ('tail_a','tail_b'))]+
        [timing(p[k],metric) for metric in ('GPU frame','Material_Residency','Lighting_Pass') for k in ('tail_a','tail_b')])
    table(['Tail CPU frame','GPU coverage','GPU feedback','Pages generated','Detail repairs','Index patches','Transfer KiB/frame'],
        lambda m,p:[timing(p['tail'],metric) for metric in ('CPU frame','Material pixel coverage','Material feedback')]+
        [f"{p['tail']['totals'][k]:,}" for k in ('generated','detail_pages','index_patches')]+
        [f"{p['tail']['totals']['traffic_bytes']/64/1024:.2f}"])
    doc.append('''<h2>Physical memory</h2><p>Each owner reserves 1,024 bytes for albedo and detail plus 256 bytes for FP32 heights. Capacity rounds down in groups of 256 owners. The pool budget covers these two planes. The directory, staging and host metadata are reported separately. Asynchronous geometry publication after the sculpt may change the peak number of active pages across runs.</p>''')
    table(['Slots','Peak active','Albedo + detail<br>MiB','Height<br>MiB','Unused budget<br>KiB','Directory<br>MiB','Total padding<br>bytes'],
        lambda m,p:[f"{m['slots']:,}",f"{m['peak_active']:,}",mb(m['allocation']['pool']),mb(m['allocation']['height']),
                    f"{m['unspent']/1024:,.0f}",mb(m['allocation']['table']),f"{sum(m['padding'].values()):,}"])
    doc.append('''<p>The three resource sizes come from DX12 GetResourceAllocationInfo. Padding sums the difference from their logical lengths. Directory payload is a 16-byte header, 16 bytes per bucket and 4 bytes per preview. Allocation size does not measure physical working set.</p>''')
    table(['CPU first<br>MiB','CPU peak<br>MiB','Scratch<br>MiB','Fixed<br>MiB','Fields<br>MiB','Patch buffers<br>MiB','Repair buffers<br>MiB'],
        lambda m,p:[mb(m['cpu_first']),mb(m['cpu_peak']),mb(m['scratch']),mb(sum(m['fixed'].values()))]+
        [mb(m['staging'][k]) for k in ('field_bytes','patch_bytes','repair_bytes')])
    doc.append('''<p>CPU figures estimate dynamic atlas and host directory metadata, excluding allocator overhead, the field source and temporary work. Scratch is logical feedback, job, upload and readback memory. Fixed buffers plus per-ring peak uploads rounded to 64 KiB reconcile to the traced scratch peak. CPU and scratch figures exclude unrelated renderer resources.</p>
<h2>Turnover and traffic · frames 1–125</h2>''')
    table(['Generated','Detail repairs','Evictions','Index patches','Patch MiB','Total MiB','Bake µs/page'],
          lambda m,p:[f"{p['route']['totals'][k]:,}" for k in ('generated','detail_pages','evicted','index_patches')]+
          [mb(p['route']['totals'][k]) for k in ('patch_bytes','traffic_bytes')]+[f"{p['route']['dispatch_us_per_page']:.3f}"])
    doc.append('''<p>Traffic covers 262,164 bytes of feedback per frame, 112 bytes per generation job, 16 bytes per detail repair, 24 bytes per changed bucket and field uploads. It excludes on-device sampling and the initial directory clear. Bake time uses the native dispatch timestamp divided by generated pages. Detailed GPU event distributions in the JSON file use frames retained by the profiler.</p>
<h2>Visible terrain coverage</h2>
<p>Percentages are weighted by terrain pixels. Exact means all requested trilinear support is resident. Fallback means a usable alternate level exists. Uncovered means no usable level. The first two frames have no retired feedback and contribute to the full route. A second row group isolates the interval after the first feedback retirement.</p>''')
    for key,label in (('route','Route'),('feedback','After first feedback'),('teleport','Camera cut'),('sculpt','Sculpt'),('return','Return'),('tail','Stationary tail')):
        doc.append(f'<h3>{label}</h3>')
        table(['Exact','Fallback','Uncovered','Pending P50','Unfunded P50','Feedback overflows'],
              lambda m,p:[f'{v:.5%}' for v in p[key]['coverage'].values()]+
              [f"{p[key]['stats'][k]['p50']:,.0f}" for k in ('pending','capacity_deficit')]+
              [f"{p[key]['totals']['feedback_overflow']:,}"])
    doc.append('<h2>Evidence</h2><p><a href="pools.json">All phases and counters</a> · <a href="path.json">Camera and edit script</a></p>')
    for mib in all_runs:
        doc.append(f'<p><strong>{mib} MiB</strong>'+ ' · '.join(
            f'<a href="pool{mib}/Mountain/{f}">{f}</a>' for f in ('run.json','engine.log','materials.csv','section.csv','profile.csv.frames.csv'))+'</p>')
    return ''.join(doc)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    runs={mib:analyze(folder,mib) for mib in BUDGETS}
    assert len({d['exe'] for d in runs.values()})==1
    (folder/'pools.json').write_text(json.dumps(runs,indent=2))
    (folder/'pools.html').write_text(render(runs),encoding='utf-8')
