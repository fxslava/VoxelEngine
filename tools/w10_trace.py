"""Audit Wave 10 GPU readbacks and produce a self-contained interactive report.

python -B tools/w10_trace.py grass.csv --mode grass --blades 24 8 3 --output analysis \
    --profile profile.csv.frames.csv --baseline off/profile.csv.frames.csv
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics as stats


SLOTS = [64, 160, 384]
DEFAULT_BLADES = (24, 8, 3)
MAX_BLADES = (30, 10, 3)
VERTICES_PER_BLADE = (15, 9, 3)
UNIQUE_VERTICES_PER_BLADE = (7, 5, 3)
REQUIRED = ['frame', *(f's{i}' for i in range(32)), 'draw0', 'draw1', 'draw2']


def describe(numbers):
    values = sorted(numbers)
    if not values:
        return None
    return dict(n=len(values), mean=stats.fmean(values), p50=stats.median(values),
                p95=values[math.ceil(.95*len(values))-1], maximum=values[-1], total=sum(values))


def profile(path, warmup=0):
    # The renderer and asynchronous readback use different frame domains.
    # Do not infer frame alignment or estimate GPU time from CPU samples.
    scopes = dict(frame_cpu={}, scene_gpu={}, grass_gpu={})
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for record in csv.DictReader(stream):
            if int(record['frame']) < warmup:
                continue
            lane, scope = record['lane'], record['scope']
            if lane == 'CPU' and scope == 'Frame':
                target = scopes['frame_cpu']
            elif lane.startswith('GPU') and scope in ('Scene', 'Grass_Render'):
                target = scopes['grass_gpu' if scope == 'Grass_Render' else 'scene_gpu']
            elif lane == 'GPU Graphics (D3D12)' and scope.startswith('Grass '):
                target = scopes.setdefault(scope, {})
            else:
                continue
            frame = int(record['frame'])
            duration = float(record['duration_ms'])
            if not math.isfinite(duration) or duration < 0:
                raise ValueError(f'Invalid timing at {path}, frame {frame}')
            target[frame] = target.get(frame, 0.) + duration
    return {key: describe(values.values()) for key, values in scopes.items()}


def load(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        if not set(REQUIRED).issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError(f'Bad counter header {fields}')
        rows = [{key: int(value) for key, value in row.items()} for row in reader]
    if not rows:
        raise ValueError('No GPU readbacks')
    return rows


def capacities(row):
    return [row.get(f'capacity{i}', cap) for i,cap in enumerate(SLOTS)]


def layout(blades, slots=SLOTS, indexed=False):
    if len(blades) != 3 or any(not 1 <= b <= cap for b, cap in zip(blades, MAX_BLADES)):
        raise ValueError(f'Expected positive per-LOD blade counts up to {MAX_BLADES}')
    per_blade = UNIQUE_VERTICES_PER_BLADE if indexed else VERTICES_PER_BLADE
    vertices = [b*v for b,v in zip(blades, per_blade)]
    references = [b*v for b,v in zip(blades, VERTICES_PER_BLADE)]
    capacity = [n*256*v for n,v in zip(slots, vertices)]
    return dict(slots=slots, blades_per_patch=blades, vertices_per_blade=per_blade,
                indexed=indexed, references_per_patch=references,
                index_template_bytes=2*sum(references) if indexed else 0,
                vertices_per_patch=vertices, vertex_capacity=capacity,
                vertex_base=[0, capacity[0], capacity[0]+capacity[1]],
                geometry_bytes=16*sum(capacity))


def audit(rows, mode, blades=DEFAULT_BLADES):
    indexed = rows[0].get('indexed',0)
    vertices = layout(blades, indexed=bool(indexed))['vertices_per_patch']
    roots = mode in ('points', 'lines')
    caps = capacities(rows[0])
    issues = []
    previous = None
    gaps = 0
    for row in rows:
        frame = row['frame']
        s = [row[f's{i}'] for i in range(32)]
        drawn = [row[f'draw{i}'] for i in range(3)]

        def check(ok, name):
            if not ok:
                issues.append(dict(frame=frame, reason=name))

        check(all(0 <= v <= 0xffffffff for v in row.values()), 'Invalid unsigned counter')
        if previous is not None:
            check(frame > previous, 'Duplicate or unordered frame')
            gaps += max(0, frame - previous - 1)
        previous = frame
        check(row.get('indexed',0) == indexed and indexed in (0,1), 'Invalid or changing index layout')
        check(s[30] <= s[0]*256, 'Instance stores exceed candidates')
        check(1 <= s[0] <= 4096 and s[1] <= s[0], 'Invalid instance window')
        check(s[0] == rows[0]['s0'] and capacities(row) == caps, 'Pool layout changed within trace')
        check(s[2] == s[1]*256 and s[2]+s[3] == s[0]*256, 'Candidate partition')
        check(s[5] <= s[4] <= s[0]*256 and s[5] <= s[6] <= s[0]*256, 'Projection or mask overflow')
        check(s[7] == s[8] <= s[0]*256, 'Live count changed before culling')
        check(s[8] == sum(s[9:13])+s[22]+s[23], 'Visibility and rejection partition')
        check(s[13:16] == drawn, 'Compacted and indirect counts disagree')
        if roots:
            check(drawn == [s[22]+s[23], 0, 0], 'Root debug compaction')
        else:
            check(sum(drawn) == s[23], 'Geometry-backed compaction')
        for lod, (cap, verts) in enumerate(zip(caps, vertices)):
            check(1 <= cap <= 4096, f'LOD {lod} invalid pool capacity')
            resident = row.get(f'resident{lod}', min(cap,s[0]))
            check(s[16+lod] <= resident <= min(cap,s[0]), f'LOD {lod} generation or residency overflow')
            check(s[19+lod] == s[16+lod]*256*verts, f'LOD {lod} generated vertex mismatch')
            if not roots:
                check(drawn[lod] <= resident*256, f'LOD {lod} indirect reference overflow')
            if f'generated{lod}' in row:
                check(row[f'generated{lod}'] == s[16+lod], f'LOD {lod} host/GPU generation mismatch')
    return issues, gaps


def summarize(rows, mode, blades=DEFAULT_BLADES):
    issues, gaps = audit(rows, mode, blades)
    patch = layout(blades, capacities(rows[0]), bool(rows[0].get('indexed',0)))
    chunks = rows[0]['s0']
    candidates = chunks*256
    counters = {field: describe(r[field] for r in rows) for field in rows[0] if field != 'frame'}
    visible = counters['s22']['total'] + counters['s23']['total']
    total = sum(counters[f'draw{i}']['total'] for i in range(3))
    # Logical sizes exclude allocation padding, readback, HiZ and staging.
    sizes = dict(instances=48*candidates, index_template=patch['index_template_bytes'],
                 geometry_by_lod=[v*16 for v in patch['vertex_capacity']],
                 refs=3*candidates*4, bits=3*candidates//8, feedback=chunks*16, chunks=chunks*32)
    workload = dict(generated_bytes=describe(sum(r[f's{19+i}'] for i in range(3))*16 for r in rows))
    # Earlier traces have zero in reserved s30. A valid instrumented trace
    # stores at least every newly seeded record in its initial dirty frame.
    if any(r['s30'] for r in rows) or 'indexed' in rows[0]:
        workload['instance_store_bytes'] = describe(r.get('instanceBytes',r['s30']*48) for r in rows)
    workload['reference_store_bytes'] = describe(sum(r[f'draw{i}'] for i in range(3))*4 for r in rows)
    workload['readback_bytes_per_frame'] = chunks*16+128+4*(rows[0].get('rootBins',0)+int('missingRoots' in rows[0]))+(60 if patch['indexed'] else 48)
    workload['visible_patches'] = describe(r['s22']+r['s23'] for r in rows)
    workload['rendered_patches'] = describe(sum(r[f'draw{i}'] for i in range(3)) for r in rows)
    if all(f'resident{i}' in rows[0] and cap > 0 for i,cap in enumerate(patch['slots'])):
        workload['geometry_utilization_by_lod'] = [
            describe(r[f'resident{i}']/cap for r in rows) for i,cap in enumerate(patch['slots'])]
        # Weight by allocated bytes, since one L0 slot is larger than one L2 slot.
        workload['geometry_utilization'] = describe(
            sum(r[f'resident{i}']*256*v*16 for i,v in enumerate(patch['vertices_per_patch'])) /
            patch['geometry_bytes'] for r in rows)
    # Work submitted by indirect draws. Per-blade VS rejection and PS depth
    # rejection can reduce coverage and cannot be inferred from these counts.
    if mode not in ('points','lines'):
        workload['drawn_blades'] = describe(sum(r[f'draw{i}']*b for i,b in enumerate(blades)) for r in rows)
        workload['drawn_vertices'] = describe(sum(r[f'draw{i}']*v for i,v in enumerate(patch['vertices_per_patch']))
                                              for r in rows)
        # Counts triangle-list references, unaffected by post-transform cache reuse.
        workload['drawn_triangles'] = describe(sum(r[f'draw{i}']*(v//3) for i,v in enumerate(patch['references_per_patch']))
                                               for r in rows)
    else:
        workload['drawn_triangles'] = describe(2*r['draw0'] for r in rows)
    return dict(mode=mode, patch=patch, workload=workload, records=len(rows),
                resident_chunks=chunks, resident_patches=candidates, first=rows[0]['frame'], last=rows[-1]['frame'],
                gaps=gaps, violations=issues, counters=counters, logical_bytes=sizes,
                drawn_instances=total, visible_requests=visible,
                geometry_miss_ratio=counters['s22']['total']/visible if visible else None,
                frames_with_missing_geometry=sum(r['s22'] > 0 for r in rows),
                first_draw_frame=next((r['frame'] for r in rows if sum(r[f'draw{i}'] for i in range(3))),None))


HTML = r"""<!doctype html><meta charset="utf-8"><title>ISOLITH • Distribution trace</title>
<style>
body{background:#101820;color:#dce7ea;font:15px system-ui;max-width:1060px;margin:2em auto;padding:0 2em}
h1{font-size:30px;margin:0} header,section{display:flex;gap:14px;align-items:center}
header{justify-content:space-between} b{color:#7fe3c5} small{color:#b4c3ce} input{flex:1}
article{background:#182633;padding:14px 18px;margin:12px 0;border-radius:8px}
svg{display:block;width:100%;height:90px;cursor:crosshair;margin-top:8px}
label{margin-right:18px;font:14px monospace} table{width:100%;text-align:right;font-variant-numeric:tabular-nums}
th,td{padding:4px} td:first-child,th:first-child{text-align:left} pre{white-space:pre-wrap;color:#ffa18d}
</style>
<header><h1>ISOLITH <small> / Distribution trace</small></h1><b id="mode"></b></header>
<p id="status"></p><pre id="errors"></pre>
<article><header><strong>Patch geometry budget</strong><b id="budget"></b></header>
<table><thead><tr><th>LOD</th><th>Slots</th><th>Blades / patch</th><th>Vertices / patch</th>
<th>First vertex</th><th>MiB</th><th>Mean used</th></tr></thead><tbody id="lod"></tbody></table></article>
<section><strong id="frame"></strong><input type="range" min="0" value="0" id="slider" aria-label="Frame"></section>
<div id="charts"></div><div id="timing"></div>
<script>
const data=DATA_JSON, report=data.summary, rows=data.rows, $=id=>document.getElementById(id);
$('mode').textContent=report.mode.toUpperCase();
$('status').textContent=rows.length+' readbacks • '+report.gaps+' missing frames • '+report.violations.length+
 ' counter violations • '+(report.geometry_miss_ratio==null?'No visible requests':
 (100*report.geometry_miss_ratio).toFixed(2)+'% visible requests missing geometry');
$('errors').textContent=report.violations.slice(0,12).map(v=>'Frame '+v.frame+' — '+v.reason).join('\n');
const p=report.patch, use=report.workload.geometry_utilization_by_lod;
$('status').textContent=report.resident_patches.toLocaleString()+' resident patches • '+$('status').textContent;
for(const r of rows){
 r.visible=r.s22+r.s23;
 r.rendered=r.draw0+r.draw1+r.draw2;
 if(report.workload.drawn_blades){
  r.blades=p.blades_per_patch.reduce((sum,n,i)=>sum+r['draw'+i]*n,0);
  r.triangles=p.references_per_patch.reduce((sum,n,i)=>sum+r['draw'+i]*(n/3),0);
 }
}
$('budget').textContent=(p.geometry_bytes/1048576).toFixed(2)+' MiB';
$('lod').innerHTML=p.slots.map((n,i)=>'<tr><td>'+i+'</td><td>'+n+'</td><td>'+p.blades_per_patch[i]+
 '</td><td>'+p.vertices_per_patch[i]+'</td><td>'+p.vertex_base[i].toLocaleString()+'</td><td>'+
 (report.logical_bytes.geometry_by_lod[i]/1048576).toFixed(2)+'</td><td>'+
 (use?(100*use[i].mean).toFixed(1)+'%':'—')+'</td></tr>').join('');
const colors=['#68e8c1','#ffbc71','#9babff','#f88b98'], redraw=[];
$('slider').max=rows.length-1;
function select(){let i=Number($('slider').value);$('frame').textContent='Frame '+rows[i].frame;
 for(let f of redraw)f(i)}
function plot(title,fields){
 let keys=Object.keys(fields);if(keys.some(k=>!(k in rows[0])))return;
 let peak=rows.reduce((m,r)=>Math.max(m,...keys.map(k=>r[k])),1);
 const section=document.createElement('article');
 const x=i=>i*1000/Math.max(1,rows.length-1);
 section.innerHTML='<header><strong>'+title+'</strong><small>Scale 0 – '+peak.toLocaleString()+'</small></header>'+
 '<svg viewBox="0 0 1000 100" preserveAspectRatio="none">'+keys.map((k,j)=>
 '<polyline fill="none" stroke="'+colors[j]+'" stroke-width="2" points="'+rows.map((r,i)=>
 x(i)+','+(96-92*r[k]/peak)).join(' ')+'"/>').join('')+
 '<line y1="0" y2="100" stroke="#fff"/></svg><div></div>';
 $('charts').append(section);
 const svg=section.querySelector('svg'), line=section.querySelector('line');
 svg.onpointermove=e=>{let b=svg.getBoundingClientRect();
 $('slider').value=Math.round((e.clientX-b.left)/b.width*(rows.length-1));select()};
 redraw.push(i=>{line.setAttribute('x1',x(i));line.setAttribute('x2',x(i));
 section.querySelector('div').innerHTML=keys.map((k,j)=>'<label style="color:'+colors[j]+'">'+
 fields[k]+' '+rows[i][k].toLocaleString()+'</label>').join('')});
}
plot('Root sampling',{s4:'Projected',s5:'Matched',s6:'Mask reads',s7:'Live'});
plot('Rejected instances',{s9:'Distance',s10:'Frustum',s11:'Occlusion',s12:'Thinning'});
plot('Patches',{visible:'Visible before misses',rendered:'Drawn'});
plot('Submitted geometry',{blades:'Blades',triangles:'Triangles'});
plot('Indirect instance counts',{draw0:'LOD 0',draw1:'LOD 1',draw2:'LOD 2'});
plot('Geometry demand',{s23:'Ready',s22:'Missing'});
plot('Generated vertices',{s19:'LOD 0',s20:'LOD 1',s21:'LOD 2'});
plot('New geometry chunks',{s16:'LOD 0',s17:'LOD 1',s18:'LOD 2'});
for(const key of ['resident','evicted','denied'])plot('Chunks '+key,{[key+0]:'LOD 0',[key+1]:'LOD 1',[key+2]:'LOD 2'});
$('slider').oninput=select;select();
if(report.profile_ms){
 let text='<h2>Timing samples</h2><table><tr><th>Scope</th><th>Frames</th><th>Mean ms</th><th>P50 ms</th><th>P95 ms</th></tr>';
 for(const set of ['profile_ms','baseline_ms'])for(const [k,v] of Object.entries(report[set]||{})){
 if(v)text+='<tr><td>'+(set==='baseline_ms'?'Baseline ':'')+k+'</td><td>'+v.n+'</td>'+
 [v.mean,v.p50,v.p95].map(x=>'<td>'+x.toFixed(3)+'</td>').join('')+'</tr>'}
 $('timing').innerHTML=text+'</table><p>Profiler and GPU readback windows are summarized independently.</p>';
}
</script>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace',type=Path)
    parser.add_argument('--mode',choices=('grass','points','lines','lod','residency'),default='grass')
    parser.add_argument('--blades',nargs=3,type=int,default=DEFAULT_BLADES,metavar=('NEAR','MID','FAR'),
                        help='blades per patch, default 24 8 3 and maximum 30 10 3')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--profile',type=Path,help='profile.csv.frames.csv from the same run')
    parser.add_argument('--baseline',type=Path,help='matched controls with distributions off')
    parser.add_argument('--require-draw',action='store_true')
    parser.add_argument('--warmup',type=int,default=0,help='Ignore earlier frame numbers in each data source')
    args = parser.parse_args()
    try:
        layout(args.blades)
    except ValueError as exc:
        parser.error(str(exc))
    rows = [r for r in load(args.trace) if r['frame'] >= args.warmup]
    if not rows:
        parser.error('No readbacks after warmup')
    summary = summarize(rows,args.mode,args.blades)
    if args.require_draw and not summary['drawn_instances']:
        summary['violations'].append(dict(frame=rows[-1]['frame'],reason='No indirect instances drawn'))
    if args.profile:
        summary['profile_ms'] = profile(args.profile,args.warmup)
    if args.baseline:
        if not args.profile:
            parser.error('--baseline requires --profile')
        baseline = summary['baseline_ms'] = profile(args.baseline,args.warmup)
        summary['mean_delta_ms'] = {k:v['mean']-baseline[k]['mean']
                                    for k,v in summary['profile_ms'].items() if v and baseline.get(k)}
    args.output.mkdir(parents=True,exist_ok=True)
    data = json.dumps(dict(rows=rows,summary=summary),allow_nan=False).replace('<',r'\u003c')
    (args.output/'trace.html').write_text(HTML.replace('DATA_JSON',data),encoding='utf-8')
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print({k:v for k,v in summary.items() if k not in ('counters','logical_bytes','violations')})
    if summary['violations']:
        raise SystemExit(f"{len(summary['violations'])} violations. First: {summary['violations'][0]}")


if __name__ == '__main__':
    main()
