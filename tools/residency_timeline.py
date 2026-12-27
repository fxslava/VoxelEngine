"""Build a self-contained residency comparison from editor page traces.

python -B tools/residency_timeline.py comparison.html old-route route-dx new-route

Each directory supplies events.csv and optionally args.txt. The adjacent JSON
uses the same data as the viewer. Page identities are (lod,x,y,z), never slots.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import csv
import json
from pathlib import Path
import re


REASONS = {
    'densityCold', 'densityReplacement', 'densityReuse', 'densityFree',
    'densityRefused', 'densityDenied', 'stagingPending', 'cascadeInvalid',
    'providerMissing', 'meshCold', 'meshReplacement', 'meshGovernor',
    'scratchDenied', 'scratchAdd', 'scratchRefresh', 'meshDenied',
    'densityCopy', 'densityUpload', 'densityCompose', 'meshEmpty', 'meshCommit',
}
ADDS = {'add': 'mesh', 'densityAdd': 'density'}
EVICTS = {'evict': 'mesh', 'densityEvict': 'density'}
FILLS = {'densityUpload', 'densityCopy', 'densityCompose'}
PHYSICAL = 'physicalMapping meshRelocate meshBind meshClear fillOwners bakeSubmitted compactBytes'.split()
METRICS = (
    'add evict densityAdd densityEvict refresh publish meshReload densityReload '
    'meshRepeat densityFill densityRepeat turnover drawCount drawDelta lodDelta '
    'holes requested coldWithFree scratchDenied meshDenied stagingPending '
    'densityDenied densityRefused cascadeInvalid providerMissing meshEmpty '
    'densityCold densityReplacement meshCold meshReplacement meshGovernor '
    'feedbackDeferred feedbackConsumed materialReserve materialEvict materialPinned materialReset'
).split() + PHYSICAL


def distribution(histogram):
    n = sum(histogram.values())
    if not n:
        return {'n': 0}
    out = {'n': n, 'min': min(histogram), 'max': max(histogram)}
    cumulative = 0
    for value, count in sorted(histogram.items()):
        cumulative += count
        for q in (50, 95):
            if 100 * cumulative >= n * q:
                out.setdefault(f'p{q}', value)
    return out


class DistinctReuse:
    """Distinct keys drawn strictly between successive draw frames, excluding endpoints."""

    def __init__(self):
        self.last = {}
        self.sorted_frames = []
        self.hist = Counter()
        self.returning = Counter()

    def observe(self, frame, keys):
        times = self.sorted_frames
        # Query the same history for every key. Draw iteration order is arbitrary.
        old = [self.last[k] for k in keys if k in self.last]
        for previous in old:
            distance = len(times) - bisect_right(times, previous)
            self.hist[distance] += 1
            if frame > previous + 1:
                self.returning[distance] += 1
        for previous in old:
            times.pop(bisect_left(times, previous))
        times.extend([frame] * len(keys))
        self.last.update(dict.fromkeys(keys, frame))


def summary(frames, detailed, backend):
    counts = {m: sum(f[m] for f in frames) for m in METRICS}
    for metric in ('requested', 'drawCount'):
        values = [f[metric] for f in frames]
        counts[metric] = {'min': min(values), 'max': max(values), 'end': values[-1]}
    counts['frames'] = len(frames)
    counts['holeFrames'] = sum(f['holes'] > 0 for f in frames)
    counts['drawChangeFrames'] = sum(f['drawDelta'] > 0 for f in frames)
    counts['lodChangeFrames'] = sum(f['lodDelta'] > 0 for f in frames)
    counts['endLod'] = frames[-1]['lod']
    counts['turnoverPeak'] = max(f['turnover'] for f in frames)
    for field in ('reasons', 'byLod'):
        combined = Counter()
        for row in frames:
            combined.update(row[field])
        counts[field] = dict(combined)
    if not detailed:
        for metric in (*REASONS, 'densityFill', 'densityRepeat', 'coldWithFree'):
            if metric in counts:
                counts[metric] = None
    if not counts['feedbackConsumed'] and not counts['feedbackDeferred']:
        counts['feedbackConsumed'] = counts['feedbackDeferred'] = None
    if backend == 'dx12':
        for metric in ('densityAdd', 'densityEvict', 'densityReload', 'meshRepeat'):
            counts[metric] = None
    return counts


def analyze(folder):
    args = folder / 'args.txt'
    command = args.read_text(encoding='utf-8-sig') if args.exists() else ''
    backend = re.search(r'--backend\s+(\S+)', command)
    frames, reloads = [], []
    seen, retired = {}, {}
    reuse = DistinctReuse()
    gaps = {'density': Counter(), 'mesh': Counter()}
    previous, levels = set(), Counter()
    events, counts, reasons = Counter(), Counter(), Counter()
    lod_events = Counter()
    loads, drawn, samples = {}, set(), []
    with (folder / 'events.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = csv.reader(stream)
        if next(rows, []) != 'us,event,lod,x,y,z,slot,revision'.split(','):
            raise ValueError(f'{folder}: unknown trace schema')
        for us, event, lod, x, y, z, slot, revision in rows:
            events[event] += 1
            if event == 'draw':
                drawn.add((lod, x, y, z))
                continue
            if event.startswith('replay'):
                continue
            frame = len(frames) + 1
            key = (lod, x, y, z)
            if event in ('fillComposed', 'fillEdit', 'fillWindow', 'fillDecoded'):
                counts['fillOwners'] += 1
            if event in ('bakeRefresh', 'bakeAdd'):
                counts['bakeSubmitted'] += 1
            if event == 'cudaKernelD2D' and slot == '2':
                counts['compactBytes'] += int(revision)
            if event == 'coverage':
                counts['requested'], counts['holes'] = int(slot), int(revision)
            elif event in ('meshHead', 'meshLoad', 'densityLoad', 'meshDemand'):
                loads[event] = [int(revision), int(slot)]
            elif event == 'present':
                if counts['coverage'] != 1:
                    raise ValueError(f'{folder}: frame {frame} has {counts["coverage"]} coverage samples')
                reuse.observe(frame, drawn)
                current = Counter(k[0] for k in drawn)
                changed = drawn ^ previous if frames else set()
                counts['drawCount'] = len(drawn)
                counts['drawDelta'] = len(changed)
                counts['lodDelta'] = int(bool(frames) and levels != current)
                counts['turnover'] = sum(counts[m] for m in (*ADDS, *EVICTS))
                row = {m: counts[m] for m in METRICS}
                row['reloadKeys'] = [r[0] + ' ' + r[1] + ' after ' + str(r[4]) + 'f'
                                     for r in reloads[-4:] if r[3] == frame]
                row.update(lod=dict(current), byLod=dict(lod_events), reasons=dict(reasons),
                           loads=loads, samples=samples, presentUs=int(us))
                if changed:
                    row['drawChange'] = [('+' if k in drawn else '-') + '/'.join(k)
                                         for k in sorted(changed)]
                    row['drawChangeByLod'] = dict(Counter(k[0] for k in changed))
                frames.append(row)
                previous, levels = drawn, current
                loads, drawn, samples = {}, set(), []
                counts, reasons, lod_events = Counter(), Counter(), Counter()
                continue
            elif event.startswith('material.'):
                reasons[event] += 1
                counts['material' + event.split('.')[-1].capitalize()] += 1
            elif event in REASONS:
                reasons[event] += 1
                if event == 'densityCold' and int(revision) > 0:
                    counts['coldWithFree'] += 1
            counts[event] += 1
            if event in ADDS or event in EVICTS or event in FILLS or event == 'publish':
                lod_events[event + '/L' + lod] += 1
                if len(samples) < 4:
                    samples.append(f'{event} {"/".join(key)}')
            if event in EVICTS:
                retired[EVICTS[event], key] = frame
            if event in ADDS:
                layer = ADDS[event]
                last = retired.pop((layer, key), None)
                if last is not None:
                    counts[layer + 'Reload'] += 1
                    gaps[layer][frame - last] += 1
                    reloads.append([layer, '/'.join(key), last, frame, frame - last])
            if event in FILLS:
                counts['densityFill'] += 1
            # A CUDA add is a published run. DX12 add reserves a slot before staging.
            # Compare the logged revision as a proxy, never infer byte equality.
            if event in ('add', 'publish') or event in FILLS:
                layer = 'density' if event in FILLS else 'mesh'
                if seen.get((layer, key)) == revision:
                    counts[layer + 'Repeat'] += 1
                seen[layer, key] = revision
    if not frames or counts['coverage'] or drawn or any(counts[m] for m in METRICS):
        raise ValueError(f'{folder}: missing complete presents or truncated coverage')
    expected = re.search(r'--exit-after-frame\s+(\d+)', command)
    if expected and int(expected.group(1)) != len(frames):
        raise ValueError(f'{folder}: expected {expected.group(1)} frames, got {len(frames)}')
    detailed = bool(events['densityLoad'] or events['meshLoad'])
    stationary = len(frames) >= 1250 and not re.search(r'--(?:terrain-script|exercise-|replay)', command)
    backend = backend.group(1) if backend else 'unknown'
    totals = summary(frames, detailed, backend)
    tail = summary(frames[-1000:], detailed, backend) if stationary else None
    if not events['physicalMapping'] and not events['cudaH2D']:
        for metric in PHYSICAL:
            totals[metric] = None
            if tail:
                tail[metric] = None
    samples = folder / 'raster.csv'
    if samples.exists():
        with samples.open(newline='') as stream:
            for sample in csv.DictReader(stream):
                # CSV frame zero is the first presented view. The deferred
                # ring can leave missing samples at cuts and shutdown.
                row = frames[int(sample['frame'])]
                row['rasterAdjacent'] = max(-1, int(sample['adjacentChanged']))
                if sample['sameView'] == '1':
                    row['rasterFixed'] = int(sample['changed'])
                row['finePixels'] = int(sample['lod0'])
    for metric in ('rasterAdjacent', 'rasterFixed', 'finePixels'):
        for row in frames:
            if row.get(metric, -1) < 0:
                row[metric] = None
        for result, interval in ((totals, frames), (tail, frames[-1000:])):
            if result:
                values = [row[metric] for row in interval if row[metric] is not None]
                result[metric] = sum(values) if values else None
    for metric in METRICS:
        if totals[metric] is None:
            for row in frames:
                row[metric] = None
    return dict(backend=backend, detailed=detailed,
                totals=totals, events=dict(events), last1000=tail,
                reuseDistance=distribution(reuse.hist), returningDistance=distribution(reuse.returning),
                reloadGap={k: distribution(v) for k, v in gaps.items()},
                reloads=reloads, frames=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('folders', nargs='+', type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() != '.html':
        parser.error('Output must end in .html')
    runs = {}
    for folder in args.folders:
        if folder.name in runs:
            parser.error(f'Duplicate run name {folder.name}')
        runs[folder.name] = analyze(folder)
    data = json.dumps(runs, separators=(',', ':'), sort_keys=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.with_suffix('.json').write_text(data, encoding='utf-8')
    args.output.write_text(VIEWER.replace('__RUNS__', data.replace('<', r'\u003c')), encoding='utf-8')


VIEWER = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ISOLITH · Residency timeline</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101721;color:#ebf3fb;font:14px/1.5 "Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1480px;margin:auto;padding:28px 4vw}h1{font-size:clamp(25px,3vw,38px);letter-spacing:-.04em;margin:4px 0}
h2{font-size:17px;margin:0 0 12px}.eyebrow{letter-spacing:.18em;color:#6bdec9;font-weight:650;font-size:12px}
p,small,label,th{color:#a7bacd}p{margin:6px 0 14px}section{margin:18px 0;padding:20px;border:1px solid #2a394b;background:#16212f;border-radius:12px}
.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.spread{justify-content:space-between}
input,select,button{accent-color:#6bdec9;color:inherit;background:#1f3042;border:1px solid #405367;border-radius:6px;padding:7px;cursor:pointer;font:inherit}
input[type=number]{width:84px}button:hover,tr:hover{background:#26384b}label{display:inline-flex;align-items:center;gap:6px}
#legend label{cursor:pointer;color:inherit}i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}
canvas{display:block;width:100%;height:300px;cursor:crosshair;touch-action:none}#legend{margin:14px 0}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{padding:9px;text-align:right;border-bottom:1px solid #2a394b}
th{font-size:12px;font-weight:500}td:first-child,th:first-child{text-align:left}td.hot{color:#ffb571}
#tip{position:fixed;pointer-events:none;border-radius:7px;background:#0b111bee;padding:12px 16px;box-shadow:0 4px 20px #0005}
#facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(265px,1fr));gap:16px}
article{border-left:2px solid #455568;padding-left:13px;overflow-wrap:anywhere}article b{display:block;margin-bottom:4px}
details{margin-top:12px;color:#a7bacd}summary{cursor:pointer;color:#bdcfe1}a{color:#79e2d4}
</style>
<main><div class="eyebrow">ISOLITH &nbsp; / &nbsp; WAVE 6.3</div>
<h1>Cache residency timeline</h1>
<p>Compare virtual pages across CUDA and native DX12. Frame numbers follow completed presents within each run.</p>
<section><div class="row spread"><select id="metric" aria-label="Timeline metric"></select>
<div class="row"><label>From <input id="lo" type="number" min="1"></label>
<label>To <input id="hi" type="number" min="1"></label>
<button id="reset">Full run</button><button id="tail">Stationary 1,000</button></div></div>
<div class="row" id="legend"></div>
<canvas id="chart" aria-label="Selected metric by frame. Drag a range to zoom."></canvas>
<div id="tip" hidden></div>
<div class="row spread"><small>Hover to inspect · Drag to zoom · Click to pin a frame · Double-click to reset</small>
<label>Frame <input id="pin" type="number" min="1"></label></div></section>
<section><h2 id="heading">Range totals</h2><div class="scroll"><table id="summary"></table></div>
<p id="note"></p>
<details><summary>How to read these counts</summary>
<p>CUDA adds are published runs. DX12 adds reserve coupled density and mesh handles before staging.
Separate density columns apply to CUDA. Turnover counts recorded additions plus evictions across those ledgers.
Compare within one backend. A dash means unavailable. A reload follows an observed eviction of the same virtual key.
Draw Δ counts set entries and exits from the preceding frame. LOD Δ counts frames with a changed selected-level histogram.
These selections precede final GPU visibility and differ in how they treat empty pages.</p>
<p>Rendered LOD compares depth-tested terrain at the same pixel. Adjacent frames include jitter and camera motion.
Fixed views match projection phase and camera. Background transitions are excluded. Gaps indicate missing or
incomparable samples. Mesh offset changes exclude unchanged offsets on a buffer swap.
Compaction payload measures logical copy bytes requested by CUDA kernels.</p>
<p>Repeat counts compare consecutive logged revisions for one key. Density copy, upload and composition use the reported
consumer revision or default stamp. Matching stamps flag suspected repeated work without establishing identical bytes.
DX12 reservations do not establish geometry generation. Material events distinguish surface, solid and decoded pages when tracing is enabled.
The stationary shortcut selects the final 1,000 frames of eligible fixed-camera runs, including their transition from the preceding frame.</p></details></section>
<section><h2 id="focus"></h2><div id="facts"></div></section>
<section><h2>Reuse and resource constraints · full runs</h2><div class="scroll"><table id="reuse"></table></div>
<p>Each pair shows median / 95th percentile. Reload gaps count frames. Return distance counts distinct draw keys in intervening frames
after a key skips at least one frame. Free-slot retirements count density cold evictions with positive pre-release free supply.</p>
<div id="causes"></div></section>
</main>
<script id="payload" type="application/json">__RUNS__</script>
<script>
const runs=JSON.parse(document.getElementById('payload').textContent), names=Object.keys(runs), $=id=>document.getElementById(id);
const colors=['#5ee1c2','#ffb46d','#82adff','#ef8eba','#d6d86e','#b8a1ff','#5ccce5','#fa8b7b'];
const metrics={turnover:'Cache turnover',meshReload:'Mesh reloads',densityReload:'Density reloads',
 add:'Mesh adds',evict:'Mesh evictions',densityAdd:'Density grants',densityEvict:'Density evictions',
 rasterFixed:'Rendered LOD changes · fixed view, matched phase (pixels)',rasterAdjacent:'Rendered LOD changes · adjacent (pixels)',
 finePixels:'Rendered L0 pixels',physicalMapping:'Physical table changes',meshRelocate:'Mesh offset changes',
 meshBind:'Mesh slice bindings',meshClear:'Mesh slice clears',fillOwners:'Density owner fills',
 bakeSubmitted:'Submitted geometry bakes',compactBytes:'Compaction payload (bytes)',
 densityFill:'Density consumer fills',densityRepeat:'Repeated density fills',meshRepeat:'Repeated mesh stamps',
 refresh:'Refresh requests issued',publish:'Refresh publications',meshEmpty:'Measured empty',
 drawCount:'Selected draw keys',drawDelta:'Draw set changes',requested:'Requested leaves',holes:'Coverage holes',
 coldWithFree:'Cold retirements with free slots',stagingPending:'Pending staging',scratchDenied:'Scratch denials',
 meshDenied:'Mesh denials',densityDenied:'Density denials',densityRefused:'Refused grants',cascadeInvalid:'Invalid cascade',
 materialReserve:'Material reservations',materialEvict:'Material evictions',materialPinned:'Material pin refusals',
 feedbackDeferred:'Feedback deferred',feedbackConsumed:'Feedback consumed',densityLoad:'Density slots used (%)',meshLoad:'Mesh target used (%)'};
const color=n=>colors[names.indexOf(n)%colors.length], fmt=v=>v==null?'—':v.toLocaleString('en-US',{maximumFractionDigits:1});
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const dot=n=>'<i style="background:'+color(n)+'"></i>'+esc(n);
const labels=o=>Object.entries(o).map(([k,v])=>esc(k)+' '+fmt(v)).join(' · ');
const enabled=new Set(names), canvas=$('chart'), ctx=canvas.getContext('2d');
const max=Math.max(...names.map(n=>runs[n].frames.length));
let low=1, high=max, pin=1, drag=null, hover=null;
const active=()=>names.filter(n=>enabled.has(n));
function valid(n,k){
 const r=runs[n];
 if(k==='meshRepeat' && r.backend==='dx12')return false;
 if(k.startsWith('density') && r.backend==='dx12')return false;
 return k in r.totals ? r.totals[k]!==null : r.detailed;
}
function value(n,f,k){
 const r=runs[n].frames[f-1];
 if(!r||!valid(n,k))return null;
 if(k.endsWith('Load')){const a=r.loads[k];return a&&a[1]?100*a[0]/a[1]:null}
 return r[k];
}
function table(id,headers,rows){
 $(id).innerHTML='<thead><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+
 rows.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody>';
}
function update(){
 $('lo').value=low;$('hi').value=high;
 pin=Math.max(low,Math.min(pin,high));$('pin').value=pin;
 $('heading').textContent='Range totals · frames '+low+'–'+high;
 const keys=['add','evict','meshReload','densityAdd','densityEvict','densityReload','densityFill','densityRepeat','publish','drawDelta','lodDelta','holes'];
 const rows=[],reuse=[];
 $('causes').replaceChildren();
 for(const n of active()){
  const run=runs[n], part=run.frames.slice(low-1,high);
  const sum=k=>part.length&&valid(n,k)?fmt(part.reduce((s,f)=>s+f[k],0)):'—';
  rows.push([dot(n),esc(run.backend),part.length,...keys.map(sum)]);
  const pair=a=>a.n?fmt(a.p50)+' / '+fmt(a.p95):'—';
  reuse.push([dot(n),pair(run.reloadGap.mesh),pair(run.reloadGap.density),pair(run.returningDistance),fmt(run.totals.coldWithFree)]);
  const el=document.createElement('details');
  el.innerHTML='<summary>'+dot(n)+' · '+(run.detailed?'Cause counts':'Cause tracing unavailable')+'</summary><p>'+
   labels(run.totals.reasons)+'</p><p>All events · '+labels(run.events)+'</p>';
  $('causes').append(el);
 }
 table('summary',['Run','Backend','Frames','Adds','Evicts','Reloads','D grants','D evicts','D reloads','D fills','D repeats','Published','Draw Δ','LOD Δ','Holes'],rows);
 table('reuse',['Run','Mesh gap','Density gap','Return distance','Free-slot retirements'],reuse);
 $('note').textContent='D denotes separate CUDA density pages. Expand the full-run cause counts below to inspect raw events.';
 inspect(pin);plot();
}
function inspect(f){
 $('focus').textContent='Frame '+f+' · virtual page activity';
 $('facts').innerHTML=active().map(n=>{
  const r=runs[n].frames[f-1];
  if(!r)return '<article>'+dot(n)+' · outside run</article>';
  const loads=Object.entries(r.loads).map(([k,a])=>esc(k)+' '+fmt(a[0])+' / '+fmt(a[1]));
  return '<article><b>'+dot(n)+'</b>'+fmt(r.requested)+' requested · '+fmt(r.holes)+' holes · '+fmt(r.drawCount)+' selected<p>'+
   labels(Object.fromEntries(Object.entries(r.lod).map(([l,v])=>['L'+l,v])))+'</p>'+
   fmt(r.add)+' adds · '+fmt(r.evict)+' evicts · '+fmt(r.meshReload)+' reloads<br>'+
   (valid(n,'densityAdd')?fmt(r.densityAdd)+' density grants · '+fmt(r.densityEvict)+' releases<br>':'')+
   '<small>'+loads.join('<br>')+'</small><p>'+labels(r.reasons)+'</p><small>'+
   (r.reloadKeys.length?'Reloads · '+esc(r.reloadKeys.join(' · '))+'<br>':'')+
   (r.drawChange?'Draw changes · '+esc(r.drawChange.slice(0,6).join(' ')):'')+'<br>'+esc(r.samples.join(' · '))+'</small></article>';
 }).join('');
}
function x(f){return 56+(canvas.clientWidth-75)*(f-low)/Math.max(1,high-low)}
function plot(){
 const width=canvas.clientWidth,height=canvas.clientHeight,scale=devicePixelRatio||1;
 canvas.width=width*scale;canvas.height=height*scale;ctx.scale(scale,scale);
 const metric=$('metric').value, series=active().filter(n=>valid(n,metric));
 let ceiling=1;
 for(const n of series)for(let f=low;f<=high;f++)ceiling=Math.max(ceiling,value(n,f,metric)||0);
 ceiling=Math.ceil(ceiling/4)*4;
 const y=v=>height-32-(height-52)*v/ceiling;
 ctx.font='12px Segoe UI';ctx.fillStyle='#9fb2c9';ctx.textAlign='right';
 for(let i=0;i<5;i++){
  const t=ceiling*i/4;ctx.fillText(fmt(t),47,y(t)+4);
  ctx.strokeStyle='#304154';ctx.beginPath();ctx.moveTo(56,y(t));ctx.lineTo(width-19,y(t));ctx.stroke();
 }
 ctx.textAlign='center';
 const ticks=Math.min(Math.max(1,Math.floor(width/110)),Math.max(1,high-low));
 for(let i=0;i<=ticks;i++){const f=Math.round(low+(high-low)*i/ticks);ctx.fillText(f,x(f),height-9)}
 if(!series.length)ctx.fillText('No measurements for this selection',width/2,height/2);
 for(const n of series){
  ctx.strokeStyle=ctx.fillStyle=color(n);ctx.lineWidth=1.6;ctx.beginPath();let line=false;
  for(let f=low;f<=high;f++){
   const v=value(n,f,metric);
   if(v==null){line=false;continue}
   if(line)ctx.lineTo(x(f),y(v));else ctx.moveTo(x(f),y(v));
   if(!line)ctx.fillRect(x(f)-1,y(v)-1,2,2);
   line=true;
  }
  ctx.stroke();
 }
 const at=hover??pin;
 ctx.fillStyle='#e6edf9a0';ctx.fillRect(x(at),12,1,height-42);
 if(drag!=null){ctx.fillStyle='#9bdff62b';ctx.fillRect(x(drag),12,x(at)-x(drag),height-42)}
}
function range(a,b){low=Math.max(1,Math.min(a,b,max));high=Math.min(max,Math.max(a,b,low));hover=null;update()}
function frame(e){return Math.max(low,Math.min(high,Math.round(low+(e.offsetX-56)*(high-low)/(canvas.clientWidth-75))))}
canvas.onpointerdown=e=>{drag=frame(e);canvas.setPointerCapture(e.pointerId)};
canvas.onpointerup=e=>{
 const end=frame(e),start=drag;drag=null;pin=end;
 if(start!=null&&Math.abs(start-end)>2)range(start,end);else update();
};
canvas.onpointermove=e=>{
 hover=frame(e);plot();const t=$('tip');t.hidden=false;
 t.innerHTML='<b>Frame '+hover+'</b>'+active().map(n=>'<br>'+dot(n)+' &nbsp; '+fmt(value(n,hover,$('metric').value))).join('');
 t.style.left=Math.max(0,Math.min(innerWidth-t.offsetWidth-8,e.clientX+16))+'px';
 t.style.top=Math.max(0,Math.min(innerHeight-t.offsetHeight-8,e.clientY+12))+'px';
};
canvas.onpointerleave=()=>{hover=null;$('tip').hidden=true;plot()};
$('lo').onchange=$('hi').onchange=()=>range(Math.round(+$('lo').value),Math.round(+$('hi').value));
$('pin').onchange=()=>{pin=Math.round(+$('pin').value);update()};
$('metric').onchange=plot;
$('reset').onclick=canvas.ondblclick=()=>{
 document.querySelectorAll('#legend input').forEach((el,i)=>{el.checked=true;enabled.add(names[i])});
 range(1,max);
};
$('tail').disabled=!names.some(n=>runs[n].last1000);
$('tail').onclick=()=>{
 const end=Math.max(...names.filter(n=>runs[n].last1000).map(n=>runs[n].frames.length));
 document.querySelectorAll('#legend input').forEach((el,i)=>{
  const n=names[i];el.checked=!!runs[n].last1000&&runs[n].frames.length===end;
  if(el.checked)enabled.add(n);else enabled.delete(n);
 });
 range(end-999,end);
};
for(const [k,v] of Object.entries(metrics))$('metric').add(new Option(v,k));
for(const n of names){
 const label=document.createElement('label');
 label.innerHTML='<input type="checkbox" checked>'+dot(n);
 label.firstChild.onchange=e=>{if(e.target.checked)enabled.add(n);else enabled.delete(n);update()};
 $('legend').append(label);
}
window.onresize=plot;
update();
</script></html>"""


if __name__ == '__main__':
    main()
