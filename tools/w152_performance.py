"""Build a standalone offline comparison from the Wave 15.2 replay summaries.

Run python -B tools/w152_performance.py from integration after w152_stats.py.
The optional positional argument selects another reports directory.
"""
import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

FILES = ["run.json", "actions.json", "engine.log", "profile.csv.frames.csv",
         "materials.csv", "grass.csv", "resources.csv", "input.csv", "dx12-errors.log"]


def read_rows(path, start, end):
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                frame = int(row["frame"])
                if start <= frame <= end:
                    yield frame, row


def trace(folder, start, end):
    """Supplement summary percentiles with raw per-frame series. Preserve gaps."""
    data = defaultdict(dict)
    spans = defaultdict(list)
    scopes = {"Grass_Render": "vegetation", "Lighting_Pass": "lighting",
              "Material_Residency": "materials", "Grass placement": "placement",
              "Deferred composition": "composition", "Probe Trace": "probe"}
    for frame, row in read_rows(folder/"profile.csv.frames.csv", start, end):
        lane, scope = row["lane"], row["scope"]
        if lane == "CPU" and scope == "Frame":
            key = "cpu"
        elif lane == "GPU Graphics (D3D12)":
            if row["depth"] == "0":
                spans[frame].append((float(row["start_ms"]), float(row["end_ms"])))
            key = scopes.get(scope)
        else:
            continue
        if key:
            data[key][frame] = data[key].get(frame, 0.) + float(row["duration_ms"])
    for frame, intervals in spans.items():
        data["gpu"][frame] = max(t[1] for t in intervals) - min(t[0] for t in intervals)
    for frame, row in read_rows(folder/"input.csv", start, end):
        if row.get("stroke") == "1" and row.get("left") == "1":
            data["inputMs"][frame] = (int(row["renderReturnUs"])-int(row["inputUs"]))/1000
    sizes = set()
    # Material trace starts at 1, profiler and grass traces at 0.
    for material_frame, row in read_rows(folder/"materials.csv", start+1, end+1):
        frame = material_frame-1
        if row.get("gpu_us"):
            data["materialUs"][frame] = float(row["gpu_us"])
        for key in ("pending", "generated", "active", "evicted", "refreshed"):
            if row.get(key):
                data[key][frame] = int(row[key])
        if row.get("width") and row.get("height"):
            sizes.add(row["width"] + " × " + row["height"])
    for frame, row in read_rows(folder/"grass.csv", start, end):
        if row.get("meshBytes"):
            data["meshMiB"][frame] = int(row["meshBytes"])/2**20
    series = {key: [round(values[i], 6) if i in values else None for i in range(start, end+1)]
              for key, values in data.items()}
    return series, sorted(sizes)


def load_case(folder, stats):
    start, end = stats["window"]
    series, sizes = trace(folder, start, end)
    result = dict(stats, name=folder.name, series=series,
                  files=[p for p in FILES if (folder/p).is_file()])
    if len(sizes) == 1:
        result["size"] = sizes[0]
    elif sizes:
        result["size"] = "Variable viewport"
    if "run.json" in result["files"]:
        receipt = json.loads((folder/"run.json").read_text(encoding="utf-8-sig"))
        cmd = receipt.get("command", [])
        if not sizes and "--headless-size" in cmd:
            i = cmd.index("--headless-size")+1
            result["size"] = " × ".join(cmd[i:i+2])
        result["sceneHash"] = receipt.get("scene")
        result["mapHash"] = receipt.get("map")
        if "actions.json" in result["files"]:
            actions = json.loads((folder/"actions.json").read_text(encoding="utf-8-sig"))
            moves = [r for r in actions if r.get("op") == "teleport"]
            if moves:
                route = [cmd[cmd.index(k)+1:cmd.index(k)+n+1] for k, n in
                         (("--headless-camera", 3), ("--headless-pitch", 1),
                          ("--headless-pivot", 1)) if k in cmd]
                result["route"] = hashlib.sha256(json.dumps([route, moves], sort_keys=True).encode()).hexdigest()
    if "engine.log" in result["files"]:
        log = (folder/"engine.log").read_text(encoding="utf-8-sig", errors="replace")
        adapter = re.search(r"\[DX12\] (.+?) vendor=", log)
        drag = {int(i): int(us)/1000 for i, us in re.findall(
            r"ParameterReplay\] frame=(\d+) input_to_render_return_us=(\d+)", log)}
        if drag:
            series["inputMs"] = [drag.get(i) for i in range(start, end+1)]
        if adapter:
            result["adapter"] = adapter.group(1)
        # Older reducers used zero to stand for an absent sample.
        for field, phrase in (("localMiB", "DXGI local"), ("nonlocalMiB", "nonlocal"),
                              ("workingMiB", "working set")):
            samples = re.findall(phrase+r" (\d+) MiB", log)
            result[field] = max(map(int, samples), default=None)
    elif result.get("localMiB") == 0:
        result["localMiB"] = None
    if "resources.csv" in result["files"]:
        allocations = {}
        with (folder/"resources.csv").open(encoding="utf-8-sig", newline="") as f:
            for row in csv.reader(f, delimiter="\t"):
                if len(row) > 9 and row[0] == "resource" and row[2] in ("Foliage_Albedo", "Foliage_Normal"):
                    allocations[row[2]] = int(row[9])
        if len(allocations) == 2:
            result["receiverMiB"] = sum(allocations.values()) / 2**20
    for key, op, dest in (("meshMiB", max, "meshPeak"), ("active", max, "activePeak"),
                          ("evicted", sum, "materialEvictions")):
        values = [v for v in series.get(key, []) if v is not None]
        if values:
            result[dest] = op(values)
    for key in ("backlog", "geometryDraws", "meshDraws"):
        for i, value in enumerate(result.get(key) or []):
            result[key+str(i)] = value
    return result


def build(reports):
    source = json.loads((reports/"statistics.json").read_text(encoding="utf-8-sig"))
    cases = []
    for name, stats in source.items():
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]*", name):
            raise ValueError(f"Invalid run directory name: {name!r}")
        cases.append(load_case(reports/name, stats))
    if not cases:
        raise ValueError("No replay summaries. Run w152_stats.py after profiling.")
    payload = json.dumps(cases, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return PAGE.replace("__DATA__", payload)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ISOLITH · Wave 15.2 performance</title>
<style>
:root{color-scheme:dark;--bg:#0c131b;--panel:#121e29;--line:#293b4b;--muted:#a3b7c9;--ink:#edf5fa;--a:#ffbe68;--b:#55e0c3}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1220px,94vw);margin:0 auto;padding:26px 0 60px}
h1,h2,p{margin:0}h1{font-size:clamp(26px,4vw,42px);letter-spacing:-.04em}h2{font-size:19px;letter-spacing:-.02em}
a{color:var(--b);text-underline-offset:3px}a:hover{color:#fff}
small,.muted,p{color:var(--muted);font-size:13px}.tag{font-size:11px;font-weight:740;letter-spacing:.12em;text-transform:uppercase}
.a{color:var(--a)}.b{color:var(--b)}.flex,nav{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
nav{border-bottom:1px solid var(--line);padding-bottom:15px;margin-bottom:24px}nav div{display:flex;gap:20px}
section,.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:20px;margin-top:16px;min-width:0}
section>p{margin-top:10px}section>.flex{margin-bottom:12px}
select,button,input{font:inherit;color:var(--ink);accent-color:var(--b)}
button,select{background:#0d1721;border:1px solid #395065;border-radius:7px;padding:8px 12px;cursor:pointer;max-width:100%}
button:hover,select:hover{border-color:var(--b)}button[aria-pressed=true]{background:var(--b);border-color:var(--b);color:#091d1b;font-weight:700}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--a);outline-offset:3px}
.grid{display:grid;gap:14px}.pair{grid-template-columns:1fr auto 1fr;align-items:end}.pair label{min-width:0}.pair select{width:100%;margin-top:5px}
#presets,.segments{display:flex;gap:6px;flex-wrap:wrap}#presets{margin-bottom:14px}#presets button,.segments button{font-size:13px;padding:6px 11px}
#cards{grid-template-columns:repeat(auto-fit,minmax(186px,1fr))}.card{padding:16px}.big{font-size:25px;font-weight:660;letter-spacing:-.035em}
.chart{width:100%;height:225px;display:block;overflow:visible;cursor:crosshair}
#scrub{width:100%}.key{display:inline-block;border-radius:3px;width:10px;height:10px;background:currentColor;margin-right:5px}
.roll{overflow-x:auto}table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-size:13px}
th,td{padding:9px 10px;border-bottom:1px solid var(--line)}th{color:var(--muted);font-weight:540}
td:first-child,th:first-child{text-align:left;padding-left:0}tr:last-child td{border:0}tbody tr:hover{background:#192a38}
td.plot{min-width:140px;width:34%}.bar{height:7px;background:#263947;border-radius:3px;overflow:hidden;margin:3px 0}
.bar i{display:block;height:100%;background:currentColor;border-radius:3px}
.case{font-family:ui-monospace,Consolas,monospace}.pick{padding:2px 7px;margin-left:4px}
#sources{grid-template-columns:1fr 1fr}#sources div{overflow-wrap:anywhere}#sources a{display:inline-block;margin:6px 12px 0 0}
.note{padding-left:12px;border-left:2px solid var(--line)}.note.warn{border-color:var(--a)}
footer{margin-top:20px} .tabletitle{font-size:15px;margin:20px 0 5px}
@media(max-width:680px){main{width:94vw;padding-top:16px}section{padding:13px}.pair,#sources{grid-template-columns:1fr}.pair button{justify-self:start}#cards{grid-template-columns:1fr 1fr;gap:8px;margin-top:10px}.card{padding:10px;margin:0}.big{font-size:20px}td.plot{min-width:72px}nav div{gap:10px}.chart{height:180px}}
</style></head><body><main>
<nav><strong class="tag b">ISOLITH &nbsp; / &nbsp; WAVE 15.2</strong><div><a href="index.html">← Review gallery</a><a href="statistics.json">Statistics JSON</a></div></nav>
<div class="flex"><h1>Performance comparison</h1><span id="device" class="muted"></span></div>
<p>Native DX12 · Timed replays without synchronous image export. Choose two runs to inspect their costs.</p>
<section>
<div id="presets"></div>
<div class="grid pair"><label><span class="tag a">A &nbsp; Reference</span><select id="left"></select></label>
<button id="swap">⇄ Swap</button><label><span class="tag b">B &nbsp; Comparison</span><select id="right"></select></label></div>
<p id="checks" class="note"></p>
</section>
<div class="flex" style="margin-top:22px"><div class="segments" id="percentiles"></div>
<small>Δ = B − A &nbsp; · &nbsp; — unavailable &nbsp; · &nbsp; Timings in milliseconds unless marked</small></div>
<div class="grid" id="cards"></div>
<section>
<div class="flex"><h2>Frame history</h2><select id="metric" aria-label="History metric"></select></div>
<div id="history"></div><input id="scrub" type="range" aria-label="Inspect frame"><div class="flex" id="readout"></div>
<p>Drag the slider or use the arrow keys to inspect an absolute frame number. Missing samples leave gaps.</p>
</section>
<section>
<div class="flex"><h2>Timing by scope</h2><div class="segments" id="groups"></div></div>
<div id="timings" class="roll"></div>
<p>Each pair of bars shares its own scale. GPU scopes overlap their children. Grass_Render includes placement and raster work. Full lighting shades visible leaves during deferred composition. Probe Trace measures the probe pass, while sky lighting also shares work with composition.</p>
</section>
<section>
<h2>Memory and residency</h2>
<div id="memory" class="roll"></div>
<p>Process memory uses the largest periodic sample across each run. Mesh memory includes scratch. Receiver targets use the aligned sizes in the resource trace. The figures overlap and cannot be added.</p>
<h2 class="tabletitle">Material pages</h2><div id="pages" class="roll"></div>
<p>Throughput divides generated pages by total CPU frame time in the window. Inspect pending pages in Frame history to see whether the backlog drains.</p>
<h2 class="tabletitle">Vegetation submissions</h2><div id="draws" class="roll"></div>
<p>Counts sum across the timing window. One patch may contain multiple blades. Submissions do not measure final pixel coverage.</p>
</section>
<section>
<div class="flex"><h2>All replays</h2><select id="overview" aria-label="Replay comparison metric"></select></div>
<div id="all" class="roll"></div>
<p>Choose A or B on any row to update the comparison. Input latency measures replay input through render return and excludes display scanout. Brush and handle samples represent different interactions.</p>
</section>
<section><h2>Trace files</h2><div class="grid" id="sources"></div></section>
<footer><p>CPU uses the Frame scope. GPU spans the first start through the last end of depth-zero D3D12 graphics scopes, including gaps. Work outside this interval on other queues is unmeasured. P50 is the median. P95 and P99 use nearest rank, so P99 equals the maximum in a 76-frame window. Timing distributions and counts come from statistics.json. History, adapter and allocation details come from the accompanying traces. Material frame 1 corresponds to profiler frame 0.</p></footer>
</main><script type="application/json" id="data">__DATA__</script>
<script>
'use strict';
const $ = id => document.getElementById(id);
const runs = JSON.parse($('data').textContent);
const valid = Number.isFinite;
const esc = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const pct = ['P50','P95','P99','Max'];
const groups = {
  Frame:{cpu:'CPU frame',gpu:'GPU graphics span',scene:'GPU scene',vegetation:'Grass_Render',lighting:'Lighting pass',materials:'Material residency',inputMs:'Input → render return'},
  Vegetation:{vegetation:'Grass_Render',density:'Surface density',hiz:'HiZ',placement:'Placement',visibility:'Visibility',geometry:'Geometry',compaction:'Compaction',grassRaster:'Blade raster',raster0:'Blade LOD 0',raster1:'Blade LOD 1',raster2:'Blade LOD 2',meshPass:'Distribution meshes',meshVisibility:'Mesh visibility',meshRaster:'Mesh raster',billboardRaster:'Billboard raster'},
  Lighting:{lighting:'Lighting pass',composition:'Deferred composition',probe:'Probe trace',foliageResolve:'Foliage resolve'},
  Materials:{materials:'Material residency',planning:'GPU planning',decode:'Decode',materialUs:'Material GPU (µs)'}
};
const memory={localMiB:'DXGI local',nonlocalMiB:'DXGI nonlocal',workingMiB:'Process working set',meshPeak:'Peak model pool',receiverMiB:'Leaf receiver targets'};
const pages={pagesPerSecond:'Generation (pages/s)',pages:'Generated',published:'Published',invalidated:'Invalidated',refreshed:'Refreshed',materialEvictions:'Evicted',activePeak:'Peak active',backlog0:'Pending at start',backlog1:'Peak pending',backlog2:'Pending at end',uncovered:'Uncovered pixels'};
const draws={geometryDraws0:'Blade patches · LOD 0',geometryDraws1:'Blade patches · LOD 1',geometryDraws2:'Blade patches · LOD 2',meshDraws0:'Mesh instances · LOD 0',meshDraws1:'Mesh instances · LOD 1',meshDraws2:'Mesh instances · LOD 2',billboards:'Billboard instances',s1:'Generated cubes',cubeEvictions:'Cube evictions',deferred:'Unfunded cubes',composed:'Composed pages',densityPages:'Density page changes',colorPages:'Color page changes',admissionChunks:'Chunks marked for admission review'};
const scopes=Object.assign({},...Object.values(groups));
const measures={...scopes,pending:'Pending pages',generated:'Generated pages',active:'Active pages',evicted:'Evicted pages',refreshed:'Refreshed pages',meshMiB:'Model pool (MiB)'};
let rank=0, group='All';
const pair=()=>[runs[+$('left').value],runs[+$('right').value]];
function fmt(v){
  if(!valid(v))return '—';
  return v.toLocaleString('en-US',{maximumFractionDigits:Math.abs(v)<.01?6:Math.abs(v)<100?3:2});
}
function delta(a,b,relative=false){
  if(!valid(a)||!valid(b)||(relative&&a===0))return '—';
  const d=relative?100*(b-a)/a:b-a;
  return (d>0?'+':'')+fmt(relative?+d.toFixed(2):d)+(relative?'%':'');
}
function get(r,k,i=rank){
  return k in scopes ? r[k]?.[i] : r[k];
}
function count(r,k){
  if(k==='inputMs')return r.strokeSamples;
  return r.samples?.[k]??r.series[k]?.filter(valid).length;
}
function option(id,list){
  $(id).innerHTML=Object.entries(list).map(([k,v])=>'<option value="'+k+'">'+esc(v)+'</option>').join('');
}
function buttons(id,items,selected,action){
  const root=$(id);
  root.replaceChildren();
  for(const key of items){
    const btn=document.createElement('button');
    btn.textContent=key;
    btn.setAttribute('aria-pressed',String(key===selected));
    btn.onclick=()=>action(key);
    root.append(btn);
  }
}
function bar(v,scale,cls){
  if(!valid(v))return '<div class="bar" style="visibility:hidden"></div>';
  return '<div class="bar '+cls+'"><i style="width:'+(scale?100*v/scale:0)+'%"></i></div>';
}
function table(id,keys,heading,times=false){
  const [a,b]=pair();
  let rows='';
  for(const [k,title] of Object.entries(keys)){
    const x=get(a,k), y=get(b,k);
    if(!valid(x)&&!valid(y))continue;
    const scale=Math.max(...[x,y].filter(valid));
    rows+='<tr><td>'+title+'</td><td class="a">'+fmt(x)+'</td><td class="b">'+fmt(y)+'</td>'+
      '<td class="plot">'+bar(x,scale,'a')+bar(y,scale,'b')+'</td><td>'+delta(x,y)+'</td><td>'+delta(x,y,true)+'</td>'+
      (times?'<td class="muted">'+fmt(count(a,k))+' / '+fmt(count(b,k))+'</td>':'')+'</tr>';
  }
  $(id).innerHTML=rows?'<table><thead><tr><th>'+heading+'</th><th class="a">A</th><th class="b">B</th><th>Relative scale</th><th>Δ</th><th>Δ %</th>'+(times?'<th>Samples A / B</th>':'')+'</tr></thead><tbody>'+rows+'</tbody></table>':'<p>No measurements for this pair.</p>';
}
function cards(){
  const [a,b]=pair();
  $('cards').innerHTML=['cpu','gpu','vegetation','lighting','localMiB','inputMs'].map(k=>{
    const x=get(a,k), y=get(b,k), timing=k!=='localMiB';
    if(!valid(x)&&!valid(y))return '';
    return '<div class="card"><small>'+(timing?scopes[k]+' · '+pct[rank]:memory[k]+' · Peak')+'</small>'+
      '<div class="big b">'+fmt(y)+' <small>'+(timing?'ms':'MiB')+'</small></div><span class="a">A '+fmt(x)+'</span> &nbsp; Δ '+delta(x,y)+'</div>';
  }).join('');
}
function overview(){
  const k=$('overview').value;
  const top=Math.max(0,...runs.map(r=>get(r,k)).filter(valid));
  let rows='';
  runs.forEach((r,i)=>{
    const cls=pair()[0]===r?'a':pair()[1]===r?'b':'';
    const pick=['A','B'].map((label,j)=>'<button class="pick '+(j?'b':'a')+'" data-slot="'+j+'" data-run="'+i+'" aria-label="Choose '+esc(r.name)+' as '+label+'">'+label+'</button>').join('');
    rows+='<tr><td class="case '+cls+'">'+esc(r.name)+'</td><td>'+pick+'</td><td>'+fmt(count(r,k))+'</td>'+
      pct.map((p,j)=>'<td class="'+(j===rank?'b':'')+'">'+fmt(get(r,k,j))+'</td>').join('')+
      '<td class="plot">'+bar(get(r,k),top,cls||'muted')+'</td></tr>';
  });
  $('all').innerHTML='<table><thead><tr><th>Replay</th><th>Select</th><th>Samples</th><th>P50</th><th>P95</th><th>P99</th><th>Max</th><th>'+pct[rank]+' · '+(k==='materialUs'?'µs':'ms')+'</th></tr></thead><tbody>'+rows+'</tbody></table>';
}
function compare(){
  const [a,b]=pair();
  const checks=[], warnings=[];
  for(const [key,title] of Object.entries({adapter:'Adapter',size:'Target',window:'Frames',route:'Scripted camera',sceneHash:'Scene hash',mapHash:'Asset map hash'})){
    if(!a[key]||!b[key]||a[key]==='Variable viewport'||b[key]==='Variable viewport')continue;
    if(String(a[key])===String(b[key])) checks.push(title);
    else warnings.push(title);
  }
  const text=[];
  if(!a.intervalZero||!b.intervalZero||!a.uncapped||!b.uncapped)text.push('Check sync or limiter status');
  if(checks.length)text.push('Equal · '+checks.join(', '));
  if(warnings.length)text.push('Different · '+warnings.join(', '));
  if(!a.route||!b.route)text.push('No paired teleport trace');
  if(a.size==='Variable viewport'||b.size==='Variable viewport')text.push('Viewport dimensions changed');
  if(a===b)text.push('Same replay selected twice');
  $('checks').textContent=text.join('   /   ');
  $('checks').className='note'+(warnings.length?' warn':'');
  $('sources').innerHTML=[a,b].map((r,i)=>{
    const links=r.files.map(f=>'<a href="'+encodeURIComponent(r.name)+'/'+f+'">'+f+'</a>').join('');
    return '<div><h3 class="'+(i?'b':'a')+'">'+(i?'B':'A')+' · '+esc(r.name)+'</h3><p class="case">'+esc(r.commit||'—')+' · '+esc(r.size||'—')+' · Frames '+r.window.join('–')+'</p><p>'+
      (r.intervalZero?'Sync interval 0':'Sync interval 0 unconfirmed')+' · '+(r.uncapped?'Uncapped':'Uncapped status unknown')+'</p>'+links+'</div>';
  }).join('');
}
function plotHistory(){
  const key=$('metric').value, rows=pair();
  const lo=Math.min(...rows.map(r=>r.window[0])), hi=Math.max(...rows.map(r=>r.window[1]));
  const values=rows.flatMap(r=>r.series[key]||[]).filter(valid);
  const slider=$('scrub');
  $('history').onpointermove=null;
  slider.hidden=!values.length;
  $('readout').textContent='';
  if(!values.length){$('history').innerHTML='<p>No trace samples for these runs.</p>';return}
  const peak=Math.max(...values);
  const width=Math.max(250,$('history').clientWidth), h=190;
  const x=f=>66+(width-80)*(f-lo)/Math.max(1,hi-lo);
  const y=v=>10+(h-18)*(1-v/(peak||1));
  let svg='<svg class="chart" role="img" aria-label="'+esc(measures[key])+'" viewBox="0 0 '+width+' 222" preserveAspectRatio="none">';
  for(let i=0;i<=(peak?4:0);i++){
    const v=peak*i/4;
    svg+='<path stroke="#314453" d="M66 '+y(v)+' H'+(width-14)+'"/><text fill="#a3b7c9" font-size="11" x="58" y="'+(y(v)+4)+'" text-anchor="end">'+fmt(v)+'</text>';
  }
  const ticks=Math.min(hi-lo,Math.max(1,Math.floor(width/100)));
  for(let i=0;i<=ticks;i++){
    const f=lo+Math.round((hi-lo)*i/(ticks||1));
    svg+='<text fill="#a3b7c9" font-size="11" x="'+x(f)+'" y="208" text-anchor="middle">'+f+'</text>';
  }
  rows.forEach((r,j)=>{
    const line=r.series[key]||[];
    let path='', dots='';
    line.forEach((v,i)=>{
      if(!valid(v))return;
      const px=x(r.window[0]+i).toFixed(2), py=y(v).toFixed(2);
      path+=(valid(line[i-1])?'L':'M')+px+' '+py;
      if(!valid(line[i-1])&&!valid(line[i+1])) dots+='<circle cx="'+px+'" cy="'+py+'" r="2"/>';
    });
    svg+='<g class="'+(j?'b':'a')+'" fill="currentColor">'+dots+'<path stroke="currentColor" stroke-width="2" stroke-linejoin="round" fill="none" d="'+path+'" '+(j?'':'stroke-dasharray="6 3"')+'/></g>';
  });
  $('history').innerHTML=svg+'<line id="cursor" stroke="#edf5fa" y1="6" y2="'+h+'"/></svg>';
  slider.min=lo;
  slider.max=hi;
  slider.value=Math.round((lo+hi)/2);
  function inspect(){
    const f=+slider.value;
    for(const attr of ['x1','x2'])$('cursor').setAttribute(attr,x(f));
    $('readout').innerHTML='<strong>Frame '+f+'</strong>'+rows.map((r,j)=>'<span class="'+(j?'b':'a')+'"><i class="key"></i>'+(j?'B':'A')+' · '+fmt(r.series[key]?.[f-r.window[0]])+'</span>').join('');
  }
  slider.oninput=inspect;
  $('history').onpointermove=e=>{
    const rect=$('history').getBoundingClientRect();
    slider.value=Math.round(lo+((e.clientX-rect.left)*width/rect.width-66)*(hi-lo)/(width-80));
    inspect();
  };
  inspect();
}
function render(){
  buttons('percentiles',pct,pct[rank],p=>{rank=pct.indexOf(p);render()});
  buttons('groups',['All',...Object.keys(groups)],group,g=>{group=g;render()});
  compare();
  cards();
  table('timings',groups[group]||scopes,pct[rank]+' · ms',true);
  table('memory',memory,'MiB');
  table('pages',pages,'Page counters');
  table('draws',draws,'Window totals');
  overview();
  const available=Object.entries(measures).filter(([k])=>pair().some(r=>r.series[k]?.some(valid)));
  const previous=$('metric').value;
  option('metric',Object.fromEntries(available.map(([k,title])=>[k,title+(k in scopes && k!=='materialUs'?' (ms)':'')])));
  if(available.some(([k])=>k===previous))$('metric').value=previous;
  else if(available.some(([k])=>k==='gpu'))$('metric').value='gpu';
  $('metric').hidden=!available.length;
  plotHistory();
}
function choose(a,b){
  $('left').value=a;
  $('right').value=b;
  render();
}
const names=runs.map(r=>r.name);
for(const id of ['left','right']){
  option(id,runs.map(r=>r.name+' · '+(r.size||'—')+' · '+(r.commit||'—')));
  $(id).onchange=render;
}
$('device').textContent=[...new Set(runs.map(r=>r.adapter).filter(Boolean)),runs.length+' replays'].join(' · ');
option('overview',Object.fromEntries(Object.entries(scopes).filter(([k])=>runs.some(r=>valid(get(r,k))))));
$('overview').value='gpu';
$('overview').onchange=overview;
$('metric').onchange=plotHistory;
$('swap').onclick=()=>choose($('right').value,$('left').value);
$('all').onclick=e=>{
  const {slot,run}=e.target.dataset;
  if(run!==undefined){
    $(slot==='0'?'left':'right').value=run;
    render();
    $('presets').scrollIntoView({block:'start'});
  }
};
const presets=[];
for(const name of names){
  if(!name.includes('-base'))continue;
  const other=name.replace('-base','');
  if(names.includes(other))presets.push([name,other]);
}
for(const [a,b] of [['compare-enhanced-full-1080','compare-auto-full-1080'],['compare-enhanced-full-1440','compare-auto-full-1440'],['compare-full-release-1080','compare-enhanced-full-1080'],['compare-base-full-1080','compare-full-release-1080'],['compare-full-1440','compare-enhanced-full-1440'],['return-billboards','return'],['paint-base','paint-timed'],['compare-lit-direct-1080','compare-lit-bounce-1080']]){
  if(names.includes(a)&&names.includes(b)&&!presets.some(p=>p[1]===b))presets.push([a,b]);
}
for(const [a,b] of presets){
  const btn=document.createElement('button');
  btn.title=a+' vs '+b;
  btn.textContent=b.replace('compare-','').replace('simple','Simplified').replace('full','Full').replaceAll('-',' · ');
  btn.onclick=()=>choose(names.indexOf(a),names.indexOf(b));
  $('presets').append(btn);
}
const initial=presets.find(p=>p[1]==='compare-full-release-1080')||presets[0];
choose(...(initial?initial.map(k=>names.indexOf(k)):[0,Math.min(1,runs.length-1)]));
window.addEventListener('resize',plotHistory);
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="?", type=Path, default=Path.cwd().parent/"reports")
    reports = parser.parse_args().reports
    output = reports/"performance.html"
    output.write_text(build(reports), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
