"""Compare forced material levels using matched visual and uncaptured runs.

Run python -B tools/w152_crossover.py [../reports] after all speed-A..F runs.
Uses the same linear color decoder and trace conventions as w152_granularity.
"""
import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from w152_granularity import LUT, dist, read_json, read_png, receipt, rows, tiles


TITLES = {"A": "Geology only", "B": "Detailed · 2048", "C": "Reduced · 1024",
          "D": "Procedural grain", "E": "Mean + coarse variation", "F": "Automatic"}
STEPS = {12-i: 24+78*i for i in range(13)}
SCOPES = {"Material decode": "decode", "Material_Residency": "residency",
          "Material GPU planning": "planning", "Lighting_Pass": "lighting",
          "Deferred composition": "composition"}
TOLERANCE = 1/255


def inputs(folder, variant, visual):
    run, log = receipt(folder, visual)
    events = read_json(folder/"actions.json")
    levels = [(e["forceLevel"], e["atFrame"]) for e in events if "forceLevel" in e]
    if levels != list(STEPS.items()):
        raise ValueError(f"Unexpected LOD schedule in {folder.name}: {levels}")
    if not visual and any(e.get("coverageProbe", 0) or e["op"] == "capture" for e in events):
        raise ValueError(f"Timing run {folder.name} requests diagnostics or synchronous capture")
    cmd = run["command"]
    camera = {}
    for flag, size in (("--headless-size", 2), ("--headless-camera", 3),
                       ("--headless-pitch", 1), ("--headless-pivot", 1)):
        i = cmd.index(flag)+1
        camera[flag] = cmd[i:i+size]
    camera["fov"] = run["settings"].get("ISOLITH_REVIEW_FOV")
    camera["route"] = [e for e in events if e["op"] == "teleport"]
    info = dict(folder=folder.name, commit=run["commit"][:8], scene=run.get("scene"),
                camera=camera, uncapped="syncInterval=0" in log and "frameLimiter=none" in log,
                settings={k: v for k, v in run["settings"].items() if k.startswith("ISOLITH_GEO")})
    if visual:
        labels = dict(re.findall(r"\[ModelCapture\] (\S+) frame (\d+)", log))
        files = {}
        for level in STEPS:
            for channel in (["lit"] if variant == "A" else ["lit", "albedo", "level"]):
                label = channel+str(level)
                if label not in labels:
                    raise ValueError(f"No {label} in {folder.name}")
                files[label] = f"frame-{labels[label]}.png"
                if not (folder/files[label]).is_file():
                    raise FileNotFoundError(folder/files[label])
        info["files"] = files
    return info


def trace(folder):
    times, spans = defaultdict(dict), defaultdict(list)
    for row in rows(folder/"profile.csv.frames.csv"):
        frame = int(row["frame"])
        if row["lane"] == "GPU Graphics (D3D12)":
            if row["depth"] == "0":
                spans[frame].append((float(row["start_ms"]), float(row["end_ms"])))
            key = SCOPES.get(row["scope"])
        elif row["lane"] == "CPU" and row["scope"] == "Frame":
            key = "cpu"
        else:
            continue
        if key:
            times[frame][key] = times[frame].get(key, 0.) + float(row["duration_ms"])
    for frame, intervals in spans.items():
        times[frame]["gpu"] = max(b for a, b in intervals)-min(a for a, b in intervals)
    # Material frame 1 corresponds to profiler frame 0.
    pages = {int(r["frame"])-1: r for r in rows(folder/"materials.csv")}
    return times, pages


def phase(times, pages, start):
    interval = range(start, start+78)
    if any(f not in pages or f not in times or not {"cpu", "gpu"} <= times[f].keys()
           for f in interval):
        raise ValueError(f"Incomplete timing window {start}–{start+77}. Check profiler history capacity.")
    # Include every generation burst. Compare per-pixel resolve in the later
    # half of the hold, excluding the initial wave of parent fallback.
    tail = range(start+39, start+78)
    scopes = {}
    for key in ("cpu", "gpu", *SCOPES.values()):
        subset = tail if key in ("lighting", "composition") else interval
        samples = [times[f][key] for f in subset if key in times[f]]
        if not samples:
            continue
        d = dist(samples)
        d["mad"] = round(statistics.median(abs(v-d["p50"]) for v in samples), 7)
        scopes[key] = d
    records = [pages[f] for f in interval]
    active = [r for r in records if int(r["generated"]) > 0]
    total = sum(int(r["generated"]) for r in active)
    generation = [float(r["gpu_us"]) for r in active]
    decode = dist([times[f]["decode"] for f in interval
                   if int(pages[f]["generated"]) > 0 and "decode" in times[f]])
    us = sum(generation)
    idle = [float(r["gpu_us"]) for r in records if int(r["generated"]) == 0]
    cpu = sum(times[f]["cpu"] for f in interval)
    last = records[-1]
    requests = int(last["exact_requests"])
    return dict(start=start, end=start+77, scopes=scopes, generated=total, decodeActive=decode,
                batches=len(active), generationUs=dist(generation), idleUs=dist(idle),
                activeUs=round(us, 6), usPerPage=round(us/total, 7) if total else None,
                gpuPagesPerSecond=round(total*1e6/us, 2) if us else None,
                pagesPerSecond=round(total*1000/cpu, 2) if cpu else None,
                published=sum(int(r["published"]) for r in records),
                pending=int(last["pending"]), peakPending=max(int(r["pending"]) for r in records),
                endHitRate=round(int(last["exact_hits"])/requests, 6) if requests else None)


def matched_visual(root, info, level):
    """The provenance capture has R coverage, G resolved level/12, B validity."""
    valid, exact = None, None
    diagnostic = {"A": {}}
    for key in "BCDEF":
        mask = LUT[read_png(root, info[key], "level"+str(level))]
        hit = mask[..., 2] > .25
        precise = (mask[..., 2] > .75) & (np.abs(mask[..., 1]*12-level) < .15)
        valid = hit if valid is None else valid & hit
        exact = precise if exact is None else exact & precise
        diagnostic[key] = dict(validPixels=int(hit.sum()), exactPixels=int(precise.sum()),
                               resolved=round(float(mask[..., 1][hit].mean()*12), 5) if hit.any() else None,
                               exactShare=round(float(precise.sum()/hit.sum()), 6) if hit.any() else None)
    if not valid.any():
        raise ValueError(f"No valid common receiver at level {level}")
    common = dict(validPixels=int(valid.sum()), exactPixels=int(exact.sum()),
                  exactShare=round(float(exact.sum()/valid.sum()), 6))
    if not exact.any():
        return diagnostic, common
    complete = tiles(exact) == 1
    common["blocks"] = int(complete.sum())
    # Keep just the precise samples for pairwise errors. Variance additionally
    # requires an entire block, so sky and fallback edges do not inflate it.
    pixels = {}
    for key in "BCDEF":
        rgb = LUT[read_png(root, info[key], "albedo"+str(level))]
        pixels[key] = rgb[exact]
        means = tiles(rgb)
        variance = np.maximum(0., tiles(np.square(rgb, dtype=np.float64))-means**2)
        diagnostic[key].update(
            color=pixels[key].mean(axis=0, dtype=np.float64).round(8).tolist(),
            variance=round(float(variance[complete].mean()), 9) if complete.any() else None)
    for key in pixels:
        for base in "BE":
            diff = np.abs(pixels[key]-pixels[base])
            diagnostic[key]["mae"+base] = round(float(diff.mean(dtype=np.float64)), 8)
    return diagnostic, common


def decision(rows, common, tolerance=TOLERANCE):
    """Characterize D against both sampled alternatives without assuming a win."""
    d = rows["D"]
    detail = {}
    for baseline in "BC":
        base = rows[baseline]["scopes"].get("composition")
        proc = d["scopes"].get("composition")
        if not base or not proc or min(base["n"], proc["n"]) < 39:
            continue
        # MAD is a descriptive spread, not a standard error across repeats.
        noise = 1.4826*math.hypot(base["mad"], proc["mad"])
        saving = base["p50"]-proc["p50"]
        detail[baseline] = dict(saving=round(saving, 6), spread=round(noise, 6),
                                win=saving > noise)
    error = d.get("maeB")
    near_mean = (error is not None and max(rows[k]["maeE"] for k in "BCD") <= TOLERANCE)
    qualifies = (error is not None and error <= tolerance and common["exactShare"] >= .95
                 and len(detail) == 2 and all(v["win"] for v in detail.values()))
    return dict(vs=detail, nearMean=near_mean, qualifies=qualifies)


def evaluate(root):
    visual, timed, results, common, decisions = {}, {}, {}, {}, {}
    for key in TITLES:
        visual[key] = inputs(root/f"speed-{key}-visual", key, True)
        folder = root/f"speed-{key}-timed"
        timed[key] = inputs(folder, key, False)
        for data in (visual[key], timed[key]):
            if data["camera"] != visual["A"]["camera"]:
                raise ValueError(f"Unmatched camera or size in {data['folder']}")
        times, pages = trace(folder)
        results[key] = {level: phase(times, pages, start) for level, start in STEPS.items()}
    for level in range(13):
        values, common[level] = matched_visual(root, visual, level)
        rows_at_level = {}
        for key in TITLES:
            rows_at_level[key] = results[key][level]
            rows_at_level[key].update(values[key])
        decisions[level] = decision(rows_at_level, common[level])
        print("LOD", level, "joint exact", common[level]["exactShare"],
              "D vs B MAE", rows_at_level["D"].get("maeB"), decisions[level], flush=True)
    crossover = next((i for i in range(12) if decisions[i]["qualifies"] and decisions[i+1]["qualifies"]), None)
    print("First two-level crossover", crossover, flush=True)
    return dict(titles=TITLES, visual=visual, timed=timed, results=results, common=common,
                decisions=decisions, tolerance=TOLERANCE, crossover=crossover)


PAGE = r"""<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ISOLITH · Material LOD crossover</title>
<style>
:root{color-scheme:dark;--base:#0a131c;--panel:#121f2c;--line:#2b4052;--ink:#edf6fa;--dim:#a5bdcf;--teal:#51e3c1;--amber:#ffc374}
*{box-sizing:border-box}body{margin:0;background:var(--base);color:var(--ink);font:14px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1360px,95vw);margin:auto;padding:22px 0 60px}h1,h2,h3,p{margin:0}h1{font-size:clamp(25px,3.2vw,42px);letter-spacing:-.04em}
h2{font-size:19px;letter-spacing:-.02em}h3{font-size:16px}a,.teal{color:var(--teal)}a:hover{color:white}small,p{font-size:13px;color:var(--dim)}
strong.amber,.amber{color:var(--amber)}nav,.row,.group{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between}
.group{gap:7px;justify-content:flex-start}nav{margin-bottom:20px;border-bottom:1px solid var(--line);padding-bottom:14px}nav a{margin-left:12px}
.kicker{text-transform:uppercase;letter-spacing:.13em;font-size:11px;font-weight:700}
section,.chart{padding:17px 20px;background:var(--panel);border:1px solid var(--line);border-radius:12px;margin-top:15px;min-width:0}
section>.row,section>p{margin:8px 0}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
button,input,select{font:inherit;cursor:pointer;color:var(--ink);accent-color:var(--teal);max-width:100%}
button,select{border-radius:6px;border:1px solid #395169;padding:6px 10px;background:#0c1823}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--amber);outline-offset:3px}
button:hover,select:hover{border-color:var(--teal)}button[aria-pressed=true]{background:#1c3942;border-color:var(--teal)}
#decision{border-left:3px solid var(--amber)}#verdict{font-size:21px;letter-spacing:-.02em}
#levels button{padding:6px 9px;min-width:36px}.choices{display:flex;flex-wrap:wrap;gap:12px}
#legend{margin-top:14px}#legend label{white-space:nowrap;cursor:pointer}
.chart select{width:100%}.chart svg{display:block;width:100%;cursor:crosshair}.value{display:inline-block;margin-right:13px;white-space:nowrap;font-size:12px}
.scroll{overflow-x:auto}table{width:100%;white-space:nowrap;border-collapse:collapse;font-size:13px;text-align:right}
th,td{border-bottom:1px solid var(--line);padding:9px 8px}th{color:var(--dim);font-weight:540}
th:first-child,td:first-child{text-align:left;padding-left:0}td a{margin-right:10px}tbody tr:hover,tr.active{background:#1d3141}tr:last-child td{border-bottom:0}
#stage{position:relative;aspect-ratio:16/9;overflow:hidden;border-radius:6px;cursor:ew-resize;touch-action:pan-y;background:#08131d;--split:50%;--zoom:1;--point:50% 50%}
#stage img{position:absolute;width:100%;height:100%;inset:0;pointer-events:none;user-select:none;transform-origin:var(--point);transform:scale(var(--zoom))}
#stage.zoom img{image-rendering:pixelated}#clip{position:absolute;inset:0;clip-path:inset(0 0 0 var(--split))}
#divider{position:absolute;background:white;top:0;bottom:0;left:var(--split);width:1px;box-shadow:0 0 3px black}
#divider:before{content:"↔";position:absolute;top:50%;left:-17px;border-radius:50%;background:#09121de0;border:1px solid #fff8;display:grid;place-items:center;width:32px;height:32px}
.caption{position:absolute;top:9px;font-weight:640;border-radius:5px;padding:5px 9px;background:#08141edf;max-width:42%}
#descA{left:9px}#descB{right:9px;text-align:right}input[type=range]{width:100%}
#tolerance{width:92px;padding:6px 8px;background:#08141d;border-radius:6px;border:1px solid var(--line)}
#ladder td button{padding:2px 9px}.flag{color:var(--amber)}
@media(max-width:800px){.grid{grid-template-columns:1fr;gap:0}section,.chart{padding:12px}.caption{font-size:11px}.chart{margin-top:10px}.row{gap:6px}nav a{margin-left:0}}
</style></head><body><main>
<nav><strong class="teal kicker">ISOLITH &nbsp; / &nbsp; WAVE 15.2</strong><div class="group"><a href="index.html">← Review gallery</a><a href="granularity.html">Granularity</a><a href="projection.html">Tile signal</a><a href="throughput.html">Large batches</a><a href="performance.html">Performance</a><a href="crossover.json">Measurements JSON</a></div></nav>
<h1>Material LOD crossover</h1>
<p>Six vegetation paths compared at thirteen forced material levels. LOD 0 is the finest. The camera stays fixed as material detail changes. The linked large-batch study expands the terrain area to measure throughput when a fixed pose needs very few coarse pages.</p>
<section id="decision">
<div class="row"><h2 id="verdict"></h2><label>Maximum linear RGB MAE <input type="number" id="tolerance" min="0" max="1" step="any"><button id="reset">1 / 255</button></label></div>
<p id="finding"></p><p id="caution" class="amber"></p>
<p>A candidate needs two adjacent levels where D beats both B and C in median deferred composition beyond the observed spread. It also needs at least 95% joint exact support and an albedo error within the selected limit. The initial 1/255 limit is an exploratory tolerance. It does not measure human perception.</p>
</section>
<section>
<div class="row"><h2 id="heading">Cost by requested level</h2><div class="group" id="levels"></div></div>
<div id="legend" class="choices"></div>
<p>Choose a curve metric and click a level in any plot. Values below each chart follow the selected level. Hide a series to inspect smaller differences.</p>
</section>
<div class="grid" id="plots"></div>
<section><h2 id="detailTitle"></h2><div class="scroll" id="detail"></div>
<p>¹ Decode is the median GPU scope on frames with generated pages. Only these batches contribute to µs/page and GPU pages/s. Tiny batches include fixed dispatch overhead. Wall throughput divides all generated pages by the entire 78-frame CPU interval. Composition and lighting use the latter 39 frames of each hold.</p>
<div class="scroll" id="support"></div>
<p>Exact support uses the provenance capture from each variant. The error and color measurements use the intersection of exact terrain pixels across B–F. Mean absolute error compares linear albedo against B. Variance is the mean RGB population variance within complete 8 × 8 blocks. A has no albedo or provenance capture.</p>
</section>
<section id="visual">
<div class="row"><h2 id="visualTitle">Matched captures</h2><div class="group"><button id="prev">← Finer</button><button id="next">Coarser →</button></div></div>
<div class="row"><div class="group"><select id="left" aria-label="Left image"></select><button id="swap">⇄</button><select id="right" aria-label="Right image"></select></div>
<div class="group"><select id="channel" aria-label="Capture channel"><option value="lit">Lit</option><option value="albedo">Albedo</option><option value="level">Provenance</option></select><button id="zoom">Magnify 4×</button></div></div>
<div id="stage"><img id="imageA" alt="Left capture"><div id="clip"><img id="imageB" alt="Right capture"></div><div id="divider"></div><span id="descA" class="caption amber"></span><span id="descB" class="caption teal"></span></div>
<input type="range" min="0" max="1000" value="500" id="split" aria-label="Reveal image">
<div class="row"><a id="linkA" target="_blank" rel="noopener" class="amber"></a><a id="linkB" target="_blank" rel="noopener"></a></div>
<p>Drag the divider or use the slider. Double-click to magnify a detail. For provenance, red measures vegetation cover, green encodes the resolved level divided by 12 and blue marks exact or parent support. A is available in the lit view only.</p>
</section>
<section>
<h2>Procedural savings at every level</h2><div id="ladder" class="scroll"></div>
<p>Savings are the median cost of the comparison path minus D in milliseconds. Spread combines each pair of median absolute deviations in quadrature and scales by 1.4826. This describes within-run variability. It does not estimate uncertainty across independent replays. “Near E” means B, C and D are all within 1/255 linear MAE of the coarse variation path on common exact pixels.</p>
</section>
<section>
<h2>Trace evidence</h2><div class="scroll" id="evidence"></div>
<p>Visual and profiling passes are separate. Each requested level lasts 78 frames, starting at frame 24 with LOD 12. Material records start at 1 and profiler frames start at 0. Generation timings come from gpu_us. Material decode is the containing GPU scope. Projection and procedural variation run during shading, so their recurring cost appears in deferred composition. Nested GPU scopes overlap.</p>
<p>Page counts include generated ancestors and work remaining from prior requests. Last-frame hit rates use exact feedback keys. A forced request may still resolve to a parent. The diagnostic frame follows the albedo capture and approximates its residency. Albedo and provenance use a 2.2 decoding exponent. No illuminated screenshot enters the error calculation.</p>
</section>
</main><script type="application/json" id="data">__DATA__</script><script>
'use strict';
const $=id=>document.getElementById(id);
const data=JSON.parse($('data').textContent), keys=Object.keys(data.titles), levels=Array.from({length:13},(_,i)=>i);
const colors={A:'#b9cbdb',B:'#ffbf6a',C:'#80b9ff',D:'#55e1c2',E:'#fa8aa8',F:'#c8a1ff'};
const labels={usPerPage:'Active generation cost · µs/page',gpuPagesPerSecond:'Active GPU throughput · pages/s',pagesPerSecond:'Wall throughput · pages/s',composition:'Deferred composition · median ms',maeB:'Albedo error vs B · linear MAE',gpu:'Graphics frame · median ms',lighting:'Lighting pass · median ms',residency:'Material residency · median ms',decode:'Material decode · median ms',decodeActive:'Active material decode · median ms',generationUs:'Active generation batch · median µs',generated:'Generated pages',pending:'Pending at end',variance:'Local color variance',exactShare:'Exact receiver fraction',maeE:'Albedo error vs E · linear MAE'};
const metrics=['usPerPage','gpuPagesPerSecond','composition','maeB'];
const shown=new Set(keys);
let level=3,zoomed=false;
const good=Number.isFinite;
const fmt=(v,n=3)=>good(v)?v.toLocaleString('en-US',{minimumFractionDigits:n,maximumFractionDigits:n}):'—';
const pct=v=>good(v)?fmt(v*100,2)+'%':'—';
const name=k=>k+' · '+data.titles[k];
const label=k=>'<strong style="color:'+colors[k]+'">'+name(k)+'</strong>';
const at=(key,i=level)=>data.results[key][i];
function val(k,metric,i=level){
  const r=at(k,i);
  if(metric==='generationUs')return r.generationUs?.p50;
  if(metric==='decodeActive')return r.decodeActive?.p50;
  return r.scopes[metric]?.p50??r[metric];
}
function table(id,head,rows){
  $(id).innerHTML='<table><thead><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr></thead><tbody>'+
    rows.map(cells=>'<tr>'+cells.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
function chart(index){
  const metric=metrics[index], active=keys.filter(k=>shown.has(k));
  const values=active.flatMap(k=>levels.map(i=>val(k,metric,i))).filter(good);
  const target=$('plot'+index);
  if(!values.length){target.innerHTML='<p>No samples for the visible series.</p>';return}
  const max=Math.max(...values),min=Math.min(...values),log=min>0&&max/min>80;
  const x=i=>70+42*i,low=log?Math.floor(Math.log10(min)):0,high=log?Math.ceil(Math.log10(max)):(max||1);
  const y=v=>202-180*((log?Math.log10(v):v)-low)/(high-low);
  let svg='<svg role="img" aria-label="'+labels[metric]+'" viewBox="0 0 600 244">';
  const ticks=log?high-low:4;
  for(let t=0;t<=ticks;t++){
    const row=low+(high-low)*t/ticks;
    const v=log?10**row:row;
    const number=v===0?'0':v>=1e5||v<.001?v.toExponential(1):String(+v.toPrecision(3));
    svg+='<path stroke="#314759" d="M70 '+y(v)+' H574"/><text text-anchor="end" fill="#b1c7d5" font-size="11" x="61" y="'+(y(v)+4)+'">'+number+'</text>';
  }
  svg+='<rect fill="#55e1c21a" x="'+(x(level)-17)+'" y="12" width="34" height="195"/>';
  svg+='<text x="10" y="232" fill="#a4bbcf" font-size="11">LOD</text>';
  for(const i of levels)svg+='<text text-anchor="middle" fill="'+(i===level?'#51e3c1':'#a4bbcf')+'" font-size="12" x="'+x(i)+'" y="232">'+i+'</text>';
  for(const k of active){
    let path='',points='',contiguous=false;
    for(const i of levels){
      const v=val(k,metric,i);
      if(!good(v)){contiguous=false;continue}
      const p=x(i)+' '+y(v);
      path+=(contiguous?' L':'M')+p;
      contiguous=true;
      points+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="'+(level===i?4:2.5)+'"><title>'+k+' · LOD '+i+' · '+v+'</title></circle>';
    }
    svg+='<g fill="'+colors[k]+'"><path d="'+path+'" stroke="'+colors[k]+'" fill="none" stroke-width="2" '+(k==='F'?'stroke-dasharray="5 3"':'')+'/>'+points+'</g>';
  }
  if(log)svg+='<text fill="#ffc374" font-size="11" x="70" y="12">Log scale</text>';
  target.innerHTML=svg+'</svg>'+active.map(k=>{
    const v=val(k,metric);
    return '<span class="value" style="color:'+colors[k]+'">'+k+' '+fmt(v,v>=1000?0:v<.01?6:v<1?5:3)+'</span>';
  }).join('');
  target.querySelector('svg').onclick=e=>{
    const r=e.currentTarget.getBoundingClientRect();
    selectLevel(Math.round(((e.clientX-r.left)/r.width*600-70)/42));
  };
}
function setupCharts(){
  for(const k of keys){
    const element=document.createElement('label');
    element.innerHTML='<input type="checkbox" checked> '+name(k);
    element.style.color=colors[k];
    element.onchange=e=>{
      if(e.target.checked)shown.add(k);else shown.delete(k);
      metrics.forEach((m,i)=>chart(i));
    };
    $('legend').append(element);
  }
  metrics.forEach((metric,i)=>{
    const box=document.createElement('div');
    box.className='chart';
    box.innerHTML='<select aria-label="Plot '+(i+1)+'">'+Object.keys(labels).map(k=>'<option value="'+k+'">'+labels[k]+'</option>').join('')+'</select><div id="plot'+i+'"></div>';
    const dropdown=box.querySelector('select');
    dropdown.value=metric;
    dropdown.onchange=()=>{metrics[i]=dropdown.value;chart(i)};
    $('plots').append(box);
  });
}
function details(){
  const c=data.common[level];
  $('heading').textContent='Requested level '+level;
  $('detailTitle').textContent='LOD '+level+' · '+fmt(c.exactPixels,0)+' jointly exact pixels ('+pct(c.exactShare)+')';
  table('detail',['Path','Pages','Batches','GPU µs/page','GPU pages/s','Wall pages/s','Decode ms¹','Compose ms','Lighting ms','GPU ms','End pending'],
    keys.map(k=>{
      const r=at(k);
      return [label(k),fmt(r.generated,0),fmt(r.batches,0),fmt(r.usPerPage,5),fmt(r.gpuPagesPerSecond,0),fmt(r.pagesPerSecond,0),
        fmt(val(k,'decodeActive')),fmt(val(k,'composition')),fmt(val(k,'lighting')),fmt(val(k,'gpu')),fmt(r.pending,0)];
    }));
  table('support',['Path','End exact hits','Exact pixels','Mean resolved LOD','Mean linear RGB','Variance × 10⁴','MAE vs B','MAE vs E'],
    keys.map(k=>{
      const r=at(k);
      return [label(k),pct(r.endHitRate),pct(r.exactShare),fmt(r.resolved),r.color?.map(v=>fmt(v,4)).join(' · ')??'—',
        fmt(r.variance*1e4,4),fmt(r.maeB,6),fmt(r.maeE,6)];
    }));
}
function analyze(){
  const tolerance=Math.max(0,Math.min(1,Number($('tolerance').value)));
  const qualifies=[],unclear=[],near=[],sparse=[];
  const byBase={B:[],C:[]};
  const rows=levels.map(i=>{
    const d=data.decisions[i], common=data.common[i], b=d.vs.B, c=d.vs.C;
    const err=at('D',i).maeB;
    const quality=common.exactShare>=.95&&good(err)&&err<=tolerance;
    if(quality&&b?.win)byBase.B.push(i);
    if(quality&&c?.win)byBase.C.push(i);
    const win=quality&&b?.win&&c?.win;
    if(win)qualifies.push(i);
    const noise=[b,c].some(v=>v&&Math.abs(v.saving)<=v.spread);
    if(noise)unclear.push(i);
    if(d.nearMean)near.push(i);
    if(keys.some(k=>at(k,i).batches<3))sparse.push(i);
    const status=common.exactShare<.95?'Partial residency':!b||!c?'Missing scope':!quality?'Error above limit':win?'Candidate':noise?'Within spread':'No joint win';
    return ['<button data-level="'+i+'" aria-pressed="'+(i===level)+'">'+i+'</button>',
      fmt(b?.saving,4),fmt(b?.spread,4),fmt(c?.saving,4),fmt(c?.spread,4),fmt(err,6),
      pct(common.exactShare),d.nearMean?'<span class="flag">Near E</span>':'—',
      '<span class="'+(win?'teal':'')+'">'+status+'</span>'];
  });
  table('ladder',['LOD','B − D ms','Spread B/D','C − D ms','Spread C/D','MAE vs B','Exact support','Convergence','Decision'],rows);
  const first=arr=>arr.find(i=>arr.includes(i+1));
  const candidate=first(qualifies);
  $('verdict').textContent=good(candidate)?'First qualifying pair · LOD '+candidate+' and '+(candidate+1):'No two-level crossover at this tolerance';
  const text=[];
  for(const key of ['B','C']){
    const n=first(byBase[key]);
    text.push('D vs '+key+' · '+(good(n)?'first pair at '+n+'–'+(n+1):'no adjacent wins'));
  }
  text.push('All qualifying levels · '+(qualifies.join(', ')||'none'));
  $('finding').textContent=text.join('   /   ');
  const cautions=[];
  if(near.length)cautions.push('B, C and D approach the coarse mean path at LOD '+near.join(', ')+'. Similar appearance here cannot establish retained fine detail.');
  if(unclear.length)cautions.push('At least one cost difference falls within observed spread at LOD '+unclear.join(', ')+'.');
  if(sparse.length)cautions.push('Fewer than three active batches on one or more paths at LOD '+sparse.join(', ')+'.');
  if(keys.some(k=>!data.timed[k].uncapped))cautions.push('Check sync or frame limiter settings in the run logs.');
  $('caution').textContent=cautions.join(' ');
}
function files(){
  function raw(r,f){return '<a href="'+r.folder+'/'+f+'" target="_blank" rel="noopener">'+f+'</a>'}
  table('evidence',['Path','Visual / timed build','Visual evidence','Uncaptured benchmark'],
    keys.map(k=>{
      const v=data.visual[k],t=data.timed[k];
      return [label(k),v.commit+' / '+t.commit,['run.json','actions.json','engine.log'].map(f=>raw(v,f)).join(''),
        ['run.json','actions.json','profile.csv.frames.csv','materials.csv','engine.log'].map(f=>raw(t,f)).join('')];
    }));
}
function viewer(){
  const a=$('left').value,b=$('right').value;
  const litOnly=a==='A'||b==='A';
  $('channel').disabled=litOnly;
  if(litOnly)$('channel').value='lit';
  const id=$('channel').value+level;
  $('visualTitle').textContent='Matched captures · LOD '+level;
  $('prev').disabled=level===0;
  $('next').disabled=level===12;
  for(const [slot,k] of [['A',a],['B',b]]){
    const r=data.visual[k], url=r.folder+'/'+r.files[id];
    $('image'+slot).src=url;
    $('image'+slot).alt=name(k)+' · '+id;
    $('desc'+slot).textContent=name(k);
    $('link'+slot).href=url;
    $('link'+slot).textContent=k+' / '+id+' · '+r.files[id];
  }
}
function selectLevel(value){
  level=Math.max(0,Math.min(12,value));
  const buttons=$('levels').querySelectorAll('button');
  buttons.forEach((button,i)=>button.setAttribute('aria-pressed',String(i===level)));
  metrics.forEach((m,i)=>chart(i));
  viewer();details();analyze();
}
function split(){
  $('stage').style.setProperty('--split',+$('split').value/10+'%');
}
function point(e){
  const r=$('stage').getBoundingClientRect();
  return [(e.clientX-r.left)/r.width*100,(e.clientY-r.top)/r.height*100];
}
function zoom(active,position){
  zoomed=active;
  $('stage').style.setProperty('--zoom',active?4:1);
  $('stage').style.setProperty('--point',position.map(p=>p+'%').join(' '));
  $('stage').classList.toggle('zoom',active);
  $('zoom').textContent=active?'Fit':'Magnify 4×';
}
for(const i of levels){
  const button=document.createElement('button');
  button.textContent=i;
  button.onclick=()=>selectLevel(i);
  $('levels').append(button);
}
for(const id of ['left','right']){
  $(id).innerHTML=keys.map(k=>'<option value="'+k+'">'+name(k)+'</option>').join('');
  $(id).onchange=viewer;
}
$('left').value='B';$('right').value='D';
$('swap').onclick=()=>{const a=$('left').value;$('left').value=$('right').value;$('right').value=a;viewer()};
$('channel').onchange=viewer;
$('prev').onclick=()=>selectLevel(level-1);
$('next').onclick=()=>selectLevel(level+1);
$('split').oninput=split;
$('stage').onpointerdown=e=>{$('stage').setPointerCapture(e.pointerId);$('split').value=point(e)[0]*10;split()};
$('stage').onpointermove=e=>{if(e.buttons&1){$('split').value=point(e)[0]*10;split()}};
$('stage').ondblclick=e=>zoom(!zoomed,point(e));
$('zoom').onclick=()=>zoom(!zoomed,[50,50]);
$('ladder').onclick=e=>{if(e.target.dataset.level!==undefined)selectLevel(+e.target.dataset.level)};
$('tolerance').value=data.tolerance;
$('tolerance').oninput=analyze;
$('reset').onclick=()=>{$('tolerance').value=data.tolerance;analyze()};
setupCharts();files();selectLevel(data.crossover??3);
</script></body></html>"""


def build(root):
    data = evaluate(root)
    payload = json.dumps(data, allow_nan=False).replace("<", r"\u003c")
    (root/"crossover.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    (root/"crossover.html").write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")
    print(root/"crossover.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="?", default=Path.cwd().parent/"reports")
    build(parser.parse_args().reports)
