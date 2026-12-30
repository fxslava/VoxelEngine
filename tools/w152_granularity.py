"""Measure Wave 15.2 distant vegetation variants and build the offline gallery.

From integration run python -B tools/w152_granularity.py [../reports] [--strict].
Reads original PNGs and separate uncaptured traces. Requires NumPy and Pillow.
"""
import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

VIEWS = tuple(angle+scale for scale in ("", "Far", "Horizon")
              for angle in ("over", "oblique", "grazing"))
TITLES = {
    "A": "Calibrated overlay",
    "B": "1024 cluster",
    "C": "Cluster + world-space grain",
    "D": "Grain + softened canopy and rock normals",
    "E": "Complete · 1024",
    "F": "Complete · 2048",
    "reference": "Extended geometry",
}
PAIRS = [
    ("motion0", "motion4", "Return to start"),
    ("motion1", "motion3", "Return to midpoint"),
    ("hold0", "hold4", "Settled return"),
    ("motion0", "hold0", "First hold"),
    ("motion4", "hold4", "Final hold"),
]
MOTION = ["motion0", "hold0", "motion1", "motion2", "motion3", "motion4", "hold4"]
WINDOW = (35, 310)
LUT = ((np.arange(256, dtype=np.float64)/255.)**2.2).astype(np.float32)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def receipt(folder, visual):
    run = read_json(folder/"run.json")
    log = (folder/"engine.log").read_text(encoding="utf-8-sig", errors="replace")
    if run.get("exit") != 0 or "Frame limit reached" not in log or re.search(
            r"\[error\]|\[critical\]|ok=false", log):
        raise ValueError(f"{folder.name} did not finish cleanly")
    if ("--capture-dir" in run["command"]) != visual:
        raise ValueError(f"Unexpected capture mode in {folder.name}")
    return run, log


def poses(folder):
    """Match capture labels to scripted poses, irrespective of PNG write delay."""
    result, camera = {}, None
    for event in sorted(read_json(folder/"actions.json"), key=lambda e: e["atFrame"]):
        if event["op"] == "teleport":
            camera = [*event["eye"], event["pitch"], event.get("yaw")]
        elif event["op"] == "capture":
            result[event["label"]] = camera
    return result


def visual_case(folder, variant):
    run, log = receipt(folder, True)
    files = {}
    for label, frame in re.findall(r"\[ModelCapture\] (\S+) frame (\d+)", log):
        filename = f"frame-{frame}.png"
        if (folder/filename).is_file():
            files[label] = filename
    cameras = poses(folder)
    required = [channel+v for v in VIEWS for channel in ("lit", "albedo", "mask")] + MOTION
    missing = [key for key in required if key not in files or not cameras.get(key)]
    if missing:
        raise ValueError(f"{folder.name} lacks captures or camera poses for {missing}")
    for view in VIEWS:
        if not cameras["lit"+view] == cameras["albedo"+view] == cameras["mask"+view]:
            raise ValueError(f"{folder.name} moved between channels at {view}")
    for first, second, _ in PAIRS:
        if not np.allclose(cameras[first][:4], cameras[second][:4], rtol=0, atol=1e-6) or (
                cameras[first][4] != cameras[second][4]):
            raise ValueError(f"Different poses in {folder.name} for {first} and {second}")
    cmd = run["command"]
    i = cmd.index("--headless-size")+1
    return dict(title=TITLES[variant], folder=folder.name,
                files=files, commit=run["commit"][:8], scene=run.get("scene"), size=cmd[i:i+2],
                fov=run["settings"].get("ISOLITH_REVIEW_FOV"),
                poses={key: cameras[key] for key in required},
                settings={k: v for k, v in run["settings"].items()
                          if k.startswith(("ISOLITH_GEO_VEG", "ISOLITH_GRASS_DISTANCE"))},
                views={}, motion={})


def read_png(root, case, label):
    path = root/case["folder"]/case["files"][label]
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def tiles(values, edge=8):
    """Non-overlapping tiles anchored at the top left. Drop incomplete edges."""
    h, w = (v//edge for v in values.shape[:2])
    rest = values.shape[2:]
    cropped = values[:h*edge, :w*edge]
    strip = cropped.reshape(h, edge, w*edge, *rest).mean(axis=1, dtype=np.float64)
    return strip.reshape(h, w, edge, *rest).mean(axis=2)


def rgb_mean(a):
    return a.mean(axis=0, dtype=np.float64).round(8).tolist()


def sample(mask8, means, variance, use):
    if not use.any():
        return None
    albedo = rgb_mean(means[use])
    rgb_var = rgb_mean(variance[use])
    coverage, geometry, _ = rgb_mean(mask8[use])
    return dict(albedo=albedo, coverage=coverage, geometry=geometry,
                varianceRGB=rgb_var, variance=round(sum(rgb_var)/3, 9))


def measure_view(root, cases, view):
    # Compute one common support before taking any color statistics. This
    # prevents changing foreground silhouettes from admitting extra sky.
    masks, valid, material = {}, None, None
    for key, case in cases.items():
        mask = read_png(root, case, "mask"+view)
        grid = tiles(LUT[mask])
        masks[key] = grid
        complete = tiles(LUT[mask[..., 2]] > .25) == 1
        valid = complete if valid is None else valid & complete
        if key != "reference":
            leaf = grid[..., 0]-grid[..., 1] >= .05
            material = leaf if material is None else material | leaf
    if not valid.any():
        raise ValueError(f"No common valid 8 × 8 blocks in {view}")
    region = valid & material if material is not None else np.zeros_like(valid)
    height, width = mask.shape[:2]
    for key, case in cases.items():
        pixels = LUT[read_png(root, case, "albedo"+view)]
        if pixels.shape != mask.shape:
            raise ValueError(f"Size mismatch in {key} {view}")
        means = tiles(pixels)
        variance = np.maximum(0., tiles(np.square(pixels, dtype=np.float64))-means**2)
        result = dict(all=sample(masks[key], means, variance, valid),
                      vegetation=sample(masks[key], means, variance, region))
        case["views"][view] = result
    for subset in ("all", "vegetation"):
        ref = cases.get("reference", {}).get("views", {}).get(view, {}).get(subset)
        if ref is None:
            continue
        for case in cases.values():
            row = case["views"][view][subset]
            row["meanDistance"] = round(math.dist(row["albedo"], ref["albedo"]), 8)
            row["varianceDelta"] = round(row["variance"]-ref["variance"], 9)
    return dict(width=width, height=height, all=int(valid.sum())*64, vegetation=int(region.sum())*64)


def measure_motion(root, case):
    # Compare equal poses only. Keep the display transform separate from
    # albedo measurements. The camera moves between motion0 and motion4.
    for first, second, _ in PAIRS:
        a = LUT[read_png(root, case, first)]
        b = LUT[read_png(root, case, second)]
        if a.shape != b.shape:
            raise ValueError("Different image sizes in temporal pair")
        difference = np.abs(a-b)
        errors = difference.mean(axis=2)
        case["motion"][first+"-"+second] = dict(
            mae=round(float(errors.mean(dtype=np.float64)), 8),
            rms=round(math.sqrt(float(np.square(difference).mean(dtype=np.float64))), 8),
            p95=round(float(np.percentile(errors, 95)), 8),
            changed=round(float((errors > .01).mean()), 8))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def dist(values):
    ordered = sorted(values)
    if not ordered:
        return None
    n = len(ordered)
    return dict(n=n, mean=round(statistics.mean(ordered), 6),
                p50=round(statistics.median(ordered), 6),
                p95=round(ordered[math.ceil(.95*n)-1], 6),
                p99=round(ordered[math.ceil(.99*n)-1], 6))


def timed_case(folder):
    run, log = receipt(folder, False)
    start, end = WINDOW
    frames = range(start, end+1)
    times = defaultdict(dict)
    spans = defaultdict(list)
    names = {"Grass_Render": "vegetation", "Material_Residency": "materials",
             "Material decode": "decode", "Lighting_Pass": "lighting",
             "Deferred composition": "composition", "Material GPU planning": "planning"}
    for row in rows(folder/"profile.csv.frames.csv"):
        f = int(row["frame"])
        if f not in frames:
            continue
        if row["lane"] == "GPU Graphics (D3D12)":
            if row["depth"] == "0":
                spans[f].append((float(row["start_ms"]), float(row["end_ms"])))
            key = names.get(row["scope"])
        elif row["lane"] == "CPU" and row["scope"] == "Frame":
            key = "cpu"
        else:
            continue
        if key:
            times[key][f] = times[key].get(f, 0.) + float(row["duration_ms"])
    for f, intervals in spans.items():
        times["gpu"][f] = max(b for a, b in intervals) - min(a for a, b in intervals)
    # The material recorder counts from one. Profiling starts at zero.
    materials = {int(r["frame"])-1: r for r in rows(folder/"materials.csv")
                 if int(r["frame"])-1 in frames}
    if any(len(series) != len(frames) for series in (times["cpu"], times["gpu"], materials)):
        raise ValueError(f"Incomplete frames {start}–{end} in {folder.name}")
    generation = [float(r["gpu_us"]) for r in materials.values()]
    pages = sum(int(r["generated"]) for r in materials.values())
    active = [float(r["gpu_us"]) for r in materials.values() if int(r["generated"]) > 0]
    local = [int(s) for s in re.findall(r"DXGI local (\d+) MiB", log)]
    return dict(folder=folder.name, commit=run["commit"][:8], frames=[start, end],
                uncapped="syncInterval=0" in log and "frameLimiter=none" in log,
                times={k: dist(v.values()) for k, v in times.items()},
                generationUs=dist(generation), generated=pages,
                batches=len(active), usPerPage=round(sum(active)/pages, 6) if pages else None,
                perSecond=round(1000*pages/sum(times["cpu"].values()), 1),
                peakPending=max(int(r["pending"]) for r in materials.values()),
                endPending=int(materials[end]["pending"]), localMiB=max(local, default=None))


def evaluate(root, strict):
    cases, timed, warnings = {}, {}, []
    for folder in sorted(root.glob("texture-*-visual")):
        key = folder.name[8:-7]
        if key not in TITLES:
            continue
        if key=="reference" and (root/"texture-reference-expanded-visual/engine.log").exists():
            folder=root/"texture-reference-expanded-visual"
        try:
            case = visual_case(folder, key)
            if cases:
                prior = next(iter(cases.values()))
                if any(prior[x] != case[x] for x in ("poses", "size", "fov")):
                    raise ValueError(f"{folder.name} has different cameras or targets")
            cases[key] = case
        except (OSError, ValueError) as error:
            if strict:
                raise
            warnings.append(str(error))
    if not cases:
        raise ValueError("No usable texture-*-visual captures. "+str(warnings))
    route = None
    for key in cases:
        folder = root/f"texture-{key}-timed"
        if key == "reference" and not folder.is_dir():
            continue
        try:
            actions = read_json(folder/"actions.json")
            camera = [e for e in actions if e["op"] == "teleport"]
            if not camera or (route is not None and route != camera):
                raise ValueError(f"Unmatched timing route in {folder.name}")
            route = camera
            timed[key] = timed_case(folder)
        except (OSError, ValueError) as error:
            if strict:
                raise
            warnings.append(str(error))
    missing = sorted(set(TITLES)-set(cases))
    if missing:
        if strict:
            raise ValueError(f"Missing variants {missing}")
        warnings.append("Missing variants " + ", ".join(missing))
    views = {}
    for view in VIEWS:
        views[view] = measure_view(root, cases, view)
        pose = next(iter(cases.values()))["poses"]["lit"+view]
        views[view]["targetMetres"] = round(math.dist(pose[:3], (-105.47, 31, 20)), 2)
        print(view, "shared pixels", views[view]["all"], "vegetation pixels", views[view]["vegetation"], flush=True)
    for key, case in cases.items():
        measure_motion(root, case)
        print(key, "return MAE", case["motion"]["motion0-motion4"]["mae"],
              "generation us", timed.get(key, {}).get("generationUs"), flush=True)
    return dict(cases=cases, views=views, timed=timed, pairs=PAIRS, motion=MOTION, warnings=warnings)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ISOLITH · Distant vegetation study</title>
<style>
:root{color-scheme:dark;--bg:#0a131b;--panel:#121f2b;--ink:#ecf4fb;--line:#2a3e50;--dim:#a7bece;--amber:#ffc16f;--teal:#55e1c2}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1320px,95vw);margin:auto;padding:25px 0 60px}
a,.teal{color:var(--teal)}a:hover{color:white}.amber,#warning{color:var(--amber)}
h1,h2,p{margin:0}h1{font-size:clamp(26px,3vw,40px);line-height:1.3;letter-spacing:-.035em}h2{font-size:19px;letter-spacing:-.02em}
p,small,.dim{font-size:13px;color:var(--dim)}.kicker{font-weight:bold;font-size:11px;letter-spacing:.14em;text-transform:uppercase}
nav,.row,.group{display:flex;align-items:center;flex-wrap:wrap;gap:10px}nav,.row{justify-content:space-between}nav{padding-bottom:15px;border-bottom:1px solid var(--line);margin-bottom:20px}
nav a{margin-left:10px}section{padding:18px 20px;background:var(--panel);border:1px solid var(--line);border-radius:12px;margin-top:16px}
section>.row,section>p{margin:8px 0}.group{gap:5px}
button,select,input{font:inherit;max-width:100%;cursor:pointer;accent-color:var(--teal)}
button,select{padding:7px 11px;border-radius:6px;border:1px solid #394e62;background:#0b1722;color:var(--ink)}
button:hover,select:hover{border-color:var(--teal)}button[aria-pressed=true]{color:#07201d;background:var(--teal);font-weight:650;border-color:var(--teal)}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid var(--amber);outline-offset:3px}
#choose{display:grid;gap:10px;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);align-items:end;margin:14px 0}
#choose label{display:grid;gap:4px;min-width:0}
#stage{position:relative;width:100%;aspect-ratio:16/9;background:#07111a;overflow:hidden;border-radius:6px;cursor:ew-resize;touch-action:pan-y;--split:50%;--zoom:1;--point:50% 50%}
#stage img{display:block;position:absolute;inset:0;width:100%;height:100%;transform-origin:var(--point);transform:scale(var(--zoom));pointer-events:none;user-select:none}
#stage.zoom img{image-rendering:pixelated}
#clip{position:absolute;inset:0;clip-path:inset(0 0 0 var(--split))}
#seam{position:absolute;top:0;bottom:0;left:var(--split);background:white;width:1px;box-shadow:0 0 4px #000}
#seam::after{content:"↔";position:absolute;left:-16px;top:calc(50% - 16px);background:#08131eea;border:1px solid #fff9;border-radius:50%;width:32px;height:32px;display:grid;place-items:center}
.caption{position:absolute;top:10px;left:10px;border-radius:5px;padding:5px 10px;max-width:44%;background:#08131ee8;font-weight:650}
.caption.teal{left:auto;right:10px;text-align:right}
#split{width:100%;margin:8px 0 0}.source{font-size:13px}.source a{text-underline-offset:3px}
.scroll{overflow-x:auto}table{border-collapse:collapse;text-align:right;width:100%;font-size:13px;white-space:nowrap}
th,td{border-bottom:1px solid var(--line);padding:9px 8px}th{text-align:right;font-weight:550;color:var(--dim)}th:first-child,td:first-child{text-align:left;padding-left:0}tr:last-child td{border-bottom:0}tbody tr:hover{background:#192d3b}
td button{padding:4px 8px;font-size:13px}td a{margin-right:10px}.bar{display:inline-block;width:70px;height:7px;margin-left:10px;background:#263b4b;border-radius:4px;overflow:hidden}.bar i{display:block;height:100%;background:var(--teal)}
.swatch{display:inline-block;width:14px;height:14px;border:1px solid #ffffff40;border-radius:3px;vertical-align:middle;margin-right:8px}
#contact{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:14px}#contact button{position:relative;padding:0;overflow:hidden}
#contact img{width:100%;aspect-ratio:16/9;display:block}#contact span{display:block;padding:7px}
kbd{color:var(--ink);border:1px solid var(--line);border-radius:4px;padding:1px 5px}summary{cursor:pointer;color:var(--teal)}
@media(max-width:680px){main{padding-top:12px}section{padding:10px}.caption{font-size:11px;padding:3px 5px}#choose{grid-template-columns:1fr}#choose button{justify-self:start}#contact{gap:4px}#contact span{font-size:11px;padding:4px}.group button{font-size:12px;padding:6px}nav a{margin-left:0}}
</style></head><body><main>
<nav><strong class="teal kicker">ISOLITH &nbsp; / &nbsp; WAVE 15.2</strong><div class="group"><a href="index.html">← Review gallery</a><a href="crossover.html">LOD crossover</a><a href="performance.html">Performance</a><a href="granularity.json">Measurements JSON</a></div></nav>
<h1>Distant vegetation detail</h1>
<p>Compare the existing overlay, cluster textures and granular shading with extended grass geometry. Variant E adds ambient occlusion and contrast suppression. F uses the complete shading model with a 2048 tile. Each view uses the same scripted camera across variants.</p>
<p id="warning"></p>
<p id="referenceNote"></p>
<section id="viewer">
<div class="row"><div class="group" id="shortcuts"></div><button id="compareRef">Compare right with geometry</button></div>
<div id="choose"><label><span class="kicker amber">Left</span><select id="left"></select></label>
<button id="swap">⇄ Swap</button><label><span class="kicker teal">Right</span><select id="right"></select></label></div>
<div class="row">
<div class="group" id="angle"></div><div class="group" id="scale"></div><div class="group" id="channel"></div>
</div>
<div class="row"><span id="viewName" class="dim"></span><div id="magnification" class="group"></div></div>
<div id="stage"><img id="first" alt="Left capture"><div id="clip"><img id="second" alt="Right capture"></div><div id="seam"></div><span class="caption amber" id="firstTitle"></span><span class="caption teal" id="secondTitle"></span></div>
<input type="range" id="split" min="0" max="1000" value="500" aria-label="Reveal comparison">
<div class="row source"><a target="_blank" rel="noopener" id="sourceA" class="amber"></a><button id="endMotion" hidden>Back to spatial comparison</button><a target="_blank" rel="noopener" id="sourceB"></a></div>
<p>Drag the divider or use the slider. Double-click a detail to center magnification there. Mask channels show total cover in red, geometry in green and valid receivers in blue.</p>
</section>
<section>
<div class="row"><h2>Color and local contrast</h2><div id="region" class="group"></div></div>
<p id="sample"></p>
<p id="rangeNote" class="amber"></p>
<div class="scroll" id="colorTable"></div>
<p>RGB is mean linear albedo, decoded from the diagnostic PNG with a power of 2.2. Local variance averages population variance within 8 × 8 pixel blocks over RGB channels and blocks. The distance column is Euclidean distance between mean colors and extended geometry. Higher variance may reflect useful detail, geological shading or noise.</p>
<p>Common blocks require valid receivers in all 64 pixels across every variant. The vegetation subset uses this same support and requires at least 5% mean material cover (red minus green) in one or more overlays. Results are screen-space measurements for each camera.</p>
</section>
<section>
<div class="row"><h2>Camera return and hold stability</h2><select id="pair" aria-label="Temporal pair"></select></div>
<div id="temporal" class="scroll"></div>
<p>Inspect opens both original frames at the same scripted pose. MAE and RMS measure absolute and root-mean-square RGB error across the full lit image. P95 uses the pixel mean absolute error. Changed is the share of pixels above 0.01 mean error. These display measurements reverse gamma only and include sky, lighting, exposure, temporal filtering and streaming.</p>
<p>Return captures measure repeatability after moving away. Hold captures measure stationary settling. Neither test isolates shimmer between different camera poses.</p>
</section>
<section>
<div class="row"><h2>Generation and frame cost</h2><div id="rank" class="group"></div></div>
<div id="timing" class="scroll"></div>
<p>Separate runs without synchronous captures. Profiler frames 35–310 correspond to material records 36–311. Generation uses the per-frame material GPU timer. Cost per page divides GPU time on frames with generated pages by total generated pages. Throughput uses total CPU frame time. Memory is the highest logged process-local DXGI sample across the run.</p>
<p>Graphics time spans the first start through the last end of top-level D3D12 graphics scopes. Residency and lighting include nested work. P50 is the median. P95 and P99 use nearest rank.</p>
</section>
<section>
<div class="row"><h2 id="sheetTitle">All nine cameras</h2><span class="dim">Select a view to compare</span></div>
<div id="contact"></div>
</section>
<section><h2>Source captures and traces</h2><div id="evidence" class="scroll"></div>
<p>Still links follow the selected angle and distance. The motion sequence includes both holds. Original PNGs and profiler traces remain unchanged.</p></section>
</main><script id="data" type="application/json">__DATA__</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const data=JSON.parse($('data').textContent), cases=data.cases, keys=Object.keys(cases);
const angles={over:'Top-down',oblique:'Oblique',grazing:'Grazing'};
const scales={'':'Intermediate',Far:'Distant',Horizon:'Horizon'};
const channels={lit:'Lit',albedo:'Albedo',mask:'Mask'};
const ranks={mean:'Mean',p50:'P50',p95:'P95',p99:'P99'};
let angle='oblique',scale='',channel='lit',region='all',rank='p50',motion=null;
let zoom=1,focusX=50,focusY=50;
const referenceRange=Number(cases.reference?.settings?.ISOLITH_GRASS_DISTANCE);
const label=k=>k==='reference'?'Geometry':k;
const title=k=>k==='reference'?cases[k].title:k+' · '+cases[k].title;
const view=()=>angle+scale;
const source=(k,key)=>cases[k].folder+'/'+cases[k].files[key];
const number=(v,n=2)=>Number.isFinite(v)?v.toLocaleString('en-US',{minimumFractionDigits:n,maximumFractionDigits:n}):'—';
const percent=(v,n=2)=>Number.isFinite(v)?number(100*v,n)+'%':'—';
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const link=(url,text)=>'<a target="_blank" rel="noopener" href="'+esc(url)+'">'+esc(text)+'</a>';
const left=()=>$('left').value, right=()=>$('right').value;
function buttons(id,options,selected,action){
  const el=$(id);
  el.replaceChildren();
  for(const [key,text] of Object.entries(options)){
    const button=document.createElement('button');
    button.textContent=text;
    button.setAttribute('aria-pressed',String(selected===key));
    button.onclick=()=>action(key);
    el.append(button);
  }
}
function table(id,head,rows){
  $(id).innerHTML='<table><thead><tr>'+head.map(h=>'<th>'+h+'</th>').join('')+
    '</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
function nameCell(k){
  const cls=k===left()?'amber':k===right()?'teal':'';
  return '<span class="'+cls+'">'+esc(title(k))+'</span>';
}
function spatial(){
  buttons('region',{all:'Common blocks',vegetation:'Vegetation subset'},region,k=>{region=k;spatial()});
  const n=data.views[view()][region];
  $('rangeNote').textContent=data.views[view()].targetMetres>referenceRange?
    'The target is beyond the reference draw range. Compare geometry coverage before interpreting color differences.':
    (cases.reference?.views[view()][region]?.geometry<0.005?'Very little reference vegetation is visible here. Its color is not a near-field target.':
     (scale==='Horizon'?'The extended reference is still limited by surface admission. Check the visible geometry fraction.':''));
  $('sample').textContent=angles[angle]+' · '+scales[scale]+' · '+number(n,0)+' matched pixels';
  const list=keys.map(k=>cases[k].views[view()][region]);
  const top=Math.max(0,...list.filter(Boolean).map(o=>o.variance));
  table('colorTable',['Variant','Mean linear RGB','Cover','Geometry','Variance × 10⁴','RGB distance','Δ variance × 10⁴'],
    keys.map((k,i)=>{
      const row=list[i];
      if(!row)return [nameCell(k),...Array(6).fill('—')];
      const rgb=row.albedo, tint=rgb.map(v=>Math.round(255*v**(1/2.2))).join(',');
      const swatch='<span class="swatch" style="background:rgb('+tint+')"></span>';
      const bar='<span class="bar"><i style="width:'+(top?100*row.variance/top:0)+'%"></i></span>';
      return [nameCell(k),swatch+rgb.map(v=>number(v,4)).join(' · '),percent(row.coverage),percent(row.geometry),
        number(row.variance*1e4,4)+bar,number(row.meanDistance,5),number(row.varianceDelta*1e4,4)];
    }));
}
function temporal(){
  const [a,b]=data.pairs[+$('pair').value];
  table('temporal',['Variant','MAE','RMS','P95','Changed','Original pair',''],
    keys.map(k=>{
      const r=cases[k].motion[a+'-'+b];
      return [nameCell(k),number(r.mae,6),number(r.rms,6),number(r.p95,6),percent(r.changed,3),
        link(source(k,a),a)+link(source(k,b),b),'<button data-inspect="'+k+'">Inspect</button>'];
    }));
}
function timing(){
  buttons('rank',ranks,rank,k=>{rank=k;timing()});
  if(!Object.keys(data.timed).length){$('timing').textContent='No completed timing runs available.';return}
  table('timing',['Variant','Gen. µs','µs/page','Pages/s','Generated','Peak pending','End pending','CPU ms','GPU ms','Residency ms','Lighting ms','Local MiB'],
    Object.entries(data.timed).map(([k,t])=>{
      const ms=key=>number(t.times[key]?.[rank],3);
      return [nameCell(k)+(t.uncapped?'':' · Check pacing'),number(t.generationUs[rank],2),
        number(t.usPerPage,5),number(t.perSecond,0),number(t.generated,0),number(t.peakPending,0),number(t.endPending,0),
        ms('cpu'),ms('gpu'),ms('materials'),ms('lighting'),number(t.localMiB,0)];
    }));
}
function evidence(){
  table('evidence',['Variant','Revision','Visual replay','Still frames','Motion and holds','Timed run'],
    keys.map(k=>{
      const t=data.timed[k], c=cases[k], raw=file=>link(c.folder+'/'+file,file);
      return [nameCell(k),esc(c.commit),raw('run.json')+raw('actions.json')+raw('engine.log'),
        Object.keys(channels).map(key=>link(source(k,key+view()),key)).join(''),
        data.motion.map(key=>link(source(k,key),key)).join(''),
        t?['run.json','actions.json','materials.csv','profile.csv.frames.csv','engine.log'].map(file=>link(t.folder+'/'+file,file)).join(''):'—'];
    }));
}
function sheet(){
  const k=right();
  $('sheetTitle').textContent=title(k)+' · '+channels[channel];
  $('contact').replaceChildren();
  for(const a of Object.keys(angles))for(const s of Object.keys(scales)){
    const el=document.createElement('button');
    el.setAttribute('aria-pressed',String(a+s===view()));
    el.innerHTML='<img loading="lazy" src="'+source(k,channel+a+s)+'" alt=""><span>'+angles[a]+' · '+scales[s]+'</span>';
    el.onclick=()=>{angle=a;scale=s;restore();$('viewer').scrollIntoView()};
    $('contact').append(el);
  }
}
function magnify(){
  $('stage').style.setProperty('--point',focusX+'% '+focusY+'%');
  $('stage').style.setProperty('--zoom',zoom);
  $('stage').classList.toggle('zoom',zoom>1);
  buttons('magnification',{'1':'Fit','2':'2×','4':'4×','8':'8×'},String(zoom),k=>{zoom=+k;magnify()});
}
function setImage(id,k,key,text){
  const url=source(k,key), slot=id==='first'?'sourceA':'sourceB';
  $(id).src=url;
  $(id).alt=title(k)+' · '+key;
  $(id+'Title').textContent=text;
  $(slot).href=url;
  $(slot).textContent=label(k)+' / '+key+' · '+cases[k].files[key];
}
function viewer(){
  const v=data.views[view()];
  $('stage').style.aspectRatio=v.width+'/'+v.height;
  $('endMotion').hidden=!motion;
  if(motion){
    const [a,b,text]=data.pairs[+$('pair').value];
    setImage('first',motion,a,a);
    setImage('second',motion,b,b);
    $('viewName').textContent=title(motion)+' · '+text;
  }else{
    setImage('first',left(),channel+view(),title(left()));
    setImage('second',right(),channel+view(),title(right()));
    $('viewName').textContent=angles[angle]+' · '+scales[scale]+' · '+v.targetMetres+' m to target · '+channels[channel]+' · '+v.width+' × '+v.height;
  }
  magnify();
}
function restore(){
  motion=null;
  buttons('angle',angles,angle,k=>{angle=k;restore()});
  buttons('scale',scales,scale,k=>{scale=k;restore()});
  buttons('channel',channels,channel,k=>{channel=k;restore()});
  viewer();spatial();temporal();timing();sheet();evidence();
}
function choose(a,b){
  $('left').value=a;
  $('right').value=b;
  restore();
}
function moveSplit(){
  $('stage').style.setProperty('--split',+$('split').value/10+'%');
}
function point(event){
  const r=$('stage').getBoundingClientRect();
  return [(event.clientX-r.left)/r.width*100,(event.clientY-r.top)/r.height*100];
}
$('split').oninput=moveSplit;
$('stage').onpointerdown=e=>{$('stage').setPointerCapture(e.pointerId);$('split').value=point(e)[0]*10;moveSplit()};
$('stage').onpointermove=e=>{if(e.buttons&1){$('split').value=point(e)[0]*10;moveSplit()}};
$('stage').ondblclick=e=>{
  const [x,y]=point(e);
  focusX+=(x-focusX)/zoom;focusY+=(y-focusY)/zoom;
  zoom=zoom===1?4:zoom;
  magnify();
};
$('pair').innerHTML=data.pairs.map(([a,b,text],i)=>'<option value="'+i+'">'+text+' · '+a+' / '+b+'</option>').join('');
$('pair').onchange=()=>{temporal();if(motion)viewer()};
$('temporal').onclick=e=>{
  if(e.target.dataset.inspect){
    motion=e.target.dataset.inspect;
    viewer();$('viewer').scrollIntoView();
  }
};
$('endMotion').onclick=restore;
for(const id of ['left','right']){
  $(id).innerHTML=keys.map(k=>'<option value="'+k+'">'+esc(title(k))+'</option>').join('');
  $(id).onchange=restore;
}
$('swap').onclick=()=>choose(right(),left());
$('compareRef').hidden=!cases.reference;
$('compareRef').onclick=()=>choose('reference',right()==='reference'?left():right());
for(const [i,j] of [['A','E'],['A','B'],['B','C'],['C','D'],['D','E'],['E','F'],...keys.filter(k=>!['A','B','C','D','E','F','reference'].includes(k)).map(k=>['E',k])]){
  if(!cases[i]||!cases[j])continue;
  const button=document.createElement('button');
  button.textContent=i+' / '+j;
  button.title=title(i)+' vs '+title(j);
  button.onclick=()=>choose(i,j);
  $('shortcuts').append(button);
}
$('warning').textContent=data.warnings.join(' · ');
$('referenceNote').textContent=Number.isFinite(referenceRange)?
  'A through F isolate the material overlay. The geometry reference disables material coverage and requests vegetation out to '+referenceRange+' m.':'';
choose(cases.A?'A':keys[0],cases.E?'E':keys.at(-1));
</script></body></html>"""


def build(root, strict=False):
    result = evaluate(root, strict)
    payload = json.dumps(result, allow_nan=False)
    (root/"granularity.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    (root/"granularity.html").write_text(PAGE.replace("__DATA__", payload.replace("<", r"\u003c")), encoding="utf-8")
    for message in result["warnings"]:
        print("Warning:", message)
    print(root/"granularity.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="?", default=Path.cwd().parent/"reports")
    parser.add_argument("--strict", action="store_true", help="Fail on missing variants, poses, captures or timings")
    args = parser.parse_args()
    build(args.reports, args.strict)
