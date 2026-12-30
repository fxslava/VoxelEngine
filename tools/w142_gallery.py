"""Build a local, offline Wave 14.2 capture comparison.

Run from the integration checkout with Python 3.12. All captures stay in place.
    py -3.12 -B tools/w142_gallery.py ../reports [--output audit.html]

An optional reports/notes.json maps a case to a string, list of strings, or an
object with "summary" and "frames" (keyed by event label or capture number).
"grassMatrix" and "windows" annotate the two cross-configuration comparisons.
"""
import argparse
import json
import os
from pathlib import Path
import re
import struct
from urllib.parse import quote


WAVES = {"14": "14", "141": "14.1", "142": "14.2"}
GRASS = ["full", "grass", "auto", "lod", "combined"]
WINDOWS = ["windowLaunch", "windowStock", "windowFull", "windowSimple", "windowReopen"]
CASES = {
    "sequence": ("Flight", "Mountain flight", "Every 15 frames, compare nearby rock detail in flight and as the camera stops."),
    "flight": ("Flight", "Measured flight", "Check moving detail against the measurement trace."),
    "fullFlight": ("Flight", "Full lighting in flight", "Check the changing terrain light and shadows along the flight path."),
    "fixed": ("Flight", "Fixed page grant", "Inspect detail with the time budget disabled and a fixed grant of 566 pages."),
    "fullSequence": ("Flight", "Full lighting", "Frame-locked flight with full lighting and grass off. Use the heat maps to separate lighting differences from a changed material footprint."),
    "heat": ("Flight", "Spatial LOD deficit", "Per-pixel requested and resolved detail in the full-lighting sequence. The camera stops at 341."),
    "launch": ("Flight", "Launcher settings", "Compare the recorded launcher settings on the same flight path."),
    "grassMatrix": ("Mountain", "Grass and terrain", "Hold the view fixed and compare terrain alone, shaded grass, automatic mode, diagnostic LOD colors and the combined treatment."),
    "full": ("Mountain", "Terrain only", "Full lighting with grass disabled. Inspect rock color, shadows and fine surface detail."),
    "grass": ("Mountain", "Shaded grass", "Mode 3 uses real distribution data. Check the blade bases against the terrain tint."),
    "auto": ("Mountain", "Automatic grass", "Follow each revision’s automatic grass choice. Check blade colors at different distances."),
    "lod": ("Mountain", "Grass LOD diagnostic", "Mode 4 color-codes the grass level of detail. Use this as a reference for identifying diagnostic colors."),
    "combined": ("Mountain", "Combined color", "Compare local palette calibration and the surface correction under full lighting."),
    "isolated": ("Mountain", "Isolated geology", "The evaluation view isolates geology from the full lighting and grass paths."),
    "caves": ("Mountain", "Mountain Caves", "Inspect lighting, openings and ground cover around the cave."),
    "paintUI": ("Authoring", "Paint tools", "Follow the toolbar and the terrain as the active tool switches between Voxel Mask, Terrain Layer and Colorize. Use the UI view for controls."),
    "clayRelease": ("Authoring", "Release executable stroke", "The final executable repeats the same drag. Use Canyon clay stroke for the original three-way comparison."),
    "clayPrior": ("Authoring", "Disable edit coverage", "Canyon in Wave 14.1 with the old handoff switch off. Compare with the Clay case at the same frames."),
    "editPrior": ("Authoring", "Legacy material edit order", "Same dabs, no material edit coverage priority. This flag has no effect on geometry."),
    "edit": ("Authoring", "Field and terrain edits", "Match each capture by its recorded action. Compare the selected field, the Lit terrain, and geometry immediately after the cut and at rest."),
    "fieldUI": ("Authoring", "Field controls", "Check field selection, overlay, cuts and return to Lit. Check the initial selection against a normal editor launch."),
    "section": ("Authoring", "Cross section", "Inspect the plane, cap and brush response on the retained terrain."),
    "box": ("Authoring", "Isolation box", "Inspect clipping, exposed faces and the brush near each boundary."),
    "clay": ("Authoring", "Canyon clay stroke", "Watch the area around the stroke for temporary detail loss or missing terrain."),
    "windows": ("Editor", "Window configurations", "Compare normal editor startup at the same window stage. Snapshot IDs mark requests. Capture times may vary."),
    "windowStream": ("Editor", "Maximize during streaming", "Full lighting, quality 2. Maximize after first captures, then restore, minimize and reopen."),
    "windowStock": ("Editor", "Stock window", "Startup without the launcher’s profile and camera overrides."),
    "windowFull": ("Editor", "Full lighting window", "Compare initial presentation, maximize, settling and restore with evaluation disabled."),
    "windowSimple": ("Editor", "Evaluation window", "Repeat the resize sequence with evaluation enabled."),
    "windowReopen": ("Editor", "Reopened window", "The run starts maximized with preferences from the full-lighting session."),
    "windowChoose": ("Editor", "Field picker in the editor", "Compare the captured UI clicks with the actual viewport result. Check that the selected field is visible without a cut."),
    "windowLaunch": ("Editor", "Launcher window", "Compare the startup profiles used by the launchers."),
}
EVENTS = {
    "clean": "Before painting", "linked": "Selected ridge", "talus": "Selected talus",
    "mask": "Painted ridge", "lit-mask": "Lit after mask paint", "scalar": "Standalone scalar",
    "color": "Standalone RGB", "erase": "Erased RGB", "lit": "Return to Lit",
    "release": "Cut at release", "settled": "Settled cut",
}
STAGES = {"0": "First capture", "1": "After 3 s", "2": "Maximized", "3": "Maximized at rest",
          "4": "Restored", "9": "Exit check"}
CAPTURE = re.compile(r"(frame|window)-(\d+)\.png(\.ui\.png)?$")


def read_json(path):
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            return data
    except (ValueError, OSError) as exc:
        print(f"Skipping {path.name} ({exc})")
    return {}


def png_size(path):
    with path.open("rb") as stream:
        header = stream.read(24)
    if len(header) == 24 and header[:16] == b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR":
        return struct.unpack(">II", header[16:])
    return None


def relative(path, output):
    return quote(Path(os.path.relpath(path, output.parent)).as_posix(), safe="/.-_")


def collect(root, output):
    runs = {}
    for revision, version in WAVES.items():
        folder = root / revision
        if not folder.is_dir():
            continue
        for case in sorted(folder.iterdir()):
            if not case.is_dir():
                continue
            if not (case/"ok.json").exists() and case.name not in ("paintUI","heat"):
                continue
            live = case.name.startswith("window")
            labels = read_json(case / "ok.json") if case.name in ("edit", "editPrior", "paintUI") else {}
            events = {str(n): label for label, n in labels.items() if str(n).isdigit()}
            if case.name == "paintUI":
                events = read_json(case/"paint-results.json").get("labels", {})
            shots = {}
            for image in sorted(case.glob("*.png")):
                match = CAPTURE.fullmatch(image.name)
                if not match or (match[1] == "window") != live:
                    continue
                number = int(match[2])
                if case.name == "sequence" and number % 15:
                    continue
                if events and str(number) not in events:
                    continue
                size = png_size(image)
                if not size or not all(size):
                    print(f"Skipping invalid PNG header in {image}")
                    continue
                key = events.get(str(number), str(number))
                item = shots.setdefault(key, {"n": number})
                item["ui" if match[3] else "scene"] = [relative(image, output), *size]
            if not shots:
                continue
            files = {name: relative(case / name, output) for name in ("run.json", "ok.json", "input.csv", "fields.csv", "summary.json", "placement.csv", "graphics-events.json", "engine.log")
                     if (case / name).is_file()}
            runs[f"{revision}/{case.name}"] = {
                "version": version, "case": case.name, "shots": shots, "links": files,
            }
    return runs


def generate(root, output):
    runs = collect(root, output)
    cases = dict(CASES)
    for run in runs.values():
        key = run["case"]
        cases.setdefault(key, ("Other captures", key, "Compare matching capture numbers."))
    docs = root.parent / "integration" / "docs"
    if not docs.is_dir():
        docs = Path(__file__).resolve().parents[1] / "docs"
    links = {"Active sculpt": root/"sculpt.png", "Sculpt deltas": root/"sculpt.csv", "Performance graphs": root / "graphs.html", "Presentation timing": root / "presentation.md", "Input hashes": root / "matching-inputs.json",
             "Edge contrast": root / "sharpness.json", "Full lighting contrast": root / "full-sharpness.json"}
    for report in sorted(docs.glob("w142*.md")):
        title = report.stem.removeprefix("w142-").replace("-", " ").capitalize()
        links[title] = report
    data = dict(runs=runs, cases=cases, events=EVENTS, stages=STAGES, grass=GRASS, windows=WINDOWS,
                notes=read_json(root / "notes.json"),
                links={k: relative(p, output) for k, p in links.items() if p.is_file()})
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(HTML.replace("__MANIFEST__", payload), encoding="utf-8")
    print(f"{output} | {len(runs)} runs | {sum(len(r['shots']) for r in runs.values())} indexed captures")


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ISOLITH · Wave 14.2 visual review</title>
<style>
:root{color-scheme:dark;--page:#101317;--panel:#1b2025;--line:#353c43;--text:#f2f3ee;--muted:#aab5bf;--a:#fac377;--b:#82dfcb}
*{box-sizing:border-box}
body{margin:0 auto;width:min(1440px,94vw);background:var(--page);color:var(--text);font:15px/1.5 system-ui,sans-serif}
header,footer,.row,.toolbar,.labels,.transport,nav{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,footer,.row,.labels{justify-content:space-between}
header,footer{padding:14px 0;border-bottom:1px solid var(--line)}
footer{margin-top:42px;border-top:1px solid var(--line);border-bottom:0}
header strong{letter-spacing:.18em}header small{letter-spacing:.06em;margin-left:12px}
a{color:var(--b);text-decoration:none}a:hover{text-decoration:underline}
h1,h2,p{margin:0}h1{font-size:clamp(26px,3vw,42px);line-height:1.2;letter-spacing:-.045em;font-weight:600}
h2{font-size:24px;letter-spacing:-.025em;font-weight:550}
small,.meta,p,footer{color:var(--muted)}small,.meta,nav,footer{font-size:13px}
.intro{margin:18px 0 12px}.intro p{max-width:108ch;margin-top:5px;text-wrap:pretty}
button,select{font:inherit;background:var(--panel);color:var(--text);border-radius:7px;border:1px solid var(--line);padding:9px 12px;max-width:100%;cursor:pointer}
button:hover,select:hover{border-color:var(--muted)}button:disabled,select:disabled{opacity:.5;cursor:default}
button:focus-visible,select:focus-visible,a:focus-visible,input:focus-visible{outline:2px solid var(--b);outline-offset:3px}
label,.eyebrow{font-size:12px;color:var(--muted);font-weight:600;letter-spacing:.055em;text-transform:uppercase}
label select{display:block;width:100%;margin-top:4px;font-size:15px;font-weight:500;letter-spacing:normal;text-transform:none}
.toolbar{align-items:flex-end;margin-bottom:12px}.toolbar label{flex:1 1 165px;min-width:0}
.toolbar label:first-child{flex-grow:1.2}.toolbar label.mode{flex:0 1 130px}
.amber,.labels a:first-child{color:var(--a)}.mint{color:var(--b)}
#stage{position:relative;background:#06090b;overflow:hidden;border-radius:10px;isolation:isolate}
#stage img{display:block;width:100%;height:auto;pointer-events:none}
#stage.split #left,#stage.diff #left{position:absolute;inset:0}
#stage.split #left{clip-path:inset(0 calc(100% - var(--x)) 0 0)}
#stage.diff #left{mix-blend-mode:difference}
#stage.side{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));align-items:center;gap:2px}
#stage.side #left{order:-1}
#handle{position:absolute;top:0;bottom:0;left:var(--x);width:2px;transform:translateX(-1px);background:white;box-shadow:0 0 6px #0009;pointer-events:none}
#handle:before{content:'‹ ›';position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);white-space:nowrap;font:bold 20px/36px system-ui;text-align:center;width:36px;border-radius:50%;background:white;color:#12171c}
#split{position:absolute;inset:0;appearance:none;width:100%;height:100%;margin:0;opacity:0;cursor:ew-resize;touch-action:pan-y}
#split::-webkit-slider-thumb{appearance:none;width:1px;height:100%}
#stage:focus-within{outline:2px solid var(--b);outline-offset:2px}
#stage:not(.split) #split,#stage:not(.split) #handle,[hidden]{display:none!important}
.labels{padding:8px 0;gap:5px;font-size:14px;font-variant-numeric:tabular-nums}
.transport{padding:0 0 12px;gap:8px}.transport input{flex:1;min-width:110px;accent-color:var(--b)}
.transport button,.transport select{padding:6px 12px;font-size:14px}#play{min-width:78px}
output{font-variant-numeric:tabular-nums;font-weight:600}#info{font-size:14px}
#notes{margin-top:12px;border-left:3px solid var(--a);padding:8px 16px;background:var(--panel);white-space:pre-line}
#sources{display:flex;flex-wrap:wrap;gap:8px 18px;font-size:13px;margin-top:12px}
#sheetTitle{margin:30px 0 14px;padding-top:22px;border-top:1px solid var(--line)}
#sheet{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:14px}
.card{display:block;min-width:0;padding:0;overflow:hidden;text-align:left;background:var(--panel)}
.card[aria-current=true]{border-color:var(--b);box-shadow:0 0 0 1px var(--b)}
.card div{display:grid;grid-auto-flow:column;grid-auto-columns:minmax(0,1fr);align-items:center;gap:2px;background:#06090b}
.card img{width:100%;height:auto;display:block}.card span{display:block;padding:9px 12px;font-size:14px}.card small{display:block;padding:0 12px 10px}
#empty,#problem{padding:30px 18px;background:var(--panel);border-radius:8px}
@media(min-width:1000px){#stage:not(.side){width:min(100%,var(--wide,120vh));margin:auto}}
@media(max-width:680px){nav{gap:8px 12px}.toolbar{gap:8px}.toolbar label,.toolbar label.mode{flex:1 1 37%}.toolbar label:first-child{flex-basis:100%}.toolbar select{font-size:14px;padding:8px}.labels{font-size:12px}#stage.side{grid-template-columns:1fr}.transport input{order:6;flex-basis:100%}#sheet{grid-template-columns:1fr}}
</style></head>
<body><header><div><strong>ISOLITH</strong><small>WAVE 14.2 · DX12</small></div><nav id="links"></nav></header>
<main><div class="intro"><h1 id="title">Visual review</h1><p id="description"></p></div>
<p id="empty" hidden>No captures were found. Regenerate this report when capture files are available.</p>
<article id="gallery">
<div class="toolbar">
<label>Case<select id="case"></select></label>
<label class="amber">Left · A<select id="a"></select></label>
<button id="swap" title="Swap sides" aria-label="Swap sides">⇄</button>
<label class="mint">Right · B<select id="b"></select></label>
<label class="mode">Source<select id="source"></select></label>
<label class="mode">Compare<select id="mode"><option value="split">Slider</option><option value="side">Side by side</option><option value="diff">Difference</option></select></label>
</div>
<div id="viewer">
<div class="transport">
<button id="play">Play</button><button id="prev" aria-label="Previous capture">←</button><button id="next" aria-label="Next capture">→</button>
<input id="time" type="range" min="0" step="1" value="0" aria-label="Synchronized capture">
<output id="position" for="time"></output>
<select id="rate" aria-label="Playback speed"><option value="1000">1 / s</option><option value="500" selected>2 / s</option><option value="250">4 / s</option><option value="125">8 / s</option></select>
</div>
<div id="stage" class="split" style="--x:50%">
<img id="right" alt="Right capture"><img id="left" alt="Left capture">
<div id="handle"></div><input id="split" type="range" min="0" max="100" step=".1" value="50" aria-label="Move comparison divider">
</div>
<div class="labels"><a id="rawA" target="_blank" rel="noopener"></a><a id="rawB" target="_blank" rel="noopener"></a></div>
<div class="row"><p id="info"></p><span id="status" role="status" class="meta"></span></div>
</div>
<p id="problem" hidden></p>
<div id="notes" hidden></div>
<div id="sources"></div>
<div class="row" id="sheetTitle"><h2>Contact sheet</h2><span class="meta" id="count"></span></div>
<div id="sheet"></div>
</article></main>
<footer><span>Open either capture label for the original PNG. Contact sheets follow the selected pair.</span><a href="#title">Back to comparison ↑</a></footer>
<script id="data" type="application/json">__MANIFEST__</script>
<script>
'use strict';
const byId=id=>document.getElementById(id);
const {runs,cases,events,stages,grass,windows,links,notes}=JSON.parse(byId('data').textContent);
const keys=Object.keys(runs);
const matrix={grassMatrix:grass,windows};
const pick=byId('case'), A=byId('a'), B=byId('b'), source=byId('source'), mode=byId('mode');
const timeline=byId('time'), stage=byId('stage'), sheet=byId('sheet');
let frames=[], playing=false, timer=0, generation=0, selected=null;
function link(container,title,url){
    const tag=document.createElement('a');
    tag.textContent=title;
    tag.href=url;
    container.append(tag);
}
function available(name){
    return keys.filter(k=>matrix[name]?.includes(runs[k].case) || runs[k].case===name);
}
function label(key){
    const r=runs[key];
    return 'Wave '+r.version+(matrix[pick.value]?' · '+cases[r.case][1]:'');
}
function fill(select, options, value){
    select.replaceChildren(...options.map(([k,text])=>new Option(text,k)));
    if(options.some(([k])=>k===value)) select.value=value;
    select.disabled=options.length<2;
}
function firstAvailable(list, preferred, fallback){
    return preferred.find(k=>list.includes(k)) || fallback;
}
function chooseCase(){
    const name=pick.value, list=available(name);
    if(name==='clayRelease') list.unshift('14/clay','141/clay');
    const [,title,description]=cases[name];
    byId('title').textContent=title;
    byId('description').textContent=description;
    const left=firstAvailable(list,['14/grass','14/windowLaunch','14/'+name],list[0]);
    const right=firstAvailable(list.filter(k=>k!==left),['142/clayRelease','142/auto','141/auto','142/windowLaunch','141/windowLaunch','142/'+name,'141/'+name],list.at(-1));
    const options=list.map(k=>[k,label(k)]);
    fill(A,options,left);
    fill(B,options,right);
    choosePair(true);
}
function commonKeys(kind){
    const a=runs[A.value].shots,b=runs[B.value].shots;
    return Object.keys(a).filter(k=>a[k][kind] && b[k]?.[kind]).sort((x,y)=>a[x].n-a[y].n);
}
function choosePair(reset=false){
    pause();
    const live=pick.value.startsWith('window');
    const order=live || pick.value==='fieldUI'?['ui','scene']:['scene','ui'];
    const types=order.filter(v=>commonKeys(v).length).map(v=>[v,v==='ui'?'Editor UI':'Scene']);
    fill(source,types,reset?'':source.value);
    const captions=byId('sources');
    captions.replaceChildren();
    for(const key of new Set([A.value,B.value])){
        const block=document.createElement('nav');
        block.textContent=key;
        for(const [name,url] of Object.entries(runs[key].links)) link(block,name,url);
        if(!runs[key].links['ok.json'] && !runs[key].links['summary.json']) block.append(' · No completion receipt');
        captions.append(block);
    }
    buildSheet(reset);
}
function details(key){
    const name=pick.value;
    const n=runs[A.value].shots[key].n;
    if(name==='windowChoose') return 'Snapshot '+n;
    if(name.startsWith('window')) return stages[key] || 'Snapshot '+n;
    if(name==='edit') return events[key] || key;
    if(name==='sequence'){
        const phase=n<=100?'Warm-up':n<125?'Acceleration':n<317?'Flight':n<341?'Braking':'Recovery';
        return phase+' · Frame '+n;
    }
    return 'Frame '+n;
}
function paragraphs(value,key){
    if(typeof value==='string') return [value];
    if(Array.isArray(value)) return value.filter(v=>typeof v==='string');
    if(!value || typeof value!=='object') return [];
    return [...paragraphs(value.summary),...paragraphs(value.frames?.[key])];
}
function annotate(key){
    const ids=new Set([pick.value,runs[A.value].case,runs[B.value].case,A.value,B.value]);
    const lines=new Set([...ids].flatMap(k=>paragraphs(notes[k],key)));
    byId('notes').textContent=[...lines].join('\n');
    byId('notes').hidden=!lines.size;
}
function pair(key){
    return [A.value,B.value].map(k=>{
        const item=runs[k].shots[key];
        const [url,w,h]=item[source.value];
        return {url,w,h,n:item.n,text:label(k)+' · '+(runs[k].case.startsWith('window')?'Snapshot ':'Frame ')+item.n+' · '+w+' × '+h};
    });
}
function buildSheet(reset){
    pause();
    generation++;
    const prior=frames[Number(timeline.value)];
    frames=source.value?commonKeys(source.value):[];
    sheet.replaceChildren();
    selected=null;
    const count=frames.length;
    byId('viewer').hidden=byId('sheetTitle').hidden=!count;
    byId('problem').hidden=!!count;
    if(!count){
        byId('problem').textContent='No shared capture numbers or event labels for this pair. Choose a different run on either side.';
        annotate('');
        return;
    }
    const a=runs[A.value].shots,b=runs[B.value].shots;
    const total=new Set([...Object.keys(a),...Object.keys(b)].filter(k=>a[k]?.[source.value] || b[k]?.[source.value])).size;
    byId('count').textContent=A.value===B.value?count+' captures':count+' paired captures · '+(total-count)+' unmatched';
    for(const id of ['time','prev','next','play','rate']) byId(id).disabled=count<2;
    timeline.max=count-1;
    frames.forEach((key,i)=>{
        const card=document.createElement('button');
        card.className='card';
        const images=document.createElement('div'), caption=document.createElement('span');
        const shots=pair(key);
        for(const shot of A.value===B.value?shots.slice(0,1):shots){
            const image=new Image();
            image.loading='lazy';
            image.alt=shot.text;
            image.width=shot.w; image.height=shot.h;
            image.src=shot.url;
            images.append(image);
        }
        caption.textContent=details(key);
        card.append(images,caption);
        if(a[key].n!==b[key].n){
            const extra=document.createElement('small');
            extra.textContent='Frame '+a[key].n+' / '+b[key].n;
            card.append(extra);
        }
        card.onclick=()=>{
            pause();
            show(i);
            byId('title').scrollIntoView({block:'start'});
        };
        sheet.append(card);
    });
    let pos=reset?-1:frames.indexOf(prior);
    if(pos<0) pos=pick.value==='sequence'?Math.max(0,frames.findIndex(k=>a[k].n>=120)):
                   pick.value.startsWith('window')?Math.max(0,frames.indexOf('1')):
                   pick.value==='edit' || pick.value==='clay'?0:count-1;
    show(pos);
}
function pause(){
    playing=false;
    clearTimeout(timer);
    byId('play').textContent='Play';
}
async function load(shot,id){
    const image=new Image();
    image.id=id;
    image.alt=shot.text;
    image.src=shot.url;
    await image.decode();
    return image;
}
async function show(i){
    const token=++generation;
    const key=frames[i], [a,b]=pair(key);
    timeline.value=i;
    byId('status').textContent='Loading pair…';
    try{
        const images=await Promise.all([load(a,'left'),load(b,'right')]);
        if(token!==generation) return;
        byId('left').replaceWith(images[0]);
        byId('right').replaceWith(images[1]);
    }catch(error){
        if(token!==generation) return;
        pause();
        stage.hidden=true;
        byId('status').textContent='Capture unavailable or unreadable.';
        byId('rawA').textContent=byId('rawB').textContent=byId('position').textContent=byId('info').textContent='';
        return;
    }
    stage.hidden=false;
    const match=a.w===b.w && a.h===b.h;
    const single=A.value===B.value;
    stage.className=single?'single':match?mode.value:'side';
    byId('left').hidden=single;
    mode.disabled=single || !match;
    stage.style.setProperty('--wide','max(640px, calc((100vh - 370px) * '+(b.w/b.h)+'))');
    for(const [id,shot] of [['rawA',a],['rawB',b]]){
        byId(id).textContent=shot.text+' ↗';
        byId(id).href=shot.url;
    }
    byId('rawB').hidden=single;
    byId('position').textContent=(i+1)+' / '+frames.length;
    byId('info').textContent=details(key);
    byId('status').textContent=single?'Single run':!match?'Different image sizes · shown separately':
        mode.value==='diff'?'Absolute RGB difference · black indicates equal values':
        mode.value==='split'?'Drag the divider to compare':'A and B in reading order';
    if(selected) selected.removeAttribute('aria-current');
    selected=sheet.children[i];
    selected.setAttribute('aria-current','true');
    annotate(key);
    if(playing) timer=setTimeout(()=>advance(1),Number(byId('rate').value));
}
function advance(delta){
    const n=frames.length;
    if(n) show((Number(timeline.value)+delta+n)%n);
}
function init(){
    for(const [title,url] of Object.entries(links)) link(byId('links'),title,url);
    if(!keys.length){
        byId('empty').hidden=false;
        byId('gallery').hidden=true;
        return;
    }
    const groups={};
    for(const [id,[group,title]] of Object.entries(cases)){
        const list=available(id);
        if(!list.length || (matrix[id] && list.length<2)) continue;
        if(!groups[group]){
            const opt=document.createElement('optgroup');
            opt.label=group;
            groups[group]=opt;
            pick.append(opt);
        }
        groups[group].append(new Option(title,id));
    }
    pick.onchange=chooseCase;
    A.onchange=B.onchange=()=>choosePair();
    byId('swap').onclick=()=>{
        [A.value,B.value]=[B.value,A.value];
        choosePair();
    };
    source.onchange=()=>buildSheet(false);
    mode.onchange=()=>{ pause(); show(Number(timeline.value)); };
    byId('split').oninput=e=>stage.style.setProperty('--x',e.target.value+'%');
    timeline.oninput=()=>{ pause(); show(Number(timeline.value)); };
    byId('prev').onclick=()=>{ pause(); advance(-1); };
    byId('next').onclick=()=>{ pause(); advance(1); };
    byId('play').onclick=()=>{
        if(playing){ pause(); return; }
        playing=true;
        byId('play').textContent='Pause';
        advance(1);
    };
    document.addEventListener('visibilitychange',()=>{ if(document.hidden) pause(); });
    chooseCase();
}
init();
</script></body></html>'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--output", type=Path, default=Path("index.html"),
                        help="Output file, relative to the reports directory")
    args = parser.parse_args()
    root = args.reports.resolve()
    if not root.is_dir():
        parser.error("Provide the existing reports directory")
    output = (root / args.output).resolve()
    if output.suffix.lower() != ".html":
        parser.error("Choose an .html output file")
    generate(root, output)
