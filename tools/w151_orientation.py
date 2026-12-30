"""Build a self-contained, lossless Understory comparison from w151_stall captures.

Run python -B tools/w151_orientation.py from the integration tree. Rerun after
pending captures finish. Only the slot's orientation.html is written.
"""
import base64
import json
from pathlib import Path

SLOT = Path(__file__).resolve().parents[2]
VIEWS = {76: "Floor", 131: "Wall", 186: "Ceiling"}
PAIRS = {
    "Scene": ("pre", "final"),
    "Preset": ("pre", "post-fixed"),
    "Normals": ("pre-normals", "post-normals"),
    "Blades": ("pre-blades", "post-blades"),
    "Diagnostics": ("diag-blades", "depth-blades"),
}


def capture(key, frame):
    phase, _, mode = key.partition("-")
    run = f"{phase}-151-on-views" + (f"-{mode}" if mode else "") + "-capture"
    name = f"{run}/frame-{frame}.png"
    try:
        data = (SLOT / "reports" / name).read_bytes()
    except (FileNotFoundError, PermissionError):
        data = b""
    # The replay may still be writing the file.
    if data.startswith(b"\x89PNG\r\n\x1a\n") and data.endswith(b"IEND\xaeB`\x82"):
        return dict(name=name, src="data:image/png;base64," + base64.b64encode(data).decode("ascii"))
    print("Pending", name)
    return dict(name=name)


PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Understory · Surface orientation | ISOLITH 15.1.1</title>
<style>
* {box-sizing:border-box}
:root {color-scheme:dark;--ink:#f2f3ea;--dim:#b3bbbe;--edge:#364041;--accent:#cdf09c;--split:50%}
body {margin:0;background:#101516;color:var(--ink);font:15px/1.48 "Segoe UI",system-ui,sans-serif}
main {max-width:1720px;margin:auto;padding:22px clamp(14px,3vw,50px) 48px}
header,nav,.row,.group,.bar,summary,.keys {display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,nav,.row,.bar,summary {justify-content:space-between}
header {padding-bottom:15px;border-bottom:1px solid var(--edge)}
small,.meta,kbd {font:12px/1.5 Consolas,monospace;color:var(--dim)}
.mark {letter-spacing:.2em;font-size:12px;color:var(--accent);font-weight:700}
h1 {font-size:clamp(25px,3vw,39px);letter-spacing:-.04em;line-height:1.1;font-weight:550;margin:20px 0}
h1 span {font-weight:350;color:var(--dim)}
button,a {color:inherit;font:inherit;cursor:pointer}
button {border:1px solid transparent;border-radius:6px;background:none;padding:7px 13px}
button:hover {background:#303a3b}
button[aria-pressed=true] {background:var(--accent);color:#192311;font-weight:600}
button:focus-visible,summary:focus-visible,a:focus-visible,input:focus-visible {outline:3px solid #fbbc74;outline-offset:3px}
.group {background:#1b2324;gap:2px;border:1px solid #30393a;border-radius:9px;padding:3px}
#poses button {display:flex;gap:12px;align-items:center;padding:6px 15px}
#poses span {font:12px Consolas,monospace;opacity:.77}
#poses button[aria-pressed=true] {background:#eef0e6}
#stage {display:grid;grid-template-columns:1fr 1fr;gap:10px;position:relative;margin:12px 0}
.panel {position:relative;overflow:hidden;border-radius:9px;aspect-ratio:16/9;background:#1b2324}
.panel img {display:block;height:100%;width:100%;object-fit:contain;user-select:none}
.label {position:absolute;top:12px;padding:6px 12px;background:#0a1011ed;border:1px solid #ffffff35;border-radius:5px;font:600 13px "Segoe UI",sans-serif}
#left .label {left:12px}
#right .label {right:12px;color:var(--accent)}
#stage.wipe {display:block;width:min(100%,max(720px,112vh));margin:12px auto;overflow:hidden;border-radius:9px}
.wipe #left {position:absolute;inset:0;z-index:1;clip-path:inset(0 calc(100% - var(--split)) 0 0)}
#slide {position:absolute;inset:0;width:100%;height:100%;margin:0;opacity:0;z-index:3;cursor:ew-resize;touch-action:pan-y}
#rail {position:absolute;z-index:2;top:0;bottom:0;left:var(--split);width:2px;background:white;box-shadow:0 0 6px #000}
#rail:before {content:"↔";position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);background:white;color:black;border-radius:50%;padding:5px 9px;font-weight:bold}
#slide:focus-visible + #rail {outline:3px solid var(--accent)}
#stage:not(.wipe) #rail,#stage:not(.wipe) #slide,[hidden] {display:none!important}
.pending {display:grid;align-items:center;justify-content:center;position:absolute;inset:0;color:var(--dim)}
.bar {margin-top:14px}
.bar button {font-size:13px;padding:4px 10px}
#guide {border-top:1px solid var(--edge);padding:15px 0;color:#d2dbd9}
#guide p {margin:0 0 8px}
.keys {column-gap:22px;font-size:14px}
.keys span:before {content:"";display:inline-block;background:var(--swatch);width:11px;height:11px;border-radius:50%;margin-right:7px}
details {border-top:1px solid var(--edge);padding-top:12px;color:var(--dim)}
summary {cursor:pointer;font-size:14px}
summary:after {content:"+"}
details[open] summary:after {content:"−"}
#files {display:grid;gap:5px;padding:12px 0;overflow-wrap:anywhere}
a {color:var(--accent);text-underline-offset:3px}
footer {font-size:13px;color:var(--dim);margin-top:15px}
@media(max-width:800px){
#stage {grid-template-columns:1fr}
button,#poses button {padding:7px 9px;font-size:14px}
#poses button {gap:5px}
#poses span {font-size:11px}
header {gap:4px}
.label {top:6px;font-size:12px}
}
</style>
<main>
<header><strong class="mark">ISOLITH &nbsp;/&nbsp; 15.1.1</strong><small id="status"></small></header>
<h1>Surface orientation <span> / Understory</span></h1>
<nav aria-label="Capture selection">
<div class="group" id="poses" role="group" aria-label="Surface"></div>
<div class="group" id="modes" role="group" aria-label="Render mode"></div>
</nav>
<div class="bar">
<span class="meta" id="view" role="status"></span>
<div class="group" role="group" aria-label="Compare images">
<button id="pair">Side by side</button><button id="wipe">Wipe</button>
</div>
</div>
<div id="stage">
<div id="left" class="panel"><img draggable="false" alt=""><div class="pending"></div><span class="label"></span></div>
<div id="right" class="panel"><img draggable="false" alt=""><div class="pending"></div><span class="label"></span></div>
<input id="slide" type="range" min="0" max="100" value="50" aria-label="Left image percentage">
<div id="rail"></div>
</div>
<section id="guide" aria-label="How to read these captures"></section>
<details><summary>Source frames · save original PNGs</summary><div id="files" class="meta"></div></details>
<footer>Use 1, 2, 3 for floor, wall and ceiling. Press W to switch layouts. In wipe view, drag the divider or focus it and use the arrow keys.</footer>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const el=id=>document.getElementById(id);
const {poses,modes,images}=JSON.parse(el("data").textContent);
el("data").remove();
const all=Object.values(images);
el("status").textContent=all.filter(i=>i.src).length+" / "+all.length+" PNGs embedded  ·  OFFLINE";
const notes={
  Scene:`<p><strong>Unchanged distribution.</strong> The scene bytes, authored slopes and poses match. Compare occlusion against the original ceiling. The Preset tab also narrows the ShortGrass slope interval.</p>`,
  Preset:`<p><strong>Full distribution.</strong> Both cameras match. ShortGrass changes from 55–125° to 0–55° in the later scene. Use Blades to isolate the rendering change with the same slope limits.</p>`,
  Normals:`<p><strong>Outward normals.</strong> Both runs enable only built-in grass at 0–180° with weight 1. Each line follows the surface normal for 0.52 m. The earlier view runs from cyan at the root to yellow at the tip. In the later view, brighter tips show the signed vertical component of the normal.</p>
  <div class="keys"><span style="--swatch:#49ec74">Green · up, nᵧ &gt; 0.5</span><span style="--swatch:#ffce3b">Yellow · side, −0.5 ≤ nᵧ ≤ 0.5</span><span style="--swatch:#ff506f">Red · down, nᵧ &lt; −0.5</span></div>`,
  Blades:`<p><strong>Built-in grass only.</strong> Both runs keep the original 0–52° slope range. No mesh layers are enabled. Check the ceiling for blades visible through the rock, then open Diagnostics to inspect depth.</p>`,
  Diagnostics:`<p><strong>Ceiling probes.</strong> Both images instrument the earlier blade path. The left marks root height. The right marks fragments that passed the old pixel shader even though their interpolated clip-space w puts them behind the terrain.</p>
  <div class="keys"><span style="--swatch:cyan">Cyan · root Y &gt; 24 m</span><span style="--swatch:magenta">Magenta · behind terrain</span></div>`
};
let frame="186",mode="Scene",wipe=false;
function controls(id,values,select){
  for(const [key,title] of Object.entries(values)){
    const b=document.createElement("button");
    b.dataset.key=key; b.textContent=title;
    if(id==="poses"){
      const span=document.createElement("span");span.textContent=key;b.append(span);
    }
    b.onclick=()=>{select(key);show()};
    el(id).append(b);
  }
}
function pose(k){frame=k;if(mode==="Diagnostics" && k!=="186")mode="Blades"}
controls("poses",poses,pose);
controls("modes",Object.fromEntries(Object.keys(modes).map(k=>[k,k])),k=>{
  mode=k;if(k==="Diagnostics")frame="186";
});
function layout(value){
  wipe=value;
  el("stage").classList.toggle("wipe",wipe);
  el("wipe").setAttribute("aria-pressed",wipe);
  el("pair").setAttribute("aria-pressed",!wipe);
}
function show(){
  for(const [id,key] of [["poses",frame],["modes",mode]]){
    for(const b of el(id).children)b.setAttribute("aria-pressed",b.dataset.key===key);
  }
  const labels=mode==="Diagnostics"?["Root height","Fragment depth"]:["Before · 15.1","After · 15.1.1"];
  const pair=modes[mode].map(key=>images[key+frame]);
  el("files").replaceChildren();
  pair.forEach(({name,src},i)=>{
    const panel=el(i?"right":"left"),img=panel.querySelector("img"),wait=panel.querySelector(".pending");
    panel.querySelector(".label").textContent=labels[i];
    img.alt=poses[frame]+" · "+mode+" · "+labels[i];
    img.hidden=!src;wait.hidden=!!src;wait.textContent="Capture pending";
    const file=document.createElement(src?"a":"span");
    file.textContent=name+(src?"":" (pending)");
    if(src){img.src=src;file.href=src;file.download=name.replace("/","-")}
    else img.removeAttribute("src");
    el("files").append(file);
  });
  el("view").textContent=poses[frame]+"  /  Frame "+frame+"  /  "+mode;
  el("guide").innerHTML=notes[mode];
  el("wipe").disabled=pair.some(i=>!i.src);
  layout(wipe&&!el("wipe").disabled);
}
el("pair").onclick=()=>layout(false);
el("wipe").onclick=()=>layout(true);
el("slide").oninput=e=>el("stage").style.setProperty("--split",e.target.value+"%");
document.addEventListener("keydown",e=>{
  if(e.altKey||e.ctrlKey||e.metaKey||e.repeat)return;
  if(e.key.toLowerCase()==="w"&&!el("wipe").disabled)layout(!wipe);
  if(/^[123]$/.test(e.key)){pose(Object.keys(poses)[Number(e.key)-1]);show()}
});
show();
</script>
</html>"""


def main():
    images = {key + str(frame): capture(key, frame)
              for mode, pair in PAIRS.items() for key in pair
              for frame in VIEWS if mode != "Diagnostics" or frame == 186}
    payload = dict(poses=VIEWS, modes=PAIRS, images=images)
    target = SLOT / "orientation.html"
    before, after = PAGE.split("__DATA__")
    with target.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(before)
        json.dump(payload, stream, separators=(",", ":"))
        stream.write(after)
    print(target, sum("src" in entry for entry in images.values()), "/", len(images), "embedded")


if __name__ == "__main__":
    main()
