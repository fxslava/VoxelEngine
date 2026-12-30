"""Build the single matched comparison without resampling any editor pixels."""
from w152_stats import reports, images
from PIL import Image

case='grazing-review-auto-final-visual'
frames=images(reports/case)
paths=[]
for key in ('accepted','projected','statistical'):
    path=case+'/'+frames[key]
    with Image.open(reports/path) as im:
        assert im.size==(1920,1080)
        im.verify()
    paths.append(path)
page="""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ISOLITH · Meadow in grazing light</title>
<style>
:root{color-scheme:dark;--ink:#f0f4ee;--dim:#aec0be;--line:#405050;--green:#c2eb8c}
*{box-sizing:border-box}
body{margin:0;background:#101718;color:var(--ink);font:15px/1.48 "Segoe UI",system-ui,sans-serif}
main{max-width:1580px;margin:auto;padding:24px clamp(14px,3vw,42px)}
header,nav,footer{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1{font-size:clamp(24px,3vw,42px);letter-spacing:-.04em;margin:5px 0}
a{color:var(--green);text-underline-offset:4px}
p{margin:5px 0 16px;color:var(--dim)}
small{font:600 12px Consolas,monospace;letter-spacing:.12em;color:var(--green)}
button{background:#1b2728;color:inherit;font:inherit;padding:8px 14px;border:1px solid var(--line);border-radius:7px;cursor:pointer}
button[aria-pressed=true]{background:var(--green);color:#142217;border-color:transparent}
#frame{margin:14px 0;position:relative;width:100%;aspect-ratio:16/9;isolation:isolate;overflow:hidden;border-radius:9px;background:#182324;--split:45%;cursor:ew-resize;touch-action:pan-y}
img{position:absolute;inset:0;width:100%;pointer-events:none}
#left{clip-path:inset(0 calc(100% - var(--split)) 0 0)}
#bar{position:absolute;left:var(--split);height:100%;border-left:2px solid white;filter:drop-shadow(0 0 3px #111)}
#bar:after{content:'↔';position:absolute;top:50%;transform:translate(-50%,-50%);padding:.22em .45em;color:#142217;border-radius:50%;background:white;font-size:20px}
b{position:absolute;top:12px;padding:6px 10px;font-size:13px;background:#101718dc;border-radius:6px}
#base{left:12px} #target{right:12px;color:var(--green)}
input{width:100%;accent-color:var(--green);margin:0 0 12px}
footer{border-top:1px solid var(--line);padding-top:13px;color:var(--dim)}
</style><main>
<header><small>ISOLITH &nbsp; / &nbsp; WAVE 15.3 &nbsp; / &nbsp; 01</small><nav><a href="lighting.html">02 &nbsp; Directional response</a><a href="film-auto-release-visual/flight.mp4">03 &nbsp; Round trip</a></nav></header>
<h1>Meadow in grazing light</h1>
<p>Drag the divider over the slope. Look for exposed soil, changes in canopy texture and the visibility of stone relief. All three captures use the same camera and light with geometry hidden.</p>
<nav><span>Compare Wave 15.2 Automatic with</span><div><button id="project" aria-pressed="false">Baked clusters</button> <button id="vista" aria-pressed="true">Statistical Vista</button></div></nav>
<div id="frame"><img id="right" alt="Statistical Vista" src="@2"><img id="left" alt="Wave 15.2 Automatic" src="@0"><div id="bar"></div><b id="base">Wave 15.2</b><b id="target">Statistical Vista</b></div>
<input id="slide" type="range" min="0" max="100" value="45" aria-label="Divider position">
<footer><span>Mountain · 1920 × 1080 · 17° solar elevation · 225° azimuth · 0.65 EV</span><nav><a href="@0">Wave 15.2</a><a href="@1">Baked</a><a href="@2">Statistical</a></nav></footer>
</main>
<script>
const get=id=>document.getElementById(id), box=get('frame'), slide=get('slide');
function change(value) {
  slide.value=value;
  box.style.setProperty('--split',slide.value+'%');
  get('base').hidden=slide.value<18;
  get('target').hidden=slide.value>77;
}
function drag(e){const r=box.getBoundingClientRect();change((e.clientX-r.left)*100/r.width)}
box.onpointerdown=e=>{box.setPointerCapture(e.pointerId);drag(e)};
box.onpointermove=e=>{if(box.hasPointerCapture(e.pointerId))drag(e)};
slide.oninput=()=>change(slide.value);
for(const id of ['project','vista']) get(id).onclick=()=>{
  get('right').src=id==='vista'?'@2':'@1';
  get('target').textContent=get('right').alt=get(id).textContent;
  for(const key of ['project','vista'])get(key).setAttribute('aria-pressed',String(key===id));
};
</script></html>"""
for i,path in enumerate(paths):
    page=page.replace('@'+str(i),path)
(reports/'material.html').write_text(page,encoding='utf8')
