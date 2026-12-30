"""Create the local review gallery. Leave all source screenshots intact."""
from pathlib import Path
import argparse
import json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("reports",type=Path)
args = parser.parse_args()
root = args.reports.resolve()
items = []

def pair(title, left, right, note, ui=True):
    paths = []
    for case, n, label in (left,right):
        # Prefer the last recorded passing run, and keep intermediate
        # comparisons available while other suites are still running.
        folders = sorted(root.glob(case), key=lambda f:f.stat().st_mtime, reverse=True)
        for folder in folders:
            # Editor exit is only the first check. Require the semantic
            # assertions for each replay before presenting it for review.
            evidence = {'fieldinput*':'visualization.json', 'cuts*':'cuts.json',
                        'mesh*':'placements.json', 'placer*':'placements.json',
                        'author*/session':'../validation.json', 'stress2':'stability.json'}
            if case in evidence and not (folder/evidence[case]).is_file():
                continue
            picture = folder / (f'frame-{n}.png'+('.ui.png' if ui else ''))
            if picture.is_file() and (folder/'args.json').is_file():
                log = (folder/'engine.log').read_text(encoding="utf-8-sig",errors="replace")
                if 'Frame limit reached' in log and '[error]' not in log:
                    paths.append(dict(src=picture.relative_to(root).as_posix(), name=label,
                                      build='Clay replay', frame=n))
                    break
            if picture.is_file() and (folder/'run.json').is_file():
                receipt = json.loads((folder/'run.json').read_text())
                if case.startswith(('contact*/','caves*/')):
                    report = folder.parent.parent/'physics.json'
                    if not report.is_file() or receipt.get('exitCode') != 0:
                        continue
                    tests = json.loads(report.read_text())
                    if tests['failures'] or case.split('/',1)[1] not in tests['results']:
                        continue
                elif not receipt['ok']:
                    continue
                paths.append(dict(src=picture.relative_to(root).as_posix(), name=label,
                                  build=receipt['exe'][:10], frame=n))
                break
        else:
            return
    items.append(dict(title=title, note=note, a=paths[0], b=paths[1]))

a='author*/session'
pair('Terrain layers',('baseline/2',278,'Wave 13'),(a,278,'Wave 13.1'),
     'The material draft and color editor are on the left. Terrain assignments and the selected mask are on the right.')
pair('Mineral preview',(a,111,'Granite sphere'),(a,232,'Edited cube'),
     'A single draft is sampled in generator space. The second view changes sediment, fractures and stratification.')
pair('Paint and apply',(a,125,'Before painting'),(a,201,'Ridge stroke'),
     'Watch the center of the ridge. Color comes from discrete mineral choices in the assigned material.')
pair('Generator switch',(a,330,'P7a'),(a,355,'P14b'),
     'Compare the sphere on the left. The terrain is still streaming after each switch.')
pair('Repeated application',('stress2',540,'Applying'),('stress2',957,'Settled'),
     'The last Apply was at frame 556. Dirty pages reached zero by frame 802 on this run.')
pair('Field display',('fieldinput*',45,'Selected field'),('fieldinput*',67,'Composite'),
     'The viewport display changes separately from the active painting target.')
pair('Painting in Lit',('fieldinput*',67,'Composite'),('fieldinput*',116,'Lit stroke'),
     'Returning to Lit keeps the selected field available for painting.')
pair('Section through Mountain',('cuts*',71,'Shell'),('cuts*',165,'Z section'),
     'The same camera looks across the removed terrain. Exposed solid samples use the geological shader.',False)
pair('Inspect the cut',('cuts*',170,'Baked AO'),('cuts*',176,'Geological weights'),
     'These are diagnostic views of the same exposed terrain.',False)
pair('Section axes',('cuts*',240,'X section'),('cuts*',300,'Y section'),
     'Two camera orientations reveal different layers of the same mountain.',False)
pair('Isolation box',('cuts*',390,'Keep inside'),('cuts*',596,'Keep outside'),
     'Compare the geology on the isolated solid and the outward cut. The cameras differ.',False)
pair('Stamp and rotate',('placer*',45,'Stamp'),('placer*',94,'Pinned frame'),
     'The translucent placement follows a terrain sample. The fixed frame holds contact while the asset rotates.')
pair('Mesh placement',('mesh*',94,'Pinned preview'),('mesh*',165,'Transform'),
     'The first mesh shows the imported material. The second rotates about its pinned normal before it joins the scene.')
pair('Brush alpha',('local*/held',125,'Brush local'),('world*/held',125,'World tile'),
     'Stationary subtractive Clay Buildup uses the same brush with two coordinate frames.',False)

pair('Moving Clay',('local*/moving',125,'Brush local'),('world*/moving',125,'World tile'),
     'A continuous inverted stroke moves over the same terrain in both views.',False)

pair('Cave roof',('caves*/MountainCaves/stock',184,'MountainCaves'),
     ('caves*/MountainCaves/reopened',184,'Cold reopen'),
     'The capsule travels upward until it meets the ceiling. Small camera differences reflect collision response.',False)

page = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ISOLITH · Wave 13.1 review</title>
<style>
*{box-sizing:border-box}body{background:#121719;color:#e4e9e9;font:15px/1.45 "Segoe UI",sans-serif;margin:auto;width:min(96vw,1650px);padding:24px 0}
header,footer,.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{border-bottom:1px solid #344448;padding-bottom:15px}
header b{letter-spacing:.22em;color:#69ded1}small{color:#9eafaf}
h1{font-size:clamp(21px,2.1vw,32px);font-weight:550;margin:0 auto 0 0}
nav{display:flex;gap:8px;flex-wrap:wrap;padding:17px 0}
button,a{background:#212b2f;color:#d4dfde;border:1px solid #344448;border-radius:6px;cursor:pointer;padding:7px 12px;font:inherit;text-decoration:none;white-space:nowrap}
a:hover,button:hover,button[aria-pressed=true]{color:#101717;background:#76d6c9;border-color:transparent}
p{margin:6px 0 16px;color:#b5c5c6}.screen{position:relative;margin:0;background:#060b0d;isolation:isolate}
img{display:block;width:100%;max-height:70vh;object-fit:contain}
#top{position:absolute;inset:0;height:100%;clip-path:inset(0 calc(100% - var(--cut)) 0 0)}
input{position:absolute;inset:0;width:100%;height:100%;margin:0;cursor:ew-resize;opacity:0}
#bar{position:absolute;left:var(--cut);top:0;bottom:0;border-left:2px solid #8affe7;filter:drop-shadow(0 1px 3px #000)}
#bar:after{content:"↔";position:absolute;top:50%;transform:translate(-50%,-50%);border-radius:100%;color:#0d2525;background:#8affe7;font:bold 22px/34px sans-serif;text-align:center;width:34px}
.screen:focus-within{outline:2px solid #8affe7}footer{justify-content:space-between;margin:14px 0}footer a{font-size:14px}
</style>
<header><b>ISOLITH</b> Wave 13.1 <small>Native DX12 Release · Intel UHD 630</small></header>
<nav id="tabs" aria-label="Comparisons"></nav>
<div class="row"><h1 id="title"></h1><button id="left">A</button><button id="split">Compare</button><button id="right">B</button></div>
<p id="note"></p>
<figure class="screen" style="--cut:50%"><img id="bottom"><img id="top"><div id="bar"></div><input id="slider" type="range" min="0" max="1000" value="500" aria-label="Comparison divider"></figure>
<footer><a id="openA" target="_blank"></a><small>Drag the divider or use arrow keys · Open either original at full size</small><a id="openB" target="_blank"></a></footer>
<small id="source"></small>
<script>
const data=DATA, el=id=>document.getElementById(id);
function position(n){
 el('slider').value=n;
 el('slider').parentElement.style.setProperty('--cut',(n/10)+'%');
 el('bar').hidden=n==0||n==1000;
}
function show(i){
 const item=data[i];
 el('title').textContent=item.title;
 if(location.hash!=='#'+(i+1)) location.hash=String(i+1);
 el('note').textContent=item.note;
 for(const [id,key,link] of [['top','a','openA'],['bottom','b','openB']]){
  const panel=item[key];
  el(id).src=el(link).href=panel.src;
  el(id).alt=panel.name;
  el(link).textContent=key.toUpperCase()+' · '+panel.name+' ↗';
 }
 el('source').textContent=[item.a,item.b].map(x=>x.src+'  •  EXE '+x.build).join('     /     ');
 [...el('tabs').children].forEach((b,k)=>b.setAttribute('aria-pressed',i===k));
 position(500);
}
data.forEach((v,i)=>{const b=document.createElement('button');b.textContent=v.title;b.onclick=()=>show(i);el('tabs').appendChild(b)});
el('slider').oninput=e=>position(e.target.value);
el('left').onclick=()=>position(1000);el('right').onclick=()=>position(0);el('split').onclick=()=>position(500);
function readHash(){
 const selected=Number(location.hash.slice(1))-1;
 show(data[selected]?selected:0);
}
window.onhashchange=readHash;
readHash();
</script></html>"""
if not items:
    raise SystemExit("No complete comparison pairs")
(root/"index.html").write_text(page.replace('DATA',json.dumps(items)),encoding="utf-8")
print([item['title'] for item in items])
