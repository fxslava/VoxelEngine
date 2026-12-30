"""Build the offline density review from integration: python tools/w152_matrix.py final"""
import argparse
import json
import math
import re
from pathlib import Path


DENSITIES = (0, 10, 25, 50, 75, 100)
POSITIONS = dict(near=42, mid=68, far=116, vista=217)
CHANNELS = ('albedo', 'coverage', 'lit', 'world', 'linear')


def collect(reports, suffix):
    """Validate the whole survey before replacing the review page."""
    if not re.fullmatch(r'[A-Za-z0-9_-]+', suffix):
        raise ValueError('Expected a survey suffix such as final or single-final')
    rows = []
    for density in DENSITIES:
        oblique=suffix.startswith('raking')
        shared=oblique or suffix.startswith('vertical')
        folder = reports / (suffix+'-visual' if shared else f'survey-{density}-{suffix}-visual')
        filename_json = f'surveyx{density}.json' if shared else 'survey.json'
        doc = json.loads((folder / filename_json).read_text(encoding='utf-8-sig'))
        receipt = folder / 'run.json'
        run = json.loads(receipt.read_text(encoding='utf-8-sig')) if receipt.exists() else {}
        settings = run.get('settings', {})
        positions=dict(zip(POSITIONS,(13,37,85,186))) if oblique else POSITIONS
        for pos, y in positions.items():
            entry = doc[pos]
            for key in ('albedo', 'lit', 'display'):
                if len(entry[key]) != 3 or not all(map(math.isfinite, entry[key])):
                    raise ValueError(f'Invalid {key} RGB in {folder.name} {pos}')
            for key in ('coverage', 'geometry', 'valid', 'exposed', 'albedoDelta', 'litDelta', 'samples', 'cells'):
                if not math.isfinite(entry[key]):
                    raise ValueError(f'Invalid {key} in {folder.name} {pos}')
            for channel in CHANNELS:
                filename = entry['files'][channel]
                if not re.fullmatch(r'[A-Za-z0-9_.-]+\.png', filename, re.IGNORECASE):
                    raise ValueError(f'Expected a local PNG name in {folder.name} {pos}')
                if not (folder / filename).is_file():
                    raise FileNotFoundError(folder / filename)
            rows.append(dict(entry, survey=filename_json, folder=folder.name, density=density, pos=pos, y=y,
                             ev=settings.get('ISOLITH_EV'), fov=settings.get('ISOLITH_REVIEW_FOV'),
                             commit=run.get('commit', '')[:8]))
    return rows


def render(rows):
    # Local file URLs cannot reliably use fetch. Inline only the numbers and
    # relative filenames, leaving all original captures in their run folders.
    encoded = json.dumps(rows, allow_nan=False, ensure_ascii=True, separators=(',', ':'))
    return PAGE.replace('__SURVEY__', encoded.replace('<', r'\u003c'))


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Meadow density survey · ISOLITH</title>
<style>
:root{color-scheme:dark;--bg:#0c141a;--card:#14222b;--edge:#2a414b;--muted:#a4b8bf;--mint:#64e4cb;--amber:#ffc075;--white:#f0f7f8}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--white);font:15px/1.5 "Segoe UI",system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1610px;padding:24px clamp(14px,3.6vw,60px) 60px;margin:auto}
a{color:var(--mint);text-underline-offset:4px}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(28px,3.3vw,50px);letter-spacing:-.04em;line-height:1.12;margin:8px 0}
h2{font-size:23px;letter-spacing:-.025em}
h3{font-size:16px;font-weight:600}
p,.muted,small{color:var(--muted)}
small{font-size:13px}
.row{display:flex;align-items:center;flex-wrap:wrap;gap:12px;justify-content:space-between}
.top{border-bottom:1px solid var(--edge);padding-bottom:16px;margin-bottom:27px}
.brand{color:var(--mint);font:600 12px/1.5 Consolas,monospace;letter-spacing:.13em}
.controls{display:flex;gap:7px;align-items:center;flex-wrap:wrap}
button,select{border:1px solid var(--edge);border-radius:7px;color:var(--white);background:var(--card);font:inherit;padding:7px 12px;cursor:pointer}
button:hover,select:hover,.tile:hover{border-color:var(--mint)}
:focus-visible{outline:3px solid var(--amber);outline-offset:3px}
button[aria-pressed=true],.primary{color:#0a2527;background:var(--mint);border-color:var(--mint);font-weight:600}
.section{margin:32px 0 12px}
.charts,.pair,.figures{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.chart,article{min-width:0;border:1px solid var(--edge);border-radius:10px;background:var(--card);padding:16px}
svg{display:block;width:100%;overflow:visible}
svg text{fill:var(--muted);font-size:13px}
svg line{stroke:var(--edge)}
svg circle{cursor:pointer}
svg circle:hover{stroke:white;stroke-width:3}
.legend{display:flex;gap:5px 17px;flex-wrap:wrap;font-size:13px}
.legend span:before{content:'';display:inline-block;vertical-align:middle;width:11px;height:3px;margin-right:6px;background:var(--line)}
#guide{margin-bottom:14px;min-height:24px}
.matrix{display:grid;grid-template-columns:85px repeat(4,minmax(0,1fr));gap:11px}
.col,.density{font-size:16px;font-weight:600;align-self:center}
.col{padding:6px 0}
.col small,.density small{display:block;font-weight:400}
.density{font-size:23px;letter-spacing:-.03em;color:var(--mint)}
.tile{min-width:0;border-radius:9px;display:block;text-align:left;padding:0;overflow:hidden}
.tile img{width:100%;display:block;aspect-ratio:16/9;background:#080e13;object-fit:contain}
.meta{display:block;padding:9px 11px 10px}
.meta span{display:flex;justify-content:space-between;flex-wrap:wrap;gap:0 6px}
.meta strong{font-size:17px;color:var(--mint)}
.meta small{font-size:12px;align-self:center}
.amber,.meta .amber{color:var(--amber)}
details{margin-top:22px;padding:15px 0;border-top:1px solid var(--edge)}
summary{cursor:pointer;color:var(--mint);font-weight:600}
details p{max-width:98ch;margin-top:9px}
dialog{width:min(97vw,2000px);max-width:none;max-height:96dvh;border:1px solid var(--edge);border-radius:13px;background:var(--bg);color:inherit;padding:19px}
dialog::backdrop{background:#03080dde}
dialog header{margin-bottom:14px}
body:has(dialog[open]){overflow:hidden}
article .controls{margin-bottom:10px}
article select{padding:5px 6px;max-width:100%}
.figures{margin-bottom:14px}
.figures img{width:100%;display:block;max-height:47vh;object-fit:contain}
dl{margin:10px 0;display:grid;grid-template-columns:auto 1fr;font-size:14px;gap:4px 8px}
dt{color:var(--muted)}
dd{margin:0;text-align:right;font-family:Consolas,monospace;overflow-wrap:anywhere}
article a{font-size:13px}
#overlay{position:relative;width:min(100%,104vh);margin:0 auto}
#overlay img{display:block;width:100%}
#overlay img+img{position:absolute;inset:0;clip-path:inset(0 var(--cut) 0 0)}
#overlay i{position:absolute;inset:0 var(--cut) 0 auto;width:2px;background:var(--amber)}
#overlay input{position:absolute;inset:0;width:100%;height:100%;opacity:0;cursor:ew-resize;margin:0}
#overlay:focus-within{outline:2px solid var(--amber)}
[hidden]{display:none!important}
.mobile{display:none}
@media(max-width:950px){
 .charts{grid-template-columns:1fr}.matrix{grid-template-columns:1fr 1fr}
 .col{display:none}.mobile{display:inline}.density{grid-column:1/-1;margin-top:12px}
 .density small{display:inline;margin-left:10px}
 .pair{grid-template-columns:1fr}dialog{padding:12px}
 .meta span{gap:1px 4px}.meta{padding:7px}
}
@media(max-width:540px){.chart{padding:10px}.matrix{gap:8px}.meta small{font-size:11px}.figures{grid-template-columns:1fr}.row{gap:8px}button,select{font-size:14px}}
</style></head>
<body><main>
<nav class="row top"><a href="index.html">← Back to review</a><span class="brand">ISOLITH &nbsp; / &nbsp; WAVE 15.2</span></nav>
<header class="row"><div><span class="brand">MOUNTAIN &nbsp; / &nbsp; MEADOW</span>
<h1>Vegetation density survey</h1><p>Six distribution weights · Four camera heights · One 10 × 6 m plot</p></div>
<button id="start" class="primary">Compare near and Vista</button></header>
<div class="row section"><h2>Measured response</h2><label>Chart metric &nbsp;<select id="metric"></select></label></div>
<section class="charts"><div class="chart"><h3>By camera height</h3><div id="distance"></div></div>
<div class="chart"><h3>By distribution weight</h3><div id="density"></div></div></section>
<details><summary>How to read the measurements</summary>
<p>Each density scales the same distribution weights. The camera looks down at the meadow from four world Y coordinates.
The registration pass selects visible receivers inside a 10 × 6 m XZ plot centered at (−105.47, 20) m.
Each occupied 1 m² quadrat contributes equally, regardless of its screen area. The image shows the full frame.</p>
<p>Coverage combines visible vegetation geometry and the terrain contribution. Exposed ground equals one minus coverage.
The geometry and valid fractions come from the green and blue channels of the coverage pass.
The lit RGB measurement uses the linear probe with its 4× scale restored. Display RGB uses the final lit capture decoded with gamma 2.2.
Each Δ is the Euclidean RGB distance from the near sample at that same density.</p>
<p>Choose a chart point or thumbnail to compare it with another observation. The viewer can change camera, density and channel independently on each side.
Use the wipe for matching views or open an original PNG for full resolution.</p></details>
<div class="row section"><h2>Capture matrix</h2><div class="controls" id="channels" aria-label="Capture channel"></div></div>
<p id="guide"></p><p class="brand" style="margin-bottom:10px">COVERAGE % &nbsp; / &nbsp; SELECT A CAPTURE TO COMPARE</p><section class="matrix" id="matrix" aria-label="Screenshots by density and camera position"></section>
</main>
<dialog id="compare" aria-labelledby="compareTitle">
<header class="row"><h2 id="compareTitle">Compare captures</h2>
<div class="controls"><button id="swap">Swap A and B</button><button id="mode" aria-pressed="false">Wipe</button>
<button id="close">Close ×</button></div></header>
<p id="difference" class="amber" aria-live="polite" style="margin-bottom:12px"></p>
<div class="figures" id="screens"></div>
<div id="overlay" hidden style="--cut:50%"><img alt="B"><img alt="A"><i></i><input type="range" min="0" max="100" value="50" aria-label="Wipe from A on the left to B on the right"></div>
<div class="pair"><article id="left"></article><article id="right"></article></div>
</dialog>
<script>
"use strict";
const data = __SURVEY__;
const $ = id => document.getElementById(id);
const unique = key => [...new Set(data.map(row=>row[key]))];
const positions = unique('pos'), densities = unique('density'), heights = unique('y');
const label = pos => pos==='mid' ? 'Mid' : pos[0].toUpperCase()+pos.slice(1);
const views = {
  lit:['Lit','Final shaded frame. The measurement panel also shows linear lighting before display mapping.'],
  albedo:['Albedo','Linear surface color before illumination, including the final vegetation contribution.'],
  coverage:['Coverage','Red encodes total coverage, green marks geometry and blue marks valid receivers. White pixels show visible plants.'],
  world:['World','Red and green encode world X and Z. Blue distinguishes elevated plants from terrain.'],
  linear:['Linear light','Pre-display lighting recorded at one quarter of its original scale.']
};
const metrics = {coverage:'Vegetation coverage',exposed:'Exposed ground',geometry:'Visible geometry',valid:'Valid receivers',
                 albedoDelta:'Albedo ΔRGB',litDelta:'Lit ΔRGB'};
const percent = x => (x*100).toFixed(1)+'%';
const number = x => x.toFixed(4);
const rgb = values => values.map(number).join('  ');
const options = (items,current) => items.map(([v,l])=>`<option value="${v}"${v==current?' selected':''}>${l}</option>`).join('');
const src = (row,key) => row.folder+'/'+row.files[key];
const name = row => row.density+'% · '+label(row.pos)+' · Y '+row.y+' m';
const find = (d,p) => data.find(row=>row.density==d && row.pos===p);
let view='lit';
const palette=['#bac6d2','#76c6ff','#d1a7fa','#ff9e90','#ffc075','#64e4cb'];
function chart(byHeight){
  const key=$('metric').value, delta=key.endsWith('Delta');
  const fmt=delta?number:percent;
  const top=delta?Math.max(.001,Math.ceil(Math.max(...data.map(r=>r[key]))*1000)/1000):1;
  const xvals=byHeight?heights:densities, groups=byHeight?densities:positions;
  const x=v=>60+480*(v-xvals[0])/(xvals.at(-1)-xvals[0]), y=v=>175-151*v/top;
  let svg=`<svg viewBox="0 0 574 212" role="group" aria-label="${metrics[key]} by ${byHeight?'camera height':'weight'}">`;
  for(let i=0;i<=4;i++){
    const t=top*i/4;
    svg+=`<line x1="60" y1="${y(t)}" x2="540" y2="${y(t)}"/><text x="54" y="${y(t)+4}" text-anchor="end">${delta?number(t):Math.round(100*t)+'%'}</text>`;
  }
  for(const v of xvals) svg+=`<text text-anchor="middle" x="${x(v)}" y="199">${v}${byHeight?' m':'%'}</text>`;
  let legend='';
  groups.forEach((g,i)=>{
    const color=palette[byHeight?i:[5,1,2,4][i]];
    const points=data.filter(r=>byHeight?r.density===g:r.pos===g);
    const xy=r=>[x(byHeight?r.y:r.density),y(r[key])];
    const caption=byHeight?g+'%':label(g);
    legend+=`<span style="--line:${color}">${caption}</span>`;
    svg+=`<polyline points="${points.map(r=>xy(r).join(',')).join(' ')}" fill="none" stroke="${color}" stroke-width="2"/>`;
    for(const r of points){
      const [cx,cy]=xy(r), tip=name(r)+' · '+metrics[key]+' '+fmt(r[key]);
      svg+=`<circle cx="${cx}" cy="${cy}" r="4" fill="${color}" data-row="${data.indexOf(r)}"><title>${tip}</title></circle>`;
    }
  });
  $(byHeight?'distance':'density').innerHTML=svg+'</svg><div class="legend">'+legend+'</div>';
}
$('metric').innerHTML=options(Object.entries(metrics),'coverage');
$('metric').onchange=()=>{chart(true);chart(false)};
$('metric').onchange();
$('channels').innerHTML=Object.entries(views).map(([k,v])=>`<button data-view="${k}">${v[0]}</button>`).join('');
function matrix(){
  for(const b of $('channels').children) b.setAttribute('aria-pressed',String(b.dataset.view===view));
  $('guide').textContent=views[view][1];
  let html='<div class="col"><small>Weight</small></div>';
  positions.forEach((p,i)=>html+=`<div class="col">${label(p)}<small>Y ${heights[i]} m</small></div>`);
  for(const r of data){
    if(r.pos===positions[0]) html+=`<div class="density">${r.density}%<small>${r.density?'weight':'control'}</small></div>`;
    html+=`<button class="tile" data-row="${data.indexOf(r)}" aria-label="Compare ${name(r)} in ${views[view][0]}">
    <img loading="lazy" decoding="async" src="${src(r,view)}" alt="${name(r)}">
    <span class="meta"><b class="mobile">${label(r.pos)} · ${r.y} m</b>
    <span><strong>${percent(r.coverage)}</strong><small>Exposed ${percent(r.exposed)}</small></span>
    <span><small>Albedo Δ ${number(r.albedoDelta)}</small><small class="amber">Lit Δ ${number(r.litDelta)}</small></span>
    <span><small>Geometry ${percent(r.geometry)}</small><small>${r.cells}/60 cells</small></span></span></button>`;
  }
  $('matrix').innerHTML=html;
}
matrix();
$('channels').onclick=e=>{if(e.target.dataset.view){view=e.target.dataset.view;matrix()}};
let pair=[];
function renderPair(){
  const [a,b]=pair.map(item=>item.row);
  const diffRGB=key=>number(Math.hypot(...b[key].map((x,i)=>x-a[key][i])));
  const diff=100*(b.coverage-a.coverage);
  $('difference').textContent='B − A   ·   Coverage '+(diff>0?'+':'')+diff.toFixed(2)+
    ' percentage points   ·   Albedo ΔRGB '+diffRGB('albedo')+'   ·   Lit ΔRGB '+diffRGB('lit');
  const wipe=$('mode').getAttribute('aria-pressed')==='true';
  $('screens').hidden=wipe;
  $('overlay').hidden=!wipe;
  $('screens').innerHTML='';
  for(let i=0;i<2;i++){
    const {row:r,key}=pair[i], side=i?'B':'A';
    const url=src(r,key);
    const caption=side+' · '+name(r)+' · '+views[key][0];
    $('screens').innerHTML+=`<a href="${url}" target="_blank" title="${caption}"><img src="${url}" alt="${caption}"></a>`;
    const img=$('overlay').children[1-i];
    img.src=url;
    img.alt=caption;
    const fields=[
      ['Coverage',percent(r.coverage)],['Exposed ground',percent(r.exposed)],
      ['Visible geometry',percent(r.geometry)],['Valid receivers',percent(r.valid)],
      ['Occupied cells',r.cells+' / 60'],['Samples',r.samples.toLocaleString('en-US')],
      ['Albedo RGB',rgb(r.albedo)],['Albedo Δ from near',number(r.albedoDelta)],
      ['Linear lit RGB',rgb(r.lit)],['Lit Δ from near',number(r.litDelta)],['Display RGB',rgb(r.display)]];
    if(r.ev!=null) fields.push(['Capture EV',Number(r.ev)]);
    if(r.fov!=null) fields.push(['Field of view',Number(r.fov)+'°']);
    if(/^[a-f0-9]{8}$/i.test(r.commit)) fields.push(['Revision',r.commit]);
    const pane=$(i?'right':'left');
    pane.innerHTML=`<div class="controls"><b class="brand">${side}</b>
      <select data-key="density" aria-label="${side} density">${options(densities.map(d=>[d,d+'%']),r.density)}</select>
      <select data-key="pos" aria-label="${side} camera">${options(positions.map((p,j)=>[p,label(p)+' · '+heights[j]+' m']),r.pos)}</select>
      <select data-key="key" aria-label="${side} channel">${options(Object.entries(views).map(([k,v])=>[k,v[0]]),key)}</select></div>
      <dl>${fields.map(([k,v])=>`<dt>${k}</dt><dd>${v}</dd>`).join('')}</dl>
      <div class="row"><a href="${url}" target="_blank">Open original PNG ↗</a>
      <a href="${r.folder}/${r.survey}" target="_blank">Survey JSON ↗</a></div>`;
    pane.onchange=e=>{
      const {value,dataset}=e.target;
      const field=dataset.key;
      if(field==='key') pair[i].key=value;
      else pair[i].row=find(field==='density'?value:r.density,field==='pos'?value:r.pos);
      renderPair();
      pane.querySelector('[data-key="'+field+'"]').focus();
    };
  }
}
function openPair(r){
  const compare=find(r.density,r.pos==='near'?'vista':'near');
  pair=(r.pos==='near'?[r,compare]:[compare,r]).map(row=>({row,key:view}));
  renderPair();
  $('compare').showModal();
  $('compare').scrollTop=0;
}
document.querySelector('main').onclick=e=>{
  const tile=e.target.closest('[data-row]');
  if(tile) openPair(data[tile.dataset.row]);
};
$('start').onclick=()=>openPair(find(100,'near'));
$('close').onclick=()=>$('compare').close();
$('swap').onclick=()=>{pair.reverse();renderPair()};
$('mode').onclick=e=>{
  e.target.setAttribute('aria-pressed',String(e.target.getAttribute('aria-pressed')!=='true'));
  renderPair();
};
$('overlay').oninput=e=>$('overlay').style.setProperty('--cut',100-e.target.value+'%');
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suffix', help='Name between the density and -visual, e.g. final')
    reports = Path.cwd().parent / 'reports'
    suffix=parser.parse_args().suffix
    rows=collect(reports,suffix)
    page=render(rows)
    if suffix.startswith('raking'):
        path=reports/'raking.html'
        page=page.replace('camera height','slant distance').replace('Vegetation density survey','Oblique density survey')
        page=page.replace('looks down at the meadow from four world Y coordinates.',
                          'looks across the meadow at 0.38 radians below horizontal from four nominal slant distances. Occluded cells are excluded.')
        page=page.replace('<small>Y ', '<small>Range ')
        link='<a href="matrix.html">Overhead survey ↗</a>'
    else:
        path=reports/'matrix.html'
        link='<a href="raking.html">Oblique survey ↗</a>'
    path.write_text(page.replace('</nav>',link+'</nav>'),encoding='utf-8')
    print(f'{path} ({len(rows)} observations, {len(rows) * len(CHANNELS)} captures)')


if __name__ == '__main__':
    main()
