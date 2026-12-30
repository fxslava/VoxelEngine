"""Build the offline review from completed runs. Original PNGs are never rewritten."""
from w152_stats import reports, images, log, json, re, Path
from w152_survey import RANGES
import html
groups={}
def finished(name):
    f=reports/name
    return (f/'engine.log').exists() and json.loads((f/'run.json').read_text()).get('exit')==0 and '[error]' not in log(f)
def add(group,caption,name,file):
    if (reports/name/file).is_file():
        groups.setdefault(group,[]).append([caption,name+'/'+file])
def tagged(group,name,stem='',prefix=''):
    if not finished(name):return
    for label,file in images(reports/name).items():
        if label.startswith(prefix): add(group,stem+label,name,file)
def grab(group,name,keys,ui=False):
    for n,label in keys: add(group,label,name,f'frame-{n}.png'+('.ui.png' if ui else ''))
def read(path):
    return json.loads((reports/path).read_text())
def review():
    for name,caption in [('return-auto-visual','Automatic'),('return-revised-visual','Calibrated'),('extended-final-visual','160 m reference'),
                         ('return-billboards-visual','60 m geometry + cards'),('return-bare-visual','Geology'),
                         ('oblique-wide-1440-revised-visual','Oblique 72° · 1440p'),('coverflight-final-revised-visual','Material mask'),
                         ('colorflight-final-revised-visual','Premultiplied pigment')]:
        if finished(name):
            for label,file in images(reports/name).items():
                if label.startswith('flight'): add('Altitude · '+label[6:],caption,name,file)
    for name,caption in [('hills-final-revised-visual','Apparent coverage'),('hills-auto-visual','Automatic')]:
        if finished(name):
            for label,file in images(reports/name).items():add('Long view · '+label,caption,name,file)
    for name,group in [('lighting-final-visual','Sun and moon'),('horizon-visual','Sky'),
        ('inside-visual','Cave lighting'),('tour-visual','Stacked surfaces'),('shading-visual','Light components'),('shading-cave-visual','Cave light components'),
        ('hills-auto-visual','Automatic · horizon'),('hills-final-revised-visual','Ridges and horizon'),('vista-final-revised-visual','Distant material probes'),
        ('views-visual','Material views'),('signed-visual','Signed eligibility')]:
        tagged(group,name)
    for name,caption in [('return-final-visual','First resolve'),('return-revised-visual','Revised resolve')]:
        if finished(name):
            for label,file in images(reports/name).items():
                if label in ('flight48','flight99','flight133','flight218'):add('Relief · '+label,caption,name,file)
    for name,caption in [('texture-E-visual','Physical only'),('soil-E-visual','Soil influence 35%')]:
        if finished(name):
            for label,file in images(reports/name).items():
                if label.startswith('lit'):add('Exposed soil · '+label[3:],caption,name,file)
    for name,caption in [('floorproof-off-visual','Hidden'),('floorproof-visual','Upper floor')]:
        if finished(name):
            for label,file in images(reports/name).items():add('Depth test · '+label,caption,name,file)
    for name,caption in [('compare-base-visual','Wave 15.1'),('compare-visual','Wave 15.2 HDR')]:
        if finished(name):
            for label,file in images(reports/name).items():add('Matched flight · '+label,caption,name,file)
    for variant,caption in [('pilot','Inherited'),('early','12 plants · early ramp'),
                  ('single','One plant'),('gain','Strong gain'),('final','First calibration')]:
        name='survey-100-'+variant+'-visual'
        if (reports/name/'survey.json').exists():
            for key,r in read(name+'/survey.json').items():
                for view in ('albedo','lit','coverage'):
                    add('Calibration · '+key+' · '+view,caption,name,r['files'][view])
    for name,caption in [('vertical-revised-visual','Revised')]:
        if (reports/name/'surveyx100.json').exists():
            for key,r in read(name+'/surveyx100.json').items():
                for view in ('albedo','lit','coverage'):
                    add('Calibration · '+key+' · '+view,caption,name,r['files'][view])
    for name,title in [('../individual-stats','One plant'),('../clusters-stats','Cluster')]:
        if (reports/name/'footprints.json').is_file():
            for row in read(name+'/footprints.json'):
                asset=row['uri'].split('/')[-1]
                stats=row['stats']
                add('Footprint · '+asset,f"{title} · {stats['coverage']:.2%} alpha",name,asset+'-top.png')
    for case,title in [('production-auto-visual','Mountain'),('caves-visual','MountainCaves')]:
        grab('Mountain demos',case,[(125,title)])
    grab('Density brush','layers-v2-visual',[(52,'First distribution'),(87,'Selected erase'),
         (116,'Third distribution'),(169,'Erase all'),(181,'Before undo'),(195,'Undo'),(210,'Redo')],True)
    for k,name in [('paint-base-visual','15.1'),('paint-visual','15.2')]:
        grab('Paint and tint',k,[(i,name+' · '+str(i)) for i in (45,85,125,210)],True)
    grab('Parameter drags','handles-visual',[(62+36*i,label) for i,label in enumerate(
         ['Box','Sphere','Rock','Cylinder','Capsule','Cone','Truncated cone','Torus','Mesh Solid'])],True)
    grab('Splines','spline-visual',[(i,'Frame '+str(i)) for i in (45,85,125,210,240,300,390,480,540)],True)
    grab('Asset inspector','inspect-visual',[(i,'Frame '+str(i)) for i in (45,85,125)],True)
    for group,pairs in [
        ('Opaque ceiling',[('floorproof-off','No vegetation'),('floorproof','Upper floor only'),('ceiling','Calcite')]),
        ('Representation',[('lod','LOD color'),('blades','Surface classes'),('compare','HDR'),('compare-base','15.1')]),
        ('Signed eligibility',[('lower-coverage','Floor'),('wall-coverage','Wall'),('ceiling-coverage','Ceiling')]),
        ('Direct light',[('backlit','Backlit'),('backlit-off','Transmission off')])]:
        for key,caption in pairs: grab(group,key+'-visual',[(125,caption)])
    for case in ('mips-auto-visual','mips-auto-p7a-visual','mips-final-revised-visual','mips-p7a-revised-visual'):
        if not finished(case):continue
        path='P7a' if 'p7a' in case else 'P14b'
        if 'auto' in case: path+=' automatic'
        for label,file in images(reports/case).items():
            for prefix,desc in [('level','Coverage'),('rgb','Pigment'),('albedo','Albedo'),('parent','Parents')]:
                if label.startswith(prefix):add(path+' · '+desc,label,case,file)
    for name in sorted(reports.glob('diagnostics-*-visual')):
        grab('Material views',name.name,[(125,name.name.split('-')[1])])

def series():
    values={}
    for name,caption in [('mips-auto-visual','P14b automatic'),('mips-auto-p7a-visual','P7a automatic'),('vista-auto-visual','Automatic Vista'),('mips-final-revised-visual','P14b'),('mips-p7a-revised-visual','P7a'),('vista-final-revised-visual','Grazing to Vista'),
                         ('coverflight-final-revised-visual','Round trip')]:
        p=reports/name/'coverage.json'
        if not p.is_file():continue
        s=json.loads(p.read_text())
        if name.startswith('mips'):
            values[caption+' · parents']=[v for v in s if v['label'].startswith('parent')]
            s=[v for v in s if v['label'].startswith('level')][::-1]
        if name.startswith('cover') and finished('colorflight-final-revised-visual'):
            from w152_stats import rgb,mean
            color=reports/'colorflight-final-revised-visual'
            labels=images(color)
            for v in s:
                valid=rgb(reports/name/v['image'])[:,:,2]>.25
                v['rgb']=mean(rgb(color/labels[v['label']]),valid)
        values[caption]=s
    return values

def main():
    review()
    data=series()
    (reports/'hierarchy.json').write_text(json.dumps(data,indent=2))
    out=PAGE.replace('IMAGE_DATA',json.dumps(groups,ensure_ascii=False)).replace('SERIES_DATA',json.dumps(data))
    if (reports/'film-auto-visual/flight.mp4').is_file():
        out=out.replace('film-revised-visual/','film-auto-visual/').replace('Open MP4</a>','Open MP4</a> &nbsp; <a href="film-revised-visual/flight.mp4">Previous resolve</a>')
    (reports/'index.html').write_text(out,encoding='utf8')
    print(len(groups),'groups,',sum(map(len,groups.values())),'links')
PAGE=r'''<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ISOLITH · Field review 15.2</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0e171e;color:#e5efef;font:15px/1.55 "Segoe UI",system-ui,sans-serif}
main,header{max-width:1376px;margin:auto;padding:0 4%}header,nav,.row{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px}
header{padding-top:24px;padding-bottom:24px}nav{gap:20px}a{color:#78e2cd;text-decoration:none}a:hover{text-decoration:underline}
h1{font-weight:540;letter-spacing:-.035em;line-height:1.08;font-size:clamp(32px,4vw,55px);margin:12px 0 18px}
h2{font-weight:500;font-size:28px;letter-spacing:-.03em;margin:0}p,small{color:#a8bec8}p{max-width:92ch}
strong,.tag{color:#edc27d;text-transform:uppercase;letter-spacing:.14em;font-size:12px}
section{padding:34px 0;border-top:1px solid #30414a}select,button{border:1px solid #39505a;border-radius:5px;background:#182932;color:#eef6f5;padding:9px 12px;font:inherit;max-width:100%;cursor:pointer}
button:hover,select:hover{border-color:#76dcca}.stage{position:relative;background:#05090e;overflow:hidden;aspect-ratio:16/9;margin:14px 0 6px}
.stage img{position:absolute;width:100%;height:100%;object-fit:contain;inset:0}.stage span{position:absolute;background:#071219db;padding:6px 12px;border-radius:4px;top:12px}
#bar{position:absolute;background:#fff9;width:2px;inset:0 auto 0 50%}input{width:100%;accent-color:#72dbc3}
video{display:block;width:100%;max-height:76vh;margin:18px 0;background:black}svg{width:100%;display:block}svg text{fill:#9bb7c4;font-size:12px}
table{width:100%;border-collapse:collapse;font:13px/1.5 Consolas,monospace;text-align:right;white-space:nowrap}td,th{padding:9px 13px;border-bottom:1px solid #2b3e47}td:first-child,th:first-child{text-align:left}th{color:#a8bec8;font-weight:400}tr:hover{background:#192d36}
.legend{display:flex;gap:18px;flex-wrap:wrap}.scroll{overflow:auto}.notes{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:22px;margin-top:20px}
article{padding:20px;background:#15252e;border-radius:6px}.accent{color:#78e2cd}footer{padding:32px 0;color:#809eaa}
</style>
<header><b>ISOLITH &nbsp; / &nbsp; 15.2</b><nav><a href="matrix.html">Overhead</a><a href="raking.html">Oblique</a><a href="#flight">Flight</a><a href="#mips">Hierarchy</a><a href="granularity.html">Granularity</a><a href="projection.html">Tile signal</a><a href="crossover.html">GPU crossover</a><a href="throughput.html">Throughput</a><a href="performance.html">Timings</a><a href="../integration/docs/w152.md">Guide</a></nav></header>
<main><section><div class=tag>Mountain &nbsp; / &nbsp; Native DX12 Release &nbsp; / &nbsp; RTX 5070</div>
<h1>From grass blades to the horizon</h1>
<p>Choose a camera or an editor exercise. Drag the divider to compare original captures. The altitude sets follow the same ascent and descent. The oblique run changes lens, angle and resolution.</p>
<div class=row><div><button id=prev aria-label="Previous set">←</button> <select id=group aria-label="Capture set"></select> <button id=next aria-label="Next set">→</button></div>
<div><select id=a aria-label="Left"></select> <select id=b aria-label="Right"></select></div></div>
<div class=stage><img id=right alt="Right capture"><img id=left alt="Left capture"><div id=bar></div>
<span style="left:12px" id=la></span><span style="right:12px" id=lb></span></div>
<input id=wipe type=range value=50 aria-label="Image divider">
<div class=row><a id=oa target=_blank>Open left PNG ↗</a><small id=files></small><a id=ob target=_blank>Open right PNG ↗</a></div>
<div class=notes><article><strong>Reading the masks</strong><p>On the blue survey background, white pixels hit a visible leaf. Magenta is vegetation in the terrain material. The red channel is total coverage.</p><a href="matrix.html">Compare the six densities →</a></article>
<article><strong>Lighting and authoring</strong><p>The set menu includes lighting, signed surfaces, painted masks, the inspector, individual and clustered top-down captures and handle drags. In representation mode green, amber and blue mark mesh levels, pink marks cards.</p><a href="../integration/docs/w152-parameters.md">Parameter controls →</a> &nbsp; <a href="../clusters-stats/footprints.json">Asset statistics</a></article>
<article><strong>Measurement</strong><p>Only uncapped runs without screenshot export enter the performance charts. Compare nested GPU scopes and frame totals separately.</p><a href="performance.html">Compare traces →</a> &nbsp; <a href="tables.md">Tables</a></article></div></section>
<section id=flight><strong>01 / continuous movement</strong><h2>Meadow to ridge and back</h2>
<video controls preload=metadata src="film-revised-visual/flight.mp4"></video>
<p>241 consecutive camera samples at 24 fps. The route climbs from Y 32.24 to 222.24 m and retraces its path. Each pose gets an update and an export frame. The MP4 shows the rendered route at a fixed playback speed.</p>
<a href="film-revised-visual/actions.json">Camera path</a> &nbsp; <a href="film-revised-visual/run.json">Run settings</a> &nbsp; <a href="film-revised-visual/flight.mp4">Open MP4</a></section>
<section id=mips><strong>02 / geometry disabled</strong><div class=row><h2>Material contribution by level</h2><select id=plot aria-label="Series"></select></div>
<p>Means over resolved terrain pixels. R, G and B below are linear vegetation color multiplied by coverage. For the mip probes, the image itself encodes coverage in red, resolved level in green and residency provenance in blue. Parent captures were taken while requests were settling.</p>
<div id=legend class=legend></div><svg id=chart viewBox="0 0 1080 284"></svg>
<div class=scroll><table><thead><tr><th>Request</th><th>Mean LOD</th><th>Valid</th><th>Exact</th><th>Coverage</th><th>Exact only</th><th>Fallback only</th><th>R</th><th>G</th><th>B</th></tr></thead><tbody id=rows></tbody></table></div>
<p>Valid and exact percentages use the whole viewport. Dashes indicate no samples. Different camera views include different terrain. For comparisons over the same 60 m² use the density matrix.</p>
<a href="hierarchy.json">All coverage and albedo measurements</a></section><footer>ISOLITH / S07 · Comparison base 35070b67 · All assets and evidence local</footer></main>
<script>
const sets=IMAGE_DATA,series=SERIES_DATA,$=id=>document.getElementById(id),keys=Object.keys(sets);
function options(id,labels){$(id).replaceChildren(...labels.map(x=>new Option(x,x)))}
options('group',keys);options('plot',Object.keys(series))
function paint(){const list=sets[$('group').value]
for(const [side,id,t] of [['left','a','la'],['right','b','lb']]){
 const [label,file]=list[$(id).selectedIndex];$(side).src=file;$('o'+id).href=file;$(t).textContent=label}
$('files').textContent=list.length+' captures'}
function change(keep=false){let labels=sets[$('group').value].map(x=>x[0])
for(const id of ['a','b']){const before=$(id).value;options(id,labels);$(id).selectedIndex=keep&&labels.includes(before)?labels.indexOf(before):Math.min(labels.length-1,id=='a'?0:1)}paint()}
$('group').onchange=()=>change(true);$('a').onchange=$('b').onchange=paint
for(const [id,d] of [['prev',-1],['next',1]])$(id).onclick=()=>{$('group').selectedIndex=($('group').selectedIndex+d+keys.length)%keys.length;change(true)}
$('wipe').oninput=()=>{let v=$('wipe').value;$('left').style.clipPath='inset(0 '+(100-v)+'% 0 0)';$('bar').style.left=v+'%'}
$('wipe').oninput();change()
function plot(){
const data=series[$('plot').value],x=i=>54+991*i/Math.max(1,data.length-1),y=v=>246-v*220
const fmt=v=>v==null?'—':v.toFixed(4),percent=v=>v==null?'—':(100*v).toFixed(2)+'%'
let content='',table='',legend=''
for(let i=0;i<=5;i++)content+='<path stroke="#29414c" d="M48 '+y(i/5)+' H1058"/><text x="5" y="'+(4+y(i/5))+'">'+i*20+'%</text>'
for(const [key,c,read] of [['Coverage','#76dbc5',r=>r.coverage],['Exact','#edc27d',r=>r.exact],['R','#ed7973',r=>r.rgb?.[0]],['G','#93ca64',r=>r.rgb?.[1]],['B','#77a9ff',r=>r.rgb?.[2]]]){
let line='';data.forEach((r,i)=>{let v=read(r);if(v!=null)line+=x(i)+','+y(v)+' '})
if(!line)continue
content+='<polyline fill="none" stroke="'+c+'" stroke-width="2.6" points="'+line+'"/>'
legend+='<span style="color:'+c+'">● '+key+'</span>'}
data.forEach((r,i)=>{let label=r.label.replace(/level|flight|parent/,'')
content+='<text text-anchor="middle" x="'+x(i)+'" y="268">'+label+'</text>'
table+='<tr><td>'+r.label+'</td>'+[fmt(r.resolved),percent(r.valid),percent(r.exact),percent(r.coverage),percent(r.exactCoverage),percent(r.fallbackCoverage),...[0,1,2].map(i=>fmt(r.rgb?.[i]))].map(v=>'<td>'+v+'</td>').join('')+'</tr>'})
$('legend').innerHTML=legend;$('chart').innerHTML=content;$('rows').innerHTML=table}
$('plot').onchange=plot;plot()
</script>'''
if __name__=='__main__':main()
