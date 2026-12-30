"""Matched no-capture generation cost with larger world footprints at coarse levels."""
from pathlib import Path
import json, statistics
from w152_crossover import inputs, trace, phase, STEPS, TITLES

def evaluate(root):
    data={}
    reference=None
    for key,title in TITLES.items():
        folder=root/f'speed-{key}-load-timed'
        receipt=inputs(folder,key,False)
        if not receipt['uncapped']:raise ValueError(folder)
        camera=receipt['camera']
        if reference is None:reference=camera
        if camera!=reference or len(camera['route'])!=39:raise ValueError(folder)
        times,pages=trace(folder)
        results={}
        for level,start in STEPS.items():
            row=phase(times,pages,start)
            samples=[pages[f] for f in range(start,start+78)]
            # Include both admission paths. Do not mix timestamps from idle frames.
            active=[s for s in samples if int(s['generated'])>0]
            large=[s for s in active if int(s['generated'])>=512]
            row['largeBatches']=len(large)
            row['largePages']=sum(int(v['generated']) for v in large)
            row['largeUs']=sum(float(v['gpu_us']) for v in large)
            row['largeNs']=1000*row['largeUs']/row['largePages'] if large else None
            row['largeNsMedian']=statistics.median(1000*float(v['gpu_us'])/int(v['generated']) for v in large) if large else None
            row['totalNs']=1000*row['activeUs']/row['generated'] if row['generated'] else None
            results[level]=row
        data[key]=dict(receipt=receipt,title=title,results=results)
    return data

PAGE="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ISOLITH · Page throughput</title><style>
body{color-scheme:dark;background:#0f191f;color:#e4eeee;font:15px/1.55 Segoe UI,sans-serif;margin:32px auto;width:min(1210px,93%)}
nav,header,#legend{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap}
h1{font:500 39px/1.1 Segoe UI,sans-serif;margin-bottom:18px}p{max-width:98ch;color:#adc0ca}a{color:#71dbca}select,button{font:inherit;padding:7px 12px;border:1px solid #374a55;background:#192c35;border-radius:5px}section{overflow:auto}
svg{width:100%;background:#15242c;margin:20px 0 10px}line{stroke:#354a54}svg text{fill:#b2c6ce;font-size:14px}
table{border-collapse:collapse;font:14px Consolas,monospace;width:100%;text-align:right}td,th{padding:12px;border-bottom:1px solid #31434c}td:first-child,th:first-child{text-align:left}tr:hover,button.on{background:#234049}h2{font-weight:500}
</style><nav><b>ISOLITH &nbsp; / &nbsp; 15.2</b><div><a href="index.html">Review</a> &nbsp; <a href="projection.html">Tile signal</a> &nbsp; <a href="crossover.html">Fixed camera</a> &nbsp; <a href="throughput.json">Data</a></div></nav>
<header><h1>Page generation at scale</h1><select id="metric" aria-label="Metric"></select></header>
<p>Each path uses the same three camera holds per level. The surveyed area grows with pitch up to the map limit. This produces more coarse pages than the fixed-camera study. Select a material level for counts and sensitivity to batch size.</p>
<div id="legend"></div><svg id="chart" viewBox="0 0 1100 364"></svg><header id="levels"></header>
<h2 id="heading"></h2><section><table><thead><tr><th>Path</th><th>Generated</th><th>Batches</th><th>Large pages</th><th>All ns/pg</th><th>Large ns/pg</th><th>GPU Mpg/s</th><th>Wall Mpg/s</th><th>Pending</th></tr></thead><tbody id="body"></tbody></table></section>
<p>All includes every generation-active frame. Large keeps frames with at least 512 generated pages. Both divide the summed GPU generation time by pages generated in those frames. Wall throughput includes all 78 CPU frame intervals. Mpg/s is million pages per second. Click a path name for its raw material history.</p>
<p>These measurements include geology and dispatch overhead. Differences between modes estimate the marginal cost under matched demand. They also reflect changing cache state and the adaptive generation budget. The views move between different world regions within a level. Use the fixed-camera study for visual comparison and exact receiver support.</p>
<script>
const data=DATASET, $=id=>document.getElementById(id), colors=['#b8c1ce','#f9b656','#fa8685','#77dfbf','#ab9aff','#61b8ff'];
let level=5;
const options={largeNs:'Large batches · ns/page',totalNs:'All active · ns/page',largeNsMedian:'Median large batch · ns/page',gpuPagesPerSecond:'GPU pages/s',pagesPerSecond:'Wall pages/s',generated:'Generated pages',largeBatches:'Large batches'};
for(const [k,name] of Object.entries(options))$('metric').add(new Option(name,k));
const keys=Object.keys(data),num=(v,p=2)=>v==null?'—':v.toLocaleString('en-US',{maximumFractionDigits:p});
$('legend').innerHTML=keys.map((k,i)=>'<span style="color:'+colors[i]+'">'+k+' · '+data[k].title+'</span>').join('');
for(let l=0;l<13;l++){let b=document.createElement('button');b.textContent=l;b.onclick=()=>{level=l;show()};$('levels').append(b)}
function show(){
 let metric=$('metric').value, max=Math.max(1,...keys.flatMap(k=>Object.values(data[k].results).map(r=>r[metric]||0)))*1.08;
 let x=l=>90+81*l,y=v=>316-285*v/max,svg='';
 for(let i=0;i<=5;i++){let v=max*i/5;svg+='<line x1="86" x2="1070" y1="'+y(v)+'" y2="'+y(v)+'"/><text text-anchor="end" x="80" y="'+(5+y(v))+'">'+num(v,1)+'</text>'}
 for(let i=0;i<13;i++)svg+='<text x="'+x(i)+'" y="345" text-anchor="middle">'+i+'</text>';
 svg+='<rect x="'+(x(level)-20)+'" y="20" width="40" height="304" fill="#aceeee15"/>';
 keys.forEach((k,j)=>{let path='',move=true;
 for(let l=0;l<13;l++){let v=data[k].results[l][metric];if(v==null){move=true;continue}path+=(move?'M':'L')+x(l)+','+y(v);move=false;
 svg+='<circle r="4" cx="'+x(l)+'" cy="'+y(v)+'" fill="'+colors[j]+'"><title>'+k+' · '+num(v,3)+'</title></circle>'}
 svg+='<path d="'+path+'" fill="none" stroke="'+colors[j]+'" stroke-width="2"/>'});
 $('chart').innerHTML=svg;
 [...$('levels').children].forEach((b,i)=>b.classList.toggle('on',i===level));
 $('heading').textContent='Material LOD '+level;
 $('body').innerHTML=keys.map((k,i)=>{let d=data[k],r=d.results[level];
 return '<tr><td><a style="color:'+colors[i]+'" href="'+d.receipt.folder+'/materials.csv">'+k+' · '+d.title+'</a></td>'+[r.generated,r.batches,r.largePages,r.totalNs,r.largeNs,r.gpuPagesPerSecond==null?null:r.gpuPagesPerSecond/1e6,r.pagesPerSecond/1e6,r.pending].map(v=>'<td>'+num(v)+'</td>').join('')+'</tr>'}).join('')
}
$('metric').onchange=show;$('chart').onclick=e=>{let b=$('chart').getBoundingClientRect();level=Math.max(0,Math.min(12,Math.round(((e.clientX-b.left)*1100/b.width-90)/81)));show()};show()
</script></html>"""
if __name__=='__main__':
    root=Path.cwd().parent/'reports'
    data=evaluate(root)
    (root/'throughput.json').write_text(json.dumps(data,allow_nan=False,indent=2))
    (root/'throughput.html').write_text(PAGE.replace('DATASET',json.dumps(data,allow_nan=False)),encoding='utf8')
    for k,d in data.items():print(k,[round(r['largeNs'] or 0,1) for r in d['results'].values()])
