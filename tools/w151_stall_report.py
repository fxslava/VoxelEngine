"""Write an offline report with the original and repeated measured windows."""
from pathlib import Path
import json
import sys

root=Path(sys.argv[1] if len(sys.argv)>1 else '../reports')
a=json.loads((root/'latency.json').read_text())
parity=json.loads((root/'parity.json').read_text())
names=[('142-off','14.2 · off'),('15-off','15 · off'),('15-on','15 · heightfield'),
       ('151-off','15.1 · off'),('151-on','15.1 · voxel')]
def key(phase,v,act):
    if phase=='post' and v=='151-on':return f'final-{v}-{act}-r3'
    run=2 if phase=='post' or (v=='151-on' and act=='drag') else 1
    return f'{phase}-{v}-{act}-r{run}'
def tr(xs,tag='td'):
    return '<tr>'+''.join(f'<{tag}>{x}</{tag}>' for x in xs)+'</tr>'
def table(cols,rows):
    return '<div class="scroll"><table><thead>'+tr(cols,'th')+'</thead><tbody>'+''.join(tr(x) for x in rows)+'</tbody></table></div>'
def fmt(x):
    return '—' if x==None else f'{x:.2f}'
def ms(r,k):return fmt((r.get(k) or [None,None])[1])
def three(t):return ' / '.join(fmt(x) for x in t[1:])
def pair(act):
    return [a[key(ph,'151-on',act)] for ph in ('pre','post')]
old,new=pair('single')
drag0,drag=pair('drag')
def row(phase,v,title,act):
    name=key(phase,v,act)
    r=a[name]
    m=r['active']
    label=f'<a href="reports/{name}/run.json">{title}</a>'
    work=r['activeWork']
    timing=[label,'Before' if phase=='pre' else 'Repeat',three(m['Frame']),three(m['graphics']),fmt(m['returnInterval'][-1])]
    if act=='single':
        return timing+[fmt(r['job'][0]),ms(r,'centerGPU'),ms(r,'grassReady'),ms(r,'queuesQuiet'),ms(r,'GIQuietSample')]
    return timing+[fmt(r['pressToPreview'][-1]),fmt(r['releaseToQuiet']),r['previews'],work['s1'] if v=='151-on' else '—']
def results(act):
    cols=['Scene','Run','CPU P95 / P99 / max','GPU P95 / P99 / max','Present Δ max']
    if act=='single':cols+=['Job','Center','Plants','Queues','GI sample']
    else:cols+=['Preview max','Release → quiet','Previews','Cubes']
    return table(cols,[row(phase,v,title,act) for v,title in names for phase in ('pre','post')])
def work(r):return r['activeWork']
def track(r):return r['active']['Frame'][-1]
def cards():
    return ''.join(f'<article>{title}<strong>{before} → {after}</strong>{detail}</article>' for title,before,after,detail in [
        ('Single edit',work(old)['s1'],work(new)['s1'],'Cube generations'),
        ('First drag frame',fmt(drag0['firstFrame']),fmt(drag['firstFrame']),'CPU milliseconds'),
        ('Visible terrain',ms(old,'centerGPU'),ms(new,'centerGPU'),'ms to changed center sample'),
        ('Vegetation',ms(old,'grassReady'),ms(new,'grassReady'),'ms to stable draws')])
style="""body{max-width:1440px;margin:auto;padding:4vw;background:#11191b;color:#e4eeea;font:16px/1.55 system-ui}
h1{font-size:clamp(34px,5vw,68px);line-height:1.02;margin:.35em 0}h2{margin:2em 0 .4em}small{font:600 13px ui-monospace,monospace;letter-spacing:.14em;color:#9ccec2}
p{max-width:96ch;color:#c5d4d2}a{color:#a6e6ce;text-decoration-thickness:1px;text-underline-offset:4px}
nav{display:flex;gap:16px;flex-wrap:wrap;margin:30px 0}nav a{padding:12px 16px;background:#b8f3cf;color:#13221b;border-radius:4px;text-decoration:none;font-weight:650}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(235px,1fr));gap:12px}
article{background:#1c292a;padding:20px;color:#b6cdca;border-top:2px solid #83c9b8}
strong{font-size:clamp(24px,2.2vw,36px);font-weight:550;display:block;color:#f3f8f6;letter-spacing:-.04em}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid #344142;padding:10px 8px;text-align:right;white-space:nowrap}th{color:#acc4bf;background:#1d2729;font-size:13px}
td:first-child,th:first-child{text-align:left}tr:hover td{background:#273536}em{font-style:normal;color:#ffca8d}"""
parity_rows=[[k,r['first']['islandRoots'],r['after']['islandRoots'],r['incremental']['composed'],
              r['incremental']['s1'],r['full']['s1'],r['after']['anchorCount'],'Matched']
             for k,r in parity.items()]
caps=[['Single',work(old),work(new)],['Drag',work(drag0),work(drag)]]
budget=[]
for label,b,c in caps:
    tiny=work(a['final-151-on-'+label.lower()+'-tiny'])
    budget.append([label,b['s1'],c['s1'],b['composed'],c['composed'],b['nearMin'],c['nearMin'],c['maxBatch'],tiny['maxBatch']])
    assert tiny['maxBatch']<=2 and c['maxBatch']<=32
retail=''
if all(f'release-151-on-{case}-retail' in a for case in ('single','drag')):
    spans=[]
    for case in ('single','drag'):
        trial=f'release-151-on-{case}-retail'
        capture=a[trial]['active']
        spans.append([f'<a href="reports/{trial}/run.json">{case.title()}</a>',three(capture['Frame']),three(capture['graphics'])])
    retail='<h2>Manual build cross-check</h2><p>Grass CSV and layer profiling were disabled. Native frame timing stayed enabled. These extra runs keep the same inputs and windows. Vegetation recovery counters are unavailable in this mode.</p>'+table(['Action','CPU P95 / P99 / max','GPU P95 / P99 / max'],spans)
page=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ISOLITH · Excavation timing</title><style>{style}</style>
<small>ISOLITH　 /　 WAVE 15.1　 /　 NATIVE DX12　 /　 RTX 5070</small>
<h1>Excavation and vegetation</h1>
<p>The original 175.609 ms timer followed the terrain worker. The first interactive preview had a separate cold-start stall. The comparison below includes all input frames, including the first press. All times are milliseconds.</p>
<nav><a href="timing.html">Explore frame timelines ↗</a><a href="orientation.html">Compare cave views ↗</a><a href="integration/docs/w151-excavation.md">Investigation notes ↗</a></nav>
<section>{cards()}</section>
<h2>Where time went</h2>
<p>The original input frame took 40.088 ms including 35.312 ms in Present. GPU graphics took 5.972 ms. The historical job has no child timestamps. On the instrumented capture replay, 139.880 ms of the 186.755 ms worker time went to voxel staging and 46.743 ms to journal commit. Runtime shader compilation accounted for 95.808 ms inside staging. The same capture route took 60.836 ms on the worker with prebuilt kernels and eager initialization.</p>
<p>Interactive sculpting waits for the brush preview. The first instrumented drag spent 117.256 ms in that wait. A separate cold-start stall appeared even with vegetation disabled. The matched final drag still waited 14.360 ms on the first press. Vegetation has no dedicated CPU wait. Its generation and drawing consume GPU time.</p>
<h2>Single excavation</h2>
<p>Frames 70–259. Center is the first sustained change in the GPU terrain sample at screen center. Plants measures stable draw counts. Queues covers terrain refresh, pending materials and vegetation. GI is the first sampled zero pending count after those queues settled. Present Δ measures return-to-return time. Click a scene for its replay receipt.</p>
{results('single')}
<h2>Continuous sculpting</h2>
<p>Frames 70–179. The active drag includes inversion and misses. Release is frame 180. Undo and redo follow at 226 and 271. Lighting still had pending work at the last sample before undo. Temporal rendering continues after edit work drains.</p>
{results('drag')}
<p>CPU includes waits. GPU is the graphics span only. The compute queue can overlap it. Percentiles use nearest rank. Dashes indicate no observed event or an inapplicable metric. The three earlier-release controls repeat unchanged. The Wave 15 reader requires a 90° ceiling on four slope intervals. The 15.1 timing scenes keep the original ranges.</p>
{retail}
<h2>What the brush regenerated</h2>
{table(['Window','Old cubes','New cubes','Old pages','New pages','Old near min','New near min','Peak / 32','Peak / 2'],budget)}
<p>Each page has 64 cubes. Eight invalidated pages reopened 512 positions. Feedback rejected 415 empty cubes, requiring 415 replacement allocations, for 927 total. Current grants prioritize edited cubes. A pending source suppresses affected draws until their inputs are ready.</p>
<p>With a two-cube limit the extended drag never exceeded two grants after press. After undo and redo the last grant landed at frame 966. The final 16 phases matched the default placement counts, sampled anchor fingerprints and blade and model draw counts. <a href="reports/final-151-on-drag-tiny-long-light/grass.csv">Stress counters</a></p>
<h2>Cold rebuild checks</h2>
{table(['Edit','Island after first edit','Island at end','Pages','Cubes','Cold cubes','Final roots','16 phases'],parity_rows)}
<p>Island counts cover an air volume above the ridge. The cut case targets the original ridge instead. Rebuilds clear placement and density caches at frame 300. All 16 matched phases compare root and rule fingerprints, blade and mesh draw counts and mesh triangle totals.</p>
<h2>Ceiling grass</h2>
<p>Isolated blades on the ceiling came from the floor above it. The old fragment depth check let them show through the rock. Both renderers now compare explicit clip W with terrain depth. They also share one signed slope test based on the outward density gradient. The review preset narrows the ShortGrass mesh from 55–125° to 0–55°. The timed scenes preserve authored ranges.</p>
<p><a href="orientation.html">Inspect floor, wall and ceiling captures</a> · <a href="../S03/index.html">Open the held Wave 15.1 gallery</a></p>
<h2>What still needs attention</h2>
<p><em>Device removal remains unresolved.</em> Two earlier runs reported a hang near sampler initialization. Moving queue setup to startup removed this overlap. No assignment of driver or engine fault is justified by those records.</p>
<p>Screenshot export synchronously flushes the GPU and writes PNGs. The original capture at frame 84 lasted 500.067 ms. Inspect the full capture runs separately in the timeline viewer. Normal frame statistics use matched runs without screenshots or Nsight overhead.</p>
<p><a href="reports/latency.json">Detailed statistics</a> · <a href="reports/parity.json">Cache checks</a> · <a href="reports/nsight.json">Nsight calls</a> · <a href="reports/pre-151-on-single-nsys/capture.nsys-rep">Before trace</a> · <a href="reports/post-151-on-single-nsys/capture.nsys-rep">After trace</a></p></html>"""
(root.parent/'index.html').write_text(page,encoding='utf-8')
