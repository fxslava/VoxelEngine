"""Audit chunked material captures offline. Give the directory containing the case folders."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from w12_footprint import main as footprint
from w12_review import table,figure,read,records
from w12_residency import frame_ms

def stats(v):
    if not v: return None
    return dict(n=len(v),**{k:round(float(q),6) for k,q in
        zip(('median','p95','p99'),np.percentile(v,[50,95,99]))})

def audit(p):
    receipt=read(p/'run.json')
    env=receipt['env']
    if not receipt['ok'] or env['ISOLITH_GEO_TILING']!='8' or env['ISOLITH_GEO_AUTOMATIC']!='1':
        raise ValueError(f'Bad receipt {p}')
    if not (p/'footprint.json').exists():
        footprint(p)
    image=read(p/'footprint.json')
    rows=sorted(records(p/'materials.csv'),key=lambda x:int(x['frame']))
    trace=records(p/'profile.csv.frames.csv')
    gpu=frame_ms(trace)
    lit=image['frames']['lit']
    end=lit-3
    r=next(r for r in rows if int(r['frame'])==lit)
    num=lambda k:int(r[k])
    edge=num('chunk_edge')
    shift=int(env['ISOLITH_GEO_REFINEMENT'])
    slots=num('pool_slots')
    assert num('decoded_bytes')+num('height_bytes')==slots*1280
    assert num('chunk_bytes')==num('chunk_capacity')*edge**3*4
    useful=num('active')-num('spill_pages')
    entries=num('chunk_live')*edge**3
    assert not edge or useful<=entries
    assert all(int(x['visible_pixels'])==sum(int(x[k]) for k in ['exact_pixels','fallback_pixels','uncovered_pixels']) for x in rows)
    def phase(start,stop):
        rs=[x for x in rows if start<=int(x['frame'])<=stop]
        total=lambda k:sum(int(x[k]) for x in rs)
        visible=max(1,total('visible_pixels'))
        timing={}
        for scope in ('Material feedback','Material pixel coverage','Material decode','Geology gradients and AO',
                      'Material index publication','Lighting_Pass','Material_Residency'):
            timing[scope]=stats([float(x['duration_ms']) for x in trace if x['lane'].startswith('GPU')
                              and x['scope']==scope and start<=int(x['frame'])+1<=stop])
        return dict(frames=[start,stop],gpu=stats([ms for n,ms in gpu.items() if start<=n<=stop]),
                    passes=timing,generated=total('generated'),evicted=total('evicted'),patches=total('index_patches'),
                    decodeMs=sum(float(x['gpu_us']) for x in rs)*.001,
                    misses=total('misses'),overflows=total('feedback_overflow'),
                    visible=total('visible_pixels'),uncovered=total('uncovered_pixels'),
                    exactPct=100*total('exact_pixels')/visible,fallbackPct=100*total('fallback_pixels')/visible)
    first=next((int(x['frame']) for x in rows if int(x['visible_pixels'])>0 and
                x['visible_pixels']==x['exact_pixels'] and int(x['frame'])>=3),None)
    peak=lambda k:max(int(x[k]) for x in rows)
    totalDrop=sum(max(0,int(x['request_keys'])-int(x['request_limit'])) for x in rows)
    totalOverflow=sum(int(x['feedback_overflow']) for x in rows)
    assert totalDrop<=totalOverflow
    captures={}
    for name,i in image['frames'].items():
        with Image.open(p/f'frame-{i}.png') as im:
            captures[name]=hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
    result=dict(name=p.name,exe=receipt.get('exe'),edge=edge,shift=shift,
        target=float(env['ISOLITH_GEO_TEXELS']),bias=float(env['ISOLITH_GEO_LOD_BIAS']),
        pitchMm=2000000/(65536<<shift),geometryRatio=16<<shift,axisResolution=65536<<shift,
        maxLod=7,minLod=-shift,budget=int(env['ISOLITH_MATERIAL_POOL_MIB']),slots=slots,
        materialBytes=slots*1280,peakActive=peak('active'),litActive=num('active'),
        indexBytes=num('index_bytes'),indexAllocated=(num('index_bytes')+65535)//65536*65536,
        chunkBytes=num('chunk_bytes'),spillBytes=num('spill_bytes'),previewBytes=4*slots,
        directoryBytes=num('index_bytes')-num('chunk_bytes')-num('spill_bytes')-4*slots,
        chunkCount=num('chunk_live'),chunkCapacity=num('chunk_capacity'),spillPages=num('spill_pages'),
        spillChunks=num('spill_chunks'),chunkClears=sum(int(x['chunk_clears']) for x in rows),
        occupiedPct=100*useful/entries if entries else None,
        fragmentedBytes=4*(entries-useful) if entries else 0,
        cpuBytes=peak('cpu_metadata_bytes'),scratchBytes=peak('scratch_bytes'),
        peakKeys=peak('request_keys'),keyCapacity=num('request_limit'),readbackBytes=num('readback_bytes'),
        overflow=totalOverflow,droppedListKeys=totalDrop,otherRejectedAttempts=totalOverflow-totalDrop,
        firstExact=first,cold=phase(1,30),tail=phase(end-17,end),postLatency=phase(3,end),
        full=phase(1,int(rows[-1]['frame'])),image=image,hashes=captures)
    log=(p/'engine.log').read_text(errors='replace')
    physical=re.search(r'allocation pool=(\d+) height=(\d+) table=(\d+)',log)
    if not physical or int(physical[1])+int(physical[2])!=result['materialBytes'] or int(physical[3])!=result['indexAllocated']:
        raise ValueError(f'Physical allocation differs from trace in {p}')
    if p.name=='flight':
        result['flight']=phase(29,46)
        result['sculpt']=phase(68,96)
    return result

def panel(root,data,names,filename):
    w,h=636,358
    out=Image.new('RGB',(w*2+36,(h+63)*2+54),'#11191e')
    pen=ImageDraw.Draw(out)
    title=ImageFont.truetype('segoeuib.ttf',22)
    sub=ImageFont.truetype('segoeui.ttf',16)
    pen.text((12,8),'Mountain    /    8×    /    screen-space LOD    /    0.5 texel per pixel    /    256 MiB',font=title,fill='#d7eded')
    for i,name in enumerate(names):
        x,y=12+(w+12)*(i%2),46+(h+63)*(i//2)
        d=data[name]
        im=Image.open(root/name/f"frame-{d['image']['frames']['lit']}.png").convert('RGB')
        out.paste(im.resize((w,h),Image.Resampling.LANCZOS),(x,y))
        pen.text((x,y+h+2),f"LOD −{d['shift']}    /    {d['pitchMm']:.3f} mm limit    /    {d['geometryRatio']} per geometry voxel",font=title,fill='#f7cba4')
        pen.text((x,y+h+33),f"Resolved P05  {d['image']['resolvedLod']['p05']:.2f}     •     {d['tail']['exactPct']:.3f}% exact     •     {d['tail']['gpu']['median']:.2f} ms GPU",font=sub,fill='#dcdfdf')
    out.save(root/filename,quality=96,subsampling=0)

def page(root,d):
    html=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Wave 12 · Sparse material addressing</title><style>
*{box-sizing:border-box}body{max-width:1390px;padding:3vw;margin:auto;background:#111719;color:#e3e8e9;font:16px/1.53 "Segoe UI",sans-serif}
h1,h2{letter-spacing:-.03em;line-height:1.04;font-weight:600}h1{font-size:clamp(34px,6vw,78px);margin:18px 0}
h2{font-size:clamp(25px,3vw,39px);margin:46px 0 16px;padding-top:20px;border-top:1px solid #405057}
a{color:#a7dfdb;text-underline-offset:4px}small,b,summary{color:#f7cba4}summary{cursor:pointer}p{max-width:88ch;color:#becdd0}
figure{margin:0}img{width:100%;display:block}figcaption{padding:9px 0 18px;color:#cad6da}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(345px,100%),1fr));gap:16px}
.scroll{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:9px 10px;border-bottom:1px solid #364344}
th{font-weight:500;color:#aed3d2}td:first-child,th:first-child{text-align:left}details{margin:12px 0}
</style><main><small>ISOLITH　/　WAVE 12　/　INTEL UHD 630　/　DX12 RELEASE</small>
<h1>Projected material detail</h1>
<p>8× geology, fixed world masks and independent material LOD. Signed levels extend down to −5. The coarsest level stays at +7. Each visible filter can request a fine brick directly. Missing owners fall back to complete resident ancestors.</p>
<p><a href="../index.html">Pre-indirection gallery</a>　·　<a href="metrics.json">Machine-readable evidence</a>　·　<a href="#memory">Memory</a>　·　<a href="#performance">GPU time</a>　·　<a href="#diagnostics">Diagnostics</a></p>''']
    add=html.append
    def link(n):
        return f'<a href="#case-{n}">{n}</a>'
    def lit(n):
        return n+'/frame-'+str(d[n]['image']['frames']['lit'])+'.png'
    add('<div class="grid">')
    add(figure('../sampling/base/frame-149.png','Previous distance rule · 30.52 mm finest pitch'))
    add(figure(lit('edge8'),'Projected · 0.5 texel per pixel · 3.81 mm limit'))
    add(figure(lit('target'),'Projected · 1 texel per pixel · 0.95 mm limit'))
    add('</div>')
    add('<h2>Finer limits at the same target</h2>')
    add(figure('pitches.jpg','Fixed camera and lighting. Filtering chooses the required pitch locally. The finest addressable level need not appear in the frame.'))
    add('<p>Major-axis derivatives come from neighboring continuous 3D terrain positions before PageID rounding. Signed LOD and measured density use adjacent-level filtering. The PNG encoding quantizes LOD to 12/255 of a level and density to 16/255 in log₂ units. The last column uses the reciprocal of the decoded median.</p>')
    rows=[]
    for n,v in d.items():
        i=v['image']
        rows.append([link(n),f"{v['axisResolution']:,}",v['geometryRatio'],f"{v['pitchMm']:.3f}",v['target'],
                     f"{i['requestedLod']['p50']:.2f}",f"{i['resolvedLod']['p50']:.2f}",
                     f"{i['resolvedLod']['p05']:.2f}",f"{1/i['resolvedTexelsPerPixel']['p50']:.2f}"])
    add(table('Run|Logical axis|Per voxel|Limit mm|Texels/px|Request P50|Resolve P50|Resolve P05|Px/texel',rows))
    add('<h2 id="memory">Physical storage</h2><p>Material storage includes 20 B per voxel and 1,280 B per 4³ page. The index allocation includes the sparse hash directory, the independent chunk pool, bounded spill links, preview colors and 64 KiB resource alignment. A flat control has no chunks. Occupancy counts live entries inside assigned chunks. Fragmentation counts unused cells inside those chunks, excluding free chunks. All numbers use the lit frame unless marked peak.</p>')
    mib=lambda v:f'{v/1048576:.2f}'
    rows=[]
    for n,v in d.items():
        occ='—' if v['occupiedPct'] is None else f"{v['occupiedPct']:.2f}"
        rows.append([link(n),v['edge'],mib(v['materialBytes']),f"{v['slots']:,}",f"{v['litActive']:,}",mib(v['indexAllocated']),
                     mib(v['chunkBytes']),f"{v['chunkCount']:,} / {v['chunkCapacity']:,}",occ,
                     mib(v['fragmentedBytes']),v['spillPages'],mib(v['scratchBytes']),mib(v['cpuBytes'])])
    add(table('Run|Edge|Pool MiB|Slots|Active|Index MiB|Chunks MiB|Live / reserved|Used %|Holes MiB|Spill pages|Peak scratch|Peak host',rows))
    add('<h2 id="performance">Demand and timing</h2><p>Cold is frames 1–30. Tail is the 18 shaded frames before the diagnostic sequence. A tail with ongoing generation is still converging. First exact is the first fully resolved frame after the two-frame feedback delay. The coverage column times the instrumented complete-footprint lookup including derivatives, traversal and counters. It is a proxy for translation cost. Lighting performs its own lookups. The total GPU frame includes this optional diagnostic pass.</p>')
    rows=[]
    for n,v in d.items():
        tail=v['tail']
        ms=tail['passes']
        def timing(key):
            return f"{ms[key]['median']:.3f}" if ms[key] else '—'
        rows.append([link(n),v['firstExact'] or '—',f"{v['cold']['gpu']['median']:.2f}",
                     *[f"{tail['gpu'][k]:.2f}" for k in ('median','p95','p99')],
                     timing('Material pixel coverage'),timing('Material feedback'),timing('Lighting_Pass'),
                     f"{tail['generated']:,}",f"{tail['exactPct']:.4f}",f"{tail['fallbackPct']:.4f}",tail['uncovered']])
    add(table('Run|First exact|Cold ms|Tail ms|P95|P99|Coverage|Feedback|Light|Generated|Exact %|Parent %|Holes',rows))
    add('<p>All-frame counters include startup. Rejected attempts count bounded probing and range failures. They may include repeated attempts for a key. Dropped list keys count successful unique insertions beyond the append capacity. The final column excludes the first two frames and the diagnostic sequence.</p>')
    add(table('Run|Peak unique|Queue|Overflow events|Dropped list keys|Other rejects|Page fills|Evictions|Decode ms total|Uncovered after delay',
              [[link(n),v['peakKeys'],v['keyCapacity'],v['overflow'],v['droppedListKeys'],v['otherRejectedAttempts'],
                v['full']['generated'],v['full']['evicted'],f"{v['full']['decodeMs']:.1f}",v['postLatency']['uncovered']]
               for n,v in d.items()]))
    add('<h2>Motion, cuts and fallback</h2>')
    for n in ('flight','sculpt'):
        phase=d['flight'][n]
        add(f"<p>{n.title()} · {phase['exactPct']:.3f}% exact, {phase['fallbackPct']:.3f}% fallback, {phase['uncovered']:,} uncovered pixel samples over {phase['visible']:,}. Median GPU time {phase['gpu']['median']:.2f} ms.</p>")
    add('<div class="grid">'+figure(lit('cave'),'MountainCaves')+figure(lit('steep'),'Steep face')+
        figure(lit('extreme'),'Extreme approach')+'</div>')
    add('<div class="grid">'+figure('flight/frame-46.png','Rapid lateral flight')+
        figure('flight/frame-90.png','Subtracted surface during recovery')+'</div>')
    add('<p><b>Review recommendation</b> The 4³ layout had the highest occupancy in the comparison. Use the 128-sample limit and 0.5 texel per pixel for the 256 MiB scene launcher. Use the 512 MiB inspection launcher for the 1.0 target. Keep the 64 MiB pool as a capacity control. No production signoff while cold-start gaps, motion fallback and severe-pressure churn remain.</p>')
    add('<h2 id="diagnostics">Native captures and traces</h2><p>Click a heading to inspect a run. The shaded view and each diagnostic come from successive frames. Small camera jitter can change individual edge pixels. The two density channels are from a single frame.</p>')
    for n,v in d.items():
        add(f'<section id="case-{n}"><details><summary>{n} · {v["pitchMm"]:.3f} mm limit · {v["budget"]} MiB · {v["edge"] or "Flat"} layout</summary>')
        add(figure(n+'/footprint.jpg','Top row and bottom row use the same camera. Red shows missing data, amber shows fallback or an incomplete footprint and green shows a complete footprint.'))
        add(' · '.join(f'<a href="{n}/frame-{i}.png">{label}</a>' for label,i in v['image']['frames'].items()))
        add('<p>'+' · '.join(f'<a href="{n}/{f}">{f}</a>' for f in ['run.json','footprint.json','materials.csv','profile.csv.frames.csv'])+'</p></details></section>')
    add('''<script>function select(){let s=document.getElementById(location.hash.slice(1));if(s&&s.tagName==="SECTION"){s.firstElementChild.open=true;s.scrollIntoView()}}onhashchange=select;select()</script></main></html>''')
    source=''.join(html)
    links=set(re.findall(r'(?:src|href)="([^"#]+)"',source))
    missing=[link for link in links if not (root/link).is_file()]
    if missing: raise FileNotFoundError(missing)
    (root/'index.html').write_text(source,encoding='utf-8')
    print(len(links),'links verified')

def main(root):
    names=['edge0','edge4','edge8','edge16','r2','r4','r5','pool64','pool128','pool512',
           'target','extreme','steep','cave','flight']
    data={name:audit(root/name) for name in names}
    assert len({data[n]['hashes']['lit'] for n in names[:4]})==1
    assert data['r4']['hashes']['lit']==data['r5']['hashes']['lit']
    (root/'metrics.json').write_text(json.dumps(data,indent=2))
    panel(root,data,['r2','edge8','r4','r5'],'pitches.jpg')
    page(root,data)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    main(p.parse_args().folder.resolve())
