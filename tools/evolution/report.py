"""Assemble the registry and interactive report from raw evidence, offline."""
from pathlib import Path
import csv,json,sys,statistics as stats,math,hashlib
from stages import NOTES

root=Path(sys.argv[1])
def read(name):
    return json.loads((root/name).read_text())
def rows(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))

groups=['Ref','A1 B1 C1 D1 E1 F1 S1 S2 S3 S4 S5 S6 S7 S8','A2 B2 D2 D3 E2 F2 S9',
        'X1 X2 X3 X4 X5 X6','R4 P1 P2 P3 P4','R5 P5 P6 P7a P8','R6 P9 P10 P11 P12','R7 P13 P14 P14b P15 P16']
parents=dict(D3='D1',E2='E1',X1='B1 E2',X2='X1 F2',X3='X1 S2',X4='X1 D3',X5='X1 S6',X6='X1 C1',
             R4='X1',R5='X1',R6='X6',R7='X1',P7a='P4 P1',P8='P4 P3',P9='X6 P1 P4',P10='X6 P1 P2',
             P11='P8 P1 C1',P12='P8 P1 C1',P13='P11',P14='P12',P14b='P14',P15='P11 P6',P16='P11 P2 P7a')
for i in range(1,7):parents['P'+str(i)]='X1'
notes=dict(P14b='Blend projected faces near center to remove hard switches',Ref='Frozen Wave 12.1 generator',X1='Signed hash factoring + scalar axial detail',X2='X1 + conservative fracture and bank bounds',
           X3='X1 + shorten control lifetimes',X4='X1 + shared integer block keys',X5='X1 + broadcast uniform header and normalization',
           X6='X1 + Morton lane order',P7a='Full neighborhoods + tighter band and fracture bounds + noise-only hash',
           P9='Morton + shortened noise hash + fitted oblique planes',P10='Morton + shortened noise hash + relaxed wave math',
           S9='Stream a single candidate through flattened block traversal')
sizes=[128,512,2048,8192]
def summarize(file):
    data=rows(file)
    out={}
    for name in dict.fromkeys(r['id'] for r in data):
        lines=[r for r in data if r['id']==name]
        timed=[r for r in lines if int(r['round'])>=0]
        vals={k:[float(r[k]) for r in timed] for k in ('bake_us','barrier_us','detail_us','total_us')}
        med={k:stats.median(v) for k,v in vals.items()}
        paired=[a/b for a,b in zip(out.get('Ref',{}).get('samples',vals['total_us']),vals['total_us'])]
        out[name]=dict(**med,samples=vals['total_us'],paired=paired,speed=stats.median(paired),
                       pps=1e6*int(timed[0]['pages'])/med['total_us'],bytes=max(int(r['different_bytes']) for r in lines),
                       unstable=max(int(r.get('unstable_bytes',0)) for r in lines),raw=file)
    return out
runs={g:{n:summarize(f'g{g}-{n}.csv') for n in sizes} for g in range(1,len(groups))}
for n in sizes:runs[7][n]['P14b']=summarize(f'fix-{n}.csv')['P14b']
quality=read('recheck-quality.json')
quality['P14b']=read('fixqa-quality.json')['P14b']
quality.update(read('prior-quality.json'))
for g in range(4,len(groups)):
    quality.update(read(f'g{g}qa-quality.json'))
validation={k:read(k+'qa-quality.json') for k in ('hold','blind','reserve')}
validation['blind'].update(read('outlier-quality.json'))
regen=summarize('recheck.csv')
# Pair timing with a transparent scalar summary of sampled errors. Store
# unscaled component metrics too so readers can make a different trade.
def cost(q):
    return (q['delta_e76_mean']+q['normal_deg_mean']+100*q['height_relative_mean']+
            100*q['ao_mean']+100*q['spectrum_relative_l1']+100*q['pal_tv']+100*q['seam_height_mean'])/7
registry=[]
for g,ids in enumerate(groups):
    for name in ids.split():
        result={n:runs[g or 1][n][name] for n in sizes}
        meta=read(name+'/build.json')
        q=quality[name]
        tests={k:v[name] for k,v in validation.items() if name in v}
        mismatch=max([t['bytes'] for t in result.values()]+[v['different_bytes'] for v in tests.values()]+[q['different_bytes']])
        approx=mismatch>0 or name.startswith('P')
        unstable=max([t['unstable'] for t in result.values()]+[regen.get(name,{}).get('unstable',0)])
        bad=unstable or any(t['nonfinite'] or t['corrupt'] or t['differentiation_lost'] for t in [q,*tests.values()])
        tier=('Rejected' if bad else 'Exact' if not approx else 'Aggressive' if q['normal_deg_mean']>1 or q['delta_e76_mean']>1 else
              'High quality' if max(v['height_relative_max'] for v in [q,*tests.values()])>.1 or q['normal_deg_mean']>.05 else 'Near match')
        cause='Frozen reference' if not g else 'Hard gate failed' if bad else 'Slower than the paired reference' if result[8192]['speed']<1 else 'Kept as a measured alternative'
        if name=='P14':cause='Superseded by P14b to smooth the center face switch'
        if name=='P14b':cause='Fastest experimental shader. Excess visible shape changes'
        if name in ('P8','P9','P12','P4'):cause='Experimental only. Visible sediment or relief changes'
        if name in ('P11','P13','P15','P16'):cause='Restricted search. Review coarse outliers before any use'
        if name in ('P11','P16'):cause='Held back. Coarse height jump of 0.278 at a page face'
        if name=='P13':cause='Reduced plane support changes stone shapes'
        if name=='P6':cause='Material and palette drift under the cheaper site hash'
        if name=='X6':cause='Exact finalist. Matched both held-out sets'
        if name=='P7a':cause='Selected in d3dffc8. Full site neighborhoods retained'
        if name in ('B1','E1','E2','X1'):cause='Selected for crossover'
        if name in ('R4','R5'):cause='Exact attempt changed outputs. Retained as approximate'
        registry.append(dict(id=name,generation=g,parents=parents.get(name,'Ref' if g else '').split(),
            description=notes.get(name,meta['subject']),commit=meta['commit'],stages=meta['stages'],
            classification='APPROXIMATE' if approx else 'EXACT',tier=tier,metrics=result,quality=q,
            qualitySet='p512' if name in regen and name not in read('prior-quality.json') and name!='Ref' else 'p2048',
            unstable=unstable,validation=tests,reason=cause,cost=cost(q),failed=bool(bad or name in ('P11','P16','P14'))))
def front(entries):
    ordered=sorted((e for e in entries if not e['failed']),key=lambda e:(e['cost'],-e['metrics'][8192]['speed']))
    names=[]
    speed=0
    for e in ordered:
        if e['metrics'][8192]['speed']>speed:
            speed=e['metrics'][8192]['speed']
            names.append(e['id'])
    return names
for g in range(1,len(groups)):
    points=[e for e in registry if e['generation']<=g]
    ids=front(points)
    print(g,ids)
    for e in points:
        if e['id'] in ids:e.setdefault('frontier',[]).append(g)
    (root/f'g{g}-registry.json').write_text(json.dumps(points,indent=2))
(root/'registry.json').write_text(json.dumps(registry,indent=2))

controls={}
for entry in registry:
    for m in entry['metrics'].values():
        if m['raw'] not in controls:controls[m['raw']]=summarize(m['raw'])['Ref']['total_us']
stages={n:summarize(f'stages-{n}.csv') for n in sizes}
routes=[]
for file in sorted(root.glob('paired/*/summary.json')):
    item=json.loads(file.read_text())
    item['path']=file.parent.relative_to(root).as_posix()
    routes.append(item)
def rank(v):
    order=['Ref','X6','P7a']
    return v['scene'],v['pool'],v['trial'],order[::1-2*v['trial']].index(v['id'])
routes.sort(key=rank)
bundle=dict(entries=registry,notes=NOTES,counts=read('counts.json'),reuse=read('reuse.json'),controls=controls,stages=stages,routes=routes,
            images=read('plate-render.json')['candidates'],
            decision='P7a retains the full site searches and every sediment plane. It gives the best balance among the two finalists. X6 preserves the reference bytes. The fastest experimental results alter loose stone shapes and fall short of the 2× research target.',
            routeSummary=f'{len(routes)} of 24 matched runs completed. Reverse-order runs are shown separately.')
if len(routes)==24:
    def sums(tag,phase,key):
        return sum(v[phase][key] for v in routes if v['id']==tag)
    def cost_per_page(tag):
        return sums(tag,'stationary','bake_ms')*1000/sums(tag,'stationary','pages')
    def avg(tag,phase,key):
        return stats.mean(v[phase]['gpu'][key] for v in routes if v['id']==tag)
    ref=cost_per_page('Ref')
    win=cost_per_page('P7a')
    bundle['routeSummary']=(f"Across eight stationary windows per version, the measured Bake cost per published page went from {ref:.2f} to {win:.2f} µs with P7a ({ref/win:.3f}×). "
        f"The mean of flight GPU P95s moved from {avg('Ref','flight','p95'):.2f} to {avg('P7a','flight','p95'):.2f} ms. "
        "Two runs per configuration give limited evidence about small differences in frame latency.")
    print(bundle['routeSummary'])
(root/'editor.json').write_text(json.dumps(routes,indent=2))
template=Path(__file__).with_name('report.html').read_text(encoding='utf-8')
(root/'index.html').write_text(template.replace('__DATA__',json.dumps(bundle,separators=(',',':'),allow_nan=False).replace('</','<\\/')),encoding='utf-8')
