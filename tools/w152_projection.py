"""Separate actual projected tile signal from the effect of adding grain."""
from w152_crossover import inputs, LUT, read_png, np, json, Path, STEPS
from w152_granularity import VIEWS, visual_case

def measure(root):
    cases={k:inputs(root/f'speed-{k}-visual',k,True) for k in 'BCG'}
    if any(c['camera']!=cases['B']['camera'] for c in cases.values()):
        raise ValueError('Projection cameras differ')
    def frame(key,channel):
        return LUT[read_png(root,cases[key],channel+str(level))]
    result=[]
    for level in sorted(STEPS):
        valid=[]
        for k in cases:
            mask=frame(k,'level')
            valid.append((mask[...,2]>.75)&(abs(mask[...,1]*12-level)<.15))
        exact=np.logical_and.reduce(valid)
        row=dict(lod=level,share=float(exact.mean()),pixels=int(exact.sum()),mPitch=2000/(128*32*32*16)*2**level)
        if exact.any():
            base=frame('G','albedo')[exact]
            for k in 'BC':
                delta=frame(k,'albedo')[exact]-base
                d=np.abs(delta).mean(axis=1)
                row[k]=dict(mae=float(d.mean()),p95=float(np.percentile(d,95)),
                            rms=float(np.sqrt(np.square(delta).mean())),
                            fraction=float((d>1/255).mean()),bias=delta.mean(axis=0,dtype=np.float64).tolist())
        result.append(row)
    def low(r):
        return r['share']>=.95 and all(r[k]['mae']<.0005 and r[k]['p95']<1/255 for k in 'BC')
    choice=next((i for i in range(12) if all(map(low,result[i:]))),None)
    data=dict(levels=result,threshold=choice)
    if (root/'soil-E-visual/engine.log').exists():
        data['soil']={}
        base=visual_case(root/'texture-E-visual','E')
        treatment=visual_case(root/'soil-E-visual','E')
        if treatment['poses']!=base['poses']: raise ValueError('Unmatched soil views')
        for view in VIEWS:
            table={}
            for channel in ['mask','albedo','lit']:
                delta=LUT[read_png(root,treatment,channel+view)]-LUT[read_png(root,base,channel+view)]
                table[channel]=dict(mae=float(np.abs(delta).mean()),bias=delta.mean(axis=(0,1),dtype=np.float64).tolist())
            data['soil'][view]=table
    return data

def render(root):
    data=measure(root)
    (root/'projection.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    rows=[]
    largest=max((r[k]['mae'] for r in data['levels'] for k in 'BC' if k in r),default=0)
    for r in data['levels']:
        text=f"<tr><td>{r['lod']}</td><td>{1000*r['mPitch']:.2f}</td><td>{r['share']:.1%}</td>"
        for k in 'BC':
            if k not in r:
                text+='<td colspan=3>Unresolved</td>'
                continue
            sample=r[k]
            percent=sample['mae']/(largest or 1)*100
            text+=f"""<td><div class="{k}" style="width:{percent:.2f}%"></div>{sample['mae']:.6f}</td>
            <td>{sample['p95']:.6f}</td><td>{sample['fraction']:.2%}</td>"""
        rows.append(text+'</tr>')
    threshold=data['threshold']
    headline='No sustained low-signal range' if threshold is None else 'Low signal from LOD '+str(threshold)
    page="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
    <title>ISOLITH · Projection signal</title><style>body{background:#101a20;color:#e0efed;font:16px/1.6 Segoe UI,sans-serif;margin:4% auto;width:min(1100px,92%)}
    a{color:#8cdbc7}nav{display:flex;gap:2em}h1{font:500 42px/1.2 Segoe UI,sans-serif}section{overflow:auto}
    table{width:100%;text-align:right;font:15px Consolas,monospace;border-collapse:collapse}td,th{border-bottom:1px solid #36505a;padding:10px}th,p{color:#b3c8cf}
    .B,.C{height:4px;background:#84e5c7;margin:0 0 5px auto}.C{background:#e6b171}td:nth-child(4),td:nth-child(7){width:17%}</style>
    <nav><a href="index.html">Review</a><a href="crossover.html">GPU crossover</a><a href="projection.json">Measurements</a></nav>
    <h1>"""+headline+"""</h1>
    <p>How much does projecting the patch change the rendered surface? Compare B and C to G, the same full-density statistical albedo with cluster variation disabled. No procedural grain, soil influence or visible geometry enters this comparison. Only receivers that resolved the requested level in all three frames are included.</p>
    <p>The first qualifying level and all coarser levels must have at least 95% common exact pixels, mean absolute linear RGB error below 0.0005 and 95th percentile below 1/255 for both projections. This is a numerical screen for small differences at one camera. It cannot establish perceptual equivalence or a performance win. The separate GPU study also tests the cost and appearance of added grain.</p>
    <section><table><tr><th>LOD</th><th>mm</th><th>Exact</th><th>2048 MAE</th><th>P95</th><th>Over 1/255</th><th>1024 MAE</th><th>P95</th><th>Over 1/255</th></tr>"""+''.join(rows)+"""</table></section>
    <p>The scale is linear and shared between columns. Samples come from 8-bit captures decoded with power 2.2. Small changes can land below the quantization step. Changes to streamed geology, jitter and partial residency can also affect comparisons. The JSON contains signed mean differences, RMS and a separate exposed-soil experiment.</p>"""
    (root/'projection.html').write_text(page,encoding='utf8')
    print(headline)

if __name__=='__main__':render(Path.cwd().parent/'reports')
