"""Generate a local, dependency-free HTML report from collected review data."""
import argparse
import csv
import json
from pathlib import Path
import html
import re
import markdown


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def csv_rows(file):
    with file.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def link(name,file):
    return f'<a href="{file}">{html.escape(name)}</a>'


def table(head,rows):
    return ('<div class="scroll"><table><thead><tr><th>'+'</th><th>'.join(head.split('|'))+
            '</th></tr></thead><tbody>'+''.join('<tr><td>'+'</td><td>'.join(map(str,row))+
            '</td></tr>' for row in rows)+'</tbody></table></div>')


def tri(m):
    return ' / '.join(f"{m[q]:.1f}" for q in ('p50','p95','max')) if m else '—'


def windows(r,k):
    return ' / '.join(f'{float(r[k+"_"+q]):.1f}' for q in ('p50','p95','max')) if r[k+'_p50'] else '—'


def snapshot(d):
    return d.get('p50',0) if d else 0


def review(out):
    def detail(side):
        return out/'detail'/side
    sides=['before','final']
    lat={s:read(detail(s)/'latency.json')['cases'] for s in sides}
    win={s:{(r['case'],r['phase']):r for r in csv_rows(detail(s)/'windows.csv')} for s in sides}
    routes=sorted(set(k for k,_ in win['before']) & set(k for k,_ in win['final']))
    shots=read(out/'shadow-metrics.json')
    result=[]
    add=result.append
    def md(text):
        add(markdown.markdown(text,extensions=['tables','fenced_code']))
    add('<header>ISOLITH &nbsp; / &nbsp; WAVE 8.2.1 &nbsp; · &nbsp; INTEL UHD 630</header>')
    md('# Virtual geometry and directional shadows')
    add('<nav>'+''.join(link(n,u) for n,u in [('Timeline','Timeline.html'),('Shadow gallery','shadows.html'),
        ('Brush latency','#brush'),('Geometry','#mesh'),('Coverage','#coverage'),('Shadows','#sun'),
        ('Throughput','#frames'),('Reproduction','#proof')])+'</nav>')
    md('i7-8700 · 1280 × 720 · native Release DX12 · integrated profile · 512 MiB mesh pair unless labeled. '
       'Cave routes use MountainCaves revision 288 with camera fill. The other routes use Canyon. '
       'The reference is a354359 with tracing added at c63e081. Each recorded build and command is linked below.')
    cards=[]
    for k in ('CaveClay','Height','Clay'):
        if all(k in lat[s] for s in sides):
            stats=[lat[s][k]['metrics']['input_to_terrain_ms']['p50'] for s in sides]
            cards.append(f'<div>{k} · median ms<strong>{stats[0]:.0f} → {stats[1]:.0f}</strong>Input to matched page draw</div>')
    add('<div class="cards">'+''.join(cards)+'</div>')
    md('A matched draw requires a nonempty GPU body and indirect argument on the brush-center page or its ancestor. '
       'Each update is followed through later draws, including superseding revisions. This is a pipeline endpoint. '
       'The separate paired center test measures a change in rendered terrain.')
    if (out/'Findings.md').exists():
        md((out/'Findings.md').read_text(encoding='utf8'))
    add('<h2 id="brush">Brush response</h2>')
    md('Times are **P50 / P95 / maximum** in milliseconds or frames. Each stroke uses recorded input time. '
       'Heightfield strength integrates elapsed time, so two live strokes can produce different displacements. '
       'The Clay exercise includes its scripted Smooth and history actions. Brush-specific results are in the linked JSON.')
    first=[]; timing=[]; breaks=[]; quality=[]
    for k in sorted(lat['before'].keys() & lat['final'].keys()):
        for side in sides:
            d=lat[side][k]
            who=[k,side]
            m=d['metrics']
            c=d.get('center',{})
            if c.get('changed_frame'):
                first.append([*who,c['changed_frame'],c['frames'],f"{c['displacement_m']:.3f}",
                              *[f"{v:.1f}" for v in (d['first_input']['input_to_preview_ms'],c['input_to_present_ms'],
                                c['input_to_terrain_ms'],c['input_to_tonemap_ms'])]])
            timing.append([*who,d['inputs'],d['unique_draw_frames'],*[tri(m.get(n)) for n in
                ('input_to_preview_ms','input_to_terrain_ms','draw_delay_frames','input_to_tonemap_ms')]])
            breaks.append([*who,*[tri(m.get(n)) for n in ('author_pick_ms','author_dispatch_wait_ms',
                          'preview_to_plan_ms','stage_ms','compute_ms','compute_to_terrain_ms')]])
            counts=d['matches']
            quality.append([*who,*[counts.get(n,0) for n in ('exact','coalesced','unmatched','unchanged')],
                          *[tri(d['by_match'][n]['metrics'].get('input_to_terrain_ms')) for n in ('exact','coalesced')],
                          d['center_page_matches'].get('unproven',0),tri(m.get('input_to_pixel_ms'))])
    md('### First sustained surface displacement')
    md('Same view, frame and jitter phase as an idle control. Two consecutive pre-overlay world positions must move '
       'more than 1 cm or three times pre-input noise. GPU timestamps enclose the terrain and tonemap passes. '
       'Present return may precede either. None of these endpoints measures monitor scanout.')
    add(table('Replay|Build|Frame|Δ frames|Shift m|Preview|Present|Terrain GPU|Tonemap GPU',first))
    md('### Continuous edits')
    add(table('Replay|Build|Inputs|Draw frames|Preview ms|Terrain GPU ms|Frames|Tonemap GPU ms',timing))
    md('### Revision evidence')
    md('Exact requires the submitted revision. Coalesced uses a later revision of the same stroke on a covering page. '
       'The pixel column also requires the measured world-space center and LOD to map to that page. '
       'Ownership is inferred, with near-boundary ties excluded. A moving brush can leave the center. '
       'A single G-buffer sample cannot prove that each superseded dab separately survived rasterization.')
    add(table('Replay|Build|Exact|Coalesced|Unmatched|Unchanged|Exact ms|Coalesced ms|No pixel proof|Center page ms',quality))
    md('### Where time went')
    md('Whole-batch GPU timing. Timers overlap. The grant-frame plan is distinct from the first dirty nomination. '
       'Waits from multiple private submissions are summed per input. The staging measurement is a single slot.')
    add(table('Replay|Build|Pick|Brush fence|Preview → plan|Stage|Compute|Ready → terrain',breaks))
    add('<h2 id="mesh">Capacity, churn and compaction</h2>')
    md('The mesh pair divides its fixed budget equally. A survivor moving to the same numerical offset in the other buffer still costs a copy. '
       'GB is decimal payload, not measured DRAM traffic. A logical read and write may cost twice the payload before caching. '
       'A fit means a refreshed, nonempty body would fit in the previous body length. Existing caps and membership can still change. '
       'The offline append model keeps the measured demand and postpones repacking until the tail fills.')
    cap=[]; alt=[]; phase=[]; changes=[]; coverage=[]; files=[]; sensitivity=[]
    for k in routes:
        for s in sides:
            path=detail(s)/k
            a=read(path/'allocator.json')
            m,t,g=a['metrics'],a['totals'],a['stage_us']
            meta=read(path/'run.json')
            prefix=path.relative_to(out).as_posix()+'/'
            cap.append([k,s,int(m['pair_bytes']['max']/1048576+.5),int(m['capacity']['max']),int(m['required']['max']),
                       f"{m['occupied_bytes']['max']/1048576:.1f}",int(m['deferred']['max']),int(m['uncovered']['max']),
                       int(m['holes_bytes']['max']),int(m['internal_bytes']['max']),t['reuse']])
            alt.append([k,s,*[f'{t[n]/1e9:.2f}' for n in ('copy_bytes','relocated_bytes','same_offset_copy_bytes')],
                       f"{snapshot(g.get('copy_survivors'))/1000:.2f}",f"{snapshot(g.get('compaction'))/1000:.3f}",
                       f"{m['scratch_bytes']['max']/1048576:.2f}",t['append_swap'],f"{t['append_payload_bytes']/1e9:.2f}",t['class_over_budget']])
            hist=csv_rows(path/'lod.csv')
            aligned=[r for r in hist if r['sameView']=='1']
            lost=[r for r in aligned if int(r['lost'])>0]
            fam=read(path/'summary.json') if (path/'summary.json').exists() else {}
            counts=fam.get('counts',{})
            coverage.append([link(k,prefix+'lod.csv'),s,len(aligned),len(lost),sum(int(r['lost']) for r in lost),
                             max([int(r['lost']) for r in lost]+[0]),counts.get('max_p0_continuous_wait','—'),
                             counts.get('unrelated_coarse_ahead_of_focus',0) if fam else '—',
                             link('Family',prefix+'family.csv')+' · '+link('Checks',prefix+'summary.json') if fam else '—'])
            files.append([k,s,link(meta['revision'][:9],prefix+'run.json'),link('Timings',prefix+'compute.csv'),
                          link('Allocator',prefix+'allocator.csv'),link('Logs',prefix+'engine-excerpt.txt'),
                          link('DAG','paths/'+s+'-'+k+'.csv')])
            summary=read(out/'paths'/(s+'-'+k+'.json'))
            model=summary['sim']
            sensitivity.append([k,s,*[model[x] for x in ('Render_Voxel_Shells_And_Tiles','Lighting_Pass',
               'Private launch','copy_survivors','emit_caps','allocation')],summary['issues'].get('max_overlap_us',0)])
    for k,period in win['before']:
        if (k,period) not in win['final']:
            continue
        for s in sides:
            r=win[s][k,period]
            phase.append([k,period,s,r['n'],r['fps'],*[windows(r,key) for key in ('cpu','graphics','compute')],
                          r['vertices_s'],r['pages_s'],r['lod0_pct']])
            changes.append([k,period,s,*[r[n] for n in ('resident_peak','evict','generated','regen','moves','fill','clear','modified','fit')]])
    add(table('Route|Build|Pair MiB|Capacity vertices|Peak requested|Live MiB|Deferred peak|Uncovered peak|Holes B|Internal B|Reused frames',cap))
    add(table('Route|Build|Copied GB|Moved GB|Same offset GB|Copy ms|Compact ms|Scratch MiB|Sim swaps|Sim payload GB|Class overflow frames',alt))
    md('Copy and compact columns are medians when executed. All allocation tables cover the complete route including cold entry. '
       'The detailed reports include alternative size-class padding, holes, free span and per-frame payload. '
       'An unchanged frame can reuse the complete pool. A changed frame packs exact ranges and transfers retained bodies.')
    add('<details><summary>Phase-level residency, regeneration and transitions</summary>')
    md('An eviction removes a density mapping. Regeneration counts the same page and revision generated again. '
       'Moves count changed offsets of retained nonempty bodies. Fill and clear track empty ↔ nonempty transitions on continuous slots. '
       'Modified counts refreshed nonempty bodies, including revisions with no size change.')
    add(table('Route|Phase|Build|Slots|Evictions|Generated|Regenerated|Moves|Fill|Clear|Modified|Fit',changes))
    add('</details><h2 id="coverage">Raster coverage</h2>')
    md('Counts compare equal camera poses and temporal phases. Pixel loss is a diagnostic flag. During travel a matching pair may be separated by intervening movement. '
       'A gap on a previously covered static surface warrants checking the adjacent frame, LOD handoff, family and slot history. '
       'The first cold frames have no matched history. Uncovered in the capacity table is the GPU allocation result, a different test.')
    add(table('Route|Build|Matched|Loss frames|Pixel-frames|Worst loss|Max P0 wait|Other coarse grants|Page proof',coverage))
    for directory in sorted((out/'replays').glob('*')):
        report=read(directory/'summary.json')
        losses=', '.join(f"{r['raster']} ({r['lost']} px)" for r in report['lost']) or 'none'
        add('<p>'+link(directory.name,'replays/'+directory.name+'/summary.json')+f' · {report["aligned_frames"]} matched · losses {losses}</p>')
    add('<h2 id="sun">Shadow contacts and aliasing</h2>')
    md('The [comparison gallery](shadows.html) includes the individual cascades, direct light, TAA, GTAO and the depth, normal, offset and filter diagnostics. '
       'Hard-lit rectangles were selected before evaluating the correction. Values below 98% visibility indicate possible false darkening. '
       'The GPU shadow column times atlas creation. The per-tap comparison runs in composition and transport. Concurrent workload and queue preemption affect both.')
    sun=[];contacts=[]
    for name,obj in shots.items():
        roi=next((v for k,v in obj.items() if k.startswith('slope')),None)
        gpu=obj.get('gpu_ms',{})
        sun.append([name,*([f"{roi[x]['below_98_fraction']*100:.3f}%" for x in ('unfiltered','pcf')] if roi else ['—','—']),
                    obj['temporal_rgb_mae'],obj['raw_repeat_mae'],obj['direct_shadow_mae'],obj['ao_mae'],
                    gpu.get('shadow','—'),gpu.get('composition','—'),obj.get('cave_entrance',{}).get('visibility','—')])
        for key,z in obj.get('contact',{}).items():
            contacts.append([name,key,z['pixels'],z.get('light_leak',z.get('false_shadow','—')),
               *[z.get(k) if z.get(k)!=None else '—' for k in ('unshadowed_row_fraction','gap_median_m','gap_p95_m')]])
    add(table('Camera|Hard <98%|PCF <98%|TAA MAE|Repeat MAE|Sun Δ|AO Δ|Shadow ms|Compose ms|Mouth visibility',sun))
    md('Gap distances are measured on rows with a shadow. A dash may mean no shadow was found. A leak of 1 means complete failure. '
       'Clear floor reports false occlusion. The overhang and hanging cone use interior visibility. '
       'The 60 m setting changes the first split only. The original two-cascade preview normalizes the first two authored splits over the entire distance.')
    add(table('Case|Mask|Pixels|Leak|Rows missing|P50 gap m|P95 gap m',contacts))
    add('<h2 id="frames">Measured throughput</h2>')
    md('CPU includes ring waits. Graphics spans the first through last measured graphics pass. Compute spans the profiled dispatches. '
       'The queues can overlap. Cold is frames 0–44 after startup. Settle is the last 29 complete samples. '
       'Travel and return include the motion commands. FPS is reciprocal mean CPU frame time. L0 share uses phase-matched terrain pixels only.')
    add(table('Route|Phase|Build|N|FPS|CPU ms|Graphics ms|Compute ms|Body verts/s|Pages/s|L0 %',phase))
    md('### Instrumentation overhead')
    md('Separate launches with the same route. CPU and GPU figures use the built-in rolling profile and may extend past the stroke. '
       'Off keeps the engine profiler. Time adds queue and compute instrumentation, including table capture. Full also adds event and raster logging. '
       'Normal run-to-run variation can yield a negative apparent overhead. Compare identical sample scopes with [overhead.csv](overhead.csv). '
       'The candidate overhead controls use the same build before the final neighboring-page fix. They are separate from the patched edits above.')
    overhead=csv_rows(out/'overhead.csv')
    records={(r['case'],r['scope'],r['source']):r for r in overhead}
    comparisons=[]
    for k in ('Cave','Flight','Height','Clay'):
        for scope in ('CPU total','GPU frame'):
            def med(s):
                x=records.get((k,scope,s))
                return round(float(x['median']),2) if x else '—'
            values=list(map(med,['clean-before','timed-before','before','clean-final','final']))
            comparisons.append([k,scope,*values,round(values[2]-values[0],2)])
    add(table('Route|Scope|Base off|Base time|Base full|Candidate off|Candidate full|Base full Δ ms',comparisons))
    md('### Simulated reductions in whole-route duration (%)')
    md('Each simulation halves one elapsed stage or private launch residual and recomputes the max-plus recurrence with all other measured dependencies, queue order and capacity fixed. '
       'The overlap column is the largest negative residual in microseconds. The timeline displays the measured and causal replay totals. '
       'These sensitivity estimates are independent and cannot be summed.')
    add(table('Route|Build|Voxel draw|Lighting|Private launch|Copy|Caps|Allocation|Overlap µs',sensitivity))
    add('<h2 id="proof">Evidence and replay</h2>')
    for side in sides:
        add('<p>'+side+' · '+' · '.join(link(n,'detail/'+side+'/'+n) for n in
                   ('latency-events.csv','center.csv','latency.json','windows.csv'))+'</p>')
    add(table('Replay|Build|Revision and command|Compute|Memory|Excerpt|Dependencies',files))
    for source,title in [('Intermediate.md','First profiling report'),('vg-critical-path.md','Architecture and scheduling'),
                         ('vg-allocation.md','Allocator audit'),('Reproduce.md','Reproduction guide')]:
        if (out/source).exists():
            doc=(out/source).read_text(encoding='utf8')
            add('<details><summary>'+title+'</summary>')
            md(re.sub(r"\[([^\]]+)\]\(([^)]+)\)",r"\1 (\2)",doc))
            add('</details>')
    css="""body{font:16px/1.55 system-ui;color:#e3edf3;background:#101922;max-width:1450px;margin:3% auto;padding:0 3%}
    header,th{color:#70d7c3}header{font-weight:bold;letter-spacing:.13em}h1{font-size:clamp(28px,4vw,48px);letter-spacing:-.04em;margin:.3em 0}
    p,li{max-width:95ch;color:#b8cbd8}h2{border-top:1px solid #395164;margin-top:2em;padding-top:1em}
    nav,.cards{display:flex;flex-wrap:wrap;gap:12px;margin:20px auto}a{color:#89cef8}nav a,.cards div,summary{padding:10px 14px;border:1px solid #375268;background:#182735;border-radius:6px;text-decoration:none}
    .cards div{flex:1;min-width:220px;color:#a8c0ce}.cards strong{display:block;color:#ffce78;font-size:32px}
    table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}tr:nth-child(even){background:#162431}
    td,th{padding:7px 10px;text-align:right}td:first-child,th:first-child{text-align:left}th{position:sticky;top:0;background:#20313f}
    .scroll,pre{overflow:auto;max-height:62vh;margin-bottom:1.5em}summary{cursor:pointer}details{margin:1em 0}code{color:#e6c586}nav a:hover,summary:hover,tr:hover{background:#263b4a}"""
    (out/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>ISOLITH · Wave 8.2.1</title><style>'+css+'</style><body>'+'\n'.join(result)+'</body></html>',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    review(parser.parse_args().out)
