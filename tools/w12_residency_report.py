"""Build the standalone review page for the five matched Mountain replays."""
import argparse
import csv
from html import escape
import json
from pathlib import Path
from w12_residency import PHASES, replay

NAMES=('base64','after64','base8','after8','coverage8')
COLORS=('#48a9c5','#6bdaac','#f6b77c','#eb7f77','#aba6dc')
LABELS=('Baseline 64','Wave 12 64','Baseline 8','Wave 12 8','Coverage 8')


def plot(title,series):
    ceiling=max(1,max(max(v) for _,v in series))
    def px(f):
        return 80+(f-1)*8
    def py(v):
        return 200-v*139/ceiling
    parts=[f'<h3>{title}</h3><svg viewBox="0 0 1100 226" role="img" aria-label="{title}">']
    for i,(name,start,end) in enumerate(PHASES):
        if i%2==0:
            parts.append(f'<rect fill="#1b2a34" x="{px(start)-4}" y="0" width="{(end-start+1)*8}" height="200"/>')
        parts.append(f'<text x="{px((start+end)/2)}" y="24" text-anchor="middle">{name}</text>')
        parts.append(f'<text x="{px(start)}" y="221">{start}</text>')
    for v in (0,ceiling//2,ceiling):
        parts.append(f'<path d="M76 {py(v)} H1076" stroke="#394852"/>')
        parts.append(f'<text x="66" y="{py(v)+5}" text-anchor="end">{v:,}</text>')
    for i,values in series:
        points=' '.join(f'{px(f)},{py(v):.2f}' for f,v in enumerate(values,1))
        parts.append(f'<polyline points="{points}" stroke="{COLORS[i]}" stroke-width="2.5" fill="none"/>')
    parts.append('</svg>')
    return ''.join(parts)


def table(summary,names):
    rows=['<table><thead><tr><th>Legacy / MiB</th><th>GPU ms<br>P50 / P95</th>'
          '<th>Warm GPU ms<br>P50 / P95 / P99</th><th>Warm keys<br>requested / pending</th>'
          '<th>Warm keys<br>generated / frame</th><th>Geometry<br>max uncovered</th></tr></thead>']
    for name in names:
        i=NAMES.index(name)
        s=summary[name]
        r=s['phases']['warm']
        g=s['frames']
        t=r['frame_ms']
        rows.append(f'<tr><td style="color:{COLORS[i]}">{LABELS[i]}</td>'
                    f'<td>{g["median"]:.2f} / {g["p95"]:.2f}</td>'
                    f'<td>{t["p50"]:.2f} / {t["p95"]:.2f} / {t["p99"]:.2f}</td>'
                    f'<td>{r.get("exact_requests",r["requested"])["p50"]:,.0f} / {r["pending"]["p50"]:,.0f}</td>'
                    f'<td>{r["generated"]["p50"]:,.0f}</td>'
                    f'<td>{s["max_geometry_uncovered"]}</td></tr>')
    return ''.join(rows)+'</table>'


def report(root):
    summary={}
    traces={}
    sections={}
    recheck=(root/'coverage8b/Mountain/run.json').is_file()
    runs=NAMES+('coverage8b',) if recheck else NAMES
    for name in runs:
        folder=root/name/'Mountain'
        summary[name]=replay(folder)
        def read(source,key):
            with (folder/source).open() as f:
                return sorted(csv.DictReader(f),key=lambda row:int(row[key]))
        traces[name]=read('materials.csv','frame')
        sections[name]=read('section.csv','tick')
        summary[name]['max_geometry_uncovered']=max(int(row['uncovered']) for row in sections[name])
        summary[name]['total_generated']=sum(int(row['generated']) for row in traces[name])
        summary[name]['geometry_final']={k:int(sections[name][-1][k]) for k in
            ('fills_total','evictions_total','refreshes_total','resident','visible')}
        assert int(summary[name]['capacity'])==1024*1024*(64 if name.endswith('64') else 8)
    for cap in ('8','64'):
        fields=['resident','visible','fallback','uncovered','fills_total','evictions_total','refreshes_total']
        summary['after'+cap]['geometry_equal_ticks']={k:sum(a[k]==b[k] for a,b in
            zip(sections['base'+cap],sections['after'+cap])) for k in fields}
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    names=NAMES[:-1]
    result=['''<!doctype html><meta charset="utf-8"><title>Wave 12 · Mountain residency</title>
<style>body{background:#101a21;color:#e8f1f3;font:16px/1.5 Segoe UI,sans-serif;max-width:1180px;margin:4vw auto;padding:0 3vw}
h1{font-size:38px;line-height:1.15}h2{font-size:23px;margin-top:3rem}h3{font-weight:500}p{color:#b4c7ce;max-width:90ch}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:.75em .4em;text-align:right;border-bottom:1px solid #394852}
th{font-size:14px;color:#99b2bf}td:first-child,th:first-child{text-align:left}svg{width:100%;font-size:13px;fill:#9eb4bd}
a{color:#6bdaac}strong{padding-right:2em}</style>
<p>ISOLITH &nbsp; / &nbsp; WAVE 12 &nbsp; / &nbsp; INTEL UHD 630</p>
<h1>Mountain material residency</h1>
<p>Native DX12 Release · 1280 × 720 · 125 frames. Legacy material generation held constant across both cache capacities. Camera travel includes an abrupt cut, a subtractive voxel edit and a return to the initial view.</p>''']
    result.append(table(summary,names))
    result.append('''<p>GPU frame time uses complete profiler spans after a 50-frame warmup. The last phase covers frames 113–125. GPU readback can omit trailing timestamps. Short-sample P95 and P99 often coincide. Key counts show medians. Requested keys are exact feedback. Pending also includes additional support in Wave 12.</p>''')
    for key,label in [('generated','Generated bricks per frame'),('pending','Pending keys after planning')]:
        result.append(plot(label,[(i,[int(r[key]) for r in traces[n]]) for i,n in enumerate(names)]))
    result.append('''<h2>Visible coverage at 8 MiB</h2>
<p>A separate diagnostic pass measures complete trilinear support after publication. Exact pixels have both requested levels where blending requires them. Fallback pixels have at least one valid level. Uncovered pixels have none. Percentages use all terrain pixels in each phase.</p>''')
    result.append('<table><tr><th>Phase</th><th>Exact</th><th>Fallback</th><th>Uncovered</th></tr>')
    for phase,r in summary['coverage8']['phases'].items():
        result.append(f'<tr><td>{phase}</td>'+''.join(f'<td>{p:.3%}</td>' for p in r['coverage'].values())+'</tr>')
    result.append('</table>')
    if recheck:
        result.append('''<h2>8 MiB follow-up after the handoff change</h2>
<p>Recent settled camera views now retain a bounded set of coarse keys. The material planner also uses occupied geometry boxes while a sculpt publishes. These runs include an extra GPU coverage pass. Compare visible coverage only. The timing table above belongs to the first integrated replay.</p>
<table><tr><th>Phase</th><th>Initial uncovered</th><th>Recheck uncovered</th>
<th>Recheck fallback</th><th>Recheck exact</th></tr>''')
        for phase,r in summary['coverage8b']['phases'].items():
            old=summary['coverage8']['phases'][phase]['coverage']['uncovered_pixels']
            new=r['coverage']
            result.append(f'<tr><td>{phase}</td><td>{old:.4%}</td><td>{new["uncovered_pixels"]:.4%}</td>'
                          f'<td>{new["fallback_pixels"]:.4%}</td><td>{new["exact_pixels"]:.4%}</td></tr>')
        result.append('</table>')
    result.append('<h2>Source evidence</h2><p><a href="summary.json">Detailed distributions</a> · <a href="path.json">Replay commands</a> · <a href="palette_validated.json">CPU palette study</a></p>')
    for i,name in enumerate(runs):
        label=LABELS[i] if i<len(LABELS) else 'Coverage 8 recheck'
        result.append(f'<p><strong style="color:{COLORS[i%len(COLORS)]}">{label}</strong> '+ ' · '.join(
            f'<a href="{name}/Mountain/{f}">{escape(f)}</a>' for f in ('run.json','materials.csv','section.csv','profile.csv.frames.csv'))+'</p>')
    (root/'residency.html').write_text(''.join(result),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    report(parser.parse_args().folder)
