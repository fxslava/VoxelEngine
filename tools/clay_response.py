"""Plot measured center displacement and check time-step and spacing sensitivity."""
import csv
from collections import defaultdict
from pathlib import Path
import sys


def load(folder):
    cases = defaultdict(list)
    with (folder / 'response.csv').open() as f:
        for r in csv.DictReader(f):
            key = r['version'], int(r['alpha']), r['sign'], r['path'], int(r['fps']), float(r['spacing'])
            cases[key].append({k: float(r[k]) for k in ('seconds', 'distance', 'dabs', 'displacement', 'suspended')})
    if len(cases) != 36 or any(len(rows) != key[4] * 2 + 1 for key, rows in cases.items()):
        raise ValueError('Incomplete Clay sweep')
    return cases


def chart(cases, alpha, path, axis, limit, label):
    lines = [f'<section><h3>{label}</h3><svg viewBox="0 0 360 254" role="img" aria-label="{label}">']
    for dy in range(-12, 13, 6):
        y = 116 - dy * 8
        color = '#8398a4' if not dy else '#d3dede'
        lines.append(f'<path d="M37 {y}h308" stroke="{color}"/><text x="32" y="{y+4}" text-anchor="end">{dy}</text>')
    for i in range(5):
        lines.append(f'<text x="{37+77*i}" y="236" text-anchor="middle">{limit*i/4:g}</text>')
    for version, color, dash in [('before', '#ae502a', '5 3'), ('after', '#007466', 'none')]:
        for op in ('cut', 'build'):
            rows = cases[version, alpha, op, path, 60, .2]
            points = ' '.join(f"{37+308*r[axis]/limit:.2f},{116-8*r['displacement']:.2f}" for r in rows)
            end = rows[-1]['displacement']
            lines.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.6" '
                         f'stroke-dasharray="{dash}"><title>{version} {op} · {end:.2f} pitches</title></polyline>')
    return ''.join(lines) + '</svg></section>'


def report(folder):
    cases = load(folder)
    drift = spacing = 0
    table = []
    for alpha in (4, 0):
        for path in ('held', 'moving'):
            for op in ('cut', 'build'):
                def final(fps, step=.2):
                    return cases['after', alpha, op, path, fps, step][-1]['displacement']
                positions = [final(fps) for fps in (30, 60, 120)]
                drift = max(drift, max(positions)-min(positions))
                before, after = [cases[v, alpha, op, path, 60, .2] for v in ('before', 'after')]

                def jump(rows):
                    values = [r['displacement'] for r in rows]
                    return max(abs(a-b) for a, b in zip(values, values[1:]))

                table.append(f'<tr><td>{"Clay" if alpha else "Solid"} · {path} · {op}</td>' +
                             ''.join(f'<td>{x:.3f}</td>' for x in [before[-1]['displacement'], final(60),
                                                                   jump(before), jump(after)]) + '</tr>')
                if alpha and path == 'moving':
                    spacing = max(spacing, abs(final(10, .05)-final(10, .5)))
    if drift > .10 or spacing > .20:
        raise ValueError(f'Check frame-rate drift {drift} or spacing drift {spacing}')
    pages = []
    for alpha in (4, 0):
        pages.extend(['<h2>' + ('Clay alpha' if alpha else 'Solid brush') + '</h2><div>',
                      chart(cases, alpha, 'held', 'seconds', 2, 'Held · elapsed seconds'),
                      chart(cases, alpha, 'moving', 'distance', 8, 'Moving · travel in pitches'),
                      chart(cases, alpha, 'moving', 'dabs', 120, 'Moving · cumulative dabs'), '</div>'])
    html = f"""<!doctype html><meta charset="utf-8"><title>Wave 13 · Clay Build</title>
<style>body{{margin:3em auto;max-width:1180px;padding:0 2em;background:#f6f7f3;color:#193441;font:16px/1.5 Segoe UI,sans-serif}}
div{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}}
h1,h2,h3{{line-height:1.2}}h3{{margin:.7em 1em;font-size:16px}}section{{background:white;border-top:2px solid #becac9}}
text{{fill:#536974;font-size:13px}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:.45em;border-bottom:1px solid #c6d3d5}}td:first-child,th:first-child{{text-align:left}}</style>
<b>ISOLITH &nbsp; / &nbsp; WAVE 13 &nbsp; / &nbsp; SCULPT</b><h1>Clay Build · surface response</h1>
<p>Signed displacement in voxel pitches at the original plane center. Positive curves show build and negative curves show cut.
The dashed <b style="color:#ae502a">orange</b> curves use the previous density offset.
The solid <b style="color:#007466">green</b> curves use the new surface sweep.</p>
{''.join(pages)}<h2>Final displacement and largest single-frame change</h2>
<table><tr><th>60 Hz input</th><th>Final before</th><th>Final after</th><th>Peak step before</th><th>Peak step after</th></tr>
{''.join(table)}</table>
<p>Maximum final-position spread across 30, 60 and 120 Hz was {drift:.3f} pitch.
In a separate overlapping pass at 10 Hz, changing spacing from 0.05 to 0.5 radius changed the final position by at most {spacing:.3f} pitch.</p>
<p>The CPU reference uses actual viewport ray subdivision, terrain transactions, live preview and Marching Cubes picks.
The baseline uses the retained explicit 0.12.2 density formula. The synthetic plane crosses a brick seam.
Radius 10, strength 1.5/s, hardness zero, cubic falloff, spacing 0.2 radius.
All 36 trials checked undo and redo. <a href="response.csv">Raw observations</a></p>"""
    (folder / 'index.html').write_text(html, encoding='utf-8')
    print(f'{len(cases)} cases, {drift:.4f} fps spread, {spacing:.4f} spacing spread')


if __name__ == '__main__':
    report(Path(sys.argv[1]))
