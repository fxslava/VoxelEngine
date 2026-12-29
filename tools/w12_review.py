"""Build the offline review. Run after the measured routes, never during device capture."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median
from w12_panels import VIEWS, LIGHT
from w12_residency import frame_ms

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))

def sampling(path):
    receipt=read(path/"run.json")
    assert receipt["ok"] and receipt["env"]["ISOLITH_GEO_TILING"]=="8"
    rows=records(path/"materials.csv")
    frames=frame_ms(records(path/"profile.csv.frames.csv"))
    a=[float(r["gpu_us"])/1000 for r in rows if int(r["generated"])==2048]
    stable=next((r for r in rows if int(r["frame"])>4 and int(r["visible_pixels"])>0 and
                 r["visible_pixels"]==r["exact_pixels"]),None)
    return dict(pages=sum(int(r["generated"]) for r in rows),
                keys=max(int(r["requested"]) for r in rows),
                overflow=sum(int(r["feedback_overflow"]) for r in rows),
                firstExact=int(stable["frame"]) if stable else None,
                fullBatchMs=median(a),decodeTotalMs=sum(float(r["gpu_us"]) for r in rows)/1000,
                frameMs=median([t for n,t in frames.items() if 60<=n<=68]),
                frames60to68Generated=sum(int(r["generated"]) for r in rows if 60<=int(r["frame"])<=68),
                scratchBytes=int(rows[-1]["scratch_bytes"]))

def figure(path,label):
    return f'<figure><a href="{path}"><img loading="lazy" src="{path}" alt="{label}"></a><figcaption>{label}</figcaption></figure>'

def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{x}</th>' for x in head.split('|'))+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def page(r):
    parts=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ISOLITH · Wave 12 / Geology</title>
<style>
*{box-sizing:border-box}body{background:#121719;color:#f1eee9;font:16px/1.53 "Segoe UI",sans-serif;margin:auto;max-width:1360px;padding:3vw}
h1,h2{line-height:1.04;font-weight:600;letter-spacing:-.03em}h1{font-size:clamp(38px,6vw,80px);margin:18px 0}
h2{font-size:clamp(28px,3vw,42px);margin:54px 0 18px;border-top:1px solid #354044;padding-top:24px}
p{max-width:86ch;color:#c5cfcf}strong,b,summary{color:#fabf98}a{color:#a7dfdb;text-underline-offset:4px}a:hover{color:white}
nav{display:flex;gap:12px 24px;flex-wrap:wrap;padding:16px 0}small{color:#c8aaa0;letter-spacing:.14em}
img{display:block;width:100%;height:auto}figure{margin:0}figcaption{padding:8px 0 18px;color:#c5d5d7}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(345px,100%),1fr));gap:12px}
.scroll{overflow:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;white-space:nowrap;margin:14px 0}
td,th{border-bottom:1px solid #3b4448;padding:9px 14px;text-align:right}td:first-child,th:first-child{text-align:left}
th{font-weight:500;color:#add2cf}details{padding:12px 0}summary{cursor:pointer;font-size:19px}
</style><main><small>ISOLITH　/　WAVE 12　/　NATIVE DX12 RELEASE　/　INTEL UHD 630</small>
<h1>Geology at 8×</h1>
<p>Reddish Granite occupies the former sandstone ridges. The world masks stay fixed across all four scales.
The review launchers use 8×. A new scene still starts at 1×. Select any image for the original file.</p>
<nav><a href="#sampling">Voxel pitch</a><a href="#scale">Tiling</a><a href="#lighting">Baked AO</a>
<a href="generator/signed/ablation.html">GLSL and GPU studies</a><a href="resident/pools.html">Pool sweep</a>
<a href="resident/residency.html">Legacy control</a><a href="authoring8/edits.html">Edits and motion</a></nav>
<div class="grid">''']
    add=parts.append
    for label,path in VIEWS:
        add(figure(path,label))
    add('</div><h2 id="sampling">How much detail survives?</h2>')
    add(figure('pitch/pitch.png','Same 8× close-up across three sampling configurations. Only exact terrain pixels common to the three diagnostics enter the comparison.'))
    cases=['base','fine','denseFixed']
    metrics={name:sampling(r/'sampling'/name) for name in cases+['dense']}
    (r/'sampling/metrics.json').write_text(json.dumps(metrics,indent=2))
    data=[d for d in records(r/'pitch/pitch.csv') if d['region']=='near']
    rows=[]
    for name,d in zip(cases,data,strict=True):
        m=metrics[name]
        rows.append([f'<a href="sampling/{name}/run.json">{name}</a>',d['density'],d['refinement'],
                     f'{float(d["pitchMedianMm"]):.2f}',f'{float(d["pxP50"]):.2f}',f'{float(d["exactPct"]):.4f}%',
                     f'{m["pages"]:,}',m["overflow"],f'{m["fullBatchMs"]:.2f}',f'{m["frameMs"]:.2f}'])
    add(table('Run|Density|Refine|Near mm|Near px|Exact|Pages|Overflow|2,048 pages ms|Frame ms',rows))
    add(f"""<p>Pitch and projected pixels are medians for the nearest quarter. Exact coverage uses all terrain. GPU frame medians cover frames 60–68 with coverage instrumentation, including any remaining fill. The first dense run logged {metrics['dense']['overflow']} feedback overflows with 65,536 keys. Increasing feedback separately from the 256 MiB pool produced {metrics['denseFixed']['overflow']} in the repeat.</p>
<p>The finest 7.63 mm pitch still gives only 0.71 voxel per nominal 5.38 mm grain. At two samples per grain the target would be at most 2.69 mm. Finer bands and grazing angles are more demanding. The larger pool alone cannot provide this resolution.</p>
<a href="pitch/pitch.csv">Distance bins</a> · <a href="sampling/metrics.json">Generation and feedback</a> · <a href="sampling/dense/run.json">First dense run</a>""")
    add('<h2 id="scale">Four scales, fixed cameras</h2><p>1280 × 720, 20 octaves, identical light, exposure, normals and AO. Frame timings include the coverage pass. The intermediate 1× window includes some late fills. Open a row for a comparison or use the individual PNG links.</p>')
    for mode in ('Close','Eye','Intermediate','Steep'):
        path=f'tiling/{mode}'
        add(f'<details><summary>{mode}</summary>')
        add(figure(path+'/comparison.jpg',mode+' · 1×, 2×, 4× and 8×'))
        add(' · '.join(f'<a href="{path}/frame-{m["frame"]}.png">{m["scale"]}× PNG</a>' for m in read(r/path/'metrics.json')))
        add(f' · <a href="{path}/metrics.json">Quantiles</a> · <a href="{path}/materials.csv">Residency</a></details>')
    add('<h2 id="lighting">Light and surface relief</h2><p>Each panel uses the same camera. Compare the lower pair to isolate AO with constant ambient light. The direct attenuation control was zero. View 6 displays only baked visibility.</p>')
    add(figure('dense-light.jpg','8× · dense sampling · native editor capture, initial queue'))
    add('<details><summary>Original voxel pitch and individual native channels</summary>')
    add(figure('base-light.jpg','8× · original pitch'))
    add('<div class="grid">')
    channels=[('Albedo',89),('Clay',94),('Height',99),('Geometric normal',104),('Detail normal',109),
              ('Combined normal',114),('AO',119),('Palette ID',124),('Cell ID',129),('Layer weights',74),
              ('Exact and fallback',79),('Grazing light',154)]
    for name,i in channels+LIGHT:
        add(figure(f'sampling/denseFixed/frame-{i}.png',name))
    add('</div></details>')
    cost=read(r/'cost8/analysis.json')
    repairs=list(map(int,cost["repairCount"]))
    add(f'<p>Detail pass over {min(repairs):,}–{max(repairs):,} cached pages, six trials each. The AO increment is the difference from gradients alone. Decode runs in a separate pass. The first three trials overlap the last few incoming pages.</p>')
    rows=[]
    for label,key in [('Gradients','quality0Ms'),('Gradients + axial AO','quality1Ms'),('Gradients + diagonal AO','quality2Ms'),
                      ('Cold decode + encoding','Material decode'),('Cold index publication','Material index publication'),
                      ('Lighting without bump','normalsFalseMs'),('Lighting with bump','normalsTrueMs')]:
        c=cost[key]
        rows.append([label,c['n']]+[f'{c[k]:.4f}' for k in ['median','p95','p99']])
    for key in ['cold','warm']:
        c=cost[key]['gpuMs']
        rows.append([key.title()+' GPU frame',c['n']]+[f'{c[k]:.4f}' for k in ['median','p95','p99']])
    add(table('Eye-height replay · 768 pages per dispatch|N|Median ms|P95 ms|P99 ms',rows))
    add('<a href="cost8/analysis.json">Cost samples</a> · <a href="detail-final.json">Synthetic seam, encoding and AO tests</a>')
    add("""<h2>Source and volume</h2><p>Rock 07 and the combined granite bands retain 20 octaves. The signed 3D hash changes the source topology. Matched slice lighting below uses offline horizons over native height samples. Editor AO uses shorter volumetric paired horizons. The two comparisons answer different questions.</p>
<nav><a href="generator/signed/ablation.html">Original GLSL, native reference and optimized slices</a>
<a href="generator/signed/confirm.csv">Randomized timings</a>
<a href="generator/signed/results.json">Octave and pruning tests</a>
<a href="palette-final.json">Distribution tests</a>
<a href="resident/palette_validated.json">Palette sampling costs</a></nav>""")
    add(figure('generator/signed/presets.png','Isolated native presets'))
    add('<div class="grid">')
    for pose in ['Close','Wide','Vertical','Oblique']:
        add(figure('generator/signed/bands'+pose+'.png',pose+' · granite treatments'))
    add('</div><h2>Coverage and edits</h2>')
    add('<div class="grid">'+figure('fields/granite/Mountain.png','Ridge, scree, sand and rounded-gravel supports')+
        figure('authoring8/edits.png','Paint, undo, redo, section, box, excavation and reload')+'</div>')
    add("""<nav><a href="fields/granite/support.json">Field checks</a><a href="authoring8/edits.html">Edit sequence and camera steps</a>
<a href="resident/pools.html">Physical memory and pressure sweeps</a><a href="resident/residency.html">Legacy policy study</a></nav>
<h2>Review decision</h2><p><strong>GO for controlled review.</strong> Use the 8× review launchers, combined granite, 20 octaves, axial horizons and the 256 MiB physical budget. Keep the 1× control and use the denser inspection launchers for static close inspection.</p>
<p><strong>NO-GO for production approval.</strong> The first two cold frames lack material coverage. Small gaps persist in flight. Under pressure, fallback replaces sharp detail. High-frequency grains and some mineral borders alias. A larger pool changes retention, without changing sampling pitch. Source-to-volume art direction remains subject to review.</p></main></html>""")
    html=''.join(parts)
    links=set(re.findall(r'(?:src|href)="([^"#]+)"',html))
    missing=[link for link in links if not (r/link).is_file()]
    if missing: raise FileNotFoundError(missing)
    (r/'index.html').write_text(html,encoding='utf-8')
    print(len(links),'review files verified')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('reports',type=Path)
    page(parser.parse_args().reports.resolve())
