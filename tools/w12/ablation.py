"""Offline, single-page review of signed-cell native captures and timestamp controls."""
import argparse
import csv
from html import escape
from pathlib import Path
import json
import os
from statistics import median
from urllib.parse import quote
import numpy as np
from jobs import OCTAVES, PRESETS
from report import raw, ns
from views import light, gamma, image, panel


STYLE = """
* {box-sizing:border-box}
body {margin:0;background:#111719;color:#eef0e9;font:16px/1.53 "Segoe UI",sans-serif}
main {max-width:1216px;margin:auto;padding:28px 4vw 46px}
header {display:flex;justify-content:space-between;gap:15px;flex-wrap:wrap;border-bottom:1px solid #495351;
        letter-spacing:2px;color:#dfb18a;font-size:13px;font-weight:650;padding-bottom:15px}
h1,h2 {line-height:1.13;font-weight:560;letter-spacing:-.03em}
h1 {font-size:clamp(34px,5vw,57px);margin:29px 0 15px}
h2 {font-size:clamp(22px,3vw,31px);margin:0 0 14px}
p {margin:12px 0;color:#c1cdca;max-width:96ch}
strong,.pick {color:#ffd3a3}
a {color:#9edace;text-underline-offset:4px}
nav {display:flex;gap:8px 19px;flex-wrap:wrap;margin:20px 0}
nav a {font-size:14px}
section {padding:24px 0;border-top:1px solid #38423f}
figure {margin:14px 0}
img {width:100%;height:auto;display:block}
small,figcaption {display:block;color:#aabbb8;font-size:14px;margin:9px 0}
.scroll {overflow:auto}
table {border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;white-space:nowrap;font-size:15px}
th,td {padding:8px 12px;border-bottom:1px solid #303e3d;text-align:right}
th {background:#202c2e;font-weight:550;color:#a4d5cc}
tr>*:first-child {text-align:left}
.pick {background:#292822}
.split {display:grid;grid-template-columns:1fr 1fr;gap:24px}
.control {display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-top:12px}
.control label {padding:6px 12px;background:#1a2426;border:1px solid #344342;color:#c4d2ce;
                cursor:pointer;border-radius:4px;font-size:14px}
.control input {position:absolute;opacity:0}
.control input:checked+label {background:#f3c293;color:#181917}
.control input:focus-visible+label {outline:3px solid #4dbba8}
.control figure {order:10;width:100%;display:none;margin:5px 0}
.control input:checked+label+figure {display:block}
.callout {padding:12px 18px;border-left:3px solid #e8ab77;background:#1e2627}
@media(max-width:720px){.split{display:block}main{padding:18px 14px}th,td{font-size:13px;padding:7px}}
@media print{body{color:black;background:white}p,small,figcaption,strong,a{color:#223}
.callout,th,.pick{background:#eee;color:#223}figure,table{break-inside:avoid}}
"""


def table(head,rows,pick=None):
    html='<div class="scroll"><table><thead><tr>'
    html+=''.join(f"<th>{escape(x)}</th>" for x in head)+"</tr></thead><tbody>"
    for row in rows:
        html+='<tr class="pick">' if row[0]==pick else "<tr>"
        html+=''.join(f"<td>{escape(str(x))}</td>" for x in row)+"</tr>"
    return html+"</tbody></table></div>"


def build(out,archive,calibration):
    def url(path):
        path=out/path
        if not path.is_file(): raise FileNotFoundError(path)
        return quote(Path(os.path.relpath(path,out)).as_posix(),safe="/")
    def links(items):
        return "<nav>"+"".join(f'<a href="{url(path)}">{escape(label)}</a>' for label,path in items)+"</nav>"
    def tabs(group,items):
        parts=[]
        for i,(label,path,caption) in enumerate(items):
            anchor=group+str(i)
            checked=" checked" if not i else ""
            src=url(path)
            parts.append(f'<input type="radio" name="{group}" id="{anchor}"{checked}>'
                         f'<label for="{anchor}">{escape(label)}</label><figure>'
                         f'<a href="{src}"><img loading="lazy" src="{src}" alt="{escape(caption)}"></a>'
                         f'<figcaption>{escape(caption)}</figcaption></figure>')
        return '<div class="control">'+"".join(parts)+"</div>"
    def data(name):
        return json.loads((out/name).read_text(encoding="utf-8"))
    (out/"reproduce.md").write_bytes(Path(__file__).with_name("README.md").read_bytes())
    results=data("results.json")
    confirm=data("confirm.json")
    axes=data("axes.json")
    gallery=data("gallery.json")
    with (out/"bands.csv").open() as f:
        samples=list(csv.DictReader(f))
    with (calibration/"study.csv").open() as f:
        study=list(csv.DictReader(f))
    def study_ms(path):
        return median(float(r["ms"]) for r in study if r["path"]==path and r["job"]=="measure")
    times=confirm["timings"]
    parts=[f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ISOLITH • Signed geology ablations</title><style>{STYLE}</style><main>
<header><span>ISOLITH  /  WAVE 12</span><span>INTEL UHD 630   ·   DX12   ·   CS 6.2</span></header>
<h1>Geological detail and its cost</h1>
<p>Keep <strong>20 octaves</strong> and the combined granite bands. Signed world cells with fixed material anchors
retain the approved families of shapes across arbitrary cuts. The mixed kernel generated 512 pages in
<strong>{times["mixed"]["fast"]["medianMs"]:.3f} ms</strong> on the randomized pass. This page separates kernel timing from image comparisons.</p>
<nav><a href="#source">Source lighting</a><a href="#timing">Page timing</a><a href="#octaves">Octaves</a>
<a href="#granite">Granite layers</a><a href="#checks">Parity and limits</a></nav>
<section id="source"><h2>01  /  Source lighting and volume cuts</h2>"""]
    parts.append(tabs("source",[
        ("Wide","matchedWide.png","Top row • Supplied GLSL art, translated DX12 study, volume slice. Bottom row • Directional light, bump, then bump with AO."),
        ("Detail","matchedDetail.png","Same 4.25× zoom and study centre (−0.238, 0.067). The 3D lattice and integer hash change the exact positions of features."),
        ("All presets","presets.png","Isolated signed volumes, including an oblique cut and a vertical slice. Select an image for full resolution."),
        ("Study control",calibration/"calibrationDetail.png","Original supplied reference beside both direct HLSL study translations. The lighting sequence uses the Bed-Cracks height readback.")]))
    parts.append(f"""<p>Both translated shaders produced matching raw outputs at 768 × 512 in two views. The 480 × 320 calibration
measured {study_ms('ref'):.3f} ms for Bed-Cracks and {study_ms('tuned'):.3f} ms for Math, six warm runs each.
The 3D adaptation is a visual comparison. The light, eight-direction AO and sun horizon are evaluated
offline from native height and linear RGB, independently of editor cache costs.</p>""")
    parts.append(links([("Original GLSL",archive/"shaders/ISOLITH-Bed-Cracks.glsl"),
                        ("Tuned GLSL",archive/"shaders/ISOLITH-Math.glsl"),
                        ("Supplied wide",archive/"visuals/ISOLITH-Bed-Cracks-Wide.jpg"),
                        ("Supplied close-up",archive/"visuals/ISOLITH-Bed-Cracks-Detail.jpg"),
                        ("Study timestamps",calibration/"study.csv")]))
    parts.append('</section><section id="timing"><h2>02  /  Equal-work GPU measurements</h2>')
    rows=[]
    for name in ("rock","granite","mixed"):
        t=times[name]
        a=t["full"]["medianMs"]
        b=t["fast"]["medianMs"]
        rows.append((name.title(),f"{a:.3f}",f"{b:.3f}",f"{a/b:.2f}×",f"{t['fast']['p95Ms']:.3f}",
                     f"{t['fast']['usefulPerSecond']/1e6:.2f} M",f"{t['fast']['pagesPerSecond']:,.0f}"))
    parts.append(table(("Preset","Looped ms","Optimized ms","Speedup","P95 ms","Samples/s","Pages/s"),rows))
    parts.append("""<small>32³ samples • 512 groups of 4³ voxels • 0.5 m pitch • 20 octaves • 24 randomized warm dispatches.
Timestamp intervals exclude compilation, readback, publication, gradients and frame shading.</small>""")
    rows=[]
    for path,label in (("check","Unrolled, unpruned"),("height","Palette disabled"),("divide","Residual division"),("fast","Scaled CDF")):
        m=times["mixed"][path]
        rows.append((label,*(f"{m[f]:.3f}" for f in ("medianMs","p95Ms","p99Ms"))))
    parts.append('<div class="split"><div>'+table(("Mixed kernel","Median ms","P95","P99"),rows,"Scaled CDF")+'</div>')
    parts.append(f"""<div><p>Skipping unsupported overlap and bounded deposit work saves
{times["mixed"]["check"]["medianMs"]-times["mixed"]["fast"]["medianMs"]:.3f} ms at matched loop settings.
Palette selection accounts for a {times["mixed"]["fast"]["medianMs"]-times["mixed"]["height"]["medianMs"]:.3f} ms ablation delta including compiler scheduling.
The dominant remaining cost is the multiscale deposit search.</p>
<small>The earlier fixed-order run showed a regression from {results["timings"]["timed-full-20"]["medianMs"]:.3f} to
{results["timings"]["timed-fast-20"]["medianMs"]:.3f} ms with periodic stalls. Both traces are retained.</small></div></div>""")
    parts.append(links([("Randomized timings","confirm.csv"),("Fixed-order timings","profile.csv"),("Dispatch settings","confirm.txt")]))
    parts.append('</section><section id="octaves"><h2>03  /  Octaves under grazing light</h2>')
    rows=[]
    images=[]
    for n in OCTAVES:
        cost=results["timings"][f"sweep-fast-{n}"]["medianMs"]
        def angle(preset): return f"{results['octaves'][preset][str(n)]['p95NormalDegrees']:.2f}°"
        e=results["octaves"]["rock"][str(n)]
        rows.append((n,f"{cost:.3f}",angle("rock"),angle("sandstone"),angle("granite"),angle("mixed"),
                     f"{e['heightRMSEmetres']:.3f}",f"{e['grazingRMSE']:.4f}"))
        a=raw(out,f"sweep-0-{n}",(192,320))
        rgb=gamma(light(a[...,:3],ns(a,1.),(-.85,.43,.12)))
        images.append((f"{n} octaves",image(rgb[::-1])))
    panel([images[i] for i in (0,2,4,5,6)],5,(320,192),out/"octaves.png")
    parts.append('<figure><a href="octaves.png"><img alt="Matched Rock 07 at 3, 5, 8, 12 and 20 octaves" src="octaves.png"></a></figure>')
    parts.append(table(("Octaves","Mixed ms","Rock P95","Beds P95","Granite P95","Mixed P95","Rock RMSE m","Light RMSE"),rows,20))
    parts.append("""<small>P95 is the physical normal error versus 20 octaves on matched 320 × 192 slices.
The last two columns measure Rock 07 height and linear grazing-light RGB error. Loose deposits have zero P95
normal change where they completely cover the rock. Timing uses the fixed-order volume sweep, including the 6-octave stall.</small>""")
    parts.append(links([("All octave results","results.json")]+[(name.title(),name+"-pair.png") for name in PRESETS]))
    parts.append('</section><section id="granite"><h2>04  /  Granite stratification</h2>')
    parts.append(tabs("bands",[(name,"bands"+name+".png","Same palette and camera across six treatments. The former speckle is restricted to this diagnostic shader.")
                               for name in ("Close","Wide","Oblique","Vertical")]+
                              [("Albedo and clay","combinedClose.png","Combined foliation, clay response and final lighting at the same scale.")]))
    rows=[]
    for key,label in (("Speckled","Former speckle"),("Bare","Bare"),("Adapted","Sandstone contacts"),("Double","2× beds"),
                      ("Quad","4× beds"),("Combined","Combined")):
        t=[float(r["ms"]) for r in samples if r["job"]=="timed"+key][2:]
        rows.append((label,f"{median(t):.3f}",f"{np.percentile(t,95):.3f}"))
    parts.append('<div class="split"><div>'+table(("Control","Median ms","P95 ms"),rows,"Combined")+"</div>")
    parts.append("""<div><p>Broad beds, folded intermediate contacts and fine uneven laminae share one world coordinate. Quartz
veins and dark seams change pigment and shallow relief while keeping the parent mineral ID.</p>
<small>Ten warm 512-page batches per treatment in one diagnostic pipeline. Timing scatter exceeds several
of the differences between layer treatments. Use the paired views to judge texture quality.</small></div></div>""")
    parts.append(links([("Layer timings","bands.csv"),("Granite controls","granite-fast.png"),("Direct and AO","granite-fast-ao.png")]))
    bounds=list(confirm["bounds"].values())
    metrics=gallery["sand18"]
    parts.append(f"""</section><section id="checks"><h2>05  /  What the controls establish</h2>
<p class="callout">Matched loop settings yielded {sum(v["differentCell"] for v in bounds)} differing cell IDs and
{sum(v["differentPalette"] for v in bounds)} differing palette IDs across {sum(v["samples"] for v in bounds):,} comparisons.
Maximum absolute normalized height error was {max(v["maxHeight"] for v in bounds):.3g}. The separate looped versus unrolled test
changed one near-tie winner in a stressed blend. Bitwise parity across compiler schedules remains open.</p>
<p>The {results["neighbor"]["samples"]+results["lod"]["samples"]:,} overlapping page and LOD samples matched exactly.
The signed 64³ lattice had {axes["keys"]["saltedDistinct"]:,} distinct 32-bit keys out of {axes["keys"]["points"]:,}.
Rare steep contacts can still alias in motion. The Sand18 slice yielded {metrics["visibleGrainKeys"]:,} observed grain keys
with a maximum frequency error of {metrics["maxPctPointError"]:.3f} percentage point.</p>
<small>These results describe isolated procedural generation. Editor resolution, field availability, cache misses and
end-to-end frame rate require separate inspection. Occupancy and hardware spill counters were unavailable.</small>""")
    parts.append(links([("Matched pruning","confirm.json"),("Axis tests","axes.json"),("Gallery metadata","gallery.json"),
                        ("Rerun guide","reproduce.md")]))
    parts.append("</section></main></html>")
    (out/"ablation.html").write_text("\n".join(parts),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("--calibration",type=Path)
    args=p.parse_args()
    build(args.out,args.archive,args.calibration or args.out)
