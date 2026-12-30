"""Matched Mountain shots and measured material work. Run under the adapter lock."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
from statistics import median
import numpy as np
from PIL import Image, ImageChops, ImageStat
from w9_run import run
from w111_run import MOUNTAIN, view, shot

VARIANTS = dict(source="Source colormap", geology="Geology", palette="Palette matching",
                spatial="Colorization", combined="Combined")
VIEWS = ("Overview", "Eye height", "Grazing angle", "Excavation", "Cross section")
START = [-105, 240, -565, .47, 90]
RIDGE = "Reddish Granite / ridge"


def path():
    yield shot(70, VIEWS[0])
    for frame, pose in [(72, [-99.609375,143.63,-396.484375,.38]),
                        (154, [91.796875,194,-296.875,.04]), (236, MOUNTAIN)]:
        yield dict(op="teleport", atFrame=frame, eye=pose[:3], pitch=pose[3], yaw=0)
        if frame < 236:
            yield shot(frame+80, VIEWS[1 if frame == 72 else 2])
    yield dict(op="voxel", atFrame=270, dabs=[dict(tool="subtract",center=[-105.47,30.3,17.1],
                                                  radius=5.5,strength=1)])
    yield shot(340, VIEWS[3])
    yield view(342, 19.53, RIDGE, visible=False)
    yield shot(394, VIEWS[4])
    yield dict(op='fieldDab',field=RIDGE,atFrame=396,center=[-107.421875,30.078125,17.578125],
               radius=8, value=[1,0,0,0])


def summarize(folder, variant):
    log=(folder/"engine.log").read_text(encoding="utf-8-sig",errors="replace")
    if not json.loads((folder/"run.json").read_text())["ok"]:
        raise RuntimeError(folder)
    if variant in ("palette","combined") and "matched 5 assignments" not in log:
        raise RuntimeError("Missing assignment coverage")
    captures = {key:f"frame-{number}.png" for key,number in
                re.findall(r"\[ModelCapture\] (.*?) frame (\d+)",log)}
    if tuple(captures)!=VIEWS or "voxel ok=true" not in log:
        raise RuntimeError((variant,captures))
    for image in captures.values():
        with Image.open(folder/image) as shot:
            if max(ImageStat.Stat(shot.convert("RGB")).stddev)<1:
                raise RuntimeError(f"Empty {image}")
    with (folder/"materials.csv").open() as f:
        rows=list(csv.DictReader(f))
    measured=[r for r in rows if 15<=int(r["frame"])<265 and int(r["generated"])>0]
    edits=[r for r in rows if int(r["frame"])>=396]
    def total(items,key):
        return sum(float(row[key]) for row in items)
    allocations=[int(x) for x in re.findall(r"LayerUpload.*buffer=(\d+)",log)]
    return dict(captures=captures, uploadBytes=sum(allocations),
                scratchPeak=max(int(r["scratch_bytes"]) for r in rows),
                gpuUsPerPage=total(measured,"camera_bake_us")/max(1,total(measured,"generated")),
                gpuGenerationMedianUs=median(float(r["camera_bake_us"]) for r in measured),
                editInvalidateUs=total(edits,"invalidate_us"),editJobs=total(edits,"edit_jobs"),
                editBakeUs=total(edits,"edit_bake_us"),overflow=total(rows,"feedback_overflow"))


def gallery(root):
    data={name:summarize(root/name,name) for name in VARIANTS}
    for key,item in data.items():
        item["extraUploadBytes"]=item["uploadBytes"]-data["geology"]["uploadBytes"]
        item["differenceVsGeology"]={}
        item["meanLinearDifferenceVsSource"]={}
        for view,img in item["captures"].items():
            with Image.open(root/key/img) as a, Image.open(root/"geology"/data["geology"]["captures"][view]) as b:
                diff=ImageChops.difference(a.convert("RGB"),b.convert("RGB"))
                item["differenceVsGeology"][view]=round(sum(ImageStat.Stat(diff).mean)/3,3)
                with Image.open(root/"source"/data["source"]["captures"][view]) as source:
                    def mean_linear(image):
                        encoded=np.asarray(image.convert("RGB"),dtype=np.float64)/255
                        return (encoded**2.2).mean(axis=(0,1))
                    item["meanLinearDifferenceVsSource"][view]=round(float(np.abs(mean_linear(a)-mean_linear(source)).mean()),5)
    (root/"summary.json").write_text(json.dumps(data,indent=2))
    table="".join(f'<tr><td>{VARIANTS[v]}</td><td>{d["gpuUsPerPage"]:.3f}</td>'
                  f'<td>{d["extraUploadBytes"]/1048576:.2f}</td><td>{d["editInvalidateUs"]/1000:.2f}</td>'
                  f'<td>{d["editJobs"]:.0f}</td><td>{d["editBakeUs"]/1000:.2f}</td></tr>' for v,d in data.items())
    groups=""
    for view in VIEWS:
        cards=""
        for v,label in VARIANTS.items():
            src=v+"/"+data[v]["captures"][view]
            cards+=f'<a href="{src}"><img src="{src}" alt="{label}"><b>{label}</b></a>'
        groups+=f'<section><h2>{view}</h2><div>{cards}</div></section>'
    page="""<!doctype html><meta charset="utf-8"><title>ISOLITH • Mountain</title>
<style>body{background:#121719;color:#f5f2e7;font:15px/1.5 system-ui;margin:3vw auto;width:94vw}
h1{font-size:clamp(30px,4vw,70px);margin:0}h2{font-weight:550;margin:36px 0 10px}
p{max-width:84ch;color:#bac4c3}small,a{color:#8fddc2}div{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}
img{display:block;width:100%;margin-bottom:5px;border-radius:4px}a{text-decoration:none}a:hover{color:white}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:8px 18px;border-bottom:1px solid #354044}
td:first-child,th:first-child{text-align:left}@media(max-width:1050px){div{grid-template-columns:repeat(2,1fr)}}</style>
<small>ISOLITH &nbsp; / &nbsp; 14.1 &nbsp; / &nbsp; NATIVE DX12 RELEASE</small>
<h1>Mountain color study</h1>
<p>Choose a frame to inspect the full capture. All five runs share a camera path, terrain cut and lighting.
The source column uses the original surface colors in Replace mode on the same shaded terrain.
Uncovered rock retains its natural palette. Colorization uses a finite depth of four metres.</p>"""+groups+"""
<h2>Material page costs</h2><p>Intel UHD 630. The first three views measure camera generation.
A final eight-metre mask edit measures accumulated invalidation and edit work over the capture window.
Upload memory is the allocated field buffer difference across the frame ring. Timings are a single replay per variant.</p>
<table><tr><th>Variant</th><th>µs / page</th><th>Extra MiB</th><th>Invalidation ms</th><th>Edit jobs</th><th>Edit bake ms</th></tr>"""+table+"""
</table><p><a href="summary.json">Measurements and frame index</a></p>"""
    score="".join("<tr><td>"+name+"</td>"+"".join(
        f'<td>{data[v]["meanLinearDifferenceVsSource"][name]:.3f}</td>'
        for v in ("geology","palette","spatial","combined"))+"</tr>" for name in VIEWS)
    page+="""
<h2>Mean appearance</h2><p>Mean absolute difference between the three frame-average RGB channels
and the source rendering, after decoding the capture with gamma 2.2. Lower is closer.
These are whole shaded frames, including any background. They do not measure pixel alignment or raw albedo.</p>
<table><tr><th>View</th><th>Geology</th><th>Palette</th><th>Colorization</th><th>Combined</th></tr>"""+score+"</table>"
    previews=[("Wave 14","preview/before"),("Embedded","preview/embedded"),("Detached","preview2/detached")]
    if all((root.parent/p/"frame-65.png.ui.png").exists() for _,p in previews):
        page+='<h2>Material preview</h2><div style="grid-template-columns:repeat(3,1fr)">'
        for title,folder in previews:
            src="../"+folder+"/frame-65.png.ui.png"
            page+=f'<a href="{src}"><img src="{src}" alt="{title}">{title}</a>'
        page+='</div>'
    for folder in ("paintFinal","paint"):
        shots=root.parent/folder
        if not (shots/"summary.json").is_file():
            continue
        log=(shots/"engine.log").read_text(encoding="utf-8-sig",errors="replace")
        frames=dict(re.findall(r"\[ModelCapture\] (\w+) frame (\d+)",log))
        page+='<h2>Editable color field</h2><p>A red dab over the original geology, followed by full erase and one Undo.</p>'
        page+='<div style="grid-template-columns:repeat(4,1fr)">'
        for key,label in (("clean","Geology"),("color","Replace"),("erased","Erase"),("undo","Undo erase")):
            name=f"frame-{frames[key]}.png"
            if not (shots/name).is_file():
                raise RuntimeError(f"Missing stroke capture {name}")
            src=f"../{folder}/{name}"
            page+=f'<a href="{src}"><img src="{src}" alt="{label}">{label}</a>'
        page+=f'</div><p><a href="../{folder}/summary.json">Stroke measurements</a></p>'
        break
    picker="""<style>
#compare{max-width:1024px;margin:26px auto}#compare label{display:inline-block;margin:0 10px 12px 0}
#compare select{background:#263337;color:#faf8ee;border:1px solid #4f6966;border-radius:4px;padding:8px}
figure{position:relative;margin:0}figure img{margin:0}#left{position:absolute;inset:0;clip-path:inset(0 50% 0 0)}
#divider{position:absolute;left:50%;height:100%;top:0;width:2px;background:#a0f2d2}
#compare input{display:block;width:100%;accent-color:#8fddc2}</style>
<article id="compare"><label>View <select id="view"></select></label>
<label>Left <select id="a"></select></label><label>Right <select id="b"></select></label>
<figure><img id="right" alt="Right view"><img id="left" alt="Left view"><span id="divider"></span></figure>
<input aria-label="Comparison split" type="range" min="0" max="100" value="50"></article>
<script>
window.addEventListener("DOMContentLoaded",()=>{
const shots=Array.from(document.querySelectorAll('section'))
const find=x=>document.getElementById(x)
shots.forEach((s,i)=>find('view').add(new Option(s.querySelector('h2').textContent,i)))
for(const key of ['a','b']) shots[0].querySelectorAll('b').forEach((b,i)=>find(key).add(new Option(b.textContent,i)))
find('a').selectedIndex=1
find('b').selectedIndex=4
function refresh(){
  const imgs=shots[find('view').value].querySelectorAll('img')
  find('left').src=imgs[find('a').value].src
  find('right').src=imgs[find('b').value].src
  const split=document.querySelector('input').value
  find('left').style.clipPath='inset(0 '+(100-split)+'% 0 0)'
  find('divider').style.left=split+'%'
}
find('compare').oninput=refresh
refresh()
})
</script>"""
    page=page.replace("<section>",picker+"<section>",1)
    (root/"index.html").write_text(page,encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    root=args.out.resolve()
    if not args.verify_only:
        for name in VARIANTS:
            folder=root/name
            if (folder/"run.json").exists():
                summarize(folder,name)
                continue
            os.environ.update(ISOLITH_DRED="1",ISOLITH_GEO_AUDIT="1",ISOLITH_GEO_MATCH=name,
                              ISOLITH_MATERIAL_COVERAGE="1",ISOLITH_GEO_EVAL="1")
            if not run(Path("out/dev/src/editor").resolve(),folder,"assets/scenes/Mountain.scene",
                       430,START,script=list(path()),shots=True,trace=True,size=(1024,576)):
                raise RuntimeError(folder)
            print(summarize(folder,name),flush=True)
    gallery(root)
