"""Build an offline authoring review from existing native captures and calibrated traces."""
import argparse
import csv
from html import escape
import json
import os
from pathlib import Path
import re
from statistics import median
from urllib.parse import quote, unquote

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageStat

NAMES = {"source": "Original", "paint": "Paint", "undo": "Undo", "redo": "Redo",
         "section": "Section plane", "box": "Isolation box", "restored": "Unclipped",
         "excavated": "Excavated", "excavated section": "Section after cut", "reopened": "Reopened"}
EDIT = ("source", "paint", "undo", "redo")
OPERATIONS = {"fieldDab": "paint", "fieldUndo": "undo", "fieldRedo": "redo"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)


def timing(folder, log, materials):
    # TerrainScript and timeline frame numbers start at zero. The material trace and
    # PNG names count submitted frames starting at one. Use the actual command log.
    starts, ends, calibrated = {}, {}, set()
    for r in rows(folder/"timeline.csv"):
        n = int(r["frame"])
        if r["name"]=="Graphics calibrated" and r["value"]=="1":
            calibrated.add(n)
        if r["name"]=="Frame" and r["lane"]=="Main":
            starts[n] = int(r["begin_us"])
        if r["name"]=="Geology gradients and AO" and r["lane"]=="GPU Graphics (D3D12)":
            ends[n] = int(r["end_us"])
    events = [(op, int(frame)) for op, frame in re.findall(
        r"\[FieldScript\] (fieldDab|fieldUndo|fieldRedo|fieldView) frame (\d+)", log)]
    result = {}
    for i, (op, frame) in enumerate(events):
        if op not in OPERATIONS:
            continue
        stop = events[i+1][1] if i+1<len(events) else max(materials, default=frame)
        run = [r for f, r in sorted(materials.items()) if frame<f<=stop]
        edited = next((int(r["frame"]) for r in run if int(r["invalidated"])), None)
        first = next((int(r["frame"]) for r in run if edited and int(r["frame"])>=edited and
                      int(r["refreshed"])), None)
        delay = None
        if first and frame in starts and first-1 in calibrated and first-1 in ends:
            elapsed = ends[first-1]-starts[frame]
            if elapsed>=0:
                delay = round(elapsed/1000, 3)
        exact = next((int(r["frame"]) for r in run if edited and int(r["frame"])>=edited and
                      int(r["visible_pixels"]) and r["visible_pixels"]==r["exact_pixels"]), None)
        result[OPERATIONS[op]] = dict(commandFrame=frame, firstRefreshFrame=first,
                                      firstDetailMs=delay, firstExactFrame=exact,
                                      invalidated=sum(int(r["invalidated"]) for r in run))
    return result


def inspect(folder, out, motion=False):
    receipt = read(folder/"run.json")
    if not receipt["ok"] or receipt["exitCode"] or receipt["errors"]:
        raise ValueError(f"Unsuccessful run at {folder}")
    log = (folder/"engine.log").read_text(encoding="utf-8-sig", errors="replace")
    mat = {int(r["frame"]): r for r in rows(folder/"materials.csv")}
    qa = {} if motion else read(folder/"qa.json")
    captures = [(key, int(f)) for key,f in re.findall(r"\[ModelCapture\] (.*?) frame (\d+)", log)]
    if not captures or (not motion and dict(captures)!=qa["captures"]):
        raise ValueError(f"Capture log mismatch at {folder}")
    env = receipt["env"]
    info = dict(exe=receipt["exe"], tiling=env.get("ISOLITH_GEO_TILING"),
                batch=env.get("ISOLITH_GEO_BATCH"), failures=qa.get("failures", []),
                links={}, frames={}, timings=timing(folder, log, mat))
    for file in ("actions.json", "qa.json", "materials.csv", "timeline.csv", "run.json", "engine.log"):
        if (folder/file).is_file():
            info["links"][file] = url(folder/file, out)
    voxel = re.search(r"\[TerrainScript\] \d+ voxel ok=true ([\d.]+) ms", log)
    if voxel:
        info["voxelMs"] = float(voxel[1])
    probes = [(int(f), float(v)) for f,v in re.findall(r"\[FieldProbe\] .*? frame (\d+) value (\S+)", log)]
    for label, frame in captures:
        path = folder/f"frame-{frame}.png"
        with Image.open(path) as image:
            if image.size != (1280,720):
                raise ValueError(f"Unexpected native resolution {path}")
        row = mat.get(frame, {})
        visible = int(row.get("visible_pixels", 0))
        exact = 100*int(row["exact_pixels"])/visible if visible else None
        probe = next((value for n,value in reversed(probes) if n<frame), None)
        info["frames"][label] = dict(frame=frame, url=url(path,out), probe=probe, exact=exact,
                                     uncovered=int(row["uncovered_pixels"]) if visible else None)
    if motion:
        poses = [(int(f), [float(v) for v in loc.split()]) for f,loc in
                 re.findall(r"teleport ok=true frame (\d+) eye ([-.\deE+ ]+)", log)]
        if len(poses)<2:
            raise ValueError("Missing camera motion")
        previous = None
        for label, frame in captures:
            data = info["frames"][label]
            data["eye"] = next((p for f,p in reversed(poses) if f<frame), None)
            with Image.open(folder/f"frame-{frame}.png") as im:
                current = im.convert("RGB")
            if previous is not None:
                diff = ImageChops.difference(previous, current)
                data["mae"] = round(sum(ImageStat.Stat(diff).mean)/3, 5)
            previous = current
        steps = [v for k,v in info["frames"].items() if k.startswith("step")]
        if len(steps)!=len(poses) or [s["eye"] for s in steps]!=[p for f,p in poses]:
            raise ValueError("Camera step and capture counts differ")
        check = info["frames"]["settled"]
        if check["eye"]!=steps[-1]["eye"]:
            raise ValueError("Camera moved after final step")
        info["motion"] = dict(steps=len(steps), stepMm=round(median(
            (b[0]-a[0])*1000 for (_,a),(_,b) in zip(poses,poses[1:])), 3),
            medianMAE=round(median(s["mae"] for s in steps), 4), settledMAE=check["mae"])
    return info


def url(path, out):
    return quote(Path(os.path.relpath(path, out)).as_posix(), safe="/.")


def exact(data):
    v = data["exact"]
    if v is None:
        return "—"
    if 99.95 <= v < 100:
        return ">99.9% exact"
    return f"{v:.1f}% exact"


def render_sheet(groups, dest, title):
    margin, gutter, width = 24, 12, 384
    height = width*9//16
    row = height+89
    sheet = Image.new("RGB", (margin*2+4*width+3*gutter, 100+row*len(groups)+42), "#0e161b")
    draw = ImageDraw.Draw(sheet)

    def label(x,y,text,size,ink="#eff4ee",bold=False,anchor="la"):
        face = ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf",size)
        draw.text((x,y),text,font=face,fill=ink,anchor=anchor)

    label(margin, 13, title, 31, bold=True)
    label(margin, 57, "Reddish Granite   /   9 m brush     •     Each frame reports the share of visible terrain resolved at the requested level.", 18, "#a9c1c7")
    label(sheet.width-margin, 21, "ISOLITH    /    WAVE 12      •      DX12", 17, "#eeb889", True, "ra")
    for j,(heading, note, cards) in enumerate(groups):
        y = 93+j*row
        label(margin,y,heading,20,bold=True)
        label(sheet.width-margin,y+2,note,17,"#9fcbcd",anchor="ra")
        for i,(name,meta,path) in enumerate(cards):
            x = margin+i*(width+gutter)
            with Image.open(path) as original:
                pic = original.convert("RGB").resize((width,height),Image.Resampling.LANCZOS)
            sheet.paste(pic,(x,y+36))
            label(x,y+height+43,name,17,"#f1c098",True)
            label(x+width,y+height+44,f'F{meta["frame"]}   /   {exact(meta)}',15,"#a9c1c7",anchor="ra")
    label(margin, sheet.height-42, "Native captures reduced to fit. Open edits.html for the full images, measured refresh intervals and replay logs.", 16, "#9db4b9")
    sheet.save(dest)


STYLE = """
*{box-sizing:border-box}
body{margin:auto;max-width:1580px;padding:2.6vw;background:#0e161b;color:#eff4ee;font:16px/1.5 system-ui}
h1,h2,p{margin:0}h1{font-size:clamp(25px,3vw,46px);letter-spacing:-.035em;margin:.2em 0}
h2{font-size:21px;letter-spacing:-.02em}section{margin-top:24px;padding-top:14px;border-top:1px solid #35454c}
header,nav,figcaption,.title{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
small,footer,aside,.title span,p{color:#aeccd0}small{font-size:13px;font-weight:600;letter-spacing:.1em}
a{color:#ffc596;text-decoration:none}a:hover{text-decoration:underline}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:12px}
img{display:block;width:100%;aspect-ratio:16/9;object-fit:contain;background:#151e22}
figure{margin:0}figcaption{font-size:14px;margin-top:7px}b{color:#efc098}
table{width:100%;border-collapse:collapse;font-size:15px;font-variant-numeric:tabular-nums;margin:12px 0}
th,td{text-align:right;border-bottom:1px solid #283942;padding:7px}
th:first-child,td:first-child{text-align:left}th{font-weight:500;color:#aeccd0}
.links{display:flex;flex-wrap:wrap;gap:14px;font-size:14px;margin-top:9px}
.links strong{min-width:175px}details{margin-top:12px}summary{cursor:pointer;color:#efc098}
#scrub{max-width:1024px;margin:12px auto}input{width:100%;accent-color:#ffc596}
#track{display:flex;gap:.6em;flex-wrap:wrap;margin:8px 0}
.muted{color:#aeccd0}.scroll{overflow:auto}
@media(max-width:910px){.grid{grid-template-columns:repeat(2,1fr)}.title{display:block}}
@media(max-width:560px){.grid{grid-template-columns:1fr}}
"""


def build(root, out, motion):
    out.mkdir(parents=True,exist_ok=True)
    names = ("Mountain", "MountainCaves", "MountainCaves/reload")
    data = {n: inspect(root/n,out) for n in names}
    if motion:
        data["Motion"] = inspect(motion,out,True)
    mountain, caves, reload = [data[k] for k in names]
    if len({s["exe"] for s in (mountain,caves,reload)})!=1:
        raise ValueError("Mixed editor revisions in authoring captures")
    groups = []
    def card(scene, key):
        d = data[scene]["frames"][key]
        folder = motion if scene=="Motion" else root/scene
        return (NAMES.get(key, key.capitalize()), d, folder/f'frame-{d["frame"]}.png')

    def group(heading,note,scene,keys):
        groups.append((heading,note,[card(scene,key) for key in keys]))

    for scene, heading in (("Mountain","Mountain"),("MountainCaves","Mountain caves")):
        values = [data[scene]["frames"][k]["probe"] for k in EDIT]
        samples = "   →   ".join(f"{n:g}" if n is not None else "—" for n in values)
        group(heading+"   /   Paint history", "Ridge weight     "+samples,scene,EDIT)
    voxel = mountain.get("voxelMs")
    note = f"Subtractive brush     /     {voxel:.1f} ms terrain task" if voxel else "Subtractive brush"
    group("Mountain   /   Cuts and excavation",note,"Mountain",("section","box","excavated","excavated section"))
    sample = reload["frames"]["reopened"]["probe"]
    groups.append(("Mountain caves   /   Clipping and persistence",
                   f"Reopened weight     {sample:g}" if sample is not None else "Reopened in a new process",
                   [card("MountainCaves",k) for k in ("section","box","restored")]+[card(names[2],"reopened")]))
    if motion:
        m = data["Motion"]["motion"]
        keys = list(data["Motion"]["frames"])
        group("Camera motion   /   Lateral steps",f'{m["steps"]} steps    •    {m["stepMm"]:g} mm per step',
              "Motion",(keys[0],keys[m["steps"]//2],keys[-2],keys[-1]))
    scale = mountain["tiling"]
    title = "Geology in the editor"+(f"    /    {scale}× tiling" if scale else "")
    render_sheet(groups,out/"edits.png",title)
    frames = []
    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
            '<title>ISOLITH · Native authoring</title><style>'+STYLE+'</style>',
            '<header><small>ISOLITH &nbsp; / &nbsp; WAVE 12 &nbsp; • &nbsp; DX12 RELEASE</small>',
            '<nav><a href="edits.png">Contact sheet</a> · <a href="edits.json">Metrics</a> · <a href="#timings">Refresh timing</a></nav></header>',
            f'<h1>{escape(title)}</h1>',
            '<p>Reddish Granite &nbsp; / &nbsp; 9 m brush. Select a frame to inspect the original 1280 × 720 capture. Exact coverage measures the share of visible terrain resolved at the requested level.</p>']
    for name,r in data.items():
        if r["failures"]:
            html.append(f'<p><b>{name} failed checks</b> {escape(", ".join(r["failures"]))}</p>')
    for heading,note,cards in groups:
        html.append(f'<section><div class="title"><h2>{heading}</h2><span>{note}</span></div><div class="grid">')
        for label, item, _ in cards:
            html.append(f'<figure><a href="{item["url"]}"><img src="{item["url"]}" alt="{escape(heading+" "+label)}"></a>'
                        f'<figcaption><a href="{item["url"]}">{escape(label)}</a><span>F{item["frame"]} · {exact(item)}</span></figcaption></figure>')
        html.append('</div></section>')
    before = mountain["frames"]["restored"]
    after = mountain["frames"]["excavated"]
    html.append(f'<aside>Blue faces mark diagnostic caps. The coverage counter excludes these faces. '
                f'Inspect Mountain <a href="{before["url"]}">before excavation</a> and '
                f'<a href="{after["url"]}">after the cut</a>.</aside>')
    if motion:
        m = data["Motion"]["motion"]
        html.append(f'<p>Raw RGB difference between successive shots on a 0–255 scale had a median of {m["medianMAE"]:.3f}. The final same-pose difference was {m["settledMAE"]:.3f}. Camera displacement and cache changes both affect this measurement.</p>')
        html.append('<div id="scrub"><a id="open"><img id="image" alt="Camera motion frame"></a><input type="range" min="0" value="0" id="step" aria-label="Camera step"><aside id="readout"></aside><div id="track">')
        for name, item in data["Motion"]["frames"].items():
            frames.append(dict(name=name,**item))
            html.append(f'<a href="{item["url"]}">{escape(name)}</a>')
        html.append('</div></div><script>const items='+json.dumps(frames).replace('<','\\u003c')+""";
const get=id=>document.getElementById(id), step=get("step"); step.max=items.length-1;
function show(){ const d=items[step.value];get("open").href=get("image").src=d.url;
 get("readout").textContent=d.name+"   /   F"+d.frame+(d.eye?"   /   X "+d.eye[0]+" m":"")+
 (d.exact!=null?"   /   "+(d.exact<100&&d.exact>=99.995?">99.99":d.exact.toFixed(2))+"% exact":"")+(d.mae!=null?"   /   RGB difference "+d.mae.toFixed(3):""); }
step.oninput=show;show();</script>""")
    html.append('<section id="timings"><h2>Material response to field edits</h2><div class="scroll"><table><tr><th>Scene</th><th>Operation</th><th>Command</th><th>Invalidated pages</th><th>First refresh</th><th>First detail pass</th><th>First 100% exact</th></tr>')
    for scene in names[:2]:
        for op, row in data[scene]["timings"].items():
            delay = row["firstDetailMs"]
            cells = (scene, NAMES[op], row["commandFrame"], f'{row["invalidated"]:,}', row["firstRefreshFrame"] or "—",
                     f"{delay:.2f} ms" if delay is not None else "—", row["firstExactFrame"] or "—")
            html.append('<tr>'+''.join(f'<td>{x}</td>' for x in cells)+'</tr>')
    html.append('</table></div><p>Command frames count from zero. Material submissions and image numbers count from one. The interval starts at the CPU frame boundary of the command and ends when the calibrated GPU detail pass finishes on the first submission with refreshed pages. It includes queue time. A dash indicates missing timing or a threshold that was not reached before the next edit or cut.</p></section>')
    html.append('<section><h2>Replay evidence</h2>')
    for scene, entry in data.items():
        html.append(f'<div class="links"><strong>{scene}</strong>'+''.join(
            f'<a href="{link}">{file}</a>' for file,link in entry["links"].items())+'</div>')
    html.append('</section></html>')
    (out/"edits.html").write_text("\n".join(html),encoding="utf-8")
    (out/"edits.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
    for href in re.findall(r'(?:href|src)="([^"]+)"',"".join(html)):
        if not href.startswith("#") and not (out/unquote(href)).is_file():
            raise ValueError(f"Broken evidence link {href}")
    print(out/"edits.html")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("authoring",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--motion",type=Path,help="Optional camera run with start, step01... and settled captures")
    a = parser.parse_args()
    build(a.authoring.resolve(), (a.out or a.authoring).resolve(), a.motion.resolve() if a.motion else None)
