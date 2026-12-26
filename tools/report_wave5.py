"""Build an offline contact sheet of raw EditorApp captures, plus per-region metrics."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from check_wave41_visuals import rgb, compare_sky


def report(root, controls):
    data = {}
    html = ["""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>ISOLITH • Wave 5 review</title>
<style>
:root{color-scheme:dark}body{margin:0 auto;padding:32px 4vw;max-width:1780px;background:#121518;color:#e3e5e6;font:16px/1.5 system-ui}
strong,small{color:#ffa35c;letter-spacing:.13em}h1{font-size:clamp(28px,4vw,48px);margin:6px 0}
nav{display:flex;flex-wrap:wrap;gap:20px;position:sticky;top:0;background:#121518ed;padding:12px 0;border-bottom:1px solid #554331}
a{color:#ffb077;text-decoration:none}a:hover{text-decoration:underline}section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
h2{scroll-margin:80px;font-size:23px;margin-top:3rem}img{width:100%;display:block;margin:6px 0 16px}
p{max-width:85ch;color:#b9c1c7}summary{cursor:pointer;padding:8px 0}
@media(max-width:780px){section{grid-template-columns:1fr}nav{position:static}}</style>
<strong>ISOLITH &nbsp; / &nbsp; WAVE 5</strong><h1>Editor and terrain review</h1>
<p>RTX 5070 · 960 × 540 · Original swapchain and terrain images. Open a frame at native resolution.
The held input spans frames 55–164. Separate runs can differ in camera residency and shading.</p>
<nav><a href="#palette">Sculpt</a><a href="#cu">CUDA</a><a href="#dx">DX12</a><a href="#route">Camera</a>
<a href="#mountain">Mountain</a><a href="timelines/travel.html">Travel timeline</a>
<a href="final-charts/height.html">Height timeline</a><a href="final-charts/voxel.html">Voxel timeline</a><a href="visuals.json">Measurements</a></nav>"""]

    def pair(label, left, right, frame, ui=False, note=""):
        html.append(f"<h3>{label} · frame {frame}</h3><section>")
        paths = []
        for folder in (left, right):
            path = root / folder / (f"frame-{frame}.png" + (".ui.png" if ui else ""))
            if not path.is_file():
                raise FileNotFoundError(path)
            url = path.relative_to(root).as_posix()
            name = path.parent.name
            paths.append(path)
            html.append(f'<a href="{url}">{name}<img loading="lazy" src="{url}" alt="{name}"></a>')
        html.append("</section>")
        if note:
            html.append(f"<p>{note}</p>")
        return paths

    html.append('<h2 id="palette">Sculpt in EditorApp</h2>')
    for mode in ("height", "voxel"):
        pair(mode.title(), "palette/cuda-"+mode, "palette/dx12-"+mode, 85, True)
    for arm, label in (("cu", "CUDA"), ("dx", "DX12")):
        html.append(f'<h2 id="{arm}">{label} · Stationary brush</h2>')
        for tool in ("height", "voxel"):
            rows = {}
            for n in (45, 85, 125, 210, 300):
                paths = pair("Control and "+tool, controls+"/"+arm+"-final-control", "frame/"+arm+"-final-"+tool, n)
                a, b = map(rgb, paths)
                if a.shape != b.shape or a.shape != (540,960,3):
                    raise ValueError(paths)
                changed = np.max(abs(a-b), axis=2) > 4
                center = int(changed[190:350,400:560].sum())
                outer = int(changed.sum())-center
                rows[n] = dict(center_160=center, outside=outer)
                html.append(f"<p>{center:,} of 25,600 central pixels changed by over four channel levels. "
                            f"{outer:,} changed outside the square.</p>")
            data[arm+"-"+tool] = rows
            peer = "dx" if arm == "cu" else "cu"
            for kind, source, check in (
                ("Cancellation", arm+"-final-control", arm+"-final-cancel-"+tool),
                ("Reopen, undo and redo", arm+"-final-"+tool, peer+"-final-history-"+tool),
            ):
                html.append(f"<details><summary>{kind} · {tool}</summary>")
                folder = controls if source.endswith("-control") else "frame"
                a,b = map(rgb, pair(kind, folder+"/"+source, "frame/"+check, 300))
                raw = np.max(abs(a-b),axis=2)
                delta = raw > 4
                center = int(delta[190:350,400:560].sum())
                outer = int(delta.sum())-center
                data[check] = dict(reference=source, center_160=center, outside=outer,
                                   max_channel_delta=int(raw.max()), any_change=int((raw>0).sum()))
                html.append(f"<p>{center:,} central and {outer:,} outside pixels changed by over four levels. Peak difference {int(raw.max())}.</p></details>")
    html.append('<h2 id="route">Camera cuts · 384 MiB mesh</h2><p>First cut on frame 135, return on 250.</p>')
    for n in (125, 240, 300, 390):
        a,b = map(rgb,pair("Canyon", "camera/cu-final-travel", "camera/dx-final-travel", n))
        data["travel-"+str(n)] = dict(diff_gt4=int((np.max(abs(a-b),axis=2)>4).sum()))
    html.append('<h2 id="mountain">Mountain · Packaged builds</h2><p>Inspect the slope on the right. '
                'Clear-color pixels are candidates for a hole. A skyline match alone cannot certify closure.</p>')
    for n in (125,210,240,300):
        paths = pair("Mountain", "packaged/cu-package-mountain", "packaged/dx-package-mountain", n)
        rows = {"skyline":compare_sky(*paths)}
        for path in paths:
            raw = rgb(path)
            mask = (raw == raw[10,10]).all(axis=-1)
            y,x = np.where(mask[250:290,820:950])
            rows[path.parent.name] = dict(interior=int(mask[205:].sum()),right_xy=np.column_stack((x+820,y+250)).tolist())
        data["mountain-"+str(n)] = rows
    (root/"visuals.json").write_text(json.dumps(data,indent=2)+"\n")
    (root/"visuals.html").write_text("\n".join(html),encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--controls", default="frame")
    args = parser.parse_args()
    report(args.root,args.controls)
