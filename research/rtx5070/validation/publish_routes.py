"""Publish audited trajectory profiles from cameraAudit logs. CPU only."""
import csv
import json
from pathlib import Path
import numpy as np
from route import sha, paths, inspect, radii, RUNTIME

HERE = Path(__file__).resolve().parent


def profile(scene, name, rows):
    # X is cumulative distance. Collapse repeated holds for the profile only.
    moving = [rows[0]] + [r for r in rows[1:] if r["step_m"]]
    dist = np.cumsum([r["step_m"] for r in moving])
    top = np.array([r["top_y"] for r in moving])
    eye = np.array([r["y"] for r in moving])
    down = np.array([r["down_m"] for r in moving])
    radius = np.array([r["radius"] for r in moving])
    lo = 20*np.floor(min(top.min(), eye.min())/20)
    hi = 20*np.ceil(max(top.max(), eye.max())/20)
    x = 70+960*dist/dist[-1]
    y = lambda v: 258-191*(v-lo)/(hi-lo)
    title = "Close, rapid flight and extended flight" if name.endswith("sweep") else "High-turnover traverse"
    def pts(a):
        return " ".join(f"{u:.2f},{v:.2f}" for u, v in zip(x, a))
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="420" viewBox="0 0 1080 420">',
           '<style>text{font:14px Segoe UI,sans-serif;fill:#223732}.bold{font-size:20px;font-weight:600}</style>',
           '<rect width="1080" height="420" rx="8" fill="#fffdf7"/>',
           f'<text class="bold" x="30" y="34">{scene} · {title}</text>',
           '<text x="70" y="58">Elevation (m)</text>',
           '<text x="1018" y="34" text-anchor="end">Camera ●   /   Terrain ◆</text>']
    for v in np.linspace(lo, hi, 5):
        svg += [f'<path d="M70 {y(v)}H1030" stroke="#deded6"/>',
                f'<text x="59" y="{y(v)+5}" text-anchor="end">{v:g}</text>']
    svg += [f'<polygon fill="#cbc5b7" points="70,258 {pts(y(top))} 1030,258"/>',
            f'<polyline points="{pts(y(top))}" fill="none" stroke="#756957" stroke-width="1.5"/>',
            f'<polyline points="{pts(y(eye))}" fill="none" stroke="#006451" stroke-width="2.5"/>',
            '<text x="70" y="287">Local downward clearance (m)</text>']
    floor = 10*np.ceil(down.max()/10)
    bottom = 370-70*down/floor
    svg += [f'<text x="58" y="305" text-anchor="end">{floor:g}</text>',
            '<text x="58" y="375" text-anchor="end">0</text>',
            '<path d="M70 370H1030M70 300H1030" stroke="#dddcd5"/>',
            f'<polyline points="{pts(bottom)}" fill="none" stroke="#006451" stroke-width="2"/>',
            f'<polyline points="{pts(370-70*radius/floor)}" fill="none" stroke="#ac482e" stroke-width="2" stroke-dasharray="6 3"/>']
    for i, v in enumerate(np.linspace(0, dist[-1], 6)):
        svg.append(f'<text x="{70+192*i}" y="391" text-anchor="middle">{v:,.0f}</text>')
    svg.append('<text x="550" y="411" text-anchor="middle">Distance travelled (m)</text>')
    for i, r in enumerate(moving):
        svg += [f'<circle cx="{x[i]}" cy="{y(eye[i])}" r="3" fill="#006451"><title>Frame {r["frame"]} · '
                f'camera {eye[i]:.2f} m · terrain {top[i]:.2f} m · down {down[i]:.2f} m</title></circle>']
    svg += [f'<text x="1030" y="287" text-anchor="end">Minimum down {down.min():.2f} m · '
            f'rapid {down[radius==5].min():.2f} m</text>', '</svg>']
    return "".join(svg)


def publish(root):
    out = root/"validation"
    audit = json.loads((out/"audit.json").read_text())
    text = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">',
            '<title>ISOLITH · Camera clearance</title><style>body{margin:36px auto;padding:0 4%;max-width:1080px;background:#eff2ed;color:#223732;font:16px/1.5 Segoe UI,sans-serif}svg{width:100%;height:auto}h1{font:40px Georgia}a{color:#006451}</style>',
            '<h1>Camera clearance</h1><p>All normal routes passed the composed L0 terrain audit. '
            'The minimum guaranteed clearance along each rapid segment is <b>5 m in every direction</b>. '
            'The stationary Close pose and its 24 slow steps require <b>0.25 m</b>. '
            'Green traces show the camera and local downward distance. The red dashed line shows required clearance. '
            'The shaded surface is the highest terrain hit in each vertical column.</p>',
            '<p>Every segment was split into intervals no longer than half a voxel. Every corner of every cell touching '
            'an interval’s radius-expanded box had to be air. Two-sided triangle rays and local density checks include '
            'cave floors and roofs. Vertical distance is measured at each frame and can exceed this conservative swept bound. '
            'Hover points for values. Repeated stationary samples share one horizontal coordinate.</p>']
    outputs = ["cameras.csv", "audit.json"]
    with (out/"cameras.csv").open(newline="") as stream:
        table = list(csv.DictReader(stream))
    diagnosis = ["<h2>Historical routes · diagnostic only</h2><p>One-based frame ranges below show failed clearance checks, including the segment ending at each frame. Solid centers are listed separately.</p>"]
    for scene, entry in audit.items():
        folder = out/scene
        receipt = json.loads((folder/"run.json").read_text())
        if (entry["actions_sha256"] != sha(folder/"actions.json") or entry["log_sha256"] != sha(folder/"engine.log")
                or receipt["exe"] != entry["exe"] or entry["map_sha256"] != sha(RUNTIME/"assets.tsv")
                or receipt["command"][receipt["command"].index("--scene")+1] != f"assets/scenes/{scene}.scene"):
            raise ValueError(f"Stale audit in {folder}")
        cases = dict(paths(scene))
        actions = json.loads((folder/"actions.json").read_text())
        if actions != [dict(op="cameraAudit", label=label, atFrame=16, radii=radii(label, len(eyes)), eyes=eyes)
                       for label, eyes in cases.items()]:
            raise ValueError(f"Different planned audit in {folder}")
        records, summary, _ = inspect(folder, cases, scene)
        expected = [{k: str(v) if v is not None else "" for k, v in r.items()} for r in records]
        if summary != entry["paths"] or expected != [r for r in table if r["scene"] == scene]:
            raise ValueError("Camera table differs from engine evidence")
        for key, info in summary.items():
            if key.startswith("corrected_"):
                if info["unsafe"]:
                    raise ValueError(f"{scene} {key} failed clearance")
                svg = profile(scene, key, [r for r in records if r["path"] == key])
                target = f"{scene}-{key}.svg"
                (out/target).write_text(svg, encoding="utf-8")
                outputs.append(target)
                text += [svg, f'<p><a href="{target}">Open SVG</a> · {info["frames"]} frames · max step {info["max_step_m"]:.2f} m · voxel pitch {info["pitch"]:.4f} m</p>']
            elif key.startswith("original_"):
                def spans(pairs):
                    return ", ".join(str(a) if a==b else f"{a}–{b}" for a,b in pairs) or "none"
                diagnosis.append(f'<p><b>{scene} / {key}</b> · failed {spans(info["unsafe"])} · solid {spans(info["inside"])} · surface crossings {spans(info["crossings"])}</p>')
            else:
                diagnosis.append(f'<p>{scene} / {key} · {info["bounded"]} locally clear poses with both a floor and a roof.</p>')
    text.extend(diagnosis)
    text.append('<p><a href="cameras.csv">Per-frame checks</a> · <a href="audit.json">Audit summary</a></p></html>')
    (out/"trajectory.html").write_text("\n".join(text), encoding="utf-8")
    outputs.append("trajectory.html")
    (out/"validated.json").write_text(json.dumps({f: sha(out/f) for f in outputs}, indent=2))


if __name__ == "__main__":
    import sys
    publish(Path(sys.argv[1]).resolve())
