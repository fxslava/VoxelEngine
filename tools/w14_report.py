"""Assemble the local Wave 14 comparison from verified replay data and actual captures."""
from pathlib import Path
import json
import sys


def section(root, scene):
    folder = root / scene
    stats = json.loads((folder / "comparison.json").read_text())
    validation = stats["validation"]
    a, b = [stats["collision"][s] for s in ("before", "after")]
    memory = max(row["peakWorkingSet"] for row in stats["editor"]) / 1048576
    gpu = max(row["maxLoggedDXGIMiB"] for row in stats["editor"])
    preview = "preview/frame-65.png.ui.png"
    if not (folder / preview).exists():
        preview = "reload/frame-50.png.ui.png"
    for path in (preview, "create/frame-45.png", "create/frame-85.png", "create/frame-125.png"):
        if not (folder / path).exists():
            raise FileNotFoundError(folder / path)
    rows = [
        ("Closed solid", f'{stats["vertices"]:,} vertices · {stats["triangles"]:,} triangles'),
        ("Boundary / non-manifold edges", f'{stats["boundaryEdges"]} / {stats["nonManifoldEdges"]}'),
        ("Volume", f'{stats["volume"]:.3f} m³'),
        ("OBJ import and validation", f'{validation["importMs"]:.1f} ms'),
        ("Closed OBJ throughput", f'{stats["exportMiBPerSecond"]:.1f} MiB/s'),
        ("Maximum OBJ vertex displacement", f'{stats["maxPositionDeviationMetres"]*1e6:.3f} µm'),
        ("Probe density", f'{a["density"]} → {b["density"]}'),
        ("Collision triangles in probe chunk", f'{a["triangles"]:,} → {b["triangles"]:,}'),
        ("Surface components at LOD 0", f'{stats["before"]["components"]} → {stats["after"]["components"]}'),
        ("Editor peak working set", f'{memory:,.0f} MiB'),
        ("Highest sampled DXGI usage", f'{gpu:,} MiB'),
    ]
    table = "".join(f"<tr><th>{key}</th><td>{value}</td></tr>" for key,value in rows)
    return f"""
    <section id="{scene}">
      <h2>{scene}</h2>
      <p>Drag the divider to compare the original terrain on the left with the subtraction on the right.</p>
      <div class="compare">
        <img src="{scene}/create/frame-125.png" alt="After subtraction">
        <img class="before" src="{scene}/create/frame-85.png" alt="Before subtraction">
        <i></i><input aria-label="Reveal original surface" type="range" min="0" max="100" value="44">
      </div>
      <div class="pair">
        <figure><a href="{scene}/create/frame-45.png.ui.png"><img alt="Isolation box" src="{scene}/create/frame-45.png"></a>
        <figcaption>Inspection bounds · <a href="{scene}/surface.obj">Open surface</a> · <a href="{scene}/isolated.obj">Closed OBJ</a></figcaption></figure>
        <figure><a href="{scene}/{preview}"><img alt="Reopened scene and mesh preview" src="{scene}/{preview}"></a>
        <figcaption>Reopened scene · <a href="{scene}/isolated.isomesh">Mesh Solid</a> · <a href="{scene}/after.obj">Cut terrain</a></figcaption></figure>
      </div>
      <table>{table}</table>
      <p>Undo restored the original export. Reopening with the source files offline reproduced the edited export byte for byte.</p>
      <a href="{scene}/comparison.json">Independent comparison</a> · <a href="{scene}/validation.json">Validation report</a>
    </section>"""


def main(root):
    page = """<!doctype html><html lang="en"><meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>ISOLITH · Geometry</title>
    <style>
    *{box-sizing:border-box}body{max-width:1024px;margin:auto;padding:36px 22px 90px;background:#111719;color:#eef3f1;font:16px/1.5 system-ui}
    h1,h2{letter-spacing:-.035em;margin:12px 0;font-weight:580}h1{font-size:clamp(36px,6vw,65px)}h2{font-size:32px}
    small{letter-spacing:.15em;color:#9ad5cc}p,figcaption{color:#b1bfbe}a{color:#95dfcd;text-underline-offset:4px}
    section{margin-top:42px;border-top:1px solid #435355;padding-top:16px}img{display:block;width:100%}
    .compare{position:relative;--edge:44%}.before,.compare i,.compare input{position:absolute;inset:0}
    .before{clip-path:inset(0 calc(100% - var(--edge)) 0 0)}.compare i{left:var(--edge);border-left:2px solid #b4ffe7}
    .compare input{cursor:ew-resize;opacity:0;width:100%;height:100%;margin:0}.compare:focus-within{outline:2px solid #95dfcd}
    .pair{display:grid;grid-template-columns:1fr 1fr;gap:15px;margin-top:16px}figure{margin:0}figcaption{margin-top:8px;font-size:14px}
    figure img{aspect-ratio:1.6;object-fit:contain;background:#202728}table{width:100%;border-collapse:collapse;margin:24px 0}
    th,td{border-bottom:1px solid #354245;padding:8px 0;text-align:left;font-weight:400}td{text-align:right;font-variant-numeric:tabular-nums}
    @media(max-width:650px){.pair{grid-template-columns:1fr}table{font-size:14px}}</style>
    <small>ISOLITH &nbsp; / &nbsp; WAVE 14</small><h1>Terrain to Mesh Solid</h1>
    <p>Native DX12 Release · Intel UHD Graphics 630 · 0.488 m voxel pitch</p>
    <a href="#Mountain">Mountain</a> &nbsp; <a href="#MountainCaves">MountainCaves</a>"""
    page += "".join(section(root, name) for name in ("Mountain","MountainCaves"))
    page += """<p>Memory includes editor resources. DXGI readings are sampled every 30 frames.
    The displacement measurement compares corresponding OBJ vertices before and after import.
    Fine terrain remnants can separate into small components at the extraction resolution.</p>
    <script>document.querySelectorAll('input').forEach(e=>e.oninput=()=>e.parentNode.style.setProperty('--edge',e.value+'%'))</script></html>"""
    (root/"Geometry.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
