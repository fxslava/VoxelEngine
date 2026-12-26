"""Report capture differences without modifying any source image or reference."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.int16)


def skyline(path):
    # Both renderers use a constant grey clear color. Reject one-pixel
    # edge noise and require a vertical run of three non-background pixels.
    img = rgb(path)
    h, w = img.shape[:2]
    bg = np.median(img[4:16, 4:16], axis=(0, 1))
    surface = np.abs(img[2:] - bg).max(axis=2) > 5
    solid = surface[:-2] & surface[1:-1] & surface[2:]
    if not solid.any(axis=0).all():
        raise ValueError(f"{path} missing foreground columns")
    heights = (solid.argmax(axis=0) + 2.5) / h
    xs = (np.arange(w) + .5) / w
    return np.interp((np.arange(960) + .5) / 960, xs, heights) * 540, [w, h]


def compare_sky(a, b):
    old, size_a = skyline(a)
    new, size_b = skyline(b)
    delta = abs(new - old)
    return dict(raw_sizes=[size_a, size_b],
                peaks_960x540=[[int(s.argmin()), round(float(s.min()), 2)] for s in (old, new)],
                absolute_y_px=dict(zip(["p50", "p95", "max"], np.percentile(delta, [50, 95, 100]).round(3))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench", type=Path)
    folder = parser.parse_args().bench
    results = {}
    html = ["""<!doctype html><meta charset="utf-8"><title>Wave 4.1 frame comparisons</title>
<style>body{background:#12171c;color:#eee;font:16px system-ui;margin:3vw}
section{display:grid;grid-template-columns:1fr 1fr;gap:12px}
img{display:block;width:100%;margin:8px 0}a{color:#abddff}</style>
<h1>Wave 4.1 frame comparisons</h1>
<p>Open either frame for its raw capture. Mountain uses the same camera projection.
The legacy framebuffer is displayed at the editor aspect ratio. The skyline check uses normalized coordinates.
The live strokes run from frame 55 to 165. Differences may include streaming and shading changes.</p>"""]

    def pair(label, left, right, frame):
        html.append(f"<h2>{label} &middot; frame {frame}</h2><section>")
        paths = []
        for name in (left, right):
            path = folder / name / f"frame-{frame}.png"
            if not path.is_file():
                raise FileNotFoundError(path)
            paths.append(path)
            url = path.relative_to(folder).as_posix()
            html.append(f'<a href="{url}">{name}<img style="aspect-ratio:16/9" loading="lazy" src="{url}" alt="{name}"></a>')
        html.append("</section>")
        return paths

    for backend in ("dx", "cu"):
        label = "DX12 Compute" if backend == "dx" else "CUDA"
        paths = pair(f"Mountain / legacy DX12 and virtual {label}", "dx-after-legacy", backend+"-package-mountain", 300)
        results[backend+"-mountain"] = compare_sky(*paths)
        for task, frame in (("short", 60), ("travel", 240), ("travel", 300)):
            pair(f"{label} / Wave 4 and Wave 4.1 / {task}", backend+"-before-"+task, backend+"-final-"+task, frame)
        for task in ("height", "voxel"):
            rows = {}
            for frame in (45, 85, 125, 210):
                paths = pair(f"{label} / control and {task}", backend+"-final-control", backend+"-final-"+task, frame)
                a, b = map(rgb, paths)
                if a.shape != b.shape or a.shape != (540, 960, 3):
                    raise ValueError("Unmatched captures")
                changed = np.max(np.abs(a-b), axis=2) > 4
                center = changed[190:350, 400:560]
                rows[frame] = dict(center_160=int(center.sum()), outside=int(changed.sum()-center.sum()))
            results[backend+"-"+task] = rows
    # Diagnostic specific to this Mountain pose. Compare clear-color
    # candidates inside the slope, independently of page-level telemetry.
    pair("CUDA / Wave 4 and adaptive on the migrated input", "cu-before-mountain", "cu-package-mountain", 300)
    pair("CUDA / fixed and adaptive on the migrated input", "cu-fixed-mountain", "cu-package-mountain", 300)
    for case in ("cu-before-mountain", "cu-fixed-mountain", "cu-package-mountain", "dx-package-mountain"):
        if not (folder / case).is_dir():
            raise FileNotFoundError(case)
        rows = {}
        for frame in (125, 210, 240, 300):
            raw = rgb(folder / case / f"frame-{frame}.png")
            clear = (raw == raw[10, 10]).all(axis=-1)
            y, x = np.where(clear[250:290, 820:950])
            rows[frame] = dict(interior=int(clear[205:].sum()), right_xy=np.column_stack((x+820, y+250)).tolist())
        results[case+"-clear"] = rows
    (folder/"visuals.html").write_text("\n".join(html), encoding="utf-8")
    (folder/"visuals.json").write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
