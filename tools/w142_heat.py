"""Plot the GPU's fullSequence material detail maps and check their counters.

Run py -3.12 -B tools/w142_heat.py ../reports with numpy and Pillow on PYTHONPATH.
Each reports/<rev>/heat contains frame-N.png files and a summary.json.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from w142_graphs import BANDS, REVISIONS, band_metrics, distances, indexed, ratio, recovery_thresholds


# The map keeps sky, an incomplete blend without positive loss and a missing
# footprint distinct from complete or coarser terrain. Boundaries are inclusive
# at the upper end of each deficit interval.
LEGEND = (
    ("Other", "#182d40"), ("Exact", "#0f907c"), ("Fine only", "#61b8ef"),
    ("0–1 LOD", "#ffe29a"), ("1–2 LOD", "#f7a43c"), ("2–3 LOD", "#dc503d"),
    (">3 LOD", "#792c59"), ("Hole", "#fa76de"),
)
COLORS = np.array([list(bytes.fromhex(c[1:])) for _, c in LEGEND], dtype=np.uint8)


def decode(path):
    """Unpack the little-endian Inspect texture written by MaterialPass::writeBands."""
    with path.open("rb") as stream:
        width, height, frame = struct.unpack("<III", stream.read(12))
        if (path.name != f"materials.csv.frame-{frame}.bin" or not width or not height or
                path.stat().st_size != 12 + 4 * width * height):
            raise ValueError(f"{path} has an inconsistent heat map header")
        raw = np.fromfile(stream, dtype="<u4").reshape((height, width))
    state = raw & 7
    band = raw >> 3 & 7
    requested = (raw >> 6 & 4095).astype(np.int32)
    resolved = (raw >> 18).astype(np.int32)
    if np.any((state > 4) | (band >= len(BANDS)) | ((state == 0) & (raw != 0)) |
              ((state == 1) & (requested != resolved)) | ((state == 2) & (resolved > requested)) |
              ((state == 3) & (resolved < requested)) | ((state == 4) & (resolved != 0))):
        raise ValueError(f"{path} contains invalid terrain states or level pairs")

    # Subtract signed integers so that missing or fine-only taps cannot wrap.
    loss = np.maximum(0, resolved - requested)
    classes = np.where(state == 4, 7, state)
    for boundary in (256, 512, 768):
        classes += ((state == 3) & (loss > boundary))
    by_band = {}
    for i in range(len(BANDS)):
        visible = (band == i) & (state != 0)
        covered = visible & (state != 4)
        n = np.bincount(state[visible], minlength=5)
        by_band[i] = Counter(visible=int(n.sum()), exact=int(n[1]), fine_only=int(n[2]),
                             coarse=int(n[3]), uncovered=int(n[4]),
                             requested_q8=int(requested[visible].sum(dtype=np.int64)),
                             covered_requested_q8=int(requested[covered].sum(dtype=np.int64)),
                             resolved_q8=int(resolved[covered].sum(dtype=np.int64)),
                             deficit_q8=int(loss[covered].sum(dtype=np.int64)))
    return frame, COLORS[classes], by_band


def check(frame, size, counts, materials, bands):
    """The per-pixel map and scalar counters must agree on every recorded pixel."""
    if materials is not None:
        record = materials[frame]
        total = sum(counts.values(), Counter())
        expected = dict(visible_pixels=total["visible"], exact_pixels=total["exact"],
                        fallback_pixels=total["fine_only"] + total["coarse"],
                        uncovered_pixels=total["uncovered"], width=size[0], height=size[1])
        for key, n in expected.items():
            if key in record and int(record[key]) != n:
                raise ValueError(f"Frame {frame} disagrees with materials.csv for {key}")
    if bands:
        if frame not in bands:
            raise ValueError(f"Frame {frame} has no complete distance measurements")
        for i, values in counts.items():
            for key, n in values.items():
                if bands[frame][i].get(key) != n:
                    raise ValueError(f"Frame {frame} disagrees with band {i} for {key}")


def font(size, bold=False):
    try:
        return ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def render(path, rgb, wave, frame, stats):
    """Preserve the one-pixel-per-sample grid and place the key below it."""
    height, width = rgb.shape[:2]
    paper = Image.new("RGB", (max(1120, width), height + 104), "#f6f8f6")
    paper.paste(Image.fromarray(rgb), ((paper.width - width) // 2, 0))
    pen = ImageDraw.Draw(paper)
    ink = "#122e37"
    pen.text((22, height + 23), f"Wave {wave}   /   Frame {frame}", fill=ink, font=font(21, True), anchor="lm")
    if stats["visible"]:
        loss = stats["deficit_lod"]
        details = f"Exact {stats['exact_pct']:.2f}%     Valid {stats['valid_pct']:.2f}%"
        if loss is not None:
            details += f"     Mean LOD deficit {loss:.3f}"
    else:
        details = "No visible terrain"
    pen.text((paper.width - 22, height + 23), details, fill=ink, font=font(19, True), anchor="rm")
    pen.line((22, height + 47, paper.width - 22, height + 47), "#cfdad8")
    caption = font(18)
    for i, (label, color) in enumerate(LEGEND):
        x = 22 + i * (paper.width - 32) // len(LEGEND)
        y = height + 74
        pen.rounded_rectangle((x, y - 10, x + 23, y + 10), radius=3, fill=color)
        pen.text((x + 31, y), label, fill=ink, font=caption, anchor="lm")
    paper.save(path, compress_level=3)


def recovery(folder, materials, bands):
    """Use every measured hold frame, independent of the sparse map captures."""
    if materials is None or not (folder / "flight.bin.csv").exists():
        return None
    camera = indexed(folder / "flight.bin.csv")
    rows = []
    for frame, c in sorted(camera.items()):
        if float(c["t"]) < 15:
            continue
        if rows and rows[-1]["frame"] + 1 != frame:
            raise ValueError(f"{folder} has a gap during recovery at frame {frame}")
        m = materials[frame]
        near = sum((bands[frame][i] for i in range(3)), Counter()) if frame in bands else Counter()
        rows.append(dict(frame=frame, phase="recovery", cpu_ms=float(c.get("cpu_ms") or 0),
                         exact_pct=ratio(int(m["exact_pixels"]), int(m["visible_pixels"]), 100),
                         near_exact_pct=ratio(near["exact"], near["visible"], 100)))
    if not rows:
        return None
    return dict(first_frame=rows[0]["frame"], last_frame=rows[-1]["frame"],
                first_crossings=recovery_thresholds(rows),
                units="CPU frame wall milliseconds summed from the start of the hold through first crossing. "
                      "Near means under 15 m. Absent thresholds were not observed.")


def run(folder, wave):
    maps = sorted(folder.glob("materials.csv.frame-*.bin"))
    if not maps:
        return 0
    out = folder.parent / "heat"
    out.mkdir(exist_ok=True)
    materials = indexed(folder / "materials.csv") if (folder / "materials.csv").exists() else None
    bands = distances(folder / "materials.csv.bands.csv")
    frames = {}
    for path in maps:
        frame, rgb, counts = decode(path)
        check(frame, rgb.shape[1::-1], counts, materials, bands)
        total = sum(counts.values(), Counter())
        stats = band_metrics(total, total["visible"])
        stats["valid_pct"] = ratio(total["visible"] - total["uncovered"], total["visible"], 100)
        stats["near"] = band_metrics(counts[0] + counts[1] + counts[2], total["visible"])
        frames[frame] = stats
        render(out / f"frame-{frame}.png", rgb, wave, frame, stats)
    report = dict(wave=wave, source="fullSequence", checked_material_counts=materials is not None,
                  checked_distance_counts=bool(bands), recovery=recovery(folder, materials, bands),
                  legend=dict(LEGEND), frames=dict(sorted(frames.items())),
                  measurement="Full-resolution terrain footprints before lighting and postprocessing. "
                              "Exact requires both requested levels when blending. Fine only retains the "
                              "fine footprint alone. Deficit is positive resolved minus requested LOD, "
                              "averaged over covered pixels. Each bin includes its upper bound.")
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return len(maps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    root = parser.parse_args().reports.resolve()
    n = sum(run(root / rev / "fullSequence", wave) for rev, wave in REVISIONS.items())
    if not n:
        parser.error(f"No materials.csv.frame-N.bin captures in {root}/<revision>/fullSequence")
    print(f"Wrote {n} spatial LOD maps and per-revision heat/summary.json")
