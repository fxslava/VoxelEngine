"""Build the local Wave 15.1 viewer. Run from integration with ../reports."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
from urllib.parse import quote


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def build(reports, output):
    slot = reports.parent
    metrics = read(reports / "metrics.json")
    groups = []

    def link(path):
        return quote(os.path.relpath(path, output.parent).replace(os.sep, "/"), safe="/-._")

    def image(folder, file):
        path = folder / file
        if path.parent.resolve() != folder.resolve() or not re.fullmatch(r"frame-\d+\.png", file):
            return
        if path.is_file():
            ui = path.with_suffix(".png.ui.png")
            return [link(path), link(ui) if ui.is_file() else None, link(folder / "run.json")]

    demos = read(slot / "demos/runs.json").get("cases", {})
    for name, title in [("tour", "Understory · Surface tour"), ("move", "Understory · CSG movement"),
                        ("calcite", "Understory · Limestone stalactites"), ("excavate", "Understory · Excavation")]:
        folder = reports / "demos" / name
        if read(folder / "run.json").get("exit") != 0:
            continue
        images = read(folder / "captures.json")
        shots = []
        for label, file in sorted(images.items(), key=lambda pair: int(re.search(r"\d+", pair[1])[0])):
            if item := image(folder, file):
                shots.append([label.replace("_", " ").capitalize(), None, item])
        if shots:
            frames = demos.get(name, {}).get("frames")
            groups.append(dict(title=title, shots=shots, ui=False, note="Saved scene · "
                               + (str(frames)+" frame replay · " if frames else "") + "Independent captures"))

    for name, title in [("mixed-visual", "Mountain · Mixed meadow"),
                        ("mixed-caves-visual", "MountainCaves · Meadow"),
                        ("meadow-lod", "Mesh and billboard transitions"),
                        ("paint-visual", "Density, erase and tint"),
                        ("excavate-visual", "Mountain · Terrain cut"),
                        ("reload-visual", "Reopened painted scene"),
                        ("inspect-visual", "Distribution Asset inspector")]:
        shots = {}
        for side, index in [("control", 1), ("voxel", 2)]:
            folder = reports / side / ("import-visual" if side == "control" and name == "mixed-visual" else name)
            if read(folder / "run.json").get("exit") != 0:
                continue
            for path in folder.glob("frame-*.png"):
                if item := image(folder, path.name):
                    frame = int(path.stem.split("-")[1])
                    shots.setdefault(frame, [f"Frame {frame}", None, None])[index] = item
        if shots:
            note = {"meadow-lod": "Green near · Orange middle · Blue far · Magenta billboards",
                    "paint-visual": "Density 39–66 · Erase 87–98 · History 112–136 · Tint 155–195",
                    "excavate-visual": "Excavation at replay frame 55"}.get(name, "Separate capture pass")
            groups.append(dict(title=title, shots=[s for _, s in sorted(shots.items())],
                               ui=name in ("inspect-visual", "paint-visual"), note=note))

    data = dict(groups=groups, metrics=metrics, reports=link(reports), slot=link(slot),
                demos=bool(demos), hasMetrics=bool(metrics))
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    output.write_text(html.replace("/*PAYLOAD*/", json.dumps(data, separators=(",", ":"),
                      allow_nan=False).replace("<", r"\u003c")), encoding="utf-8")
    print(output, sum(len(g["shots"]) for g in groups), "shots,", len(metrics.get("cases", {})), "camera cases")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    reports = args.reports.resolve()
    build(reports, args.out.resolve() if args.out else reports.parent / "index.html")
