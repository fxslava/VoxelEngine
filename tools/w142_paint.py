"""Run the Mountain paint-tools replay under the slot benchmark lock, or inspect a recorded run."""
import argparse
import csv
import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image

LABELS = {
    15: "Initial Lit", 30: "Select field", 45: "Voxel Mask Brush", 60: "Switch mask",
    75: "Direct stroke", 90: "Undo mask", 105: "P off", 120: "P resume",
    135: "Terrain Layer Brush", 165: "Layer stroke", 180: "Undo layer stroke",
    195: "Colorize Brush", 210: "Create paint layer", 240: "Paint color",
    255: "Undo color", 270: "Redo color", 300: "Erase coverage",
    315: "Undo erase", 330: "Return to Lit",
}


def run(home, out):
    out.mkdir(parents=True)
    prefs = out / "prefs"
    prefs.mkdir()
    layout = out / "fields.ini"
    layout.write_text("[Isolith][Workspace]\nPanels=01110110000000000000\nTerrainLayers=0\n")
    env = {k:v for k,v in os.environ.items() if not k.startswith("ISOLITH_")}
    env.update(APPDATA=str(prefs), LOCALAPPDATA=str(prefs), TEMP=str(prefs), TMP=str(prefs),
               ISOLITH_DRED="1", ISOLITH_ASSET_MAP=str(home/"assets.tsv"),
               ISOLITH_VSYNC="0", ISOLITH_FIXED_REPLAY="1", ISOLITH_REPLAY_LAYOUT=str(layout),
               ISOLITH_TRACE_INPUT="1", ISOLITH_FIELDS_PANEL="1", ISOLITH_PAINT_INPUT="1",
               ISOLITH_SECTION_INPUT_TRACE=str(out/"input.csv"), ISOLITH_AUDIT_SEQUENCE="1",
               ISOLITH_FIELD_TRACE=str(out/"fields.csv"), ISOLITH_MATERIAL_TRACE=str(out/"materials.csv"))
    cmd = list(map(str, [home/"EditorDx12.exe", "--no-splash", "--scene", "assets/scenes/Mountain.scene",
                         "--initial-camera", 0, 69.94, -30, .30, 6, "--exit-after-frame", 335,
                         "--capture-dir", out, "--profile-dump", out/"profile.csv"]))
    receipt = {"command":cmd, "exe":hashlib.sha256((home/"EditorDx12.exe").read_bytes()).hexdigest(), "settings":{k:v for k,v in env.items() if k.startswith("ISOLITH_")}}
    with (out/"console.log").open("wb") as stream:
        result = subprocess.run(cmd, env=env, cwd=home, stdout=stream, stderr=stream, timeout=360)
    receipt["exitCode"] = result.returncode
    (out/"run.json").write_text(json.dumps(receipt, indent=2))
    for name in ("engine.log", "dx12-session.log", "dx12-errors.log"):
        src = home/"logs"/name
        if src.is_file():
            shutil.copyfile(src, out/name)
    log = (out/"engine.log").read_text(encoding="utf-8-sig", errors="replace")
    if result.returncode or "Frame limit reached" not in log or "[error]" in log or "[critical]" in log:
        raise RuntimeError(f"Check editor exit and logs in {out}")


def check_input(path):
    with path.open(newline="", encoding="utf-8-sig") as src:
        rows = {int(row["frame"]):{k:int(v) for k,v in row.items()} for row in csv.DictReader(src)}

    def need(n, **values):
        for key, expected in values.items():
            value = rows[n][key]
            if value != expected:
                raise RuntimeError(f"Frame {n} expected {key}={expected}, observed {value}")

    for n in range(15,331):
        need(n, section=0, box=0, view=0)
    need(15, field=0, paint=0, visualization=0)
    first, second = rows[30]["field"], rows[60]["field"]
    if not first or not second or first == second:
        raise RuntimeError("Two distinct masks must be selected by pointer")
    need(30, paint=0, visualization=0)
    need(45, paint=1, tool=0, visualization=1, target=first, field=first)
    for n in (60,75,90,120):
        need(n, paint=1, tool=0, visualization=1, target=second, field=second)
    need(105, paint=0, visualization=0)
    for n in (135,165,180):
        need(n, paint=1, tool=1, visualization=0, target=second, field=second, assigned=second,
             mask=1<<rows[n]["channel"], locked=0)
        if not rows[n]["layer"]:
            raise RuntimeError("Terrain stroke lacks a geological assignment")
    need(195, paint=1, tool=2, target=0, visualization=0)
    colors = rows[195]["colors"]
    color = rows[210]["target"]
    if color in (0,first,second):
        raise RuntimeError("Expected new color field")
    need(215, colors=colors, target=0, redoLayer=1)
    for n in (210,221,240,255,270,300,315):
        need(n, paint=1, tool=2, visualization=0, field=color, target=color, assigned=color,
             role=2, mask=15, locked=0, colors=colors+1)
    for n in (210,221,255):
        need(n, pages=0)
    need(300, operation=1)
    need(330, paint=0, visualization=0)
    for begin, end in ((60,75),(135,165),(221,240),(270,300)):
        if not any(rows[n]["stroke"] for n in range(begin,end)):
            raise RuntimeError(f"No live gesture between frames {begin} and {end}")
        need(end, stroke=0)
    for sequence in ((60,75,90), (135,165,180), (221,240,255,270,300,315)):
        for a,b in zip(sequence,sequence[1:]):
            if rows[b]["revision"] <= rows[a]["revision"]:
                raise RuntimeError(f"No committed field change between frames {a} and {b}")
    return {"firstMask":first, "secondMask":second, "terrainLayer":rows[135]["layer"],
            "colorField":color, "colorLayer":rows[240]["layer"]}


def check_pixels(out):
    def rgb(n):
        with Image.open(out/f"frame-{n}.png") as im:
            return np.asarray(im.convert("RGB"), dtype=np.int16)
    results = {}
    for before, after in ((30,45),(45,60),(60,75),(75,90),(135,165),(165,180),
                          (210,240),(240,255),(255,270),(270,300),(300,315)):
        a,b = rgb(before),rgb(after)
        if a.shape != b.shape:
            raise RuntimeError(f"Viewport extent changed at frames {before} and {after}")
        h,w = a.shape[:2]
        delta = np.abs(a-b).max(axis=2)
        core = delta[h//3:2*h//3,w//3:2*w//3]
        count = int((core>=8).sum())
        results[f"{before}-{after}"] = {"centerChanged8":count, "centerMeanMax":float(core.mean()),
                                         "wholeChanged8":int((delta>=8).sum())}
    (out/"paint-pixels.json").write_text(json.dumps(results, indent=2))
    for pair,stats in results.items():
        if stats["centerChanged8"] < 16:
            raise RuntimeError(f"Insufficient viewport change at {pair}, inspect paint-pixels.json")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runtime", type=Path, default=Path("out/dev/src/editor"))
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--input-only", action="store_true", help="Check CSV without requiring diagnostic captures")
    args = parser.parse_args()
    out = args.out.resolve()
    if not args.verify_only:
        run(args.runtime.resolve(), out)
    record = check_input(out/"input.csv")
    if not args.input_only:
        record["pixelChanges"] = check_pixels(out)
    record["labels"] = LABELS
    (out/"paint-results.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
