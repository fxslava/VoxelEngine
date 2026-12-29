"""Run native geology authoring and clipping cases under isolith_slot.ps1 benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from PIL import Image, ImageChops, ImageStat

from w9_run import run
from w111_run import MOUNTAIN, CAVE, shot, view
from w111_check_stream import rows

FIELD = "Reddish Granite / ridge"
CASES = ("MountainCaves", "Mountain")


def route(name, reopen=False):
    cave = name == "MountainCaves"
    # Exact centers in the original L3 lattice. Both probes initially have zero ridge weight.
    center = [466.796875, 6.640625, -326.171875] if cave else [-107.421875, 30.078125, 17.578125]
    plane = -326 if cave else 19.53
    lo, hi = ([454, -3, -326], [482, 24, -315]) if cave else ([-114, 22, 19.53], [-97, 40, 26])

    def probe(at, expected):
        return dict(op="fieldProbe", atFrame=at, field=FIELD, center=center, expected=expected)

    if reopen:
        return [probe(12, .875), shot(48, "reopened")], 52
    actions = [
        probe(12, 0), shot(29, "source"),
        dict(op="fieldDab", atFrame=30, field=FIELD, center=center, radius=9, value=[.875, 0, 0, 0]),
        probe(31, .875), shot(49, "paint"),
        dict(op="fieldUndo", atFrame=50), probe(51, 0), shot(66, "undo"),
        dict(op="fieldRedo", atFrame=67), probe(68, .875), shot(84, "redo"),
        # Disable the diagnostic field overlay so the captures show the actual material.
        view(85, plane, FIELD, visible=False), shot(103, "section"),
        view(104, plane, FIELD, section=False, visible=False),
        dict(op="isolation", atFrame=105, min=lo, max=hi), shot(121, "box"),
        dict(op="isolation", atFrame=122, enabled=False), shot(141, "restored"),
    ]
    if cave:
        return actions, 150
    actions += [
        dict(op="voxel", atFrame=142, dabs=[dict(tool="subtract", center=[-105.47, 30.3, 17.1],
                                                 radius=5.5, strength=1)]),
        shot(197, "excavated"), probe(198, .875),
        view(199, plane, FIELD, visible=False), shot(217, "excavated section"),
        view(218, plane, FIELD, section=False, visible=False),
    ]
    return actions, 226


def compare(first, second):
    with Image.open(first) as a, Image.open(second) as b:
        delta = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
        return dict(maeRGB=sum(ImageStat.Stat(delta).mean)/3, bounds=delta.getbbox())


def audit(folder, name, reopen=False):
    receipt = json.loads((folder/"run.json").read_text())
    actions = json.loads((folder/"actions.json").read_text())
    if not receipt["ok"] or actions != route(name, reopen)[0]:
        raise ValueError(f"{folder} editor or action mismatch")
    log = (folder/"engine.log").read_text(encoding="utf-8-sig", errors="replace")
    fail = []
    imported = "[Geology] Loaded four editable Mountain fields" in log
    if imported == reopen:
        fail.append("unexpected seed import state")
    found = re.findall(r"\[FieldProbe\] (.*?) frame (\d+) value (\S+) expected (\S+)", log)
    measured = [float(v) for field, frame, v, expected in found if field == FIELD]
    if measured != [a["expected"] for a in actions if a["op"] == "fieldProbe"]:
        fail.append("scalar sample sequence")
    frames = {label: int(frame) for label, frame in re.findall(r"\[ModelCapture\] (.*?) frame (\d+)", log)}
    if list(frames) != [a["label"] for a in actions if a["op"] == "capture"]:
        raise ValueError(f"{folder} incomplete captures")
    images = {label: folder/f"frame-{frame}.png" for label, frame in frames.items()}
    for label, path in images.items():
        with Image.open(path) as image:
            if max(ImageStat.Stat(image.convert("RGB")).stddev) < 1:
                fail.append(f"blank capture {label}")
    diffs = {}
    if not reopen:
        tests = [("source", "paint"), ("source", "undo"), ("paint", "redo"),
                 ("redo", "section"), ("redo", "box")]
        if name == "Mountain":
            tests.append(("restored", "excavated"))
            if not re.search(r"\[TerrainScript\] \d+ voxel ok=true ", log):
                fail.append("excavation command")
        for a, b in tests:
            diffs[a+" / "+b] = compare(images[a], images[b])
            if b in ("paint", "section", "box", "excavated") and not diffs[a+" / "+b]["bounds"]:
                fail.append(f"no visible change {a} to {b}")
    else:
        original = folder.parent
        other = (original/"engine.log").read_text(encoding="utf-8-sig", errors="replace")
        frame = re.search(r"\[ModelCapture\] restored frame (\d+)", other)[1]
        diffs["restored / reopened"] = compare(original/f"frame-{frame}.png", images["reopened"])
    geometry = list(rows(folder/"section.csv"))
    if not geometry or any(int(r["invalid_ids"]) for r in geometry):
        fail.append("absent or invalid geometry feedback")
    if not reopen:
        plane = next(a["plane"] for a in actions if a["op"] == "fieldView")
        box = next(a for a in actions if a["op"] == "isolation")
        if not any(r["axis"] == "2" and abs(float(r["plane"])-plane)<.001 for r in geometry):
            fail.append("plane missing from clip trace")
        if not any(r["box_sign"] == "1" and all(abs(float(r[p+"_"+axis])-v)<.001
                   for p,key in (("lo", "min"), ("hi", "max")) for axis,v in zip("xyz", box[key]))
                   for r in geometry):
            fail.append("box missing from clip trace")
        if not geometry or geometry[-1]["box_sign"] != "0" or geometry[-1]["axis"] != "-1":
            fail.append("clipping remained active")
    materials = list(rows(folder/"materials.csv"))
    if not any(int(r["generated"]) for r in materials):
        fail.append("no material generation")
    result = dict(failures=fail, captures=frames, differences=diffs, scalarSamples=measured,
                  materialFrames=len(materials), generated=sum(int(r["generated"]) for r in materials),
                  tail=materials[-1] if materials else None)
    (folder/"qa.json").write_text(json.dumps(result, indent=2))
    print(folder, json.dumps(result), flush=True)
    return not fail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fields", type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--save-both", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    runtime = Path("out/dev/src/editor").resolve()
    if not args.audit_only:
        if not args.fields or not args.fields.is_file():
            parser.error("--fields requires the generated granite/Mountain.vvf")
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        if json.loads((runtime/"inputs.json").read_text())["commit"] != rev:
            raise ValueError("Re-resolve the current revision first")
        os.environ.update(ISOLITH_GRASS_PIPELINE="1", ISOLITH_GRASS_MODE="0", ISOLITH_VSYNC="0",
                          ISOLITH_EV="0", ISOLITH_SECTION_TRACE="1", ISOLITH_MATERIALS="1",
                          ISOLITH_GEO_ENABLE="1", ISOLITH_GEO_EVAL="1",
                          ISOLITH_GEO_FIELDS=str(args.fields.resolve()))
        os.environ.setdefault("ISOLITH_GEO_BATCH", "512")
    ok = True
    for name in args.cases:
        parent = args.out.resolve()/name
        snapshot = parent/"saved.scene" if name == "MountainCaves" or args.save_both else None
        for reopen in ([False, True] if snapshot else [False]):
            folder = parent/"reload" if reopen else parent
            if not args.audit_only:
                actions, frames = route(name, reopen)
                scene = snapshot if reopen else f"assets/scenes/{name}.scene"
                passed = run(runtime, folder, scene, frames, CAVE if name=="MountainCaves" else MOUNTAIN,
                             script=actions, save=None if reopen else snapshot, shots=True, trace=True)
                if not passed:
                    ok = False
                    break
            if snapshot and not reopen:
                manifest = json.loads(snapshot.read_text())["voxelSnapshot"]
                seed = snapshot.with_suffix(".layers")/manifest["id"]/"fields.vvf"
                if "fields.vvf" not in manifest["files"] or not seed.is_file():
                    raise ValueError("Snapshot omitted the field archive")
                if args.fields and hashlib.sha256(seed.read_bytes()).digest()==hashlib.sha256(args.fields.read_bytes()).digest():
                    raise ValueError("Snapshot field archive unchanged after paint")
            ok = audit(folder, name, reopen) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
