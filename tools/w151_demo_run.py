"""From the integration checkout, run under isolith_slot.ps1 benchmark.

python -B tools/w151_demo_run.py build audit tour flight excavate move
Use --reports to select new evidence directories when repeating a case.
"""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from w151_run import digest
from w151_understory import prepare, verify, write


def run(root, demos, reports, manifest, case, dry_run):
    home = root / "out/dev/src/editor"
    out = reports / case
    prefs = out / "prefs"
    scene = Path(manifest["scene"])
    cfg = manifest["cases"][case]
    source = Path(manifest["input"]) if case == "build" else scene
    if not dry_run and not source.is_file():
        raise FileNotFoundError(source)
    if case == "build" and scene.exists() and not dry_run:
        raise FileExistsError(f"Use --demos with a fresh destination to repeat scene creation: {scene}")
    cmd = [home / "EditorDx12.exe", "--no-splash", "--scene", source,
           "--terrain-script", cfg["script"], "--headless-size", 1920, 1080,
           "--initial-camera", *cfg["camera"], "--exit-after-frame", cfg["frames"],
           "--profile-dump", out / "profile.csv"]
    visual = case in ("tour", "move", "excavate", "calcite")
    if visual:
        cmd += ["--capture-dir", out]
    if case == "build":
        cmd += ["--save-after", 99, "--save-scene", scene]
    cmd = list(map(str, cmd))
    if dry_run:
        print(subprocess.list2cmdline(cmd))
        return
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if revision != json.loads((home / "inputs.json").read_text())["commit"]:
        raise RuntimeError("Re-resolve the integration checkout before running the demo")
    prefs.mkdir(parents=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith("ISOLITH_")}
    env.update(manifest["settings"])
    env.update(APPDATA=str(prefs), LOCALAPPDATA=str(prefs), TEMP=str(prefs), TMP=str(prefs),
               ISOLITH_ASSET_MAP=str(home / "assets.tsv"), ISOLITH_DRED="1", ISOLITH_FIXED_REPLAY="1",
               ISOLITH_VG_ALLOCATOR="2", ISOLITH_MESH_MIB="512",
               ISOLITH_GRASS_PROFILE="1", ISOLITH_GRASS_TRACE=str(out / "grass.csv"))
    # Test automatic activation from the saved layer stack. No meadow fixture,
    # height seed override or explicit voxel-mode flag is injected.
    shutil.copyfile(cfg["script"], out / "actions.json")
    receipt = dict(command=cmd, start=datetime.now().isoformat(), commit=revision,
                   exe=digest(Path(cmd[0])), map=digest(home / "assets.tsv"),
                   source=digest(source), actions=digest(out / "actions.json"),
                   settings={k:v for k,v in env.items() if k.startswith("ISOLITH_")})
    write(out / "run.json", receipt)
    print(case, receipt["start"], flush=True)
    with (out / "console.log").open("wb") as stream:
        result = subprocess.run(cmd, cwd=home, env=env, stdout=stream, stderr=stream, timeout=600)
    for name in ("engine.log", "dx12-session.log", "dx12-errors.log"):
        path = home / "logs" / name
        if path.is_file():
            shutil.copyfile(path, out / name)
    log = out / "engine.log"
    text = log.read_text(encoding="utf-8-sig", errors="replace")
    if result.returncode or "Frame limit reached" not in text or re.search(r"\[error\]|\[critical\]|ok=false", text):
        raise RuntimeError(f"{case} exit={result.returncode}, inspect {log}")
    if visual:
        images = {label:f"frame-{frame}.png" for label, frame in
                  re.findall(r"\[ModelCapture\] (\S+) frame (\d+)", text)}
        expected = {a["label"] for a in json.loads((out / "actions.json").read_text()) if a["op"]=="capture"}
        if set(images) != expected or any(not (out / f).is_file() for f in images.values()):
            raise RuntimeError(f"Incomplete capture set for {case}")
        write(out / "captures.json", images)
    if case in ("build", "audit"):
        verify(scene, log if case == "audit" else None)
    with (out / "grass.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows or int(rows[-1]["meshLayers"]) != 10:
        raise RuntimeError(f"Expected 10 mesh layer bindings in {case}")
    receipt.update(exit=result.returncode, end=datetime.now().isoformat(), scene=digest(scene))
    (out / "run.json").write_text(json.dumps(receipt, indent=2))
    print("OK", case, receipt["end"], flush=True)


if __name__ == "__main__":
    root = Path.cwd()
    slot = root.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=("build", "tour", "audit", "flight", "excavate", "move"))
    parser.add_argument("--demos", type=Path, default=slot / "demos")
    parser.add_argument("--reports", type=Path, default=slot / "reports/demos")
    parser.add_argument("--source", type=Path, default=slot / "reports/control/paint-timed/Meadow.scene")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    demos = args.demos.resolve()
    if not (demos / "runs.json").exists():
        prepare(args.source.resolve(), demos, root / "Wave15Vegetation", slot / "Wave15Vegetation/library")
    manifest = json.loads((demos / "runs.json").read_text())
    for case in args.cases:
        run(root, demos, args.reports.resolve(), manifest, case, args.dry_run)
