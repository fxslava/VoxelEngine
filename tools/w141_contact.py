"""Run from the integration checkout inside isolith_slot.ps1 benchmark."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess


def summarize(rows):
    if not rows:
        raise RuntimeError("Missing timing phase")
    result = {"frames": len(rows)}
    for key in ("frameMs", "cpuMs", "lockMs", "publishMs", "syncMs"):
        values = sorted(float(row[key]) for row in rows)
        result[key] = {"median": values[len(values)//2],
                       "p95": values[math.ceil(.95*len(values))-1], "peak": max(values)}
    for key in ("guarded", "blocked", "modelChanged"):
        result[key] = sum(row[key] == "true" for row in rows)
    result["travelMetres"] = sum(float(row["moved"]) for row in rows)
    return result


def verify(folder):
    log = (folder/"engine.log").read_text(encoding="utf-8-sig", errors="replace")
    if ("Frame limit reached" not in log or "DX12 Compute |" not in log or
            re.search(r"\[(?:critical|error)\]|ok=false|Capsule requires|Page failed", log)):
        raise RuntimeError("Incomplete or failed DX12 flight. Check engine.log")
    rows = [dict(re.findall(r"(\w+)=(\S+)", line)) for line in log.splitlines()
            if "[ContactTiming] enabled=true" in line]
    if len(rows) < 140:
        raise RuntimeError("Expected 140 or more contact timings")
    phases = {}
    for key, low, high, selected in [("flight", 25, 50, "false"), ("selection", 55, 80, "true"),
                                     ("transform", 81, 102, "true"), ("recovery", 107, 141, "false")]:
        phase = [row for row in rows if low <= int(row["frame"]) < high and row["selected"] == selected]
        if len(phase) < high-low-4:
            raise RuntimeError(f"Missing selection state during {key}")
        phases[key] = summarize(phase)
    if phases["selection"]["modelChanged"] or phases["transform"]["modelChanged"] < 6:
        raise RuntimeError("Selection invalidated terrain or moves failed to invalidate it")
    if sum(phase["travelMetres"] for phase in phases.values()) < .1:
        raise RuntimeError("Camera never travelled")
    result = dict(phases=phases, peakWorkerFenceMs=float(rows[-1]["peakWorkerFenceMs"]),
                  peakQueueMs=float(rows[-1]["peakQueueMs"]), cancelled=int(rows[-1]["cancelled"]))
    (folder/"summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runtime", type=Path, default=Path("out/dev/src/editor"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    folder = args.out.resolve()
    if args.verify_only:
        return verify(folder)
    runtime = args.runtime.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    prefs = folder/"prefs"
    prefs.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("ISOLITH_")}
    env.update(APPDATA=str(prefs), LOCALAPPDATA=str(prefs), ISOLITH_DRED="1", ISOLITH_VSYNC="0",
               ISOLITH_ASSET_MAP=str(runtime/"assets.tsv"), ISOLITH_CONTACT="nested",
               ISOLITH_CONTACT_TIMING="1", ISOLITH_CONTACT_SPEED="6", ISOLITH_CONTACT_SWEEP="0,0,20")
    name = "Flight gate"
    actions = [dict(op="primitive", name=name, shape="Sphere", blend=0, radius=3.5,
                    center=[92,162,-330], atFrame=4),
               dict(op="contactSelect", atFrame=6), dict(op="contactSelect", name=name, atFrame=50)]
    for i in range(10):
        actions.append(dict(op="move", name=name, center=[93+i,162,-330], atFrame=81+i*2))
    actions.append(dict(op="contactSelect", atFrame=102))
    script = folder/"actions.json"
    script.write_text(json.dumps(actions, indent=2))
    cmd = [runtime/"EditorApp.exe", "--backend", "dx12", "--no-splash",
           "--scene", "assets/scenes/Mountain.scene", "--headless-size", "800", "450",
           "--headless-camera", "92", "162", "-350", "--headless-pitch", "0",
           "--headless-pivot", "40", "--terrain-script", script,
           # Default screenshot readbacks at 45, 85 and 125 distort frame timing.
           "--exit-after-frame", "144"]
    with (folder/"console.log").open("wb") as stream:
        process = subprocess.run(cmd, cwd=runtime, env=env, stdout=stream, stderr=stream)
    shutil.copyfile(runtime/"logs/engine.log", folder/"engine.log")
    process.check_returncode()
    verify(folder)


if __name__ == "__main__":
    main()
