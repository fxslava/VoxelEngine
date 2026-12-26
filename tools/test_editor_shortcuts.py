"""Run under isolith_slot.ps1 benchmark. Both builds must have their runtime shaders deployed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def exercise(app, scene, folder, case):
    profile = folder / "profile"
    profile.mkdir(parents=True)
    env = dict(os.environ, APPDATA=str(profile), LOCALAPPDATA=str(profile))
    args = [app, "--no-splash", "--scene", scene, "--capture-dir", folder]
    if case == "interactive":
        args += ["--initial-camera", 0, 556, -48, .55, 54, "--exercise-shortcuts"]
    else:
        args += ["--headless-camera", 0, 556, -48, "--headless-pitch", .55, "--headless-pivot", 54,
                 "--headless-size", 960, 540, "--exercise-sculpt-live", case, "--sculpt-start", 55,
                 "--exit-after-frame", 195]
        if case == "height":
            args += ["--stationary-sculpt"]
    args = list(map(str, args))
    (folder / "args.json").write_text(json.dumps(args, indent=2))
    with (folder / "output.txt").open("wb") as stream:
        result = subprocess.run(args, env=env, cwd=ROOT, timeout=240, stdout=stream, stderr=subprocess.STDOUT)
    log = folder / "engine.log"
    shutil.copyfile(ROOT / "logs/engine.log", log)
    data = log.read_text(encoding="utf-8-sig", errors="replace")
    if result.returncode or "[error]" in data or "Frame limit reached" not in data:
        raise RuntimeError(f"Editor failed, see {log}")
    frames = [int(f) for f in re.findall(r"\[SculptPreview\].*?input_frame=(\d+)", data)]
    gestures = re.findall(r"\[SculptGesture\].*?event=(\w+)", data)
    if case == "interactive":
        checks = re.findall(r"\[ShortcutReplay\] (.*)", data)
        if len(checks) != 7 or gestures != ["press", "cancel"] or "[SculptCommit]" in data or not frames:
            raise RuntimeError(f"Shortcut replay failed, see {log}")
        for frame in (45, 60, 85, 125):
            if not (folder / f"frame-{frame}.png.ui.png").is_file():
                raise RuntimeError(f"Missing UI image for frame {frame}")
    else:
        checks = []
        if gestures != ["press", "release"] or frames != list(range(55, 165)) or f"[SculptCommit] mode={case} " not in data:
            raise RuntimeError(f"Stroke interrupted or lost samples, see {log}")
    print(f"{app.name} {case} {gestures} {len(frames)} preview frames", flush=True)
    return dict(checks=checks, gestures=gestures, frames=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dx12", type=Path, required=True)
    parser.add_argument("--cuda", type=Path, required=True)
    parser.add_argument("--canyon", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scene = args.canyon.resolve(strict=True)
    snapshot = json.loads(scene.read_text(encoding="utf-8-sig"))["voxelSnapshot"]["id"]
    terrain = scene.with_suffix(".layers") / snapshot / "terrain.vta"
    out = args.out.resolve()
    out.mkdir(parents=True)
    report = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  scene=digest(scene), terrain=digest(terrain))
    for backend, exe in (("dx12", args.dx12), ("cuda", args.cuda)):
        app = exe.resolve(strict=True)
        report[backend] = dict(executable=digest(app))
        for case in ("interactive", "height", "voxel"):
            report[backend][case] = exercise(app, scene, out / backend / case, case)
    if report["dx12"]["interactive"]["checks"] != report["cuda"]["interactive"]["checks"]:
        raise RuntimeError("Interactive dispatch differs between the two backends")
    if report["scene"] != digest(scene) or report["terrain"] != digest(terrain):
        raise RuntimeError("Source scene changed during replay")
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PASS Canyon commands and sculpt input on both backends")


if __name__ == "__main__":
    main()
