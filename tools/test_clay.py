"""Run in the ISOLITH benchmark lease against isolated Wave 6 scene copies."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from check_wave5_sculpt import audit

ROOT = Path(__file__).resolve().parents[1]
MASKS = ["Solid", "Soft Round", "Hard Round", "Square", "Clay", "Gaussian", "Noise", "Cracks", "Strata", "Rock"]
CAMERAS = {"Canyon": (0, 544, -28, .55, 30, 10), "Mountain": (92, 192, -330, .21, 40, 14)}


def snapshot(scene):
    key = json.loads(scene.read_text(encoding="utf-8-sig"))["voxelSnapshot"]["id"]
    terrain = scene.with_suffix(".layers") / key / "terrain.vta"
    with terrain.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(app, backend, scene, name, folder, index, mode):
    profile = folder / "profile"
    profile.mkdir(parents=True)
    env = dict(os.environ, APPDATA=str(profile), LOCALAPPDATA=str(profile),
               ISOLITH_ADAPTIVE="1", ISOLITH_DECISIONS="0")
    x, y, z, pitch, pivot, radius = CAMERAS[name]
    press = 125
    args = [app, "--no-splash", "--scene", scene, "--exercise-clay", index, radius,
            "--sculpt-start", press, "--exit-after-frame", 300]
    if mode == "interactive":
        args += ["--initial-camera", x, y, z, pitch, pivot]
    else:
        args += ["--headless-camera", x, y, z, "--headless-pitch", pitch,
                 "--headless-pivot", pivot, "--headless-size", 960, 540]
    if mode == "measure":
        env.update(ISOLITH_VALIDATE_BRUSHES="1", ISOLITH_PAGE_TRACE=str(folder / "events.csv"))
    elif mode == "cancel":
        args += ["--exercise-sculpt-live", "cancel-voxel"]
    else:
        args += ["--capture-dir", folder]
    if mode in ("measure", "build", "cut"):
        args += ["--stationary-sculpt"]
    if mode == "cut":
        args += ["--clay-cut"]
    args = list(map(str, args))
    (folder / "args.json").write_text(json.dumps(args, indent=2))
    with (folder / "output.txt").open("wb") as stream:
        result = subprocess.run(args, cwd=ROOT, env=env, timeout=180, stdout=stream, stderr=subprocess.STDOUT)
    log = folder / "engine.log"
    shutil.copyfile(ROOT / "logs/engine.log", log)
    data = log.read_text(encoding="utf-8-sig", errors="replace")
    if result.returncode or "[error]" in data or "Frame limit reached" not in data:
        raise RuntimeError(f"Editor failed, see {log}")
    frames = [int(f) for f in re.findall(r"\[SculptPreview\].*?input_frame=(\d+)", data)]
    if frames != list(range(press, press+110)) or f"[ClayReplay] alpha={MASKS[index]} " not in data:
        raise RuntimeError(f"Lost samples or wrong brush, see {log}")
    inverse = str(mode == "cut").lower()
    if f"[ClayGesture] inverted={inverse}" not in data:
        raise RuntimeError(f"Wrong inversion state, see {log}")
    if mode == "cancel":
        if "[SculptCommit]" in data or "event=cancel" not in data:
            raise RuntimeError(f"Cancellation failed, see {log}")
    elif data.count("[SculptCommit] mode=voxel") != 1:
        raise RuntimeError(f"Expected a single commit, see {log}")
    if mode == "measure":
        if f"[BrushValidation] backend={backend} passed=1" not in data:
            raise RuntimeError(f"Missing kernel probe, see {log}")
        probes = [line for line in data.splitlines() if f"[SmoothValidation] backend={backend} " in line]
        if len(probes) != 34 or not all("passed=1" in line for line in probes):
            raise RuntimeError(f"Incomplete Smooth validation in {log}")
        metrics = audit(folder, folder / "analysis", press)
        print(backend, metrics["changed_input_to_center_present_us"], flush=True)
        if not metrics["deadline_gate"] or not metrics["retained_gate"]:
            raise RuntimeError(f"Review publication or revision regressions in {folder}")
    elif mode != "cancel":
        for frame in (125, 210, 300):
            if not (folder / f"frame-{frame}.png").is_file():
                raise RuntimeError(f"Capture failed in {folder}")
    print(folder.name, len(frames), "previews", flush=True)


def gallery(folder):
    items = []
    for index, mode in [(i, "build") for i in range(len(MASKS))] + [(0, "cut"), (7, "cut")]:
        scenes = []
        for source in ("Mountain-DX12", "Canyon-CUDA"):
            case = folder / f"{source}-{index}-{mode}"
            paths = [case / f"frame-{frame}.png" for frame in (125, 210, 300)]
            if not all(path.is_file() for path in paths):
                raise RuntimeError(f"Missing comparison in {case}")
            scenes.append([path.relative_to(folder).as_posix() for path in paths])
        # These are the editor's linear scalar samples. The browser draws
        # previews directly from them. Scene frames stay byte-for-byte intact.
        raw = (case / "alpha.pgm").read_bytes().split(b"\n", 3)[-1] if index else bytes([255])
        items.append(dict(label=MASKS[index], mask=base64.b64encode(raw).decode(), scenes=scenes))
    template = Path(__file__).with_name("clay_gallery.html").read_text(encoding="utf-8-sig")
    (folder / "index.html").write_text(template.replace("/*CAPTURES*/null", json.dumps(items)), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dx12", type=Path, required=True)
    parser.add_argument("--cuda", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gallery", action="store_true", help="Render every mask on both scenes")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True)
    for name in CAMERAS:
        scene = (args.scenes / ("MountainVirtual.scene" if name == "Mountain" else "Canyon.scene")).resolve(strict=True)
        before = snapshot(scene)
        for app, backend in ((args.dx12, "DX12"), (args.cuda, "CUDA")):
            app = app.resolve(strict=True)
            if args.gallery:
                # The two scene columns deliberately use different devices.
                if (backend == "DX12") != (name == "Mountain"):
                    continue
                cases = [(i, "build") for i in range(len(MASKS))] + [(0, "cut"), (7, "cut")]
            else:
                cases = [(0 if name == "Canyon" else 9, "measure")]
                if name == "Canyon":
                    cases += [(8, "interactive"), (4, "cancel")]
            for index, mode in cases:
                folder = out / f"{name}-{backend}-{index}-{mode}"
                run(app, backend, scene, name, folder, index, mode)
        if before != snapshot(scene):
            raise RuntimeError(f"Source terrain changed for {name}")
        print(name, "source SHA256 unchanged", before, flush=True)
    if args.gallery:
        gallery(out)


if __name__ == "__main__":
    main()
