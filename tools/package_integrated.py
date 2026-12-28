"""Stage portable Release editors from a clean DX-only checkout and pinned demos."""
import argparse
import re
import subprocess
import zipfile
from pathlib import Path

from distribution import check, command, copy, files, git, launches, read, repo, sha, write


def assemble(stage):
    check(not stage.exists(), "Use a fresh slot-local stage")
    check(not git("status", "--porcelain"), "Commit the tested source first")
    subprocess.run(["pwsh", "-NoProfile", "-File", repo/"tools/package_wave4.ps1",
                    "-Destination", stage, "-DxOnly"], check=True, cwd=repo)
    full = stage/"DX12"
    receipt = full/"config/wave4.json"
    build = read(receipt)
    check(build["cuda"] == "OFF" and build["revision"] == git("rev-parse", "HEAD"), build)
    # Replace the staging receipt after adding scenes and replacing the generic launcher.
    receipt.unlink()
    for binary in full.glob("*.exe"):
        check(not re.search(rb"(nvcuda|cudart|nvrtc|nvptxcompiler)[a-z0-9_]*\.dll\x00",
                            binary.read_bytes(), re.I), binary)
    for name in ("cinematic-controls.md", "integrated-gpu.md", "wave821.md"):
        copy(repo/"docs"/name, full/name)
    copy(repo/"tools/JoltPhysics-LICENSE.txt", full/"JoltPhysics-LICENSE.txt")
    for key, digest in read(repo/"tools/distribution-assets.json").items():
        target = full/"assets/scenes"/key
        copy(repo/"assets/scenes"/key, target)
        check(sha(target) == digest, key)
    for key, (scene, pose, preset) in launches.items():
        if key == "CUDA":
            continue
        name = f"Launch{key}.cmd"
        camera = " --initial-camera " + pose if pose else ""
        options = [f"set ISOLITH_PRESET={preset}"] if preset else []
        if key == "MountainCaves":
            options += ["echo Starting underground with camera fill. Press L to toggle.",
                        "set ISOLITH_CAMERA_LIGHT=1"]
        command(full/name, options + [
            f"EditorApp.exe --scene assets/scenes/{scene}.scene{camera} %* --backend dx12"])
        command(stage/name, [f'call "DX12\\{name}" %*'])
    for name,options in {
        "ReviewCanyon.cmd": ["set ISOLITH_QUALITY=2", "set ISOLITH_SHADOW_PLANE=1",
                             "echo High-quality PCF review. Expect slower rendering."],
        "CloseModeling.cmd": ["set ISOLITH_QUALITY=", "set ISOLITH_PROFILE=integrated",
                              "set ISOLITH_SHADOW_NEAR_M=60",
                              "echo Close modeling. First cascade limited to 60 metres."]
    }.items():
        command(full/name, options+['call LaunchCanyon.cmd %*'])
        command(stage/name, [f'call "DX12\\{name}" %*'])
    check(not list(full.rglob("*.ptx")), "Unexpected CUDA kernels")
    write(full/"config/build.json", dict(commit=build["revision"], cuda=False, release=True,
                                          sha256=sha(full/"EditorDx12.exe")))
    return full


def archive(stage):
    full = stage/"DX12"
    hashes = files(full)
    check(read(full/"config/build.json")["commit"] == git("rev-parse", "HEAD"), "Revision mismatch")
    for key, digest in read(repo/"tools/distribution-assets.json").items():
        check(hashes["assets/scenes/" + key] == digest, key)
    for edition in ("Full", "Modeling"):
        selected = {}
        with zipfile.ZipFile(stage/f"ISOLITH-DX12-{edition}.zip", "x", zipfile.ZIP_DEFLATED,
                             compresslevel=1) as pack:
            for name, digest in hashes.items():
                if edition == "Modeling":
                    if name.startswith("assets/scenes/") and not name.startswith(
                            ("assets/scenes/Foundry.", "assets/scenes/Canyon.")):
                        continue
                    if name.startswith("Launch") and launches[name[6:-4]][0] not in ("Foundry", "Canyon"):
                        continue
                selected[name] = digest
                pack.write(full/name, name)
        write(stage/"Reports"/(edition+".json"), selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("assemble", "archive"))
    parser.add_argument("stage", type=Path)
    args = parser.parse_args()
    (assemble if args.action == "assemble" else archive)(args.stage.resolve())
