"""Generate terrain-following paths and validate them offline using live DX12 composition.

Launch the audit from the resolved checkout under the adapter lock. Timing runs
use pose, actions(still,stress) and trajectory() only. The cameraAudit operation
is deliberately absent from the timed scripts.
"""
import argparse
import csv
from functools import cache
import hashlib
import json
import os
import re
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent
RUNTIME = Path("out/dev/src/editor").resolve()
pose = [0, 69.94, -30, .30, 6]
RADIUS = .25
RAPID = 5.


@cache
def elevation():
    # The Wave 10 L0 lattice. Match voxel_masks.mountain_sources without
    # decoding the albedo or modifying the mapped source.
    metadata = json.loads((RUNTIME / "inputs.json").read_text())
    path = metadata["assets"]["assets/mountain.r32"]["source"]
    raw = np.memmap(path, dtype="<f4", mode="r", shape=(8193, 8193))
    low, high = float(raw.min()), float(raw.max())
    if not np.isfinite([low, high]).all() or low >= high:
        raise ValueError("Invalid Mountain height range")
    taps = np.arange(4097)*2
    y = np.zeros((4097, 4097), dtype=np.float64)
    for u in (taps, np.maximum(0, taps-1)):
        for v in (taps, np.maximum(0, taps-1)):
            y += (raw[np.ix_(u, v)]-low)/(high-low)
    return (y*(300/4)-50).astype("<f4")


def ceiling(a, b, pad):
    lower = np.floor((np.minimum(a, b)+1000-pad)*2.048).astype(int)
    upper = np.ceil((np.maximum(a, b)+1000+pad)*2.048).astype(int)
    if lower.min() < 0 or upper.max() > 4096:
        raise ValueError("Path leaves Mountain")
    return float(elevation()[lower[1]:upper[1]+1, lower[0]:upper[0]+1].max())


def follow(xz):
    # Cover every swept footprint, including the terrain between the poses.
    # Limit vertical speed by lifting neighbours before smoothing, anticipating ridges.
    ground = np.array([ceiling(q, q, 0) for q in xz])
    swept = np.array([ceiling(a, b, RAPID+1) for a, b in zip(xz, xz[1:])])
    floor = np.maximum(np.r_[swept[0], swept], np.r_[swept, swept[-1]])+RAPID+1.5
    y = np.maximum(floor, ground+7.6)
    for order in [y, y[::-1]]:
        for i in range(1, len(order)):
            order[i] = max(order[i], order[i-1]-13.5)
    y = np.maximum(y, np.convolve(np.pad(y, 2, mode="edge"), [1/9, 2/9, 3/9, 2/9, 1/9], mode="valid"))
    if np.min(np.minimum(y[:-1], y[1:])-swept) < RAPID+1:
        raise ValueError("Swept flight failed Wave 10 height preflight")
    return y


def original_eyes():
    eyes = [[.14*(i+1), pose[1], -30+.045*i] for i in range(24)]
    eyes += [[-250+i*17, 215, -290+i*11] for i in range(12)]
    x, y, z = eyes[-1]
    for dx, dz in [(27, 0), (0, 27), (-27, 0), (0, -27)]:
        for i in range(12):
            x += dx
            z += dz
            eyes.append([x, y, z])
    return eyes


@cache
def corrected_eyes():
    original = np.array(original_eyes())[:, [0, 2]]
    close = original[:24]
    # Replace the long camera cut with a cubic approach to the same rapid-flight
    # endpoint. Round the three sharp corners of the subsequent square.
    start, end = close[-1], original[35]
    t = np.linspace(0, 1, 13)[:, None]
    bridge = (1-t)**3*start + 3*t*(1-t)**2*start + 3*t*t*(1-t)*(end-[86, 0]) + t**3*end
    xz = np.vstack([bridge, original[36:]])
    for i in (24, 36, 48):
        part = xz[i-3:i+4]
        s = np.linspace(0, 1, 7)[:, None]
        part[:] = (1-s)**2*part[0] + 2*s*(1-s)*part[3] + s**2*part[-1]
    y = follow(xz)
    # Keep the original close-up. Rise gradually during the 24 slow steps.
    f = np.arange(1, 25)/24
    near = pose[1]+(y[0]-pose[1])*f
    eyes = np.column_stack((np.vstack([close, xz[1:]])[:, 0], np.r_[near, y[1:]],
                            np.vstack([close, xz[1:]])[:, 1]))
    if len(eyes) != 84 or np.max(np.linalg.norm(np.diff(eyes, axis=0), axis=1)) >= 31:
        raise ValueError("Unexpected flight length or speed")
    return eyes.round(5).tolist()


def commands(still, eyes):
    return [dict(op="teleport", atFrame=still+i, eye=p) for i, p in enumerate(eyes)]


def actions(still, stress=True, original=False):
    eyes = original_eyes() if original else corrected_eyes()
    return commands(still, eyes[:84 if stress else 36])


def trajectory(original=False):
    xz = np.array([[-576+24*i, 400] for i in range(49)])
    if original:
        metadata = json.loads((RUNTIME / "inputs.json").read_text())
        path = metadata["assets"]["assets/mountain.r32"]["source"]
        raw = np.memmap(path, dtype="<f4", mode="r", shape=(8193, 8193))
        low, high = float(raw.min()), float(raw.max())
        y = []
        for x, z in xz:
            u, v = [2*round((k+1000)*2.048) for k in (x, z)]
            h = (float(raw[v-1:v+1, u-1:u+1].mean())-low)*300/(high-low)-50
            y.append(round(h+6, 5))
    else:
        y = follow(xz)
    eye = np.column_stack((xz[:, 0], y, xz[:, 1])).round(5).tolist()
    return [*eye[0], 1.15, 3.2], commands(64, eye[1:])


def positions(start, script, count):
    pos = start[:3]
    mapping = {a["atFrame"]: a["eye"] for a in script}
    eyes = []
    for frame in range(count):
        pos = mapping.get(frame, pos)
        eyes.append(pos)
    return eyes



def verify_replay(folder, pose, actions, *, turn=False):
    """Check all headless camera inputs, frame numbers and effective teleport coordinates.

    EditorCamera::setPose assigns eye unchanged. Check contact is disabled and
    reject extra command-line camera drivers. Return one-based trace positions
    in order, including all frames without a camera command.
    """
    folder = Path(folder)
    receipt = json.loads((folder/"run.json").read_text())
    cmd, env = receipt["command"], receipt["env"]
    log = (folder/"engine.log").read_text(encoding="utf-8-sig", errors="replace")
    accepted = {"--backend", "--scene", "--no-splash", "--profile-dump", "--headless-size",
                "--exit-after-frame", "--headless-camera", "--headless-pitch", "--headless-pivot",
                "--terrain-script", "--capture-dir", "--no-feedback"}
    flags = [x for x in cmd if x.startswith("--")]
    if (not receipt["ok"] or set(flags)-accepted or len(flags) != len(set(flags))
            or env.get("ISOLITH_FIXED_REPLAY") != "1" or "ISOLITH_CINE_RESIZE_TEST" in env
            or ("ISOLITH_TURN_TEST" in env) != turn or "ISOLITH_CONTACT" in env
            or "[Contact] camera collision requested=false" not in log
            or "[Editor] Headless: fixed camera route" not in log):
        raise ValueError(f"Unexpected camera driver in {folder}")
    first = cmd.index("--headless-camera")+1
    args = cmd[first:first+3]+[cmd[cmd.index(k)+1] for k in ("--headless-pitch", "--headless-pivot")]
    if not np.array_equal(np.array(args, dtype=np.float32), np.array(pose, dtype=np.float32)):
        raise ValueError(f"Initial pose mismatch in {folder}")
    count = int(cmd[cmd.index("--exit-after-frame")+1])
    if f"Frame limit reached ({count})" not in log:
        raise ValueError(f"Unexpected replay length in {folder}")
    script = json.loads((folder/"actions.json").read_text()) if "--terrain-script" in flags else []
    if (actions or []) != script or any(a["op"] not in ("teleport", "capture", "voxel", "geology")
                                     for a in script):
        raise ValueError(f"Unexpected terrain script in {folder}")
    expected = [(i, a["atFrame"], a["eye"]) for i, a in enumerate(script) if a["op"] == "teleport"]
    pattern = r"\[TerrainScript\] (\d+) teleport ok=true frame (\d+) eye (\S+) (\S+) (\S+)"
    actual = re.findall(pattern, log)
    if len(actual) != len(expected):
        raise ValueError(f"Incomplete teleport trace in {folder}")
    for (index, frame, *eye), (i, tick, wanted) in zip(actual, expected):
        if (int(index) != i or int(frame) != tick or tick >= count
                or not np.array_equal(np.array(eye, dtype=np.float32), np.array(wanted, dtype=np.float32))):
            raise ValueError(f"Unexpected eye at tick {tick} in {folder}")
    if (folder/"materials.csv").exists():
        with (folder/"materials.csv").open(newline="") as stream:
            frames = sorted(int(r["frame"]) for r in csv.DictReader(stream))
        if frames != list(range(1, count+1)):
            raise ValueError(f"Incomplete material trace in {folder}")
    return positions(pose, [a for a in script if a["op"] == "teleport"], count)


def radii(name, n):
    if name in ("chamber", "below"):
        return [RADIUS]*n
    if "traverse" in name:
        return [RAPID]*n
    close = 312 if "sweep" in name else 248
    return [RADIUS]*close + [RAPID]*(n-close)


def paths(scene):
    if scene == "MountainCaves":
        # Independent controls in two known voids from tools/w9_cave.json.
        yield "below", [[465, 0, -340+i*.05] for i in range(-10, 11)]
        yield "chamber", [[-304.6875+i*.05, -42.1875, -171.875] for i in range(-10, 11)]
    for original, prefix in [(False, "corrected"), (True, "original")]:
        for label, still, move in [("editor", 224, 36), ("sweep", 288, 84)]:
            if not original and label == "editor":
                continue
            yield prefix+"_"+label, positions(pose, actions(still, move == 84, original), still+move+5)
        if scene == "Mountain":
            start, script = trajectory(original)
            yield prefix+"_traverse", positions(start, script, 117)


def ranges(indices):
    result = []
    for f in indices:
        if result and f == result[-1][1]+1:
            result[-1][1] = f
        else:
            result.append([f, f])
    return result


def inspect(folder, cases, scene):
    receipt = json.loads((folder/"run.json").read_text())
    if not receipt["ok"]:
        raise ValueError(f"Audit failed in {folder}")
    groups = {name: [] for name in cases}
    for line in (folder/"engine.log").read_text(encoding="utf-8-sig", errors="replace").splitlines():
        if "[CameraAudit] " in line:
            name, payload = line.split("[CameraAudit] ")[1].split(" ", 1)
            groups[name].append(json.loads(payload))
    records, summary = [], {}
    for name, eyes in cases.items():
        rows = groups[name]
        if [r["frame"] for r in rows] != list(range(1, len(eyes)+1)):
            raise ValueError(f"Incomplete camera log for {name} in {folder}")
        if [r["radius"] for r in rows] != radii(name, len(rows)):
            raise ValueError(f"Incorrect clearance envelope in {folder}")
        for r in rows:
            if r["substeps"] <= 0 or r["step_m"]/r["substeps"] > .50001*r["pitch"]:
                raise ValueError("Insufficient sampling")
            r["location"] = ("solid" if r["inside"] else "interior" if r["up_m"] is not None
                             else "open")
            if r["down_m"] is None or r["down_m"] < r["radius"]:
                r["clear"] = False
        actual = np.array([[r[k] for k in "xyz"] for r in rows])
        if not np.array_equal(actual, np.array(eyes, dtype=np.float32)):
            raise ValueError(f"Pose mismatch for {name}")
        for r in rows:
            records.append(dict(scene=scene, path=name, **r))
        info = dict(frames=len(rows), pitch=rows[0]["pitch"], radii=sorted(set(r["radius"] for r in rows)),
                    inside=ranges(r["frame"] for r in rows if r["inside"]),
                    crossings=ranges(r["frame"] for r in rows if r["crossing_m"] is not None),
                    unsafe=ranges(r["frame"] for r in rows if not r["clear"]),
                    max_step_m=max(r["step_m"] for r in rows),
                    max_2step_m=float(np.linalg.norm(actual[2:]-actual[:-2], axis=1).max()),
                    peak_density=max(r["peak_density"] for r in rows),
                    max_corner=max(r["max_corner"] for r in rows),
                    min_down_m=min((r["down_m"] for r in rows if r["down_m"] is not None), default=None),
                    min_up_m=min((r["up_m"] for r in rows if r["up_m"] is not None), default=None),
                    bounded=sum(r["clear"] and r["up_m"] is not None and r["down_m"] is not None for r in rows))
        summary[name] = info
        print(scene, name, json.dumps(info), flush=True)
    return records, summary, receipt["exe"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()



def require_validated(root, scene, pose, actions, end, *, runtime=None):
    """Refuse any camera position or segment outside the published normal routes.

    Call before launch. The key is the exact engine float32 XYZ, including
    sub-frame geometry in the form of its two swept endpoints. A hold or
    reversal cannot enlarge a verified swept volume.
    """
    if scene not in ("Mountain","MountainCaves") or os.getenv("ISOLITH_CINE_RESIZE_TEST"):
        raise ValueError("Invalid benchmark scene or camera driver")
    folder = Path(root)/"validation"
    manifest = json.loads((folder/"validated.json").read_text())
    for name in ("trajectory.html", "cameras.csv", "audit.json"):
        if sha(folder/name) != manifest[name]:
            raise ValueError(f"Stale camera validation file {name}")
    receipt = json.loads((folder/"audit.json").read_text())[scene]
    if runtime is None:
        runtime = RUNTIME
    if (sha(Path(runtime)/"assets.tsv") != receipt["map_sha256"]
            or any(p.is_file() for p in (Path(runtime)/"assets/scenes").rglob("*"))):
        raise ValueError(f"Camera validation scene binding changed for {scene}")
    if len(pose) != 5 or not np.isfinite(pose).all() or end < 1:
        raise ValueError("Invalid initial pose or replay length")
    def key(eye):
        point = np.asarray(eye, dtype="<f4")
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("Invalid camera coordinates")
        return point.tobytes()
    valid, edges, last = set(), set(), {}
    with (folder/"cameras.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            label = r["path"]
            if r["scene"] != scene or label not in ("corrected_sweep", "corrected_traverse"):
                continue
            frame = int(r["frame"])
            radius = RAPID if label == "corrected_traverse" or frame > 312 else RADIUS
            if (r["clear"] != "True" or r["inside"] != "False" or r["crossing_m"]
                    or int(r["max_corner"]) > 127 or float(r["radius"]) != radius
                    or not float(r["down_m"]) >= radius):
                raise ValueError(f"Invalid clearance in {scene} {label} frame {frame}")
            point = key([r[k] for k in "xyz"])
            if label in last:
                edges.add((last[label], point))
                edges.add((point, last[label]))
            last[label] = point
            valid.add(point)
    prev = key(pose[:3])
    if prev not in valid:
        raise ValueError(f"Unverified initial position in {scene}")
    prior = -1
    edited = False
    for cmd in actions or []:
        tick = cmd["atFrame"]
        if not isinstance(tick, int) or tick < 12 or tick <= prior or tick >= end:
            raise ValueError(f"Invalid terrain command timing at {tick}")
        prior = tick
        op = cmd["op"]
        if op == "teleport":
            point = key(cmd["eye"])
            if edited or (point != prev and (prev, point) not in edges):
                raise ValueError(f"Unvalidated camera segment ending at frame {tick+1} in {scene}")
            prev = point
        elif op == "voxel":
            if any(d["tool"] != "subtract" or d.get("invert") or not 0 < d.get("strength", 1) <= 1
                   for d in cmd["dabs"]):
                raise ValueError("Unvalidated additive geometry")
            edited = True
        elif op not in ("capture", "geology"):
            raise ValueError(f"Unvalidated script operation {op}")
    return manifest["cameras.csv"]


def main():
    from w9_run import run
    from w121_replay import configure
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--runtime", type=Path, default=RUNTIME)
    cli.add_argument("--scene", nargs="+", default=["Mountain", "MountainCaves"])
    args = cli.parse_args()
    runtime = args.runtime.resolve()
    configure(HERE.parents[1]/"uhd630", 512, 1, 4096)
    os.environ["ISOLITH_VSYNC"] = "0"
    os.environ.pop("ISOLITH_TURN_TEST", None)
    if list((runtime/"assets/scenes").glob("*.scene")):
        raise ValueError("Local scene override in audit runtime")
    out = args.root.resolve()/"validation"
    records, report = [], {}
    for scene in args.scene:
        if scene not in ("Mountain", "MountainCaves"):
            raise ValueError(scene)
        cases = dict(paths(scene))
        script = [dict(op="cameraAudit", label=name, atFrame=16, radii=radii(name, len(eyes)), eyes=eyes)
                  for name, eyes in cases.items()]
        folder = out/scene
        if not (folder/"run.json").is_file():
            if not run(runtime, folder, "assets/scenes/"+scene+".scene", 40, pose, script=script):
                raise RuntimeError(folder)
        if json.loads((folder/"actions.json").read_text()) != script:
            raise ValueError(f"Stale audit in {folder}")
        rows, summary, exe = inspect(folder, cases, scene)
        if exe != hashlib.sha256((runtime/"EditorDx12.exe").read_bytes()).hexdigest():
            raise ValueError(f"Stale executable in {folder}")
        report[scene] = dict(exe=exe, paths=summary, actions_sha256=sha(folder/"actions.json"),
                             log_sha256=sha(folder/"engine.log"), map_sha256=sha(runtime/"assets.tsv"))
        records.extend(rows)
    with (out/"cameras.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    (out/"audit.json").write_text(json.dumps(report, indent=2))
    if any(not r["clear"] for r in records if r["path"].startswith("corrected_")):
        raise RuntimeError("Unsafe corrected path. Inspect cameras.csv before any timing.")
    if "MountainCaves" in report and not any(report["MountainCaves"]["paths"][k]["bounded"]
                                              for k in ("below", "chamber")):
        raise RuntimeError("Missing cave interior control.")


if __name__ == "__main__":
    main()
