"""Summarize successful native replay runs. See docs/w151-metrics.md."""
from argparse import ArgumentParser
from collections import defaultdict
from functools import cache
from pathlib import Path
import csv
import hashlib
import json
import math
import re
import statistics

GPU = "GPU Graphics (D3D12)"
SCOPES = {
    "Scene": "scene", "Grass_Render": "vegetation", "Grass surface density": "density",
    "Grass placement": "placement", "Grass visibility": "visibility", "Grass HiZ": "hiz",
    "Grass geometry": "geometry", "Grass compaction": "compaction",
    "Grass indirect raster": "grassRaster", "Distribution meshes": "meshPass",
    "Vegetation visibility": "meshVisibility", "Vegetation mesh": "meshRaster",
    "Vegetation billboard": "billboardRaster", "Grass LOD0": "raster0",
    "Grass LOD1": "raster1", "Grass LOD2": "raster2",
}
WINDOWS = {"ground": (25, 34), "flight": (36, 110), "all": (25, 110)}
EXCLUDE = {"ISOLITH_ASSET_MAP", "ISOLITH_GRASS_TRACE", "ISOLITH_GRASS_VOXEL",
           "ISOLITH_SECTION_INPUT_TRACE"}
DEFINITIONS = {
    "distribution": "[median, nearest-rank P95, nearest-rank P99, maximum] across frames. Missing measurements omitted.",
    "units": "Timings are milliseconds unless suffixed Us. Mps is millions per second. Pct is percent.",
    "gpu": "Span between earliest start and latest end of top-level D3D12 graphics timestamps. Excludes separate queue work outside that span.",
    "vegetation": "Inclusive Grass_Render GPU time. Nested passes overlap this total.",
    "visible": "Indirect grass patch records plus mesh and billboard instances. Not a pixel visibility count.",
    "blades": "Individual blades submitted by the patch draws. Counted separately from mesh instances.",
    "triangles": "Submitted vegetation primitives. The mixed Wave 15 control has no per-model indirect trace, so its total is unknown.",
    "matched": "Both sides passed trace checks and have matching workload, map and executed trajectory. Simplified Wave 15 omits vegetation.",
    "localMiB": "Largest periodic DXGI process-local sample across the run.",
    "candidateMps": "New lane slots per placement GPU second, in millions. Only frames that regenerate slots contribute.",
    "laneRejectPct": "New voxel lane slots without a surface winner before layer filtering, percent.",
    "axisRejectPct": "Crossings discarded by dominant-axis selection, percent.",
    "application": "See docs/w151-metrics.md for counter semantics and limitations.",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def dist(values):
    v = sorted(values)
    return [round(x, 6) for x in (statistics.median(v), v[math.ceil(.95*len(v))-1],
                                  v[math.ceil(.99*len(v))-1], v[-1])]


def timings(folder):
    rows = defaultdict(dict)
    spans = defaultdict(list)
    for r in read_csv(folder/"profile.csv.frames.csv"):
        f, scope = int(r["frame"]), r["scope"]
        if r["lane"] == GPU:
            if r["depth"] == "0":
                spans[f].append((float(r["start_ms"]), float(r["end_ms"])))
            key = SCOPES.get(scope)
        elif r["lane"] == "CPU" and scope == "Frame":
            key = "cpu"
        else:
            continue
        if key:
            rows[f][key] = rows[f].get(key, 0.) + float(r["duration_ms"])
    for f, times in spans.items():
        rows[f]["gpu"] = max(b for _, b in times)-min(a for a, _ in times)
    return rows


def counters(row, data, env):
    def get(key):
        return int(row[key])

    blades = [int(env.get(f"ISOLITH_GRASS_BLADES{i}", n)) for i, n in enumerate((24, 8, 3))]
    draws = [get(f"draw{i}") for i in range(3)]
    if draws != [get(f"s{i}") for i in (13, 14, 15)]:
        raise ValueError(f"Grass draw counter mismatch at frame {row['frame']}")
    for key in ("billboards", "meshLayers", "densityPages", "colorPages", "admissionChunks",
                "surfacePages", "composed", "tested", "retired", "cubeEvictions", "empty", "pressure",
                "anchorCount", "deferred"):
        if key in row:
            data[key] = get(key)
    for prefix in ("draw", "mesh", "resident", "evicted", "denied", "capacity"):
        for i in range(3):
            key = f"{prefix}{i}"
            data[key] = get(key)
    for key in ("discoverUs", "fieldUpdateUs"):
        if key in row:
            data[key] = float(row[key])
    data.update(
        chunks=get("s0"), generatedCubes=get("s1"), generated=get("s2"),
        retained=get("s3"), candidates=get("s2")+get("s3"), live=get("s8"),
        outOfRange=get("s9"), frustum=get("s10"), occluded=get("s11"), thinned=get("s12"),
        generatedGeometry=sum(get(f"s{i}") for i in (16, 17, 18)),
        resident=sum(get(f"resident{i}") for i in range(3)),
        patches=sum(draws), instances=sum(get(f"mesh{i}") for i in range(3))+get("billboards"),
        blades=sum(c*d for c, d in zip(blades, draws)),
        grassTriangles=sum(c*d*t for c, d, t in zip(blades, draws, (5, 3, 1))),
        meshMiB=get("meshBytes")/2**20,
    )
    data["visible"] = data["patches"]+data["instances"]
    if "meshTriangles" in row or not data["instances"]:
        data["meshTriangles"] = get("meshTriangles") if "meshTriangles" in row else 0
        data["triangles"] = data["meshTriangles"]+data["grassTriangles"]
    if data["live"]:
        data["grassVisiblePct"] = 100*data["patches"]/data["live"]
        data["grassCullPct"] = 100*sum(get(f"s{i}") for i in range(9, 13))/data["live"]
    if data["generated"] and data.get("placement", 0) > 0:
        data["candidateMps"] = data["generated"]/data["placement"]/1000
        data["placementUsPerCube"] = data["placement"]*1000/data["generatedCubes"]
    if "surfacePages" in row and env.get("ISOLITH_GRASS_VOXEL") == "1":
        data.update(crossings=get("s4"), accepted=get("s5"), roots=get("s6"))
        if get("s4"):
            data["axisRejectPct"] = 100*(1-get("s5")/get("s4"))
        if env.get("ISOLITH_GRASS_WAVE_PROBE", "0") == "0":
            data["freshRoots"] = get("s31")
            if data["generated"]:
                data["laneRejectPct"] = 100*(1-get("s31")/data["generated"])
            if get("s5"):
                data["competitionPct"] = 100*(1-get("s31")/get("s5"))
        if data["composed"] and data.get("density", 0) > 0:
            data["densityUsPerPage"] = 1000*data["density"]/data["composed"]
            data["samplesMps"] = data["composed"]*33**3/data["density"]/1000


def segment(rows):
    values = defaultdict(list)
    for row in rows:
        for key, value in row.items():
            values[key].append(value)
    out = {"n": len(rows)}
    for key, seq in values.items():
        # Avoid partial totals if a control mesh happened to draw nothing in some frames.
        if key in {"triangles", "meshTriangles"} and len(seq) != len(rows):
            continue
        out[key] = dist(seq)
    out["samples"] = {k: len(v) for k, v in values.items() if k in out and len(v) < len(rows)}
    if values["cpu"]:
        out["fps"] = round(1000/statistics.mean(values["cpu"]), 3)
    return out


def read_metrics(folder, receipt):
    env = receipt["settings"]
    rows = timings(folder)
    grass = set()
    if (folder/"grass.csv").exists():
        for row in read_csv(folder/"grass.csv"):
            f = int(row["frame"])
            if f in grass:
                raise ValueError(f"Repeated grass frame {f}")
            grass.add(f)
            counters(row, rows[f], env)
    return rows, grass


def paint(folder, receipt):
    rows, _ = read_metrics(folder, receipt)
    result = {"commit": receipt["commit"], "latency": json.loads((folder/"latency.json").read_text())}
    for target in ("density", "color"):
        chosen = [r for r in rows.values() if r.get(target+"Pages", 0)]
        result[target] = segment(chosen)
        result[target]["totalGenerated"] = sum(r["generated"] for r in chosen)
        result[target]["totalGeometry"] = sum(r["generatedGeometry"] for r in chosen)
    return result


@cache
def workload_map(slot, side, expected):
    """Canonicalize only generated inputs with verified, byte-identical contents."""
    out = slot/("workers/control" if side == "control" else "integration")/"out"
    path = out/"dev/src/editor/assets.tsv"
    migration = out/"w11/migration"
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        return None
    bindings = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line:
            continue
        name, source = line.split("\t", 1)
        item = Path(source)
        if item.is_relative_to(migration):
            if ".." in item.parts or item != migration/name or not item.is_file():
                return None
            with item.open("rb") as f:
                source = "sha256="+hashlib.file_digest(f, "sha256").hexdigest()
        bindings[name] = source
    return hashlib.sha256(json.dumps(bindings, sort_keys=True).encode()).hexdigest()


def evaluate(folder, receipt, side):
    cmd, env = receipt["command"], receipt["settings"]
    issues = []
    scene = Path(cmd[cmd.index("--scene")+1]).stem
    idx = cmd.index("--headless-size")
    width, height = map(int, cmd[idx+1:idx+3])
    mode = "mixed" if env.get("ISOLITH_MEADOW") == "1" else "grass"
    lighting = {"0": "Full", "1": "Simplified"}[env["ISOLITH_GEO_EVAL"]]
    meta = dict(scene=scene, width=width, height=height, mode=mode, lighting=lighting)
    log = (folder/"engine.log").read_text(encoding="utf-8-sig", errors="replace")
    actions = json.loads((folder/"actions.json").read_text())
    expected = [(a["atFrame"], *a["eye"]) for a in actions if a["op"] == "teleport"]
    moves = re.findall(r"teleport ok=true frame (\d+) eye (\S+) (\S+) (\S+)", log)
    if not expected or len(expected) != len(moves) or any(
        abs(float(x)-float(y)) > .0001
        for a, b in zip(expected, moves) for x, y in zip(a, b)
    ):
        issues.append("Missing or mismatched camera moves")
    if env.get("ISOLITH_FIXED_REPLAY") != "1":
        issues.append("Fixed replay disabled")
    if env.get("ISOLITH_VSYNC") != "0" or "vsync=false syncInterval=0" not in log or "frameLimiter=none" not in log:
        issues.append("Uncapped presentation unverified")
    if f"scene target pinned to {width}x{height}" not in log:
        issues.append("Unverified render size")
    if "Frame limit reached" not in log or "dropped events 0" not in (folder/"profile.csv").read_text():
        issues.append("Profiler lost events or replay incomplete")
    if (side == "voxel" and not folder.name.startswith("legacy")) != (env.get("ISOLITH_GRASS_VOXEL") == "1"):
        issues.append("Unexpected placement mode")
    rows, grass = read_metrics(folder, receipt)
    required = set(range(25, 111))
    if any(not {"cpu", "gpu", "scene"} <= rows[f].keys() for f in required):
        issues.append("Missing CPU or graphics frame")
    if side == "control" and lighting == "Simplified":
        if grass or any("vegetation" in r for r in rows.values()):
            issues.append("Unexpected control grass pass")
    elif not required <= grass or any("vegetation" not in rows[f] for f in required):
        issues.append("Missing vegetation pass or counters")
    if grass and any(rows[f]["meshLayers"] != (10 if mode == "mixed" else 0) for f in required & grass):
        issues.append("Unexpected mesh layer count")
    local = [int(x) for x in re.findall(r"DXGI local (\d+) MiB", log)]
    allocation = re.search(r"\[Grass\] chunks=(\d+) patches=(\d+).*?geometryBytes=(\d+)", log)
    camera = cmd[cmd.index("--headless-camera"):cmd.index("--profile-dump")]
    encoded = json.dumps([camera, actions, moves], sort_keys=True).encode()
    route = hashlib.sha256(encoded).hexdigest()
    settings = {k: v for k, v in env.items() if k not in EXCLUDE}
    run = dict(commit=receipt["commit"], exe=receipt["exe"], map=receipt["map"], route=route,
               grassActive=bool(grass), localMiB=max(local, default=None), geometryMiB=None,
               issues=issues, settings=settings)
    run["workloadMap"] = workload_map(folder.parents[2].resolve(), side, receipt["map"])
    if allocation:
        run.update(capacity=int(allocation[2]), geometryMiB=round(int(allocation[3])/2**20, 4))
    if grass:
        run["meshMiB"] = round(max(rows[f]["meshMiB"] for f in grass), 4)
        if env.get("ISOLITH_GRASS_VOXEL") == "1":
            run["densityMiB"] = round(int(env.get("ISOLITH_GRASS_SURFACE_PAGES", 256))*33**3*4/2**20, 4)
    if allocation and grass:
        for f in grass:
            if rows[f]["chunks"]:
                # Only root allocation and fixed blade geometry. No mesh or terrain allocations.
                rows[f]["poolBytesPerChunk"] = (int(allocation[3])+run["capacity"]*48)/rows[f]["chunks"]
    for name, (lo, hi) in WINDOWS.items():
        run[name] = segment([rows[f] for f in range(lo, hi+1)])
    run["fps"] = run["all"].get("fps")
    run["active"] = segment([r for r in rows.values() if r.get("generated") and "gpu" in r])
    run["series"] = [
        {"frame": f, **{k: round(v, 6) for k, v in rows[f].items() if k in {
            "gpu", "cpu", "scene", "vegetation", "density", "placement", "visible",
            "patches", "instances", "blades", "triangles", "generated", "surfacePages",
            "mesh0", "mesh1", "mesh2", "billboards", "draw0", "draw1", "draw2"}}}
        for f in sorted(required)]
    return meta, run


def summarize(root):
    cases, edits, skipped = {}, {}, []
    for side in ("control", "voxel"):
        for path in sorted((root/side).glob("*/run.json")):
            folder = path.parent
            name = folder.name
            if any(term in name for term in ("visual", "lod", "import", "inspect", "stability")):
                continue
            receipt = json.loads(path.read_text(encoding="utf-8-sig"))
            if receipt.get("exit") != 0:
                continue
            if "--capture-dir" in receipt["command"]:
                continue
            if "paint" in name:
                edits.setdefault(name, {})[side] = paint(folder, receipt)
                continue
            if not (folder/"actions.json").exists() or "--headless-size" not in receipt["command"]:
                skipped.append(f"{side}/{name} has no headless camera script")
                continue
            if any(a["op"] == "capture" for a in json.loads((folder/"actions.json").read_text())):
                continue
            meta, run = evaluate(folder, receipt, side)
            case = cases.setdefault(name, dict(**meta, matched=False, issues=[]))
            case[side] = run
            if any(case[k] != v for k, v in meta.items()):
                case["issues"].append("Scene, render mode, lighting or dimensions differ")
            case["issues"].extend(f"{side}: {note}" for note in run["issues"])
    for case in cases.values():
        if "control" in case and "voxel" in case:
            control, voxel = case["control"], case["voxel"]
            if control["map"] != voxel["map"] and (
                not control["workloadMap"] or control["workloadMap"] != voxel["workloadMap"]
            ):
                case["issues"].append("Asset map contents differ or private maps could not be verified")
            for field in ("route", "settings"):
                if case["control"][field] != case["voxel"][field]:
                    case["issues"].append(f"Different {field}")
            case["matched"] = not case["issues"]
    return dict(cases=cases, edits=edits, definitions=DEFINITIONS, windows=WINDOWS, skipped=skipped)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--out", type=Path, help="Override reports/metrics.json")
    args = parser.parse_args()
    output = args.out or args.reports/"metrics.json"
    result = summarize(args.reports)
    output.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    print(f"{output}: {len(result['cases'])} camera cases, {len(result['edits'])} editing cases")
    for name, case in result["cases"].items():
        if case["issues"]:
            print(name, *case["issues"], sep=" | ")
    for note in result["skipped"]:
        print(note)
