"""Build the offline budget and policy comparison from the adaptive reducer."""
import argparse
import csv
import json
from pathlib import Path

from feedback_report import BANDS, SHADERS, VIEWS

HERE = Path(__file__).resolve().parent
PHASES = {"cold": "Cold start", "near": "Near pass", "flight": "Flight", "return_flight": "Return flight",
          "approach": "Approach", "stop": "Stop", "turn": "Rotation", "edit": "Excavation"}
POLICIES = ("Legacy", "ProximityFirst", "CoverageFirst", "MotionAdaptive")
SETTINGS = [(p, 600) for p in POLICIES] + [("MotionAdaptive", b) for b in (300, 1000, 2000)]
PATHS = {f"{p}-{b}": f"{p} · {b}" for p, b in SETTINGS}
STATS = ("frames feedback_ms compact_ms plan_ms plan_cpu_ms publication_ms bake_ms detail_ms wait_ms "
         "generated evictions exact fallback uncovered deficit near_exact gpu_p50 gpu_p95 gpu_p99 "
         "cpu_p50 cpu_p95 cpu_p99 bias target_deficit at_target requested_lod target_lod resolved_lod "
         "generation_us generation_p95 generation_p99 overruns max_us active_frames global_frame global_ms "
         "near_frame near_ms")
DISTANCE = ("band visible exact fallback uncovered deficit within_two fine_only requested_lod target_lod "
            "covered_requested_lod covered_target_lod resolved_lod target_deficit at_target relaxation")
LIMITS = "percent first_frame first_ms sustained_frame sustained_ms frames_to_sustained"
CHANGES = ("frame previous both_visible entered exited state_change coverage_change "
           "mean_abs_resolved_delta mean_abs_deficit_delta")


def read(path, numbers, labels=("phase",)):
    fields = numbers.split()
    required = {"id", "policy", "budget", *labels, *fields}
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        if missing := required - set(reader.fieldnames or []):
            raise ValueError(f"{path.name} missing {sorted(missing)}")
        rows, seen = [], set()
        for source in reader:
            key = source["policy"]+"-"+source["budget"]
            row = dict(id=source["id"], key=key, budget=int(source["budget"]), policy=source["policy"])
            row.update({s: source[s] for s in labels})
            row.update({s: float(source[s]) if source[s].strip() else None for s in fields})
            if (row["id"] not in SHADERS or key not in PATHS or row.get("phase", "cold") not in PHASES
                    or row.get("region", "global") not in ("global", "near")
                    or row.get("band", 0) not in range(len(BANDS))):
                raise ValueError(f"Unknown configuration in {path.name} {row}")
            identity = tuple(row.get(s) for s in ("id", "key", "phase", "region", "percent", "band", "frame"))
            if identity in seen:
                raise ValueError(f"Duplicate row in {path.name} {identity}")
            seen.add(identity)
            rows.append(row)
    return rows


def collect(folder):
    root = folder / "adaptive"
    stats = read(root / "windows.csv", STATS)
    distance = read(root / "distance.csv", DISTANCE)
    thresholds = read(root / "thresholds.csv", LIMITS, ("phase", "region"))
    changes = read(root / "transitions.csv", CHANGES, ())
    observations = {(r["id"], r["key"], r["phase"]) for r in stats}
    expected = {(s, k, phase) for s in SHADERS for k in PATHS for phase in PHASES
                if phase not in ("turn", "edit") or k in ("Legacy-600", "MotionAdaptive-600")}
    if not expected <= observations:
        raise ValueError(f"Missing windows {sorted(expected - observations)}")
    if len(distance) != 6*len(stats) or any((r["id"], r["key"], r["phase"]) not in observations for r in distance):
        raise ValueError("Incomplete distance matrix")
    images = []
    for shader in SHADERS:
        for key in PATHS:
            for frame, title in VIEWS.items():
                stem = f"{shader}-{key}-{frame}"
                view, heat = [root/f"{stem}-{mode}.png" for mode in ("view", "heat")]
                if key not in ("Legacy-600", "MotionAdaptive-600") and not (view.exists() or heat.exists()):
                    continue
                if not view.is_file() or not heat.is_file():
                    raise ValueError(f"Missing visual evidence for {stem}")
                images.append(dict(id=shader, key=key, frame=frame, title=title,
                                   view=view.relative_to(folder).as_posix(), heat=heat.relative_to(folder).as_posix()))
    return dict(stats=stats, distance=distance, thresholds=thresholds, changes=changes, images=images,
                bands=BANDS, phases=PHASES, shaders=SHADERS, paths=PATHS)


def render(data):
    template = (HERE / "adaptive.template.html").read_text(encoding="utf-8")
    css = (HERE / "scheduler.template.html").read_text(encoding="utf-8").split("<style>")[1].split("</style>")[0]
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return template.replace("__STYLE__", css).replace("__DATA__", payload.replace("<", r"\u003c"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=HERE)
    folder = cli.parse_args().folder
    evidence = collect(folder)
    (folder / "adaptive.html").write_text(render(evidence), encoding="utf-8")
    print(len(evidence["stats"]), "windows,", len(evidence["distance"]), "distance rows,",
          2*len(evidence["images"]), "images")
