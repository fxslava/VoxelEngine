"""Build the offline scheduler report from matched policy traces and frame captures."""
import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHADERS = ("P7a", "P14b")
POLICIES = ("control", "proximity", "hybrid")
PHASES = {"cold": "Cold start", "near": "Close motion", "flight": "Rapid flight",
          "extended": "Extended flight", "stop": "Stop", "turn": "Rotation", "edit": "Excavation"}
VIEWS = {13: "Cold start", 45: "Rapid flight", 63: "Stop", 76: "Rotation", 125: "Return", 224: "Excavation"}
BANDS = ["0–2 m", "2–5 m", "5–15 m", "15–50 m", "50–200 m", "200+ m"]
KEY = ("scene", "id", "policy", "budget", "phase")


def load(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        table = csv.DictReader(stream)
        missing = {*KEY, *fields.split()} - set(table.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} missing {sorted(missing)}")
        rows = []
        for source in table:
            item = {key: source[key] for key in KEY}
            for key in ["budget", *fields.split()]:
                item[key] = float(source[key]) if source[key].strip() else None
            if (item["id"] not in SHADERS or item["policy"] not in POLICIES
                    or item["phase"] not in PHASES or item["budget"] not in (4096, 16384)):
                raise ValueError(f"Unknown test in {path.name} {item}")
            for key in ("exact", "fallback", "uncovered", "within_two", "fine_only"):
                fraction = item.get(key)
                if fraction is not None and not 0 <= fraction <= 1:
                    raise ValueError(f"Invalid {key} in {path.name}")
            rows.append(item)
    return rows


def collect(folder):
    root = folder / "hierarchy"
    stats = load(root / "stats.csv", "frames global_frame global_ms near_frame near_ms gpu_p50 gpu_p95 "
                 "gpu_p99 cpu_p50 cpu_p95 cpu_p99 plan_ms chain_ms index_ms bake_ms exact fallback "
                 "uncovered missing_pixels deficit published util chains repeated evicted pps")
    distance = load(root / "distance.csv", "band visible exact fallback uncovered deficit within_two fine_only")
    groups, keys = {}, set()
    for row in stats:
        key = tuple(row[k] for k in KEY)
        if key in keys:
            raise ValueError(f"Duplicate statistics {key}")
        keys.add(key)
        groups.setdefault((row["scene"], row["budget"], row["phase"]), set()).add((row["id"], row["policy"]))
    expected = {(shader, policy) for shader in SHADERS for policy in POLICIES}
    required = {("Mountain", budget, phase) for budget in (4096, 16384)
                for phase in ("cold", "near", "flight", "extended")}
    if not required.issubset(groups) or any(items != expected for items in groups.values()):
        raise ValueError("Incomplete scheduler comparison")
    seen = set()
    for row in distance:
        key = tuple(row[k] for k in KEY)
        band = row["band"]
        if band not in range(len(BANDS)) or (key, band) in seen or key not in keys:
            raise ValueError(f"Unexpected distance record {key}, band {band}")
        seen.add((key, band))
    if not distance:
        raise ValueError("No distance rows")
    captures = []
    for frame, title in VIEWS.items():
        for shader, policy in sorted(expected):
            image = dict(frame=frame, title=title, id=shader, policy=policy)
            for mode in ("view", "heat"):
                path = root / f"{shader}-{policy}-{frame}-{mode}.png"
                if not path.is_file():
                    raise FileNotFoundError(path)
                image[mode] = path.relative_to(folder).as_posix()
            captures.append(image)
    return dict(stats=stats, distance=distance, images=captures, bands=BANDS, phases=PHASES,
                shaders=SHADERS, policies=POLICIES)


def render(data):
    template = (HERE / "scheduler.template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return template.replace("__DATA__", payload.replace("<", r"\u003c"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=HERE)
    folder = cli.parse_args().folder
    evidence = collect(folder)
    (folder / "scheduler.html").write_text(render(evidence), encoding="utf-8")
    print(len(evidence["stats"]), "windows,", len(evidence["distance"]), "distance rows,",
          2*len(evidence["images"]), "images")
