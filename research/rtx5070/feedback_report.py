"""Generate feedback.html from matched windows, six distance bands and paired frames."""
import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHADERS = ("P7a", "P14b")
PATHS = {"original1": "Original", "gpu1": "GPU 1×", "gpu2": "GPU 2×", "gpu4": "GPU 4×", "gpu8": "GPU 8×"}
PHASES = {"cold": "Cold start", "flight": "Rapid flight", "extended": "Extended flight",
          "stop": "Stop", "turn": "Rotation", "teleport": "Teleport", "edit": "Excavation"}
VIEWS = {13: "Cold start", 45: "Rapid flight", 63: "Stop", 76: "Rotation",
         87: "Teleport", 125: "Return", 224: "Excavation"}
BANDS = ["0–2 m", "2–5 m", "5–15 m", "15–50 m", "50–200 m", "200+ m"]


def load(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        table = csv.DictReader(stream)
        missing = {*columns.split(), "id", "phase", "scene", "path", "reduction"} - set(table.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} missing {sorted(missing)}")
        rows, seen = [], set()
        for source in table:
            item = {key: source[key] for key in ("id", "phase", "scene")}
            item["key"] = source["path"] + source["reduction"]
            for key in columns.split():
                value = source[key].strip()
                item[key] = float(value) if value else None
            if (item["scene"] != "Mountain" or item["id"] not in SHADERS or item["key"] not in PATHS
                    or item["phase"] not in PHASES or item.get("band", 0) not in range(len(BANDS))):
                raise ValueError(f"Unknown observation in {path.name} {item}")
            for key in ("exact", "fallback", "uncovered", "near_exact", "fine_only", "within_two"):
                fraction = item.get(key)
                if fraction is not None and not 0 <= fraction <= 1:
                    raise ValueError(f"Invalid fraction {key} in {path.name}")
            identity = (item["id"], item["phase"], item["key"], item.get("band"))
            if identity in seen:
                raise ValueError(f"Duplicate observation in {path.name} {identity}")
            seen.add(identity)
            rows.append(item)
    return rows


def collect(folder):
    root = folder / "feedback"
    stats = load(root / "windows.csv", "frames samples feedback_ms compact_ms plan_ms plan_cpu_ms "
                 "publication_ms bake_ms detail_ms readback_bytes raw_bytes requests hits generated "
                 "retained evictions exact fallback uncovered deficit near_exact global_frame global_ms "
                 "near_frame near_ms gpu_p50 gpu_p95 gpu_p99 cpu_p50 cpu_p95 cpu_p99 wait_ms")
    distance = load(root / "distance.csv", "band visible exact fallback uncovered deficit within_two fine_only")
    groups = {(r["id"], r["key"], r["phase"]) for r in stats}
    if not groups or not distance:
        raise ValueError("Empty feedback comparison")
    observed = {r["phase"] for r in stats}
    if not {"cold", "flight", "extended"}.issubset(observed):
        raise ValueError("Missing timed route")
    if groups != {(s, k, phase) for s in SHADERS for k in PATHS for phase in observed}:
        raise ValueError("Incomplete paired windows")
    if any((r["id"], r["key"], r["phase"]) not in groups for r in distance):
        raise ValueError("Unmatched distance rows")
    images = []
    for frame, title in VIEWS.items():
        for shader in SHADERS:
            for key in PATHS:
                image = dict(frame=frame, title=title, id=shader, key=key)
                for mode in ("view", "heat"):
                    path = root / f"{shader}-{key}-{frame}-{mode}.png"
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    image[mode] = path.relative_to(folder).as_posix()
                images.append(image)
    return dict(stats=stats, distance=distance, images=images, bands=BANDS, phases=PHASES,
                shaders=SHADERS, paths=PATHS)


def render(data):
    template = (HERE / "feedback.template.html").read_text(encoding="utf-8")
    # Keep both studies visually consistent, including when opened without a server.
    css = (HERE / "scheduler.template.html").read_text(encoding="utf-8").split("<style>")[1].split("</style>")[0]
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return template.replace("__STYLE__", css).replace("__DATA__", payload.replace("<", r"\u003c"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=HERE)
    folder = cli.parse_args().folder
    evidence = collect(folder)
    (folder / "feedback.html").write_text(render(evidence), encoding="utf-8")
    print(len(evidence["stats"]), "windows,", len(evidence["distance"]), "distance rows,",
          2*len(evidence["images"]), "images")
