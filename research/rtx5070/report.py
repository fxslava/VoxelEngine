"""Generate the offline comparison, using the immutable Intel registry and local RTX results."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
EVO = HERE.parent / "uhd630/evo"
SIZES = (128, 512, 2048, 8192)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def cost(q):
    # Same descriptive quality measure as tools/evolution/report.py
    return (q["delta_e76_mean"] + q["normal_deg_mean"] + 100 * q["height_relative_mean"]
            + 100 * q["ao_mean"] + 100 * q["spectrum_relative_l1"] + 100 * q["pal_tv"]
            + 100 * q["seam_height_mean"]) / 7


def rtx_timings(path, ids, n):
    samples = {}
    seen = set()
    for row in rows(path):
        i, name, pos = int(row["round"]), row["id"], int(row["position"])
        bucket = samples.setdefault(i, {})
        if (name in bucket or (i, pos) in seen or not 0 <= pos < len(ids)
                or int(row["pages"]) != n or int(row["unstable_bytes"])
                or (name == "Ref" and int(row["different_bytes"]))):
            raise ValueError(f"Bad measurement in {path} {row}")
        bucket[name] = row
        seen.add((i, pos))
    rounds = len(samples) - 2
    if (rounds < 2 or rounds % 2 or set(samples) != set(range(-2, rounds))
            or any(set(group) != ids for group in samples.values())):
        raise ValueError(f"Incomplete candidate matrix in {path}")
    timed = [samples[i] for i in range(rounds)]
    stats = {}
    for name in ids:
        m = {field: median(float(group[name][field]) for group in timed)
             for field in ("total_us", "bake_us", "detail_us", "barrier_us")}
        paired = [float(group["Ref"]["total_us"]) / float(group[name]["total_us"]) for group in timed]
        m.update(pps=n * 1e6 / m["total_us"], raw=path.name, speed=median(paired),
                 paired=paired, bytes=max(int(group[name]["different_bytes"]) for group in samples.values()))
        stats[name] = m
    return stats


def ranked(entries):
    # Use paired ratios so each archived Intel variant has its own contemporaneous baseline.
    for gpu in ("intel", "rtx"):
        for n in SIZES:
            def at(e):
                return e[gpu]["metrics"][str(n)]

            by_speed = sorted(entries, key=lambda e: -at(e)["speed"])
            for index, e in enumerate(by_speed):
                at(e)["rank"] = index + 1
            by_cost = sorted(by_speed, key=lambda e: e[gpu]["cost"])
            fastest = 0
            for e in by_cost:
                m = at(e)
                m["front"] = not e[gpu]["failed"] and m["speed"] > fastest
                if m["front"]:
                    fastest = m["speed"]


def bundle(folder):
    archive = read(EVO / "registry.json")
    ids = {e["id"] for e in archive}
    quality = read(folder / "rtxqa-quality.json")
    if len(ids) != 49 or set(quality) != ids:
        raise ValueError("Expected the frozen reference and 48 variants in both quality sets")
    results = {str(n): rtx_timings(folder / f"rtx-{n}.csv", ids, n) for n in SIZES}
    extra = {key: read(folder / f"extra{key}-quality.json")
             for key in ("p2048", "p8192", "hold", "blind", "reserve")
             if (folder / f"extra{key}-quality.json").exists()}
    entries = []
    for item in archive:
        name = item["id"]
        e = {k: item[k] for k in ("id", "generation", "description", "commit", "reason", "tier", "parents")}
        e["intel"] = {k: item[k] for k in ("cost", "quality", "qualitySet", "metrics", "failed")}
        q = quality[name]
        e["extra"] = {key: test[name] for key, test in extra.items() if name in test}
        failed = item["failed"] or any(sample[k] for sample in [q, *e["extra"].values()]
                                      for k in ("nonfinite", "corrupt", "differentiation_lost"))
        e["rtx"] = dict(quality=q, qualitySet="train", cost=cost(q), failed=failed,
                        metrics={n: group[name] for n, group in results.items()})
        entries.append(e)
    ranked(entries)
    editor = rows(folder / "editor.csv") if (folder / "editor.csv").exists() else []
    for run in editor:
        if not all(token in run["present"] for token in ("syncInterval=0", "vsync=false", "frameLimiter=none")):
            raise ValueError(f'Check frame pacing in {run["id"]} {run["scene"]}')
    images = read(folder / "visuals.json") if (folder / "visuals.json").exists() else []
    for img in images:
        if not (folder / img["path"]).is_file():
            raise FileNotFoundError(img["path"])
    sweep = rows(folder / "sweep.csv") if (folder / "sweep.csv").exists() else []
    if sweep:
        expected = {(shader, str(2048 << i)) for shader in ("P7a", "P14b") for i in range(6)}
        cases = {}
        for run in sweep:
            group = cases.setdefault((run["scene"], run["repeat"]), set())
            key = run["id"], run["budget"]
            if key in group or bool(run["exact_ms"]) != bool(run["exact_frame"]):
                raise ValueError(f"Check duplicate or missing observation in {run}")
            group.add(key)
        if any(group != expected for group in cases.values()):
            raise ValueError("Incomplete streaming sweep")
    return dict(entries=entries, editor=editor, images=images, sweep=sweep,
                profile=(folder / "hardware/README.md").exists(), sizes=SIZES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=HERE)
    folder = parser.parse_args().folder
    template = (HERE / "report.template.html").read_text(encoding="utf-8")
    data = bundle(folder)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    (folder / "report.html").write_text(template.replace("__DATA__", payload), encoding="utf-8")
    print(f'{len(data["entries"])} shaders, {len(data["editor"])} editor runs, {len(data["images"])} images, {len(data["sweep"])} streaming runs')
    for gpu in ("intel", "rtx"):
        for n in SIZES:
            front = [e for e in data["entries"] if e[gpu]["metrics"][str(n)]["front"]]
            print(gpu, n, *(e["id"] for e in sorted(front, key=lambda x: x[gpu]["cost"])))


if __name__ == "__main__":
    main()
