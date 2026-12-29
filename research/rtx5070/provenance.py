"""Audit a completed lease-local replay. Print its portable manifest as JSON."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

ARCHIVE = Path(__file__).resolve().parents[1] / "uhd630/evo"


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def listing(path):
    """Remove only hash, compiler ID and validator version from DXC listings."""
    lines = gzip.decompress(path.read_bytes()).decode().splitlines()
    verify("!llvm.ident = !{!0}" in lines and "!dx.valver = !{!2}" in lines, path)
    prefixes = ("; shader hash: ", "!0 = ", "!2 = ")
    metadata = {k: line[len(k):] for k in prefixes for line in lines if line.startswith(k)}
    verify(len(metadata) == 3, path)
    code = "\n".join(line for line in lines if not line.startswith(prefixes))
    return hashlib.sha256(code.encode()).hexdigest(), metadata["!0 = "], metadata["!2 = "]


def shaders(root, registry):
    versions = {"intel": set(), "rtx": set()}
    stages = {}
    for entry in registry:
        name = entry["id"]
        build = read(root / name / "build.json")
        verify(build["commit"] == entry["commit"], name)
        verify(build["stages"].keys() == entry["stages"].keys(), name)
        for stage, stats in build["stages"].items():
            key = f"{name}/{stage}"
            binary = digest(root / f"{key}.dxil")
            verify(binary == stats["hash"], key)
            intel = listing(ARCHIVE / f"{key}.ll.gz")
            rtx = listing(root / f"{key}.ll.gz")
            versions["intel"].add(intel[1:])
            versions["rtx"].add(rtx[1:])
            stages[key] = dict(dxil_sha256=binary, listing_sha256=rtx[0],
                               same_listing=rtx[0] == intel[0],
                               same_binary=binary == entry["stages"][stage]["hash"])
    return dict(toolchains={k: sorted(v) for k, v in versions.items()}, stages=stages)


def replay(root, label, dataset, names, rounds, hashes):
    pages, remainder = divmod((root / (dataset + ".bin")).stat().st_size, 112)
    verify(not remainder, dataset)
    for suffix in [".csv", ".device"]:
        hashes[label + suffix] = digest(root / (label + suffix))
    device = (root / f"{label}.device").read_text(encoding="utf-8-sig")
    verify("RTX 5070" in device and "warmup rounds 4" in device, label)
    with (root / f"{label}.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    n = len(names)
    verify(len(rows) == (rounds+2)*n, label)
    initial = {}
    orders = []
    for index, number in enumerate([-1, *range(rounds), -2]):
        group = rows[index*n:(index+1)*n]
        order = tuple(r["id"] for r in group)
        verify(set(order) == set(names), (label, number))
        if number >= 0:
            if number % 2:
                verify(order == orders[-1][::-1], (label, number, "pair order"))
            else:
                orders.append(order)
        for pos, row in enumerate(group):
            where = label, number, row["id"]
            verify((int(row["round"]), int(row["position"]), int(row["pages"]))
                   == (number, pos, pages), where)
            delta = int(row["different_bytes"])
            verify(not int(row["unstable_bytes"]), where)
            verify(delta == initial.setdefault(row["id"], delta), where)
            times = [float(row[k + "_us"]) for k in ("bake", "barrier", "detail", "total")]
            verify(all(math.isfinite(x) and x >= 0 for x in times)
                   and times[3] > 0 and math.isclose(sum(times[:3]), times[3],
                                                      rel_tol=2e-5, abs_tol=.001), where)
    verify(initial["Ref"] == 0, label)
    if n == 49:
        verify(len(set(orders)) > 1, (label, "missing shuffle"))
    result = dict(dataset=dataset, pages=pages, candidates=n, rounds=rounds,
                  distinct_pair_orders=len(set(orders)), stable=True,
                  byte_identical_to_ref=[k for k, v in initial.items() if not v])
    if dataset in {"train", "hold", "blind", "reserve"}:
        file = f"{label}-quality.json"
        hashes[file] = digest(root / file)
        qa = read(root / file)
        verify(set(qa) == set(names), label)
        for name, stats in qa.items():
            verify(stats["different_bytes"] == initial[name]
                   and stats["samples"] == pages*64, (label, name))
        result["flags"] = {key: [k for k, stats in qa.items() if stats[key]]
                           for key in ("nonfinite", "corrupt", "differentiation_lost")}
    if not label.startswith("rtx-"):
        for name in names:
            file = f"{label}-{name}.raw"
            verify((root / file).stat().st_size == pages*1280, file)
            hashes[file] = digest(root / file)
    return result


def audit(root):
    registry = read(ARCHIVE / "registry.json")
    full = [x["id"] for x in registry]
    selected = ["Ref", "P7a", "X6", "P14b"]
    verify(len(set(full)) == len(full) == 49 and set(selected) <= set(full), "registry")
    manifest = shaders(root, registry)
    hashes = manifest["sha256"] = {}
    results = manifest["runs"] = {}
    runs = {f"rtx-{n}": (f"p{n}", full, 20) for n in (128, 512, 2048, 8192)}
    runs["rtxqa"] = "train", full, 4
    for dataset in ("hold", "blind", "reserve"):
        runs["rtx" + dataset] = dataset, selected, 4
    runs["plate"] = "plates", selected, 4
    runs["counts"] = "p2048", ["Ref", "Counts", "Reuse", "Wave"], 2
    for stem in sorted({"fields", *(item[0] for item in runs.values())}):
        file = stem + ".bin"
        hashes[file] = digest(root / file)
        verify(hashes[file] == digest(ARCHIVE / file), file)
    for label, (dataset, names, rounds) in runs.items():
        results[label] = replay(root, label, dataset, names, rounds, hashes)
    for file in ("wave.json", "plate-render.json", "replay.exe"):
        hashes[file] = digest(root / file)
    wave = read(root / "wave.json")
    verify(hashes["counts-Wave.raw"] == wave["sha256"].lower(), "wave")
    for name in selected:
        stats = read(root / "plate-render.json")["candidates"][name]
        verify(hashes[f"plate-{name}.raw"] == stats["raw_sha256"], name)
        for suffix in (".png", "-diff.png"):
            file = f"plate-{name}{suffix}"
            hashes[file] = digest(root / file)
    return manifest


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
