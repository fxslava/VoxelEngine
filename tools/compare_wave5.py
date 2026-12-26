"""Compare opt-in camera decisions from two EditorApp Present streams.

Use ISOLITH_DECISIONS=1 and ISOLITH_PAGE_TRACE=<fresh CSV path>. The audit
counts differences even when expected from physical representations. A
nonzero exit signals an invalid trace or broken local invariant. --strict
also fails on any cross-arm difference. Do not use these runs for timings.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

FIELDS = ("root", "feedback", "split", "need", "request", "allocation",
          "eviction", "resident", "heat", "refresh", "publish", "draw")
INFO = {"decision", "vertices", "vertexTick", "coverage"}


def snapshots(path, cuda):
    rows = defaultdict(dict)
    meta = {}
    errors = Counter()
    seen = set()
    mapping = {"densityAdd": "allocation", "densityEvict": "eviction"} if cuda else {
        "add": "allocation", "evict": "eviction"}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != "us,event,lod,x,y,z,slot,revision".split(","):
            raise ValueError(f"{path}: wrong CSV header")
        for _, name, lod, x, y, z, slot, revision in reader:
            name = mapping.get(name, name)
            if name in INFO:
                if name in meta:
                    errors["repeated_" + name] += 1
                meta[name] = (int(slot), int(revision))
            elif name == "slotChange":
                errors["slotChange"] += 1
            elif name in FIELDS:
                key = (int(lod), int(x), int(y), int(z))
                if key in rows[name] and name in ("refresh", "resident"):
                    errors["duplicate_" + name] += 1
                rows[name][key] = (int(slot), int(revision))
            elif name == "present":
                if "decision" not in meta:
                    if rows or meta:
                        errors["missing_snapshot"] += 1
                    yield None, {}, errors
                else:
                    capacity, tick = meta["decision"]
                    if "coverage" not in meta or "vertices" not in meta:
                        raise ValueError(f"{path}: incomplete snapshot at tick {tick}")
                    vertices, live = meta["vertices"]
                    if live > vertices:
                        errors["mesh_overflow"] += 1
                    occupied = set()
                    for key, (index, stamp) in rows["resident"].items():
                        if index in occupied or not (0 <= index < capacity):
                            errors["invalid_slot"] += 1
                        occupied.add(index)
                        if stamp > tick:
                            errors["future_heat"] += 1
                        if stamp == tick and key not in rows["draw"]:
                            errors["heat_without_draw"] += 1
                        if key in rows["draw"] and stamp != tick:
                            errors["unheated_draw"] += 1
                        rows["heat"][key] = tick - stamp if stamp else None
                    for k, (slot_id, _) in rows["refresh"].items():
                        if k not in rows["resident"] or rows["resident"][k][0] != slot_id:
                            errors["refresh_binding"] += 1
                    lods = Counter(k[0] for k in rows["draw"])
                    summary = {k: len(rows[k]) for k in FIELDS}
                    summary.update(tick=tick, capacity=capacity,
                                   density_bytes=len(occupied)*(32768 if cuda else 33**3*4),
                                   vertex_tick=meta.get("vertexTick", (0, tick))[1],
                                   vertices=live, vertex_capacity=vertices,
                                   coverage_queries=meta["coverage"][0], holes=meta["coverage"][1],
                                   heated=sum(a == 0 for a in rows["heat"].values()),
                                   never_heated=sum(a is None for a in rows["heat"].values()),
                                   reloads=len(seen.intersection(rows["allocation"])),
                                   **{f"L{i}": lods[i] for i in range(11)})
                    seen.update(rows["eviction"])
                    # Compare logical identity, age or content revision, never physical slot index.
                    for name in FIELDS:
                        if name != "heat":
                            revision_field = name in ("draw", "refresh", "publish")
                            rows[name] = {k: v[1] if revision_field else 1 for k, v in rows[name].items()}
                    yield rows, summary, errors
                rows = defaultdict(dict)
                meta, errors = {}, Counter()
    if rows or "decision" in meta:
        raise ValueError(f"{path}: unterminated decision frame")


def compare(cu, dx, output):
    output.mkdir(exist_ok=True, parents=True)
    first, records = {}, []
    totals, failures = Counter(), Counter()
    paired = 0
    for i, (a, b) in enumerate(zip_longest(snapshots(cu, True), snapshots(dx, False)), 1):
        record = {"present": i}
        for label, item in (("cu", a), ("dx", b)):
            if item is None:
                failures[label + "_short_trace"] += 1
                continue
            _, stats, errors = item
            failures.update({label + "_" + k: v for k, v in errors.items()})
            record.update({label + "_" + k: v for k, v in stats.items()})
        records.append(record)
        if not a or not b or a[0] is None or b[0] is None:
            if a and b and (a[0] is None) != (b[0] is None):
                failures["unpaired_snapshot"] += 1
            continue
        paired += 1
        for field in FIELDS:
            left, right = a[0][field], b[0][field]
            only_a, only_b = left.keys()-right.keys(), right.keys()-left.keys()
            changed = {k for k in left.keys() & right.keys() if left[k] != right[k]}
            count = len(only_a)+len(only_b)+len(changed)
            record[field + "_delta"] = count
            totals[field] += count
            if count and field not in first:
                key = min(only_a | only_b | changed)
                first[field] = dict(present=i, key=key, cu=left.get(key, "absent"),
                                    dx=right.get(key, "absent"), cu_only=len(only_a),
                                    dx_only=len(only_b), different=len(changed))
    if not paired:
        raise ValueError("No paired decision snapshots. Set ISOLITH_DECISIONS=1 in both runs.")
    report = dict(presents=len(records), paired=paired, first_difference=first,
                  per_key_frame_differences=totals, violations=failures)
    with (output/"frames.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=dict.fromkeys(k for r in records for k in r))
        writer.writeheader()
        writer.writerows(records)
    (output/"comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cuda", "dx12", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    result = compare(args.cuda, args.dx12, args.output)
    print(json.dumps(result, indent=2))
    raise SystemExit(int(bool(result["violations"] or (args.strict and result["first_difference"]))))
