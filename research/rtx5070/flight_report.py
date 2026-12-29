"""Package continuous-flight traces as a standalone offline comparison."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLICIES = ("Legacy", "ProximityFirst", "CoverageFirst", "MotionAdaptive")
PHASES = ("accel", "cruise", "brake", "stop")
FIELDS = "frame t ms gpu_ms generation_us pages exact fallback uncovered deficit speed".split()
SUMMARY = ("fps low1 low01 p50 p95 p99 max_ms over10 over16 over33 compliance valid "
           "exact fallback deficit recovery_ms frames").split()


def numbers(row, fields):
    values = {}
    for key in fields:
        if not row[key].strip() and key in ("recovery_ms", "deficit", "exact", "fallback", "valid", "uncovered"):
            values[key] = None
            continue
        value = float(row[key])
        if not math.isfinite(value) or (key in ("valid", "exact", "fallback", "uncovered", "compliance")
                                        and not 0 <= value <= 1.000001):
            raise ValueError(f"Invalid {key} {value}")
        values[key] = int(value) if value.is_integer() else value
    return values


def group(row):
    if row["id"] not in ("P7a", "P14b") or row["policy"] not in POLICIES:
        raise ValueError(f"Unknown series {row}")
    return row["id"], int(row["width"])


def collect(folder):
    root = folder / "flight"
    groups = {}
    with (root/"summary.csv").open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            shader, width = group(row)
            current = groups.setdefault((shader, width), {})
            policy = row["policy"]
            if policy in current:
                raise ValueError(f"Duplicate summary {shader} {width} {policy}")
            current[policy] = dict(policy=policy, stats=numbers(row, SUMMARY), trace=[])
    with gzip.open(root/"frames.csv.gz", "rt", encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            obs = numbers(row, FIELDS)
            if obs["ms"] <= 0 or row["phase"] not in PHASES:
                raise ValueError(f"Invalid frame {row}")
            groups[group(row)][row["policy"]]["trace"].append([*obs.values(), row["phase"]])
    if not groups:
        raise ValueError("No summary data")
    result = []
    for (shader, width), entries in sorted(groups.items(), key=lambda k: (k[0][0] != "P14b", k[0][1])):
        for entry in entries.values():
            trace = entry["trace"]
            trace.sort(key=lambda t: t[0])
            if not trace or any(b[0] <= a[0] or b[1] < a[1] for a, b in zip(trace, trace[1:])):
                raise ValueError(f"Missing or non-monotone trace for {shader} {width} {entry['policy']}")
        result.append(dict(id=shader, width=width, runs=[entries[p] for p in POLICIES if p in entries]))
    return dict(groups=result, fields=FIELDS+["phase"], policies=POLICIES, phases=PHASES)


def render(data):
    template = (HERE / "flight.template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return template.replace("__DATA__", payload.replace("<", r"\u003c"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=HERE)
    folder = cli.parse_args().folder
    evidence = collect(folder)
    (folder/"flight.html").write_text(render(evidence), encoding="utf-8")
    print(len(evidence["groups"]), "groups,", sum(len(g["runs"]) for g in evidence["groups"]), "traces")
