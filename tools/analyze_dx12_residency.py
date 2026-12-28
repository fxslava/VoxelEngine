"""Single-scene native DX12 residency from ISOLITH_PAGE_TRACE=events.csv.

Use ISOLITH_DECISIONS=1 for completed jobs, nonempty indirect draws and
stock vertex occupancy. New meshUsage events work without full decisions. Coverage counts are CPU decisions, not pixels.
GPU rows use the submitting tick, including readbacks after the last Present.
"""
import argparse
import json
from pathlib import Path
from analyze_wave41 import table


def read_trace(path):
    resident, admitted, generated = set(), set(), set()
    rows = []
    adds = evicts = repeats = 0
    with path.open("rb") as stream:
        if next(stream).strip() != b"us,event,lod,x,y,z,slot,revision":
            raise ValueError("Unexpected ISOLITH_PAGE_TRACE header")
        for line in stream:
            _, event, fields = line.rstrip().split(b",", 2)
            if event not in (b"add", b"evict", b"coverage", b"decision", b"vertices",
                             b"vertexTick", b"meshUsage", b"gpuTick", b"completeAdd", b"completeRefresh", b"gpuDraw"):
                continue
            lod, x, y, z, slot, value = map(int, fields.split(b","))
            key = lod, x, y, z
            if event == b"add":
                if key in resident:
                    raise ValueError(f"Duplicate admission {key}")
                repeats += key in admitted
                admitted.add(key)
                resident.add(key)
                adds += 1
            elif event == b"evict":
                resident.remove(key)
                evicts += 1
            elif event == b"coverage":
                rows.append(dict(tick=len(rows)+1, resident=len(resident), additions=adds,
                                 readmissions=repeats, evictions=evicts, requested=slot, uncovered=value))
                adds = evicts = repeats = 0
            elif event == b"decision":
                if value != len(rows):
                    raise ValueError("Expected one native DX12 geometry stream")
                rows[-1]["density_slots"] = slot
            elif event == b"vertices":
                emitted, capacity = value, slot
            elif event == b"vertexTick":
                if value and "required" not in rows[value-1]:
                    rows[value-1].update(emitted=emitted, capacity=capacity)
            elif event == b"meshUsage":
                rows[value-1].update(emitted=x, required=y, capacity=slot, mesh_cut=lod, rejected=z)
            elif event == b"gpuTick":
                gpu = rows[value-1]
                gpu.update(jobs=0, regenerated=0, draws=0)
            elif event == b"gpuDraw":
                gpu["draws"] += 1
                gpu["finest_draw"] = min(gpu.get("finest_draw", lod), lod)
            else:
                gpu["jobs"] += 1
                gpu["regenerated"] += (key, value) in generated
                generated.add((key, value))
    if not rows or adds:
        raise ValueError("Missing or incomplete coverage trace")
    # A final pressure readback can retire pages after the last submission.
    if evicts:
        rows[-1]['retired_after_last_tick'] = evicts
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--ticks", nargs=2, type=int, metavar=("FIRST", "LAST"), help="inclusive")
    args = parser.parse_args()
    rows = read_trace(args.trace)
    if args.ticks:
        start, end = args.ticks
        if not 1 <= start <= end <= len(rows):
            parser.error(f"Tick range must be within 1..{len(rows)}")
        rows = rows[start-1:end]
    if args.csv:
        table(args.csv, rows)
    totals = {k: sum(row[k] for row in rows if k in row)
              for k in ("additions", "readmissions", "evictions", "jobs", "regenerated", "draws")
              if any(k in row for row in rows)}
    print(json.dumps(dict(first=rows[0], last=rows[-1], totals=totals,
                          gaps=[row["tick"] for row in rows if row["uncovered"]],
                          peak_resident=max(row["resident"] for row in rows),
                          peak_emitted=max((r["emitted"] for r in rows if "emitted" in r), default=None))))
