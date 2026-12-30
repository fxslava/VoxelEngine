"""Verify editor-local Wave 15 density, erase and color replay. Usage: py -3.12 -B tools/w15_paint.py input.csv

Run the interactive editor under the benchmark lock, using a fresh profile,
a ground-level Mountain camera and an enabled distribution with an empty
density mask and color field. Set ISOLITH_SECTION_INPUT_TRACE to the absolute
CSV path and ISOLITH_VEGETATION_INPUT=1. Use --exit-after-frame 200.
No terrain script is needed. Repeat without captures for timing.
"""
import csv
import json
from pathlib import Path
import sys


def require(condition, note):
    if not condition:
        raise ValueError(note)


def analyze(path):
    with path.open(newline="") as src:
        rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(src)]
    by_frame = {r["frame"]: r for r in rows}
    require(all(i in by_frame for i in range(35, 197)), "Incomplete replay")
    require(len(by_frame) == len(rows), "Repeated frame IDs")
    base = by_frame[39]
    require(base["density"] and base["color"] and base["density"] != base["color"], "Missing independent targets")
    require(base["layer"] and base["paint"], "Density tool not activated")
    result = {}
    for name, start, end, tool, op in (
            ("density", 44, 62, 3, 0), ("erase", 80, 92, 3, 1), ("color", 148, 166, 4, 0)):
        field = "color" if tool == 4 else "density"
        rev = field + "Revision"
        drag = [by_frame[n] for n in range(start, end)]
        live = [r for r in drag if r["left"] and r["stroke"]]
        require(len(live) >= len(drag) // 2, f"{name} stroke missing")
        for r in live:
            require(r["paint"] and r["tool"] == tool and r["operation"] == op, f"{name} operation mismatch")
            require(r["layer"] == base["layer"] and r["target"] == r["field"] == base[field], f"{name} changed target")
            require(r["display"] == 0 and r["mask"] == (15 if tool == 4 else 1 << r["channel"]), f"{name} channel / display")
        changed = [r for r in live if r[rev] != by_frame[r["frame"] - 1][rev]]
        require(len(changed) > 1, f"No continuous {name} field revisions")
        first = changed[0]
        require(not by_frame[end + 6]["stroke"], f"{name} gesture not committed")
        result[name] = dict(
            submitted_frames=len(drag), live_frames=len(live), changed_frames=len(changed),
            first_change_frames=first["frame"] - start,
            press_to_first_revision_sample_ms=(first["sampleUs"] - drag[0]["inputUs"]) / 1000,
            press_to_first_changed_render_return_ms=(first["renderReturnUs"] - drag[0]["inputUs"]) / 1000,
            final_pages=by_frame[end + 6][field + "Pages"],
        )
    for before, after, key in ((98, 112, "density"), (112, 122, "density"), (122, 136, "density"),
                               (169, 181, "color"), (181, 195, "color")):
        require(by_frame[after][key + "Revision"] > by_frame[before][key + "Revision"],
                f"Missing history change at {after}")
    for a, b, field in ((66, 112, "density"), (98, 122, "density"), (66, 136, "density"),
                        (39, 181, "color"), (169, 195, "color")):
        key = field + "Pages"
        require(by_frame[a][key] == by_frame[b][key], f"History page count mismatch at {b}")
    for start, end, key in ((39, 136, "colorRevision"), (136, 195, "densityRevision")):
        require(len({by_frame[n][key] for n in range(start, end + 1)}) == 1, f"Unexpected changes to {key}")
    result["timing_note"] = ("Wall time from injected press to the first changed field sample after UI, "
                             "and to renderer return in that frame. Excludes display scanout.")
    return result


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2))
