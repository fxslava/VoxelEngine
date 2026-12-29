"""Check a full editor workspace replay recorded by w9_run.run(section_input='workspace').

Use ISOLITH_MOUNTAIN_FIELDS=surface on Mountain and a minimum of 125 frames.
For a document without fields, pass --empty-scene. The UI can arm Paint but
the trace must then stay unedited with field ID zero.
"""
import argparse
import csv
import json
from pathlib import Path


def check(path: Path, empty_scene=False):
    flags = "sculpt paint sculptPanel paintPanel sculptTab paintTab focus section stroke".split()
    ids = "frame field details revision sdock pdock".split()

    def require(ok, message):
        if not ok:
            raise ValueError(f"{path}: {message}")

    with path.open(newline="", encoding="utf-8-sig") as src:
        reader = csv.DictReader(src)
        require(set(flags + ids).issubset(reader.fieldnames or []), "wrong input trace schema")
        rows = {}
        last = -1
        for record in reader:
            row = {key: int(record[key]) for key in flags + ids}
            f = row["frame"]
            require(f > last, f"frame {f}: repeated or out of order")
            require(all(row[k] in (0, 1) for k in flags), f"frame {f}: invalid flag")
            rows[f] = row
            last = f
    require(last >= 124, "need a trace through frame 124")
    require(all(f in rows for f in range(24, last + 1)), "incomplete trace")

    def expect(f, **values):
        for key, wanted in values.items():
            actual = rows[f][key]
            require(actual == wanted, f"frame {f}: {key}={actual}, expected {wanted}")

    ref = rows[24]
    dock = ref["sdock"]
    require(dock != 0 and dock == ref["pdock"], "brushes must begin in one dock group")
    require((ref["field"] == 0) == empty_scene, "unexpected initial field selection")
    require(not empty_scene or ref["revision"] == 0, "missing field has a revision")
    expect(24, sculpt=0, paint=0, section=0, sculptPanel=1, paintPanel=1)

    # Widgets fire on release. The rapidly alternating presses begin at 111
    # and are spaced three frames apart. Verify every release, not just the end.
    switches = [(30, "sculpt"), (52, "paint"), (77, "sculpt")]
    for n, release in enumerate(range(112, last + 1, 3)):
        switches.append((release, "sculpt" if n % 2 else "paint"))

    for f in range(24, last + 1):
        active = next((name for release, name in reversed(switches) if f >= release), "")
        expect(f, sculpt=int(active == "sculpt"), paint=int(active == "paint"),
               section=int(f >= 97), stroke=0, field=ref["field"], revision=ref["revision"],
               paintPanel=int(not 48 <= f < 52), sculptPanel=int(not 73 <= f < 77))
        if rows[f]["sculptPanel"]:
            expect(f, sdock=dock)
        if rows[f]["paintPanel"]:
            expect(f, pdock=dock)
        if f >= 52:
            expect(f, details=2)  # DetailsKind::Field, independent of armed sculpt tool

    # Leave room for ImGui to submit reopened windows and activate their
    # tabs. Inspection occupies the same dock group after Cross Section.
    for start, end, paint in [(34, 47, 0), (56, 72, 1), (81, 95, 0)]:
        for f in range(start, end + 1):
            expect(f, focus=1, sculptTab=1-paint, paintTab=paint)
    for f in range(101, 110):
        expect(f, focus=1, sculpt=1, section=1)
    for release in [97] + [f for f, _ in switches]:
        expect(release, focus=1)
    for release, family in switches[3:]:
        if release + 1 <= last:
            expect(release + 1, focus=1, sculptTab=int(family == "sculpt"),
                   paintTab=int(family == "paint"))
    return dict(trace=str(path), lastFrame=last, dock=dock, field=ref["field"],
                revision=ref["revision"], switches=len(switches), rapid=len(switches)-3,
                closedPanelsRestored=["Paint Brushes", "Sculpt Brushes"],
                sectionDuringSculpt=True, viewportFocus=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--empty-scene", action="store_true")
    args = parser.parse_args()
    print(json.dumps([check(path, args.empty_scene) for path in args.traces], indent=2))
