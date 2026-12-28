"""First visible surface change for a fixed-camera native sculpt and no-input control.

Run both with ISOLITH_RASTER_TRACE and ISOLITH_PAGE_TRACE. Use the same
camera, viewport, build and start pose. The endpoint is Present return for
a frame with a changed world-position sample, not monitor scanout.
"""
import argparse
import csv
import json
import math
from pathlib import Path

from analyze_wave41 import records


def samples(folder):
    with (folder / "lod.csv").open(newline="") as stream:
        return {int(row["frame"]): row for row in csv.DictReader(stream)}


def measure(case, control):
    edited, idle = samples(case), samples(control)
    log = (case / "engine.log").read_text(encoding="utf-8-sig", errors="replace")
    first = next(row for row in records(log, "SculptPreview") if int(row["fine"]))
    start = int(first["input_frame"])
    with (case / "events.csv").open(newline="") as stream:
        presents = [int(row["us"]) for row in csv.DictReader(stream) if row["event"] == "present"]

    def distance(frame):
        a, b = edited[frame], idle[frame]
        if any(a[k] != b[k] for k in ("width", "height", "phase")):
            raise ValueError("Unmatched viewport or temporal phase")
        if min(float(a["centerMarker"]), float(b["centerMarker"])) <= 1.5:
            raise ValueError("No terrain at center")
        return math.dist([float(a["center"+k]) for k in "XYZ"],
                         [float(b["center"+k]) for k in "XYZ"])

    noise = max(distance(f) for f in range(start-8, start))
    if noise > .01:
        raise ValueError("Pre-input center differs from control by over 1 cm")
    # Require two consecutive frames of displacement above the noise floor.
    # Raster frames and input frames are zero-based. The first Present is index 0.
    threshold = max(.01, 3 * noise)
    for frame in range(start, min(max(edited), max(idle), len(presents)-1)):
        delta = distance(frame)
        if delta > threshold and distance(frame+1) > threshold:
            t = int(first["input_us"])
            return dict(input_frame=start, changed_frame=frame, pre_input_max_m=noise,
                        displacement_m=delta, marker=edited[frame]["centerMarker"],
                        control_marker=idle[frame]["centerMarker"],
                        publication_ms=(int(first["published_us"])-t)/1000,
                        changed_frame_present_ms=(presents[frame]-t)/1000)
    raise ValueError("No sustained center displacement in control interval")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.case, args.control), indent=2))
