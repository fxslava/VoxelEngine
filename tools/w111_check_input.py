"""Verify the editor's ISOLITH_SECTION_INPUT_TRACE with the Mountain surface demo."""
import argparse
import csv
import json
import math
from pathlib import Path


def check(path: Path, pivot: float):
    with path.open(newline="") as stream:
        samples = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    by_frame = {int(row["frame"]): row for row in samples}

    def require(ok, message):
        if not ok:
            raise ValueError(f"{path}: {message}")

    require(set(range(18, 126)).issubset(by_frame), "incomplete trace")
    require(all(math.isfinite(x) for row in samples for x in row.values()), "nonfinite sample")
    require(not by_frame[18]["section"] and by_frame[23]["section"], "checkbox did not activate")
    require(not by_frame[125]["section"], "section did not switch off")
    axis = int(by_frame[23]["axis"])
    key = "xyz"[axis]

    def values(start, end, key):
        return [by_frame[n][key] for n in range(start, end + 1)]

    def fixed(start, end, key):
        result = values(start, end, key)
        require(max(result) - min(result) < 1e-5, f"{key} drift at {start}..{end}")
        return result[0]

    for n in (23, 116):
        sample = by_frame[n]
        yaw, pitch = sample["yaw"], sample["pitch"]
        forward = (math.sin(yaw) * math.cos(pitch), -math.sin(pitch), math.cos(yaw) * math.cos(pitch))
        expected = sample[f"eye_{key}"] + forward[axis] * min(24, max(2, pivot))
        require(abs(sample["offset"] - expected) < .001, f"incorrect camera placement at {n}")

    fixed(36, 75, "revision")
    for name in ("eye_x", "eye_y", "eye_z", "yaw", "pitch"):
        fixed(36, 75, name)

    movement = []
    for start, sign in ((38, 1), (58, -1)):
        end = start + 13
        for transverse in "xyz":
            if transverse != key:
                fixed(start, end, "anchor_" + transverse)
        fixed(start - 1, start, "offset")
        for frame in range(start, end + 1):
            row = by_frame[frame]
            require(row["drag"] and row["captured"] and not row["stroke"], f"input ownership at {frame}")
            require(row["anchor_" + key] == row["offset"], f"anchor left plane at {frame}")
        offsets = values(start, end, "offset")
        require(all(sign * (b - a) > 0 for a, b in zip(offsets, offsets[1:])), f"drag direction at {start}")
        movement.append(offsets[-1] - offsets[0])

    require(all(values(78, 91, "stroke")), "stroke did not cross handle")
    require(not any(values(76, 94, "drag")), "gizmo stole brush")
    require(by_frame[94]["revision"] > by_frame[76]["revision"] and not by_frame[94]["stroke"],
            "stroke not committed")
    fixed(74, 112, "offset")
    require(by_frame[97]["yaw"] != by_frame[109]["yaw"], "no camera rotation")
    require(by_frame[97]["eye_x"] != by_frame[109]["eye_x"], "no camera flight")
    return {"trace": str(path), "axis": key.upper(), "drag_metres": movement,
            "revisions": [int(by_frame[i]["revision"]) for i in [76, 94]],
            "flight_dx": by_frame[109]["eye_x"] - by_frame[97]["eye_x"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--pivot", type=float, default=12)
    args = parser.parse_args()
    print(json.dumps([check(trace, args.pivot) for trace in args.traces], indent=2))
