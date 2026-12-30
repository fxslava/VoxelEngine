"""Run from integration under the workstation adapter lease. No recipe overrides."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import os

from w9_run import run

RIDGE = "Reddish Granite / ridge"
EYE = [-44.921875,42,685.496875,1.5697,49]
SITE = [-44.921875,-5.078125,685.546875]
COLOR = "Brush test color"


def shot(i, label):
    return dict(op="capture", atFrame=i, label=label)


def actions():
    yield shot(132, "original")
    for n in range(10):
        yield dict(op="fieldDab", field=RIDGE, atFrame=136+n,
                   center=[SITE[0]+(n-5)*1.5,*SITE[1:]], radius=9, value=[1,0,0,0])
    yield shot(146, "stroke")
    yield dict(op="fieldDab", field=RIDGE, atFrame=147,
               center=SITE, radius=12, value=[0,0,0,0])
    yield shot(148, "erase")
    yield dict(op="fieldUndo", atFrame=149)
    yield shot(150, "undo")
    yield dict(op="fieldRedo", atFrame=151)
    yield shot(152, "redo")
    yield shot(220, "converging")
    yield dict(op="fieldDab", field=COLOR, role=2, format=6, atFrame=224,
               center=SITE, radius=4, value=[1,0,0,1])
    yield dict(op="fieldView", field=COLOR, section=True, fieldOnly=True, axis=1, plane=SITE[1],
               atFrame=225, gpuPages=128)
    yield shot(240, "red")
    for i in range(12):
        yield dict(op="fieldDab", field=COLOR, atFrame=241+i,
                   center=[SITE[0]+(i-6)*.5,*SITE[1:]], radius=3, value=[0,1,0,1])
    yield shot(253, "green")
    yield shot(266, "color under pressure")
    yield dict(op="fieldUndo", atFrame=268)
    yield shot(270, "color undo")
    yield dict(op="fieldRedo", atFrame=272)
    yield shot(274, "color redo")
    # Restore a capacity that can hold both sides of the entire cut.
    yield dict(op="fieldView", field=COLOR, section=True, fieldOnly=True, axis=1, plane=SITE[1],
               atFrame=277, gpuPages=1024)
    yield shot(310, "color settled")
    for i in range(10):
        yield dict(op="fieldDab", field=COLOR, atFrame=322+i,
                   center=[SITE[0]+(i-5)*1.25,*SITE[1:]], radius=6, value=[0,0,1,1])
    yield shot(360, "large color settled")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runtime", type=Path, default=Path("out/dev/src/editor"))
    parser.add_argument("--timing", action="store_true", help="Omit PNG compression and integrity scan")
    args = parser.parse_args()
    folder = args.out.resolve()
    if not args.timing:
        os.environ["ISOLITH_GEO_EDIT_CAPTURES"] = "1"
        os.environ["ISOLITH_GEO_AUDIT"] = "1"
    if not run(args.runtime.resolve(), folder, "assets/scenes/Mountain.scene", 374, EYE,
               script=[a for a in actions() if not args.timing or a["op"]!="capture"],
               shots=not args.timing, trace=True):
        raise SystemExit(1)
    with (folder/"materials.csv").open() as source:
        rows={int(r["frame"]):r for r in csv.DictReader(source)}
    for frame in (*range(137,147),148,150,152):
        record=rows[frame]
        print(*(record[k] for k in ("frame", "active", "invalidated", "refreshed", "feedback_overflow")))
        if (int(record["active"]) < .9*int(rows[136]["active"]) or not int(record["invalidated"])
                or not int(record["visible_refreshed"]) or int(record["published_edit_frame"])!=frame or int(record["feedback_overflow"])):
            raise SystemExit(f"Lost regional refresh at {frame}")
    if any(int(rows[f]["dirty_remaining"]) for f in (311,319,370)):
        raise SystemExit("Material refresh has not converged")
