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
    yield shot(220, "settled")
    yield dict(op="fieldDab", field=COLOR, role=2, format=6, atFrame=224,
               center=SITE, radius=4, value=[1,0,0,1])
    yield dict(op="fieldView", field=COLOR, section=True, fieldOnly=True, axis=1, plane=SITE[1],
               atFrame=225, gpuPages=128)
    yield shot(240, "red")
    for i in range(12):
        yield dict(op="fieldDab", field=COLOR, atFrame=241+i,
                   center=[SITE[0]+(i-6)*.5,*SITE[1:]], radius=3, value=[0,1,0,1])
    yield shot(253, "green")
    yield shot(266, "color settled")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runtime", type=Path, default=Path("out/dev/src/editor"))
    args = parser.parse_args()
    folder = args.out.resolve()
    os.environ["ISOLITH_GEO_AUDIT"] = "1"
    if not run(args.runtime.resolve(), folder, "assets/scenes/Mountain.scene", 272, EYE,
               script=list(actions()), shots=True, trace=True):
        raise SystemExit(1)
    with (folder/"materials.csv").open() as source:
        for record in csv.DictReader(source):
            if 133 <= int(record['frame']) <= 154:
                print(*(record[k] for k in ("frame", "active", "invalidated", "refreshed", "feedback_overflow")))
