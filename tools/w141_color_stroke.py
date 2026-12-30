"""Exercise authored RGBA in native terrain page generation, inside the adapter lock."""
import csv
import json
import os
from pathlib import Path
import re
import sys
from PIL import Image,ImageStat
from w9_run import run
from w111_run import MOUNTAIN,shot

out=Path(sys.argv[1]).resolve()
os.environ.update(ISOLITH_DRED="1",ISOLITH_GEO_AUDIT="1",ISOLITH_MATERIAL_COVERAGE="1")
stamp=dict(op="fieldDab",field="Painted ochre",role=5,format=2,radius=5.5,
           center=[-105.47,30.3,17.1],falloff=.35,value=[.95,.04,.01,1])
actions=[shot(80,"clean"),dict(stamp,atFrame=84,colorLayer=True),shot(185,"color"),
         dict(stamp,atFrame=188,erase=True,falloff=0),shot(290,"erased"),
         dict(op="fieldUndo",atFrame=292),shot(390,"undo")]
if not run(Path("out/dev/src/editor").resolve(),out,"assets/scenes/Mountain.scene",
           395,MOUNTAIN,script=actions,shots=True,trace=True,size=(800,450)):
    raise RuntimeError("Color replay failed")
log=(out/"engine.log").read_text(encoding="utf-8-sig",errors="replace")
values={}
for key,f in re.findall(r"\[ModelCapture\] (.*?) frame (\d+)",log):
    with Image.open(out/f"frame-{f}.png") as image:
        r,g,b=ImageStat.Stat(image.convert("RGB").crop((300,140,500,310))).mean
        values[key]=r-g
if values["color"]<values["clean"]+10 or values["undo"]<values["erased"]+10:
    raise RuntimeError(f"No visible authored change {values}")
if abs(values["erased"]-values["clean"])>8:
    raise RuntimeError(f"Persistent color after erase {values}")
with (out/"materials.csv").open() as stream:
    rows=[row for row in csv.DictReader(stream) if 188<=int(row["frame"])<292]
report=dict(meanRedMinusGreen=values,eraseJobs=sum(int(r["edit_jobs"]) for r in rows),
            invalidateUs=sum(float(r["invalidate_us"]) for r in rows),
            eraseGpuUs=sum(float(r["edit_bake_us"]) for r in rows))
print(report)
(out/"summary.json").write_text(json.dumps(report,indent=2))
