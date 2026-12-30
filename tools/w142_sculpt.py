"""Check the real Clay drag against Wave 14 and keep synchronized in-stroke evidence."""
import csv
import json
from pathlib import Path
import re
import sys
import numpy as np
from PIL import Image, ImageDraw


def evaluate(root, corrected="clay"):
    samples = (60, 75, 85, 90, 105, 120, 125, 135, 150, 165, 180, 225)
    runs = {"14": root/"14/clay", "141": root/"141/clay", "142": root/"142"/corrected}
    result = {}
    evidence = []
    baseline = None
    sheet = Image.new("RGB", (1320, 5*272), "#151b24")
    draw = ImageDraw.Draw(sheet)
    for col, (rev, folder) in enumerate(runs.items()):
        log = (folder/"engine.log").read_text(encoding="utf-8-sig")
        stroke = re.findall(r"\[SculptInput\] (\d+) mouse (\S+) (\S+) left true", log)
        if [int(s[0]) for s in stroke] != list(range(55, 165)) or "Voxel stroke committed" not in log:
            raise ValueError(f"{rev} missing or incomplete stroke")
        if baseline is None:
            baseline = stroke
        elif baseline != stroke:
            raise ValueError(f"{rev} pointer path differs")
        with (folder/"section.csv").open(newline="") as src:
            ticks = {int(row["tick"]): row for row in csv.DictReader(src)}
        drag = [ticks[n] for n in range(55, 165)]
        visible = [int(x["visible"]) for x in drag]
        stats = dict(binary=json.loads((folder/"run.json").read_text())["exe"],
                     activeTicks=len(stroke), minVisible=min(visible), maxVisible=max(visible),
                     collapsedToOne=visible.count(1),
                     withFallback=sum(int(row["fallback"])>0 for row in drag),
                     uncovered=sum(int(row["uncovered"])>0 for row in drag))
        result[rev] = stats
        for n in samples:
            with Image.open(folder/f"frame-{n}.png") as im:
                shot = im.convert("RGB")
            with Image.open(runs["14"]/f"frame-{n}.png") as im:
                base = im.convert("RGB")
            if shot.size != base.size:
                raise ValueError("Different capture sizes")
            delta = np.abs(np.asarray(shot, np.int16)-np.asarray(base, np.int16))
            evidence.append(dict(revision=rev,frame=n,active=int(n<165),visible=ticks[n]["visible"],
                                 fallback=ticks[n]["fallback"],mean_delta_rgb=float(delta.mean()),
                                 fraction_changed_8=float(np.mean(delta.max(axis=2)>=8))))
            selected = [75, 90, 120, 150, 165]
            if n in selected:
                x, y = col*440, selected.index(n)*272
                label = ["14", "14.1", "14.2"][col]
                phase = "drag" if n<165 else "release"
                draw.text((x+10, y+5), f"Wave {label}   /   {phase} {n}   /   {ticks[n]['visible']} visible",
                          fill="#e1eee9")
                sheet.paste(shot.resize((438,246), Image.Resampling.LANCZOS),(x,y+23))
    sheet.save(root/"sculpt.png")
    with (root/"sculpt.csv").open("w", newline="") as dst:
        table = csv.DictWriter(dst, fieldnames=evidence[0])
        table.writeheader()
        table.writerows(evidence)
    (root/"sculpt.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    if result["142"]["withFallback"] or result["142"]["uncovered"]:
        raise ValueError("Unexpected fallback during the reference stroke")


if __name__=="__main__":
    evaluate(Path(sys.argv[1]), *sys.argv[2:])

