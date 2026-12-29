"""Build the native readback gallery plus machine-readable capture metadata."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from views import panel,inspect
from horizon import matched
from report import raw
from jobs import PRESETS, ZOOMS


def palette(values):
    ids=values[...,4].view("<u4").reshape(-1)
    colors=values[...,5].view("<u4").reshape(-1)
    distinct,first=np.unique(ids,return_index=True)
    colorsOnce=colors[first]
    counts=np.bincount(colorsOnce)
    return dict(observedKeys=len(distinct),activeColors=int(np.count_nonzero(counts)),
                counts={int(i):int(count) for i,count in enumerate(counts) if count},
                keysWithMultipleColors=len(np.unique(ids.astype("<u8")*256+colors))-len(distinct))


def metadata(out):
    data={"adapter":"Intel UHD Graphics 630","target":"DX12 cs_6_2",
          "world":"XYZ, Y up. 128 metres per study unit. Horizontal reference plane XZ.",
          "height":"(normalizedHeight - .5) * 32 metres",
          "albedo":"linear RGB, displayed with power 1/2.2",
          "light":"Normalized (-.74,.56,.77) in slice coordinates, fixed exposure, specular exponent 22",
          "ao":"GLSL two-pass horizon approximation on raw GPU height readbacks rendered offline",
          "payload":"Diagnostic 32 bytes. Float3 linear RGB, float height, uint cell, uint palette, float2 sand and gravel weights.",
          "captures":{},"palettes":{}}
    for path in ("bands","images","profile","axes"):
        for row in (out/(path+".txt")).read_text().splitlines():
            v=row.split()
            if v[-1]!="1": continue
            data["captures"][v[0]]=dict(shader=v[1],dimensions=list(map(int,v[2:5])),
                preset=PRESETS[int(v[5])],seed=int(v[6]),octaves=int(v[7]),
                view=int(v[8]),flags=int(v[9]),centerMetres=list(map(float,v[10:13])),
                zoomOrPitch=float(v[13]),params=list(map(float,v[14:18])))
    for name in PRESETS:
        data["palettes"][name]=palette(raw(out,name+"-fast",(512,768)))
    sand=data["palettes"]["sand"]["counts"]
    grains=np.array([sand.get(i,0) for i in range(20,26)])
    freq=grains/grains.sum()
    data["sand18"]=dict(visibleGrainKeys=int(grains.sum()),frequencies=freq.tolist(),
        maxPctPointError=float(np.max(np.abs(freq*100-[38,22,11,6,10,13]))))
    print("Sand18",data["sand18"])
    (out/"gallery.json").write_text(json.dumps(data,indent=2))


def render(out,archive,calibration):
    entries=[]
    for name,zoom in list(zip(PRESETS,ZOOMS))+[
        ("chips",12),("cracks",4.25),("oblique",1),("vertical",1),("graniteDetail",4.25)]:
        path=out/(name+"-fast")
        _,modes=inspect(path,768,512,zoom,True)
        lit=matched(path.with_suffix(".bin"),zoom)
        entries.append((name.title(),lit[3][1]))
        if name in PRESETS:
            ref=matched(out/(name+"-full.bin"),zoom)
            panel([("Unpruned",ref[3][1]),("Optimized",lit[3][1]),("Clay",lit[4][1])],3,
                  (480,320),out/(name+"-pair.png"))
    panel(entries,3,(440,293),out/"presets.png")
    for suffix,zoom,name in (("Wide",1.,"sandstone-fast"),("Detail",4.25,"matchedDetail")):
        supplied=Image.open(archive/"visuals"/f"ISOLITH-Bed-Cracks-{suffix}.jpg")
        source=matched(calibration/("ref"+suffix+".bin"),zoom,False)
        volume=matched(out/(name+".bin"),zoom)
        panel([("Original supplied preview",supplied),("DX12 study + AO + shadow",source[3][1]),
               ("DX12 volume + AO + shadow",volume[3][1])]+volume[:3],3,(480,320),out/("matched"+suffix+".png"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("--calibration",type=Path)
    args=p.parse_args()
    metadata(args.out)
    render(args.out,args.archive,args.calibration or args.out)
