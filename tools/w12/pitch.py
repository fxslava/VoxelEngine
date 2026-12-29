"""Read lossless editor material diagnostics and compare identical camera pixels."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont


def frame_index(folder,tiling):
    run=json.loads((folder/"run.json").read_text(encoding="utf-8-sig"))
    events=json.loads((folder/"actions.json").read_text(encoding="utf-8-sig"))
    actual=float(run['env'].get('ISOLITH_GEO_TILING',1))
    paths={}
    view=None
    for event in events:
        if event["op"]=="geology":
            view=event.get("view",view)
            actual=float(event.get("tiling",actual))
        if event["op"]!="capture" or actual!=tiling: continue
        path=folder/f"frame-{event['atFrame']+1}.png"
        if not path.is_file(): continue
        paths[event.get("label","").lower()]=path
        if view==0 and event.get("label","").lower()==f"{actual:g}x": paths["lit"]=path
        if view==23: paths["pitch"]=path
        if view==21: paths["coverage"]=path
        if view==1: paths["albedo"]=path
        if view==6: paths["ao"]=path
    if "pitch" not in paths or "coverage" not in paths:
        raise ValueError(f"{folder} needs the captured pitch and coverage views")
    cmd=run["command"]
    def arg(key,n):
        return cmd[cmd.index(key)+1:cmd.index(key)+1+n] if key in cmd else None
    pose=[arg("--scene",1),arg("--headless-camera",3),arg("--headless-pitch",1),
          arg("--headless-pivot",1),arg("--headless-size",2)]
    return paths,run["env"],pose


def pixels(path):
    return np.asarray(Image.open(path).convert("RGB"))


def q(values):
    if not values.size: return None
    return dict(zip(("p05","p50","p95"),map(float,np.percentile(values,[5,50,95]))))


def capture(folder,tiling):
    paths,env,pose=frame_index(folder,tiling)
    density=float(env.get("ISOLITH_GEO_DENSITY",170))
    refinement=int(env.get("ISOLITH_GEO_REFINEMENT",0))
    base=2000/(4096*16*(2**refinement))
    packed=pixels(paths["pitch"])
    red,green,blue=np.moveaxis(packed.astype(np.float32)/255,-1,0)
    lod=7*red
    projected=np.exp2(green*12-4)
    distance=np.exp2(blue*16-4)
    valid=np.any(packed!=0,axis=-1)
    coverage=pixels(paths["coverage"]).astype(np.float32)/255
    coverage=coverage**2.2
    exact=(coverage[...,1]>.58)&(coverage[...,0]<.16)
    fallback=(coverage[...,0]>.77)&(coverage[...,1]>.36)
    missing=(coverage[...,0]>.77)&(coverage[...,1]<.14)
    terrain=exact|fallback|missing
    if not terrain.any() or not (valid&exact).any():
        raise ValueError(f"{folder} has no covered terrain samples")
    pitch=base*np.exp2(lod)
    mid=exact&valid&(lod>.1)&(lod<6.9)
    inferred=q((distance/pitch)[mid])
    stats=dict(directory=str(folder),tiling=tiling,density=density,refinement=refinement,baseMm=base*1000,
               dimensions=list(reversed(terrain.shape)),pose=pose,terrain=int(terrain.sum()),
               coverageExact=float(exact.sum()/terrain.sum()),fallback=float(fallback.sum()/terrain.sum()),
               uncovered=float(missing.sum()/terrain.sum()),pitchVisible=int((valid&terrain).sum()),
               encodedPxAtCap=int(((green>=1)&terrain).sum()),estimatedDensity=inferred,
               paths={k:str(v) for k,v in paths.items()})
    return dict(stats=stats,paths=paths,lod=lod,projected=projected,pitch=pitch,distance=distance,
                valid=valid&exact,terrain=terrain,exact=exact)


def contrast(rgb,mask):
    # Display-referred detail proxy. Restrict the full stencil to the same ROI.
    gray=rgb.astype(np.float32)@np.array([.2126,.7152,.0722],dtype=np.float32)
    center=gray[1:-1,1:-1]
    roi=mask[1:-1,1:-1]&mask[2:,1:-1]&mask[:-2,1:-1]&mask[1:-1,2:]&mask[1:-1,:-2]
    laplacian=(4*center-gray[2:,1:-1]-gray[:-2,1:-1]-gray[1:-1,2:]-gray[1:-1,:-2])[roi]
    dx=(gray[1:-1,2:]-center)[roi]
    dy=(gray[2:,1:-1]-center)[roi]
    if not len(dx): return None
    return dict(lumaMean=float(center[roi].mean()),highpassRMS=float(np.sqrt((laplacian**2).mean())),
                gradientRMS=float(np.sqrt((dx*dx+dy*dy).mean())),
                gradientP95=float(np.percentile(np.hypot(dx,dy),95)))


def summarize(case,regions):
    output=case["stats"]
    output["regions"]={}
    for key,mask in regions.items():
        valid=mask&case["valid"]
        if not np.any(valid): continue
        px=case["projected"][valid]
        lod=case["lod"][valid]
        output["regions"][key]=dict(n=int(valid.sum()),distanceM=q(case["distance"][valid]),
            level=q(lod),pitchMm=q(case["pitch"][valid]*1000),pixelsPerVoxel=q(px),
            floorLevelFraction=float(np.mean(lod<.03)),over2px=float(np.mean(px>2)),
            over4px=float(np.mean(px>4)),over8px=float(np.mean(px>8)),
            voxelsPerSandGrain=q((128/(.86*6*18*32*output['tiling']))/case["pitch"][valid]),
            contrast={})
    for label in ("lit","bumpao","bump","ambient","direct","albedo","ao","clay","detail","combined"):
        if label not in case["paths"]: continue
        data=pixels(case["paths"][label])
        for key in ("near","all","lower"):
            if key not in output["regions"]: continue
            output["regions"][key]["contrast"][label]=contrast(data,regions[key]&case["valid"])
    return output


def model(cases,regions):
    # Hold the distance buffer and camera fixed. Absolute projection remains
    # measured by the shader, so no assumption about the FoV is needed.
    first=cases[0]
    projectedPerMetre=first["projected"]/first["pitch"]
    distance=first["distance"]
    results=[]
    for threshold in (170,280):
        for refine in (0,1,2):
            pitch=2000/(4096*16*(2**refine))
            requested=np.clip(distance/threshold,pitch,pitch*128)
            px=requested*projectedPerMetre
            results.append(dict(density=threshold,refinement=refine,basePitchMm=pitch*1000,
                                regions={name:dict(projectedPx=q(px[mask]),pitchMm=q(requested[mask]*1000))
                                         for name,mask in regions.items() if mask.any()}))
    return results


def draw(out,cases):
    font=ImageFont.truetype("segoeui.ttf",16)
    titleFont=ImageFont.truetype("segoeuib.ttf",17)
    width=416
    canvas=Image.new("RGB",(width*3,40+len(cases)*278),(20,23,27))
    d=ImageDraw.Draw(canvas)
    d.text((10,7),"Matched foreground crop",font=titleFont,fill="white")
    d.text((width+10,7),"Projected voxel pitch      1   2    4    8   16+ px",font=titleFont,fill="white")
    d.text((2*width+10,7),"Material LOD     0 to 7, dark to light",font=titleFont,fill="white")
    colors=np.array([[45,102,168],[56,178,132],[230,200,74],[241,123,52],[210,42,69]],dtype=np.uint8)
    for i,c in enumerate(colors):
        x=width+205+34*i
        d.rectangle((x,33,x+33,38),fill=tuple(c.tolist()))
    for i,case in enumerate(cases):
        s=case["stats"]
        roi=s["regions"]["near"]
        y=40+i*278
        paths=case["paths"]
        imagePath=next((paths[k] for k in ("bumpao","lit","bump","albedo") if k in paths),None)
        if imagePath:
            a=Image.open(imagePath).convert("RGB")
            x=(a.width-width)//2
            canvas.paste(a.crop((x,a.height-234,x+width,a.height)),(0,y))
        u=np.clip(np.log2(case["projected"]),0.,4.)
        raw=np.stack([np.interp(u,np.arange(5),colors[:,j]) for j in range(3)],axis=-1)
        raw[~case["valid"]]=0
        level=case["lod"]/7*255
        level[~case["valid"]]=0
        for k,raster in enumerate((raw,level),1):
            canvas.paste(Image.fromarray(np.uint8(raster)).resize((width,234),Image.Resampling.NEAREST),(width*k,y))
        pct=100*s["coverageExact"]
        label=f"{s['tiling']:g}x    Density {s['density']:g}    Refine {s['refinement']}    Exact {pct:.2f}%"
        d.text((10,y+241),label,font=font,fill="white")
        label=f"Nearest quartile    {roi['pixelsPerVoxel']['p50']:.2f} px median    {100*roi['over4px']:.1f}% over 4 px"
        d.text((width+10,y+241),label,font=font,fill="white")
        label=f"Median LOD {roi['level']['p50']:.2f}    Pitch {roi['pitchMm']['p50']:.1f} mm"
        d.text((2*width+10,y+241),label,font=font,fill="white")
    canvas.save(out/"pitch.png")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--scale",type=float,help="Compare a single captured tiling across runs")
    p.add_argument("folders",nargs="+",type=Path)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    cases=[]
    for folder in args.folders:
        events=json.loads((folder/"actions.json").read_text(encoding="utf-8-sig"))
        scales=sorted({float(e["tiling"]) for e in events if e["op"]=="geology" and "tiling" in e})
        if not scales:
            env=json.loads((folder/"run.json").read_text(encoding="utf-8-sig"))["env"]
            scales=[float(env.get("ISOLITH_GEO_TILING",1))]
        if args.scale is not None:
            if args.scale not in scales: raise ValueError(f"{folder} has no {args.scale:g}x capture")
            scales=[args.scale]
        for scale in scales:
            cases.append(capture(folder,scale))
    if any(c["stats"]["pose"]!=cases[0]["stats"]["pose"] for c in cases):
        raise ValueError("Camera poses differ")
    common=np.logical_and.reduce([c["valid"] for c in cases])
    if not common.any(): raise ValueError("No common exact coverage")
    distance=cases[0]["distance"]
    cut=float(np.percentile(distance[common],25))
    regions={"all":common,"near":common&(distance<=cut),
             "lower":common&(np.arange(len(distance))[:,None]>=2*len(distance)//3)}
    for low,high in ((0,2),(2,5),(5,10),(10,20),(20,50),(50,1e5)):
        regions[f"{low}-{high}m"]=common&(distance>low)&(distance<=high)
    rows=[summarize(c,regions) for c in cases]
    result=dict(nearMaxM=cut,commonExact=int(common.sum()),cases=rows,
                predictedAtSamePose=model(cases,regions))
    (args.out/"pitch.json").write_text(json.dumps(result,indent=2))
    with (args.out/"pitch.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["tiling","density","refinement","exactPct","region","n","distanceMedianM","medianLOD",
                         "floorPct","pitchMedianMm","pxP50","pxP95","over4Pct","over8Pct","litRMS","albedoRMS","aoRMS"])
        for c in rows:
            for region,v in c["regions"].items():
                def rms(label):
                    item=v["contrast"].get(label) or {}
                    return item.get("gradientRMS")
                row=[c["tiling"],c["density"],c["refinement"],100*c["coverageExact"],region,v["n"],v["distanceM"]["p50"],
                     v["level"]["p50"],100*v["floorLevelFraction"],v["pitchMm"]["p50"],v["pixelsPerVoxel"]["p50"],
                     v["pixelsPerVoxel"]["p95"],100*v["over4px"],100*v["over8px"],rms("bumpao") or rms("lit"),rms("albedo"),rms("ao")]
                writer.writerow(row)
                if region=="near": print("near",row)
    draw(args.out,cases)


if __name__=="__main__":
    main()
