"""Offline inspection of raw native DX12 readbacks. No preview enters a shader."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def image(c):
    return Image.fromarray(np.uint8(255*np.clip(c, 0., 1.)+.5))


def light(albedo, n, direction=(-.74,.56,.77)):
    sun = unit(np.array(direction))
    nl = np.maximum(0., n @ sun)[..., None]
    spec = np.maximum(0., n @ unit(sun+[0,0,1]))[...,None] ** 22
    sky = np.array([.38,.411,.459]) * (.72+.28*n[...,2:3])
    sun_rgb = np.array([1.05,1.,.945])
    return albedo * (sky+nl*sun_rgb) + .024*spec*sun_rgb*nl


def gamma(rgb):
    return np.maximum(0.,rgb)**(1/2.2)


def views(raw, zoom, volume=False):
    a=raw[...,:3]
    h=(raw[...,3]-.5)*.25 if volume else raw[...,3]
    dy,dx=np.gradient(h*(zoom*h.shape[0]))
    n=unit(np.stack((-dx,-dy,np.ones_like(h)),axis=-1))
    flat=np.zeros_like(n)
    flat[...,2]=1.
    levels=np.percentile(h,[1,99])
    relief=(h-levels[0])/max(levels[1]-levels[0],1.e-6)
    return {
        "Albedo (display gamma 2.2)": gamma(a),
        "Clay": gamma(light(.44,n)),
        "Height (P01 to P99)": np.repeat(relief[...,None],3,axis=-1),
        "Geometric normals only": gamma(light(a,flat)),
        "Bump normal": n*.5+.5,
        "Bump + directional light": gamma(light(a,n)),
    }


def panel(entries, cols, size, path):
    w,h=size
    result=Image.new("RGB",(cols*w,((len(entries)+cols-1)//cols)*(h+28)),(18,21,24))
    font=ImageFont.truetype("segoeui.ttf",15)
    for i,(label,img) in enumerate(entries):
        x,y=i%cols*w,i//cols*(h+28)
        result.paste(img.resize((w,h),Image.Resampling.LANCZOS),(x,y+28))
        ImageDraw.Draw(result).text((x+7,y+3),label,fill="white",font=font)
    result.save(path)


def inspect(path,w,h,zoom,volume=False):
    raw=np.fromfile(path.with_suffix(".bin"),"<f4").reshape(h,w,8)[::-1]
    if not np.isfinite(raw[...,:4]).all():
        raise ValueError(f"{path}: nonfinite RGB or height")
    modes=views(raw,zoom,volume)
    entries=[(label,image(a)) for label,a in modes.items()]
    panel(entries,3,(480,round(480*h/w)),path.with_suffix(".png"))
    entries[-1][1].save(path.with_name(path.name+"-lit.png"))
    return raw,entries


def reference(out,archive):
    for suffix,zoom in (("Wide",1),("Detail",4.25)):
        pair=[]
        source=Image.open(archive/"visuals"/f"ISOLITH-Bed-Cracks-{suffix}.jpg")
        pair.append(("GLSL study, supplied preview (AO and shadow)",source))
        ref=None
        for shader,name in (("ref","Bed-Cracks"),("tuned","Math")):
            raw,modes=inspect(out/(shader+suffix),768,512,zoom)
            pair.append((f"DX12 {name}, direct light",modes[-1][1]))
            if ref is None:
                ref=raw
            else:
                print(suffix,"different samples",np.any(raw!=ref,axis=-1).sum(),
                      "height MAE",np.abs(raw[...,3]-ref[...,3]).mean(),
                      "albedo MAE",np.abs(raw[...,:3]-ref[...,:3]).mean())
        panel(pair,3,(480,320),out/f"compare{suffix}.png")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("archive",type=Path)
    args=p.parse_args()
    reference(args.out,args.archive)
