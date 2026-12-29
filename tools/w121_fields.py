"""Independent Mountain surface audit of VVF1 at all 512² field-column centres."""
from pathlib import Path
import argparse
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from test_w12_support import read_fields
from w12_mountain import sources, cues, classify, PITCH, ORIGIN, digest

NAMES = ['Bedrock', 'Granite', 'Talus', 'Sand', 'Gravel']
COLORS = np.array([[72, 76, 88], [255, 98, 74], [82, 146, 255], [255, 211, 61], [36, 211, 169]])


def normalize(mask):
    weights = mask / np.maximum(1., mask.sum(axis=-1, keepdims=True))
    return np.concatenate([np.maximum(0., 1-weights.sum(axis=-1, keepdims=True)), weights], -1)


def regions(weights, terrain):
    # Choose robust patches rather than isolated peaks or flat ocean-floor cells.
    xz = (np.arange(512)+.5)*PITCH+ORIGIN[0]
    h = terrain['height']
    dy, dx = np.gradient(h, PITCH)
    usable = (np.abs(xz[:, None]) < 890) & (np.abs(xz) < 890) & (h > -45)
    result = {}
    for i, name in enumerate(NAMES):
        w = weights[..., i]
        mean = np.lib.stride_tricks.sliding_window_view(np.pad(w, 2), (5, 5)).mean(axis=(-2,-1))
        score = 2*w + mean - .0003*terrain['slope']
        z, x = np.unravel_index(np.argmax(np.where(usable, score, -1)), w.shape)
        result[name] = dict(xyz=[float(xz[x]), float(h[z,x]), float(xz[z])],
                            xz=[int(x),int(z)], weights=weights[z,x].tolist(),
                            slope=float(terrain['slope'][z,x]), gradientXZ=[float(dx[z,x]),float(dy[z,x])],
                            mean5x5=float(mean[z,x]))
    return result


def sheet(folder, rgb, weights, centres, raw):
    images = [('source', 'Mountain  /  source RGB16', 255*rgb**(1/2.2)),
              ('weights', 'Effective weights', weights @ COLORS),
              ('dominant', 'Dominant material', COLORS[weights.argmax(axis=-1)])]
    for i,name in enumerate(NAMES):
        wt = weights[...,i] if not i else raw[...,i-1]
        images.append((name.lower(), f'{name}   {100*wt.mean():.2f}% mean', wt[...,None]*COLORS[i]))
    edge, gap = 344, 18
    panel = Image.new("RGB",(4*(edge+gap)+gap, 2*(edge+55)+98),"#13191f")
    draw = ImageDraw.Draw(panel)
    font = lambda size: ImageFont.truetype("segoeui.ttf", size)
    draw.text((gap,5),'Mountain    /    Field registration at the terrain surface',font=font(30),fill='white')
    draw.text((gap,49),'2 km × 2 km    •    X right, Z down    •    512² column centres    •    VVF1 scalars and CPU reconstruction after UNORM8 packing    •    Bedrock is implicit',font=font(17),fill='#b7c8d7')
    for i,(tag,label,img) in enumerate(images):
        tile = Image.fromarray(np.uint8(np.clip(img+.5,0,255)))
        tile.save(folder/f'{tag}.png')
        x, y = gap+(edge+gap)*(i%4), 92+(edge+55)*(i//4)
        panel.paste(tile.resize((edge,edge),Image.Resampling.LANCZOS),(x,y))
        draw.text((x,y+edge+4),label,font=font(20),fill='white' if i < 4 else tuple(COLORS[i-3]))
        if i==2:
            for j,site in enumerate(centres.values()):
                a,b = [v*edge/512 for v in site['xz']]
                draw.ellipse((x+a-6,y+b-6,x+a+6,y+b+6),outline='white',width=2)
                draw.text((x+a+7,y+b-13),['B','R','T','S','G'][j],font=font(16),fill='white',stroke_width=1,stroke_fill='black')
    panel.save(folder/'registration.png')


def root_samples(volume, y):
    """Eight coarse Vista endpoints, each sitting midway between eight field cells."""
    z, x = np.indices(y.shape, dtype=np.int16)
    b = np.floor(y+.5).astype(np.int16)+4
    # Zero support outside Mountain. Index 512 == the padded border on both sides.
    data = np.pad(np.floor(volume*255+.5).astype(np.uint8), ((0,0),(0,1),(0,1)))
    result = np.empty((2,2,2,*y.shape), dtype=np.float32)
    for dz, dy, dx in np.ndindex(2,2,2):
        accum = np.zeros_like(y, dtype=np.float32)
        for az, ay, ax in np.ndindex(2,2,2):
            accum += data[b+dy+ay-1,z+dz+az-1,x+dx+ax-1]
        result[dz,dy,dx] = accum/(8*255)
    return result


def filtered_root(samples, y):
    # Unit controls. The material payload packs normalized values independently.
    q = np.floor(normalize(samples)[...,1:] * 255+.5)/255
    f = (y+.5)%1
    vertical = q.mean((0,2))
    blend = vertical[0] + (vertical[1]-vertical[0])*f[...,None]
    return normalize(blend)


def summary(weights):
    loose = weights[...,2:].sum(axis=-1)
    return dict(nonzeroLoose=int((loose>0).sum()), looseAbove618=int((loose>.618).sum()),
                means=weights.mean((0,1), dtype=np.float64).tolist(),
                dominantCounts=np.bincount(weights.argmax(axis=-1).ravel(),minlength=5).tolist())


def audit(path, folder):
    folder.mkdir(exist_ok=True,parents=True)
    elevation, rgb, ids = sources()
    terrain = cues(elevation,rgb)
    expected = classify(terrain)
    # XZ column centres have no horizontal blending. Read both surrounding Y taps.
    y = (terrain['height']-ORIGIN[1])/PITCH-.5
    b = np.floor(y).astype(int)
    z, x = np.indices(b.shape)
    raw = np.empty_like(expected)
    mask = np.empty_like(expected)
    coarse = np.empty((2,2,2,*expected.shape),dtype=np.float32)
    for i, (_,volume) in enumerate(read_fields(path)):
        low, high = [volume[b+4+d,z,x] for d in (0,1)]
        if not np.array_equal(low,high):
            raise ValueError("Surface outside support")
        coarse[...,i] = root_samples(volume,y)
        raw[...,i] = low
        mask[...,i] = np.floor(low*255+.5)/255
    if not np.allclose(raw,expected,rtol=0,atol=1.e-6):
        raise ValueError("Seed disagrees with Wave 12 calibration")
    weights = normalize(mask)
    centres = regions(weights, terrain)
    vista = filtered_root(coarse,y)
    Image.fromarray(np.uint8(np.clip(vista @ COLORS + .5,0,255))).save(folder/'root-weights.png')
    report = dict(archive=digest(path), source=ids, order=NAMES, colors=COLORS.tolist(),
                  maxSourceError=float(abs(expected-raw).max()), **summary(weights),
                  rootAtSurface=summary(vista), sites=centres)
    for site in centres.values():
        u,v = site['xz']
        site['rootWeights'] = vista[v,u].tolist()
    (folder/'sites.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    sheet(folder,rgb,weights,centres,raw)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    audit(args.seed,args.output)
