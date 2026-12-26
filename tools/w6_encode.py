"""Encode registered Mountain sources into W6F1. No GPU or runtime textures."""
import argparse
import hashlib
import json
from pathlib import Path
import math
import numpy as np
from numba import njit
from PIL import Image
from torchvision.io import read_file, decode_png
from w6_palette import oklab, distances
from w6_source import fingerprint

SIDE = 8193


def read_rgb(path):
    # Explicitly retain the 16-bit input for color residuals and normal directions.
    img = decode_png(read_file(str(path))).numpy()
    if img.shape != (3,SIDE,SIDE) or img.dtype != np.uint16:
        raise ValueError(f"{path} expected 8193² RGB16")
    return img.transpose(1,2,0)


@njit
def histogram(rgb):
    used = np.zeros(1<<24, dtype=np.uint8)
    for row in rgb:
        for r,g,b in row:
            used[((r>>8)<<16)|((g>>8)<<8)|(b>>8)] = 1
    return used


def assignments(rgb, palette):
    # Classify the exact histogram the palette was fitted against.
    lut = histogram(rgb)
    bins = np.flatnonzero(lut)
    codes = (bins[:,None]>>np.array([16,8,0])) & 255
    lab = oklab((codes/255.)**2.2)
    labels = distances(lab,oklab(palette[:7])).argmin(axis=1)
    labels[codes[:,2]>codes[:,0]] = 7
    lut[bins] = labels
    return lut


@njit
def gather(rgb, normal, lut, linear):
    # Area filter each Voronoi support on the 3 lattices independently.
    out = np.zeros((3,129,129,16),dtype=np.float64)
    for z in range(SIDE):
        for x in range(SIDE):
            r,g,b = rgb[z,x]
            label = lut[((r>>8)<<16)|((g>>8)<<8)|(b>>8)]
            nx = normal[z,x,0]/32767.5-1
            ny = normal[z,x,2]/32767.5-1
            nz = 1-normal[z,x,1]/32767.5
            inv = 1/math.sqrt(max(1.e-10,nx*nx+ny*ny+nz*nz))
            for i in range(3):
                half = 32<<i
                a = out[i,(z+half)>>(6+i),(x+half)>>(6+i)]
                a[label] += 1
                a[8] += linear[r]
                a[9] += linear[g]
                a[10] += linear[b]
                a[11] += nx*inv
                a[12] += ny*inv
                a[13] += nz*inv
                a[14] += 1
    return out


def encode(block, palette, height, lod):
    n = (4096>>lod)+1
    a = block[:n,:n,:]/block[:n,:n,14:15]
    field = np.zeros((n,n,32))
    field[:,:,:8] = a[:,:,:8]
    # Preserve the measured mean offset from the assigned palette in linear light.
    mixture = a[:,:,:8]@palette
    color = mixture+.88*(a[:,:,8:11]-mixture)
    # Counter the contrast loss of runtime bilinear filtering. Clamp to local means.
    p = np.pad(color, ((1,1),(1,1),(0,0)),mode="edge")
    adj = np.stack((p[:-2,1:-1],p[2:,1:-1],p[1:-1,:-2],p[1:-1,2:]))
    sharpen = color+.36*(color-adj.mean(axis=0))
    field[:,:,8:11] = np.clip(sharpen,np.minimum(color,adj.min(axis=0)),np.maximum(color,adj.max(axis=0)))
    # Match the Wave 4 importer taps. The extra endpoint uses the final raw samples.
    j = np.arange(n)<<(lod+1)
    k = np.maximum(0,j-1)
    elev = sum(height[np.ix_(u,v)].astype(np.float64) for u in (j,k) for v in (j,k))*.25
    field[:,:,15] = (elev-height.min())/(height.max()-height.min())*300-50
    length = np.linalg.norm(a[:,:,11:14],axis=2)
    field[:,:,16:19] = a[:,:,11:14]/length[:,:,None]
    up = np.clip(field[:,:,17],0,1)
    rough = np.clip(np.sqrt(np.maximum(0,1-length))*2,0,1)
    grass = a[:,:,:3].sum(axis=2)*np.clip((up-.61)/.28,0,1)
    snow = a[:,:,7]*np.clip((field[:,:,15]-120)/55,0,1)*np.clip(up*1.35,0,1)
    field[:,:,19] = grass
    field[:,:,20] = snow
    field[:,:,11] = .66+.18*rough+.11*grass-.14*snow
    field[:,:,12] = 0  # dielectric
    field[:,:,13] = (.15+.45*(1-up)+.18*a[:,:,6])*(1-grass)*(1-snow)
    field[:,:,14] = .16+.54*rough+.15*(1-up)
    return field.astype("<f2")


@njit
def quality(rgb, field, step):
    sq, absolute, rare, count, tp, predicted = 0.,0.,0.,0,0,0
    for z in range(SIDE):
        v = min(z//step,field.shape[0]-2)
        t = z/step-v
        for x in range(SIDE):
            u = min(x//step,field.shape[1]-2)
            f = x/step-u
            cool = (rgb[z,x,2]>>8)>(rgb[z,x,0]>>8)
            count += cool
            red = 0.
            for c in range(3):
                a = field[v,u,8+c]*(1-f)+field[v,u+1,8+c]*f
                b = field[v+1,u,8+c]*(1-f)+field[v+1,u+1,8+c]*f
                value = ((1-t)*a+t*b)**(1/2.2)
                if c==0:
                    red = value
                if c==2:
                    predicted += value>red
                    tp += cool and value>red
                e = value-rgb[z,x,c]/65535.
                sq += e*e
                absolute += abs(e)
                if cool:
                    rare += abs(e)
    return absolute*255/rgb.size, -10*math.log10(sq/rgb.size), rare*255/(3*count), tp/count, tp/max(predicted,1)


def preview(out, field, lod):
    def save(name, rgb, mode):
        img = Image.fromarray(np.rint(np.clip(rgb,0,1)*255).astype("u1"))
        img.resize((1032,1032),mode).save(out/f"{name}-LOD{lod}.png")
    labels = np.array([[.15,.42,.09],[.29,.57,.13],[.50,.72,.28],[.77,.71,.43],
                       [.87,.55,.24],[.75,.29,.12],[.52,.11,.08],[.23,.62,1.]])
    save("weights",field[:,:,:8]@labels,Image.Resampling.NEAREST)
    save("parameters",field[:,:,[11,13,14]],Image.Resampling.NEAREST)
    save("biomes",field[:,:,[13,19,20]],Image.Resampling.NEAREST)
    save("normal",field[:,:,16:19]*.5+.5,Image.Resampling.NEAREST)
    q = np.arange(1025)*(field.shape[0]-1)/1024
    i = np.minimum(q.astype(int),field.shape[0]-2)
    t = (q-i)[:,None]
    plane = field[:,i,8:11]*(1-t)+field[:,i+1,8:11]*t
    rgb = plane[i]*(1-t[:,None])+plane[i+1]*t[:,None]
    save("reconstruction",rgb**(1/2.2),Image.Resampling.BILINEAR)


def main(assets,palette_path,out):
    out.mkdir(exist_ok=True,parents=True)
    names = ["Mountain_Albedo.png","Mountain_Norm.png","mountain.r32"]
    report = dict(sources={name:fingerprint(assets/name) for name in names},levels={})
    pal = np.asarray(json.loads(palette_path.read_text()),dtype="<f4")
    if pal.shape!=(8,3) or not np.all((pal>=0)&(pal<=1)):
        raise ValueError("Invalid palette")
    height = np.memmap(assets/names[2],dtype="<f4",mode="r",shape=(SIDE,SIDE))
    rgb = read_rgb(assets/names[0])
    normals = read_rgb(assets/names[1])
    print("Decoded both RGB16 maps",flush=True)
    accum = gather(rgb,normals,assignments(rgb,pal),(np.arange(65536)/65535.)**2.2)
    path = out/"Mountain.w6f"
    encoded = b"W6F1"+pal.tobytes()
    for i, block in enumerate(accum):
        encoded += encode(block,pal,height,i+5).tobytes()
    if not path.exists() or path.read_bytes()!=encoded:
        path.write_bytes(encoded)
    print("Encoded",path,len(encoded),flush=True)
    report.update(bytes=len(encoded),sha256=hashlib.sha256(encoded).hexdigest())
    with path.open("rb") as f:
        if f.read(100)!=encoded[:100]:
            raise ValueError("Header mismatch")
        for lod in (5,6,7):
            n=(4096>>lod)+1
            field=np.fromfile(f,dtype="<f2",count=n*n*32).reshape(n,n,32).astype("f4")
            if not (np.isfinite(field).all() and np.max(abs(field[:,:,:8].sum(axis=2)-1))<.001
                    and np.max(abs(np.linalg.norm(field[:,:,16:19],axis=2)-1))<.001
                    and not field[:,:,21:].any() and np.max(field[:,:,7])>.1):
                raise ValueError("Invalid latent data")
            names = ("maeRGB8","psnrDB","summitMAE8","summitRecall","summitPrecision")
            measurement = dict(zip(names,quality(rgb,field,2<<lod)))
            # Mirror Atlas::vectorAt's palette mixing and FP16 requantization.
            mixture = np.zeros_like(field[:,:,8:11])
            for i in range(8):
                mixture += field[:,:,i:i+1]*pal[i]
            field[:,:,8:11] = (.32*mixture+.68*field[:,:,8:11]).astype("<f2")
            measurement["provider"] = dict(zip(names,quality(rgb,field,2<<lod)))
            preview(out,field,lod)
            measurement.update(nodes=n*n,bytes=n*n*64,samples=SIDE*SIDE,
                               maxSummitWeight=float(field[:,:,7].max()))
            report["levels"][lod]=measurement
            print(lod,measurement,flush=True)
        if f.read():
            raise ValueError("Trailing payload")
    (out/"quality.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets",type=Path)
    parser.add_argument("palette",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    main(args.assets,args.palette,args.out)
