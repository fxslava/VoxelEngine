"""Reconstruct the original Mountain profile and a registered full-extent palette.

Run in a leased checkout with verified inputs, Python 3.11+, numpy, scipy,
Pillow, and either pyspng or torchvision (CPU image decoder only).

python -B tools/w17_full_source.py --inputs out/dev/src/editor/inputs.json --output ../full

FullMountain.bin holds 4097 squared little-endian uint32 samples, row +Z,
X fastest. The low 16 bits store Y from -50 m to 250 m. Bits 16 through 23
are secondary substrate mass from the nearest positive cell, clamped at the
outer boundary. FullFamilies.png is a *linear data* image with one RGBA8
texel per cell: primary ID, secondary ID, secondary mass and vegetation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from voxel_masks import HEIGHT, COLOR, L0, ORIGIN
from w17_substrates import NAMES, classify, read_lattice

N = 4096
FINE = L0 / 4
BAND = 1.3


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified(assets, name):
    filename = Path(assets[name]["source"])
    if digest(filename) != assets[name]["oid"]:
        raise ValueError("Unverified source " + name)
    return filename


def elevation(path):
    """Match importMountain.hlsl L0, including negative-edge replication."""
    if path.stat().st_size != 8193*8193*4:
        raise ValueError("Wrong Mountain height dimensions")
    raw = np.memmap(path, mode="r", dtype="<f4", shape=(8193,8193))
    low, high = float(raw.min()), float(raw.max())
    if not np.isfinite([low,high]).all() or low >= high:
        raise ValueError("Invalid terrain range")
    height = np.empty((N+1,N+1),dtype=np.float32)
    cols = np.maximum(0,np.arange(-1,8193))
    for z in range(0,N+1,64):
        rows = cols[2*z:2*z+128]
        window = (raw[np.ix_(rows,cols)]-low)/(high-low)
        height[z:z+64] = window.reshape(-1,2,N+1,2).mean((1,3),dtype=np.float64)*300+ORIGIN[1]
    return height,[low,high]


def albedo(path):
    """Keep all RGB16 bits through linear conversion and green estimation."""
    try:
        import pyspng
        image = pyspng.load(path.read_bytes())
    except ImportError:
        from torchvision.io import read_file, decode_png
        image = decode_png(read_file(str(path))).permute(1,2,0).numpy()
    if image.dtype != np.uint16 or image.shape != (8193,8193,3):
        raise ValueError("Expected Mountain RGB16")
    rgb = np.empty((N,N,3),dtype=np.float32)
    cover = np.empty((N,N),dtype=np.float32)
    curve = ((np.arange(65536,dtype=np.float64)/65535)**2.2).astype(np.float32)
    for z in range(0,N,64):
        linear = curve[image[2*z:2*z+128,:8192]]
        r,g,b = linear.transpose(2,0,1)
        t = np.clip(((g-np.maximum(r,b))/(r+g+b+.01)-.006)/.05,0.,1.)
        cover[z:z+64] = (t*t*(3-2*t)).reshape(64,2,N,2).mean((1,3))
        rgb[z:z+64] = linear.reshape(64,2,N,2,3).mean((1,3))
    return rgb,cover


def down4(grid):
    return grid.reshape(1024,4,1024,4,*grid.shape[2:]).mean((1,3))


def families(rgb, cover, height, archive, anchors, vegetation, report):
    # Classify at the calibrated physical scale first. This preserves the
    # same measured palette and slope thresholds as the private scan presets.
    prior, groups = classify(archive,anchors,vegetation)
    centers = np.asarray([g["linearMean"] for g in groups],np.float32)
    coarse_rgb = down4(rgb)
    report["sourceMeanLinear"] = coarse_rgb.mean((0,1),dtype=np.float64).tolist()
    report["registration"] = dict(
        colorMeanAbs=np.abs(coarse_rgb-archive).mean((0,1),dtype=np.float64).tolist(),
        vegetationMeanAbs=float(np.mean(np.abs(down4(cover)-vegetation))),
        attachmentMaxAbsMetres=float(np.max(np.abs(height[2::4,2::4]-anchors))))
    if report["registration"]["attachmentMaxAbsMetres"] > .0011:
        raise ValueError("Height grid misaligned with original VVC")
    if max(report["registration"]["colorMeanAbs"])>.007 or report["registration"]["vegetationMeanAbs"]>.006:
        raise ValueError("Color grid misaligned with archive")

    # Resolve sub-cell transitions by interpolating class probabilities, not
    # IDs. Relative color evidence comes from the original 2x2 RGB16 footprint.
    # Dense green areas carry no evidence about the rock below them.
    mass = prior[:,:,2]/255.
    axis = (np.arange(N,dtype=np.float32)+.5)/4-.5
    weights = np.stack([np.where(prior[:,:,0]==i,1-mass,0)+np.where(prior[:,:,1]==i,mass,0)
                        for i in range(8)]).astype(np.float32)
    packed = np.empty((N,N,4),np.uint8)
    for z in range(0,N,128):
        section = slice(z,z+128)
        coords = np.meshgrid(axis[section],axis,indexing="ij")
        visible = np.clip((.44-cover[section])/.35,0.,1.)
        color = rgb[section]
        # Reweight adjacent candidates by local color error. The bounded
        # score limits isolated source outliers and preserves regional priors.
        scores = []
        for i, center in enumerate(centers):
            w = nd.map_coordinates(weights[i],coords,order=1,mode="nearest")
            error = np.sum((color-center)**2,axis=2)
            evidence = np.exp(-np.minimum(error/.002,2.5)*visible)
            if i == 7:
                evidence *= np.clip((.50-cover[section])/.18,.025,1.)
            scores.append(w*evidence)
        scores = np.stack(scores,axis=2)
        order = np.argsort(scores,axis=2,kind="stable")
        a,b = order[:,:,7],order[:,:,6]
        primary = np.take_along_axis(scores,a[:,:,None],axis=2)[:,:,0]
        secondary = np.take_along_axis(scores,b[:,:,None],axis=2)[:,:,0]
        f = secondary/(primary+secondary)
        packed[section, :, 0] = a
        packed[section, :, 1] = b
        packed[section, :, 2] = np.rint(f*255)
        packed[section, :, 3] = np.rint(cover[section]*255)
    return packed


def generate(args):
    begin = time.perf_counter()
    assets = json.loads(args.inputs.read_text())["assets"]
    args.output.mkdir(parents=True, exist_ok=True)
    height, raw_range = elevation(verified(assets,HEIGHT))
    report = dict(sourceSHA256={n:assets[n]["oid"] for n in
                              (HEIGHT,COLOR,"assets/scenes/Mountain.Color.L2.vvc","assets/scenes/Mountain.L2.vvm")},
                  origin=ORIGIN, pitch=L0, voxelPitch=FINE, heightRange=raw_range,
                  worldYMetres=[float(height.min()),float(height.max())])
    print("Elevation loaded",report["worldYMetres"],flush=True)
    rgb,vegetation = albedo(verified(assets,COLOR))
    print("Linear colormap and suitability loaded",flush=True)
    archive,anchors = read_lattice(assets,True)
    volume,_ = read_lattice(assets,False)
    packed = families(rgb,vegetation,height,archive,anchors,volume[:,:,0],report)
    print("Registration",report["registration"],flush=True)
    raster = args.output/"FullFamilies.png"
    binary = args.output/"FullMountain.bin"
    words = np.rint((height.astype(np.float64)-ORIGIN[1])*(65535/300)).astype("<u4")
    words |= np.pad(packed[:,:,2],((0,1),(0,1)),mode="edge").astype("<u4")<<16
    words.tofile(binary.with_suffix(".tmp"))
    Image.fromarray(packed).save(raster.with_suffix(".tmp"),format="PNG",compress_level=2)
    if not np.array_equal(np.asarray(Image.open(raster.with_suffix(".tmp"))),packed):
        raise ValueError("Family texture roundtrip failed")
    if not np.array_equal(np.fromfile(binary.with_suffix(".tmp"),dtype="<u4").reshape(words.shape),words):
        raise ValueError("Binary profile roundtrip failed")
    raster.with_suffix(".tmp").replace(raster)
    binary.with_suffix(".tmp").replace(binary)
    report["products"] = {p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in (raster,binary)}
    print("Full source ready",args.output,flush=True)
    report["elapsedSeconds"] = time.perf_counter()-begin
    return height,words,packed,report


def area_and_distribution(h, packed):
    # Two triangles per original L0 square, split along the (+X,0)
    # to (0,+Z) diagonal. The result measures resolved topography, not cliffs
    # hidden between height samples, overhangs, or later edits.
    a,b,c,d = h[:-1,:-1],h[:-1,1:],h[1:,:-1],h[1:,1:]
    tri_a = np.sqrt(L0*L0+(b-a)**2+(c-a)**2)
    tri_d = np.sqrt(L0*L0+(d-b)**2+(d-c)**2)
    area = (L0*.5)*(tri_a+tri_d)
    i,j,w,v = packed.transpose(2,0,1)
    if np.any(i>=8) or np.any(j>=8) or np.any(i==j) or np.any(w>128):
        raise ValueError("Invalid material map")
    primary = np.bincount(i.ravel(),minlength=8)
    if np.any(primary==0):
        raise ValueError("Missing primary palette class")
    u = w.astype(np.float64)/255
    def distribution(mass):
        first = np.bincount(i.ravel(),(mass*(1-u)).ravel(),minlength=8)
        second = np.bincount(j.ravel(),(mass*u).ravel(),minlength=8)
        return first+second
    plan = distribution(L0*L0)
    surface = distribution(area)
    total = area.sum(dtype=np.float64)
    if not np.allclose([plan.sum(),surface.sum()],[4e6,total],rtol=1e-10,atol=.00001):
        raise ValueError("Non-conservative material mass")
    groups = [dict(id=k,name=name,primaryCells=int(primary[k]),
                   mapSquareMetres=plan[k],mapFraction=plan[k]/4e6,
                   surfaceSquareMetres=surface[k],surfaceFraction=surface[k]/total)
              for k,name in enumerate(NAMES)]
    return dict(xzSquareMetres=4e6,triangulatedSurfaceSquareMetres=total,
                normalizedMassSum=surface.sum()/total,meanVegetationSuitability=float(v.mean()/255),
                meanSecondaryMass=float(u.mean()),groups=groups)


def proxy(surface, step):
    """Bilinear reconstruction of the quantized stride-k proxy at L0 vertices."""
    grid = surface[::step,::step]
    result = np.empty_like(surface)
    for z in range(step):
        for x in range(step):
            v,u = z/step,x/step
            result[z:N:step,x:N:step] = (
                (1-v)*((1-u)*grid[:-1,:-1]+u*grid[:-1,1:])+
                v*((1-u)*grid[1:,:-1]+u*grid[1:,1:]))
        result[z:N:step,-1] = (1-z/step)*grid[:-1,-1]+z/step*grid[1:,-1]
        result[-1,z:N:step] = (1-z/step)*grid[-1,:-1]+z/step*grid[-1,1:]
    result[-1,-1] = grid[-1,-1]
    return result


def errors(a,b):
    delta = np.abs(a-b)
    return dict(count=delta.size,meanAbsoluteMetres=delta.mean(dtype=np.float64),
                rmsMetres=np.sqrt(np.mean(delta**2,dtype=np.float64)),maxMetres=float(delta.max()),
                p99Metres=float(np.percentile(delta,99)),
                outsideBandCount=int(np.count_nonzero(delta>=BAND)))


def filtered_band(surface,y,vertex=False,coarse=None,rescue=None):
    """Eight-tap trilinear lookup of the frozen finite band on a 4× finer lattice.

    Query locations are L0 cell centers or vertices. Both lie exactly halfway
    between adjacent fine XZ cell centers. For vertices on the edge the
    nearest fine cell center is replicated. Y taps use the signed -50 m grid.
    """
    stats = dict(samples=int(y.size),minimum=1.,zeroCount=0,partialCount=0)
    mass = 0.
    for start in range(0,y.shape[0],128):
        q = y[start:start+128]
        t = (q-ORIGIN[1])/FINE-.5
        fraction = t-np.floor(t)
        low = (np.floor(t)+.5)*FINE+ORIGIN[1]
        result = np.zeros_like(q)
        for iz in range(2):
            for ix in range(2):
                if vertex:
                    # Interpolate towards the neighbouring corners at a 1/8
                    # cell offset. Clamp missing exterior taps onto the nearest
                    # interior sample, not the zero-filled outside of the map.
                    z = np.arange(start,start+len(q))
                    x = np.arange(N+1)
                    nz = z+np.where(z==0,1,np.where(z==N,-1,2*iz-1))
                    nx = x+np.where(x==0,1,np.where(x==N,-1,2*ix-1))
                    def interpolate(grid):
                        return ((grid[np.ix_(z,x)]*49 + grid[np.ix_(z,nx)]*7 +
                                 grid[np.ix_(nz,x)]*7 + grid[np.ix_(nz,nx)])/64)
                    if rescue is not None:
                        # A shared vertex can have four different owners. Each
                        # XZ tap belongs to the leaf containing its cell center.
                        selected = rescue[np.ix_((z+nz)//8,(x+nx)//8)]
                else:
                    v,u = (3+2*iz)/8,(3+2*ix)/8
                    def interpolate(grid):
                        region = grid[start:start+len(q)+1]
                        return ((1-v)*((1-u)*region[:-1,:-1]+u*region[:-1,1:])+
                                v*((1-u)*region[1:,:-1]+u*region[1:,1:]))
                    if rescue is not None:
                        selected = rescue[np.ix_(np.arange(start,start+len(q))//4,np.arange(N)//4)]
                anchor = interpolate(surface)
                if rescue is not None:
                    anchor = np.where(selected,anchor,interpolate(coarse))
                first = np.clip((BAND-np.abs(low-anchor))/FINE,0.,1.)
                second = np.clip((BAND-np.abs(low+FINE-anchor))/FINE,0.,1.)
                result += .25*(first+(second-first)*fraction)
        stats["zeroCount"] += int(np.count_nonzero(result<=0))
        stats["partialCount"] += int(np.count_nonzero((result>0)&(result<.999999)))
        stats["minimum"] = min(stats["minimum"],float(result.min()))
        mass += np.sum(result,dtype=np.float64)
    stats["mean"] = mass/y.size
    stats["supportedFraction"] = 1-stats["zeroCount"]/y.size
    stats["opaqueFraction"] = 1-(stats["zeroCount"]+stats["partialCount"])/y.size
    return stats


def midpoints(grid):
    return .25*(grid[:-1,:-1]+grid[:-1,1:]+grid[1:,:-1]+grid[1:,1:])


def sparse(height,decoded,coarse):
    """Qualify the distant GPU profile on CPU, with the near window disabled."""
    threshold = .50
    errors = np.abs(decoded-coarse)
    side = N//4
    peak = np.zeros((side,side),dtype=np.float32)
    for z in range(5):
        for x in range(5):
            np.maximum(peak,errors[z:N+z:4,x:N+x:4],out=peak)
    rescue = peak>threshold
    count = int(rescue.sum())
    words = 12+(side+1)**2+side**2+count*25+513**2
    return dict(thresholdMetres=threshold,leafCount=side**2,correctedCount=count,
                correctedFraction=count/side**2,gridBytesIncludingNearWindow=words*4,
                maxRetainedProxyErrorMetres=float(peak[~rescue].max(initial=0)),
                vertices=filtered_band(decoded,height,True,coarse,rescue),
                centers=filtered_band(decoded,midpoints(height),False,coarse,rescue))


def qualify(height,words,packed,report):
    decoded = (words&65535).astype(np.float32)*(300./65535)+ORIGIN[1]
    if np.any(words>>24) or not np.array_equal(words>>16,np.pad(packed[:,:,2],((0,1),(0,1)),mode="edge")):
        raise ValueError("Profile packing error")
    report["distribution"] = area_and_distribution(height,packed)
    report["band"] = dict(below=BAND,above=BAND,feather=FINE,
                          vertices=filtered_band(decoded,height,vertex=True),
                          centers=filtered_band(decoded,midpoints(height)))
    report["quantization"] = errors(decoded,height)
    report["proxy"] = {}
    for stride in (2,4):
        coarse = proxy(decoded,stride)
        if stride == 4:
            report["sparse"] = sparse(height,decoded,coarse)
        report["proxy"][stride] = dict(pitchMetres=stride*L0,
            vertexError=errors(coarse,height),centerError=errors(midpoints(coarse),midpoints(height)),
            fineBandAtProxyCenters=filtered_band(decoded,midpoints(coarse)),
            proxyBandAtFineCenters=filtered_band(coarse,midpoints(height)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,default=Path("out/dev/src/editor/inputs.json"))
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    height,words,packed,report = generate(args)
    qualify(height,words,packed,report)
    text = json.dumps(report,indent=2,allow_nan=False)
    (args.output/"FullMountain.json").write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    main()
