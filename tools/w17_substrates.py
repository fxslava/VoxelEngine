"""Build a private Mountain substrate palette from preverified local assets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from w9_fidelity import decode, read_dataset

NAMES = ["LightRock", "DarkRock", "Sandstone", "Weathered", "RedRock", "DrySoil", "Scree", "Moss"]
LUMA = np.array([.2126, .7152, .0722], np.float32)


def read_lattice(assets, color):
    """Recover one value per XZ column, so cliff height cannot bias the palette."""
    name = "assets/scenes/Mountain.Color.L2.vvc" if color else "assets/scenes/Mountain.L2.vvm"
    path = Path(assets[name]["source"])
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != assets[name]["oid"]:
            raise ValueError("Changed mapped input " + name)
    layout, keys, pages = read_dataset(path, 1, b"VVC1" if color else b"VVM1")
    if layout[:7] != ((b"VVC1" if color else b"VVM1"), 2, 1, -1000., -50., -1000., 1.953125):
        raise ValueError(f"Unexpected lattice {layout}")
    result = np.zeros((1024, 1024, 3 if color else 1), np.float32)
    height = np.zeros((1024, 1024), np.float32)
    count = np.zeros((1024, 1024), np.float32)
    for j in range(0, len(keys), 2048):
        block = pages[j:j+2048]
        i, c = np.nonzero((block["support"][:, None] >> np.arange(64, dtype=np.uint64)) & 1)
        x, y, z, _ = keys[i+j].T
        x = 4*x+c%4
        z = 4*z+(c//4)%4
        p = decode(block["pixels"]).reshape(-1, 64, 4)[i, c]
        rgb = p[:, :result.shape[2]].astype(np.float32)/255
        np.add.at(result, (z, x), rgb)
        np.add.at(count, (z, x), 1)
        np.add.at(height, (z, x), (4*y + block["height"][i, c%16]/1024)*layout[6]+layout[4])
    if color and not np.all(count):
        raise ValueError("Missing color columns")
    return result / np.maximum(1, count[:, :, None]), height / np.maximum(1, count)


def classify(rgb, height, vegetation):
    # Work in the archive's linear-light space. Compute a spatially smoothed
    # color estimate from nearby low-vegetation columns under heavy cover.
    slope = np.hypot(*np.gradient(height, 1.953125))
    relief = np.abs(height - nd.gaussian_filter(height, 2))
    blur = lambda a, sigma: nd.gaussian_filter(a, sigma=sigma, mode="nearest")
    visible = vegetation < .08
    fall = visible & (slope < .22)
    prior = np.mean(rgb[fall], axis=0, dtype=np.float64).astype(np.float32)
    support = blur(visible.astype(np.float32), 8)
    local = np.stack([(blur(c*visible, 8) + prior[i]*.06)/(support+.06)
                      for i,c in enumerate(rgb.transpose(2,0,1))], -1)
    obscured = np.clip((vegetation-.14)/.30, 0, 1)[:, :, None]
    substrate = rgb + (local-rgb)*obscured
    r, g, b = nd.gaussian_filter(substrate, (.9,.9,0)).transpose(2,0,1)
    luma = .2126*r + .7152*g + .0722*b
    steep = np.minimum(1.2, blur(slope,.9))
    texture = np.minimum(.65, blur(relief,1.2))
    # Seed material classes by measurable source traits. The source does
    # not label rock type, so these are appearance families, not mineral IDs.
    seeds = [
        visible & (luma>.148) & (steep>.5),
        visible & (luma<.12) & (steep>.30) & (r-b>.035),
        visible & (r-b>.066) & (r-g<.03) & (steep>.28),
        visible & (r-b<.028) & (steep>.28),
        visible & (r-g>.031) & (r-b>.072),
        fall & (texture<.23),
        visible & (texture>.35) & (steep<.56),
        (vegetation>.16) & (vegetation<.36) & (rgb[:,:,1]>rgb[:,:,0]) & (steep<.20),
    ]
    features = [luma/.018, (r-g)/.012, (r-b)/.023, steep/.39, texture/.25]
    means = [np.mean(rgb[mask], axis=0,dtype=np.float64) for mask in seeds]
    if min(m.sum() for m in seeds)<256:
        raise ValueError(f"Insufficient representative support: {[m.sum() for m in seeds]}")
    scores = []
    for i, mask in enumerate(seeds):
        distance = sum((f-f[mask].mean())**2 for f in features)
        if i == 7:
            # Only lightly vegetated transitions are evidence for green soil.
            # Dense vegetation is never itself treated as albedo.
            distance += 9*np.clip((vegetation-.33)/.13,0,1)**2
            distance += 4*np.clip((.14-vegetation)/.1,0,1)**2
        if i==5:
            distance *= np.where(vegetation>.45,.38,1.)
        scores.append(blur(np.exp(-.60*distance),.85))
    scores = np.stack(scores,axis=-1)
    order = np.argsort(scores, axis=-1)
    a,b = order[:,:,-1],order[:,:,-2]
    best, runner = [np.take_along_axis(scores,i[:,:,None],axis=2)[:,:,0] for i in (a,b)]
    fraction = runner/np.maximum(1e-30,best+runner)
    packed = np.stack([a,b,np.rint(fraction*255),np.rint(vegetation*255)],axis=2).astype(np.uint8)
    details = []
    for i, mask in enumerate(seeds):
        z, x = np.nonzero(mask)
        center = means[i]
        error = np.linalg.norm(rgb[z,x]-center, axis=1)
        k = np.argmin(error)
        details.append(dict(id=i, name=NAMES[i], measuredColumns=len(z),
                            primaryColumns=int((a==i).sum()),
                            representativeMetres=[(float(x[k])+.5)*1.953125-1000,
                                                   float(height[z[k],x[k]]),
                                                   (float(z[k])+.5)*1.953125-1000],
                            linearMean=center.tolist(),
                            vegetation=float(vegetation[mask].mean()),
                            slope=float(slope[mask].mean())))
    return packed, details


def write_map(out, rgb, height, vegetation):
    packed, details = classify(rgb,height,vegetation)
    (out/"families.rgba").write_bytes(packed.tobytes())
    Image.fromarray(packed).save(out/"families.png")
    if not np.array_equal(np.asarray(Image.open(out/"families.png")),packed):
        raise ValueError("Family map roundtrip failed")
    report = dict(pitchMetres=1.953125, originXZ=[-1000,-1000], shape=[1024,1024],
                  vegetationAbove44=int((vegetation>=.44).sum()),families=details)
    (out/"groups.json").write_text(json.dumps(report,indent=2))
    return details


EXAMPLES = Path(__file__).resolve().parents[1]/"src/graph/examples"
# Source, characteristic middle scale in m, normal strength, roughness bias.
STYLES = [
    ("Rock", 3.81, .87, .03), ("Rock", 2.27, 1.11, -.06),
    ("Rock", 4.23, .79, .06), ("Rock", 2.91, .86, .10),
    ("Rock", 3.13, 1.02, .03), ("Soil", 1.97, .73, .08),
    ("Rock", .91, 1.37, .02), ("Soil", 1.41, .82, -.09),
]


def scan(assets, name):
    pbr = json.loads((EXAMPLES/f"{name}.isopbr").read_text())
    item = assets[f"assets/materials/{pbr['baseColor']}"]
    path = Path(item["source"])
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != item["oid"]:
            raise ValueError("Source hash mismatch " + pbr["baseColor"])
    with Image.open(path) as image:
        data = np.asarray(image.convert("RGB"),dtype=np.float64)/255
    linear = np.where(data <= .04045, data/12.92, ((data+.055)/1.055)**2.4)
    return linear.reshape(-1,3), item["oid"]


def graph(entry):
    base = json.loads((EXAMPLES/"Mountain.isograph").read_text())
    index = entry["id"]
    _, size, amplitude, roughness = STYLES[index]
    # One reusable three-scale material, still evaluated through the original
    # projections, height-priority scales and the deterministic variation node.
    # No mask is required just to inspect the color of an isolated preset.
    keep = {"variation", "Soil", "Soil0", "Soil1", "Soil2", "out"}
    base["id"] = "mountain-substrate-v1-" + entry["name"].lower()
    base["nodes"] = [n for n in base["nodes"] if n["id"] in keep]
    base["edges"] = [e for e in base["edges"] if e["from"] in keep and e["to"] in keep]
    base["edges"].append({"from":"Soil","output":"result","to":"out","input":"m"})
    for n in base["nodes"]:
        if n["type"] != "Material.Triplanar":
            continue
        i = int(n["id"][-1])
        n["textures"] = {k:entry["asset"] + "#" + k for k in ("pigment", "relief", "arm")}
        n["values"].update(metres=round(size*(.293, 1., 3.487)[i], 5), tint=entry["tint"],
                           intensity=round(amplitude*(.74,1.,.37)[i],4),
                           rotation=(13,72,-31)[i]+17*index, roughnessBias=roughness)
    return base


SURFACES = "tj0leczn ul0iccwew rmsieep0 shfsaida td0macdn vbnldgvn vicpbao vcjmaixs".split()


def presets(out, assets, groups, source=None):
    folder = out/"materials"
    folder.mkdir(exist_ok=True)
    scans = {} if source else {name:scan(assets,name) for name in ("Soil","Rock")}
    result, report = [], []
    for group in groups:
        i, name = group["id"],group["name"]
        src, width, _, _ = STYLES[i]
        if source:
            from w17_private_surfaces import prepare
            pixels, sha = prepare(source,SURFACES[i],folder/"Scans",name,width)
            src = "Scans/"+name
        else:
            pixels, sha = scans[src]
        linear_mean = pixels.mean(axis=0)
        target = np.array(group["linearMean"])
        # Multiplication preserves relative scan detail, unlike an additive
        # color wash. Check clipping and residual after the output clamp.
        gain = target/linear_mean
        tuned = pixels*gain
        bounded = np.clip(tuned, 0, 1)
        achieved = bounded.mean(axis=0)
        clipped = float(np.mean((tuned>1).any(axis=1)))
        if clipped > .002 or np.abs(achieved-target).max() > .0005:
            raise ValueError("Excessive clipping for " + name)
        entry = dict(id=i,name=name,asset=f"assets/materials/{src}.isopbr",
                     tint=np.round(gain,7).tolist(),metres=width)
        result.append(entry)
        report.append(dict(**entry, sourceSHA256=sha, sourceLinear=linear_mean.tolist(),
                           targetLinear=target.tolist(), achievedLinear=achieved.tolist(),
                           clippedFraction=clipped,
                           sourceRelativeContrast=(pixels.std(axis=0)/linear_mean).tolist(),
                           calibratedRelativeContrast=(bounded.std(axis=0)/achieved).tolist()))
        (folder/f"{name}.isograph").write_text(json.dumps(graph(entry),indent=2)+"\n")
    (out/"palette.json").write_text(json.dumps(result,indent=2)+"\n")
    (out/"calibration.json").write_text(json.dumps(report,indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,default=Path("out/dev/src/editor/inputs.json"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--surfaces",type=Path,help="Local Megascans/Surfaces library")
    parser.add_argument("--sdk",type=Path,help="UE editor SDK compression DLL")
    args = parser.parse_args()
    if bool(args.surfaces) != bool(args.sdk):
        parser.error("Supply both --surfaces and --sdk for private library preparation")
    source = None
    if args.surfaces:
        from w17_private_surfaces import Source
        source = Source(args.surfaces,args.sdk)
    assets = json.loads(args.inputs.read_text())["assets"]
    rgb, height = read_lattice(assets,True)
    vegetation = read_lattice(assets,False)[0][:,:,0]
    args.output.mkdir(exist_ok=True,parents=True)
    groups = write_map(args.output,rgb,height,vegetation)
    presets(args.output,assets,groups,source)
    print(f"Prepared {len(groups)} families for {vegetation.size} Mountain columns in {args.output}")


if __name__ == "__main__":
    main()
