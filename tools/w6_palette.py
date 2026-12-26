"""Build the W6F1 eight-color linear palette from Mountain_Albedo.png."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def oklab(rgb):
    """Linear RGB with sRGB primaries to OKLab, D65."""
    lms = rgb @ np.array([[.4122214708,.5363325363,.0514459929],
                          [.2119034982,.6806995451,.1073969566],
                          [.0883024619,.2817188376,.6299787005]]).T
    return np.cbrt(lms) @ np.array([[.2104542553,.7936177850,-.0040720468],
                                   [1.9779984951,-2.4285922050,.4505937099],
                                   [.0259040371,.7827717662,-.8086757660]]).T


def distances(samples, centers):
    return ((samples[:, None] - np.array(centers)[None])**2).sum(axis=2)


def cluster(rgb, counts):
    lab = oklab(rgb)
    # Reserve one slot for the uncommon cool summit. Downweight very frequent
    # bins slightly for the other seven to protect the darkest green ravines.
    cool = rgb[:, 2] > rgb[:, 0]
    if counts[cool].sum() / counts.sum() < .001:
        raise ValueError("Missing summit colors")
    weights = counts.astype(float)**.83
    centers = [lab[counts.argmax()]]
    for _ in range(6):
        d2 = distances(lab, centers).min(axis=1)
        centers.append(lab[np.argmax(d2 * np.sqrt(weights) * ~cool)])
    centers.append(np.average(lab[cool], axis=0, weights=counts[cool]))
    for _ in range(100):
        previous = np.array(centers)
        labels = distances(lab, centers[:7]).argmin(axis=1)
        labels[cool] = 7
        centers = [np.average(lab[labels == i], axis=0, weights=weights[labels == i])
                   for i in range(8)]
        if np.max(abs(previous - centers)) < 1e-8:
            break
    # Store means in linear light and report unconstrained nearest-centre error.
    palette = np.array([np.average(rgb[labels == i], axis=0, weights=counts[labels == i])
                        for i in range(8)])
    palette[:7] = palette[:7][oklab(palette[:7])[:, 0].argsort()]
    err = np.sqrt(distances(lab, oklab(palette)))
    membership = err.argmin(axis=1)
    coverage = np.bincount(membership, weights=counts, minlength=8) / counts.sum()
    return palette, dict(nearestCoverage=coverage.tolist(),
                         summitFraction=float(counts[cool].sum()/counts.sum()),
                         summitRecall=float(counts[cool & (membership == 7)].sum()/counts[cool].sum()),
                         meanOKLabDistance=float(np.average(err.min(axis=1), weights=counts)),
                         summitMeanOKLabDistance=float(np.average(err[cool].min(axis=1), weights=counts[cool])))


def render(out, palette, stats):
    image = Image.new("RGB", (1320, 530), "#161c20")
    draw = ImageDraw.Draw(image)
    def font(n):
        try:
            return ImageFont.truetype("segoeui.ttf", n)
        except OSError:
            return ImageFont.load_default(size=n)
    draw.text((40, 22), "Mountain   /   Albedo palette", "#f7f4ed", font=font(36))
    draw.text((40, 86), "OKLab clustering   ·   Full-map coverage by nearest color   ·   Gamma 2.2 preview",
              "#b8c2c5", font=font(21))
    for k, (rgb, share) in enumerate(zip(palette, stats["nearestCoverage"])):
        x = 40 + k*156
        color = "#%02X%02X%02X" % tuple(np.rint(rgb**(1/2.2) * 255).astype(int))
        draw.rectangle((x,141,x+147,349), fill=color)
        draw.text((x+12,154), f"{k:02d}", "#faf8f0", font=font(20))
        draw.text((x,365), color, "#faf8f0", font=font(23))
        draw.text((x,402), f"{share:.2%}", "#b8c2c5", font=font(20))
    draw.text((40, 471), "Slot 07 preserves the rare blue summit region.", "#b8c2c5", font=font(21))
    image.save(out / "palette.png")


def main(source, out):
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != "56af89f469b07776b7ca39463a825533a06749657c3cc1e8e06af550d8a2bd88":
        raise ValueError("Expected the original Mountain albedo LFS object")
    with Image.open(source) as image:
        histogram = sorted(image.getcolors(maxcolors=300000))
    counts = np.array([n for n, _ in histogram], dtype=np.int64)
    encoded = np.array([c for _, c in histogram], dtype=float) / 255
    linear = encoded**2.2
    alternative = np.where(encoded <= .04045, encoded/12.92, ((encoded+.055)/1.055)**2.4)
    palette, stats = cluster(linear, counts)
    stats.update(sha256=digest, samples=int(counts.sum()), histogramBins=len(counts),
                 input="RGB16, upper eight bits per channel for full spatial histogram",
                 transfer="Legacy voxel_shell.hlsl pow(color,2.2), sRGB primaries",
                 linearMAEvsIEC61966=float(np.average(abs(linear-alternative).mean(axis=1), weights=counts)),
                 clustering="OKLab Lloyd, count^0.83, reserved B>R summit, linear means weighted by pixel count")
    out.mkdir(parents=True, exist_ok=True)
    (out / "palette.json").write_text(json.dumps(palette.tolist(), allow_nan=False, indent=2))
    (out / "analysis.json").write_text(json.dumps(stats, allow_nan=False, indent=2))
    render(out, palette, stats)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("albedo", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.albedo, args.output)
