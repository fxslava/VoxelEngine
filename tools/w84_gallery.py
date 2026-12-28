"""Build an offline wipe gallery from reports/<side>/<case>/frame-<n>.png.

Example: py -3.12 tools/w84_gallery.py REPORTS --pair Base Candidate --pair CineBase CineCandidate
Requires Pillow >= 10.3. Scene PNGs stay in place. Depth traces use raw little-endian D32.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import quote

from PIL import Image, ImageChops, ImageMath


def rgb(path):
    with Image.open(path) as src:
        return src.convert("RGB")


def total(im):
    return sum((i % 256)*n for i, n in enumerate(im.histogram()))


def mask(im):
    r, g, b = im.split()
    return ImageChops.lighter(r, ImageChops.lighter(g, b)).point([0]+[255]*255)


def delta_pair(a, b, old_a, old_b):
    # Signed changes of opposite polarity differ by up to 510 codes.
    # Split the sum into two 8-bit planes before clipping the displayed image.
    planes, amount = [], 0
    for p, q, r, s in zip(a.split(), b.split(), old_a.split(), old_b.split()):
        d = ImageMath.lambda_eval(lambda x: abs((x["p"]-x["r"])-(x["q"]-x["s"])), p=p, q=q, r=r, s=s)
        low = d.convert("L")
        amount += total(low)
        if d.getextrema()[1] > 255:
            amount += total(ImageMath.lambda_eval(lambda x: x["d"]-255, d=d).convert("L"))
        planes.append(low)
    return amount/(3*a.width*a.height), Image.merge("RGB", planes)


def depth(path, size):
    raw = path.read_bytes()
    if len(raw) != 4*size[0]*size[1]:
        raise ValueError(f"{path}: depth length disagrees with scene dimensions")
    bits = Image.frombytes("I", size, raw, "raw", "I;32S")
    lo, hi = bits.getextrema()
    if lo < 0 or hi > 0x3f800000:
        raise ValueError(f"{path}: invalid D32, expected positive zero through 1")
    covered = ImageMath.lambda_eval(lambda x: (x["p"] != 0x3f800000)*255, p=bits).convert("L")
    return bits, covered, Image.frombytes("F", size, raw, "raw", "F;32F")


def depth_compare(a, b, size):
    pa, pb = (p.with_suffix(".png.depth") for p in (a, b))
    if not pa.exists() or not pb.exists():
        return {}, None
    da, ma, za = depth(pa, size)
    db, mb, zb = depth(pb, size)
    ndiff = ImageMath.lambda_eval(lambda x: (x["a"] != x["b"])*255, a=da, b=db).convert("L")
    lost, gained = ImageChops.subtract(ma, mb), ImageChops.subtract(mb, ma)
    visible = ImageChops.darker(ma, mb)
    changed = ImageChops.darker(ndiff, visible)
    abs_z = ImageMath.lambda_eval(lambda x: abs(x["a"]-x["b"]), a=za, b=zb)
    peak = Image.composite(abs_z, Image.new("F", size), visible).getextrema()[1]
    result = dict(depthDifferent=ndiff.histogram()[255], coveredA=ma.histogram()[255],
                  coveredB=mb.histogram()[255], lost=lost.histogram()[255],
                  gained=gained.histogram()[255], shared=visible.histogram()[255],
                  changedVisible=changed.histogram()[255], peakVisibleZ=peak if visible.getbbox() else None)
    if result["depthDifferent"] != result["lost"]+result["gained"]+result["changedVisible"]:
        raise ValueError("Inconsistent D32 mask partition")
    visual = Image.new("RGB", size, "#101820")
    for color, layer in (("#e6bc61", changed), ("#ff5470", lost), ("#54def6", gained)):
        visual.paste(color, mask=layer)
    return result, visual


def receipt(path):
    src = path/"run.json"
    if not src.is_file():
        return None
    meta = json.loads(src.read_text(encoding="utf-8-sig"))
    command = meta.get("command", [])
    if not isinstance(command, list):
        return None
    camera = {key:meta.get(key) for key in ("terrainRevision","profile","scene")}
    for flag, n in (("--headless-camera", 3), ("--headless-size", 2), ("--headless-pitch", 1),
                    ("--headless-yaw", 1), ("--headless-pivot", 1), ("--scene", 1)):
        if flag in command:
            index = command.index(flag)+1
            camera[flag] = command[index:index+n]
    for flag in ("--exercise-clay","--exercise-sculpt-live","--stationary-sculpt","--sculpt-start"):
        if flag in command:
            first = command.index(flag)
            n = {"--exercise-clay":2, "--stationary-sculpt":0}.get(flag,1)
            camera[flag] = command[first:first+n+1]
    env = meta.get("env", {})
    for key in ("FIXED_REPLAY", "PROFILE", "QUALITY", "TURN_TEST", "PRESET", "VG_ALLOCATOR", "VERTEX_BYTES", "CAMERA_LIGHT", "LOOK", "MESH_MIB", "DENSITY_SLOTS",
                "GI_GRID", "PROBE_MIB", "BLOOM_DIVISOR", "RENDER_PERCENT", "SHADOW_NEAR_M"):
        camera[key] = env.get("ISOLITH_"+key)
    script = path/"actions.json"
    if script.is_file():
        camera["actions"] = json.loads(script.read_text(encoding="utf-8-sig"))
    if meta.get("code"):
        camera["failed"] = True
    return camera


def check_pair(left, right):
    a, b = receipt(left), receipt(right)
    if a is None or b is None:
        return "Run metadata unavailable"
    if a.get("failed") or b.get("failed"):
        return "Nonzero editor exit"
    mismatches = sorted(k for k in set(a)|set(b) if a.get(k) != b.get(k))
    if mismatches:
        return "Settings differ · " + ", ".join(mismatches)
    if "--headless-camera" not in a:
        return "No camera in run metadata"
    return ""


def images(folder):
    result = {}
    for p in folder.glob("frame-*.png"):
        match = re.fullmatch(r"frame-(\d+)\.png", p.name)
        if match:
            number = int(match[1])
            if number in result:
                raise ValueError(f"Duplicate capture number {number} in {folder}")
            result[number] = p
    return result


def compare(root, pair, case):
    left, right = (root/side/case for side in pair)
    a, b = images(left), images(right)
    if not a and not b:
        return None
    status = check_pair(left, right)
    missing = [{"frame": i, "absent": pair[int(i in a)]} for i in sorted(set(a)^set(b))]
    states = {}
    if (root/"publication.csv").exists() and (pair[0],pair[1]) in (("RefImages","FinalImages"),("CineRef","CineReview")):
        with (root/"publication.csv").open(newline="") as stream:
            states = {(int(r["tickA"]),int(r["tickB"])):r for r in csv.DictReader(stream)
                      if r["side"]==pair[1] and r["route"]==case}
    rows, prev = [], None

    def write(im):
        # Deduplicate identical masks across runs, especially all-black comparisons.
        digest = hashlib.sha256(f"{im.size}".encode()+im.tobytes()).hexdigest()[:24]
        path = root/"gallery"/(digest+".png")
        if not path.exists():
            im.save(path, compress_level=2)
        return path.relative_to(root).as_posix()

    for n in sorted(set(a)&set(b)):
        x, y = rgb(a[n]), rgb(b[n])
        if x.size != y.size:
            missing.append({"frame": n, "absent": "dimension mismatch"})
            prev = None
            continue
        diff = ImageChops.difference(x, y)
        pixels = x.width*x.height
        d, visual = depth_compare(a[n], b[n], x.size)
        row = dict(frame=n, width=x.width, height=x.height, pixels=pixels,
                   a=quote(a[n].relative_to(root).as_posix()), b=quote(b[n].relative_to(root).as_posix()),
                   rgbDifferent=mask(diff).histogram()[255], mean=total(diff)/(pixels*3),
                   max=max(hi for _, hi in diff.getextrema()), diff=write(diff),
                   depth=write(visual) if visual else None, **d)
        transforms = [shot.with_suffix(".png.mvp") for shot in (a[n],b[n])]
        if all(path.exists() for path in transforms):
            ticks = tuple(int(path.read_text().split()[0]) for path in transforms)
            if ticks in states:
                row.update({k:int(states[ticks][k]) for k in ("pagesA","pagesB","onlyA","onlyB")})
        sun = [shot.with_suffix(".png.sun.csv") for shot in (a[n], b[n])]
        if all(path.exists() for path in sun):
            maps = []
            for src in sun:
                with src.open(newline="") as stream:
                    maps.append({r["cascade"]: r for r in csv.DictReader(stream)})
            if not maps[0] or maps[0].keys() != maps[1].keys():
                raise ValueError(f"{sun} mismatched cascades")
            for idx, ref in maps[0].items():
                test = maps[1][idx]
                if ref["side"] != test["side"]:
                    raise ValueError(f"{sun} mismatched cascade size")
                key = "cascade" + idx
                row[key+"Size"] = int(ref["side"])
                row[key+"A"] = int(ref["covered"])
                row[key+"B"] = int(test["covered"])
                row[key+"Equal"] = int(ref == test)
        if prev and prev[1].size == x.size:
            last, ox, oy = prev
            temporal, im = delta_pair(x, y, ox, oy)
            row.update(previous=last, temporal=temporal, residual=write(im),
                       changeA=total(ImageChops.difference(x, ox))/(pixels*3),
                       changeB=total(ImageChops.difference(y, oy))/(pixels*3))
        rows.append(row)
        prev = n, x, y
    return dict(left=pair[0], right=pair[1], case=case, warning=status, missing=missing, rows=rows)


def generate(root, pairs):
    root = root.resolve(strict=True)
    (root/"gallery").mkdir(exist_ok=True)
    groups = []
    for pair in pairs:
        for side in pair:
            folder = (root/side).resolve(strict=True)
            if not folder.is_relative_to(root) or not folder.is_dir():
                raise ValueError(f"Expected report directory under {root}: {side}")
        cases = {p.name for side in pair for p in (root/side).iterdir() if p.is_dir()}
        for name in sorted(cases, key=str.casefold):
            group = compare(root, pair, name)
            if group:
                groups.append(group)
    rows = [dict(left=g["left"], right=g["right"], case=g["case"], warning=g["warning"], **r)
            for g in groups for r in g["rows"]]
    if not rows:
        raise ValueError("No matching scene captures")
    with (root/"gallery.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    data = json.dumps(groups, ensure_ascii=True)
    (root/"gallery.json").write_text(data, encoding="utf-8")
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    (root/"gallery.html").write_text(page.replace("/*DATA*/", data.replace("<", "\\u003c")), encoding="utf-8")
    print(f"{len(rows)} matched frames, {sum('depthDifferent' in r for r in rows)} D32 pairs, "
          f"{sum(len(g['missing']) for g in groups)} unmatched. {root/'gallery.html'}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reports", type=Path)
    cli.add_argument("sides", nargs="*")
    cli.add_argument("--pair", nargs=2, action="append", default=[], metavar=("BASE", "CANDIDATE"))
    args = cli.parse_args()
    pairs = args.pair + [(args.sides[0], other) for other in args.sides[1:]]
    if not pairs or len(args.sides) == 1:
        cli.error("Supply two or more sides, or repeat --pair BASE CANDIDATE")
    generate(args.reports, pairs)
