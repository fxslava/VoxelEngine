"""Audit shadow821.py runs and generate an offline, relative-path comparator."""
from pathlib import Path
import argparse
import json
import re
import numpy as np
from PIL import Image


def mean(data):
    return round(float(data.mean()), 6) if data.size else None


def contact_metrics(shadow, normal, cosine):
    """Fixed camera ray intersections with the receiver and analytic shadows.

    +X sun elevation 45 degrees. Project sphere centers onto Y=220, then
    remove camera-occluded regions using the measured receiver normal.
    """
    h, w = shadow.shape
    scale = np.tan(np.pi / 8) / h
    dy = (h - 1 - 2*np.arange(h)[:, None]) * scale
    c, s = np.cos(.51), np.sin(.51)
    t = 11 / (s-c*dy)
    x = t * (2*np.arange(w)+1-w) * scale
    z = t * (c+s*dy) - 18
    floor = (normal[..., 1] > 250) & (abs(z) < 10) & (abs(x) < 15)
    out = {}
    # Mid-body slices avoid silhouette ambiguity. Distances are in metres.
    # For the upright cone at (10,1), project the apex to (6,1).
    # At a given Z its leading shadow edge follows the line tangent
    # to the circular base, out to the point of tangency.
    cone_left = 6 + abs(z-1) * np.sqrt(4**2-1.6**2) / 1.6
    cone_right = 10 - np.sqrt(np.maximum(0, 1.6**2-(z-1)**2))
    for name, left, right, center, half_width in (
            ("stalagmite", cone_left, cone_right, 1, .25),
            ("wall", -5, -1, 0, 1.6), ("post", 2.55, 5.55, 0, .45),
            ("sphere", -9-np.sqrt(2*np.maximum(4-z*z, 0)), -7, 0, .75),
            ("stone", -2.65-np.sqrt(2*np.maximum(.65**2-(z+5)**2, 0)), -2, -5, .25)):
        roi = floor & (abs(z-center) < half_width) & (x > left+.1) & (x < right-.05)
        # Exclude rows hidden by a caster. Estimate the separation between
        # the visible receiver edge and nearest >=50% shadow on each row.
        last = np.max(np.where(roi, x, -np.inf), axis=1)
        edge = np.max(np.where(roi & (shadow <= .5), x, -np.inf), axis=1)
        valid = np.isfinite(last)
        hit = np.isfinite(edge)
        gaps = last[hit]-edge[hit]
        out[name] = dict(pixels=int(roi.sum()), light_leak=mean(shadow[roi]),
                         unshadowed_row_fraction=mean(~hit[valid]),
                         gap_median_m=round(float(np.median(gaps)), 4) if gaps.size else None,
                         gap_p95_m=round(float(np.percentile(gaps, 95)), 4) if gaps.size else None)
    # The overhang casts onto X [-10,-2], Z [7,11]. Discard the
    # periphery and any foreground geometry crossing the platform.
    core = floor & (abs(z-9) < .95) & (x > -9) & (x < -3)
    out["overhang"] = dict(pixels=int(core.sum()), light_leak=mean(shadow[core]))
    if (w, h) == (1280, 720):
        # The suspended cone is not on the floor. Look at its top section
        # under the slab. Require sun-facing geometry with a downward normal.
        roi = np.s_[62:90, 630:720]
        root = (cosine[roi] > .15) & (normal[roi][..., 1] < 128)
        out["stalactite_root"] = dict(pixels=int(root.sum()), light_leak=mean(shadow[roi][root]))
    clean = floor & (z < -6.5) & (z > -9) & (abs(x) < 9)
    out["clear_floor"] = dict(pixels=int(clean.sum()), false_shadow=mean(1-shadow[clean]))
    return out


def audit(path):
    logs = sorted(path.glob("*.log")) + sorted(path.glob("*.txt"))
    texts = [f.read_text(encoding="utf-8", errors="replace") for f in logs]
    log = max(texts, key=lambda x: x.count("[ModelCapture]"), default="")
    labels = {key: int(n) for key, n in re.findall(r"\[ModelCapture\] (.*?) frame (\d+)", log)}
    if not labels:
        raise ValueError(f"No ModelCapture records in {path}")
    images = {k: path / f"frame-{n}.png" for k, n in labels.items()}
    for file in images.values():
        if not file.is_file():
            raise FileNotFoundError(file)

    def rgb(key):
        with Image.open(images[key]) as im:
            return np.array(im.convert("RGB"))

    def factor(key):
        return rgb(key)[..., 0].astype(np.float32)/255

    def delta(a, b):
        return mean(abs(rgb(a).astype(np.float32)-rgb(b))/255)

    geometry = rgb("geometric")
    valid = (geometry.max(axis=2) > 0) & (rgb("cascade")[..., 1] > 0)
    vis, cosine = factor("visibility"), factor("cosine")
    result = dict(frame_size=list(vis.shape[::-1]), valid_receivers=int(valid.sum()),
                  temporal_rgb_mae=mean(np.array([delta("taa-on" if i==1 else f"taa-on-{i-1}",
                                                        f"taa-on-{i}") for i in range(1, 5)])),
                  raw_repeat_mae=delta("visibility", "repeat"),
                  direct_shadow_mae=delta("direct", "direct-no-shadow"),
                  ao_mae=delta("ao-on", "ao-off"), filter_mae=delta("pcf", "unfiltered"),
                  transition_fraction=mean((factor("transition") > 0)[valid]),
                  shadow_fraction=mean(1-vis[valid]))
    # A thin band on a locally coherent receiver is evidence to inspect.
    # This metric cannot distinguish genuine occluders from self-shadowing.
    def edge_density(f, select):
        changes, edges = 0, 0
        for axis in (0, 1):
            pairs = np.diff(select.astype(np.int8), axis=axis)==0
            pairs &= np.take(select, range(select.shape[axis]-1), axis=axis)
            edges += int(pairs.sum())
            changes += int(np.sum(np.abs(np.diff(f, axis=axis))[pairs] > .25))
        return round(changes/edges, 6) if edges else None
    for name, select in (("lit_facing", valid & (cosine > .35)),
                         ("grazing_facing", valid & (cosine > 0) & (cosine <= .35))):
        result[name] = dict(samples=int(select.sum()), pitch_m=mean(factor("pitch")[select]*8),
                            projected_bias_m=mean(factor("bias")[select]*8),
                            offset_m=mean(factor("offset")[select]*8),
                            shadow_edges=edge_density(vis, select),
                            hard_edges=edge_density(factor("unfiltered"), select),
                            pcf_edges=edge_density(factor("pcf"), select))
    # Unfiltered visibility was fully lit over these fixed rectangles
    # on the original runs. Preserve the same area for the comparisons.
    slope = {"canyon": (480,1080,220,580), "mountain": (100,900,520,680),
             "far": (700,1060,350,595)}.get(path.name.split('-')[0])
    if slope and vis.shape == (720, 1280):
        x0,x1,y0,y1 = slope
        roi = np.s_[y0:y1, x0:x1]
        def banding(values):
            region = values[roi]
            return dict(mean_loss=mean(1-region), below_98_fraction=mean(region < .98),
                        horizontal_mae=mean(abs(np.diff(region, axis=1))),
                        vertical_mae=mean(abs(np.diff(region, axis=0))))
        result[f"slope_x{x0}_{x1}_y{y0}_{y1}"] = dict(visibility=banding(vis),
            unfiltered=banding(factor("unfiltered")), pcf=banding(factor("pcf")))
    if path.name == "mountain" and vis.shape == (720, 1280):
        mouth = np.s_[245:335, 480:675]
        samples = vis[mouth][valid[mouth]]
        result["cave_entrance"] = dict(pixels=int(samples.size), visibility=mean(samples),
                                       visible_fraction=mean(samples > 0))
    if path.name.startswith("contact"):
        result["contact"] = contact_metrics(vis, geometry, cosine)
    lines = re.findall(r"\[LightingStats\] ([0-9eE+ .-]+)", log)
    data = [list(map(float, s.split())) for s in lines if len(s.split()) == 11]
    frame = labels["taa-on"]
    steady = np.asarray([s for s in data if frame-45 <= s[0] < frame-1 and s[7] > 0])
    if len(steady):
        result["gpu_ms"] = dict(samples=len(steady), **{
            label: round(float(np.median(steady[:, i])), 4)
            for i, label in enumerate(["shadow", "GI", "composition"], 7)})
    return result, images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Contains shadow-before/CASE and optionally shadow-after/CASE")
    parser.add_argument("--cases", nargs="+", help="Limit to specific complete runs")
    args = parser.parse_args()
    root = args.root
    stats, frames = {}, {}
    for folder in ("shadow-before", "shadow-after"):
        if not (root/folder).is_dir():
            continue
        for case in sorted((root/folder).iterdir()):
            if not case.is_dir() or (args.cases and case.name not in args.cases):
                continue
            values, images = audit(case)
            stats[f"{folder}/{case.name}"] = values
            route=case.name.removesuffix('-near')
            variant='shadow-near 60 m' if route!=case.name else folder
            frames.setdefault(route, {})[variant] = {k:v.relative_to(root).as_posix() for k,v in images.items()}
    if not frames:
        parser.error("No shadow cases found")
    (root/"shadow-metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    page = Path(__file__).with_name("shadow821.html").read_text(encoding="utf8")
    (root/"shadows.html").write_text(page.replace("/*DATA*/", json.dumps(frames).replace("<",r"\u003c")), encoding="utf8")


if __name__ == "__main__":
    main()
