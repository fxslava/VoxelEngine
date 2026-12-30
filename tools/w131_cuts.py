"""Run from integration inside the workstation adapter lease. No density edits."""
import argparse
import csv
import json
from math import pi
import os
from pathlib import Path
from statistics import median, pstdev
import subprocess

from w9_run import run

# A small cube entirely beneath the Mountain surface. Each eye is on the
# discarded side so the depth-tested center must be a cap, never sky or shell.
CENTER = (-105.47, 14., 19.53)
FACES = [
    (0, -1, pi/2, 0), (0, 1, -pi/2, 0),
    (1, -1, 0, -pi/2), (1, 1, 0, pi/2),
    (2, -1, 0, 0), (2, 1, pi, 0),
]
FIELD = "Reddish Granite / ridge"


def commands():
    def pose(n, eye, yaw=0, pitch=0):
        return dict(op="teleport", atFrame=n, eye=eye, yaw=yaw, pitch=pitch)

    def cut(n, axis, sign):
        return dict(op="fieldView", atFrame=n, field=FIELD, visible=False,
                    axis=axis, plane=CENTER[axis], keepPositive=sign > 0)

    def view(n, mode):
        return dict(op="geology", atFrame=n, view=mode)

    def box(n, inverted):
        return dict(op="isolation", atFrame=n, inverted=inverted,
                    min=[x-4 for x in CENTER], max=[x+4 for x in CENTER])

    def shot(n, label):
        return dict(op="capture", atFrame=n, label=label)

    yield shot(70, "Mountain")
    yield cut(72, 2, 1)
    yield shot(164, "Z section")
    yield view(166, 6)
    yield shot(169, "Section AO")
    yield view(171, 29)
    yield shot(175, "Geological weights")
    yield view(177, 0)
    yield pose(180, [-124, 37, 19.53], pi/2, .55)
    yield cut(181, 0, 1)
    yield shot(239, "X section")
    yield pose(241, [-105.47, 49, 18], 0, 1.52)
    yield cut(242, 1, -1)
    yield shot(299, "Y section")
    yield dict(op="fieldView", atFrame=301, field=FIELD, visible=False, section=False)
    yield box(302, False)
    yield pose(303, [-117, 24, 4], .64, .48)
    yield shot(389, "Solid isolation")
    yield view(391, 16)
    for i, (axis, sign, yaw, pitch) in enumerate(FACES):
        eye = list(CENTER)
        eye[axis] += sign * 13
        yield pose(394+i*20, eye, yaw, pitch)
        yield shot(411+i*20, "XYZ"[axis] + ("+" if sign > 0 else "-"))
    yield pose(514, list(CENTER))
    yield box(515, True)
    yield shot(538, "Inside normal")
    yield view(540, 0)
    yield shot(595, "Inverted isolation")
    yield view(597, 21)
    yield shot(604, "Residency")


def samples(root, frames):
    # The workstation runtime provides System.Drawing. Read a central 32x32
    # grid of original RGB values and leave the captures unchanged.
    script = r"""
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Drawing
foreach ($path in ([Console]::In.ReadToEnd() | ConvertFrom-Json)) {
    $bmp=[System.Drawing.Bitmap]::new($path)
    try {
        $pixels=foreach ($v in -16..15) {
            foreach ($u in -16..15) {
                $c=$bmp.GetPixel([int]($bmp.Width/2+2*$u),[int]($bmp.Height/2+2*$v))
                $c.R
                $c.G
                $c.B
            }
        }
        ConvertTo-Json -Compress -InputObject $pixels
    } finally { $bmp.Dispose() }
}
"""
    paths = [str(root/f"frame-{n+1}.png") for n in frames]
    result = subprocess.run(["pwsh", "-NoProfile", "-NonInteractive", "-Command", script],
                            text=True, input=json.dumps(paths), check=True, stdout=subprocess.PIPE)
    return {n: [rgb[i::3] for i in range(3)]
            for n, rgb in zip(frames, map(json.loads, result.stdout.splitlines()), strict=True)}


def check(root):
    with (root/"section.csv").open() as f:
        rows = list(csv.DictReader(f))
    if (not rows or any(int(r["invalid_ids"]) for r in rows) or
            not {-1, 0, 1, 2} <= {int(r["axis"]) for r in rows} or
            not {-1, 0, 1} <= {int(r["box_sign"]) for r in rows}):
        raise RuntimeError("Missing or invalid section visibility")
    visible = [int(r["feedback_ids"]) for r in rows if int(r["box_sign"])]
    if not visible or not max(visible):
        raise RuntimeError("No visible box PageID requests")
    with (root/"materials.csv").open() as f:
        after = [r for r in csv.DictReader(f) if int(r["frame"]) > 400]
    if not after or not max(int(r["requested"]) for r in after):
        raise RuntimeError("No material feedback under isolation")
    report = {"box_feedback_median": median(visible), "centers": {}}
    pixels = samples(root, [*range(411, 512, 20), 538, 595, 604])
    for i, (axis, sign, _, _) in enumerate(FACES + [(2, -1, 0, 0)]):
        n = 411+i*20 if i < 6 else 538
        rgb = list(map(median, pixels[n]))
        report["centers"][n+1] = rgb
        print(n+1, rgb)
        # World-space geometric normal, encoded as (N+1)/2 and gamma corrected.
        if (abs(rgb[axis]-(255 if sign > 0 else 0)) > 32 or
                any(abs(rgb[c]-186) > 24 for c in range(3) if c != axis)):
            raise RuntimeError(f"Bad cap normal at {n+1} {rgb}")
    report["texture_stddev"] = list(map(pstdev, pixels[595]))
    if max(report["texture_stddev"]) < 1:
        raise RuntimeError("Uniform color instead of geological relief")
    red, green, blue = map(median, pixels[604])
    if green <= 120 or blue <= 20:
        raise RuntimeError(f"Missing cut material residency {red,green,blue}")
    (root/"cuts.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    root = args.out.resolve()
    if not args.verify_only:
        os.environ.update(ISOLITH_DRED="1", ISOLITH_SECTION_TRACE="1")
        if not run(Path("out/dev/src/editor").resolve(), root, "assets/scenes/Mountain.scene",
                   611, [-105.47, 36., 3., .52, 16], script=list(commands()), shots=True, trace=True):
            raise SystemExit(1)
    check(root)
