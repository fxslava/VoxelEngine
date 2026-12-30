"""Check completed material-demo captures and scene reload without launching the editor."""
from argparse import ArgumentParser
import csv
import json
import math
from pathlib import Path
import re
import statistics
import subprocess


def read(path):
    return path.read_text(encoding="utf-8-sig", errors="replace")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sample_pixels(jobs):
    # System.Drawing reads the original UI pixels. Keep capture files immutable.
    script = r"""
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Drawing
foreach ($j in ([Console]::In.ReadToEnd() | ConvertFrom-Json)) {
    $bmp=[System.Drawing.Bitmap]::new($j.path)
    try {
        $pixels=foreach ($v in -15..15) {
            foreach ($u in -15..15) {
                $c=$bmp.GetPixel([int]($j.x+$u*$j.step),[int]($j.y+$v*$j.step))
                [int]((299*$c.R+587*$c.G+114*$c.B)/1000)
            }
        }
        ConvertTo-Json -Compress -InputObject $pixels
    } finally { $bmp.Dispose() }
}
"""
    result = subprocess.run(["pwsh", "-NoProfile", "-NonInteractive", "-Command", script],
                            text=True, input=json.dumps(jobs), capture_output=True)
    require(not result.returncode, result.stderr)
    return [json.loads(row) for row in result.stdout.splitlines()]


def visual(session, engine, steps):
    records = re.findall(r"\[Material preview\] (.*?) (P14b|P7a) octaves=(\d+) radius=([\d.]+)"
                         r" frame=(\d+) x=(\d+) y=(\d+) width=(\d+)", engine)
    require(records, "No completed preview dispatch reported")
    granite = [row for row in records if row[0] == "Weathered granite"]
    require([row[1] for row in granite][:5] == ["P14b", "P14b", "P14b", "P7a", "P14b"],
            f"Missing duplicated, edited or generator-switched granite previews {granite}")
    files = {int(p.name.split(".")[0].split("-")[1]): p for p in session.glob("frame-*.png.ui.png")}
    jobs = []
    for row, start, end in zip(granite, ("granite", "modify", "share", "P7a", "P14b"),
                                ("paint", "share", "P7a", "P14b", "remove")):
        frames = [n for n in files if steps[start]["frame"] + 6 <= n < steps[end]["frame"]]
        require(frames, f"No settled {start} screenshot")
        path = files[max(frames)]
        jobs.append(dict(path=str(path), x=int(row[5]), y=int(row[6]), step=int(row[7]) / 96))
    images = sample_pixels(jobs)
    require(len(images) == 5, "Expected five settled preview measurements")
    contrast = [statistics.pstdev(pixels) for pixels in images]
    require(min(contrast) > 3, f"Flat or obscured preview {contrast}")
    delta = statistics.mean(abs(a-b) for a, b in zip(images[0], images[4]))
    require(delta > .1, "Granite edits left the visible preview unchanged")
    return dict(captures=[Path(j["path"]).name for j in jobs],
                brightness_deviation=contrast, edit_mean_abs_difference=delta,
                preview_dispatches=records)


def check(folder):
    session, reopened = folder/"session", folder/"reopened"
    runs = [json.loads(read(path/"run.json")) for path in (session, reopened)]
    require(all(run["ok"] for run in runs), "Editor process or scene load failed")
    require(runs[0]["exe"] == runs[1]["exe"], "Different editor builds")
    console = read(session/"console.log")
    engine = read(session/"engine.log")
    steps = {}
    pattern = (r"\[MaterialDemo\] frame=(\d+) action=(\S+) asset=(.*?) layers=(\d+) "
               r"field=(\w+) status=(\S+) revision=(\d+)")
    for frame, action, asset, layers, field, status, revision in re.findall(pattern, console):
        require(status == "ok", f"Panel action failed at {frame} ({action})")
        steps[action] = dict(frame=int(frame), asset=asset, layers=int(layers),
                             field=field, revision=int(revision))
    require(list(steps) == "new granite assign paint modify share P7a P14b remove restore".split(),
            f"Incomplete replay {steps}")
    for action in ("modify", "share"):
        require(f"[MaterialHistory] action={action} undo-redo=ok" in console, f"{action} history")
    require(steps["remove"]["layers"] == 0 and
            steps["restore"]["layers"] == steps["share"]["layers"] > 1, "Default coverage and undo")
    require(len({steps[k]["revision"] for k in ("share", "P7a", "P14b")}) == 1, "Switch edited assets")
    require(re.findall(r"\[Geology\] generator=(\S+)", engine)[-3:] == ["P14b", "P7a", "P14b"],
            "Terrain generator switch missing")
    ridge, talus = steps["assign"]["field"], steps["share"]["field"]
    require(ridge != talus and all(int(f, 16) for f in (ridge, talus)), "Invalid field ids")
    trace = list(csv.DictReader(read(session/"input.csv").splitlines()))
    paint = [t for t in trace if steps["paint"]["frame"] <= int(t["frame"]) < steps["modify"]["frame"]
             and int(t["field"]) == int(ridge, 16) and int(t["paint"])]
    require(any(int(t["stroke"]) for t in paint), "No ridge stroke")
    require(int(paint[-1]["revision"]) > int(paint[0]["revision"]), "Stroke did not change field")
    stack = json.loads(read(folder/"saved.scene"))["proceduralMaterials"]
    reopened_stacks = re.findall(r"\[MaterialReload\] (.+)", read(reopened/"console.log"))
    require(reopened_stacks and json.loads(reopened_stacks[-1]) == stack, "Live reloaded stack mismatch")
    assets = {asset["name"]: asset for asset in stack["assets"]}
    require(stack["version"] == 2 and "New material" in assets, "Missing new material")
    granite = assets["Weathered granite"]
    require(granite["preset"] == 5 and granite["id"] != assets["Reddish Granite"]["id"], "Duplicate id")
    require(granite["version"]==2 and len(granite["palette"])==4 and
            all(group and all(len(m["rgb"])==3 and m["probability"]>=0 for m in group)
                for group in granite["palette"]), "Missing local palette")
    for key, value in (("fractures", 1.85), ("stratification", 1.5), ("sediment", .35)):
        require(math.isclose(granite["parameters"][key], value, abs_tol=1e-6), key)
    assignments = {row["field"] for row in stack["layers"] if row["asset"] == granite["id"]
                   and row["enabled"] and row["weight"] > 0}
    require({ridge, talus} <= assignments, f"Lost shared masks {assignments}")
    require(stack["fallback"] == assets["Bedrock"]["id"], "Lost default material")
    pages = list(csv.DictReader(read(session/"materials.csv").splitlines()))
    require(any(int(r["active"]) and int(r["generated"]) for r in pages), "No generated pages")
    return dict(steps=steps, reloaded=True, assets=len(assets), assignments=len(stack["layers"]),
                stroke_frames=sum(int(t["stroke"]) for t in paint),
                visual=visual(session, engine, steps))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder.resolve()
    result = check(folder)
    (folder/"validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
