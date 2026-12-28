"""Generate deterministic terrain scripts for the existing editor capture path.

Run inside the slot benchmark lock. Use --headless-size 1280 720 plus the
manifest camera, --terrain-script, --capture-dir and --exit-after-frame.
Each case uses a fresh writable scene copy, no automatic save or script bake.
"""
import argparse
import json
from pathlib import Path

CASES = {
    "mountain": ("MountainCaves", [468, 32, -349, .80, 30]),
    "lip": ("MountainCaves", [465, 0, -340, -.22, 12]),
    "canyon": ("Canyon", [0, 544, -28, .55, 30]),
    "far": ("Canyon", [0, 594, -106, .26, 125]),
    "contact": ("MountainCaves", [470, 231, -358, .51, 21]),
}
DEBUG = ["visibility", "cascade", "pitch", "receiver", "caster", "comparison",
         "bias", "offset", "transition", "geometric", "material", "cosine"]


def contact():
    # Project the +X sun across the platform top at Y=220, toward -X.
    # No terrain import. Every element below is a real procedural CSG layer.
    def add(name, shape, x, y, z, **params):
        return dict(op="primitive", name=name, shape=shape, blend=0, smooth=0,
                    center=[470+x, 220+y, -340+z], **params)

    return [
        add("Platform", "Box", 0, -1, 0, extents=[36, 2, 26]),
        add("Resting sphere", "Sphere", -7, 2, 0, radius=2),
        add("Upright wall", "Box", 0, 2, 0, extents=[2, 4, 5]),
        add("Thin post", "Box", 6, 1.5, 0, extents=[.9, 3, 1.5]),
        add("Stalagmite", "Cone", 10, 2, 1, lowerRadius=1.6, upperRadius=0, height=4),
        add("Overhang", "Box", 1, 7, 9, extents=[7, 1, 4]),
        add("Stalactite", "Cone", 1, 4.5, 9, lowerRadius=0, upperRadius=1.6, height=4),
        add("Stone", "Sphere", -2, .65, -5, radius=.65),
    ]


def script(name, settle, cascades):
    actions = [dict(op="lighting", atFrame=5, taa=True)]
    if name == "contact":
        actions[0].update(azimuth=0, elevation=45, fixture=[0, 1, 0, 1e6])
        actions += contact()
    frame = settle

    def shot(label, gap=1, **values):
        nonlocal frame
        actions.append(dict(op="lighting", atFrame=frame, label=label, **values))
        frame += gap

    shot("taa-on")
    for i in range(1, 5):
        shot(f"taa-on-{i}")
    shot("taa-off", taa=False)
    shot("no-shadow", shadows=False)
    shot("direct", view=3, shadows=True)
    shot("direct-no-shadow", view=3, shadows=False)
    shot("ao-off", view=0, shadows=True, cine=dict(ao=False))
    shot("ao-on", cine=dict(ao=True))
    for mode, label in enumerate(DEBUG, 1):
        shot(label, shadowDebug=mode)
    for i in range(cascades):
        shot(f"tile-{i}", shadowDebug=1, shadowCascade=i)
    shot("unfiltered", shadowDebug=1, shadowPcf=0)
    shot("pcf", shadowDebug=1, shadowPcf=1)
    shot("pcf-final", shadowPcf=1)
    shot("restored", gap=5)
    shot("repeat", shadowDebug=1)
    shot("grazing", shadowDebug=1, elevation=9)
    shot("grazing-final")
    return actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["scripts"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--settle", type=int, default=140)
    parser.add_argument("--cascades", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    if args.settle < 20:
        parser.error("settle must allow fixture creation")
    args.out.mkdir(exist_ok=True, parents=True)
    manifest = {}
    for key, (scene, pose) in CASES.items():
        actions = script(key, args.settle, args.cascades)
        (args.out / f"{key}.json").write_text(json.dumps(actions, indent=2))
        manifest[key] = dict(scene=scene, camera=pose, stop=actions[-1]["atFrame"]+5)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
