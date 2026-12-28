"""Check the development checkout without launching the editor or creating a package."""
import hashlib
import json
import re
import subprocess
from pathlib import Path

from distribution import launches, read, repo

assets = repo / "assets"
scenes = assets / "scenes"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=repo)


def asset(base, relative):
    require(relative and not re.search(r"[:\\]|^/|(^|/)\.\.(/|$)", relative), relative)
    path = (base / relative).resolve()
    require(path.is_relative_to(assets) and path.is_file(), f"Missing or external asset {path}")
    return path


def references(value):
    """Include inline recipes and nested file references, ignoring display names."""
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, str) and item and key.lower().endswith(("path", "uri", "field", "file")):
                yield item
            yield from references(item)
    elif isinstance(value, list):
        for item in value:
            yield from references(item)


def check_scene(path):
    scene = read(path)
    require(scene["format"] == "dx12engine.scene", path)
    layers = path.with_suffix(".layers")
    names = {node["uuid"] + ".voxel" for node in scene["entities"]
             if node.get("voxelLayer", {}).get("source", 0) != 0}
    snap = scene.get("voxelSnapshot")
    if snap:
        require(re.fullmatch("[0-9a-f]{16}", snap["id"]), path)
        layers /= snap["id"]
        if snap["revision"]:
            names.add("edits.vxd")
        if snap.get("terrainRevision"):
            names.add("terrain.vta")
        require(set(snap["files"]) == names, f"Snapshot file set differs in {path}")
    for name in names:
        sidecar = asset(layers, name)
        if snap:
            require(sidecar.stat().st_size == snap["files"][name]["bytes"], sidecar)
        with sidecar.open("rb") as stream:
            if name == "terrain.vta":
                require(stream.read(4) == b"VTA1", sidecar)
            elif name.endswith(".voxel"):
                header = stream.read(20)
                require(header[:4] == b"VXLR" and
                        int.from_bytes(header[12:20], "little") == int(sidecar.stem, 16), sidecar)
    recipe = path.with_suffix(".w6.json")
    for doc in [scene] + ([read(recipe)] if recipe.exists() else []):
        for ref in references(doc):
            target = asset(path.parent, ref)
            if target.suffix == ".w6f":
                with target.open("rb") as stream:
                    require(stream.read(4) == b"W6F1", target)


def main():
    pinned = read(repo / "tools/distribution-assets.json")
    hashes = {}
    for key, expected in pinned.items():
        path = asset(scenes, key)
        hashes[path] = digest(path)
        require(hashes[path] == expected, f"Check git lfs pull and line endings for {key}")
    demos = {name for name in pinned if name.endswith(".scene")}
    for scene, _, preset in launches.values():
        require(scene + ".scene" in demos and 0 <= preset <= 9, scene)
    for name in sorted(demos | {"Mountain.scene"}):
        check_scene(asset(scenes, name))
    for ref in references(read(assets / "DamagedHelmet.gltf")):
        asset(assets, ref)

    # Read canonical pointers from Git, then compare the actual checkout bytes.
    objects = {}
    paths = git("lfs", "ls-files", "-n", "HEAD").decode().splitlines()
    for name in paths:
        path = repo / name
        pointer = git("show", "HEAD:" + name)
        match = re.fullmatch(rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize (\d+)\n", pointer)
        require(match, f"Invalid LFS pointer for {name}")
        oid, size = match[1].decode(), int(match[2])
        require(path.stat().st_size == size and (hashes.get(path) or digest(path)) == oid,
                f"Run git lfs pull or restore {name}")
        objects[oid] = size
    required = {p.relative_to(repo).as_posix() for p in hashes if p.suffix in {".vta", ".vxd", ".w6f", ".voxel"}}
    required.update({"assets/scenes/Mountain.layers/0123456789abcdef.voxel", "assets/mountain.r32",
                     "assets/mountain_raw.r32", "assets/heightmaps/Canyon.r32",
                     "assets/Mountain_Albedo.png", "assets/Mountain_Norm.png"})
    require(required <= set(paths), f"Missing LFS paths {required - set(paths)}")
    print(json.dumps(dict(demoInputs=len(pinned), scenes=len(demos) + 1, lfsPaths=len(paths),
                          objects=len(objects), uniqueBytes=sum(objects.values()))))


if __name__ == "__main__":
    main()
