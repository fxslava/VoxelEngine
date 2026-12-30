"""Verify the Terran source inventory without extracting archives or editing source files."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def audit(root):
    root = root.resolve()

    def inside(path):
        resolved = (root / path).resolve()
        return resolved.relative_to(root).as_posix()

    def verify(path, expected):
        path = inside(path)
        actual = digest(root / path)
        if actual != expected:
            raise ValueError(f"{path} expected SHA-256 {expected} but got {actual}")
        return path

    maps = {}
    for manifest in sorted(root.glob("batch_*/**/pbr/manifest.json")):
        for record in read(manifest):
            model = record["model_id"]
            source = verify(record["source_file"], record["source_sha256"])
            textures = {}
            for channel, texture in record["maps"].items():
                file = manifest.parent / texture["file"]
                textures[channel] = verify(file, texture["sha256"])
            maps[model] = dict(source=source, textures=textures)

    def variant(data):
        task = data["task"]
        result = dict(status=task["status"], task_id=task["task_id"],
                      tool=data["creation_tool"], prompt=data.get("prompt_text"),
                      arguments=data.get("arguments", data.get("settings")),
                      reference_credits=data.get("reference_credits"),
                      actual_credits=data.get("actual_credits"))
        if task["status"] != "success":
            return result
        stats = data["stats"]
        source = verify(data.get("original", data.get("file")), stats["sha256"])
        model_id = data["model"]["model_id"]
        if model_id not in task["model_ids"]:
            raise ValueError(f"{source} source task does not identify this model")
        textures = maps.get(model_id)
        if textures and textures["source"] != source:
            raise ValueError(f"{source} source disagrees with texture manifest")
        export = data["export"]["task"]
        result.update(model_id=model_id, export_task_id=export["task_id"],
                      export_id=export["export_id"], source=source,
                      sha256=stats["sha256"], triangles=stats["triangles"],
                      source_dimensions=stats["dimensions"], images=stats["images"],
                      external_maps=textures["textures"] if textures else {},
                      preview=inside(data["previews"]["front"]),
                      uv_layers=stats.get("uv_layers"),
                      open_edges_by_index=stats.get("boundary_edges_by_index"),
                      edges_over_two_faces=stats.get("edges_with_over_two_faces"),
                      visual_notes=data.get("visual_notes"))
        return result

    archives = []
    for path in sorted(root.rglob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            damaged = archive.testzip()
            if damaged:
                raise ValueError(f"{path} CRC failure at {damaged}")
            models = [name for name in archive.namelist()
                      if Path(name).suffix.lower() in {".glb", ".obj", ".fbx", ".gltf"}]
            archives.append(dict(path=inside(path), sha256=digest(path),
                                 members=len(archive.infolist()), models=models))

    assets = []
    known = set()
    for batch in read(root / "catalog.json")["batches"]:
        for item in batch["assets"]:
            original = [variant(g) for g in item.get("generations", [])]
            smart = [variant(g) for g in item.get("smart_mesh_results", [])]
            versions = [v for v in original + smart if v.get("source")]
            known.update(v["source"] for v in versions)
            assets.append(dict(id=item["id"], name=item["name"],
                               decision=item.get("decision"), original=original,
                               smart=smart, available=bool(versions),
                               preview=versions[-1]["preview"] if versions else None))
    files = {inside(p) for p in root.rglob("*")
             if p.suffix.lower() in {".glb", ".fbx", ".gltf", ".obj"}}
    return dict(root=str(root), archives=archives, assets=assets,
                description="Hashes verified against source catalog and PBR manifests. "
                            "Counts and dimensions are from the catalog, in source units. "
                            "A preview is not an import or scene acceptance result.",
                verified_models=len(known),
                verified_maps=sum(len(rec["textures"]) for rec in maps.values()),
                unlisted=sorted(files - known))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(args.collection.resolve()):
        parser.error("Choose an output path outside the source collection")
    report = audit(args.collection)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["verified_models"], "verified models,",
          report["verified_maps"], "verified texture maps,",
          len(report["archives"]), "verified archives,",
          len(report["unlisted"]), "uncatalogued models")

