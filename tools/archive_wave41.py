"""Zip only the files in each portable package manifest, checking the archived bytes."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--wave5", action="store_true")
    parser.add_argument("--wave51", action="store_true")
    args = parser.parse_args()
    folder = args.release
    version = "0.5.1" if args.wave51 else "5" if args.wave5 else "4.1"
    for name in ("DX12", "Portable"):
        source = folder / name
        config = "config/wave51.json" if args.wave51 else "config/wave5.json" if args.wave5 else "config/wave4.json"
        manifest = json.loads((source / config).read_text(encoding="utf-8-sig"))
        files = manifest["sha256"]
        if name == "DX12" and any(k.lower().endswith((".ptx", "editorcuda.exe")) for k in files):
            raise ValueError("Unexpected CUDA content")
        dest = folder / f"ISOLITH-{version}-{name}.zip"
        with ZipFile(dest, "x", ZIP_DEFLATED, compresslevel=2) as archive:
            for path in [config, *files]:
                if not (source / path).resolve().is_relative_to(source.resolve()):
                    raise ValueError(path)
                archive.write(source / path, path)
        with ZipFile(dest) as archive:
            if json.loads(archive.read(config).decode("utf-8-sig")) != manifest:
                raise ValueError(config)
            for path, digest in files.items():
                with archive.open(path.replace(chr(92), "/")) as data:
                    if hashlib.file_digest(data, "sha256").hexdigest().upper() != digest.upper():
                        raise ValueError(path)
        with dest.open("rb") as f:
            checksum = hashlib.file_digest(f, "sha256").hexdigest()
        dest.with_suffix(".zip.sha256").write_text(f"{checksum}  {dest.name}\n")
        print(dest, len(files), "files verified", checksum, flush=True)


if __name__ == "__main__":
    main()
