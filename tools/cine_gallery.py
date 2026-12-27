"""Build the portable review page from the engine's ordered PNG manifest."""
import argparse
import json
from pathlib import Path
import struct
from urllib.parse import quote


def build(root: Path) -> None:
    root = root.resolve(strict=True)
    records = json.loads((root / "gallery.json").read_text(encoding="utf-8-sig"))
    if not isinstance(records, list) or not records:
        raise ValueError("gallery.json must be a nonempty array")
    frames = []
    for i, record in enumerate(records, 1):
        keys = ("file", "title", "group", "caption")
        if not isinstance(record, dict) or not all(isinstance(record.get(k), str) for k in keys):
            raise ValueError(f"Entry {i} requires strings for {', '.join(keys)}")
        path = (root / record["file"].replace("\\", "/")).resolve(strict=True)
        relative = path.relative_to(root)
        with path.open("rb") as stream:
            header = stream.read(24)
        if header[:16] != b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" or len(header) != 24:
            raise ValueError(f"Expected PNG capture for entry {i}, {relative}")
        width, height = struct.unpack(">II", header[16:])
        if not width or not height:
            raise ValueError(f"Empty PNG capture for entry {i}, {relative}")
        frames.append(dict(title=record["title"], group=record["group"], caption=record["caption"],
                           file=quote(relative.as_posix()), width=width, height=height))
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    # Keep arbitrary captions and paths inert inside a local HTML document.
    data = json.dumps(frames, ensure_ascii=True).replace("<", "\\u003c")
    (root / "index.html").write_text(template.replace("/*FRAMES*/[]", data), encoding="utf-8")
    print(f"Built {root / 'index.html'} with {len(frames)} captures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing gallery.json and PNG captures")
    build(parser.parse_args().root)
