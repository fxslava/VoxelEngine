"""Verify the frozen UHD 630 archive without a GPU, editor, SDK or local branch names."""
from pathlib import Path
import hashlib
import json
import subprocess as sp
import sys

here = Path(__file__).resolve().parent
info = json.loads((here / "checksums.json").read_text())
for name, expected in info["sha256"].items():
    if hashlib.sha256((here / name).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Changed archive file {name}")
evo = here / "evo"
rows = json.loads((evo / "registry.json").read_text())
names = {row["id"] for row in rows}
if len(rows) != 49 or len(names) != 49 or not {"Ref", "P7a", "X6", "P14b"} <= names:
    raise ValueError("Incomplete campaign")
for row in rows:
    folder = evo / row["id"]
    build = json.loads((folder / "build.json").read_text())
    if row["commit"] != build["commit"] or not set(row["parents"]) <= names:
        raise ValueError(row["id"])
    for stage, stats in build["stages"].items():
        if hashlib.sha256((folder / (stage + ".dxil")).read_bytes()).hexdigest() != stats["hash"]:
            raise ValueError(f"Invalid {stage} object in {folder}")
commits = {info["production"], *info["source_refs"].values(), *(c["commit"] for c in rows)}
if sp.check_output(["git", "rev-list", *sorted(commits), "--not", "HEAD"]):
    raise ValueError("Missing source ancestry. Use full history on the research branch.")
receipts = list(evo.glob("paired/*/run.json"))
if len(receipts) != 24:
    raise ValueError("Missing qualification receipts")
for path in receipts:
    receipt = json.loads(path.read_text())
    if not receipt["ok"] or receipt["exe"] != info["editor_sha256"]:
        raise ValueError(path)
sp.run([sys.executable, "-B", "tools/evolution/readbacks.py", evo, "check"], check=True)
print(f"Verified {len(info['sha256'])} files, 48 variants, reference, source history and 24 receipts.")

