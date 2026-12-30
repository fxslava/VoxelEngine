"""Focused ImGui replay. Invoke inside the workstation adapter lease."""
import argparse
import csv
import json
import os
from pathlib import Path
from w9_run import run


def check(root):
    with (root/"input.csv").open() as f:
        rows = {int(r["frame"]): {k: int(v) for k, v in r.items()} for r in csv.DictReader(f)}

    def need(n, **values):
        for key, expected in values.items():
            value = rows[n][key]
            if value != expected:
                raise RuntimeError(f"frame {n}, expected {key} {expected}, observed {value}")

    first = rows[15]["field"]
    if not first:
        raise RuntimeError("Missing initial field")
    need(21, field=0, visualization=0)
    # Standalone fields receive automatic inspection. Linked masks remain Lit.
    auto = int("associated" in rows[30] and not rows[30]["associated"])
    need(30, field=first, visualization=auto)
    need(45, field=first, visualization=1)
    need(64, field=first, visualization=2)
    need(73, visualization=2, section=1)
    need(87, visualization=0, section=1)
    need(94, visualization=0, section=0)
    for n in range(102, 137):
        need(n, visualization=0, paint=1, field=first, section=0)
    if not any(rows[n]["stroke"] for n in range(111, 125)) or rows[136]["revision"] <= rows[110]["revision"]:
        raise RuntimeError("Expected a committed Lit paint stroke")
    result = dict(selected=first, before=rows[110]["revision"], after=rows[136]["revision"])
    print(result)
    (root/"visualization.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    root = args.out.resolve()
    if not args.verify_only:
        os.environ.update(ISOLITH_DRED="1", ISOLITH_GEO_FIELD_INPUT="1")
        if not run(Path("out/dev/src/editor").resolve(), root, "assets/scenes/Mountain.scene",
                   145, [0, 69.94, -30, .30, 6], section_input="workspace", shots=True, trace=True):
            raise SystemExit(1)
    check(root)
