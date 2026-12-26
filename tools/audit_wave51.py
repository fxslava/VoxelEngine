"""Read-only, offline lineage and package audit for the Wave 5.1 integration."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

BASES = ("ad7d176", "744de84", "226a1cc", "af52f4a")
ROOT = Path(__file__).resolve().parents[1]


def git(*args, data=None, cwd=ROOT, raw=False):
    output = subprocess.check_output(
        ["git", "--no-optional-locks", *args], input=data, cwd=cwd
    )
    return output if raw else output.decode("utf-8", "replace").rstrip()


def patch_index(refs):
    text = git(
        "log",
        "--no-merges",
        "--no-ext-diff",
        "--no-renames",
        "-p",
        *refs,
        "^" + BASES[0],
        raw=True,
    )
    return {
        sha: patch
        for patch, sha in (
            line.split() for line in git("patch-id", "--stable", data=text).splitlines()
        )
    }


def graph(target):
    refs = dict(
        line.split()
        for line in git(
            "for-each-ref",
            "--format=%(refname:short) %(objectname)",
            "refs/heads",
            "refs/remotes",
        ).splitlines()
    )
    merged = set(
        git(
            "for-each-ref",
            "--merged=" + target,
            "--format=%(refname:short)",
            "refs/heads",
            "refs/remotes",
        ).splitlines()
    )
    branches = {k: dict(head=v, ancestor=k in merged) for k, v in refs.items()}
    patches = patch_index(list(set(refs.values())) + [target])
    integrated = {
        patches[k]: k
        for k in git("rev-list", target, "^" + BASES[0]).splitlines()
        if k in patches
    }
    for ref, info in branches.items():
        if info["ancestor"]:
            continue
        info["side"] = {
            sha: integrated.get(patches.get(sha))
            for sha in git(
                "rev-list", "--reverse", info["head"], "^" + target
            ).splitlines()
        }
    return branches, integrated


def compare(a, b):
    if git("merge-base", a, b) != git("rev-parse", a):
        raise ValueError(f"{a} is not ancestral to {b}")
    files = git("diff", "--numstat", a, b).splitlines()
    return dict(
        base=git("rev-parse", a),
        head=git("rev-parse", b),
        commits=int(git("rev-list", "--count", f"{a}..{b}")),
        stats=git("diff", "--shortstat", a, b).strip(),
        changes=files,
        deleted=git("diff", "--name-only", "--diff-filter=D", a, b).splitlines(),
        reverts=git("log", "--grep=^Revert", "--oneline", f"{a}..{b}").splitlines(),
    )


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archive(path):
    sha = digest(path)
    expected = (
        path.with_suffix(".zip.sha256")
        .read_text(encoding="utf-8-sig")
        .split()[0]
        .lower()
    )
    if sha != expected:
        raise ValueError(f"{path}: archive digest mismatch")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        (meta,) = [
            n for n in names if n.startswith("config/wave") and n.endswith(".json")
        ]
        d = json.loads(z.read(meta).decode("utf-8-sig"))
        if sorted(names) != sorted([meta, *d["sha256"]]):
            raise ValueError(f"{path}: member mismatch")
        keep = {}
        for name, value in d["sha256"].items():
            with z.open(name) as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != value.lower():
                raise ValueError(f"{path}: {name} mismatch")
            if name.endswith((".exe", ".vta")):
                keep[name] = actual
        return dict(
            revision=d["revision"], sha256=sha, entries=len(names) - 1, payload=keep
        )


def unpacked(path):
    d = json.loads(path.read_text(encoding="utf-8-sig"))
    entries = d.get("sha256") or {d["setup"]: d["setupSha256"]}
    base = path.parent.parent if "sha256" in d else path.parent
    for name, value in entries.items():
        member = (base / name).resolve()
        if not member.is_relative_to(base.resolve()) or digest(member) != value.lower():
            raise ValueError(f"{path}: {name} mismatch")
    return dict(revision=d.get("revision") or d["commit"], entries=len(entries))


def mountain_assets(target):
    result = {}
    for name in ("Mountain_Albedo.png", "Mountain_Norm.png", "mountain.r32"):
        key = "assets/" + name
        expected = git("show", target + ":" + key).split("sha256:")[1].split()[0]
        path = ROOT / key
        actual = digest(path) if path.is_file() else None
        result[key] = dict(
            expected=expected, actual=actual, materialized=actual == expected
        )
    return result


def inspect(integrated, evidence):
    roots = {}
    for section in git("worktree", "list", "--porcelain").split("\n\n"):
        fields = dict(
            line.split(" ", 1) for line in section.splitlines() if " " in line
        )
        p = Path(fields["worktree"])
        info = dict(
            head=fields["HEAD"],
            branch=fields.get("branch"),
            status=git("status", "--porcelain", cwd=p).splitlines(),
        )
        if info["status"]:
            patch = git("diff", "--no-ext-diff", "HEAD", cwd=p, raw=True)
            if patch:
                pid = git("patch-id", "--stable", data=patch).split()[0]
                info.update(patch=pid, match=integrated.get(pid))
        if evidence:
            art = p / "artifacts/ISOLITH"
            info["archives"] = {
                str(f.relative_to(p)): archive(f)
                for name in ("Wave41/release", "Wave5/release", "Wave5/editors")
                for f in (art / name).glob("ISOLITH-*.zip")
            }
            inputs = [
                *p.glob("assets/scenes/Mountain.layers/*.voxel"),
                *p.glob("tests/data/*.trace"),
                *art.glob("Wave4/*/config/wave4.json"),
                *art.glob("0.3.0/*/build-manifest.json"),
                *art.glob("0.3.0/*/*Setup.exe"),
                *art.glob("Wave4/run-20261225-223933/dx-live.layers/*/*.vta"),
                *art.glob("Wave41/mountain/MountainVirtual.layers/*/*.vta"),
            ]
            info["inputs"] = {str(f.relative_to(p)): digest(f) for f in inputs}
            info["unpacked"] = {
                str(f.relative_to(p)): unpacked(f)
                for f in inputs
                if f.suffix == ".json"
            }
        roots[str(p)] = info
    return roots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--target", default=BASES[-1])
    parser.add_argument(
        "--evidence",
        action="store_true",
        help="Hash local fixtures and verify historical archives",
    )
    opts = parser.parse_args()
    target = git("rev-parse", opts.target + "^{commit}")
    branches, merged = graph(target)
    result = dict(
        target=target,
        stages=[compare(a, b) for a, b in zip(BASES, BASES[1:])],
        branches=branches,
        worktrees=inspect(merged, opts.evidence),
        lfs=mountain_assets(target),
    )
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    opts.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
