"""Inspect the actual DXIL consumed by D3D12 without recompiling any shaders."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import re
import gzip
import hashlib
import json


ID = r'%[\w$.-]+'
LABEL = re.compile(r'^(?:; <label>:(\d+)|([\w$.-]+):)')
FP = re.compile(r'^(?:fadd|fsub|fdiv|fmul|frem|fneg)\b|@dx\.op\.tertiary\.\w+\(i32 (?:46|47),')
MEM_READ = re.compile(r'@dx\.op\.(?:bufferLoad|rawBufferLoad|textureLoad|sample)')
MEM_WRITE = re.compile(r'@dx\.op\.(?:bufferStore|rawBufferStore|textureStore)')


def parse(text):
    """Split optimized DXC output into numbered blocks with optional phi nodes."""
    bodies = re.findall(r'^define void @.*?\{\n(.*?)^\}', text, re.S | re.M)
    if len(bodies) != 1:
        raise ValueError(f'Expected one compute entry, got {len(bodies)}')
    blocks = {'%0': []}
    current = '%0'
    for line in bodies[0].splitlines():
        if label := LABEL.match(line):
            current = '%' + (label[1] or label[2])
            blocks.setdefault(current, [])
        elif statement := line.split(';', 1)[0].strip():
            dest, _, op = statement.rpartition(' = ')
            blocks[current].append((dest, op))
    if not blocks['%0']:
        del blocks['%0']
    if not blocks:
        raise ValueError('No DXIL instructions')
    return blocks


def pressure(blocks):
    """Peak live SSA definitions, with predecessor-specific phi uses."""
    definitions = {d for block in blocks.values() for d, _ in block if d}
    successors = defaultdict(set)
    edge_uses = defaultdict(set)
    local = defaultdict(list)
    uses = defaultdict(set)
    defs = defaultdict(set)
    for name, block in blocks.items():
        for dest, op in block:
            successors[name].update(re.findall(r'label (' + ID + ')', op))
            operands = set()
            if op.startswith('phi '):
                pairs = re.findall(r'\[\s*([^,]+),\s*(' + ID + r')\s*\]', op)
                if not pairs:
                    raise ValueError(f'Unrecognized phi {op}')
                for arg, pred in pairs:
                    if pred not in blocks:
                        raise ValueError(f'Missing predecessor {pred}')
                    if arg in definitions:
                        edge_uses[pred, name].add(arg)
            else:
                operands = definitions.intersection(re.findall(ID, op))
            uses[name].update(operands - defs[name])
            if dest:
                defs[name].add(dest)
            local[name].append((dest, operands))
        if not successors[name].issubset(blocks):
            raise ValueError(f'Missing successor of {name}')
    incoming = {name: set() for name in blocks}
    outgoing = {}
    changed = True
    while changed:
        changed = False
        for name in reversed(blocks):
            outgoing[name] = set().union(*(incoming[s] | edge_uses[name, s] for s in successors[name]))
            new = uses[name] | (outgoing[name] - defs[name])
            if new != incoming[name]:
                incoming[name] = new
                changed = True
    peak = 0
    for name in blocks:
        live = outgoing[name].copy()
        peak = max(peak, len(live))
        for dest, operands in reversed(local[name]):
            live.discard(dest)
            live.update(operands)
            peak = max(peak, len(live))
        assert live == incoming[name]
    return peak


def count(text):
    blocks = parse(text)
    ops = [op for block in blocks.values() for _, op in block]
    arithmetic = [op for op in ops if FP.search(op)]
    return dict(
        dxil_ops=len(ops),
        blocks=len(blocks),
        live_peak=pressure(blocks),
        branches=sum(op.startswith('br i1 ') for op in ops),
        selects=sum(op.startswith('select ') for op in ops),
        fp16=sum(bool(re.search(r'\bhalf\b', op)) for op in arithmetic),
        fp32=sum(bool(re.search(r'\bfloat\b', op)) for op in arithmetic),
        vector_fp=sum(bool(re.search(r'<\d+ x (?:half|float)>', op)) for op in arithmetic),
        conversions=sum(op.startswith(('fptrunc ', 'fpext ')) for op in ops),
        reads=sum(bool(MEM_READ.search(op)) for op in ops),
        writes=sum(bool(MEM_WRITE.search(op)) for op in ops),
    )


def inspect(archive, root):
    for candidate in json.loads((archive / "registry.json").read_text()):
        name = candidate["id"]
        build = json.loads((root / name / "build.json").read_text())
        if build["commit"] != candidate["commit"] or build["stages"].keys() != candidate["stages"].keys():
            raise ValueError(f'{name} does not match registry')
        for stage, meta in build["stages"].items():
            file = Path(name) / f'{stage}.ll.gz'
            old, new = (gzip.decompress((d / file).read_bytes()).decode() for d in (archive, root))
            obj = (root / name / f'{stage}.dxil').read_bytes()
            if hashlib.sha256(obj).hexdigest() != meta["hash"]:
                raise ValueError(f'{file} object changed')
            counters = count(new)
            if counters["dxil_ops"] != meta["instructions"]:
                raise ValueError(f'{file} instruction count mismatch')
            same_body = parse(old) == parse(new)
            yield dict(id=name, stage=stage, **counters, same_body=int(same_body), sha256=meta["hash"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    rows = list(inspect(here.parents[1] / "uhd630/evo", args.root))
    with (here / "dxil.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
