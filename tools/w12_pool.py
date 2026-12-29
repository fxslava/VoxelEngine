"""Run inside isolith_slot.ps1 benchmark, from integration, with a built DX12 editor."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from w12_residency import route

BUDGETS = (8, 64, 128, 256, 512)
TAIL = 64
FRAMES = 125 + TAIL


def settings(mib, fields):
    # Preserve the original flat, narrow, non-refined control for this comparison.
    flags = dict(MATERIALS='1', MATERIAL_POLICY='1', MATERIAL_WIDE='0', MATERIAL_CHUNK='0',
                 SECTION_TRACE='1', MATERIAL_COVERAGE='1')
    if mib:
        flags.update(GEO_ENABLE='1', GEO_TILING='8', GEO_FIELDS=str(fields.resolve()), GEO_BATCH='1536', GEO_EVAL='1',
                     MATERIAL_POOL_MIB=str(mib), GRASS_MODE='0', GRASS_PROFILE='1')
    else:
        flags.update(GEO_ENABLE='0', MATERIAL_MIB='8')
    return {'ISOLITH_'+k:v for k,v in flags.items()}


def run(folder, fields, budgets):
    if not fields.is_file():
        raise FileNotFoundError(fields)
    folder.mkdir(parents=True, exist_ok=True)
    path=folder/'path.json'
    if path.exists():
        if json.loads(path.read_text())!=route():
            raise ValueError(f'Unexpected replay at {path}')
    else:
        path.write_text(json.dumps(route(), indent=2))
    for mib in budgets:
        out=folder/(f'pool{mib}' if mib else 'coverage8b')
        frames=FRAMES if mib else 125
        flags=settings(mib,fields)
        env={k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
        env.update(flags)
        subprocess.run([sys.executable,'-B','tools/w9_run.py',out,'--trace','--frames',
                        str(frames),'--script',path], check=True, env=env)
        receipt=json.loads((out/'Mountain/run.json').read_text())
        flags['ISOLITH_SECTION_TRACE']=str(out/'Mountain/section.csv')
        if not receipt['ok'] or not flags.items()<=receipt['env'].items():
            raise RuntimeError(f'Replay receipt mismatch in {out}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('fields',type=Path,help='Granite Mountain.vvf')
    parser.add_argument('--budgets',type=int,nargs='+',default=[*BUDGETS,0],
                        help='Physical MiB. Zero selects the legacy 8 MiB control.')
    args=parser.parse_args()
    run(args.folder.resolve(),args.fields,args.budgets)
