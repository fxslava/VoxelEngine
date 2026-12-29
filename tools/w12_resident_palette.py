"""Run independent C++ scalar timings and validate against the supplied CPU verifier."""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import statistics
import subprocess


CASES = [
    ('rock', (0,0,0,0)), ('sandstone', (1,0,0,0)), ('scree', (0,1,0,0)),
    ('sand', (0,0,1,0)), ('rounded', (0,0,0,1)), ('identical', (0,0,.4,.6)),
    ('residual', (.21,.13,.43,.05)), ('oversubscribed', (.9,.14,.62,.4)),
    ('balanced', (.25,.25,.25,.25)), ('rare', (.0005,0,0,0)), ('granite', (1,0,0,0))
]
COMPONENTS = ('bedrock','boulders','gravel','grains')
METHODS = ('normalized','division_free','flattened')
N = 262144


def module(path):
    spec=importlib.util.spec_from_file_location(path.stem,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pack',type=Path,help='Extracted ISOLITH-Wave12 directory')
    parser.add_argument('raw',type=Path,help='Output CSV. Reuse an existing one if --exe omitted')
    parser.add_argument('--exe',type=Path,help='Compiled tools/w12_resident_palette.cpp')
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    ref=module(args.pack/'checks/palette_reference.py')
    palette=module(args.root/'tools/w12_palette.py')
    table=(args.root/'src/shaders/geoModes.hlsli').read_text()
    assert table==palette.emit(), 'Regenerate shader tables'
    assert palette.normalize([(1,0),(2,1),(2,3)])==((2,1.),)
    if args.exe:
        data=''.join(' '.join(map(str,w))+'\n' for _,w in CASES)
        result=subprocess.run([args.exe.resolve()], input=data,text=True,capture_output=True,check=True)
        args.raw.write_text(result.stdout)
    timings={m:[] for m in METHODS}
    counts={m:[0,0,0] for m in METHODS}
    records={}
    mismatch=None
    for kind,*row in csv.reader(io.StringIO(args.raw.read_text())):
        if kind=='mismatch':
            mismatch=int(row[0])
            continue
        if kind=='time':
            method,trial,ns,_=row
            if int(trial)>0:
                timings[method].append(float(ns))
            continue
        assert kind=='hist'
        fixture,component,method=row[:3]
        name,weights=CASES[int(fixture)]
        comp=int(component)
        bank={i:ref.normalized(modes[comp]) for i,modes in enumerate(palette.modes)}
        mask=ref.active([(5 if name=='granite' and i==1 else i,w)
                         for i,w in enumerate(weights,1)])
        distribution=dict(ref.flat(mask,bank))
        histogram=list(map(int,row[6:]))
        assert len(histogram)==len(palette.colors) and sum(histogram)==N
        actual={i:n/N for i,n in enumerate(histogram) if n}
        assert set(actual)==set(distribution), (name,comp,method,actual,distribution)
        error=max(abs(actual[i]-p) for i,p in distribution.items())
        assert error<.005,(name,comp,method,error)
        for i,n in enumerate(row[3:6]):
            counts[method][i]+=int(n)
        assert int(row[5])==N
        if method!='flattened':
            assert int(row[3])==N
        entry=records.setdefault(name+' '+COMPONENTS[comp],dict(
            active_ids=len(distribution),expected=distribution))
        entry[method]=dict(maximum_error=error,frequencies=actual,
                           cdf_reads_per_object=int(row[4])/N)
    assert len(records)==len(CASES)*4 and mismatch==0
    total=N*len(records)
    out=dict(objects_per_path=total,normalized_vs_product_mismatch=mismatch,
             table_sha256=hashlib.sha256(table.encode()).hexdigest(),
             timing='Mixed support CPU scalar lookup including one RGB read, excluding hash. Warmup discarded.',
             methods={})
    for method in METHODS:
        assert len(timings[method])==9
        out['methods'][method]=dict(
            cpu_ns_per_object=statistics.median(timings[method]),trials_ns=timings[method],
            reads_per_object=dict(zip(('mode','cdf','rgb'),[n/total for n in counts[method]])),
            worst_error=max(r[method]['maximum_error'] for r in records.values()))
    out['cases']=records
    print(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
