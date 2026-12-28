"""Build the portable review folder from the locked replays. No GPU work."""
import argparse
from pathlib import Path
import json
import shutil
import re
from analyze_sculpt_families import inspect
from analyze_wave41 import table, records
from vg821_latency import analyze
from vg821_stats import summarize
from vg821_path import export


def process(root,output,side,cases,patch):
    folder=output/'detail'/side
    folder.mkdir(exist_ok=True,parents=True)
    inputs,samples,latency,windows=[],[],{},[]
    captures={}
    for key in cases:
        suite=patch if patch and (root/patch/key/'times.json').is_file() else side
        p=root/suite/key
        if not (p/'times.json').exists():
            raise ValueError(f'No completed run in {p}')
        print(side,key,suite,flush=True)
        dst=folder/key
        dst.mkdir(exist_ok=True)
        captures[key]=p
        windows+=summarize(p,dst)
        for file in ('lod.csv','actions.json','times.json','compute.csv'):
            if (p/file).exists():
                shutil.copyfile(p/file,dst/file)
        log=(p/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
        previews=records(log,'SculptPreview')
        if previews:
            control=root/side/(key+'Control')
            if (root/suite/(key+'Control')/'times.json').exists():
                control=root/suite/(key+'Control')
            if key=='Smooth':
                control=root/side/'ClayControl'
            latency[key]=analyze(p,log,previews,control,inputs,samples)
            result=inspect(p,dst,p/'compute.csv.pages.csv')
            if result['problems'] or result['allocation_errors']:
                print(key,'audit',result['problems'][:3],result['allocation_errors'][:3])
        relevant=[s for s in log.splitlines() if re.search(r'\[(DX12|BrushValidation|SculptPreview|TerrainScript|ModelScript|CSM)\]',s)]
        (dst/'engine-excerpt.txt').write_text('\n'.join(relevant),encoding='utf8')
    table(folder/'latency-events.csv',inputs)
    table(folder/'center.csv',samples)
    table(folder/'windows.csv',windows)
    (folder/'latency.json').write_text(json.dumps(dict(cases=latency),indent=2))
    for k,p in captures.items():
        export(p,output/'paths',side+'-'+k)
    out=output/'paths'
    (out/'catalog.js').write_text('const catalog='+json.dumps(sorted(p.stem for p in out.glob('*-*.js')))+';')
    shutil.copyfile(Path(__file__).with_name('vg821_path.html'),output/'Timeline.html')


def accessories(root,out):
    out.mkdir(exist_ok=True,parents=True)
    for name in ('Intermediate.md','shadow-metrics.json','shadows.html'):
        shutil.copyfile(root/name,out/name)
    for side in ('shadow-before','shadow-after'):
        for p in (root/side).iterdir():
            dst=out/side/p.name
            dst.mkdir(parents=True,exist_ok=True)
            for item in p.iterdir():
                if item.name in ('actions.json','run.json','engine.log') or re.fullmatch(r'frame-\d+\.png',item.name):
                    shutil.copyfile(item,dst/item.name)
    for doc in ('vg-allocation.md','vg-critical-path.md'):
        shutil.copyfile(Path(__file__).parents[1]/'docs'/doc,out/doc)
    overhead=[]
    for mode in ('before','timed-before','clean-before','final','clean-final','timed-final'):
        for key in ('Cave','Flight','Height','Clay'):
            p=root/mode/key
            if (p/'times.json').exists():
                meta=json.loads((p/'run.json').read_text())
                d=json.loads((p/'times.json').read_text())
                for k in ('CPU total','GPU frame'):
                    overhead.append(dict(source=mode,case=key,build=meta['revision'],mode=meta['trace'],
                                        scope=k,seconds=meta['seconds'],**d[k]))
    table(out/'overhead.csv',overhead)
    for side in ('failure','before-failure','after-failure','final-failure','patch-failure'):
        p=root/side/'Height'
        if not (p/'times.json').is_file():
            continue
        dest=out/'replays'/side
        dest.mkdir(exist_ok=True,parents=True)
        pages=p/'compute.csv.pages.csv'
        inspect(p,dest,pages if pages.exists() else None)
        for item in p.iterdir():
            if item.name in ('run.json','times.json','lod.csv') or item.suffix=='.png':
                shutil.copyfile(item,dest/item.name)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('side',choices=['before','final','assets'])
    parser.add_argument('--patch',help='Use all rerun routes present in this later build')
    parser.add_argument('--cases',nargs='+')
    args=parser.parse_args()
    if args.side=='assets':
        accessories(args.root,args.out)
    else:
        cases=args.cases or sorted(d.name for d in (args.root/args.side).iterdir()
                    if (d/'times.json').exists() and not d.name.endswith('Control'))
        process(args.root,args.out,args.side,cases,args.patch)
