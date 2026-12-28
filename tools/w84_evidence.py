"""Generate or extend the local development evidence for completed Wave 8.4 runs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import subprocess
import sys

from vg84_geometry import rows, summarize
from w84_resources import inventory
from w84_path import write_rows


def tool(name, *args):
    subprocess.run([sys.executable, '-B', Path(__file__).with_name(name+'.py'), *args], check=True)


def media(folder):
    samples = defaultdict(list)
    for row in rows(folder/'timeline.csv'):
        if row['lane'].startswith('GPU Graphics'):
            frame = int(row['frame'])
            step, tick = divmod(frame-48, 24)
            if 0 <= step < 8 and tick >= 8:
                samples[step,row['name']].append((int(row['end_us'])-int(row['begin_us']))/1000)
    stages = [1,2,3,4,6,4,3,2]
    write_rows(folder/'stages.csv', [
        dict(first=56+step*24, last=71+step*24, stage=stages[step], operation=name,
             frames=len(values), median_ms=statistics.median(values), max_ms=max(values))
        for (step,name),values in sorted(samples.items())])


def main(root, sides, full, gallery):
    # Exclude incomplete runs. Never invoke an editor or touch an input asset here.
    eligible = defaultdict(list)
    geometry, memory, coverage = [], [], []
    for path in sorted(root.glob('*/*/times.json')):
        folder = path.parent
        side, case = folder.parent.name, folder.name
        meta = json.loads((folder/'run.json').read_text())
        if meta['code'] or meta['trace']=='off':
            continue
        if not sides or side in sides:
            if full or not (root/'paths'/(side+'-'+case+'.js')).exists():
                eligible[side].append(case)
            if case=='Media':
                media(folder)
            if (folder/'resources.tsv').exists() and (full or not (folder/'resources.json').exists()):
                inventory(folder/'resources.tsv')
            if (folder/'timeline.csv.masks.csv').exists() and (full or not (folder/'geometry.json').exists()):
                summarize(folder)
        key = dict(side=side,route=case)
        if (folder/'geometry.json').exists():
            for name,g in json.loads((folder/'geometry.json').read_text())['passes'].items():
                geometry.append(dict(**key,operation=name,frames=g['frames'],queries=g['hw_frames'],
                                     mismatches=g['hw_mismatches'],**g['median']))
        if (folder/'resources.json').exists():
            memory.append(dict(**key,**json.loads((folder/'resources.json').read_text())))
        if (folder/'lod.csv').exists():
            frames = [r for r in rows(folder/'lod.csv') if int(r['frame'])>=32]
            losses = [int(r['lost']) for r in frames if int(r['sameView'])]
            coverage.append(dict(**key,samples=len(frames),same_view=len(losses),
                                 loss_frames=sum(v>0 for v in losses),max_loss=max(losses,default=0)))
    for side,cases in eligible.items():
        tool('w84_path',root,side,*cases)
    for name,data in [('submissions',geometry),('memory',memory),('coverage',coverage)]:
        if data:
            write_rows(root/(name+'.csv'),data)
    for side in ['Response','Latency','RefImages','FinalImages']:
        if sides and side not in sides:
            continue
        if (root/side/'Height/times.json').exists() and (root/'RefImages/HeightControl/lod.csv').exists():
            tool('vg821_latency',root/side,root/'detail'/side,'--controls',root/'RefImages')
    if gallery:
        tool('w84_publication',root)
        args=[]
        for a,b in [('RefImages','FinalImages'),('CineRef','CineReview')]:
            if (root/a).exists() and (root/b).exists():
                args.extend(['--pair',a,b])
        if args:
            tool('w84_gallery',root,*args)
    tool('w84_summary',root)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports',type=Path)
    parser.add_argument('sides',nargs='*')
    parser.add_argument('--refresh',action='store_true',help='Recompute even previously exported traces')
    parser.add_argument('--gallery',action='store_true',help='Rebuild official image pairs with Pillow')
    args=parser.parse_args()
    main(args.reports,args.sides,args.refresh,args.gallery)
