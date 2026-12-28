"""Verify the assembled offline report, DAG timing identities and coverage gates."""
import argparse
import ast
import csv
from html.parser import HTMLParser
import json
from pathlib import Path
import re


class Links(HTMLParser):
    def __init__(self,root):
        super().__init__()
        self.root=root
        self.n=0

    def handle_starttag(self,tag,attrs):
        for attr,value in attrs:
            if attr not in ('href','src') or value.startswith('#'):
                continue
            assert (self.root/value).is_file(), value
            self.n+=1


def check(root):
    links=Links(root)
    for page in ('index.html','shadows.html','Timeline.html'):
        links.feed((root/page).read_text(encoding='utf8'))
    shots=re.search(r'const frames=(.*);',(root/'shadows.html').read_text(encoding='utf8'))[1]
    files=[root/p for scene in json.loads(shots).values() for group in scene.values() for p in group.values()]
    for path in files:
        assert path.stat().st_size>0,path
    catalog=json.loads((root/'paths/catalog.js').read_text().split('=',1)[1].rstrip(';'))
    count=0
    for route in catalog:
        side,key=route.split('-',1)
        p=root/'paths'/route
        assert p.with_suffix('.js').is_file()
        summary=json.loads(p.with_suffix('.json').read_text())
        finish=[]
        with p.with_suffix('.csv').open(newline='') as stream:
            for r in csv.DictReader(stream):
                assert int(r['id'])==len(finish)
                pred=ast.literal_eval(r['dependencies'])
                if r['resource_previous']:
                    pred.append(int(r['resource_previous']))
                early=max([finish[j] for j in pred]+[0])
                assert early==int(r['earliest_us'])
                assert early+int(r['residual_us'])==int(r['start_us'])
                assert int(r['duration_us'])>=0
                assert not r['slack_us'] or int(r['slack_us'])>=0
                finish.append(int(r['end_us']))
        assert finish[-1]==summary['issues']['observed_us']
        count+=len(finish)
        folder=root/'detail'/side/key
        if (folder/'summary.json').is_file():
            d=json.loads((folder/'summary.json').read_text())
            assert not d['problems'] and not d['allocation_errors'],(route,d['problems'][:3])
            if side=='final' and key in ('Height','Clay','Boundary','CaveClay'):
                assert not d['lost'],(route,len(d['lost']))
    assert sorted(k[7:] for k in catalog if k.startswith('before-'))==sorted(k[6:] for k in catalog if k.startswith('final-'))
    print(f'{len(catalog)} timelines, {count} operations, {len(files)} captures, {links.n} file links verified')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    check(ap.parse_args().folder)
