"""Validate generated Wave 8.3 reports independently of the editor and HTML viewers."""
from pathlib import Path
import argparse
import csv
import json


def verify(root):
    runs=json.loads((root/'runs.json').read_text())
    indexed={(r['mode'],r['case']):r for r in runs}
    expected={'Height','Cave','CaveClay','Clay','Boundary','Smooth','Empty','Flight',
              'Flight128','Flight256','CaveFlight','Clay256'}
    catalog=json.loads((root/'paths/catalog.js').read_text().split('=',1)[1].rstrip(';'))
    def check(v,reason):
        if not v:
            raise ValueError(reason)
    for mode in ('Control','Combined'):
        check(expected.issubset({c for m,c in indexed if m==mode}),mode+' missing routes')
    for key in ('V16','V24','V32','V48','Append','Fit','Wide','Adaptive','Clean','Timed','Repeat','Fast','NoShot','Physical','Focus','FocusPhysical'):
        check((key,'Height') in indexed,'missing '+key)
    for case in ('Flight128','Flight256'):
        check(('Physical',case) in indexed,'missing equal-budget '+case)
    for (mode,case),r in indexed.items():
        name=mode+'-'+case
        folder=root/'detail'/mode/case
        receipt=json.loads((folder/'run.json').read_text())
        check(not receipt['code'] and receipt['trace']==r['trace'],name+' incomplete')
        check(receipt['sha256']==json.loads((root/'detail/Control/Height/run.json').read_text())['sha256'],name+' build')
        if r['trace']=='off':
            continue
        check(r['frames']==len(r['per_frame']),name+' frame count')
        check(r['memory']['Mesh pair bytes']==r['pair'],name+' allocation mismatch')
        check(r['memory']['Retired vertex bytes']==0,name+' unexpected resize')
        check(not r['uncovered'],name+' rejected cover')
        check(r['groups'].get('density',0)==281*r['pages'],name+' density groups')
        check(r['groups'].get('emission',0)==128*r['pages'],name+' emission groups')
        check(r['vertices']%3==0,name+' triangle count')
        if mode!='Control':
            check((folder/'pair.json').is_file(),name+' pair missing')
        if r['trace']!='full':
            continue
        check(name in catalog and (root/'paths'/(name+'.js')).is_file(), name+' Gantt')
        timeline=json.loads((root/'paths'/(name+'.json')).read_text())
        check(len(timeline['samples'])>=r['frames']-5,name+' missing graphics samples')
        if case.startswith('Cave'):
            check('generation 288 ' in (folder/'engine.log').read_text(errors='replace'),name+' revision')
        for n in r['images']:
            check((folder/f'frame-{n}.png').stat().st_size>10000,name+' screenshot')
        audit=r.get('audit',{})
        check(not audit.get('problems') and not audit.get('allocation_errors'),(name,audit))
        check(not audit.get('counts',{}).get('partial_groups'),name+' partial group')
        if case in ('Height','CaveClay','Clay','Boundary','Smooth','Clay256'):
            check(audit and r['matches'],name+' missing sculpt audit')
        print(name,r['coverage']['lost_frames'],'same-view loss frames',
              audit.get('counts',{}).get('partial_groups',0),'partial focus groups')
    with (root/'micro.csv').open() as f:
        rows=list(csv.DictReader(f))
    check(len(rows)==11 and len({r['vertices'] for r in rows})==1,'fixed work sweep')
    check({int(r['width']) for r in rows}=={1,2,4,8,16,32,64},'batch sweep')
    with (root/'formats.csv').open() as f:
        formats=list(csv.DictReader(f))
    check({int(r['stride']) for r in formats}=={60,48,32,24,16} and
          len({r['positions'] for r in formats})==1,'position mismatch')
    print(len(indexed),'runs,',len(catalog),'timelines,',len(rows),'micro configurations')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    verify(parser.parse_args().root)
