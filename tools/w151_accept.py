"""Check a finished native replay suite. Run from the integration worktree."""
import csv
import json
from pathlib import Path
import re
import subprocess

from w151_metrics import summarize, read_metrics, segment
from w151_understory import verify
from w151_run import digest
from w15_paint import analyze

root = Path.cwd()
slot = root.parent
reports = slot/'reports'


def require(test, detail):
    if not test:
        raise ValueError(detail)


def collection():
    entries = subprocess.check_output(
        ['git','lfs','ls-files','-l','-I','Wave15Vegetation/**'], text=True).splitlines()
    require(len(entries)==100, 'Expected 100 vegetation files')
    manifest = {}
    for entry in entries:
        oid, flag, name = entry.split(' ',2)
        require(flag=='*' and digest(Path(name))==oid, 'Unresolved or corrupt '+name)
        manifest[name]=oid
    return manifest


def receipt(folder):
    r = json.loads((folder/'run.json').read_text())
    require(r.get('exit')==0, str(folder))
    require(digest(Path(r['command'][0]))==r['exe'], 'Stale binary '+str(folder))
    return r


def trace(folder):
    receipt(folder)
    with (folder/'grass.csv').open() as f:
        return {int(row['frame']):row for row in csv.DictReader(f)}


def anchor(r):
    return tuple(int(r[k]) for k in ('anchorCount','anchorXor','anchorSum'))


def stable():
    rows = trace(reports/'voxel'/'stability')
    before = anchor(rows[65])
    require(before[0]>0 and anchor(rows[120])[0]==0,'Expected complete exit from probe region')
    require(before==anchor(rows[225]),'Regenerated roots differ')
    result = {'eviction':before}
    for scene in ('mixed-full-1080','mixed-caves-full-1080'):
        rows = trace(reports/'voxel'/scene)
        values = {anchor(rows[i]) for i in range(36,111)}
        require(len(values)==1 and next(iter(values))[0]>0, 'Anchor changed along '+scene)
        result[scene]=next(iter(values))
    return result


def main():
    output = {'collection':collection()}
    bakes=json.loads((reports/'bakes.json').read_text())
    require(len(bakes)==9 and sum(v['views'] for v in bakes.values())==58,'Incomplete bake validation')
    metrics = summarize(reports)
    for y in (1080,1440):
        for light in ('full','simple'):
            for scene in ('','-caves'):
                for mode in ('grass','mixed'):
                    name=f'{mode}{scene}-{light}-{y}'
                    case=metrics['cases'][name]
                    require(case['matched'],(name,case['issues']))
                    for side in ('control','voxel'):
                        receipt(reports/side/name)
                        run=case[side]
                        if side=='control' and light=='simple':
                            require(not run['grassActive'],name)
                            continue
                        require(run['flight']['patches'][0]>0,name)
                        if mode=='mixed':
                            require(all(run['flight'][k][3]>0 for k in ('mesh0','mesh1','mesh2','billboards')),name)
    require(metrics['cases']['stress-full-1080']['matched'], 'Stress inputs differ')
    for name in ('legacy-full-1080','stress-saturation-1080','stress-saturation-native-1080'):
        case=metrics['cases'][name]
        require(not case['issues'], case['issues'])
        receipt(reports/'voxel'/name)
        output[name]=max((r for r in case['voxel']['series'] if 36<=r['frame']<=110),
                         key=lambda r:r['instances'])
    output['anchor']=stable()
    for name in ('audit','audit-caves'):
        samples=json.loads((reports/'checks'/name/'audit.json').read_text())
        require(len(samples)==71 and all(p['clear'] for p in samples),name)
        output[name]=len(samples)
    for side in ('control','voxel'):
        home=reports/side
        for name in ('paint-timed','paint-visual'):
            receipt(home/name)
            analyze(home/name/'input.csv')
        for name in ('inspect-visual','reload-visual','meadow-lod','mixed-caves-visual','excavate-visual'):
            receipt(home/name)
            require(any((home/name).glob('frame-*.png')),name)
        edits=metrics['edits']['paint-timed'][side]
        require(edits['color']['admissionChunks'][3]==0,'Tint invalidated admission')
        require(0<edits['density']['admissionChunks'][3]<edits['density']['chunks'][0], 'Nonlocal admission')
        for k in ('density','color'):
            require(edits[k]['totalGenerated']==edits[k]['totalGeometry']==0, 'Unexpected rebuild during '+k)
        output[side+'Brush']={k:edits[k]['totalGenerated'] for k in ('density','color')}
    demo=reports/'demos'
    verify(slot/'demos/Understory.scene', demo/'audit/engine.log')
    for case in ('audit','tour','flight','move','excavate','calcite'):
        r=receipt(demo/case)
        require(r['source']==digest(slot/'demos/Understory.scene'),case)
    build=demo/'build'
    log=(build/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    require('--save-scene: wrote' in log and 'Frame limit reached' in log, 'Missing scene publication')
    output['savedScene']=digest(slot/'demos/Understory.scene')
    replay=reports/'seedless'/'flight'
    require(receipt(replay)['source']==output['savedScene'],'Seedless scene changed')
    a,b=trace(demo/'flight'),trace(replay)
    for i in range(60,237):
        require(anchor(a[i])==anchor(b[i]) and int(b[i]['anchorCount'])>0, ('Seedless probe',i))
        require(all(a[i][k]==b[i][k] for k in ('s6','s7','meshTriangles','draw0','mesh0')), ('Seedless counts',i))
    output['seedlessFrames']=177
    rows,_=read_metrics(demo/'flight',receipt(demo/'flight'))
    output['caveFlight']=segment([rows[i] for i in range(60,237)])
    for case in ('move','excavate'):
        rows=trace(demo/case)
        names=json.loads((demo/case/'captures.json').read_text())
        views=[int(re.search(r'frame-(\d+)',s)[1])-1 for s in names.values()]
        output[case]=[{k:int(rows[f][k]) for k in ('frame','s6','s7','anchorCount','anchorXor','mesh0','draw0')}
                      for f in views]
        output[case+'Refresh']=[{k:int(r[k]) for k in ('frame','composed','retired','s0','s1','surfacePages')}
                               for f,r in rows.items() if f>60 and int(r['retired'])]
        samples=[(rows[f]['s6'],rows[f]['s7'],anchor(rows[f])) for f in sorted(views)]
        require(len(samples)==4 and samples[0]!=samples[1] and samples[:2]==samples[2:],case+' history')
        refresh=output[case+'Refresh']
        require(refresh and all(0<r['retired']<r['surfacePages'] for r in refresh),case+' global refresh')
    (reports/'validation.json').write_text(json.dumps(output,indent=2))
    print('Verified control and voxel timing matrix, collection, field replay, root probe and demos')


if __name__=='__main__':
    main()
