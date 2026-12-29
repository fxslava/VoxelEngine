"""Exercise the production field brush, regeneration and excavation under the adapter lock."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image
from w121_replay import configure, shot, replay

FIELD = 'Reddish Granite / ridge'
CENTRE = [-44.921875,-5.078125,685.546875]
POSE = [CENTRE[0],42,CENTRE[2]-.05,1.5697,49]


def probe(frame,value):
    return dict(op='fieldProbe',field=FIELD,center=CENTRE,expected=value,atFrame=frame)


def pair(frame,label):
    return [dict(op='geology',atFrame=frame-2,view=0),shot(frame,label),
            dict(op='geology',atFrame=frame+1,view=32),shot(frame+3,label+' ridge')]


def exercise(root):
    configure(root,256,.5,4096)
    save=root/'brush/painted/fields.vvf'
    edits=[probe(30,0), *pair(96,'original'),
           dict(op='fieldDab',atFrame=104,field=FIELD,center=CENTRE,radius=9,value=[1,0,0,0]),
           probe(105,1),*pair(160,'paint'),
           dict(op='fieldUndo',atFrame=168),probe(169,0),*pair(224,'undo'),
           dict(op='fieldRedo',atFrame=232),probe(233,1),*pair(288,'redo'),
           dict(op='geology',atFrame=293,view=0),dict(op='fieldSave',atFrame=295)]
    replay(root/'brush',306,POSE,edits,True)
    assert save.is_file()
    os.environ['ISOLITH_GEO_FIELDS']=str(save)
    reopen=[probe(24,1), *pair(96,'reload'),
            dict(op='geology',atFrame=104,tiling=1),*pair(160,'one'),
            dict(op='geology',atFrame=168,tiling=8),*pair(224,'eight'),
            dict(op='voxel',atFrame=232,dabs=[dict(tool='subtract',center=CENTRE,radius=7,strength=1)]),
            probe(250,1),*pair(320,'cut')]
    replay(root/'reopen',330,POSE,reopen,True)
    # A complete fine view fits the reduced pool, two disjoint views do not.
    configure(root,128,.5,4096)
    from w12_tiling import POSES
    near=POSES['Close']
    moves=[shot(112,'first'),dict(op='teleport',atFrame=115,eye=POSES['Eye'][:3]),
           shot(208,'away'),dict(op='teleport',atFrame=212,eye=near[:3]),shot(336,'return')]
    replay(root/'evict',342,near,moves,True)


def audit(root):
    data={}
    for folder in ['paint','reopen','evict']:
        p=root/('brush' if folder=='paint' else folder)
        receipt=json.loads((p/'run.json').read_text())
        assert receipt['ok']
        if folder=='reopen':
            assert Path(receipt['env']['ISOLITH_GEO_FIELDS'])==root/'brush/painted/fields.vvf'
        log=(p/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
        assert '[Geology] Loaded four' in log
        actions=json.loads((p/'actions.json').read_text())
        rows={int(r['frame']):r for r in csv.DictReader((p/'materials.csv').open())}
        data[folder]=dict(evictions=sum(int(r['evicted']) for r in rows.values()),
                          invalidations=sum(int(r['invalidated']) for r in rows.values()),
                          refreshed=sum(int(r['refreshed']) for r in rows.values()),captures={})
        for a in actions:
            if a['op']!='capture':
                continue
            frame=a['atFrame']+1
            r=rows[frame]
            assert f"[ModelCapture] {a['label']} frame {frame}" in log
            data[folder]['captures'][a['label']]=dict(file=f'{p.name}/frame-{frame}.png',
                exact=int(r['exact_pixels'])/max(1,int(r['visible_pixels'])))
        if folder=='evict':
            data[folder]['returnJobs']=sum(int(r['generated']) for i,r in rows.items() if i>=213)
    def rgb(label):
        for case in data.values():
            if label in case['captures']:
                return np.asarray(Image.open(root/case['captures'][label]['file']).convert('RGB')).astype(int)
        raise KeyError(label)
    compare={}
    for a,b in [('original','paint'),('original','undo'),('paint','redo'),('redo','reload'),
                ('undo','redo'),('redo','eight'),('original','reload'),('reload','eight'),
                ('one','eight'),('eight','cut'),('first','return')]:
        for suffix in ([''] if a=='first' else ['',' ridge']):
            diff=np.abs(rgb(a+suffix)-rgb(b+suffix))
            compare[a+' vs '+b+suffix]=dict(mae=float(diff.mean()),changed=int(diff.any(2).sum()),
                centreMAE=float(diff[280:440,560:720].mean()),
                outerMAE=float(diff[:,np.r_[:160,1120:1280]].mean()))
    payload=dict(cases=data,comparison=compare)
    (root/'edit-check.json').write_text(json.dumps(payload,indent=2))
    print(json.dumps(compare,indent=2))
    assert data['evict']['evictions'] and data['evict']['returnJobs']
    assert data['paint']['invalidations'] and data['paint']['refreshed']
    assert compare['original vs paint']['centreMAE']>1
    assert compare['original vs paint ridge']['outerMAE']==0
    for pair_name in ['original vs undo','paint vs redo','redo vs reload']:
        assert compare[pair_name+' ridge']['changed']==0
    assert compare['one vs eight ridge']['mae']==0
    assert compare['undo vs redo']['outerMAE']==0
    assert compare['original vs reload']['outerMAE']==0
    assert compare['redo vs eight']['changed']==0
    assert all(c['exact']==1 for case in data.values() for c in case['captures'].values())
    assert compare['eight vs cut']['centreMAE']>0


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--audit-only',action='store_true')
    a=p.parse_args()
    if not a.audit_only:
        exercise(a.out.resolve())
    audit(a.out.resolve())
