"""Audit the editor matrix, retain compact receipts and compare like-for-like output errors."""
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
EVO = HERE.parent/'uhd630/evo'
IDS = ('Ref','X6','P7a','X4','P16','P14b')
SCENES = ('Mountain','MountainCaves')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def matched():
    qualities = {f'p{n}':read(HERE/f'matched{n}-quality.json') for n in (512,2048)}
    rows = []
    for item in read(EVO/'registry.json'):
        key = item['qualitySet']
        old = item['quality']
        new = qualities[key][item['id']]
        assert old['samples']==new['samples']
        row=dict(id=item['id'],dataset=key,samples=new['samples'])
        for metric in ('different_bytes','normal_deg_mean','delta_e76_mean','ao_mean',
                       'height_relative_mean','seam_height_max','pal_tv'):
            row['uhd_'+metric] = old[metric]
            row['rtx_'+metric] = new[metric]
        rows.append(row)
    table(HERE/'quality-comparison.csv',rows)


def validate_runs(root):
    with (HERE/'editor.csv').open() as f:
        summary=list(csv.DictReader(f))
    expected=set(itertools.product(SCENES, (256,512),(.5,1), (1,), ('P7a','P14b')))
    assert len(summary)==len(expected)
    assert len({r['exe'] for r in summary})==1
    receipts=[]
    with gzip.open(HERE/'per-frame.csv.gz','rt') as f:
        frames=csv.DictReader(f)
        for row in summary:
            key=row['scene'],int(row['mib']),float(row['tpp']),int(row['repeat']),row['id']
            expected.remove(key)
            scene,mib,tpp,trial,name=key
            folder=root/'integrated'/f'224-{scene}-{mib}-{tpp:g}-{trial}-{name}'
            receipt=read(folder/'run.json')
            env=receipt['env']
            assert receipt['ok'] and receipt['exe']==row['exe']
            assert 'syncInterval=0 presentFlags=0x200' in row['present'] and 'frameLimiter=none' in row['present']
            assert env['ISOLITH_VSYNC']=='0' and env['ISOLITH_GEO_TILING']=='8'
            assert float(env['ISOLITH_GEO_TEXELS'])==tpp and int(env['ISOLITH_MATERIAL_POOL_MIB'])==mib
            assert int(env['ISOLITH_GEO_BATCH'])==int(row['budget'])
            assert '--capture-dir' not in receipt['command'] and 'assets/scenes/'+scene+'.scene' in receipt['command']
            log=(folder/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
            assert log.count('teleport ok=true')==36 and 'DX12 Compute | NVIDIA GeForce RTX 5070' in log
            batch=[next(frames) for _ in range(265)]
            assert all(all(b[k]==row[k] for k in ('scene','mib','id','tpp','repeat')) and int(float(b['frame']))==i
                       for i,b in enumerate(batch,1))
            last=max((i for i,b in enumerate(batch[:224],1) if b['visible_pixels']!=b['exact_pixels']
                      or not float(b['visible_pixels'])),default=0)
            assert row['exact_frame']==(str(last+1) if last<224 else '')
            for phase,a,z in [('cold',0,12),('fill',0,224),('warm',192,224),('near',224,248),('flight',248,260)]:
                window=batch[a:z]
                times=[float(b['gpu_frame_ms']) for b in window]
                assert np.allclose(np.percentile(times,[50,95,99]),[float(row[f'{phase}_p{q}']) for q in (50,95,99)],atol=1e-6)
                assert abs(sum(float(row[phase+'_'+k]) for k in ['exact','fallback','missing'])-1)<1e-8
                pages=sum(float(b['published']) for b in window)
                assert pages==int(row[phase+'_published'])
                if pages:
                    assert abs(float(row[phase+'_us'])*pages-sum(float(b['gpu_us']) for b in window))<1e-5
            files=['run.json','actions.json','engine.log','materials.csv','profile.csv.frames.csv']
            receipts.append(dict(case=folder.name,seconds=receipt['seconds'],exe=row['exe'],
                                 settings=env,command=receipt['command'],present=row['present'],
                                 sha256={s:digest(folder/s) for s in files}))
        assert next(frames,None) is None
    assert not expected and len({r['sha256']['actions.json'] for r in receipts})==1
    (HERE/'receipts.json.gz').write_bytes(gzip.compress(json.dumps(receipts).encode(),mtime=0))


def gallery(root,archived=False):
    items=[]
    for scene in (*SCENES,'Plates'):
        baseline=None
        for name in IDS:
            if scene=='Plates':
                path=f'plate-{name}.png'
            else:
                key=f'224-{scene}-512-1-1-{name}'
                path=f'visuals/{key}.png'
                folder=root.parent/'shots'/key
                if not archived:
                    assert digest(folder/'frame-224.png')==digest(HERE/path)
                    assert read(folder/'run.json')['ok']
            with Image.open(HERE/path) as image:
                pixels=np.asarray(image.convert('RGB'),dtype=np.int16)
            if baseline is None:
                baseline=pixels
            diff=np.abs(pixels-baseline)
            items.append(dict(id=name,scene=scene,path=path,sha256=digest(HERE/path),
                              changed_pixels=int(np.any(diff,axis=2).sum()),rgb_mae=float(diff.mean())))
    (HERE/'visuals.json').write_text(json.dumps(items,indent=2))


if __name__=='__main__':
    root=Path(sys.argv[1])
    matched()
    validate_runs(root)
    gallery(root,'--use-archived-gallery' in sys.argv)
    print('Verified 49 quality pairs, 16 runs, 4,240 rows and 18 images.')
