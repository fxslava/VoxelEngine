"""Assemble the offline Wave 8.5 evidence index from the selected runs."""
import hashlib
import json
import re
import shutil
from pathlib import Path
import markdown
import numpy as np
import pandas as pd
from w85 import arms, binary, root, settings, slot

base=slot/'reports'
def selected(mode,k):
    folder=base/('final-'+mode)/k
    return folder if folder.exists() else base/mode/k

def validate():
    verified=[]
    for k in arms:
        sha=hashlib.sha256(binary(k).read_bytes()).hexdigest()
        for mode in ('perf','pace','trace','image','debug','coverage','nsys','recovery'):
            p=selected(mode,k)
            for record in p.glob('*/run.json'):
                run=json.loads(record.read_text())
                assert run['returncode']==0 and run['sha256']==sha, record
                assert all(run['env'].get(v)==x for v,x in settings(k).items()), record
                log=record.parent/('logs/engine.log' if mode=='nsys' else 'console.log')
                text=log.read_text(errors='replace')
                for token in ('RTX 5070','profile=authored','seed 7349 L5 features 32','camera light=1','Frame limit reached'):
                    assert token in text, (record,token)
                if record.parent.name=='Edit' and mode=='trace':
                    for gen,pages in enumerate((22215,22217,22215,22217),288):
                        assert f'generation={gen} pages={pages}' in text
                assert not re.search(r'D3D12 ERROR|D3D12 CORRUPTION|device removed|failures=[1-9]|allocFail [1-9]',text,re.I), record
                verified.append(dict(file=record.relative_to(base).as_posix(),sha256=sha,head=run['head']))
    for k in 'CD':
        for f in (141,145):
            data=np.fromfile(base/f'coverage/{k}/Cave/frame-{f}.png.depth',dtype='<f4')
            assert len(data)==1920*1080 and (data==1).sum()==(17983 if k=='C' and f==141 else 0)
    pd.DataFrame(verified).to_csv(base/'validated.csv',index=False)
    print(len(verified),'run manifests validated')

def gaps():
    rows=[]
    for k in 'AB':
        for seg in ('Edit','Flight'):
            p=base/'paths'/f'{k}-{seg}'
            samples=list(json.loads(p.with_suffix('.json').read_text())['samples'].values())
            d=pd.read_csv(p.with_suffix('.csv'),low_memory=False)
            spans=[(a,b) for _,_,c,e,x,y in samples for a,b in [(c,e),(x,y)]]
            gpu=d[d.lane.str.startswith('GPU')]
            spans.extend(zip(gpu.start_us,gpu.end_us))
            t=samples[0][3]
            for a,b in sorted(spans):
                if a>t:
                    rows.append(dict(arm=k,phase=seg,start_us=t,end_us=a,gap_ms=(a-t)/1000))
                t=max(b,t)
    pd.DataFrame(rows).to_csv(base/'queue-gaps.csv',index=False)

def tables():
    fields=['arm','fps','p50','p95','cpu','gpu','gap','present','geoCPU','post']
    items=[]
    for mode in ('perf','pace'):
        parts=[]
        for k in arms:
            path=selected(mode,k).parent.with_suffix('.csv')
            d=pd.read_csv(path)
            parts.append(d[d.arm==k])
        table=pd.concat(parts)
        table.to_csv(base/f'qualified-{mode}.csv',index=False)
        for phase in table.phase.unique():
            data=table[table.phase==phase]
            assert len(data)==4
            if phase=='Total': assert (data.n==848).all()
            t=data[fields].copy()
            t.arm=t.arm.map(lambda k:k+' · '+ ' '.join(arms[k][1:]))
            t.columns=['Configuration','FPS','P50','P95','CPU','Graphics','Gap','Present¹','Geometry CPU','Post']
            items.append(f'<section data-phase="{phase}" data-run="{mode}" hidden><small>{data.n.iloc[0]} intervals per configuration · ms except FPS</small>'+t.to_html(index=False,border=0,float_format=lambda x:f'{x:.2f}')+'</section>')
    return ''.join(items)

if __name__=='__main__':
    validate()
    gaps()
    article=markdown.markdown((root/'docs/w85.md').read_text(encoding='utf8'),extensions=['tables','fenced_code'])
    page=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    (base/'index.html').write_text(page.replace('@@ARTICLE@@',article).replace('@@TABLES@@',tables()),encoding='utf8')
    shutil.copyfile(Path(__file__).with_name('w85_gallery.html'),base/'gallery.html')
