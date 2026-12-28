import base64,gzip,json
from pathlib import Path
from wave5_gantt import capture,analyze
base=Path(__file__).resolve().parents[2]/'reports'
def render():
    dx=Path(__file__).with_name('w84_path.html').read_text(encoding='utf8')
    dx=dx.replace('08.04','08.05').replace('UHD 630','RTX 5070').replace('1280 × 720','1920 × 1080').replace("'Height'","'Edit'").replace("'Final'","'B'").replace("'Fixed'","'A'")
    dx=dx.replace('Native DX12 •','MountainCaves · A control · B optimized • Native DX12 •')
    (base/'Timeline.html').write_text(dx,encoding='utf8')
    page=Path(__file__).with_name('wave5_gantt.html').read_text(encoding='utf8')
    data={}
    for k in 'CD':
        p=base/'nsys'/k/'Edit'
        cmd=json.loads((p/'run.json').read_text())['command']
        cmd[cmd.index('--profile-dump')+1]='profile.csv'
        scene=dict(line.split('\t') for line in (p/'assets.tsv').read_text().splitlines())['assets/scenes/MountainCaves.scene']
        assert 'Frame limit reached (320)' in (p/'logs/engine.log').read_text(errors='replace')
        d,doc=capture(p,320,True,args=cmd,scene_path=scene)
        assert doc['voxelSnapshot']['terrainRevision']==288
        d['budget']='1024 MiB pair · 60 B · 128 MiB scratch'
        result=analyze(d,base,'cu-'+k)
        result.pop('windows')
        (base/f'cu-{k}.json').write_text(json.dumps(result,indent=2))
        print(k,result,flush=True)
        data[k]=d
    assert data['C']['route']==data['D']['route']
    page=page.replace('WAVE 5','WAVE 8.5').replace('@@TITLE@@','MountainCaves · CUDA editing').replace('@@ROUTE@@','Input ticks 75–184 · Shift 107–129 and 160–169 · Undo 231 · Redo 276.').replace('960 × 540','1920 × 1080')
    page=page.replace('cu:"CUDA",dx:"DX12 Compute"','C:"C · Control",D:"D · Optimized"').replace('arm==="cu"','true').replace('Switch backends','Switch configurations')
    payload=base64.b64encode(gzip.compress(json.dumps(data,separators=(',',':')).encode(),mtime=0)).decode()
    (base/'CUDA.html').write_text(page.replace('@@GZIP@@',payload),encoding='utf8')
if __name__=='__main__': render()
