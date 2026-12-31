"""Exercise native dock and floating collection layouts under the slot benchmark lock."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import time

from w17_vegetation import HOME,SLOT,read


def run():
    if read(SLOT.with_suffix('.lease.json'))['state'].lower()!='benchmarking':
        raise RuntimeError('Run under the slot benchmark lock')
    out=SLOT/'reports'/f'layout-{time.time_ns()}'
    out.mkdir()
    print(out,flush=True)
    layout=out/'layout.ini'
    layout.write_text('[Isolith][Workspace]\nPanels=11111111000000000010\nTerrainLayers=1\n')
    env={k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(APPDATA=str(out),LOCALAPPDATA=str(out),TMP=str(out),TEMP=str(out))
    cfg=dict(ASSET_MAP=HOME/'assets.tsv',PROFILE='integrated',CAMERA_LIGHT=0,VG_ALLOCATOR=2,GEO_DIRECT=1,
             GRASS_MODE=0,VSYNC=0,FIXED_REPLAY=1,REPLAY_LAYOUT=layout,COLLECTION_REPLAY=1,COLLECTION_TRACE=out/'layout.csv',
             FIELDS_PANEL=1,COATING=1)
    env.update({'ISOLITH_'+k:str(v) for k,v in cfg.items()})
    cmd=[HOME/'EditorDx12.exe','--no-splash','--scene','assets/scenes/Mountain.scene',
         '--initial-camera',-105.47,34.2,14,.5,7,'--capture-dir',out,'--exit-after-frame',305]
    with (out/'console.log').open('wb') as f:
        subprocess.run(list(map(str,cmd)),cwd=HOME,env=env,stdout=f,stderr=f,timeout=300,check=True)
    return out


def verify(out):
    with (out/'layout.csv').open() as f:
        rows={(int(r['frame']),r['panel']):r for r in csv.DictReader(f)}

    def panel(frame,name='Fields'):
        row=rows[frame,name]
        assert row['child']=='1' and row['parentScroll']=='0',row
        assert abs(float(row['bodyWidth'])-float(row['panelWidth']))<40,row
        assert (float(row['contentHeight'])>float(row['bodyHeight']))==(float(row['maxScroll'])>0),row
        return row

    for name,frames in [('Fields',(49,55,59,65)),('Terrain',(105,111,116,125)),('Fields',(227,233,237,243))]:
        linked,clicked,scrolled,revealed=[panel(i,name) for i in frames]
        assert linked['selectedId']!=clicked['selectedId']!='0'
        assert clicked['selectedId']==scrolled['selectedId']==revealed['selectedId']
        assert clicked['selectionVisible']==revealed['selectionVisible']=='1'
        assert scrolled['scrollY']==scrolled['selectionVisible']=='0'
        assert float(revealed['scrollY'])>0
    for small,large,dock in [(49,300,'1'),(227,266,'0')]:
        a,b=panel(small),panel(large)
        assert a['docked']==b['docked']==dock
        assert float(b['bodyHeight'])>float(a['bodyHeight']) and b['maxScroll']=='0'
        assert b['selectedId']==panel(243)['selectedId']
    assert panel(145,'Sculpt')['maxScroll']=='0'
    assert panel(175,'World')['maxScroll']=='0'
    assert float(panel(205,'Assets')['maxScroll'])>0
    assert (out/'frame-300.png.ui.png').stat().st_size>0
    print('Dock, tab, float, resize, scroll, click and reveal checks passed')


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else run())
