"""Thin extension of the calibrated 15.2 routes. Use w153.ps1 to serialize DX12."""
from pathlib import Path
import sys
from w152_run import run, slot, sky, cap, move, write, json
from w152_inputs import digest

reference=slot.parent/'S07'
library=slot/'vista'
tile=reference/'tiles/meadow-0-1024.isotile'

def configure(case,manual,out,cfg,camera,frames,actions):
    parts=case.split('-')
    if parts[0] in ('clusters','individual'):
        return camera,frames,actions
    if not tile.is_file() or not (library/'FloweringGrass.isodist').is_file():
        raise ValueError('Prepare the calibrated tile and Vista library first')
    cfg.update(VEGETATION_TILE=tile,DISTRIBUTIONS=library,VISTA_MODE=2,GEO_VEG_STYLE=7)
    if 'review' in parts:
        # One camera, sun and page history. Switch only the resolve PSO.
        cfg.update(GRASS_MODE=0,GEO_VEG_NEAR=0,GEO_VEG_FAR=1,CAMERA_LIGHT=0,REVIEW_FOV=57)
        camera=[-105.47,35.5,1.0,.215,19]
        actions=[dict(sky(1),elevation=15,azimuth=-48)]
        for i,label in enumerate(('accepted','projected','statistical')):
            actions.extend([dict(op='geology',vistaMode=i,atFrame=14+80*i),cap(label,88+80*i)])
        frames=256
    if parts[0]=='raking':
        # Preserve the 60 historical quadrats at only two densities.
        for i,a in enumerate(actions):
            if a['op']=='distribution':
                actions=actions[:i]
                break
        rows=json.loads((out/'Meadow.scene').read_text())['proceduralMaterials']['distributions']
        changes=[dict(op='distribution',name=r['name'],density=r['weight']*.25,atFrame=423+i)
                 for i,r in enumerate(rows)]
        second=[dict(a,atFrame=a['atFrame']+422) for a in actions if a['op']!='lighting']
        for a in second:
            if 'label' in a: a['label']=a['label'].replace('x100','x25')
        actions+=changes+second
        actions=[a for a in actions if a['op']!='capture' or a['label'].startswith(('world','coverage'))]
        frames=848
    if parts[0]=='inspect':
        cfg.update(GEO_VEGETATION=1,INSPECT_ASSET='dist://FloweringGrass')
    if manual and parts[0]=='return':
        actions=[a for a in actions if a['op']!='capture']
    write(out/'vista.json',dict(tile=digest(tile),library={p.name:digest(p) for p in sorted(library.glob('*.isodist'))}))
    return camera,frames,actions

if __name__=='__main__':
    for case in sys.argv[1:]:
        manual=case.startswith('manual:')
        run(case.removeprefix('manual:'),manual,reference=reference,configure=configure)
