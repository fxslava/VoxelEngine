"""Thin extension of the calibrated 15.2 routes. Use w153.ps1 to serialize DX12."""
from pathlib import Path
import sys
import json
from w152_run import run, slot, sky, cap, move, write
from w152_inputs import digest

reference=slot.parent/'S07'
library=slot/'vista'
tile=reference/'tiles/meadow-0-1024.isotile'

def configure(case,manual,out,cfg,camera,frames,actions,scene,args):
    parts=case.split('-')
    if parts[0] in ('clusters','individual'):
        return scene,camera,frames,actions
    if not tile.is_file() or not (library/'FloweringGrass.isodist').is_file():
        raise ValueError('Prepare the calibrated tile and Vista library first')
    cfg.update(VEGETATION_TILE=tile,DISTRIBUTIONS=library,VISTA_MODE=2,GEO_VEG_STYLE=7)
    if (parts[0] in ('production','return','film','inspect') or 'band' in parts) and Path(scene).is_absolute():
        # Only the private, newly initialized Mountain sample changes.
        # Preserve user masks, field IDs, slopes and densities on every row.
        doc=json.loads(scene.read_text())
        for row in doc['proceduralMaterials']['distributions']:
            if row['field']=='0000000000000000':
                row['exterior']=True
        doc['virtualMaterial']['vistaMode']=2
        write(scene,doc)
        write(scene.with_suffix('.w6.json'),doc['virtualMaterial'])
        if 'chamber' in parts or 'reload' in parts:
            cfg.update(GEO_VEG_NEAR=0,GEO_VEG_FAR=1,REVIEW_FOV=57)
            floor=[-105,19.25,17,.62,4]
            pos=[-105,17,21]
            def probe(f,value):
                return dict(op='fieldProbe',field='Meadow / density',center=pos,expected=value,atFrame=f)
            def mask(f):
                return dict(op='geology',coverageProbe=12,atFrame=f)
            if 'reload' in parts:
                scene=slot/'reports'/case.replace('-reload-','-chamber-')/'Chamber.scene'
                camera=floor
                actions=[mask(12),probe(45,1),cap('reload',140)]
                frames=150
            else:
                actions=[mask(10),cap('outdoor',95),
                         dict(op='primitive',shape='Box',name='Cave validation',center=[-105,20,21],
                              blend=4,order=12,extents=[16,6,18],smooth=.3,atFrame=101),
                         move(floor,112),probe(185,0),cap('clear',221),
                         move([-105,19.25,17,-.82],226),cap('ceiling',272),move(floor,275),
                         dict(op='fieldDab',field='Meadow / density',center=pos,radius=4,
                              value=[1,0,0,0],falloff=0,strength=1,atFrame=302),
                         probe(313,1),cap('paint',365),dict(op='fieldUndo',atFrame=370),
                         probe(375,0),cap('undo',417),dict(op='fieldRedo',atFrame=420),
                         probe(428,1),cap('redo',470)]
                frames=505
                args+=['--save-after',482,'--save-scene',out/'Chamber.scene']
    if 'motion' in parts:
        cfg.update(MOTION_BLUR=1,SHUTTER_ANGLE=180,MOTION_RADIUS=24,MOTION_SAMPLES=12,SHUTTER_FPS=60)
    if 'skies' in parts:
        cfg.update(CAMERA_LIGHT=0,REVIEW_FOV=64)
        camera=[-75,88.12,-45,-.26,4]
        sunset=[-75,38.12,-45,-.064]
        def heavens(f,on):
            return dict(sky(4,f),environment=dict(preset=4,bounce=2,moonAzimuth=112,moonElevation=26,
                moonDiameter=1.4,stars=on*1.1,milkyWay=on*1.5,groundBounce=on*.11,starSpikes=.035),
                cine=dict(nightGrade=bool(on),nightMix=.82,nightEV=.25,nightContrast=.94,nightSaturation=.68))
        def evening(f,on):
            return dict(sky(2,f),azimuth=115,elevation=7,environment=dict(preset=2,bounce=2,groundBounce=on*.11),
                cine=dict(nightGrade=False,flare=bool(on),flareIntensity=.85,flareGhosts=.8,
                          flareAperture=6,flareStreak=.55,flareDispersion=.22))
        if 'visual' in parts:
            actions=[heavens(10,1),cap('moon',105),move(sunset,111),evening(113,1),cap('sunset',221)]
            frames=228
        else:
            actions=[heavens(10,0),heavens(85,1),move(sunset,159),evening(160,0),evening(235,1)]
            frames=310
    if 'review' in parts:
        # One camera, sun and page history. Switch only the resolve PSO.
        cfg.update(GRASS_MODE=0,GEO_VEG_NEAR=0,GEO_VEG_FAR=1,CAMERA_LIGHT=0,REVIEW_FOV=57)
        camera=[-105.47,33.24,14,.36,6]
        actions=[dict(sky(1),elevation=17,azimuth=225,exposure=.65)]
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
    if manual and parts[0]=='film':
        # Hold the starting patch after the return for interactive relighting.
        actions.extend([dict(sky(1,590),azimuth=225,elevation=17,exposure=.65),
                        dict(sky(2,820),azimuth=112,elevation=9,cine=dict(flare=True))])
    write(out/'vista.json',dict(tile=digest(tile),library={p.name:digest(p) for p in sorted(library.glob('*.isodist'))}))
    return scene,camera,frames,actions

if __name__=='__main__':
    for case in sys.argv[1:]:
        manual=case.startswith('manual:')
        run(case.removeprefix('manual:'),manual,reference=reference,configure=configure)
