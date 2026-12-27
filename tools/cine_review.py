"""Index unchanged PNG files and quantify chamber response and stability."""
from pathlib import Path
import argparse, csv, json, shutil
from PIL import Image, ImageStat, ImageChops
from cine_validate import STAGES, DIAGS, LOOKS
from cine_gallery import build

def assemble(review, dest):
    dest.mkdir(parents=True,exist_ok=True)
    records, metrics = [], []
    for backend in ('dx12','cuda'):
        root=review/backend
        tag='DX12' if backend=='dx12' else 'CUDA'
        def add(group,scene,label,caption,title=None):
            folder=root/scene
            run=json.loads((folder/'run.json').read_text())
            if run['code']: raise RuntimeError(folder)
            f=run['frames'][label]
            source=folder/f'frame-{f}.png'
            path=Path('frames')/backend/scene/source.name
            (dest/path).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(source,dest/path)
            records.append(dict(group=group+' · '+tag,title=title or label,file=path.as_posix(),
                caption=f"{run['scene']}  /  Frame {f}  ·  {caption}"))
            with Image.open(source) as im:
                luma=im.convert('L')
                stats=ImageStat.Stat(luma)
                metrics.append([backend,scene,label,f,round(stats.mean[0],4),luma.getextrema()[1]])
        for i,label in enumerate(STAGES):
            add('Matched camera','baseline' if not i else 'stages',label,
                ['Original extracted 0.8.0. Manual EV 0, 7° elevation and 4800 K.',
                 'Skylight visibility from the horizon search. Manual EV 0.',
                 'Adds the solar disk, sky scattering and aerial perspective.',
                 'Adds both height layers at fixed exposure.',
                 'Adds shadowed in-scattering from the solar direction.',
                 'Adds a linear HDR highlight pyramid before the tone curve.',
                 'The GPU histogram controls the gain for this frame.',
                 'All optical effects together. Manual EV 0 for comparison.'][i])
        demo='Demo shots'
        for scene, labels in [
            ('descent',[('Dawn','Sunrise over the southern ridge.'),('Into the mist','The camera descends towards the ravine.'),
                        ('Below the rim','Hold below the ridge as the terrain settles.'),('Valley floor','Near the top of the dense mist layer.')]),
            ('travel',[('Entrance','Cut to the entrance in MountainCaves.'),('Underground','A cut underground resets exposure. Editor light off.'),
                       ('Adjusting','Automatic cave illumination begins.'),('Exploring','Automatic fill with environmental metering.')]),
            ('room',[('Sealed','Cut to a temporary room in native rock. The closed roof is sampled. A black frame is expected.'),
                     ('Lamp warming','Automatic camera fill is rising.'),('Cave light','The editor light reveals the excavated walls.'),
                     ('Flashlight','The camera-aligned cone replaces the fill.'),
                     ('New opening','Camera light off. A 5 × 7 m ceiling cut lets direct sunlight through.'),
                     ('Eye adapting','Exposure changes while probe lighting accumulates.'),
                     ('Sun shaft','Sunlight scatters in the room. No editor illumination.'),
                     ('Direct','Direct-light inspection.'),('Bounce','Diffuse bounce inspection at +3 EV.'),
                     ('Shaft only','Scattered light in isolation.'),
                     ('Shutter','A temporary 0.75 m blocker above the ceiling. Direct-light inspection.'),
                     ('Ceiling restored','Both blocker and cut have been undone.'),
                     ('Restored indirect','Residual indirect light at +3 EV.'),
                     ('Settled','Restored roof, no lamp. Compare with Sealed.'),
                     ('Fill light','Camera fill reveals the room before the final undo.')]),
            ('travel',[('Emerging','Cut back to the daylight entrance.'),
                       ('Daylight','Daylight after geometry settlement.'),
                       ('Dim entrance','Fixed camera. Sun and sky dim abruptly to test adaptation without a camera cut.'),
                       ('Adapted','The eye opens while the lighting stays dim.'),
                       ('Bright entrance','The sun and sky return with the same camera.'),
                       ('Recovered','Gain falls back toward daylight exposure.')])]:
            for label,caption in labels: add(demo,scene,label,caption)
        for i,scene in enumerate(['splines','mountain','mountain','stages','stages','mountain','entrance','entrance','mountain']):
            add('Artistic presets',scene,STAGES[-1] if i==3 else LOOKS[i],f'Look {i+1} of 9.',LOOKS[i])
        for title in DIAGS:
            add('Diagnostics','stages',title,'Same camera and scene. Inspection mode.' if title!='Final' else 'Combined image.')
        add('Diagnostics','splines','Contact','Contact visibility at spline cutouts. White denotes full visibility.')
        add('Diagnostics','splines','Grazing light','A low sun across the procedural gallery.')
        if (root/'stress/run.json').is_file():
            for title in ('Resting','Stable'):
                add('Stability','stress',title,'Identical camera after resizing, travel and quality changes.')
            a,b=[Image.open(dest/r['file']).convert('RGB') for r in records[-2:]]
            metrics.append([backend,'stress','Mean absolute RGB change',23,
                            round(sum(ImageStat.Stat(ImageChops.difference(a,b)).mean)/3,4),''])
    (dest/'gallery.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    with (dest/'measurements.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['backend','sequence','label','frame','mean_display_8bit','peak_display_8bit'])
        writer.writerows(metrics)
    build(dest)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('review',type=Path)
    parser.add_argument('gallery',type=Path)
    args=parser.parse_args()
    assemble(args.review,args.gallery)
