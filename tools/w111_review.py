"""Build the offline comparison gallery from verified native editor captures."""
from pathlib import Path
import csv
import json
import statistics
import sys
from PIL import Image, ImageChops, ImageStat
from w11_review import TEMPLATE
from w111_metrics import summarize
from w111_check_stream import check as verify_stream
from w111_check_input import check as verify_input


def review(root):
    pairs=[]
    runs=['normal','normalCave','stationary','sweep','unculled','caves','island','fly',
          'oblique','frontal','stroke','reopen','eviction']
    checks={case:verify_stream(root/case) for case in runs}
    inputs={case:verify_input(root/case/'input.csv',12) for case in ('oblique','frontal')}
    versions={json.loads((root/case/'run.json').read_text())['exe'] for case in runs}
    if len(versions)!=1:
        raise ValueError('Different editor builds in comparison')
    metrics=summarize(root)
    timings=summarize(root/'timing')
    for case in ('sweep','caves'):
        if case in timings:
            checks['timing/'+case]=verify_stream(root/'timing'/case)

    def compare(title, left, right, first, second, note, ui=False):
        names=[]
        images=[]
        for case,frame in (first,second):
            filename=f'{case}/frame-{frame}.png'+('.ui.png' if ui else '')
            names.append(filename)
            with Image.open(root/filename) as image:
                images.append(image.convert('RGB'))
        if images[0].size!=images[1].size:
            raise ValueError('Unmatched image dimensions')
        diff=ImageChops.difference(*images)
        mae=statistics.mean(ImageStat.Stat(diff).mean)
        pairs.append(dict(title=title,left=left,right=right,a=names[0],b=names[1],
                          note=note,mae=round(mae,7),identical=diff.getbbox() is None))

    compare('Cave mouth','Original','Section',('normalCave',125),('caves',45),
            'At Z −326 m the green field is visible in the rock. The opening exposes the retained cave wall.')
    compare('Mountain','Wave 11','Solid cut',('baseSection/Mountain',125),('stationary',125),
            'Same camera and hand-painted formations. The gold contour marks the meeting of terrain and cut.')
    compare('Handle','Oblique','End-on',('oblique',45),('frontal',45),
            'Both drags are in progress. The front-facing handle uses vertical displacement to control depth.',True)
    compare('Stroke','Armed','Painting',('oblique',67),('oblique',85),
            'The brush owns the pointer through the center handle. The great circles show the full 3D radius.',True)
    compare('Through rock','Before','Painted',('stroke',38),('stroke',53),
            'One 13 m path with 2.4 m radius crosses many field pages. Only its center path lies on the cut.')
    compare('Both sides','Z 18.33 m','Z 20.73 m',('stroke',64),('stroke',75),
            'The purple stroke extends 1.2 m to either side in these two slices.')
    compare('History','Undo','Redo',('stroke',85),('stroke',95),
            'Undo and redo operate on the complete stroke, independent of geometry.')
    compare('Residency','128 pages','8,192 pages',('stroke',107),('stroke',123),
            'The constrained runtime atlas is restored from editable field data.')
    compare('Cache return','Initial','Restored',('stationary',125),('eviction',125),
            'At 128 resident pages two moves cause real evictions. The restored atlas resolves the same view.')
    compare('Raw data','Solid cut','Field only',('stroke',123),('stroke',135),
            'Raw inspection includes values in air and behind occluding surfaces.')
    compare('Excavation','Intact','Excavated',('stroke',148),('stroke',209),
            'A subtractive terrain stroke exposes material painted inside the mountain.')
    compare('Persistence','Before save','Reopened',('stroke',233),('reopen',125),
            'A separate editor process loaded the saved scene. The original Mountain assets were left intact.')
    compare('Cavity','Solid','Hollow',('island',97),('island',159),
            'The temporary sculpt isolates a solid above the mountain and hollows its center.')
    compare('Retained side','Keep positive X','Keep negative X',('fly',110),('fly',125),
            'The camera looks parallel to the X cuts. The two offsets sit on opposite sides of the eye.')
    compare('Crossing','Before crossing','Beyond plane',('fly',32),('fly',62),
            'The camera crosses the stationary plane. Its Z coordinate stays at 19.53 m.')
    compare('Vista','Without bounds rejection','With rejection',('unculled',85),('sweep',85),
            'PageID feedback and clipping stay on in both runs. Only Vista bounds rejection changes.')
    compare('Horizontal','Retained below','Section off',('fly',143),('fly',195),
            'At Y 28 m the negative half-space exposes a horizontal cut. Turning off the section restores terrain.')
    compare('Recovery','Before','After disabling',('normalCave',125),('caves',175),
            'The camera returns to full terrain visibility following a 72-frame sweep.')
    compare('Inactive','8048906','Wave 11.1',('base/Mountain',125),('normal',125),
            'No active section, at the same camera pose and frame.')
    with (root/'eviction/fields.csv').open() as stream:
        fields=list(csv.DictReader(stream))
    data=dict(metrics=metrics, timings_without_capture=timings, pairs=pairs, streaming=checks, input=inputs,
              max_evictions=max(int(row['evictions']) for row in fields))
    (root/'wave111.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    page=TEMPLATE.replace('Mountain field study','Inside the mountain').replace('WAVE 11','WAVE 11.1')
    page=page.replace('1280 × 720','Mountain + MountainCaves').replace('wave11.json','wave111.json')
    page=page.replace('PAIRS_JSON',json.dumps(pairs)).replace('Measurement data','Measurements and checks')
    (root/'index.html').write_text(page,encoding='utf8')
    for pair in pairs:
        print(pair['title'],pair['mae'])
    for k,report in checks.items():
        if report['failures']:
            print(k,report['failures'])
    if any(v['failures'] for v in checks.values()) or not data['max_evictions']:
        raise SystemExit(1)


if __name__=='__main__':
    review(Path(sys.argv[1]))
