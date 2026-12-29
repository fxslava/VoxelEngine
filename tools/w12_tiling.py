"""Capture four tiling settings per camera without changing physical page or lighting settings."""
import argparse, csv, json, os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from w9_run import run
from w111_run import shot
from w12_residency import frame_ms

POSES={
    'Close': [0,69.94,-30,.30,6],
    'Eye': [-99.609375,143.63,-396.484375,.38,6],
    'Intermediate': [-105,172,-425,.50,40],
    'Steep': [91.796875,194,-296.875,.04,10],
}
NAMES={'Close':'Mountain  /  original close-up','Eye':'Mountain  /  human eye height',
       'Intermediate':'Mountain  /  intermediate distance','Steep':'Mountain  /  steep face'}

def schedule():
    events=[]
    for i,scale in enumerate([1,2,4,8]):
        start=38+i*72
        events.extend([dict(op='geology',atFrame=start,view=0,tiling=scale),
                       shot(start+55,f'{scale}x'),
                       dict(op='geology',atFrame=start+57,view=23),shot(start+60,'pitch'),
                       dict(op='geology',atFrame=start+62,view=21),shot(start+65,'coverage')])
    return events

def analyze(folder,mode):
    with (folder/'materials.csv').open() as f:
        rows={int(r['frame']):r for r in csv.DictReader(f)}
    with (folder/'profile.csv.frames.csv').open() as f:
        trace=list(csv.DictReader(f))
    times=frame_ms(trace)
    info=json.loads((folder/'run.json').read_text())
    base=2000/(4096*16*(2**int(info['env']['ISOLITH_GEO_REFINEMENT'])))
    sheet=Image.new('RGB',(1536,1072),'#10161c')
    pen=ImageDraw.Draw(sheet)
    title=ImageFont.truetype('segoeuib.ttf',23)
    label=ImageFont.truetype('segoeui.ttf',17)
    pen.text((16,8),NAMES[mode],font=title,fill='#f8f6ef')
    pen.text((1518,12),f'1280 × 720    /    20 octaves    /    {base*1000:.2f} mm base pitch    /    256 MiB',anchor='ra',font=label,fill='#b9cccd')
    measurements=[]
    for i,scale in enumerate([1,2,4,8]):
        start=38+i*72
        frame=start+56
        row=rows[frame]
        terrain=max(1,int(row['visible_pixels']))
        exact=100*int(row['exact_pixels'])/terrain
        pitchmap=np.asarray(Image.open(folder/f'frame-{start+61}.png').convert('RGB'))
        valid=pitchmap[np.any(pitchmap!=0,axis=2)]/255.
        if not len(valid): raise ValueError('No valid terrain diagnostics')
        levels=valid[:,0]*7
        pitch=base*2**levels
        pixels=2**(12*valid[:,1]-4)
        section=[r for k,r in rows.items() if start+1<=k<=frame and int(r['generated'])]
        gpu=[v for f,v in times.items() if start+43<=f<=frame-1]
        if not gpu: raise ValueError('Missing warm timestamps')
        full=[float(r['gpu_us'])/1000 for r in section if int(r['generated'])==2048]
        def quantiles(a):
            return [round(float(x),5) for x in np.percentile(a,[5,50,95])]
        item=dict(scale=scale,frame=frame,basePitchMm=base*1000,lod=quantiles(levels),
                  effectiveMm=quantiles(pitch*1000),pixelsPerVoxel=quantiles(pixels),
                  grainSamples=quantiles(.04307/scale/pitch),grainUnder2=float(np.mean(.04307/scale/pitch<2)),
                  exactPercent=exact,uncovered=int(row['uncovered_pixels']),fallback=int(row['fallback_pixels']),
                  generationBatchMs=quantiles(full) if full else None,
                  totalDecodeMs=sum(float(r['gpu_us']) for r in section)/1000,
                  generated=sum(int(r['generated']) for r in section),warmFrameMs=quantiles(gpu),
                  warmFrames=len(gpu),warmGenerated=sum(int(rows[k]['generated']) for k in range(start+43,frame)))
        measurements.append(item)
        x,y=12+i%2*762,47+i//2*512
        pic=Image.open(folder/f'frame-{frame}.png').convert('RGB')
        sheet.paste(pic.resize((750,422),Image.Resampling.LANCZOS),(x,y))
        pen.text((x+1,y+426),f'{scale}×',font=title,fill='#ffc391')
        pen.text((x+50,y+432),f'LOD {np.median(levels):.2f}     {np.median(pitch)*1000:.1f} mm     {np.median(pixels):.1f} px/voxel     {exact:.2f}% exact',font=label,fill='white')
        gen=f'{np.median(full):.2f} ms / 2,048 pages' if full else f'{item["totalDecodeMs"]:.2f} ms total'
        pen.text((x+50,y+456),f'Generation  {gen}        GPU frame  {np.median(gpu):.2f} ms',font=label,fill='#aeccd2')
    sheet.save(folder/'comparison.jpg',quality=96,subsampling=0)
    (folder/'metrics.json').write_text(json.dumps(measurements,indent=2))
    print(mode,[(x['scale'],x['exactPercent'],x['warmGenerated']) for x in measurements],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--fields',type=Path)
    p.add_argument('--modes',nargs='+',default=list(POSES))
    p.add_argument('--density',type=int,default=170)
    p.add_argument('--refinement',type=int,default=0)
    a=p.parse_args()
    for mode in a.modes:
        folder=a.out.resolve()/mode
        if a.fields:
            os.environ.update(ISOLITH_GEO_FIELDS=str(a.fields.resolve()),ISOLITH_MATERIALS='1',
                ISOLITH_GEO_ENABLE='1',ISOLITH_GEO_EVAL='1',ISOLITH_GEO_BATCH='2048',
                ISOLITH_GRASS_MODE='0',ISOLITH_GRASS_PROFILE='1',ISOLITH_MATERIAL_COVERAGE='1',
                ISOLITH_GEO_DENSITY=str(a.density),ISOLITH_GEO_REFINEMENT=str(a.refinement),
                ISOLITH_MATERIAL_POOL_MIB='256')
            if not run(Path('out/dev/src/editor').resolve(),folder,'assets/scenes/Mountain.scene',
                       326,POSES[mode],script=schedule(),shots=True,trace=True):
                raise SystemExit(1)
        analyze(folder,mode)
