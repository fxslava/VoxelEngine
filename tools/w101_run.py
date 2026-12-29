"""Run one private Mountain study under isolith_slot.ps1 benchmark."""
import argparse
import os
from pathlib import Path
from w9_run import run
from w10_scale import POSES, configuration

def case(out, size, pose='eye', variant='strong', shots=False, trace=False, frames=120, **extra):
    options = configuration(size or 262144, 60, True)
    if size == 262144:
        options['DENSITY'] = 17.361111
    if size == 1048576:
        options['POOL_MIB1'] = 63
    options.update(MODE=3 if size else 0, LEGACY_TINT=int(variant=='previous'),
                   PROFILE=int(not shots), PIPELINE=int(trace))
    for k in list(os.environ):
        if k.startswith('ISOLITH_GRASS_') and k.removeprefix('ISOLITH_GRASS_') not in ('WAVE_PROBE','INDEXED','FUSED_HIZ','REFINEMENT'):
            del os.environ[k]
    os.environ.update({'ISOLITH_GRASS_'+k:str(v) for k,v in options.items()}, ISOLITH_EV='0',ISOLITH_VSYNC='0')
    if not run(Path('out/dev/src/editor').resolve(),out,'assets/scenes/Mountain.scene',
               frames,POSES[pose],shots=shots,trace=trace,**extra):
        raise RuntimeError(out)
    if shots and not (out/f'frame-{frames}.png').is_file():
        raise RuntimeError('No capture in '+str(out))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--study',choices=['gpu','visual','trace'],default='gpu')
    parser.add_argument('--poses',nargs='+',choices=POSES,default=list(POSES))
    parser.add_argument('--variants',nargs='+',choices=['terrain','previous','strong'],default=['terrain','previous','strong'])
    parser.add_argument('--frames',type=int,default=120)
    args=parser.parse_args()
    base=args.out.resolve()
    if args.study=='visual':
        for pose in args.poses:
            for variant in args.variants:
                case(base/pose/variant,0 if variant=='terrain' else 262144,
                     pose,variant,shots=True,frames=args.frames)
    else:
        for name,n in [('1m',1048576),('256k',262144),('64k',65536),('off',0)]:
            if args.study=='trace' and not n:
                continue
            case(base/name,n,trace=args.study=='trace',frames=args.frames)
