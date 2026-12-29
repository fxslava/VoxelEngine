"""Stationary diagnostic launches. Run from integration under the slot adapter lock."""
import argparse
import os
from pathlib import Path
import json
from w9_run import run
from w121_replay import configure
from private_runtime import deploy
from validation import route

HERE=Path(__file__).resolve().parent


def capture(root,scene,mib,mode,name='P7a',frames=224):
    runtime=root/'owner-runtime'/name
    if not runtime.exists():
        deploy(runtime,root,name,root/'owners-bin/EditorDx12.exe')
    folder=root/'ownership'/(f'{scene}-{mib}-{mode}'+('' if name=='P7a' else '-'+name))
    configure(HERE.parent/'uhd630',mib,1,4096)
    os.environ.update(ISOLITH_VSYNC='0',ISOLITH_GEO_OWNERS='1')
    for key in ('ISOLITH_GEO_DEPTH','ISOLITH_GEO_FREEZE_JITTER'):
        os.environ.pop(key,None)
    if mode=='depth':
        os.environ['ISOLITH_GEO_DEPTH']='1'
    if mode=='fixed':
        os.environ['ISOLITH_GEO_FREEZE_JITTER']='1'
    route.require_validated(root,scene,route.pose,[],frames,runtime=runtime)
    if not (folder/'run.json').exists():
        if not run(runtime,folder,'assets/scenes/'+scene+'.scene',frames,route.pose,trace=True):
            raise RuntimeError(folder)
    route.verify_replay(folder,route.pose,[])
    for ext in ['.keys','.owners','.pixels']:
        assert (folder/('materials.csv'+ext)).stat().st_size>0
    return folder


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--pilot',action='store_true')
    args=cli.parse_args()
    for scene in ['Mountain','MountainCaves']:
        for mib,mode in [(512,'depth'),(256,'normal'),(256,'fixed'),(512,'fixed')]:
            capture(args.root,scene,mib,mode)
            if args.pilot:
                raise SystemExit
        capture(args.root,scene,512,'depth','P14b')
