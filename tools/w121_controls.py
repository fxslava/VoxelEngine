"""Separate moving-cap, scheduling-only and static-geometry controls for the adapter lock."""
import csv
import json
import math
import os
from pathlib import Path
import sys
from w121_replay import configure, POSES, replay


def main(root):
    os.environ['ISOLITH_GEO_RETAIN']='1'
    for pool,target,budget,cap in [(256,.5,2048,1024),(512,1,4096,2048),
                                   (256,.5,2048,None),(512,1,2048,None)]:
        configure(root,pool,target,budget)
        if cap:
            os.environ['ISOLITH_GEO_MOVING_BATCH']=str(cap)
        else:
            os.environ.pop('ISOLITH_GEO_MOVING_BATCH',None)
            os.environ['ISOLITH_GEO_RETAIN']='0'
        folder=root/('hybrid' if cap else 'controls')/f'{pool}-{int(target*10)}-{budget}'
        dwell=max(100 if target==.5 else 115,50+math.ceil((120000 if target==.5 else 325000)/budget))
        pose=POSES['Close']
        actions=[dict(op='teleport',atFrame=dwell+i,eye=[.14*min(i+1,23-i),*pose[1:3]]) for i in range(24)]
        replay(folder,dwell+52,pose,actions)
    os.environ.pop('ISOLITH_GEO_RETAIN',None)
    results={}
    for target in (.5,1):
        configure(root,512,target,8192)
        # Clear the atlas through ordinary source revision changes after
        # geometry has settled. The measurement starts back at 8x.
        folder=root/'static'/str(target)
        replay(folder,180,POSES['Close'],[dict(op='geology',atFrame=87,tiling=1),
                                          dict(op='geology',atFrame=88,tiling=8)])
        with (folder/'materials.csv').open() as stream:
            rows=sorted((r for r in csv.DictReader(stream) if int(r['frame'])>=89),key=lambda r:int(r['frame']))
        assert int(rows[0]['active'])==int(rows[0]['generated'])
        assert all(int(r['evicted'])==int(r['feedback_overflow'])==0 for r in rows)
        assert all(int(r['generated'])==int(r['fallback_pixels'])==int(r['uncovered_pixels'])==0 for r in rows[-16:])
        results[str(target)]=dict(pages=int(rows[-1]['active']),maxFrame=max(int(r['request_keys']) for r in rows),
            roots=max(int(r['roots']) for r in rows),generation=sum(int(r['generated']) for r in rows),
            retained=sum(int(r['retained_published']) for r in rows))
    (root/'stationary.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
