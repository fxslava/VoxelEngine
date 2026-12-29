"""Exercise the admission gate, including rejected paths, without launching the editor."""
from pathlib import Path
import json
import sys
import route


def check(root):
    root=Path(root)
    manifest=json.loads((root/'validation/validated.json').read_text())
    for item,digest in manifest.items():
        assert route.sha(root/'validation'/item)==digest,item
    for scene in ('Mountain','MountainCaves'):
        for still,extended in [(224,False),(288,True)]:
            script=route.actions(still,extended)
            end=still+len(script)+5
            route.require_validated(root,scene,route.pose,script,end)
            for unsafe in (route.actions(still,extended,original=True),[script[1]],
                           [dict(script[0],eye=[0,0,-30])],[dict(script[0],eye=[0,float('nan'),-30])],
                           [dict(op='voxel',atFrame=16,dabs=[dict(tool='add')])],
                           [dict(op='voxel',atFrame=16,dabs=[dict(tool='subtract')]),script[0]],
                           [dict(script[0],atFrame=end)]):
                try:
                    route.require_validated(root,scene,route.pose,unsafe,end)
                except ValueError:
                    pass
                else:
                    raise AssertionError(unsafe)
    route.require_validated(root,'Mountain',*route.trajectory(),117)
    print('All camera receipts, 5 normal paths and 28 rejection cases passed.')


if __name__=='__main__':
    check(sys.argv[1] if len(sys.argv)>1 else Path(__file__).resolve().parents[1])
