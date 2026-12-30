"""An isolated, editable limestone variant built from the baked Wave 15 rock.
Run in integration under the adapter lock after the Understory camera audit.
"""
from pathlib import Path
import json
import shutil

import cbor2
import numpy as np

from w151_demo_run import run
from w151_understory import write


def taper(vertices):
    stream=np.frombuffer(vertices,dtype='<f4').reshape(-1,12).copy()
    xyz=stream[:,:3]
    h=xyz[:,1].max()
    t=xyz[:,1]/h
    # Grow from the original pivot. Keep the basal ring in the ceiling.
    # The positive derivative avoids collapsing the last triangles.
    extent=.66*(1-.94*t)
    nx,ny,nz=stream[:,4:7].copy().T
    nx/=extent
    nz/=extent
    ny=(ny+(.66*.94/h)*(xyz[:,0]*nx+xyz[:,2]*nz))/2.75
    n=np.column_stack((nx,ny,nz))
    stream[:,4:7]=n/np.linalg.norm(n,axis=1)[:,None]
    xyz[:,0]*=extent
    xyz[:,2]*=extent
    xyz[:,1]=xyz[:,1]*2.75-.025
    assert np.isfinite(stream[:,:10]).all()
    return stream.tobytes()


def main():
    root=Path.cwd()
    slot=root.parent
    demos=slot/'demos'
    library=demos/'calcite'
    library.mkdir()
    original=slot/'Wave15Vegetation/library'
    # A second library resolves the same scene IDs. Never change the control
    # library, mapped source assets, scene or its terrain snapshot.
    for path in original.glob('*.isodist'):
        if path.stem!='Rock':
            shutil.copyfile(path,library/path.name)
            continue
        doc=cbor2.loads(path.read_bytes())
        for model in doc['models'][:3]:
            model['vertices']=taper(model['vertices'])
        doc.update(name='Limestone stalactite',mode=0,views=1)
        doc['models'][3]=dict(w=1,h=1,color=bytes(4),depth=b'',normals=b'',vertices=b'')
        (library/path.name).write_bytes(cbor2.dumps(doc))
    assert len(list(library.glob('*.isodist')))==9
    manifest=json.loads((demos/'runs.json').read_text())
    manifest['settings']['ISOLITH_DISTRIBUTIONS']=str(library)
    poses=json.loads((demos/'poses.json').read_text())
    actions=[]
    for i,key in enumerate(('ceiling','stacked','lower')):
        camera=poses[key]
        actions.extend([dict(op='teleport',eye=camera[:3],pitch=camera[3],atFrame=20+i*60),
                        dict(op='capture',label=key,atFrame=70+i*60)])
    path=demos/'calcite.json'
    write(path,actions)
    manifest['cases']['calcite']=dict(script=str(path),camera=poses['ceiling'],frames=204)
    run(root,demos,slot/'reports/demos',manifest,'calcite',False)


if __name__=='__main__':
    main()
