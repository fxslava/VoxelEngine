"""Generate a spatially bounded pair graph from the measured Mountain palette."""
import shutil
from w17_vegetation import HOME, ROOT, SLOT, read, write


def pair_graph(palette):
    doc = read(ROOT/'src/graph/examples/Mountain.isograph')
    doc['id'] = 'mountain-spatial-pairs-v1'
    nodes,edges = doc['nodes'],doc['edges']
    for n in nodes:
        n['x'] += 1120
    def node(name, kind, x, y, **kwargs):
        nodes.append(dict(id=name,type=kind,x=x,y=y,**kwargs))
    def wire(src, output, dst, pin):
        edges.append({'from':src,'output':output,'to':dst,'input':pin})
    if [p['id'] for p in palette]!=list(range(8)):
        raise ValueError('Expected the eight ordered Mountain families')
    node('Pair','Terrain.SpatialPair',370,590,
         textures={'families':'assets/materials/MountainFamilies.png'})
    for p in palette:
        name=p['name']
        node(name,'Material.Preset',40,p['id']*285,
             values={'metres':p['metres'],'tint':p['tint']},
             textures={k:p['asset']+'#'+k for k in ('pigment','relief','arm')})
        wire(name,'result','Pair','abcdefgh'[p['id']])
    for layer,port in [('Soil','first'),('Rock','second')]:
        resolve=layer+'Maps'
        node(resolve,'Material.ResolvePreset',765,350 if layer=='Soil' else 1530)
        wire('Pair',port,resolve,'item')
        for i,size in enumerate(('micro','medium','macro')):
            name=layer+str(i)
            active=next(n for n in nodes if n['id']==name)
            active['textures']={}
            for key in ('metres','tint'):
                active['values'].pop(key,None)
            for k in ('pigment','relief','arm','tint'):
                wire(resolve,k,name,k)
            wire(resolve,size,name,'metres')
    wire('Pair','weights','blend','mask')
    return doc


def install(folder, runtime=HOME):
    dest=runtime/'assets/materials'
    dest.mkdir(exist_ok=True,parents=True)
    presets=read(folder/'palette.json')
    for file in (folder/'materials').rglob('*'):
        if not file.is_file():
            continue
        asset=dest/file.relative_to(folder/'materials')
        asset.parent.mkdir(exist_ok=True,parents=True)
        if not asset.exists():
            shutil.copyfile(file,asset)
    if not (dest/'MountainFamilies.png').exists():
        shutil.copyfile(folder/'families.png',dest/'MountainFamilies.png')
    graph=dest/'SpatialMountain.isograph'
    if not graph.exists():
        write(graph,pair_graph(presets))
    return graph


def install_full(folder, runtime=HOME):
    dest=runtime/'assets/materials'
    for name in ('FullFamilies.png','FullMountain.bin'):
        if not (dest/name).exists():
            shutil.copyfile(folder/name,dest/name)
    graph=dest/'FullMountain.isograph'
    if not graph.exists():
        doc=pair_graph(read(SLOT/'calibration/palette.json'))
        doc['id']='mountain-exterior-v1'
        pair=next(node for node in doc['nodes'] if node['id']=='Pair')
        pair['textures']['families']='assets/materials/FullFamilies.png'
        write(graph,doc)


if __name__=='__main__':
    print(install(SLOT/'calibration'))
