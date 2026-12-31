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


def lod_graph(doc):
    # Work on a fresh copy of the example. Keep artist graphs outside regeneration.
    doc['id']='mountain-lod-v1'
    nodes,edges=doc['nodes'],doc['edges']

    def node(name,kind,x,y,**values):
        nodes.append(dict(id=name,type=kind,x=x,y=y,values=values,textures={}))

    def wire(src,dst,pin):
        edges.append({'from':src,'output':'result','to':dst,'input':pin})

    for n in nodes:
        if n['type']=='Material.Triplanar':
            n['x']+=400
        if n['id'] in ('Soil','Rock','variation'):
            n['x']+=850
        if n['id']=='blend':
            n.update(x=2860,y=1460)
        if n['id']=='out':
            n.update(x=3840,y=1470)
    edges.remove(dict(to='out',input='m',output='result',**{'from':'blend'}))
    node('page','Context.LOD',770,-460)
    node('pitch','Context.TexelSize',770,-240)
    node('world','Context.Position',760,50)
    node('geometric','Context.Normal',760,200)
    node('coverage','Context.Coverage',2860,1840)
    node('mip','LOD.MipFootprint',1190,-120)
    wire('pitch','mip','metres')
    node('influences','LOD.Scales',1980,550,start=[-3,-2,-2],end=[1,2,3],
         fine=[.46,.36,.18],coarse=[.06,.29,.65])

    def curve(name,x,y,fine,coarse):
        node(name,'LOD.Scalar',x,y,start=-3,end=1,fine=fine,coarse=coarse)
        wire('page',name,'level')

    curve('bias',1150,-460,-.30,0.)
    wire('bias','mip','bias')
    wire('page','influences','level')
    curve('scaleContrast',1980,820,2.1,1.8)
    curve('scaleWidth',1980,1040,.25,.30)
    curve('layerContrast',2420,850,1.9,1.6)
    curve('layerWidth',2420,1080,.28,.32)
    curve('contrast',2860,840,1.17,1.)
    curve('normalStrength',2860,1080,1.22,1.)
    for layer in ('Soil','Rock'):
        for i in range(3):
            for source,pin in [('world','p'),('geometric','n'),('mip','footprint')]:
                wire(source,layer+str(i),pin)
        wire('influences',layer,'influence')
        wire('scaleContrast',layer,'contrast')
        wire('scaleWidth',layer,'width')
    wire('layerContrast','blend','contrast')
    wire('layerWidth','blend','width')
    node('detail','Material.Detail',3350,1450,pivot=.10)
    for src,pin in [('blend','surface'),('geometric','n'),('normalStrength','strength'),
                    ('contrast','contrast'),('coverage','amount')]:
        wire(src,'detail',pin)
    wire('detail','out','m')
    return doc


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
    variant=dest/'MountainLOD.isograph'
    if not variant.exists():
        doc=pair_graph(read(SLOT/'calibration/palette.json'))
        pair=next(node for node in doc['nodes'] if node['id']=='Pair')
        pair['textures']['families']='assets/materials/FullFamilies.png'
        write(variant,lod_graph(doc))


if __name__=='__main__':
    print(install(SLOT/'calibration'))
