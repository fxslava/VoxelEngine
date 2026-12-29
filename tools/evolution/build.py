"""Independent candidate builds. Pass ID=commit, or Gen1 population IDs."""
import hashlib, json, re, subprocess as sp, sys, gzip, io, tarfile
from pathlib import Path
from stages import STAGES, isolate
root=Path(sys.argv[1]).resolve()
reference='53b00328c1ea5d88be350e3ba46aefcb3cd1f807'
def git(*args):
    return sp.check_output(['git',*args])
def counters(folder):
    """Count dynamic source-level work in a separate diagnostic pass."""
    bake=folder/'geoBake.hlsl'
    gen=folder/'geoGenerator.hlsli'
    code='static uint hashes,noiseCalls,octaveSteps,bands,visits,reads,words,active,subwaves;\n'+bake.read_text()
    code=code.replace('uint4 row=Fields','reads++; uint4 row=Fields').replace('uint a=Fields','words++; uint a=Fields')
    code=code[:code.index('    uint color=geoPack')] + '''
    RWRawBuffers[materialId].Store4(address*16,uint4(
       hashes|(noiseCalls<<16)|(octaveSteps<<24),0,
       visits|(bands<<16)|(WaveGetLaneCount()<<24),reads|(words<<16)));
    RWRawBuffers[extraData].Store(address*4,active|(subwaves<<16));
}
'''
    bake.write_text(code)
    code=gen.read_text()
    for marker,inc in [
       ('uint geoAvalanche(uint a) {','hashes++;'),
       ('float geoNoise(float3 q,uint stream) {','noiseCalls++;'),
       ('float4 w=geoWaves[j];','octaveSteps++;'),
       ('GeoSite c;','visits++;'),
       ('uint key=geoKey(base+offset,stream);','visits++;'),
       ('uint h=geoKey(owner+offset,stream);','visits++;'),
       ('GeoObject stone=geoStone','bands++; uint nLive=WaveActiveCountBits(true); if(WaveIsFirstLane()){active+=nLive; subwaves++;}')]:
        assert marker in code
        code=code.replace(marker,inc+' '+marker if marker.startswith('GeoObject stone') else marker+' '+inc)
    gen.write_text(code)

def reuse(folder):
    """Count lattice taps revisited by a stone's support traversal."""
    bake=folder/'geoBake.hlsl'
    gen=folder/'geoGenerator.hlsli'
    code='static uint sharedTaps,stonePlanes,noiseRepeats;\n'+bake.read_text()
    code=code[:code.index('    uint color=geoPack')] + '''
    RWRawBuffers[materialId].Store4(address*16,uint4(sharedTaps,0,stonePlanes,noiseRepeats));
    RWRawBuffers[extraData].Store(address*4,asuint(s.height));
}
'''
    bake.write_text(code)
    code=gen.read_text().replace('float3 r=-site.d;', '''// Each axis intersects in 3 - |base - owner| cells.
    int3 overlapCount=3-abs(int3(floor(q))-owner);
    sharedTaps+=overlapCount.x*overlapCount.y*overlapCount.z;
    stonePlanes+=27;
    float3 r=-site.d;''').replace('float3 q=p+warp;', '''// Three independent streams at one 8-corner warp coordinate.
    noiseRepeats+=16;
    float3 q=p+warp;''')
    gen.write_text(code)

def probe(folder,name):
    if name=='Reuse': return reuse(folder)
    if name=='Counts': return counters(folder)
    bake=folder/'geoBake.hlsl'
    gen=folder/'geoGenerator.hlsli'
    code=gen.read_text()
    if name in ['Field','Wave']:
        a=bake.read_text()
        start=a.index('GeoSample s=')
        repl='GeoSample s=(GeoSample)0; s.albedo=w.xyz; s.height=w.w;'
        if name=='Wave':
            repl+=' s.cellID=WaveGetLaneCount();'
        bake.write_text(a[:start]+repl+a[a.index('uint address=',start):])
        return
    if name=='Blocks':
        start=code.index('rock.h=geoBlockHeight')
        code=code[:start]+'''rock.h=pair.a.score+pair.b.score+pair.third;
    rock.key=pair.a.key^pair.b.key;
    rock.anchor=pair.a.d+pair.b.d;
    rock.component=0;
    return rock;
}
'''+code[code.index('float2 geoBedding'):]
    marker={'Blocks':'float weak=0.;','Layer':'float weak=0.;','Bands':'GeoObject winner=rock;', 'Deposit':'GeoSample result;'}[name]
    obj='winner' if name=='Deposit' else 'rock'
    tail='''GeoSample s=(GeoSample)0;
    s.albedo=frac(OBJ.anchor);
    s.height=OBJ.h; s.cellID=OBJ.key; s.paletteID=OBJ.component;
    return s;
}
#endif
'''.replace('OBJ',obj)
    gen.write_text(code[:code.rindex(marker)]+tail)
def build(spec):
    name,_,revision=spec.partition('=')
    diag=name in STAGES or name in ['Reuse','Counts','Field','Blocks','Layer','Bands','Deposit','Wave']
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*',name): raise ValueError(name)
    if not revision:
        branch=name[0] if re.fullmatch('[A-F]1',name) else name
        revision=reference if name=='Ref' or diag else 'feature/geology-integration-evo'+branch
    sha=git('rev-parse','--verify','--end-of-options',revision+'^{commit}').decode().strip()
    if name=='Ref' and sha!=reference: raise ValueError('Ref must be frozen Wave 12.1')
    folder=root/name
    folder.mkdir(exist_ok=False)
    data=git('archive',sha,'src/shaders')
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for entry in archive:
            if entry.isfile() and Path(entry.name).name.startswith(('geo','w6','common')):
                (folder/Path(entry.name).name).write_bytes(archive.extractfile(entry).read())
    if name in STAGES: isolate(folder,name)
    elif diag: probe(folder,name)
    meta=dict(commit=sha,subject=git('log','-1','--format=%s',sha).decode().strip(),stages={})
    for stage in ['Bake','Detail','Rock']:
        src=folder/('geo'+stage+'.hlsl')
        if not src.exists(): continue
        obj=folder/(stage+'.dxil')
        listing=folder/(stage+'.ll')
        sp.run(['dxc','-E',stage,'-T','cs_6_2','-Qstrip_reflect','-enable-16bit-types','-Fo',obj,'-Fc',listing,src], check=True)
        text=listing.read_text()
        (folder/(stage+'.ll.gz')).write_bytes(gzip.compress(text.encode()))
        listing.unlink()
        ops=re.findall(r'^  (?:%\w+ = )?([a-z]+)\b',text,re.M)
        from collections import Counter
        meta['stages'][stage]=dict(hash=hashlib.sha256(obj.read_bytes()).hexdigest(),bytes=obj.stat().st_size,
            instructions=len(ops),ops=Counter(ops),intrinsics=Counter(re.findall(r'call .*?@dx.op.(\w+)',text)))
    (folder/'build.json').write_text(json.dumps(meta,indent=2))
    print(name,sha[:8],[(v['hash'][:8],v['instructions']) for v in meta['stages'].values()],flush=True)
for spec in sys.argv[2:]: build(spec)
