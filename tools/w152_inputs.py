"""Bind verified S06 Mountain conversion and immutable Wave 15 LFS sources."""
import hashlib, json, subprocess, sys
from pathlib import Path
from w9_map import mapped

root=Path.cwd()
slot=root.parent
migration=slot.parent/'S06/integration/out/w11/migration'

def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def bind(tree):
    runtime=tree/'out/dev/src/editor'
    manifest=json.loads((runtime/'inputs.json').read_text())
    if manifest['commit']!=subprocess.check_output(['git','-C',tree,'rev-parse','HEAD'],text=True).strip():
        raise ValueError('Refresh asset map first')
    subset={k:v for k,v in manifest['assets'].items() if not k.endswith('.scene') or
            k in ('assets/scenes/Mountain.scene','assets/scenes/MountainCaves.scene')}
    subset.pop('assets/sky/astronomy.bin',None)  # Independent of terrain conversion.
    work=tree/'out/w11'
    work.mkdir(exist_ok=True)
    (work/'inputs.json').write_text(json.dumps(dict(commit=manifest['commit'],assets=subset)))
    files={k:Path(v['source']) for k,v in manifest['assets'].items()}
    files.update(mapped(work,migration))
    if not (runtime/'Mountain.grass.f32').exists():
        subprocess.run([sys.executable,'-B','tools/w10_surface.py'],cwd=tree,check=True)
    if digest(runtime/'Mountain.grass.f32')!=digest(migration.parents[1]/'dev/src/editor/Mountain.grass.f32'):
        raise ValueError('Mountain seed mismatch')
    (runtime/'assets.tsv').write_text(''.join(f'{k}\t{v}\n' for k,v in files.items()),encoding='utf8')
    print('Verified Mountain map and seed',tree)

def calcite():
    # The original Wave 15 source library and the green meadow remain immutable.
    import cbor2
    from w151_dripstone import taper
    source=slot/'Wave15Vegetation/library'
    dest=slot/'demos/calcite'
    dest.mkdir(exist_ok=True)
    for path in source.glob('*.isodist'):
        data=path.read_bytes()
        if path.stem=='Rock':
            doc=cbor2.loads(data)
            for model in doc['models'][:3]: model['vertices']=taper(model['vertices'])
            doc.update(name='Limestone stalactite',mode=0,views=1)
            doc['models'][3]=dict(w=1,h=1,color=bytes(4),depth=b'',normals=b'',vertices=b'')
            data=cbor2.dumps(doc)
        target=dest/path.name
        if not target.exists(): target.write_bytes(data)
        if target.read_bytes()!=data: raise ValueError(target)

def plants():
    media=Path(next(line.split('=',1)[1] for line in subprocess.check_output(['git','lfs','env'],text=True).splitlines()
                    if line.startswith('LocalMediaDir=')))
    manifest={}
    for line in subprocess.check_output(['git','lfs','ls-files','-l','-I','Wave15Vegetation/**','HEAD'],text=True).splitlines():
        oid,_,name=line.split(' ',2)
        src=media/oid[:2]/oid[2:4]/oid
        if not src.is_file() or digest(src)!=oid: raise ValueError(name)
        manifest[name]=dict(source=str(src),sha256=oid)
        # Conversion enumerates a directory by extension. Expose only the nine
        # input documents and rock mesh, never a writable link to an LFS object.
        if name.endswith('.isodist') or name.endswith('Rock/lod0.obj'):
            dst=slot/name
            dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists():
                with dst.open('xb') as f: f.write(src.read_bytes())
            if digest(dst)!=oid: raise ValueError(dst)
    if len(manifest)!=100: raise ValueError('Incomplete vegetation library')
    (slot/'reports/vegetation-inputs.json').write_text(json.dumps(manifest,indent=2))
    print('Verified all 100 Wave 15 objects')

if __name__=='__main__':
    plants()
    for tree in sys.argv[1:] or ['.']: bind(Path(tree).resolve())
