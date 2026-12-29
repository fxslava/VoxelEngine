"""Bind a migration without duplicating terrain or modifying the input map."""
import argparse
import hashlib
import json
from pathlib import Path


def mapped(runtime, migration, lod=None, reference=False, *, color_lod=None, color_bc7=None):
    inputs=json.loads((runtime/'inputs.json').read_text())['assets']
    report=json.loads((migration/'migration.json').read_text())
    if report['inputOids']!={k:v['oid'] for k,v in inputs.items()}:
        raise ValueError('Inputs changed since conversion')
    files={k:Path(v['source']) for k,v in inputs.items()}
    for key,item in report.get('localDependencies',{}).items():
        source=Path(item['source'])
        with source.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=item['sha256']:
                raise ValueError(key)
        files[key]=source
    for key,item in report['scenes'].items():
        target=migration/key
        if hashlib.sha256(target.read_bytes()).hexdigest()!=item['outputSha256']:
            raise ValueError(key)
        files[key]=target
        if color := item.get('colormap'):
            name='Mountain.Color.L'+str(color_lod or report['defaultLod'])
            info=report['datasets'][name]
            # Honor the scene's primary codec by default, including old migrations.
            if color_bc7 is not None:
                codec='BC7_UNORM' if color_bc7 else 'RGBA8'
                if info['codec']!=codec:
                    info=info.get('bc7' if color_bc7 else 'reference')
                    if not info or info['codec']!=codec:
                        raise ValueError(f'{name} lacks {codec}. Reconvert with --reference.')
            field=target.with_name(info['file'])
            if hashlib.sha256(field.read_bytes()).hexdigest()!=info['sha256']:
                raise ValueError(field)
            files[Path(key).with_name(color).as_posix()]=field
        mask=target.with_name(item['dataset'])
        if mask.name.startswith('Mountain.'):
            name='Mountain.L'+str(lod or report['defaultLod'])
            mask=mask.with_name(name+('.rgba8.vvm' if reference else '.vvm'))
            info=report['datasets'][name]
            if reference:
                info=info['reference']
        else:
            info=report['datasets'][key]
        if hashlib.sha256(mask.read_bytes()).hexdigest()!=info['sha256']:
            raise ValueError(mask)
        files[Path(key).with_name(item['dataset']).as_posix()]=mask
    return files


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('migration',type=Path)
    p.add_argument('--runtime',type=Path,default=Path('out/dev/src/editor'))
    p.add_argument('--lod',type=int,choices=[2,3])
    p.add_argument('--color-lod',type=int,choices=[2,3])
    p.add_argument('--color-bc7',action=argparse.BooleanOptionalAction,default=None,
                   help='Override the migrated codec. --no-color-bc7 selects an RGBA8 reference.')
    p.add_argument('--reference',action='store_true')
    a=p.parse_args()
    files=mapped(a.runtime,a.migration.resolve(),a.lod,a.reference,color_lod=a.color_lod,color_bc7=a.color_bc7)
    if any((a.runtime/k).exists() for k in files):
        raise ValueError('Local input would override migration')
    (a.runtime/'assets.tsv').write_text(''.join(f'{k}\t{v}\n' for k,v in files.items()),encoding='utf8')
