"""Private development runtimes from a resolved checkout. No shared writable paths."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil

HERE=Path(__file__).resolve().parent
SOURCE=Path('out/dev/src/editor').resolve()


def deploy(runtime,base,name,exe,source=SOURCE):
    assert name in ('P7a','P14b')
    runtime.mkdir(parents=True,exist_ok=False)
    for pattern in ['assets.tsv','EditorApp.exe','*.dll','D3D12','shaders','assets']:
        for src in source.glob(pattern):
            if src.is_dir():
                if src.name=='assets':
                    (runtime/'assets/scenes').mkdir(parents=True)
                else:
                    shutil.copytree(src,runtime/src.name)
            else:
                shutil.copyfile(src,runtime/src.name)
    shutil.copyfile(exe,runtime/'EditorDx12.exe')
    for src in (base/name).glob('geo*.hlsl*'):
        shutil.copyfile(src,runtime/'shaders'/src.name)
    assert (runtime/'shaders/geoGenerator.hlsli').read_bytes()==(base/name/'geoGenerator.hlsli').read_bytes()
    return runtime


def adaptive(base):
    for name in ['P7a','P14b']:
        deploy(base/'interactive'/('Adaptive-'+name),base,name,SOURCE/'EditorDx12.exe')


def interactive(base):
    for name in ['P7a','P14b']:
        folder=deploy(base/'interactive'/name,base,name,base/'frozen-runtime/EditorDx12.exe',base/'frozen-runtime')
        files=['EditorDx12.exe','assets.tsv','shaders/geoBake.hlsl','shaders/geoDetail.hlsl','shaders/geoGenerator.hlsli']
        print(name,{s:hashlib.sha256((folder/s).read_bytes()).hexdigest() for s in files})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--adaptive', action='store_true')
    args=parser.parse_args()
    (adaptive if args.adaptive else interactive)(args.root.resolve())
