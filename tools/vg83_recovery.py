"""Lossless block deltas for disposable replay profiles only. Keep the fixture and every edit."""
from pathlib import Path
import argparse
import hashlib
import json
import struct
import zlib

BLOCK = 65536
MAGIC = b'VG83DEL1'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').digest()


def encode(base, source, delta):
    with base.open('rb') as b, source.open('rb') as s, delta.open('xb') as d:
        d.write(MAGIC + digest(base) + digest(source) + struct.pack('<Q',source.stat().st_size))
        while chunk := s.read(BLOCK):
            data = b'' if chunk == b.read(BLOCK) else zlib.compress(chunk,1)
            d.write(struct.pack('<I',len(data)))
            d.write(data)


def decode(base, delta, target=None):
    with delta.open('rb') as d, base.open('rb') as b:
        if d.read(8)!=MAGIC or d.read(32)!=digest(base):
            raise ValueError('Different source asset')
        expected=d.read(32)
        size=struct.unpack('<Q',d.read(8))[0]
        check=hashlib.sha256()
        for start in range(0,size,BLOCK):
            n=struct.unpack('<I',d.read(4))[0]
            block=b.read(BLOCK)
            if n:
                block=zlib.decompress(d.read(n))
            if len(block)!=min(BLOCK,size-start):
                raise ValueError('Incomplete block')
            check.update(block)
            if target:
                target.write(block)
        if check.digest()!=expected or d.read(1):
            raise ValueError('Profile verification failed')
        return expected


def archive(run, package, session):
    # Only compact artifacts inside this checkout's slot, never authored scenes.
    slot=Path(__file__).resolve().parents[2]
    parent=slot/'reports'
    lease=json.loads(slot.with_suffix('.lease.json').read_text(encoding='utf-8-sig'))
    if lease['session']!=session or lease['state']!='active':
        raise ValueError('Different lease')
    if (not run.is_relative_to(parent) or not package.is_relative_to(slot)
            or not (run/'times.json').exists()):
        raise ValueError('Expected a completed slot-local run')
    meta=json.loads((run/'run.json').read_text())
    if meta['code'] or Path(meta['command'][0]).resolve() != package/'EditorApp.exe':
        raise ValueError('Different editor or failed run')
    for p in (run/'prefs/ISOLITH/Recovery').glob('*/terrain.vta'):
        if p.resolve()!=p or p.stat().st_nlink!=1 or not p.is_file():
            raise ValueError('Unsafe profile')
        base,=(package/'assets/scenes'/(meta['scene']+'.layers')).glob('*/terrain.vta')
        delta=p.with_suffix('.vta.delta')
        if not delta.exists():
            encode(base,p,delta)
        if decode(base,delta)!=digest(p):
            raise ValueError('Profile changed')
        print('Verified replay delta',p,delta.stat().st_size,flush=True)
        p.unlink()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help='Package DX12 directory, or unmodified base .vta for restore')
    parser.add_argument('path',type=Path,help='Completed disposable replay directory, or delta for restore')
    parser.add_argument('--restore',type=Path,help='New recovery file')
    parser.add_argument('--session')
    a=parser.parse_args()
    if a.restore:
        with a.restore.open('xb') as output:
            decode(a.source,a.path,output)
    else:
        archive(a.path.resolve(),a.source.resolve(),a.session)
