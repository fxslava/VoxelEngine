"""Store replay readbacks as lossless XOR deltas from each adjacent Ref.raw."""
import argparse, hashlib, json, zlib
from pathlib import Path
import numpy as np
cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument('root',type=Path)
cli.add_argument('mode',choices=['pack','check','restore'])
args=cli.parse_args()
root=args.root.resolve(strict=True)
def delta(data,ref):
    assert len(data)==len(ref)
    return (np.frombuffer(data,'u1') ^ np.frombuffer(ref,'u1')).tobytes()
def digest(data):
    return hashlib.sha256(data).hexdigest()
for base in sorted(root.glob('*-Ref.raw')):
    prefix=base.name[:-7]
    ref=base.read_bytes()
    if args.mode=='pack':
        for path in root.glob(prefix+'*.raw'):
            if path==base:continue
            if path.is_symlink() or path.resolve().parent!=root:raise ValueError(path)
            raw=path.read_bytes()
            target=path.with_suffix('.xor')
            payload=bytes.fromhex(digest(raw))+zlib.compress(delta(raw,ref),6)
            if not target.exists():
                with target.open('xb') as f:f.write(payload)
            stored=target.read_bytes()
            if stored!=payload or delta(zlib.decompress(stored[32:]),ref)!=path.read_bytes():
                raise RuntimeError(target)
            path.unlink()
    for path in root.glob(prefix+'*.xor'):
        payload=path.read_bytes()
        raw=delta(zlib.decompress(payload[32:]),ref)
        if bytes.fromhex(digest(raw))!=payload[:32]:raise ValueError(path)
        dest=path.with_suffix('.raw')
        if args.mode=='restore' and not dest.exists():
            with dest.open('xb') as f:f.write(raw)
    print(prefix,'verified',flush=True)
