"""Preserve repeated pilot images as reversible RGBA deltas across variants."""
from pathlib import Path
import zlib,sys,hashlib
import numpy as np
from PIL import Image
root=Path(sys.argv[1]).resolve()/'integration'
def pixels(path):
    with Image.open(path) as im:return np.asarray(im.convert('RGBA'))
for scene in (root/'Mountain-256-0-Ref').glob('frame-*.png'):
    base=pixels(scene)
    for name in ['X6','P7a']:
        overlay=root/('Mountain-256-0-'+name)/scene.name
        target=overlay.with_suffix('.xor')
        if not target.exists() and overlay.exists() and sys.argv[2]=='pack':
            try: image=pixels(overlay)
            except (OSError,ValueError):continue
            if image.shape!=base.shape:continue
            data=hashlib.sha256(image).digest()+zlib.compress((image^base).tobytes(),4)
            if len(data)>=overlay.stat().st_size:continue
            target.write_bytes(data)
        if not target.exists(): continue
        data=target.read_bytes()
        restored=base^np.frombuffer(zlib.decompress(data[32:]),dtype='u1').reshape(base.shape)
        if hashlib.sha256(restored).digest()!=data[:32]:raise RuntimeError(target)
        if sys.argv[2]=='pack' and overlay.exists() and not overlay.is_symlink() and overlay.resolve().is_relative_to(root):
            if np.array_equal(restored,pixels(overlay)):overlay.unlink()
        if sys.argv[2]=='restore' and not overlay.exists():Image.fromarray(restored).save(overlay)
