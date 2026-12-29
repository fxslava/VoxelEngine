"""Unseen validation clusters from unused captured Mountain regions."""
import json,struct,sys,hashlib
from pathlib import Path
from corpus import keys,collect,clusters,quota
root=Path(sys.argv[1])
excluded=set()
for name in ['train','hold','p8192','blind','plates']:
    excluded.update(keys((root/(name+'.bin')).read_bytes()))
stream=(root/'stream.bin').read_bytes()
sites=json.loads((root/'sites.json').read_text())
rows=collect(stream,sites,excluded)
buf=bytearray()
source=[]
for i,(site,group) in enumerate(rows.items()):
    # Hold back the middle distance quartiles, outside the initial selection.
    region=dict(sorted(group.items(),key=lambda x:x[1][0])[len(group)//3:len(group)*2//3])
    selected=clusters(region,quota(2048,i,len(rows)),excluded,False)
    for k in selected:
        _,frame,offset=group[k]
        source.append((site,frame,offset))
        buf.extend(stream[offset:offset+16]+struct.pack('<I',len(buf)//112)+stream[offset+20:offset+112])
    assert not excluded.intersection(selected)
    excluded.update(selected)
assert len(keys(buf))==2048
(root/'reserve.bin').write_bytes(buf)
(root/'reserve.json').write_text(json.dumps(dict(source=source,sha256=hashlib.sha256(buf).hexdigest())))
