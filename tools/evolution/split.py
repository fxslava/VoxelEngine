"""Preserve original captured jobs except for dense private output addresses."""
from pathlib import Path
import collections, json, struct, sys, hashlib
root=Path(sys.argv[1])
sites=json.loads((root/'sites.json').read_text())
stream=(root/'stream.bin').read_bytes()
offset=4+4*struct.unpack_from('<I',stream)[0]
(root/'fields.bin').write_bytes(stream[4:offset])
print('header',struct.unpack_from('<4I12f',stream,4))
groups={name:{} for name in sites}
before=set()
while offset<len(stream):
    frame,n=struct.unpack_from('<II',stream,offset)
    offset+=8
    name=list(sites)[min((frame-1)//36,6)]
    for i in range(n):
        job=stream[offset:offset+112]
        offset+=112
        x,y,z,l=struct.unpack_from('<4i',job)
        ox,oy,oz,step=struct.unpack_from('<4f',job,80)
        pitch=step*2.**l
        if name=='Excavated':
            if frame<=268:
                before.add(job[:16])
                continue
            if job[:16] in before: continue
        d=sum((a+(b*4+1.5)*pitch-c)**2 for a,b,c in zip((ox,oy,oz),(x,y,z),sites[name]))
        groups[name].setdefault(job[:16],(d,l,frame,job))
assert offset==len(stream)
used=set()
sets={'train':[], 'hold':[]}
manifest={}
for name,rows in groups.items():
    print(name,len(rows),collections.Counter(r[1] for r in rows.values()))
    ordered=sorted(v for k,v in rows.items() if k not in used)
    levels=sorted(set(r[1] for r in ordered))
    pick=[]
    for level in levels:
        pick.extend([r for r in ordered if r[1]==level][:24])
    pick=(pick+[r for r in ordered if r not in pick])[:384]
    pick.sort(key=lambda r:r[2])
    print(len(pick), min(r[0] for r in pick)**.5, max(r[0] for r in pick)**.5,struct.unpack_from('<4f',pick[0][3],80))
    for j,(d,l,frame,job) in enumerate(pick):
        split='hold' if j%3==1 else 'train'
        used.add(job[:16])
        target=sets[split]
        target.append(job[:16]+struct.pack('<I',len(target))+job[20:])
        manifest.setdefault(split,[]).append([name,frame,l,round(d**.5,3)])
for name,rows in sets.items():
    (root/(name+'.bin')).write_bytes(b''.join(rows))
    print(name,len(rows),hashlib.sha256(b''.join(rows)).hexdigest())
(root/'manifest.json').write_text(json.dumps(manifest))
