"""Independent Canyon/Mountain saved mixed-stroke audit for BASE/VG.
python -B tools/audit_sculpt_snapshot.py path/to/dx-Canyon-cold-mixed > result.json

Requires run.json, saved after.scene, VTA, events.csv and numpy.
If reopened.scene is present, also verify the restarted editor save. Original
height records have one layer and the edit is a single masked voxel layer.
An MC-active cell straddles the byte threshold of 127. Draw refers to the
packet selection, not actual GPU raster coverage. Read-only.
"""
from pathlib import Path
from collections import Counter
import hashlib, itertools, json, re, struct, sys
import numpy as np


def snapshot(scene):
    doc = json.loads(scene.read_text(encoding="utf-8-sig"))
    assert not doc["entities"]
    path = scene.with_suffix('.layers')/doc['voxelSnapshot']['id']/'terrain.vta'
    assert path.stat().st_size == doc['voxelSnapshot']['files']['terrain.vta']['bytes']
    return path, doc['voxelSnapshot']['terrainRevision']


def read_journal(folder):
    path, revision = snapshot(folder/'after.scene')
    f = path.open('rb')
    heights, edits, markers = {}, {}, []
    while data := f.read(96):
        magic, op, seq, high, _, _, lod, x, y, z, hi, order, kind, blend = struct.unpack_from('<14I',data)
        assert magic == 0x31415456 and not high
        if op == 1 and not kind:
            assert not blend and seq == 1 and (lod,x,z) not in heights
            heights[lod,x,z]=(f.tell(), y, hi, struct.unpack_from('<f',data,56)[0])
            f.seek(4096,1)
        elif op == 1:
            assert kind == 1 and blend == 3 and seq == 2 and (lod,x,y,z) not in edits
            d = np.frombuffer(f.read(65536),np.uint8).reshape((2,32,32,32))
            assert np.isin(d[1],[0,255]).all()
            edits[lod,x,y,z] = d
        else:
            assert op in (3,4,5)
            markers.append((seq,op))
            if seq == 1:
                prefix = f.tell()
            grid=struct.unpack_from('<3I4f',data,16)
    assert markers == [(1,3),(2,3),(3,4),(4,5)], markers
    assert markers[-1][0] == revision
    run = json.loads((folder/'run.json').read_text(encoding="utf-8-sig"))
    f.seek(0)
    h = hashlib.sha256()
    remaining = prefix
    while remaining:
        block = f.read(min(remaining, 1 << 20))
        if not block:
            raise EOFError(path)
        h.update(block)
        remaining -= len(block)
    log=(folder/'engine.log').read_text(encoding="utf-8",errors="replace")
    commit, = re.findall(r'\[SculptCommit\] .*?generation=(\d+)',log)
    # This fixture has no VXD pages. Undo and redo each advance the
    # terrain view once, independently of the durable history counter.
    proof = dict(final_view_revision=int(commit)+2, revision=run['revision'], binary=run['binary'], terrain_revision=revision,
                 original_sha256=h.hexdigest(), original_matches=h.hexdigest()==run['terrain'],
                 pages=[dict(key=k, sha256=hashlib.sha256(v).hexdigest()) for k,v in sorted(edits.items())])
    while block := f.read(1 << 20):
        h.update(block)
    proof['after_sha256']=h.hexdigest()
    proof['reopened_matches'] = None
    reopened = folder/'reopened.scene'
    if reopened.exists():
        target, generation = snapshot(reopened)
        with target.open('rb') as retry:
            proof['reopened_sha256'] = hashlib.file_digest(retry,'sha256').hexdigest()
        proof['reopened_matches'] = generation == revision and proof['reopened_sha256']==proof['after_sha256']
    return f, grid, heights, edits, markers, proof


def reconstruct(folder):
    f, grid, heights, edits, markers, proof = read_journal(folder)
    nx,ny,nz,ox,oy,oz,step = grid
    lods = [Counter() for _ in range(11)]
    masks, before, after = {}, {}, {}
    samples = np.zeros((32,32,32),dtype=np.uint8)
    def brick(key):
        if key in before:
            return
        l,x,y,z = key
        a = samples
        if (l,x,z) in heights:
            position,lo,hi,bottom = heights[l,x,z]
            if lo <= y <= hi:
                f.seek(position)
                h = np.frombuffer(f.read(4096),'<f4').reshape((32,32))
                pitch = step*(1<<l)
                wy = oy+(np.arange(32,dtype=np.float32)+32*y)[:,None,None]*pitch
                valid = h != -np.finfo(np.float32).max
                a = np.clip(127.5-127*(wy-np.where(valid,h,0))/(2*pitch),0,255).astype(np.uint8)
                a[:,~valid] = 0
                a[np.broadcast_to(wy<bottom,a.shape)]=0
        before[key]=a
        if key in edits:
            d,m=edits[key]
            after[key]=np.where(m,d,a)
            masks[key]=m
        else:
            after[key]=a
            masks[key]=samples

    owners=set()
    bounds=[]
    for key in edits:
        brick(key)
        l,x,y,z = key
        stats=lods[l]
        stats['edited_pages']+=1
        stats['masked_samples']+=int(np.count_nonzero(masks[key]))
        changed=after[key]!=before[key]
        stats['changed_samples']+=int(np.count_nonzero(changed))
        stats['new_solid_samples']+=int(np.count_nonzero((after[key]>127) & (before[key]<=127)))
        stats['removed_solid_samples']+=int(np.count_nonzero((after[key]<=127) & (before[key]>127)))
        if not l and changed.any():
            indices=np.argwhere(changed)[:,[2,0,1]]
            world=([32*x,32*y,32*z]+indices)*step+[ox,oy,oz]
            bounds.extend([world.min(axis=0),world.max(axis=0)])
        for dy,dz,dx in itertools.product((0,1),repeat=3):
            cuts=tuple(0 if d else slice(None) for d in (dy,dz,dx))
            if min(x-dx,y-dy,z-dz)>=0 and changed[cuts].any():
                owners.add((l,x-dx,y-dy,z-dz))
        if l==10: continue
        parent=(l+1,x//2,y//2,z//2)
        brick(parent)
        target=tuple(slice(k%2*16,k%2*16+16) for k in (y,z,x))
        active=masks[key].reshape(16,2,16,2,16,2).max(axis=(1,3,5))
        expected=(4+after[key].reshape(16,2,16,2,16,2).sum(axis=(1,3,5)))//8
        delta=np.abs(expected.astype(int)-after[parent][target].astype(int))
        parent_stats=lods[l+1]
        parent_stats['mask_errors']+=int(np.count_nonzero(active!=masks[parent][target]))
        parent_stats['box_errors']+=int(np.count_nonzero(delta[active>0]))
        parent_stats['max_box_error']=max(parent_stats['max_box_error'],int(delta[active>0].max(initial=0)))

    def padded(key, cache):
        l,x,y,z=key
        out=np.zeros((33,33,33),dtype=np.uint8)
        for dy,dz,dx in itertools.product((0,1),repeat=3):
            owner=(l,x+dx,y+dy,z+dz)
            brick(owner)
            target=tuple(32 if d else slice(0,32) for d in (dy,dz,dx))
            source=tuple(0 if d else slice(None) for d in (dy,dz,dx))
            out[target]=cache[owner][source]
        return out

    def cells(a):
        return [a[i:i+32,j:j+32,k:k+32] for i,j,k in itertools.product((0,1),repeat=3)]
    def surface(a):
        return (np.minimum.reduce(a)<=127)&(np.maximum.reduce(a)>127)
    def extent(q,key):
        h=np.where(q)[0]
        if not h.size: return None
        return [oy+(32*key[2]+int(y))*step*(1<<key[0]) for y in (h.min(),h.max()+1)]

    targets=[]
    for key in sorted(owners):
        was=padded(key,before)
        now=padded(key,after)
        prev,cur=surface(cells(was)),surface(cells(now))
        changed=np.logical_or.reduce(cells(was!=now))
        active=changed & (prev|cur)
        if not active.any(): continue
        stats=lods[key[0]]
        stats['changed_surface_pages']+=1
        stats['new_surface_pages']+=int(not prev.any() and cur.any())
        stats['changed_surface_cells']+=int(active.sum())
        stats['new_surface_cells']+=int((~prev&cur).sum())
        stats['removed_surface_cells']+=int((prev&~cur).sum())
        stats['changed_seam_cells']+=int(active.sum()-active[1:-1,1:-1,1:-1].sum())
        # Independent center gradient of the trilinear density field.
        def gradients(values):
            parts = [p.astype(np.float32) for p in cells(values)]
            return np.stack([sum(p if i&(1<<axis) else -p for i,p in enumerate(parts))
                             for axis in (0,2,1)],axis=-1)
        n0,n1=gradients(was)[active],gradients(now)[active]
        stats['changed_gradient_cells']+=int(np.count_nonzero(np.any(n0!=n1,axis=1)))
        bending=np.linalg.norm(np.cross(n0,n1),axis=1)>0
        stats['rotated_gradient_cells']+=int(np.count_nonzero(bending))
        targets.append(dict(key=key, old_y=extent(prev&changed,key), new_y=extent(cur&changed,key),
                            created_page=not prev.any() and bool(cur.any())))
    f.close()
    # Full-key Present bins. Record whether each modified owner has a selected
    # run at its own or coarser cascade. Do not equate this with pixel change.
    n=1
    first, last, drawn, requests, added, need = {}, {}, {}, {}, {}, {}
    preview=False
    for line in (folder/'events.csv').open('rb'):
        _,event,l,x,y,z,s,v=line.split(b',')
        if event==b'preview': preview=True
        if event==b'present':
            last=drawn
            drawn={}
            n+=1
        if event not in (b'draw',b'add',b'request',b'need'): continue
        k=(int(l),int(x),int(y),int(z))
        if event==b'draw':
            drawn[k]=int(v)
            if int(v)>1: first.setdefault(k,n)
        elif preview:
            {b'add':added,b'need':need,b'request':requests}[event].setdefault(k,n)
    for t in targets:
        k=t['key']
        t.update(first_need=need.get(k),first_request=requests.get(k),first_add=added.get(k),
                 first_edited_draw=first.get(k))
        l,x,y,z=k
        while l<11:
            cover=l,x,y,z
            if cover in last:
                t.update(final_cover=cover,revision=last[cover])
                break
            l,x,y,z=l+1,x>>1,y>>1,z>>1
    fine=[t for t in targets if not t['key'][0] and t['new_y']]
    return dict(case=str(folder),markers=markers,proof=proof,levels=[dict(lod=l,**c) for l,c in enumerate(lods)],
                changed=[np.min(bounds,axis=0).tolist(),np.max(bounds,axis=0).tolist()] if bounds else None,
                fine_surface_pages=len(fine),fine_covered=sum('final_cover' in t for t in fine),
                fine_edit_revision=sum(t.get('revision')==proof['final_view_revision'] for t in fine),
                targets=targets)

if __name__=='__main__':
    result = reconstruct(Path(sys.argv[1]))
    print(json.dumps(result,indent=2))
    proof = result['proof']
    invalid = any(l.get('box_errors') or l.get('mask_errors') for l in result['levels'])
    raise SystemExit(int(invalid or not proof['original_matches'] or proof.get('reopened_matches') is False
                         or result['fine_edit_revision'] != result['fine_surface_pages']
                         or not result['fine_surface_pages']))
