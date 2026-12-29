"""Cross-check archived timing sets and count redundant lattice evaluations."""
import csv, json, hashlib, sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
def read(path):
    return json.loads((root/path).read_text())
def sha(path):
    return hashlib.sha256((root/path).read_bytes()).hexdigest()
raw=np.fromfile(root/'replaycheck-Reuse.raw',dtype='<u4')
n=len(raw)//5
reused,_,all_planes,warp=raw[:4*n].reshape(-1,4).T
reuse=dict(samples=n,overlap=int(reused.sum()),planes=int(all_planes.sum()),
           same_warp_coordinates=int(warp.sum()),reuse_fraction=float(reused.sum()/all_planes.sum()))
assert np.all(reused<=all_planes) and np.all(warp==32)
(root/'reuse.json').write_text(json.dumps(reuse,indent=2))
print(reuse)
assert sha('replaycheck-Ref.raw')==sha('g4qa-Ref.raw')
ref=np.fromfile(root/'g5qa-Ref.raw',dtype='u1')
import zlib
delta=(root/'g5qa-P7a.xor').read_bytes()
assert sha('replaycheck-Selected.raw')==delta[:32].hex()
assert np.array_equal(ref ^ np.frombuffer(zlib.decompress(delta[32:]),'u1'),np.fromfile(root/'replaycheck-Selected.raw',dtype='u1'))
for name,meta in read('corpus.json')['datasets'].items():
    assert sha(name+'.bin')==meta['sha256']
for name,digest in read('corpus.json')['inputs'].items():
    assert sha(name)==digest
assert sha('reserve.bin')==read('reserve.json')['sha256']
for file in root.glob('*/build.json'):
    manifest=json.loads(file.read_text())
    for name,obj in manifest['stages'].items():
        assert sha(file.parent/(name+'.dxil'))==obj['hash']
count=0
for pattern in ('g?-*.csv','fix-*.csv','stages-*.csv','replaycheck.csv'):
    for path in root.glob(pattern):
        runs=list(csv.DictReader(path.open()))
        timed=[row for row in runs if int(row['round'])>=0]
        seq=[r['id'] for r in timed if int(r['round'])==0]
        assert seq[0]=='Ref' and len(set(seq))==len(seq)
        rounds=len(timed)//len(seq)
        assert rounds%2==0 and rounds>=6
        for r in range(rounds):
            assert [v['id'] for v in timed if int(v['round'])==r]==seq[::1-2*(r%2)]
        for row in runs:
            assert float(row['total_us'])>0 and int(row.get('unstable_bytes',0))==0
            if row['id']=='Ref':assert int(row['different_bytes'])==0
        count+=len(timed)
print('Verified',count,'paired observations and SHA-256 manifests')
routes=list(root.glob('paired/*/summary.json'))
assert len(routes)==24
for p in routes:
    result=json.loads(p.read_text())
    receipt=json.loads((p.parent/'run.json').read_text())
    assert receipt['ok'] and receipt['exe']==sha('editor/EditorDx12.exe')
    assert result['repaint']['refreshed'] and result['repaint']['invalidations']
    assert all(receipt['env'].get(k)==v for k,v in dict(ISOLITH_GEO_TILING='8',
        ISOLITH_GEO_OCTAVES='20',ISOLITH_GEO_RETAIN='1',ISOLITH_GEO_BATCH=str(result['budget'])).items())
    assert 'ISOLITH_GEO_MOVING_BATCH' not in receipt['env']
print('Verified 24 editor receipts, fixed budgets and regeneration')
