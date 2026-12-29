import numpy as np
from pathlib import Path
import sys,json
root=Path(sys.argv[1])
raw=np.fromfile(root/'counts-Counts.raw',dtype='<u4')
n=len(raw)//5
a,_,b,c=raw[:4*n].reshape(-1,4).T
d=raw[4*n:]
metrics={'hashes':a&65535,'noise':(a>>16)&255,'octaves':a>>24,'visits':b&65535,
         'stoneBands':(b>>16)&255,'waveWidth':b>>24,'directoryReads':c&65535,'fieldWords':c>>16}
result={k:dict(mean=float(v.mean()),min=int(v.min()),max=int(v.max()),sum=int(v.sum())) for k,v in metrics.items()}
result['stoneLaneFraction']=float((d&65535).sum()/(d>>16).sum()/16)
result['fieldPayloadBytes']=int(16*(c&65535).sum()+4*(c>>16).sum())
print(result)
(root/'counts.json').write_text(json.dumps(result,indent=2))
