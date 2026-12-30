"""Wave 15.2 trace reduction. Only profile runs without synchronous export."""
import csv, json, re
from pathlib import Path
import numpy as np
from PIL import Image
from w151_metrics import dist, timings, SCOPES, read_csv

root=Path.cwd()
reports=root.parent/'reports'
SCOPES.update({'Probe Trace':'probe','Deferred composition':'composition','Material_Residency':'materials',
               'Lighting_Pass':'lighting','Material GPU planning':'planning','Material decode':'decode',
               'Vegetation resolve':'foliageResolve','Foliage lighting':'foliageResolve'})
def log(folder):return (folder/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
def images(folder):
    return {label:'frame-'+frame+'.png' for label,frame in re.findall(r'\[ModelCapture\] (\S+) frame (\d+)',log(folder))}
def rows(path):
    if not path.exists():return []
    return list(read_csv(path))
def stats(folder):
    name=folder.name
    receipt=json.loads((folder/'run.json').read_text())
    if receipt.get('exit')!=0 or '--capture-dir' in receipt['command']:return
    if not (folder/'profile.csv.frames.csv').exists():return
    message=log(folder)
    if '[error]' in message or 'Frame limit reached' not in message:return
    a,b=(35,110)
    if name.startswith('handles'):a,b=50,373
    if name.startswith('layers'):a,b=35,208
    if name.startswith('paint'):a,b=35,195
    if name.startswith(('return','extended','long','oblique')):a,b=48,388
    data=timings(folder)
    if not data or min(data)>a or max(data)<b: return
    window=[data[f] for f in range(a,b+1)]
    if not all('gpu' in x and 'cpu' in x for x in window):return
    summary={k:dist([v[k] for v in window if k in v]) for k in sorted(set().union(*window))}
    summary['samples']={k:sum(k in v for v in window) for k in summary}
    mem=[int(s) for s in re.findall(r'DXGI local (\d+) MiB',message)]
    # The material trace starts at one. The graphics profiler starts at zero.
    material=sorted((r for r in rows(folder/'materials.csv') if a<=int(r['frame'])-1<=b),key=lambda r:int(r['frame']))
    foliage=[r for r in rows(folder/'grass.csv') if a<=int(r['frame'])<=b]
    def total(records,key):return sum(int(r[key]) for r in records)
    if material:
        summary.update(materialUs=dist([float(r['gpu_us']) for r in material]),
            pages=total(material,'generated'),published=total(material,'published'),invalidated=total(material,'invalidated'),
            refreshed=total(material,'refreshed'),uncovered=total(material,'uncovered_pixels'),
            backlog=[int(material[0]['pending']),max(int(r['pending']) for r in material),int(material[-1]['pending'])],
            pagesPerSecond=round(1000*total(material,'generated')/sum(r['cpu'] for r in window),1))
    if foliage:
        for k in ('s1','admissionChunks','densityPages','colorPages','composed','cubeEvictions','deferred','billboards'):
            if k in foliage[0]:summary[k]=total(foliage,k)
        summary['geometryDraws']=[total(foliage,'draw'+str(i)) for i in range(3)]
        summary['meshDraws']=[total(foliage,'mesh'+str(i)) for i in range(3)]
    inputs=rows(folder/'input.csv')
    if inputs:
        strokes=[(int(r['renderReturnUs'])-int(r['inputUs']))/1000 for r in inputs if a<=int(r['frame'])<=b and r.get('stroke')=='1' and r['left']=='1']
        if strokes:summary.update(inputMs=dist(strokes),strokeSamples=len(strokes))
    drag=re.findall(r'ParameterReplay\] frame=\d+ input_to_render_return_us=(\d+)',message)
    if drag: summary.update(inputMs=dist([int(x)/1000 for x in drag]),strokeSamples=len(drag))
    summary.update(window=[a,b],localMiB=max(mem,default=None),commit=receipt['commit'][:8],
        intervalZero='syncInterval=0' in message,uncapped='frameLimiter=none' in message)
    return summary

def rgb(path):
    with Image.open(path) as image:
        data=np.asarray(image.convert('RGB'),dtype='float32')/255
    return data**2.2
def mean(x,valid):
    if not valid.any():return None
    return np.round(x[valid].astype('float64').mean(axis=0),6).tolist()
def probe(folder):
    paths=images(folder)
    out=[]
    for key,file in paths.items():
        if key.startswith(('rgb','albedo')): continue
        p=rgb(folder/file)
        mask=p[:,:,2]>.25
        exact=p[:,:,2]>.75
        fallback=mask & ~exact
        measured=p[:,:,1]*12
        label=key[5:] if key.startswith('level') else key
        entry=dict(label=key,image=file,valid=round(float(mask.mean()),6),exact=round(float(exact.mean()),6),
                   resolved=mean(measured,mask),coverage=mean(p[:,:,0],mask),
                   exactCoverage=mean(p[:,:,0],exact),fallbackCoverage=mean(p[:,:,0],fallback))
        for prefix in ('rgb','albedo'):
            if prefix+label in paths:
                path=paths[prefix+label]
                entry[prefix]=mean(rgb(folder/path),mask)
                entry[prefix+'Image']=path
        out.append(entry)
    return out

def main():
    results={}
    for folder in sorted(reports.glob('*')):
        if not (folder/'run.json').exists(): continue
        if folder.name.startswith(('compare','paint','layers','handles','return','extended','long','oblique')):
            row=stats(folder)
            if row:
                results[folder.name]=row
                print(folder.name,'CPU',row['cpu'],'GPU',row['gpu'],'veg',row.get('vegetation'),flush=True)
        if folder.name.startswith(('mips','vista','coverflight')) and (folder/'engine.log').exists():
            saved=folder/'coverage.json'
            summary=json.loads(saved.read_text()) if saved.exists() else probe(folder)
            (folder/'coverage.json').write_text(json.dumps(summary,indent=2))
            for r in summary:print(folder.name,r['label'],r['resolved'],r['exact'],r['coverage'],r.get('rgb'))
    (reports/'statistics.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__': main()
