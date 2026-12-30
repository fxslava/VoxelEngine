"""Compare equal XZ areas. Visible pixels are integrated within each quadrat first."""
import sys, json
from w152_stats import reports, images, np, rgb

DENSITIES=(0,10,25,50,75,100)
RANGES=('near','mid','far','vista')
def measure(folder,suffix=""):
    paths=images(folder)
    result={}
    for pos in RANGES:
        files={channel:paths[channel+pos+suffix] for channel in ('world','coverage','linear','lit','albedo')}
        def read(channel): return rgb(folder/files[channel])
        world=read('world')
        x,z=(world[...,:2]*20.-10.).transpose(2,0,1)
        mask=(abs(x)<5)&(abs(z)<3)&(world[:,:,2]>.25)
        # One-metre cells reduce perspective bias and avoid counting nearby
        # foliage twice when looking over a sloped receiver.
        bins=(np.floor(z[mask]+3)*10+np.floor(x[mask]+5)).astype(int)
        counts=np.bincount(bins,minlength=60)
        if not mask.any():
            if not suffix: raise ValueError((folder,pos,'no world hits'))
            result[pos]=dict(files=files,samples=0,cells=0)
            continue
        def avg(data):
            if data.ndim==3: return [avg(d) for d in data.transpose(2,0,1)]
            sums=np.bincount(bins,weights=data[mask],minlength=60)
            return round(float(np.mean(sums[counts>0]/counts[counts>0])),6)
        cover=read('coverage')
        coverage=avg(cover[:,:,0])
        albedo=avg(read('albedo'))
        linear=avg(read('linear')*4)
        result[pos]=dict(files=files,samples=int(mask.sum()),cells=int((counts>0).sum()),
             coverage=coverage,exposed=round(1-coverage,6),geometry=avg(cover[:,:,1]),valid=avg(cover[:,:,2]),
             albedo=albedo,lit=linear,display=avg(read('lit')))
        for key in ('albedo','lit'):
            result[pos][key+'Delta']=round(float(np.linalg.norm(np.subtract(result[pos][key],result['near'][key]))),6)
        print(folder.name,pos,mask.sum(),(counts>0).sum(),coverage,result[pos]['geometry'],albedo,linear,flush=True)
    (folder/('survey'+suffix+'.json')).write_text(json.dumps(result,indent=2))
    return result
if __name__=='__main__':
    for case in sys.argv[1:]:
        if case.startswith(('raking','vertical')):
            for density in DENSITIES: measure(reports/case,'x'+str(density))
        else: measure(reports/case)
