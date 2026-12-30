"""Check qualification provenance, correspondence, editor evidence and material continuity."""
from w152_stats import reports, images, rows, rgb, json, log, np, Path
from w152_survey import DENSITIES,RANGES

def require(ok,reason):
    if not ok: raise ValueError(reason)
def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
def receipt(name):
    f=reports/name
    r=read(f/'run.json')
    trace=log(f)
    require(r['exit']==0 and 'Frame limit reached' in trace and '[error]' not in trace and 'ok=false' not in trace,name)
    require('RTX 5070' in trace and 'syncInterval=0' in trace and 'frameLimiter=none' in trace,name)
    return r
def stack(folder): return read(folder/'Meadow.scene')['proceduralMaterials']['distributions']
def survey(route,preset='revised'):
    seed=stack(reports/'seed')
    checks={}
    for density in DENSITIES:
        key=f'{route}-{preset}-visual'
        run=receipt(key)
        folder=reports/key
        actions=read(folder/'actions.json')
        require([dict(s,inheritance=0.) for s in seed]==stack(folder),'changed layer recipe')
        poses=[r['eye'] for r in actions if r['op']=='teleport']
        require(len(poses)==24 and poses==poses[:4]*6,'different cameras')
        edits=[(r['name'],r['density']) for r in actions if r['op']=='distribution']
        require(edits==[(r['name'],r['weight']*level*.01) for level in (75,50,25,10,0) for r in seed],key)
        doc=read(folder/f'surveyx{density}.json')
        for pos in RANGES:
            r=doc[pos]
            require(r['cells']==60 and r['valid']>.99,(key,pos,'missing area'))
            if not density: require(r['coverage']<.001,(key,pos,'nonempty geology'))
            if pos in ('vista','far'): require(r['geometry']<.001,(key,pos,'geometry overlap'))
            if density: require(r['coverage']>previous[pos]['coverage'],(key,pos,'density reversal'))
        previous=doc
        checks[density]=dict(coverage=[doc[pos]['coverage'] for pos in RANGES],
            maxCoverageDelta=max(abs(doc[pos]['coverage']-doc['near']['coverage']) for pos in RANGES),
            maxLinearDelta=max(doc[pos]['albedoDelta'] for pos in RANGES))
    return checks
def mip(name):
    receipt(name)
    folder=reports/name
    series=read(folder/'coverage.json')
    levels={int(r['label'][5:]):r for r in series if r['label'].startswith('level')}
    require(set(levels)==set(range(13)),name)
    require(all(r['exact']>0 and r['exactCoverage']>0 and sum(r['rgb'])>0 for r in levels.values()),name)
    early=[r for r in series if r['label'].startswith('parent') and r['fallbackCoverage'] is not None]
    require(early and all(r['fallbackCoverage']>0 for r in early),'missing parent')
    return dict(minExact=min(r['exact'] for r in levels.values()),parentMin=min(r['fallbackCoverage'] for r in early),
        coverage=[levels[i]['coverage'] for i in range(13)],
        largestStep=max(abs(levels[i]['coverage']-levels[i-1]['coverage']) for i in range(1,13)))
def editor():
    receipt('layers-save')
    for name in ('layers-timed','layers-save'):
        data={int(r['frame']):r for r in rows(reports/name/'input.csv')}
        rev=lambda f:[int(data[f][k+'Rev']) for k in ('first','second','third')]
        ids=set()
        for f in (48,82,118,167):
            d=data[f]
            ids.add(d['target'])
            require(d['target']==d['density']==d['field'] and d['stroke']=='1' and d['paint']=='1',(name,f))
        require(len(ids)==3 and data[167]['all']=='1' and data[82]['all']=='0',name)
        for a,b in [(140,178),(178,188),(188,205)]:
            require(all(y>x for x,y in zip(rev(a),rev(b))),(name,a,b))
    saved=stack(reports/'layers-save')
    require(stack(reports/'reload-save')==saved and all(r.get('field') for r in saved), 'layers')
    receipt('reload-save')
    for name in ('handles-save','handles-timed'):
        receipt(name)
        require(log(reports/name).count('[ParameterReplay] PASS kind=')==9, name)
    receipt('reopen')
    initial,loaded=(read(reports/k/'Handles.scene') for k in ('handles-save','reopen'))
    require(all(initial[k]==loaded[k] for k in ('entities','geometry','voxelSnapshot','voxelWorld')),'playground')
    require('[SplineGizmo] PASS' in log(reports/'spline-visual'),'spline')
    out={}
    for name in ('paint-timed','layers-timed','layers-material'):
        receipt(name)
        charts=rows(reports/name/'grass.csv')
        x=[r for r in charts if 40<=int(r['frame'])<=210]
        edits=[r for r in x if int(r['densityPages'])]
        out[name]=dict(densityFrames=len(edits),maxComposed=max(int(r['composed']) for r in x),
            peakAdmission=max(int(r['admissionChunks']) for r in x),cubeEvictions=sum(int(r['cubeEvictions']) for r in x))
        if name=='paint-timed':
            t=[r for r in x if 148<=int(r['frame'])<=166]
            out[name]['tintComposed']=sum(int(r['composed']) for r in t)
            out[name]['tintAdmissions']=sum(int(r['admissionChunks']) for r in t)
    return out
def comparison():
    control='35070b67f103c551a0a4a2863dde0c0d561463de'
    result={}
    for height in (1080,1440):
        for mode in ('full','simple'):
            tail=f'{mode}-{height}'
            original='compare-base-'+tail
            require(receipt(original)['commit']==control,original)
            ref=reports/original
            cases=['compare-full-release-1080' if tail=='full-1080' else 'compare-'+tail,'compare-enhanced-'+tail]
            if (reports/('compare-auto-'+tail)/'engine.log').exists():cases.append('compare-auto-'+tail)
            for key in cases:
                run=receipt(key)
                f=reports/key
                require('--capture-dir' not in run['command'],key)
                originalScene=read(ref/'Meadow.scene')
                if key.startswith('compare-auto-'):
                    originalScene['virtualMaterial'].update(vegetationStyle=7,vegetationNormal=.3)
                    require('[Meadow] tile=1024' in log(f),key)
                require(read(ref/'actions.json')==read(f/'actions.json') and originalScene==read(f/'Meadow.scene'),key)
                def anchors(path):
                    return [(r['frame'],r['anchorCount'],r['anchorXor'],r['anchorSum']) for r in rows(path/'grass.csv') if 35<=int(r['frame'])<=110]
                a,b=anchors(ref),anchors(f)
                require(len(a)==len(b)==76,(key,'missing samples'))
                result[key]=dict(samples=len(a),anchorMatches=sum(i==j for i,j in zip(a,b)))
    return result
def ceiling():
    a,b=[rgb(reports/key/'frame-125.png') for key in ('floorproof-off-visual','floorproof-visual')]
    diff=abs(a-b)
    return dict(mean=float(diff.mean()),max=float(diff.max()),fractionOverFivePct=float((diff.max(axis=-1)>.05).mean()))
if __name__=='__main__':
    audit={'survey':survey('vertical'),'oblique':survey('raking'),'P14b':mip('mips-final-revised-visual'),
           'P7a':mip('mips-p7a-revised-visual'),
           'comparison':comparison(),'interaction':editor(),'ceiling':ceiling()}
    for route in ('vertical','raking'):
        if (reports/(route+'-auto-visual')/'surveyx0.json').is_file():
            audit[route+'Auto']=survey(route,'auto')
    for key in ('mips-auto-visual','mips-auto-p7a-visual'):
        if (reports/key/'coverage.json').is_file(): audit[key]=mip(key)
    (reports/'audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2))
