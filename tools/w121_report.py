"""Generate an offline comparison and measured engineering record from verified replays."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
from PIL import Image, ImageChops, ImageStat

HERE=Path(__file__).parent


def name(m):
    if m['baseline']:
        return 'W12 / 2048'
    if m['path'].startswith('controls/'):
        return '2048 off'
    return str(m['budget'] or 'Open')+(' → '+m['moving'] if m['moving'] else '')


def order(m):
    return (0 if m['baseline'] else 2 if m['moving'] else 3 if m['path'].startswith('controls/') else 1,
            m['budget'] or 999999)


def fmt(point):
    if point is None:
        return '—'
    return f"{point['frame']} / {point['ms']/1000:.2f}"


def table(head,body):
    return '\n'.join(['| '+' | '.join(map(str,row))+' |' for row in [head,['---']*len(head),*body]])+'\n'


def difference(a,b):
    with Image.open(a) as one, Image.open(b) as two:
        delta=ImageChops.difference(one.convert('RGB'),two.convert('RGB'))
        return sum(ImageStat.Stat(delta).mean)/3


def main(root):
    load=lambda file:json.loads((root/file).read_text(encoding='utf-8-sig'))
    data=sorted(load('metrics.json'),key=order)
    samples=load('samples.json')
    sites=load('fields/sites.json')
    edits=load('edit-check.json')
    static=load('stationary.json')
    assert len(data)==32 and sum(m['baseline'] for m in data)==4
    assert len({m['exe'] for m in data if not m['baseline']})==1
    assert len({m['exe'] for m in data if m['baseline']})==1
    assert len(samples)==7
    edit_exe=load('brush/run.json')['exe']
    assert all(load(f'{p}/run.json')['exe']==edit_exe for p in ['reopen','evict'])
    for site,sample in samples.items():
        folder=root/'views'/site
        assert load(f'views/{site}/run.json')['ok']
        with (folder/'materials.csv').open() as stream:
            rows={int(r['frame']):r for r in csv.DictReader(stream)}
        for action in load(f'views/{site}/actions.json'):
            if action['op']=='capture':
                row=rows[action['atFrame']+1]
                assert int(row['visible_pixels'])>0 and row['visible_pixels']==row['exact_pixels'],(site,action)
        if site in sites['sites']:
            expected=sites['sites'][site]['weights']
            assert max(abs(a-b) for a,b in zip(sample['centreWeights'],expected))<.005
    bundle=dict(sites=sites,samples=samples,metrics=data,edits=edits)
    html=(HERE/'w121_gallery.html').read_text(encoding='utf-8')
    (root/'index.html').write_text(html.replace('/*BUNDLE*/',json.dumps(bundle,separators=(',',':'))),encoding='utf-8')
    groups=[[m for m in data if (m['pool'],m['target'])==key]
            for key in [(256,.5),(512,1),(256,1),(512,.5)]]
    assert all(len([m for m in g if m['path'].startswith('sweep/')])==6 for g in groups)
    intro=[]
    for group,budget in zip(groups,[2048,4096]):
        base=group[0]
        pick=next(m for m in group if m['budget']==budget and m['path'].startswith('sweep/'))
        a,b=[m['thresholds']['100']['sustained'] for m in [base,pick]]
        intro.append([f"{base['pool']} MiB · {base['target']:g}",fmt(a),budget,fmt(b),
                     f"{100*(1-b['ms']/a['ms']):.1f}%",f"{pick['motion']['gpu']['p95']:.1f}"])
    mixed=difference(root/'before/mixed/frame-115.png',root/'views/mixed/frame-115.png')
    overall=difference(root/'before/mountain/frame-115.png',root/'views/mountain/frame-115.png')
    revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    out=['# ISOLITH · Wave 12.1 engineering evaluation',
         '[Interactive gallery](index.html) · [Pipeline audit](../integration/docs/w121-geology.md) · '
         '[Scheduling and limits](../integration/docs/w121-material-throughput.md) · [Raw summaries](metrics.json)',
         f'Local branch feature/geology-integration at `{revision}`. '
         'Wave 12 baseline `0d4824d38970ece870ee4d60f91373b2fa0790dc`. '
         'One Intel UHD Graphics 630, integrated profile, native DX12 Release, CUDA disabled. '
         'The two source branches had identical tips. The S01 integration and three workers are held for review.',
         '## Recommendation',
         'Use [OpenMountain](../OpenMountain.cmd) for interactive review. '
         'Use [InspectMountain](../InspectMountain.cmd) for full density with 512 MiB. '
         'The comparisons here use the uniform budgets in the sweep. The table below reports sustained 100% as frame / seconds. '
         'Separate moving caps appear in the detailed tables.',
         table(['Pool · target','Wave 12','Budget','Wave 12.1','Time saved','Motion P95 ms'],intro),
         'The launchers trade some exact coverage in motion for shorter GPU frames. '
         'These 24-frame comparisons hold the stationary grant constant. No camera prediction or density change is involved.',
         table(['Pool · target','Still → moving','Stable frame / s','Motion P95 ms','Motion exact','Parent','Uncovered pixels'],
               [[f"{m['pool']} · {m['target']:g}",name(m),fmt(m['thresholds']['100']['sustained']),
                 f"{m['motion']['gpu']['p95']:.2f}",f"{m['motion']['exact']:.2f}%",f"{m['motion']['parent']:.2f}%",
                 m['motion']['uncoveredPixels']] for group in groups[:2] for m in group
                if m['budget']==next(row['budget'] for row in group if row['moving'])
                and (m['moving'] or m['path'].startswith('sweep/'))]),
         'Larger batches may fill a transient view before the next geometry update. '
         'They also spend time on owners that the next surface will never use. '
         'A lower frame count alone does not establish a faster or more responsive result. '
         'The diagnostic open budget is unsuitable for interactive use.',
         '### Where time went',
         'The table gives mean milliseconds per cold frame for the high-density 512 MiB controls. '
         'The CPU column covers selection and reservation. The GPU columns come from scoped graphics timestamps. '
         'Idle passes count as zero. The scopes overlap other work, so their sum does not predict elapsed wall time. '
         'Warm planning still scans and pins direct requests even after generation stops.',
         table(['Budget','CPU plan','Warm plan','Gather','Generate','Index','Normals + AO','Inspect','Whole residency'],
               [[name(m),*[f"{m[k]['mean']['cpu_plan_us']/1000:.2f}" for k in ('cold','tail')],
                 *[f"{v:.2f}" for v in m['cold']['gpuPassMs'].values()]] for m in groups[1] if not m['baseline']]),
         '## Field registration and appearance',
         'The RGB16 reclassification matched the archive at all 262,144 surface columns. '
         'The old bake already received the four weights. Its height comparison lifted bedrock over mixed sediment. '
         'The new universal path continuously blends the erosion and relief controls before the same discrete mineral draw. '
         'See the pipeline audit for the signed keys, normalization, missing-field behavior and unchanged pure endpoints.',
         f'Matched 8-bit RGB mean absolute change was {mixed:.2f} codes at the mixed site and {overall:.2f} over the full overview including background. '
         'Changes are most visible close up. At altitude the neutral mineral colors and coarse 3.90625 m filter still reduce visual separation.',
         '[Source and fields](fields/registration.png) · [GPU weights](views/mountain/frame-119.png) · '
         '[GPU dominant ID](views/mountain/frame-123.png) · [Shaded overview](views/mountain/frame-115.png) · '
         '[Wave 12 mixed site](before/mixed/frame-115.png) · [Integrated mixed site](views/mixed/frame-115.png)',
         'Weights are percent in bedrock, granite, talus, sand and gravel order. '
         'Controls are computed from the measured filtered centre. Frequency is the fissure acceptance probability. '
         'The last column counts nearest-tap palette IDs by pixel area in the 201² centre window. '
         'The [complete JSON](samples.json) includes all IDs, controls and larger regions.']
    rows=[]
    for key in sites['order']+['mixed']:
        s=samples[key]
        xyz=sites['sites'][key]['xyz'] if key!='mixed' else [119.140625,22.99687767,-521.484375]
        par=s['controlsAtCentreWeights']
        h=s['centreWindow']
        top=sorted(h['paletteCounts'].items(),key=lambda kv:-kv[1])[:3]
        links=f"[{key}](views/{key}/frame-{115 if key=='mixed' else 99}.png)"
        if key!='mixed':
            links+=f" · [42 m](views/{key}/frame-224.png)"
        rows.append([links,', '.join(f'{v:.2f}' for v in xyz),
                     ' / '.join(f'{100*v:.1f}' for v in s['centreWeights']),
                     f"{par['fractureDepth']:.3f} / {par['fractureChance']:.3f}",
                     f"{par['loose']:.3f} / {par['roundness']:.3f}",
                     ', '.join(f'#{k} {100*v/h["pixels"]:.1f}%' for k,v in top)])
    out+=[table(['Site','XYZ m','Weights %','Depth / frequency','Loose / round','Top IDs'],rows),
          'The five close views are 3.2 m from their targets. Individual grayscale views were acquired four frames apart. '
          'Jitter and byte rounding can shift the filtered measurement. Only pixels with a valid ID and consistent unit sum enter the histogram. '
          'A single large cell can occupy the whole centre window. These are area shares, not independent mineral probabilities.',
          '## Painting and persistence',
          'A 9 m granite brush at (−44.921875, −5.078125, 685.546875) changed the volume. Scalar probes checked the exact centre before and after the edit, undo and redo, reopen and excavation. '
          'The fieldSave replay operation wrote the live library with the native VVF1 scene serializer. '
          'A separate editor reloaded the painted volume on the original Mountain. '
          'The earlier [whole-scene attempt](paint/engine.log) ran out of disk space writing the separate terrain layer. '
          'Whole-scene persistence remains unverified. The comparisons use matching jitter phases. '
          'The outer strips cover the leftmost and rightmost 160 pixels. The centre square spans 160 pixels. '
          '[Edit evidence](edit-check.json) · [Saved volume](brush/painted/fields.vvf) · [Reopen log](reopen/engine.log)',
          'Use undo versus redo for the settled comparison. Both outer strips match exactly in the lit image and the granite mask. '
          'The small outer difference from the earlier original is also present on undo. '
          'Comparing the same frame in separate processes (original versus reload) removes that difference. '
          'Switching from 1× to 8× changes the relief while the granite image matches pixel for pixel. '
          'After restoring 8× the settled reopened image matches redo exactly. All edit and excursion captures have full exact residency.',
          table(['Comparison','Whole RGB MAE','Centre','Outer','Changed pixels'],
                [[k,*[f"{v[t]:.4f}" for t in ('mae','centreMAE','outerMAE')],v['changed']] for k,v in edits['comparison'].items()]),
          f"The paint replay withdrew {edits['cases']['paint']['invalidations']:,} owners and refreshed {edits['cases']['paint']['refreshed']:,} over all edits. "
          f"The separate 128 MiB excursion evicted {edits['cases']['evict']['evictions']:,} pages and generated {edits['cases']['evict']['returnJobs']:,} jobs on return.",
          '## Cold fill, motion and pressure',
          'Each run starts a new process with a clean material cache and pinned 1280 × 720 camera at (0, 69.94, −30) m, pitch 0.30 radians. '
          'The route advances 0.14 m along X each frame for 12 frames then reverses over 12. '
          'The fixed dwell varies with the grant so slower cases have time to converge. The starting jitter phase of motion can differ. '
          'Adaptive 0.5 and 1.0 targets use −3 and −5 through +7 respectively. '
          'All cases keep the same Rock 07 and granite presets, 8×, 20 octaves, 4³ chunks, 64 MiB indirection, axial AO, slope normals and zero LOD bias.',
          'Frame numbers are one-based. Time runs from entry to the first profiled frame to completion of that frame of interest on the graphics queue. '
          'It includes first-frame setup and streaming, excludes process startup and scene import, and is reconstructed from preceding CPU frame durations and the final calibrated GPU end offset. '
          'At full density with budgets 512 and 1,024 the absolute timestamp stream supplies the interval directly. '
          'Those four long cases also enable pipeline statistics to avoid losing the early profiler rows, which adds overhead. '
          'Ring retirement timing is also in the integrated CSV. '
          'Each configuration is one deterministic run, without confidence intervals. Small time differences should be treated cautiously.',
          'Coarse means zero uncovered terrain pixels at any valid LOD. Exact requires every trilinear tap at all requested levels. '
          'The first four exact thresholds are first hits. Stable means exact until the end of the fixed window. '
          'The [machine-readable results](metrics.json) include sustained results for every threshold and the 24-frame return phase. '
          'Open means no user cap. Off disables retention. Arrows specify stationary and movement grants.',
          '### Isolating the working set',
          'After geometry settled, changing tiling and restoring 8× forced a new material generation. The following windows start on the restored 8× frame. '
          'A 512 MiB pool allows the union of observed taps to accumulate without eviction. The 256 MiB pool holds 209,664 slots, and 512 MiB holds 419,328. '
          '[Static controls](stationary.json)',
          table(['Target','Peak frame keys','Active after 92 frames','Roots at peak'],
                [[k,v['maxFrame'],v['pages'],v['roots']] for k,v in static.items()]),
          'The simultaneous demand count understates the space needed across a complete jitter cycle. '
          'The 256 MiB full-density rows show the effect of replacing previously observed owners. '
          'The half-density and 512 MiB full-density cases have enough capacity to avoid this stationary turnover.',
          '### Reading the tables',
          'Each threshold reports frame / seconds. Cold ends at stable coverage or the fixed-window limit. Warm is the last 16 fixed frames, including any unresolved churn. '
          'GPU values give median / P95 / maximum in milliseconds. The flow table uses cold mean counts per frame, peak queue depth, direct-request latency in frames and same-frame useful grants per second. '
          'The legacy binary lacks the new publication and latency counters. A dash indicates missing instrumentation or an unreached threshold. '
          'Full per-frame traces are linked by budget. GPU cost includes coverage inspection. CPU tracing also intersects same-frame keys with generated jobs. '
          'A useful job matches a current direct request. This measure excludes indirect use as a parent and cannot prove the first individual shader load.']
    for group in groups:
        out.append(f"## {group[0]['pool']} MiB · {group[0]['target']:g} texels per pixel")
        out.append(table(['Budget','Dwell','Coarse','90%','95%','99%','100%','Stable'],
                   [[f"[{name(m)}]({m['path']}/materials.csv)",m['dwell'],
                     *[fmt(m['thresholds'][k]['first']) for k in ('coarse','90','95','99','100')],
                     fmt(m['thresholds']['100']['sustained'])] for m in group]))
        flows=[]
        costs=[]
        for m in group:
            cold=m['cold']
            avg=cold['mean']
            flows.append([name(m),*[f'{avg[k]:.1f}' if k in avg else '—' for k in ('requested','admitted','generated','published')],
                          cold['peak']['pending'],f"{cold['latency']:.2f} / {cold['maxLatency']}" if cold.get('latency') else '—',
                          round(cold['usefulPerSecond']) if 'usefulPerSecond' in cold else '—',m['overflow']])
            trip=lambda k:' / '.join(f"{m[k]['gpu'][x]:.1f}" for x in ('median','p95','maximum'))
            ratio=lambda k:f"{m[k]['parent']:.2f}% / {m[k]['uncoveredPixels']:,}"
            costs.append([name(m),trip('cold'),trip('tail'),trip('motion'),ratio('cold'),ratio('motion'),m['tail']['generated']])
        out.append(table(['Budget','Requests','Admitted','Jobs','Published','Peak pending','Mean / max lag','Useful/s','Overflow'],flows))
        out.append(table(['Budget','Cold GPU','Warm GPU','Motion GPU','Cold parent / holes','Motion parent / holes','Warm jobs'],costs))
    out+=['## Limits and evidence',
          'Holes are counts of uncovered pixel samples accumulated during the window. Parent is the fraction of visible samples that needed fallback. '
          'The original close-up first covers all visible pixels at frame 5. Geometry transitions at 16 and 38 change the required set. '
          'At frame 64 retired requests can be complete while 90 current pixels still use a parent. The 16-phase camera jitter exposes the remaining taps. '
          'Retaining missed observations addresses that last stage. No future camera positions are requested. '
          'Spare grants can still populate owners left over from an earlier geometry state. '
          'At half density with 256 MiB the 4,096 case spent 18,422 grants on retained keys during cold fill. '
          'At full density the unrestricted run issued 157,099 jobs on its busiest frame and took about 1.36 seconds on the GPU for one frame. '
          'The higher-density run remains sensitive to CPU scheduling cost and to working-set size. '
          'The biggest diagnostic grants may cause long frames. The test does not qualify other GPUs or all routes.',
          f"Overflow sum across runs was {sum(m['overflow'] for m in data)}. Integrated sweep executable SHA-256 `{next(m['exe'] for m in data if not m['baseline'])}`. "
          f"The [relinked editor](rebuild.log) adds only the fieldSave script operation. Edit runs and review build SHA-256 `{edit_exe}`. "
          f"Control SHA-256 `{groups[0][0]['exe']}`. Seed SHA-256 `{sites['archive']}`.",
          '[Build log](build121.log) · [Inputs](../integration/out/dev/src/editor/inputs.json) · '
          '[CPU regression](../workers/throughput/out/qa/residency.log) · [Device log](views/mountain/engine.log)']
    (root/'engineering.md').write_text('\n\n'.join(out)+'\n',encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    main(p.parse_args().out.resolve())
