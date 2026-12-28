"""Condense the matched Wave 8.4 Development suite for a versionable report."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from vg84_geometry import rows


def report(root):
    runs = {(r['side'],r['route']):r for r in rows(root/'routes.csv')}
    passes = {(r['key'],r['lane'],r['operation']):r for r in rows(root/'passes.csv')}
    out=[]
    emit=out.append

    def table(headers):
        columns=headers.split('|')
        emit('\n| '+' | '.join(columns)+' |')
        emit('|'+len(columns)*'---|')

    def line(*cells):
        emit('| '+' | '.join(map(str,cells))+' |')

    def number(x):
        return f'{float(x):.2f}' if x not in (None,'') else '—'

    def pair(a,b,k):
        return number(a.get(k))+' → '+number(b.get(k))

    emit('# Wave 8.4 matched measurements')
    emit('\nIntel UHD 630, native DX12, 1280×720. Each arrow runs from the control to the combined candidate. Times are milliseconds. Each workload is a separate editor process. The CPU, compute and direct lanes overlap. FPS uses the mean graphics completion interval. CPU and direct columns show medians. P95 and maximum refer to completion intervals. Routes exclude 32 warmup frames and unretired tails.')
    cases=['Still','Flight','Turn','Return','Entrance','CaveFlight','Height','Build']
    measurements=[]
    for prefix,title in [('', 'Integrated'),('Cine','Cinematic')]:
        emit('\n## '+title)
        table('Route|Control|CPU|Direct|P50|P95|Maximum|FPS')
        for case in cases:
            base=prefix+('Fixed' if case=='Height' else 'Isolated')
            if not prefix and case=='Still':
                base='RepeatBase'
            test=prefix+'Final'
            a,b=runs[base,case],runs[test,case]
            assert a['executable']==b['executable'] and a['fixed']==b['fixed']
            measurements.append((a,b))
            line(case,base,*[pair(a,b,k) for k in ('cpu_ms_p50','graphics_ms_p50','completion_interval_ms_p50','completion_interval_ms_p95','completion_interval_ms_max','fps')])
    emit('\n## Repeatability')
    table('Route|Control|Candidate|Active P50|Route P50|FPS')
    for test,base,case in [('Repeat','RepeatBase','Height'),('Repeat','RepeatBase','Still'),
                           ('FlyRepeat','FlyBase','Flight'),
                           ('Tearing','Present','Height'),('Tearing','Present','Still')]:
        if (test,case) not in runs:
            continue
        a,b=runs[base,case],runs[test,case]
        line(case,base,test,*[pair(a,b,k) for k in ('active_completion_interval_ms_p50','completion_interval_ms_p50','fps')])
    selected = [r for pair_run in measurements for r in pair_run]
    emit('\nThe main matrix recorded '+str(sum(int(r['concurrent_samples']) for r in selected))+
         ' of '+str(sum(int(r['sample_count']) for r in selected))+
         ' samples with two or more processes each using at least 10% of a 3D engine. The two-second samples are a contention indicator. They cannot rule out brief interruptions. Repeat reverses the order of the candidate and the control. Present and Tearing are separate pacing diagnostics on a later build, both with candidate shaders.')
    for side in ['NoTraceBase','NoTrace']:
        path=root/side/'Height/times.json'
        if path.exists():
            t=json.loads(path.read_text())
            emit('\n'+side+' Heightfield profiler tail with timeline and page tracing disabled had CPU P50 '+number(t['CPU total']['median'])+' and direct P50 '+number(t['GPU frame']['median'])+'.')
    emit('\n## Independent switches')
    emit('\nEach run changes only the named option. Timings are mean exclusive GPU duration across all measured frames. Reuse can remove an entire pass. Completion intervals include every queue and observed scheduling delay.')
    table('Option|View|Pass|Mean GPU|Median frame|P95 frame')
    for test,case,op in [
        ('FixedCamera','Height','GBuffer terrain'),('FixedSun','Height','Shadow 0'),
        ('FixedSun','Height','Shadow 1'),('FixedGI','Height','GI Capture'),
        ('FixedLookup','Height','Deferred composition'),('FixedOrder','Height','GBuffer terrain'),
        ('FixedReuse','Still','Shadow 0'),('FixedReuse','Still','GI Capture'),
        ('FixedTags','Entrance','Material feedback'),('FixedFilter','Entrance','Deferred composition')]:
        if (test,case) not in runs:
            continue
        base={'Height':'Fixed','Still':'RepeatBase','Entrance':'Isolated'}[case]
        a,b=runs[base,case],runs[test,case]
        x,y=[passes.get((side+'-'+case,'Graphics',op),{}) for side in (base,test)]
        line(test,case,op,pair(x,y,'mean_ms'),pair(a,b,'completion_interval_ms_p50'),pair(a,b,'completion_interval_ms_p95'))
    emit('\n## GPU work')
    emit('\nMean exclusive duration per measured frame, including zero on skipped passes. The critical column is the mean contribution of measured work to one maximizing path. It excludes residual scheduling gaps. A dash indicates no recorded operation.')
    for a,b in measurements:
        if b['route'] not in ('Height','Entrance'):
            continue
        emit('\n### '+b['profile']+' · '+b['route'])
        table('Operation|Mean|Critical')
        for op in ('Cull camera','GBuffer terrain','Cull shadow','Shadow 0','Shadow 1','Shadow 2','Shadow 3',
                   'Cull GI','GI Clear','GI Capture','Probe Trace','Probe Publish','Material feedback',
                   'CineHorizon','CineAO','Deferred composition','TAA_Pass','CineBloom','Tonemap_Pass','ImGui'):
            x,y=[passes.get((r['side']+'-'+r['route'],'Graphics',op),{}) for r in (a,b)]
            if x or y:
                line(op,pair(x,y,'mean_ms'),pair(x,y,'critical_ms'))
        emit('\nMean critical residual '+pair(a,b,'critical_residual_ms_mean')+
             '. Median graphics ring wait '+pair(a,b,'Graphics ring wait ms_p50')+
             '. Median compute overlap with prior graphics '+pair(a,b,'compute_prev_graphics_overlap_ms_p50')+'.')
    emit('\n## Input response')
    emit('\nDiagnostic runs use full event and raster instrumentation without screenshots. The center measurement is the first displacement above the measured pre-input noise floor sustained across two frames, compared to the same camera and temporal phase without edits. Pixel times for individual inputs use inferred ownership or a later coalesced revision. Tone mapping and CPU Present return do not measure display scanout.')
    table('Route|Run|Previews|Exact / coalesced|First surface frames|First terrain end|First tonemap end|Pixel proxy P50 / P95')
    for case in ('Height','Build'):
        for side in ('Response','Latency'):
            path=root/'detail'/side/'latency.json'
            if not path.exists():
                continue
            r=json.loads(path.read_text())['cases'][case]
            x=r.get('center',{})
            p=r['metrics'].get('input_to_pixel_ms',{})
            line(case,side,r['inputs'],str(r['matches'].get('exact',0))+' / '+str(r['matches'].get('coalesced',0)),
                 x.get('frames',x.get('status')),number(x.get('input_to_terrain_ms')),number(x.get('input_to_tonemap_ms')),
                 number(p.get('p50'))+' / '+number(p.get('p95')))
    emit('\n## Geometry')
    emit('\nMedians for executed passes in the separate matched capture runs. A reused shadow or surface has no raster row. The count column gives raster frames. IA mismatches compare measured hardware totals to reconstructed nonempty commands. The clipper can split inputs. Samples include overdraw.')
    geo=list(rows(root/'submissions.csv'))
    table('Scene view|Side|Pass|Count|Resident|Selected|Submitted|Triangles|Clip output|Samples/pixel|Pitch m|IA mismatches')
    for r in geo:
        if r['side'] in ('RefImages','FinalImages') and r['route'] in ('Still','Entrance'):
            line(r['route'],r['side'],r['operation'],r['frames'],*[int(float(r[k])) for k in ('resident','selected_pre_cut','submitted_pages','triangles','clip_out')],
                 number(r['passed_samples_per_pixel']),number(r['metres_per_texel']),r['mismatches'])
    emit('\n## Visual and temporal comparisons')
    emit('\nPeak MAE is the largest frame mean absolute difference per 8-bit RGB channel. Temporal error compares signed changes between successive sampled images. D32, coverage and shadow columns count frames with any difference. Page-set differences compare nonempty keys, revisions, body and draw counts. They are evidence of asynchronous publication and do not compare vertex contents.')
    groups=defaultdict(list)
    for r in rows(root/'gallery.csv'):
        if r['right'] in ('FinalImages','CineReview'):
            groups[r['right'],r['case']].append(r)
    table('Side|View|Frames|Peak MAE|Peak temporal|D32|Coverage|Shadow|Page set')
    for (side,case),g in groups.items():
        line(side,case,len(g),round(max(float(r['mean']) for r in g),4),
             round(max(float(r.get('temporal') or 0) for r in g),4),
             sum(int(r['depthDifferent'])>0 for r in g),sum(int(r['lost'])+int(r['gained'])>0 for r in g),
             sum(any(v=='0' for k,v in r.items() if k.endswith('Equal')) for r in g),
             sum(int(r.get('onlyA') or 0)+int(r.get('onlyB') or 0)>0 for r in g))
    (root/'Results.md').write_text('\n'.join(out)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports',type=Path)
    report(parser.parse_args().reports)
