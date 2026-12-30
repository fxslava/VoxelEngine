"""Compact human-readable companion tables. Run after w152_stats.py."""
import json
from w152_stats import reports, rows

def render():
    stats=json.loads((reports/'statistics.json').read_text())
    lines=['# Wave 15.2 native replay tables','',
      'Triples give P50 / P95 / P99 in milliseconds. DXGI is the process-local high sample in MiB. Each trace has an uncapped, no-capture window. GPU frames cover the top-level graphics timestamp span. Child passes overlap their parent.','',
      '| Run | CPU | GPU | Grass | Placement | Composition | Probe trace | DXGI |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    def triple(r,k):
        return ' / '.join(f'{n:.3f}' for n in r[k][:3]) if r.get(k) else '—'
    def insert(title,header):
        lines.extend(['','## '+title,'','| '+' | '.join(header)+' |','|---|'+'---:|'*(len(header)-1)])
    for k,r in stats.items():
        fields=[triple(r,x) for x in ['cpu','gpu','vegetation','placement','composition','probe']]
        lines.append('| '+' | '.join([k,*fields,str(r.get('localMiB') or '—')])+' |')
    insert('Generation and recovery',['Run','Bake µs','Generated','Published','Pages/s','Backlog first / peak / last',
           'Invalidated','Refreshed','Uncovered pixel frames','Cube evictions','Density compositions'])
    for k,r in stats.items():
        if 'materialUs' not in r: continue
        fields=[triple(r,'materialUs'),r['pages'],r['published'],r['pagesPerSecond'],' / '.join(map(str,r['backlog'])),
                r['invalidated'],r['refreshed'],r['uncovered'],r.get('cubeEvictions','—'),r.get('composed','—')]
        lines.append('| '+' | '.join(map(str,[k,*fields]))+' |')
    insert('Interaction',['Run','Samples','Input to render return ms','Density pages','Color pages','Admissions'])
    for k,r in stats.items():
        if 'inputMs' not in r: continue
        lines.append('| '+' | '.join(map(str,[k,r['strokeSamples'],triple(r,'inputMs'),
            r.get('densityPages','—'),r.get('colorPages','—'),r.get('admissionChunks','—')]))+' |')
    for route in ('vertical','raking'):
        insert('Overhead meadow' if route=='vertical' else 'Oblique meadow',
          ['Density','View','Pixels','Coverage','Uncovered','Geometry','Linear albedo','Δ RGB','Linear lit','Δ lit'])
        for density in (0,10,25,50,75,100):
            suffix='-auto-visual' if (reports/(route+'-auto-visual')/'surveyx0.json').is_file() else '-revised-visual'
            data=json.loads((reports/(route+suffix)/f'surveyx{density}.json').read_text())
            for pos,r in data.items():
                def vec(k):return ', '.join(f'{v:.4f}' for v in r[k])
                fields=[str(density)+'%',pos,str(r['samples']),*[f'{r[k]:.2%}' for k in ('coverage','exposed','geometry')],
                    vec('albedo'),str(r['albedoDelta']),vec('lit'),str(r['litDelta'])]
                lines.append('| '+' | '.join(fields)+' |')
    lines.extend(['','The JSON includes source file names, per-scope sample counts and maximum frame times. Captures and scene saves are separate from these timing windows.'])
    (reports/'tables.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':render()
