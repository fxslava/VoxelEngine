"""Join W17 capture pairs and trim startup from the A-F camera trace."""
import csv
import json
import os
import statistics
import argparse
from pathlib import Path
from w17_compare import timings


def matched(folder):
    data = json.loads((folder / 'summary.json').read_text())
    result = dict(commit=data['commit'], exe_sha256=data['exe_sha256'],
                  scope='A-F share a camera window after shader publication and initial refresh. '
                        'G covers edits separately. GPU time is the span of recorded graphics scopes. '
                        'Lighting includes material sampling. Physical texture bandwidth is not measured.',
                  cases={})
    rows = {}
    first = 1
    for case in 'ABCDEF':
        with (folder / case / 'materials.csv').open(newline='') as source:
            rows[case] = list(csv.DictReader(source))
        active = data['cases'][case]['first_active']
        settled = max([active] + [int(r['frame']) for r in rows[case] if int(r['refreshed'])])
        first = max(first, settled + 1, int(.65 * len(rows[case])) + 1)
    last = min(len(v) for v in rows.values())
    if last - first < 60:
        raise RuntimeError('Warm the cache or run a longer camera route')
    result.update(first_frame=first, last_frame=last)
    for case, series in rows.items():
        live = [r for r in series if first <= int(r['frame']) <= last]
        baked = [r for r in live if int(r['generated'])]
        pages = sum(int(r['generated']) for r in baked)
        us = sum(float(r['camera_bake_us']) + float(r['edit_bake_us']) for r in baked)
        if not pages or not us or any(int(r['graph_active']) != int(case != 'A') for r in live):
            raise RuntimeError('Insufficient matched page work for ' + case)
        samples = timings(folder / case)
        window = [samples[int(r['frame'])-1] for r in live]
        profile = {key: [r[key] for r in window if key in r] for key in ('gpu','cpu','material','lighting')}
        record = dict(data['cases'][case])
        record.update(samples=len(live), pages=pages, bake_us=us, us_per_page=us/pages,
                      million_texels_per_second=64*pages/us, dispatch_frames=len(baked),
                      detail_us=sum(float(r['shared_detail_us']) for r in live),
                      profile_samples={k:len(v) for k,v in profile.items()},
                      median_ms={k:statistics.median(v) for k,v in profile.items() if v})
        for key in ('invalidated','refreshed','max_visible_edit_latency_frames'):
            record.pop(key, None)
        result['cases'][case] = record
    result['cases']['G'] = data['cases']['G']
    return result


def captures(folder, destination):
    data = json.loads((folder / 'summary.json').read_text())
    files = {}
    for case, description in data['cases'].items():
        for name, image in description['captures'].items():
            file = folder / case / image
            if not file.is_file():
                raise FileNotFoundError(file)
            files[name] = Path(os.path.relpath(file, destination)).as_posix()
    return files


def field_comparison(folder, excavation, files, root):
    # Only the two matched heightfield and volume views enter the error
    # calculation. Measure edges in the explicit reference, not in the error.
    from PIL import Image
    import numpy as np

    data=json.loads((folder / 'summary.json').read_text())
    cases=data['cases']
    edits=json.loads((excavation / 'summary.json').read_text())
    cases.update(G=edits['cases']['G'],R=edits['cases']['R'])
    result=dict(edit_commit=edits['commit'],edit_exe_sha256=edits['exe_sha256'],commit=data['commit'], exe_sha256=data['exe_sha256'],
                adapter=cases['F']['adapter'], cases={})
    for key, tag in zip('XYFG','ABCD'):
        case=cases[key]
        if case.get('field_case')!=tag:
            raise ValueError('Unexpected field case')
        fields=case['fields']
        if tag=='D':
            change=case['paint']
            fields=[dict(row,**change) if row['id']==change['id'] else row for row in fields]
        totals={k:sum(row[k] for row in fields) for k in ('tiles','overrides','ram','backing')}
        totals['pitch_m']=fields[0]['pitch_m']
        totals.update(case.get('camera',{}))
        if tag=='D':
            with (excavation / key / 'materials.csv').open(newline='') as trace:
                # Restrict the edit measurement to the paint, undo and redo
                # window. Exclude save I/O, capture frames and camera work.
                start=int(cases['F']['last_active'])+102
                rows=[row for row in csv.DictReader(trace)
                      if start<=int(row['frame'])<=start+45 and int(row['edit_jobs'])]
            totals['edit_jobs']=sum(int(row['edit_jobs']) for row in rows)
            totals['edit_bake_us']=sum(float(row['edit_bake_us']) for row in rows)
            if totals['edit_jobs']:
                totals['us_per_edit_job']=totals['edit_bake_us']/totals['edit_jobs']
            totals.update(invalidated_pages=change.get('invalidated_pages'),mask_bytes=change['mask_bytes'],paint_us=change['us'],
                          max_visible_latency_frames=change['max_visible_latency_frames'])
        result['cases'][tag]=totals
    if len({cases[c]['dxil'][-1]['key'] for c in 'XYFG'})!=1:
        raise ValueError('Different programs in storage comparison')
    def pixels(label):
        with Image.open(root / files[label]) as image:
            return np.asarray(image.convert('RGB'),dtype=np.int16)
    reference=pixels('Y')
    # The threshold defines a high-contrast subset of the image. It includes
    # material and geometry edges, not a segmentation of the mask support.
    edges=np.zeros(reference.shape[:2],dtype=bool)
    for axis in (0,1):
        edges |= np.max(np.abs(np.diff(reference,axis=axis,prepend=reference.take([0],axis=axis))),axis=2)>=16
    if not edges.any():
        raise ValueError('No high-contrast pixels')
    result['image_scope']='Absolute RGB8 channel difference from fine 3D B. Edge pixels have a neighbor above or left differing by at least 16 in any channel.'
    result['edge_pixels']=int(edges.sum())
    for tag,key in [('A','X'),('C','F')]:
        err=np.abs(pixels(key)-reference)
        result['cases'][tag].update(mean_error=float(err.mean()),edge_mean_error=float(err[edges].mean()),
                                    edge_p99=float(np.percentile(err[edges],99)))
    result['reopened']=cases['R']['fields']
    path=folder / 'field-comparison.json'
    path.write_text(json.dumps(result,indent=2))
    print(path)
    print(json.dumps(result['cases'],indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pairs', type=Path)
    parser.add_argument('excavation', type=Path)
    parser.add_argument('--performance', type=Path)
    parser.add_argument('--fields',action='store_true',help='Reduce --fields results using Pillow and NumPy')
    args = parser.parse_args()
    target = args.pairs.parent
    files = captures(args.pairs,target)
    files.update(captures(args.excavation,target))
    if not set(('C','D','L','F','coating','cut')).issubset(files):
        raise RuntimeError('Expected CDLF and G captures')
    html = Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    output = target / 'Mountain.html'
    output.write_text(html.replace('__CAPTURES__',json.dumps(files).replace('<',r'\u003c')),encoding='utf8')
    print(output)
    if args.fields:
        field_comparison(args.pairs,args.excavation,files,target)
    if args.performance:
        results = matched(args.performance)
        path = args.performance / 'matched.json'
        path.write_text(json.dumps(results,indent=2))
        print(path)
        for name, row in results['cases'].items():
            print(name,row['pages'],round(row['us_per_page'],3),row['median_ms'])
