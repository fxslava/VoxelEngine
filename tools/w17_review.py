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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pairs', type=Path)
    parser.add_argument('excavation', type=Path)
    parser.add_argument('--performance', type=Path)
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
    if args.performance:
        results = matched(args.performance)
        path = args.performance / 'matched.json'
        path.write_text(json.dumps(results,indent=2))
        print(path)
        for name, row in results['cases'].items():
            print(name,row['pages'],round(row['us_per_page'],3),row['median_ms'])

