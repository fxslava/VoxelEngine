"""Read the four interactive presentation traces. Run py -3.12 -B tools/w142_present.py ../reports."""
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import itertools
import json
import math
from pathlib import Path
import struct
import sys

MAX_FENCE = 2**64 - 1
LARGE_GAP = 250  # ms, for triage only
EPOCH = datetime(1601, 1, 1, tzinfo=timezone.utc)


def rows(path):
    if not path.is_file():
        return []
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, items):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def pct(values, p=50):
    a = sorted(v for v in values if v is not None)
    if a:
        i = (len(a)-1)*p/100
        return round(a[int(i)] + (i-int(i))*(a[math.ceil(i)]-a[int(i)]), 3)


def series(data, key, cuts=(50, 95, 100)):
    values = [r[key] for r in data if r.get(key) is not None]
    return '/'.join(f'{pct(values, p):.1f}' for p in cuts) if values else '–'


def histogram(items):
    return ', '.join(f'{k} ×{v}' for k, v in Counter(items).most_common()) or '–'


def table(lines, title, columns, data):
    lines.extend(['', '## '+title, '', '| '+' | '.join(columns)+' |', '|'+('---|'*len(columns))])
    for row in data:
        lines.append('| '+' | '.join(str(v).replace('|', '/') for v in row)+' |')


def events(folder):
    path = folder/'graphics-events.json'
    if not path.exists():
        return 'not collected'
    data = json.loads(path.read_text(encoding='utf-8-sig')) or []
    if isinstance(data, dict):
        data = [data]
    return (histogram(f"{e['ProviderName']} {e['Id']}" for e in data) if data else '0') + (
        ' (query stderr)' if (folder/'event-query.txt').is_file() else '')


def dims(row, prefix):
    return f"{row[prefix+'_w']}x{row[prefix+'_h']}"


def receipt(folder):
    return json.loads((folder/'run.json').read_text(encoding='utf-8-sig'))


def materials(folder):
    mat = rows(folder/'materials.csv')
    for r in mat:
        r['scene'] = r['width']+'x'+r['height']
    return mat


def baseline(root, lines):
    folder = root/'141/windowManual'
    mat, state = materials(folder), rows(folder/'manual-window.csv')
    if not mat or not state:
        lines.append('\nManual baseline unavailable.')
        return {}
    client = Counter(r['client_width']+'x'+r['client_height'] for r in state if int(r['maximized']))
    scene = Counter(r['scene'] for r in mat).most_common(1)[0][0]
    gaps = [dict(frame=int(r['frame']), scene=r['scene'],
                 gap=(int(r['elapsed_us'])-int(prev['elapsed_us']))/1000)
            for prev, r in itertools.pairwise(mat) if r['scene'] == prev['scene']]
    peak = max(gaps, key=lambda x: x['gap'])
    lines.extend(['', '## Manual evidence in 141/windowManual', '',
                  f"Two blackouts were reported without timestamps. The window sampler saw {histogram(client)} "
                  f"maximized. The material trace spans {len(mat)} frames. Its most common scene was {scene}. "
                  f"Same-size material readback gaps there were {series([g for g in gaps if g['scene']==scene], 'gap')} ms "
                  f"(median/p95/max). The largest same-size gap overall was {peak['gap']:.1f} ms at material frame "
                  f"{peak['frame']} ({peak['scene']}). These are retirement times. This run has no Present timing "
                  f"or synchronized desktop trace. Matching graphics events recorded — {events(folder)}."])
    return receipt(folder)


def png_size(file):
    with file.open('rb') as f:
        header = f.read(24)
    return '%dx%d' % struct.unpack('>II', header[16:24])


def reopen(root, lines):
    records = []
    for rev in ('14', '141', '142'):
        folder = root/rev/'windowReopen'
        if not (folder/'placement.csv').is_file():
            continue
        for label, w, h, zoom in csv.reader((folder/'placement.csv').read_text().splitlines()):
            image = folder/f'window-{label}.png'
            ui = folder/f'window-{label}.png.ui.png'
            if image.exists() and ui.exists():
                client, swap = f'{w}x{h}', png_size(ui)
                records.append((rev, label, zoom, client, swap, png_size(image),
                                'mismatch' if client != swap else 'match'))
    if records:
        table(lines, 'Reopening maximized in separate windowReopen runs',
              ('Rev', 'Shot', 'Max', 'Client', 'UI buffer', 'Scene', 'Client vs UI'), records)
        lines.append('\nPlacement samples precede capture requests. Check startup client synchronization '
                     'after renderer attachment, including when there is no later size message. '
                     'These runs differ in configuration and cannot isolate a flag effect.')


class Desktop:
    """Compare only adjacent successful counters within a QPC range."""
    def __init__(self, path, hz):
        source = rows(path)
        self.bad = sum(int(r['hr']) != 0 or int(r['frequency']) != hz for r in source)
        self.samples = [r for r in source if int(r['hr']) == 0 and int(r['frequency']) == hz]
        self.times = [int(r['qpc']) for r in self.samples]
        self.hz = hz

    def summary(self, start, end):
        a, b = bisect_left(self.times, start), bisect_left(self.times, end)
        samples = self.samples[a:b]
        gaps = [1000*(t-s)/self.hz for s, t in itertools.pairwise(self.times[a:b])]
        def delta(field):
            if len(samples) > 1:
                diff = [int(y[field])-int(x[field]) for x, y in itertools.pairwise(samples)]
                return sum(diff) if min(diff) >= 0 else 'reset'
        return dict(dwm_samples=len(samples), dwm_gap_ms=pct(gaps, 100),
                    late=delta('cFramesLate'), dropped=delta('cFramesDropped'), missed=delta('cFramesMissed'),
                    cRefresh=delta('cRefresh'), cFrame=delta('cFrame'))


def read_trace(folder):
    data = rows(folder/'present.csv')
    return sorted(({k: v if k == 'event' else int(v, 0) for k, v in r.items()} for r in data),
                  key=lambda r: r['seq'])


def check(row, prev, mode):
    errors = []
    v, t = map(int, mode)
    if (row['vsync'], row['interval'], row['creation_flags'], row['present_flags']) != (
            v, v, t*0x800, 0x200 if t and not v else 0):
        errors.append('mode')
    if not row['client_ok'] or dims(row, 'client') != dims(row, 'swap'):
        errors.append('client-swap')
    if row['hr'] or row['device_reason']:
        errors.append('hr/status')
    if row['pipeline_frames']:
        if (row['completed_after'] == MAX_FENCE or not row['qpc_wait_end'] or
                row['completed_after'] < row['wait_target'] or
                not row['submitted_before'] < row['frame_signal'] <= row['submitted_after']):
            errors.append('fence')
        if prev and (prev['frame_signal'] >= row['frame_signal'] or
                     prev['submitted_after'] > row['submitted_before'] or
                     prev['completed_after'] > row['completed_before']):
            errors.append('fence-order')
    if prev and (row['present_number'] != prev['present_number']+1 or
                 row['profiler_frame'] != prev['profiler_frame']+1):
        errors.append('sequence')
    return errors


def duration(row, prefix):
    start, stop = row['qpc_'+prefix+'begin'], row['qpc_'+prefix+'end']
    if stop >= start > 0:
        return round((stop-start)*1000/row['qpc_hz'], 4)


def analyse(folder, manual):
    label = folder.parent.name+'/'+folder.name.removeprefix('windowPresent')
    mode = '01' if folder.name=='windowManualTrace' else folder.name[-2:]
    log = read_trace(folder)
    calls = [r for r in log if r['event'] == 'present']
    # Loading calls have profiler_frame == 0. Keep the final zero preceding render frame 2.
    start = next(i for i, r in enumerate(calls) if r['profiler_frame'] == 1) - 1
    if start < 0 or calls[start]['profiler_frame'] != 0:
        raise ValueError('missing profiler origin')
    handoff = (round((calls[start]['qpc_call_begin']-calls[start-1]['qpc_call_begin'])*1000/calls[start]['qpc_hz'], 1)
               if start else None)
    calls = calls[start:]
    hz = calls[0]['qpc_hz']
    if len({(r['pid'], r['hwnd'], r['qpc_hz']) for r in log}) != 1:
        raise ValueError('ambiguous window or timing clock')
    desktop = Desktop(folder/'dwm.csv', hz)
    material = {int(r['frame']): r for r in materials(folder)}
    flight = {int(r['frame']): r for r in rows(folder/'flight.bin.csv')}
    # Between consecutive Present calls there may be a window resize, a depth
    # recreation, and several flushes. Use only their call boundaries, never
    # the outer Resize event (which itself contains a nested flush).
    between = defaultdict(list)
    for entry in log:
        if entry['event'] in ('resize', 'flush', 'resolution'):
            between[entry['present_number']].append(entry)
    data = []
    for i, r in enumerate(calls):
        frame = r['profiler_frame']+1
        mat, gpu = material.get(frame), flight.get(frame)
        nxt = calls[i+1] if i+1 < len(calls) else None
        begin = r['qpc_call_begin']
        end = nxt['qpc_call_begin'] if nxt else r['qpc_end']
        gap = round((end-begin)*1000/hz, 4) if nxt else None
        change = nxt and any(r[k] != nxt[k] for k in (
            'client_w', 'client_h', 'maximized', 'minimized', 'scene_w', 'scene_h', 'swap_w', 'swap_h'))
        flags = check(r, calls[i-1] if i else None, mode)
        if not mat or mat['scene'] != dims(r, 'scene'):
            flags.append('material-size' if mat else 'material-missing')
        if gap is not None and gap >= LARGE_GAP:
            flags.append('gap')
        if r['stats_hr'] and r['stats_hr'] != 0x887a000b:
            flags.append('stats')
        if r['last_hr']:
            flags.append('count')
        lag = r['last_count']-r['stats_count'] if not r['last_hr'] and not r['stats_hr'] else None
        age = (round((r['qpc_query_begin']-r['stats_sync_qpc'])*1000/hz, 4)
               if not r['stats_hr'] and r['stats_sync_qpc'] else None)
        call, ring = duration(r, 'call_'), duration(r, 'wait_')
        elapsed = Counter()
        for event in between.get(r['present_number'], []):
            if r['qpc_end'] <= event['qpc_call_begin'] <= event['qpc_call_end'] <= end:
                elapsed[event['event']] += duration(event, 'call_') or 0
        data.append(dict(case=label, frame=frame, pid=r['pid'], ordinal=r['present_number'],
                         utc=(EPOCH+timedelta(microseconds=r['utc_filetime_100ns']//10)).isoformat(),
                         begin=begin, end=end, max=r['maximized'], client=dims(r, 'client'),
                         swap=dims(r, 'swap'), scene=dims(r, 'scene'), buffer=r['buffer'],
                         next_client=dims(nxt, 'client') if nxt else '', next_scene=dims(nxt, 'scene') if nxt else '',
                         transition=bool(change), gap=gap, stable_gap=None if change else gap,
                         present=call, ring=ring, query=duration(r, 'query_'),
                         other=round(gap-call-ring, 4) if None not in (gap, call, ring) else None,
                         flush=round(elapsed['flush'], 4), resize=round(elapsed['resize'], 4),
                         depth=round(elapsed['resolution'], 4), fence_signal=r['frame_signal'], wait_target=r['wait_target'],
                         done_before=r['completed_before'], done_after=r['completed_after'],
                         hr=hex(r['hr']), reason=hex(r['device_reason']), stats_hr=hex(r['stats_hr']), lag=lag, stats_age=age,
                         cpu=float(gpu['cpu_ms']) if gpu else None, gpu=float(gpu['gpu_ms']) if gpu else None,
                         generated=int(mat['generated']) if mat else None,
                         plan_ms=float(mat['gpu_plan_us'])/1000 if mat else None,
                         bake_ms=float(mat['gpu_us'])/1000 if mat else None,
                         flags=' '.join(flags), **desktop.summary(begin, end)))

    intervals = []
    for (client, zoom), group in itertools.groupby(data, lambda r: (r['client'], r['max'])):
        chunk = list(group)
        first, last = chunk[0], chunk[-1]
        record = dict(case=label, start=first['frame'], stop=last['frame'], zoom=zoom, client=client,
                      swap=histogram(x['swap'] for x in chunk), scene=histogram(x['scene'] for x in chunk),
                      flags=histogram(f for x in chunk for f in x['flags'].split()),
                      flagged_frames=','.join(str(x['frame']) for x in chunk if x['flags']),
                      **desktop.summary(first['begin'], last['end']))
        for key in ('stable_gap', 'gap', 'present', 'ring', 'other', 'flush', 'resize', 'gpu', 'cpu', 'generated', 'plan_ms', 'bake_ms'):
            for p in (50, 95, 100):
                record[f'{key}_p{p}'] = pct([x[key] for x in chunk], p)
        intervals.append(record)

    config = receipt(folder)
    env = config['settings']
    compare = ('ISOLITH_GEO_EVAL', 'ISOLITH_PROFILE', 'ISOLITH_CAMERA_LIGHT', 'ISOLITH_GEO_DIRECT',
               'ISOLITH_VG_ALLOCATOR', 'ISOLITH_MESH_MIB', 'ISOLITH_DRED', 'ISOLITH_QUALITY', 'ISOLITH_RENDER_PERCENT')
    diff = [k.removeprefix('ISOLITH_') for k in compare if env.get(k) != manual.get('settings', {}).get(k)]
    if config['map'] != manual.get('map'):
        diff.append('map')
    if config['command'][3] != manual.get('command', [None]*4)[3]:
        diff.append('scene')
    by_seq = {r['seq']: r['event'] for r in log}
    resized = [r for r in log if r['event']=='resize']
    disjoint = [r for r in calls if r['stats_hr']==0x887a000b]
    aligned = sum(any(r['present_number']==x['present_number']+1 for x in resized) for r in disjoint)
    peak = max((x for x in data if x['stats_age'] is not None), key=lambda x:x['stats_age'], default=None)
    info = dict(case=label, pid=calls[0]['pid'], diff=', '.join(diff) or 'same', exe=config['exe'][:10],
                events=events(folder), loading=start, handoff=handoff,
                nested=sum(by_seq.get(r['parent_seq'])=='present' for r in resized),
                stats_age=f"{peak['stats_age']:.1f} (f{peak['frame']})" if peak else '–',
                stats_lag=series(data, 'lag', (50,100)), query=series(data, 'query', (100,)),
                mode=histogram(f"{r['interval']}, {hex(r['present_flags'])} / {hex(r['creation_flags'])}" for r in calls),
                resize_flags=histogram(hex(r['resize_flags']) for r in resized),
                hr=histogram(hex(r['hr']) for r in log if r['hr']),
                reason=histogram(hex(r['device_reason']) for r in log if r['device_reason']),
                disjoint=f'{aligned}/{len(disjoint)}', last=histogram(hex(r['last_hr']) for r in calls if r['last_hr']),
                stats=histogram(hex(r['stats_hr']) for r in calls if r['stats_hr']),
                count_gaps=sum(a['last_count']+1 != b['last_count'] for a,b in itertools.pairwise(calls)
                               if not a['last_hr'] and not b['last_hr']),
                flags=histogram(f for x in data for f in x['flags'].split()),
                resize_ms=pct([duration(x, 'call_') for x in resized], 100),
                flush_ms=pct([duration(x, 'call_') for x in log if x['event']=='flush' and
                              x['seq']>=calls[0]['seq']], 100),
                dwm_bad=desktop.bad, **desktop.summary(data[0]['begin'], data[-1]['end']))
    path = [(n, *(r[k] for k in ('t','x','y','z','yaw'))) for n,r in sorted(flight.items())]
    return data, intervals, info, path


def report(root):
    lines = ['# Interactive presentation comparison', '',
             'Case suffixes give VSync then the swap-chain tearing request. With VSync on, both calls '
             'use interval 1 and zero Present flags. Creation and resize flags still differ. '
             'Times are milliseconds. Triples show median / p95 / max. A dash means unavailable or no events.']
    manual = baseline(root, lines)
    frames, intervals, info, cohorts, peaks, missing = [], [], [], [], [], []
    repeat = root/'141/windowManualTrace'
    if (repeat/'ok.json').is_file():
        live, spans, item, _ = analyse(repeat, manual)
        write(repeat/'timing.csv', live)
        write(repeat/'timing-intervals.csv', spans)
        zoom = [row for row in live if row['max']]
        lines.extend(['', '## Second manual session', '',
            f"The operator did not see a blackout over {len(live)} active frames. "
            f"The second run used interval zero and the tearing flag. Graphics events {item['events']}. "
            f"Device reason errors {item['reason']}. Nonzero operation results {item['hr']}. "
            "The manual camera records material GPU timings only. See 141/windowManualTrace/timing.csv."])
        table(lines, 'Manual presentation timing', ('Subset', 'N', 'Same-size gap', 'Present', 'Ring', 'Plan', 'Bake'),
              [[title, len(cohort), *(series(cohort, key) for key in ('stable_gap','present','ring','plan_ms','bake_ms'))]
               for title, cohort in [('render',live),('maximized',zoom)]])
    reference = extent = None
    for rev in ('141', '142'):
        for mode in ('00', '01', '10', '11'):
            folder = root/rev/('windowPresent'+mode)
            if not (folder/'ok.json').is_file():
                if rev == '141' or folder.exists():
                    status = f'{rev}/{mode}'
                    if (folder/'graphics-events.json').exists():
                        status += f' (incomplete validation, graphics events {events(folder)})'
                    missing.append(status)
                continue
            data, spans, item, path = analyse(folder, manual)
            if reference is None:
                reference = path
            item['motion'] = 'match' if path and path == reference else 'missing/different'
            dimensions = [(r['frame'], r['max'], r['client'], r['swap'], r['scene']) for r in data]
            if extent is None:
                extent = dimensions
            item['extent'] = 'match' if dimensions == extent else 'different'
            frames.extend(data)
            intervals.extend(spans)
            info.append(item)
            zoom = [r for r in data if r['max'] and r['client']==r['swap']=='1920x1009' and r['scene']=='1185x883']
            flight = [r for r in zoom if r['gpu'] is not None]
            item['matched'] = len(flight)
            item['work'] = series(flight, 'generated', (50,))+' / '+series(flight, 'plan_ms', (50,))+' / '+series(flight, 'bake_ms', (50,))
            for group, cohort in [('render', data), ('max size', zoom), ('max flight', flight)]:
                cohorts.append([item['case'], group, len(cohort),
                                *(series(cohort, k) for k in ('stable_gap','present','ring','gpu','cpu')),
                                sum((r['gap'] or 0) >= LARGE_GAP for r in cohort)])
            for key, group in [('gap', data), ('stable_gap', zoom), ('present', data), ('ring', data),
                               ('stats_age', zoom)]:
                r = max((x for x in group if x[key] is not None), key=lambda x:x[key], default=None)
                if r:
                    peaks.append((item['case'], key, r['frame'], r['client'], r['scene'],
                                  r['next_client'] if r['transition'] else '–',
                                  *(series([r], k, (50,)) for k in ('gap','present','ring','other','flush','resize','gpu','stats_age'))))
    if missing:
        lines.append('\nMissing or unfinished cases — '+', '.join(missing)+'.')
    if info:
        large = [r for r in frames if (r['gap'] or 0) >= LARGE_GAP]
        transitions = sum(r['transition'] for r in large)
        top = max((x for x in frames if x['gap'] is not None), key=lambda x:x['gap'])
        lines.append(f"\nAcross {len(info)} instrumented runs, {len(large)} start gaps reached {LARGE_GAP} ms. "
                     f"{transitions} coincided with size or window-state changes. "
                     f"The longest was {top['gap']:.1f} ms in {top['case']} at frame {top['frame']}. "
                     f"Present took {top['present']} ms, the ring wait {top['ring']} ms, "
                     f"subsequent flushes {top['flush']} ms and ResizeBuffers {top['resize']} ms. "
                     "Single runs cannot establish a causal effect of either flag.")
        table(lines, 'Presentation and rendering', ('Run','Subset','N','Same-size gap','Present','Ring','GPU','CPU','Gaps ≥250'), cohorts)
        lines.append('\nLoading is excluded. Frame numbers are profiler frame + 1, starting at the last zero before '
                     'profiler frame 1. Gap runs from one Present start to the next. Same-size gaps exclude '
                     'client, swap, scene or maximize transitions. ≥250 ms flags include transitions for triage. '
                     'Max size matches a maximized 1920x1009 client and swap with a 1185x883 scene. Max flight '
                     'also requires a GPU sample. CPU and GPU durations overlap. The following tables use render frames unless noted.')
        table(lines, 'Workload checks', ('Run','PID','Exe prefix','Manual setting differences','Flight path','Sizes','Matched max frames',
                                         'Median pages / plan ms / bake ms','Loading Presents','Boot handoff ms'),
              [(i['case'],i['pid'],i['exe'],i['diff'],i['motion'],i['extent'],i['matched'],i['work'],i['loading'],i['handoff']) for i in info])
        lines.append('\nSettings checks cover scene, asset map, profile, camera light, geology mode and workspace, '
                     'geometry allocator, mesh budget, DRED, quality and render percentage. Flight checks compare '
                     'frame, t, x, y, z and yaw with the first instrumented run. Size checks compare every render frame’s client, swap, scene and window state. Boot handoff is the last loading to first scene Present start gap. The manual camera and timing '
                     'were uncontrolled. A matching resolution alone does not establish identical work.')
        table(lines, 'Window intervals', ('Run','Frames','Max','Client','Scene counts','Same-size gap','Present max','Ring max','Flags'),
              [(x['case'],f"{x['start']}–{x['stop']}",x['zoom'],x['client'],x['scene'],
                '/'.join(f"{x['stable_gap_p'+str(p)]:.1f}" for p in (50,95,100)) if x['stable_gap_p50'] is not None else '–',
                x['present_p100'],x['ring_p100'],x['flags']+(' at '+x['flagged_frames'] if x['flagged_frames'] else '')) for x in intervals])
        table(lines, 'Peak timing observations', ('Run','Peak','Frame','Client','Scene','Next if changing','Gap','Present','Ring','Other','Flush','Resize','GPU','Sync age'), peaks)
        lines.append('\nOther subtracts Present and ring wait from the start-to-start interval. It includes '
                     'query overhead, next-frame work, message processing and resize activity. Flush and Resize are sums of device flush and ResizeBuffers calls inside Other. The stable_gap and stats_age peaks use maximized matching dimensions.')
        table(lines, 'Flags, resize and queue checks', ('Run','Interval, Present / creation','Resize flags','Nested resize in Present',
                                                        'Resize max','Flush max','Trace flags','Nonzero HRESULT','Device reason','Graphics events'),
              [(i['case'],i['mode'],i['resize_flags'],i['nested'],i['resize_ms'],i['flush_ms'],i['flags'],
                i['hr'],i['reason'],i['events']) for i in info])
        lines.append('\nNonzero HRESULT and device reason cover every recorded event, including startup. '
                     'Flush measures graphicsDevice calls during rendering. Fence flags test increasing frame signals, '
                     'nondecreasing submitted and completed values and ring target completion. Other submissions '
                     'may interleave. Sequence flags cover missing frame or Present ordinals.')
        table(lines, 'DXGI and desktop timing', ('Run','Nonzero LastCount HR','LastCount steps ≠1','Nonzero statistics HR',
                                                 'Post-resize / disjoint','Count lag p50/max','Peak sync age ms','Query max','DWM valid / bad','Max sample gap','Late / dropped / missed deltas'),
              [(i['case'],i['last'],i['count_gaps'],i['stats'],i['disjoint'],i['stats_lag'],i['stats_age'],i['query'],f"{i['dwm_samples']} / {i['dwm_bad']}",
                i['dwm_gap_ms'],f"{i['late']} / {i['dropped']} / {i['missed']}") for i in info])
        lines.append('\n0x887a000b indicates disjoint frame statistics. The numerator counts occurrences '
                     'on the first Present after ResizeBuffers. Lag is LastPresentCount minus statistics PresentCount on successful queries. Sync age is query start minus DXGI SyncQPCTime. Stale statistics can outlast a resize. These samples do not measure display latency. DWM deltas cover successful desktop-wide samples '
                     'inside render time. Bad samples cover the entire file. A sample gap measures the poller. '
                     'These counters do not establish physical display continuity, image content or blackout cause.')
    reopen(root, lines)
    if frames:
        write(root/'presentation-frames.csv', frames)
        write(root/'presentation-intervals.csv', intervals)
    (root/'presentation.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(root/'presentation.md', len(info), 'completed cases,', len(frames), 'render frames')


if __name__ == '__main__':
    report(Path(sys.argv[1]).resolve())
