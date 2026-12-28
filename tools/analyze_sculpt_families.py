"""Audit one fixed-camera native DX12 scene. Input traces are read-only.

Run with ISOLITH_DECISIONS=1, ISOLITH_PAGE_TRACE=.../events.csv and
ISOLITH_RASTER_TRACE=.../lod.csv. Optional --pages points at the matching
ISOLITH_VG_TRACE .pages.csv. Zero-based raster f uses GPU submission f+1.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path


def lineage(key):
    lod, x, y, z = key
    for shift in range(11 - lod):
        yield lod + shift, x >> shift, y >> shift, z >> shift


def consumers(center):
    x, y, z = center
    return {(0, x-i, y-j, z-k) for i, j, k in product(range(2), repeat=3)}


def positive_faces(center):
    x, y, z = center
    return {(0,x+1,y,z), (0,x,y+1,z), (0,x,y,z+1)}


def inspect(folder, output, pages=None, focus_limit=8):
    if output.resolve() == folder.resolve():
        raise ValueError('Use a separate analysis directory')
    output.mkdir(parents=True, exist_ok=True)
    log = (folder/'engine.log').read_text(encoding='utf-8-sig', errors='replace')
    previews = re.findall(r'\[SculptPreview\].*?center_key=([-\d,]+).*?input_frame=(\d+)', log)
    focus = {int(f): tuple(map(int, key.split(','))) for key, f in previews}
    if not focus:
        raise ValueError('Expected sculpt preview coordinates')
    with (folder/'lod.csv').open(newline='') as stream:
        raster = {int(r['frame']): r for r in csv.DictReader(stream)}
    if not raster:
        raise ValueError('No raster samples')

    # Asynchronous diagnostics arrive several Presents after their producers.
    frames = defaultdict(lambda: defaultdict(dict))
    tick = 1
    gpu = None
    stamps = {}
    counts = Counter()
    with (folder/'events.csv').open('rb') as stream:
        if next(stream).strip() != b'us,event,lod,x,y,z,slot,revision':
            raise ValueError('Unexpected event format')
        for line in stream:
            _, event, l, x, y, z, s, v = line.rstrip().split(b',')
            if event == b'present':
                tick += 1
                continue
            if event == b'gpuTick':
                gpu = int(v)
                frames[gpu]['proof'] = int(s)
                continue
            if event == b'meshUsage':
                frames[int(v)]['mesh'] = tuple(map(int, (l, x, y, z, s)))
                continue
            if event == b'decision':
                if int(v) != tick:
                    raise ValueError('Requires one uninterrupted geometry tick per Present')
                frames[tick]['slots'] = int(s)
                continue
            if event == b'coverage':
                frames[tick]['uncovered'] = int(v)
                continue
            if event not in (b'draw', b'gpuDraw', b'dirty', b'resident', b'need', b'vistaProtected',
                             b'vistaRefresh', b'vistaAdd', b'evict', b'dispatchRefresh', b'dispatchAdd',
                             b'deferRefresh', b'deferAdd', b'installRefresh', b'installAdd', b'vistaStamp',
                             b'focusRefresh', b'holdCover'):
                continue
            name = event.decode()
            key = tuple(map(int, (l, x, y, z)))
            if name == 'vistaStamp':
                for yy in range(key[2], int(s)+1):
                    stamps[key[0], key[1], yy, key[3]] = int(v)
            frame = frames[gpu if name in ('gpuDraw','installRefresh','installAdd') else tick]
            frame[name][key] = int(s), int(v)
    if not any('proof' in r for r in frames.values()):
        raise ValueError('Missing ISOLITH_DECISIONS=1 GPU proofs')
    family = {k for c in focus.values() for base in consumers(c) | positive_faces(c) for k in lineage(base)}
    # Include every touched fine page and its neighboring reverse-halo consumers.
    for key in stamps:
        if not key[0]:
            family.update(k for base in consumers(key[1:]) for k in lineage(base))
    problems = []
    def check(test, name, tick, key=None):
        if test:
            counts[name] += 1
            if len(problems) < 20:
                problems.append([tick, name, key])

    if pages:
        last_slot = {}
        with pages.open(newline='') as stream:
            for row in csv.DictReader(stream):
                key = tuple(int(row[c]) for c in ('lod','x','y','z'))
                frame = frames[int(row['frame'])]
                n, slot, rev = map(int, (row['frame'], row['slot'], row['revision']))
                offset, body, draw = map(int, (row['offset'],row['body'],row['draw']))
                prev_offset = int(row['previous_offset'])
                capacity = int(row['capacity'])
                check(key in frame['mesh_slots'], 'duplicate_mesh_key', n, key)
                frame['mesh_slots'][key] = slot
                if row['kind'] == 'survivor':
                    check(last_slot.get(slot) != (key, rev, prev_offset, body), 'survivor_mismatch', n, key)
                last_slot[slot] = key, rev, offset, body
                if offset < 0xfffffffe:
                    span = max(body, draw)
                    check(offset+span > capacity, 'mesh_range_overrun', n, key)
                    frame['ranges'][key] = offset, offset+span
                else:
                    check(draw or (offset == 0xffffffff and body), 'invalid_empty_draw', n, key)
                check((key in frame['gpuDraw']) != bool(draw), 'draw_proof_mismatch', n, key)
                check(draw and frame['gpuDraw'].get(key) != (slot, rev), 'draw_binding_mismatch', n, key)
                if key in family:
                    frame['page'][key] = row
    history = output/'family.csv'
    lost = []
    prev = {}
    p0_start = {}
    center = focus[min(focus)]
    with history.open('w', newline='') as stream, (output/'frames.csv').open('w', newline='') as trace:
        writer = csv.writer(stream)
        writer.writerow('raster tick lod x y z focus need protected slot last_visible dirty_revision rank priority epoch grant progress focus_grant drawn_before deferred dispatched installed selected_revision gpu_revision covering_lod covering_revision classification body draw offset previous_offset positive_face sibling_order'.split())
        rows = csv.writer(trace)
        rows.writerow('raster tick terrain untagged lost gained uncovered slots_used slots_capacity mesh_emitted mesh_required mesh_capacity mesh_cut mesh_rejected focus_visible focus_indirect focus_low focus_high mixed_faces hidden_coarse_before_fine older_epoch_coarse same_epoch_inversions'.split())
        for n in range(1, tick):
            f = frames[n]
            r = raster.get(n-1, {})
            center = focus.get(n-1, center)
            active = consumers(center)
            faces = positive_faces(center)
            selected, drawn = f['draw'], f['gpuDraw']
            slots = {k: v[0] for k, v in f['resident'].items()}
            installed = f['installAdd'] | f['installRefresh']
            dispatched = f['dispatchAdd'] | f['dispatchRefresh']
            queue = f['vistaRefresh'] | f['vistaAdd']
            cut, emitted, required, rejected, capacity = f.get('mesh', (None,)*5)
            check(len(set(slots.values())) != len(slots) or len(slots) > f['slots'], 'slot_collisions', n)
            if pages:
                check(slots != f['mesh_slots'], 'mesh_census_mismatch', n)
                ranges = sorted(f['ranges'].values())
                check(any(a[1] > b[0] for a,b in zip(ranges,ranges[1:])), 'mesh_range_overlap', n)
                check(sum(b-a for a,b in ranges) != emitted, 'mesh_total_mismatch', n)
            grants = {k for k,(_,bits) in f['vistaRefresh'].items() if bits & 64}
            p0 = {k: bits for k,(_,bits) in f['vistaRefresh'].items() if (bits >> 24 & 255) == 0}
            p0_start = {k: p0_start.get(k,n) for k in p0}
            if p0_start:
                counts['max_p0_continuous_wait'] = max(counts['max_p0_continuous_wait'],n-min(p0_start.values()))
            p0_start = {k:start for k,start in p0_start.items() if not p0[k]&1}
            if grants:
                expected = {k for k,bits in p0.items() if bits&4 and k in active}
                # Older traces mark only the original corner consumers.
                # Any promoted complementary faces must fit as a complete set.
                if grants & faces:
                    check(not expected, 'face_only_grant', n)
                    expected |= {k for k,bits in p0.items() if bits&4 and k in faces}
                    counts['complementary_grants'] += len(grants & faces)
                check(grants != expected or not n%2 or len(grants)>focus_limit, 'invalid_focus_group', n)
                check(any(not p0[k]&1 for k in grants & p0.keys()), 'ungranted_focus', n)
                counts['group_epochs'] += 1
                counts['group_members'] += len(grants)
                counts['partial_groups'] += int(0 < len(grants & dispatched.keys()) < len(grants))
            siblings = defaultdict(set)
            for k,(_,bits) in f['vistaRefresh'].items():
                if bits&128:
                    check(k[0] or not bits&4 or (bits>>24 & 255) != 255 or p0, 'invalid_sibling_tie', n, k)
                    siblings[(bits>>32, bits&8, *(v>>1 for v in k[1:]))].add(bits&1)
            for parent, grants_in_group in siblings.items():
                check(len(grants_in_group)>1, 'split_sibling_grant', n, parent)
                counts['sibling_groups'] += int(1 in grants_in_group)
            if capacity is None:
                counts['mesh_usage_unavailable'] += 1
            else:
                check(emitted > capacity or rejected, 'mesh_capacity_failures', n)
            check(set(f['evict']) & set(f['vistaProtected']), 'protected_evictions', n)
            if 'proof' in f and cut == 0:
                check(installed != dispatched, 'install_mismatch', n)
            for k, (slot, rev) in drawn.items():
                check(slot != slots.get(k), 'gpu_slot_mismatch', n, k)
                check(cut == 0 and selected.get(k) != (slot, rev), 'gpu_selection_mismatch', n, k)
                check(k in prev and prev[k][1] > rev, 'gpu_revision_regression', n, k)
                check(any(a in drawn for a in list(lineage(k))[1:]), 'parent_child_overlap', n, k)
            prev = drawn
            fine = [bits for k, (_, bits) in f['vistaRefresh'].items()
                    if k[0] == 0 and bits & 4 and not bits & 1 and (bits >> 24 & 255) == 0]
            coarse = [bits for k, (_, bits) in f['vistaRefresh'].items()
                      if k[0] and bits & 1 and not bits & 6 and (bits >> 24 & 255) == 0]
            older = sum(bits >> 32 < min(p >> 32 for p in fine) for bits in coarse) if fine else 0
            inversions = len(coarse)-older if fine else 0
            ancestors = {a for k in active for a in lineage(k)}
            counts['unrelated_coarse_ahead_of_focus'] += sum(
                k[0] != 0 and bits&1 and not bits&6 and k not in ancestors and bits>>24&255 == 0
                for k,(_,bits) in f['vistaRefresh'].items()) if any(
                    k in active and bits&4 and not bits&1 for k,bits in p0.items()) else 0
            counts['older_epoch_hidden_coarse'] += older
            counts['same_or_newer_epoch_hidden_coarse'] += inversions
            relevant = {k: drawn[k][1] for k in active & drawn.keys()}
            mixed = sum(1 for k,v in relevant.items() for j,w in relevant.items()
                        if k < j and v != w and sum(abs(a-b) for a,b in zip(k,j)) == 1)
            if n-1 in focus:
                counts['mixed_focus_frames'] += int(bool(mixed))
                counts['preview_frames'] += 1
            for k in sorted(family):
                rank, bits = queue.get(k, ('', 0))
                covering = next((p for p in lineage(k) if p in selected), None)
                page = f['page'].get(k, {})
                kind = 'absent' if k not in slots else 'unselected'
                if k in selected:
                    kind = ('nonzero' if k in drawn else 'no-proof' if 'proof' not in f else
                            'cut' if cut else 'zero-indirect')
                if page:
                    kind = ('waiting' if page['kind'] == 'waiting' else
                            'deferred' if int(page['offset']) == 0xfffffffe else
                            'empty-body' if not int(page['body']) else 'body')
                    check(int(page['slot']) != slots.get(k), 'mesh_density_mismatch', n, k)
                    check(k in drawn and not int(page['draw']), 'missing_indirect', n, k)
                writer.writerow([n-1,n,*k,int(k in active),int(k in f['need']),int(k in f['vistaProtected']),
                                 *f['resident'].get(k, ('','')), f['dirty'].get(k, ('',''))[1],rank,
                                 bits >> 24 & 255 if bits else '', bits >> 32 if bits else '',
                                 bits & 1, (bits >> 1)&1, (bits >> 6)&1, (bits >> 2)&1, int(k in f['deferRefresh'] or k in f['deferAdd']),
                                 dispatched.get(k, ('',''))[1],installed.get(k, ('',''))[1],
                                 selected.get(k, ('',''))[1],drawn.get(k, ('',''))[1],
                                 covering[0] if covering else '',selected.get(covering, ('',''))[1],kind,
                                 *[page.get(a,'') for a in ('body','draw','offset','previous_offset')],
                                 int(k in faces), (bits >> 7)&1])
            missing = int(r['lost']) if r and r['sameView']=='1' else None
            if missing and missing > 0:
                after = raster.get(n, {})
                lost.append(dict(raster=n-1,tick=n,reference=int(r['reference']),lost=missing,
                                 untagged=int(r['untagged']),adjacent_lost=int(r['adjacentLost']),
                                 next_gained=int(after['adjacentGained']) if after else None,
                                 selected=len(selected),uncovered=f['uncovered'],cut=cut,rejected=rejected,
                                 focus_gpu=sorted([*k,v] for k,v in relevant.items()),
                                 mixed_faces=mixed,older_hidden_coarse=older))
            rows.writerow([n-1,n,r.get('terrain'),r.get('untagged'),missing,r.get('gained'),f['uncovered'],
                           len(slots),f['slots'],emitted,required,capacity,cut,rejected,len(active & selected.keys()),
                           len(relevant),min(relevant.values(),default=''),max(relevant.values(),default=''),
                           mixed,len(coarse) if fine else 0,older,inversions])
    result = dict(raster_frames=len(raster),presents=tick-1,family_keys=len(family),
                  aligned_frames=sum(r['sameView']=='1' for r in raster.values()),
                  lost=lost,counts=counts,problems=problems,
                  allocation_errors=[line for line in log.splitlines() if re.search(
                      r'allocation failed|out of (gpu )?memory|device removed|device reset',line,re.I)],
                  notes=['Lost compares the same view and jitter phase. Use a fixed fully terrain-covered camera.',
                         'Mixed revisions show staggered service, not proof of a crack or pixel ownership.',
                         'Zero indirect vertices alone cannot distinguish an empty body from a cull.'])
    (output/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--pages', type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.run,args.output,args.pages)))
