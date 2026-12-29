"""Audit qualified editor captures, without an editor or GPU.

Read materials.csv, materials.csv.keys and materials.csv.owners from FOLDER.
Output PATH.csv and PATH.json. Frames are one-based material frames.
"""
import argparse
import csv
from pathlib import Path
import json
import struct
import numpy as np


def require(test, message):
    if not test:
        raise ValueError(message)


def records(path, owners):
    stream = np.memmap(path, dtype='u1', mode='r')
    result = {}
    header = struct.Struct('<3I' if owners else '<7I')
    offset = 0
    while offset < len(stream):
        frame, count, third, *_ = header.unpack_from(stream, offset)
        require(frame not in result, f'duplicate frame {frame} in {path}')
        offset += header.size
        width = 5 if owners else 4
        data = np.frombuffer(stream, '<i4', count*width, offset).reshape(count, width)
        offset += data.nbytes
        if owners:
            removed = np.frombuffer(stream, '<i4', third*4, offset).reshape(third, 4)
            offset += removed.nbytes
            result[frame] = (data, removed)
        else:
            result[frame] = data
    return result


def packer(tables):
    # A reversible frame-independent code, with bounds taken from the whole
    # recording. Never truncate signed world keys to camera-relative values.
    low = np.full(4, 2**31, dtype=np.int64)
    high = np.full(4, -2**31, dtype=np.int64)
    for table in tables:
        if len(table):
            low = np.minimum(low, table[:, :4].min(0))
            high = np.maximum(high, table[:, :4].max(0))
    widths = [int(x).bit_length() for x in high-low]
    require(sum(widths) <= 64, 'recording exceeds 64-bit reversible key range')

    def pack(table):
        code = np.zeros(len(table), dtype=np.uint64)
        for i in range(4):
            code <<= widths[i]
            code |= (table[:, i].astype(np.int64)-low[i]).astype(np.uint64)
        return code
    return pack


def audit(folder, still=None):
    rows = {}
    with (folder/'materials.csv').open(encoding='utf-8-sig', newline='') as stream:
        for record in csv.DictReader(stream):
            frame = int(record['frame'])
            require(frame not in rows, f'duplicate trace row {frame}')
            rows[frame] = record
    published = records(folder/'materials.csv.keys', False)
    owners = records(folder/'materials.csv.owners', True)
    frames = range(1, len(rows)+1)
    require(set(frames) == rows.keys() == published.keys() == owners.keys(), 'frame mismatch')
    still = len(rows) if still is None else still
    require(1 <= still <= len(rows), 'invalid stationary interval')
    tables = [t for f in frames for t in (published[f], *owners[f])]
    pack = packer(tables)
    # Intern exact coordinates across the recording, limiting temporary storage.
    chunks = [np.unique(np.concatenate([pack(t) for t in tables[i:i+48]]))
              for i in range(0, len(tables), 48)]
    universe = np.unique(np.concatenate(chunks))
    del chunks
    size = len(universe)

    def ids(table):
        code = pack(table)
        # Intersections use dense IDs. Preserve the mask correspondence.
        order = np.argsort(code)
        sorted_code = code[order]
        require(not np.any(sorted_code[1:] == sorted_code[:-1]), 'duplicate key in frame')
        return np.searchsorted(universe, sorted_code), order

    live = np.zeros(size, dtype=bool)
    last_pub = np.zeros(size, dtype='i4')
    last_request = np.zeros_like(last_pub)
    frequency = np.zeros_like(last_pub)
    first_mask = np.zeros(size, dtype='u1')
    ever = np.zeros_like(first_mask)
    first_vista = np.zeros_like(last_pub)
    first_detail_after = np.zeros_like(last_pub)
    last_drop = np.zeros_like(last_pub)
    history = np.zeros((17, size), dtype='u1')
    vista_jobs = {}
    coarse_history = np.zeros_like(history, dtype=bool)
    first_coarse = np.zeros_like(last_pub)
    last_coarse = np.zeros_like(last_pub)
    later_native = np.zeros_like(last_pub)
    published_coarse = np.zeros_like(live)
    last_noncoarse = np.zeros_like(last_pub)
    result = []
    count = lambda x: int(np.count_nonzero(x))

    for f in frames:
        row = rows[f]
        keys, removed = owners[f]
        feedback = int(row['feedback_frames'])
        require(0 <= feedback <= 16 and feedback < f, f'invalid feedback age {f}')
        require(int(row['feedback_overflow']) == 0, f'truncated feedback {f}')
        require(len(keys) == int(row['request_keys']), f'gather count {f}')
        require(len(published[f]) == int(row['published']) == int(row['generated']), f'jobs {f}')
        require(not int(row['invalidated']) and len(removed) == int(row['evicted']),
                f'expected stable source and eviction-only withdrawals {f}')
        requested, order = ids(keys)
        raw = keys[order, 4]
        require(np.all((raw & 3) != 0) and np.all((raw > 0) & (raw < 16))
                and np.all(((raw & 8) == 0) | ((raw & 1) != 0)),
                f'unknown owner flags {f}')
        masks = (raw & 3).astype('u1')
        jobs, _ = ids(published[f])
        out, _ = ids(removed)
        current = history[f % 17]
        current.fill(0)
        current[requested] = masks
        coarse = (raw & 8) != 0
        coarse_now = coarse_history[f % 17]
        coarse_now.fill(False)
        coarse_now[requested] = coarse
        old_coarse = coarse_history[(f-1) % 17]
        fallback = requested[coarse]
        native = requested[~coarse]
        first_coarse[fallback[first_coarse[fallback] == 0]] = f
        last_coarse[fallback] = f
        last_noncoarse[native] = f
        handoff = native[(first_coarse[native] > 0) & (later_native[native] == 0)]
        later_native[handoff] = f
        previous = history[(f-1) % 17]
        prior = previous[requested]
        matches = count(prior)
        was = count(previous)
        union = was + len(keys) - matches
        if feedback:
            source = history[(f-feedback) % 17, jobs]
            require(count(source) == int(row['direct_published']), f'direct publications {f}')
        else:
            source = np.zeros(len(jobs), dtype='u1')
        require(count(current[jobs]) == int(row['useful_published']), f'publication overlap {f}')
        require(np.all(live[out]), f'withdrawn key absent {f}')
        live[out] = False
        last_drop[out] = f
        require(not np.any(live[jobs]), f'already resident publication {f}')
        repeat = last_pub[jobs] > 0
        require(np.all(last_drop[jobs[repeat]] > last_pub[jobs[repeat]]), f'repeat without eviction {f}')
        gaps = f-last_pub[jobs[repeat]]
        live[jobs] = True
        require(count(live) == int(row['active']), f'resident count {f}')
        last_pub[jobs] = f
        vista = requested[masks == 1]
        detail = requested[masks == 2]
        same16 = history[(f-16) % 17] if f > 16 else None
        match16 = count(same16[requested]) if f > 16 else 0
        previous_vista = count(previous == 1)
        was_vista = source == 1
        from_coarse = coarse_history[(f-feedback) % 17, jobs] if feedback else np.zeros(len(jobs), dtype=bool)
        published_coarse[out] = False
        published_coarse[jobs] = from_coarse
        # Follow each direct Vista-only publication over a complete 16-frame
        # window, counting it once at window close. Match the same residency
        # lifetime, excluding any replacement or regeneration in between.
        vista_jobs[f] = jobs[was_vista]
        cohort_start = f-15
        cohort_jobs = vista_jobs.pop(cohort_start, np.empty(0, dtype=np.int64))
        still_present = (last_pub[cohort_jobs] == cohort_start) & live[cohort_jobs]
        never_requested = (last_request[cohort_jobs] < cohort_start) & (current[cohort_jobs] == 0)
        fresh = frequency[requested] == 0
        first_mask[requested[fresh]] = masks[fresh]
        first_vista[vista[first_vista[vista] == 0]] = f
        switched = detail[(first_vista[detail] > 0) & (first_detail_after[detail] == 0)]
        first_detail_after[switched] = f
        result.append(dict(
            frame=f, visible_pixels=int(row['visible_pixels']), gathered=len(keys),
            first_seen=count(fresh), returning_after_gap=count((prior == 0) & ~fresh),
            previous=was, common=matches, joined=len(keys)-matches, left=was-matches,
            union=union, jaccard=matches/union if union and f > 1 else None,
            common16=match16 if f > 16 else None,
            union16=count(same16)+len(keys)-match16 if f > 16 else None,
            vista_only=len(vista), detail_only=len(detail), mixed=count(masks == 3),
            coarser_than_vista=len(fallback),
            coarser_to_native=count(old_coarse[native]),
            coarser_to_absent=count(old_coarse)-count(old_coarse[requested]),
            direct_coarser=count(from_coarse),
            direct_coarser_now_absent=count(from_coarse & (current[jobs] == 0)),
            direct_coarser_now_native=count(from_coarse & ~coarse_now[jobs] & (current[jobs] != 0)),
            coarser_resident=count(published_coarse),
            coarser_resident_absent=count(published_coarse & (current == 0)),
            coarser_resident_never_native_since_publish=count(published_coarse & (last_noncoarse < last_pub)),
            backfacing=count(raw & 4), previous_vista_only=previous_vista,
            vista_to_detail=count((prior == 1) & (masks == 2)),
            vista_to_mixed=count((prior == 1) & (masks == 3)),
            vista_to_absent=previous_vista-count(prior == 1),
            first_vista_to_detail=len(switched), vista_only_unrequested_still_resident=
                count(live & (ever == 1) & (current == 0)),
            feedback_frames=feedback, published=len(jobs), previous_publications=count(repeat),
            evicted=len(out), repeat_gap_sum=int(gaps.sum()), repeat_within_16=count(gaps <= 16),
            direct=count(source), useful=count(current[jobs]), direct_vista_only=count(was_vista),
            vista_window_eligible=len(cohort_jobs), vista_window_resident=count(still_present),
            vista_window_idle_resident=count(still_present & never_requested),
            direct_vista_now_absent=count(was_vista & (current[jobs] == 0)),
            direct_vista_now_detail=count(was_vista & (current[jobs] == 2)),
            direct_vista_now_mixed=count(was_vista & (current[jobs] == 3)),
            direct_detail_only=count(source == 2),
            direct_detail_now_absent=count((source == 2) & (current[jobs] == 0)),
            evicted_used_same_frame=count(current[out]),
            evicted_requested_last_16=count((last_request[out] > 0) & (f-last_request[out] <= 16))))
        last_request[requested] = f
        frequency[requested] += 1
        ever[requested] |= masks
        if f == still:
            cohort = first_mask == 1
            changed = cohort & (first_detail_after > 0)
            delays = first_detail_after[changed] - first_vista[changed]
            stationary = dict(
                distinct_with_coarse=count(first_coarse),
                last_coarse_frame=int(last_coarse.max(initial=0)),
                coarse_later_noncoarse=count(later_native),
                coarse_absent_last_frame=count((last_coarse > 0) & (current == 0)),
                coarse_absent_last_frame_resident=count((last_coarse > 0) & (current == 0) & live),
                direct_coarse_last_frame_resident=count(published_coarse),
                direct_coarse_last_frame_resident_absent=count(published_coarse & (current == 0)),
                direct_coarse_last_frame_resident_never_native=count(published_coarse & (last_noncoarse < last_pub)),
                distinct_requests=count(frequency), requested_once=count(frequency == 1),
                requested_every_frame=count(frequency == still), distinct_published=count(last_pub),
                first_seen_vista_only=count(cohort),
                first_seen_vista_later_detail_only=count(changed),
                first_seen_vista_later_any_detail=count(cohort & (ever == 3)),
                first_seen_vista_absent_last_frame=count(cohort & (current == 0)),
                first_seen_vista_absent_but_resident=count(cohort & (current == 0) & live),
                first_seen_vista_to_detail_median_frames=float(np.median(delays)) if len(delays) else None)
    return result, stationary


def summarize(rows):
    def total(key):
        return sum(row[key] for row in rows)
    def ratio(a, b):
        return a/b if b else None
    def lag(suffix, lag):
        group = rows[lag:]
        return ratio(sum(row['common'+suffix] for row in group),
                     sum(row['union'+suffix] for row in group))
    stats = {k: total(k) for k in (
        'gathered', 'first_seen', 'returning_after_gap', 'vista_only', 'detail_only', 'mixed',
        'coarser_than_vista', 'coarser_to_native', 'coarser_to_absent', 'direct_coarser',
        'direct_coarser_now_absent', 'direct_coarser_now_native', 'backfacing', 'vista_to_detail', 'vista_to_mixed', 'vista_to_absent', 'evicted',
        'published', 'previous_publications', 'repeat_within_16', 'direct', 'useful',
        'vista_window_eligible', 'vista_window_resident', 'vista_window_idle_resident',
        'direct_vista_only', 'direct_vista_now_absent', 'direct_vista_now_detail',
        'direct_vista_now_mixed', 'direct_detail_only', 'direct_detail_now_absent',
        'evicted_used_same_frame', 'evicted_requested_last_16')}
    stats.update(start=rows[0]['frame'], end=rows[-1]['frame'],
                 jaccard=lag('', 1), jaccard16=lag('16', 16),
                 repeat_fraction=ratio(total('previous_publications'), total('published')),
                 mean_repeat_gap=ratio(total('repeat_gap_sum'), total('previous_publications')))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--still', type=int, help='last stationary frame, inclusive')
    parser.add_argument('--output', type=Path, help='filename stem')
    args = parser.parse_args()
    output = args.output or args.folder/'churn'
    rows, stationary = audit(args.folder, args.still)
    still = rows[:args.still]
    stationary.update(summarize(still))
    report = dict(stationary=stationary, last32=summarize(still[-32:]))
    if len(still) < len(rows):
        report['after_stationary'] = summarize(rows[len(still):])
    with Path(str(output)+'.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with Path(str(output)+'.json').open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
