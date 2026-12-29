"""Audit strong-tint GPU readbacks, retaining rejected roots in the denominator.

Run on the entire grass.csv from a material-enabled session. A pending patch
can contain both resident roots and missing ones. Counts describe bake attempts,
not a ratio of rendered pixels. A refresh does not imply a geometry rewrite.
"""
import argparse
import json
from pathlib import Path

from w10_trace import DEFAULT_BLADES, layout, load


def audit(rows, blades):
    layout(blades)
    fields = ('refined_roots', 'colormap_only_roots', 'scene_fallback_roots',
              'refresh_patches', 'ready_patch_hits', 'pending_patch_hits')
    totals = dict.fromkeys(fields, 0)
    totals['drawn_patches'] = totals['frames_with_refresh'] = 0
    totals['last_geometry_frame'] = totals['last_sample_frame'] = None
    for row in rows:
        frame = row['frame']
        n = [row[f's{i}'] for i in range(24, 30)]
        sampled = sum(n[:3])
        draws = [row[f'draw{i}'] for i in range(3)]
        baking = sum(draws) - n[4] - n[5]
        submitted = sum(d*b for d, b in zip(draws, blades))
        generated = sum(row[f's{i}'] for i in range(16, 19))
        if (min(n) < 0 or sum(draws) != row['s23'] or not n[3] <= baking <= n[3] + 256*generated
                or not baking*min(blades) <= sampled <= min(submitted, baking*max(blades))
                or (baking == sum(draws) and sampled != submitted)):
            raise ValueError(f'Frame {frame} has inconsistent material, generation or draw counters')
        for field, value in zip(fields, n):
            totals[field] += value
        totals['drawn_patches'] += sum(draws)
        totals['frames_with_refresh'] += n[3] > 0
        if generated:
            totals['last_geometry_frame'] = frame
        if sampled:
            totals['last_sample_frame'] = frame
    if not totals['refined_roots'] + totals['colormap_only_roots']:
        raise ValueError('No valid unlit terrain roots sampled')
    for key in ('offscreenColor','offscreenFallback','blending','refineMiss'):
        totals[key]=sum(row.get(key,0) for row in rows)
    return totals


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--blades', nargs=3, type=int, default=DEFAULT_BLADES)
    args = parser.parse_args()
    print(json.dumps(audit(load(args.trace), args.blades), indent=2))
