"""Audit an L2 or L3 Mountain BC7/RGBA8 full residency pair from w9_run --trace."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def measure(path, migration, root, bc7):
    with path.open(newline='') as stream:
        row = {k:int(v) for k,v in list(csv.DictReader(stream))[-1].items()}
    pages = row['capacity']
    name = 'Mountain.Color.L' + str(row['lod'])
    info = migration['datasets'][name]
    if not bc7:
        info = info['reference']
    if (row['codec'] != bc7 or row['hardware_bc7'] != bc7 or
            row['page_stride'] != (40 if bc7 else 296) or row['errors'] or
            not pages == row['resident'] == info['pages']):
        raise ValueError(f'Expected a full, error-free {"hardware BC7" if bc7 else "RGBA8"} trace at {path}')
    encoded = 64 if bc7 else 256
    colors = pages * encoded
    metadata = pages * 40
    directory = row['directory_bytes']
    atlas = row['atlas_bytes']
    pad = atlas - colors if bc7 else 0
    gpu = row['gpu_bytes']
    allocated = row['atlas_allocation'] + row['buffer_allocation']
    disk = info['bytes']
    file = root/'assets/scenes'/info['file']
    with file.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest() != info['sha256']:
            raise ValueError(f'Changed dataset at {file}')
    if (disk != colors + metadata + 20*pages + 40 or
            atlas != (((pages+1023)//1024)*65536 if bc7 else 0) or
            gpu != colors + pad + metadata + directory or allocated < gpu):
        raise ValueError(f'Inconsistent resident byte counts at {path}')
    return {
        'Physical pages': pages,
        'Color payload': colors,
        'Height and support': metadata,
        'Disk header and CRC index': 40 + pages*20,
        'Disk total': disk,
        'RAM index and handles': row['index_bytes'],
        'RAM LRU including links': row['cache_bytes'],
        'RAM directory and planning arrays': row['management_bytes'],
        'RAM persistent total': row['index_bytes'] + row['cache_bytes'] + row['management_bytes'],
        'GPU hash directory': directory,
        'GPU unused row bytes': pad,
        'GPU texture incl. row padding': atlas,
        'GPU buffer incl. directory': gpu - atlas,
        'GPU logical total': gpu,
        'GPU texture alignment and tiling': row['atlas_allocation'] - atlas,
        'GPU buffer alignment': row['buffer_allocation'] - (gpu-atlas),
        'GPU allocated total': allocated,
        'Upload ring logical': row['staging_bytes'],
        'Upload alignment': row['upload_allocation'] - row['staging_bytes'],
        'Upload ring allocation': row['upload_allocation']
    }


def report(args):
    migration = json.loads(args.migration.read_text(encoding='utf-8-sig'))
    a = measure(args.bc7, migration, args.migration.parent, True)
    b = measure(args.rgba, migration, args.migration.parent, False)
    if a['Physical pages'] != b['Physical pages']:
        raise ValueError('Mismatched field resolutions')
    print('| Component | BC7 | RGBA8 |')
    print('|---|---:|---:|')
    for key in a:
        print(f'| {key} | {a[key]:,} | {b[key]:,} |')
    print()
    print('All sizes in bytes. Payload and height data are included in both disk and GPU totals. '
          'RAM counts persistent vector storage, including physical cache slots. '
          'Temporary work lists, allocator overhead, the OS file cache and driver internals are excluded. '
          'GPU totals use DX12 allocation requirements. The separate upload ring uses host-visible memory.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('migration', type=Path, help='migration.json from conversion with --reference')
    parser.add_argument('bc7', type=Path, help='BC7 colormap.csv')
    parser.add_argument('rgba', type=Path, help='RGBA8 colormap.csv')
    args = parser.parse_args()
    report(args)
