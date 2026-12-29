"""Build an offline wipe gallery and audit the evidence it references."""
import argparse
import csv
import json
import shutil
from pathlib import Path

from PIL import Image, ImageChops, ImageStat
from w11_review import TEMPLATE
from w111_check_stream import check
from w112_check_workspace import check as check_workspace


def audit(root):
    def read(path):
        return json.loads((root/path).read_text(encoding='utf-8-sig'))

    def require(value, label):
        if not value:
            raise ValueError(label)

    def peak(folder):
        with (root/folder/'fields.csv').open() as source:
            rows = [r for r in csv.DictReader(source) if int(r['id']) == 1]
        require(int(rows[-1]['pending']) == 0, folder)
        return dict(peak=max(int(r['resident']) for r in rows), final=int(rows[-1]['resident']),
                    evictions=max(int(r['evictions']) for r in rows))

    data = dict(workspace=check_workspace(root/'finalUI/input.csv'), streams={}, isolation={}, fields={})
    data['workspace'].pop('trace')
    for folder in ('paired111', 'paired112', 'timing', 'sections'):
        for trace in (root/folder).glob('*/section.csv'):
            result = check(trace.parent)
            require(not result['failures'] and result['invalid_ids'] == 0, trace)
            data['streams'][trace.parent.relative_to(root).as_posix()] = result
    require(len(data['streams']) == 17, 'Incomplete section runs')
    for folder, scene in [('box', 'Mountain'), ('box', 'MountainCaves'), ('grass', 'Mountain')]:
        case = read(folder + '/isolation.json')[scene]
        require(not case['failures'] and not case['invalid_ids'], scene)
        for side in ('inside', 'outside'):
            require(case[side]['frames'] == case[side]['cap_frames'] > 0 and
                    not case[side]['uncovered_frames'], scene)
        data['isolation'][folder + '/' + scene] = case
    for folder in ('sections/stroke', 'sections/reopen', 'sections/eviction', 'box/Mountain'):
        data['fields'][folder] = peak(folder)
    require(data['fields']['sections/stroke']['final'] == data['fields']['sections/reopen']['final'] == 1056,
            'Saved page set')
    require(data['fields']['sections/eviction']['evictions'] > 0, 'No pressure')
    require('PASS default' in (root/'layout2.log').read_text(), 'Window migration')
    data['paired'] = {name:read(name + '/metrics.json') for name in ('paired111', 'paired112')}
    (root/'audit.json').write_text(json.dumps(data, indent=2), encoding='utf8')


def build(root, destination=None):
    audit(root)
    shutil.copyfile(Path(__file__).resolve().parents[1]/'docs/w112-qualification.md', root/'qualification.md')
    pairs = []

    def pair(title, folder, x, y, left, right, note, ui=False, second=None):
        def shot(path, index):
            return f'{path}/frame-{index}.png' + ('.ui.png' if ui else '')

        a, b = shot(folder, x), shot(second or folder, y)
        with Image.open(root/a) as first, Image.open(root/b) as last:
            if first.size != last.size:
                raise ValueError(f'Incompatible sizes in {title}')
            delta = ImageChops.difference(first.convert('RGB'), last.convert('RGB'))
            mae = sum(ImageStat.Stat(delta).mean) / 3
            if not mae and title != 'Reload':
                raise ValueError(f'Duplicate frames in {title}')
            pairs.append(dict(title=title, a=a, b=b, left=left, right=right, note=note,
                              mae=round(mae, 3), size=first.size))

    pair('Brushes', 'finalUI', 45, 67, 'Sculpt', 'Paint',
         'The left tabs share a dock. The toolbar chooses a brush family and the right column shows the selected field.', True)
    pair('Section', 'finalUI', 24, 109, 'Workspace', 'Section during sculpt',
         'The section handle stays in the viewport. The Inspect group controls the cut independently of the active brush.', True)
    pair('Face drag', 'handles/Mountain', 24, 60, 'Initial bounds', 'Captured +Y face',
         'The amber handle moves the top face. The opposite coordinate remains fixed during this gesture.', True)
    pair('Keep outside', 'handles/MountainCaves', 85, 94, 'Inside', 'Outside',
         'Inverting the same six bounds changes the retained region without changing the field revision.', True)
    pair('Docking', 'layout2/floating', 45, 45, 'Floating palette', 'Restored tab',
         'The editor reopened with saved positions, toolbar labels hidden and the same two independent brush banks.',
         True, 'layout2/docked')
    mountain = 'box/Mountain'
    pair('Excavation', mountain, 93, 143, 'Detached rock', 'Internal void',
         'The box cuts through a separate solid. Subtracting a smaller sphere exposes a cavity while the surrounding faces stay capped.')
    pair('Field stroke', mountain, 143, 156, 'Formation bands', 'Continuous paint',
         'A 14 m path applies a purple volume with a 3.5 m radius. The edit is undone before the next cut.')
    pair('Intersection', mountain, 143, 174, 'Box', 'Box and section',
         'The additional X cut intersects the six world-space boundaries. Visible cap surfaces receive field sampling.')
    pair('Cave mouth', 'box/MountainCaves', 45, 109, 'Retain interior', 'Excise foreground',
         'The green contact crosses solid rock on either side of the open cave. The second view uses an inverted box.')
    pair('History', 'sections/stroke', 85, 95, 'Undo', 'Redo',
         'Resident field pages return from 895 to 1,056 with the restored paint transaction.')
    pair('Residency', 'sections/stroke', 107, 123, '128-page limit', 'Recovered',
         'The field atlas refills after restoring its budget. The final pending count is zero.')
    pair('Reload', 'sections/stroke', 123, 125, 'Restored', 'Reopened',
         'The saved scene also includes a terrain edit. Stored samples were verified separately from lighting and mesh differences.',
         second='sections/reopen')
    if (root/'fields/wave11.json').exists():
        for item in json.loads((root/'fields/wave11.json').read_text())['pairs']:
            if item['title'] in ('Grass tint', 'Distribution', 'BC7', 'Persistence'):
                for path in ('a', 'b'):
                    item[path] = 'fields/' + item[path]
                    with Image.open(root/item[path]) as shot_image:
                        shot_image.verify()
                pairs.append(item)
    data = json.dumps(pairs, indent=2)
    html = TEMPLATE.replace('Mountain field study', 'Workspace & spatial inspection').replace('WAVE 11', 'WAVE 11.2')
    html = html.replace('1280 × 720', 'Mountain &amp; MountainCaves').replace('PAIRS_JSON', data)
    html = html.replace('wave11.json', 'gallery.json').replace('Measurement data', 'Frame data')
    html = html.replace('</footer>', ' · <a href="audit.json">Run data</a> · <a href="qualification.md">Qualification</a> · '
                        '<a id="openA" target="_blank">Left original</a> · '
                        '<a id="openB" target="_blank">Right original</a></footer>')
    html = html.replace('slider.value=50;', "el('#openA').href=p.a;el('#openB').href=p.b;slider.value=50;")
    (root/'index.html').write_text(html, encoding='utf8')
    (root/'gallery.json').write_text(data, encoding='utf8')
    if destination:
        # Only the gallery and the original images it references belong in
        # an evaluation. Journals and development profiles stay private.
        destination.mkdir(parents=True, exist_ok=False)
        files = {'index.html', 'audit.json', 'gallery.json', 'qualification.md'}
        files.update(item[key] for item in pairs for key in ('a', 'b'))
        for name in sorted(files):
            source = (root/name).resolve(strict=True)
            relative = source.relative_to(root)
            output = destination / relative
            output.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source, output)
    print(f'Checked {len(pairs)} comparisons')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--copy-to', type=Path, help='Fresh gallery directory in the evaluation stage')
    args = parser.parse_args()
    build(args.root.resolve(), args.copy_to)
