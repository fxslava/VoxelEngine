"""Make an offline wipe gallery and verify the corresponding DX12 replay receipts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

from PIL import Image, ImageChops, ImageStat


def analyze(root):
    def shot(run, frame):
        return f'{run}/Mountain/frame-{frame}.png'

    def receipt(run):
        path = root / run / 'Mountain' / 'run.json'
        data = json.loads(path.read_text())
        if not data['ok'] or data['exitCode'] or data['errors']:
            raise ValueError(path)
        return data

    def rows(run, name):
        with (root / run / 'Mountain' / name).open(encoding='utf-8-sig') as file:
            return list(csv.DictReader(file))

    pairs = []
    def compare(title, left, right, a, b, note):
        before, after = Image.open(root / a).convert('RGB'), Image.open(root / b).convert('RGB')
        diff = ImageStat.Stat(ImageChops.difference(before, after))
        pairs.append(dict(title=title, left=left, right=right, a=a, b=b, note=note,
                          mae=round(statistics.mean(diff.mean), 4)))

    def check_equal(*paths):
        if len({hashlib.sha256((root / p).read_bytes()).digest() for p in paths}) != 1:
            raise ValueError('Lossless replay mismatch ' + str(paths))

    runs = {run: receipt(run) for run in ('cut', 'regional', 'formats', 'empty', 'disabled', 'section')}
    check_equal(*(shot('cut', frame) for frame in (43, 65, 201)))
    compare('Excavation', 'Intact surface', 'Excavated', shot('cut', 93), shot('cut', 162),
            'One subtractive geometry dab exposes the painted contact and the turquoise inclusion.')
    compare('Mineral vein', 'Undo', 'Redo', shot('cut', 55), shot('cut', 65),
            'The same section at Z 19.53 m. Redo and cache restoration reproduce the initial PNG byte for byte.')
    compare('Field meaning', 'Rock color', 'Mineral weight', shot('cut', 43), shot('cut', 76),
            'Linear color and a scalar weight share the same world coordinates on independent grids.')
    compare('Grass tint', 'Source tint', 'Painted tint', shot('regional', 55), shot('regional', 101),
            'The tint edit updates cached blade colors without regenerating geometry.')
    compare('Distribution', 'Suppressed', 'Undo', shot('regional', 119), shot('regional', 160),
            'Painted density overrides the original vegetation mask within the brush footprint.')
    for label, ref, a, b in [('BC7', 'RGBA8', 26, 38), ('BC1', 'RGBA8', 50, 38),
                             ('R8', 'R16', 74, 62), ('BC4', 'R16', 86, 62), ('BC5', 'RG', 97, 107)]:
        compare(label, ref, label, shot('formats', b), shot('formats', a),
                'Same authored values, independently uploaded. Error includes the background. BC1 uses binary coverage.')
    if (root / 'snapshot-final/Mountain/reopen/run.json').is_file():
        for path in ('snapshot-final/Mountain', 'snapshot-final/Mountain/reopen'):
            if not json.loads((root / path / 'run.json').read_text())['ok']:
                raise ValueError(path)
        before = shot('snapshot-final', 48)
        after = 'snapshot-final/Mountain/reopen/frame-48.png'
        check_equal(before, after)
        compare('Persistence', 'Before save', 'Reopened', before, after,
                'A separate editor process opens the standalone Mountain snapshot with the same camera.')
    stats = {run: data['events']['GPU frame'] for run, data in runs.items()}
    for run in ('empty','disabled','section'):
        events = rows(run,'timeline.csv')
        for label in ('Field sampling','Field publication'):
            us = [int(e['end_us'])-int(e['begin_us']) for e in events if e['name']==label]
            if run != 'section' and us:
                raise ValueError(f'Unexpected work in {run}')
            if us:
                stats[run][label] = dict(count=len(us), median_us=statistics.median(us), max_us=max(us))
    fields = rows('section', 'fields.csv')
    if not fields or int(fields[-1]['pending']):
        raise ValueError('Incomplete stream')
    stats['residency'] = dict(fields[-1], total_encode_us=sum(int(f['read_encode_us']) for f in fields))
    stats['evictions'] = max(int(f['evictions']) for f in rows('cut','fields.csv'))
    grass = {int(r['frame']):r for r in rows('regional','grass.csv')}
    stats['grass'] = {i:{k:int(grass[i][k]) for k in ('s1','s2','s16','s17','s18','s27','draw0')}
                      for i in (55,56,102,120)}
    if (not stats['evictions'] or any(stats['grass'][56][k] for k in ('s1','s16','s17','s18'))
            or not stats['grass'][56]['s27'] or not 0 < stats['grass'][102]['s1'] < 1024):
        raise ValueError('Missing regional invalidation or eviction')
    (root/'wave11.json').write_text(json.dumps(dict(metrics=stats, pairs=pairs), indent=2))
    (root/'index.html').write_text(TEMPLATE.replace('PAIRS_JSON', json.dumps(pairs)), encoding='utf8')
    print(json.dumps(stats,indent=2))


TEMPLATE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ISOLITH • Mountain field study</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1300px;padding:3vw;background:#101517;color:#edf0e9;font:16px/1.5 system-ui}
header{display:flex;align-items:end;justify-content:space-between;gap:12px;flex-wrap:wrap}
small,footer,aside{color:#97b1b5}small{letter-spacing:2px;font:13px monospace}h1{font-size:clamp(24px,4vw,47px);letter-spacing:-.04em;margin:4px 0}
nav{display:flex;flex-wrap:wrap;gap:6px;margin:20px 0}button,a{color:inherit}button{border:1px solid #354145;border-radius:4px;background:#1a2226;padding:8px 13px;cursor:pointer;font:inherit;font-size:14px}
button[aria-pressed=true]{background:#82dec9;color:#09221d;border-color:transparent}
figure{margin:0;position:relative;aspect-ratio:16/9;overflow:hidden;background:#050707;--x:50%}
img{position:absolute;width:100%;height:100%;object-fit:contain}#left{clip-path:inset(0 calc(100% - var(--x)) 0 0)}
figure:after{content:'';position:absolute;top:0;bottom:0;left:var(--x);width:2px;background:#c4f9ea;pointer-events:none}
input{position:absolute;inset:0;width:100%;height:100%;margin:0;opacity:0;cursor:ew-resize}
figure:focus-within{outline:2px solid #82dec9}b{position:absolute;top:14px;padding:6px 12px;background:#0b141be0;font-size:14px;border-radius:4px;pointer-events:none}
#l{left:14px}#r{right:14px}section{display:flex;justify-content:space-between;gap:12px;align-items:baseline;flex-wrap:wrap}
p{max-width:78ch}footer{margin-top:14px;border-top:1px solid #344246;padding-top:16px;font-size:14px}
</style>
<header><div><small>ISOLITH &nbsp; / &nbsp; WAVE 11</small><h1>Mountain field study</h1></div>
<aside>Intel UHD 630 &nbsp; · &nbsp; DX12 Release &nbsp; · &nbsp; 1280 × 720</aside></header>
<nav aria-label="Comparisons"></nav>
<figure><img id="right" alt=""><img id="left" alt=""><b id="l"></b><b id="r"></b>
<input type="range" min="0" max="100" value="50" aria-label="Reveal left image"></figure>
<section><p id="note"></p><aside id="metric"></aside></section>
<footer>Drag across the image or use the arrow keys to compare. &nbsp; <a href="wave11.json">Measurement data</a></footer>
<script>
const pairs=PAIRS_JSON, el=s=>document.querySelector(s), slider=el('input');
slider.oninput=()=>el('figure').style.setProperty('--x',slider.value+'%');
for(const p of pairs){
 const b=document.createElement('button');b.textContent=p.title;
 b.onclick=()=>{
  for(const other of document.querySelectorAll('button'))other.setAttribute('aria-pressed',String(other===b));
  el('#left').src=p.a;el('#right').src=p.b;el('#left').alt=el('#l').textContent=p.left;el('#right').alt=el('#r').textContent=p.right;
  el('#note').textContent=p.note;el('#metric').textContent='Mean absolute RGB difference  '+p.mae+' / 255';
  slider.value=50;slider.oninput();
 };el('nav').append(b);
}
el('button').click();
</script></html>"""

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('reports', type=Path)
    analyze(parser.parse_args().reports)
