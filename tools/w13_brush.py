"""Focused editor replays. Invoke from a resolved checkout under the adapter lock."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
from w9_run import run

def check(ok, text):
    if not ok:
        raise RuntimeError(text)

def exercise(runtime, out, case):
    prefs = out/'prefs'
    prefs.mkdir(parents=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(APPDATA=str(prefs), LOCALAPPDATA=str(prefs), ISOLITH_ASSET_MAP=str(runtime/'assets.tsv'),
               ISOLITH_ADAPTIVE='1', ISOLITH_VSYNC='0', ISOLITH_DRED='1',
               ISOLITH_ALPHA_WORLD=os.getenv('ISOLITH_ALPHA_WORLD','0'))
    args = [runtime/'EditorDx12.exe', '--no-splash', '--scene', 'assets/scenes/Canyon.scene']
    if case=='shortcuts':
        args += ['--initial-camera',0,556,-48,.55,54,'--exercise-shortcuts']
    else:
        args += ['--headless-camera',0,544,-28,'--headless-pitch',.55,'--headless-pivot',30,
                 '--headless-size',960,540,'--exercise-clay',4,10,'--sculpt-start',55,
                 '--clay-cut','--exit-after-frame',225]
        if case=='held':
            args += ['--stationary-sculpt']
            env['ISOLITH_VALIDATE_BRUSHES']='1'
    args += ['--capture-dir',out]
    args=list(map(str,args))
    (out/'args.json').write_text(json.dumps(args,indent=2))
    print('Running',out,flush=True)
    with (out/'console.log').open('wb') as log:
        proc=subprocess.run(args,cwd=runtime,env=env,stdout=log,stderr=log,timeout=300)
    shutil.copyfile(runtime/'logs/engine.log',out/'engine.log')
    text=(out/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    check(proc.returncode==0 and '[error]' not in text and 'Frame limit reached' in text, str(out))
    if case=='shortcuts':
        check(text.count('[ShortcutReplay]')==7 and 'event=cancel' in text and '[SculptCommit]' not in text,
              'Shortcut replay did not release its gesture')
    else:
        check('inverted=true' in text and 'reason=commit' in text, 'Missing committed cut')

def check_brush(rows):
    def val(n,k):
        return float(rows[n][k])
    check(all(val(n,'adjusting') for n in (41,51,61,71)), 'Modal input lost')
    check(val(45,'radius')>val(35,'radius') and val(55,'strength')<val(45,'strength')
          and val(65,'hardness')<val(55,'hardness'), 'F / Shift F / Ctrl F')
    check(val(74,'radius')==val(65,'radius')<val(77,'radius')<val(85,'radius'),
          'Escape, bracket or radius wheel')
    check(val(77,'strength')>val(81,'strength')<val(88,'strength'), 'Strength steps')
    check(val(92,'operation')==2 and val(94,'stroke') and not val(99,'stroke'),
          'Contextual Add or Escape')
    check(val(117,'stroke') and not val(131,'stroke'), 'Incomplete field stroke')
    check(all(val(a,'revision')<val(b,'revision') for a,b in
              ((111,132),(132,138),(138,144),(144,150),(150,156))), 'Field history lost')
    check(val(94,'paint') and val(95,'paint'), 'Move stole a stroke')
    for n,op in [(161,7),(166,120),(171,896),(218,7),(223,120),(228,896)]:
        check(val(n,'mode')==1 and val(n,'operationId')==op, f'Transform at {n}')
    for n in (176,186,213,238):
        check(val(n,'mode')==0, f'Selection at {n}')
    if 'paint_enabled' in rows[92]:
        target=rows[92]['paint_target']
        check(target!='0','Missing paint target')
        check(all(val(n,'paint_enabled') and rows[n]['paint_target']==target for n in range(92,258)),
              'Object mode or sculpt activation discarded the independent paint target')
        for n in (181,186,233,238,243,248):
            check(val(n,'sculpt_enabled') and val(n,'sculpt') and not val(n,'paint'),
                  f'Expected both brushes and a single sculpt writer at {n}')
        for n in (200,255):
            check(not val(n,'sculpt_enabled') and val(n,'paint'),f'Missing paint restoration at {n}')
        check(not val(260,'paint_enabled') and val(263,'paint_enabled'), 'P toggle')
        for begin,end in ((37,43),(47,53),(57,63),(67,72)):
            samples=[tuple(val(n,'anchor_'+axis) for axis in 'xyz') for n in range(begin,end)
                     if val(n,'adjusting') and val(n,'anchor_valid')]
            check(len(samples)>=2 and len(set(samples))==1, f'Moving or missing world anchor at {begin}')
    else:
        for n in (181,200,233):
            check(val(n,'paint') and val(n,'field')==val(92,'field'), f'Restore paint at {n}')
        check(val(255,'sculpt'), 'Restore sculpt')
    for n in (181,200,233):
        check(val(n,'radius')==val(92,'radius') and val(n,'operation')==2, f'Paint settings lost at {n}')
    check(all(val(n,'paint') for n in range(189,200)), 'Camera keys changed mode')
    check(val(200,'yaw')!=val(188,'yaw') and val(200,'x')!=val(188,'x'), 'No flight')
    if 'visualization' in rows[210]:
        for n in range(210,257):
            painting=bool(val(n,'paint'))
            check(val(n,'section') and val(n,'view')==(0 if painting else 3)
                  and val(n,'visualization')==int(painting),
                  f'Mask overlay or restored inspection lost at {n}')
    else:
        check(all(val(n,'section') and val(n,'view')==3 for n in range(210,257)),
              'Mode reset inspection or visualization')
    check(val(243,'sculpt') and val(248,'mode')==1, 'Toolbar sculpt and move')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('cases',nargs='+',choices=['held','moving','shortcuts','workspace','section','box','brush'])
    args=parser.parse_args()
    runtime=Path('out/dev/src/editor').resolve()
    for case in args.cases:
        out=args.out.resolve()/case
        if case in ('held','moving','shortcuts'):
            exercise(runtime,out,case)
            continue
        pose=[0,69.94,-30,.30,6]
        frames={'workspace':165, 'brush':264}.get(case,142)
        check(run(runtime,out,'assets/scenes/Mountain.scene',frames,pose,
                  section_input=case,shots=True), str(out))
        with (out/'input.csv').open() as f:
            rows={int(r['frame']):r for r in csv.DictReader(f)}
        if case=='workspace':
            check(all(rows[n][k]=='1' for n,k in [(36,'sculpt'),(57,'paint'),(84,'sculpt'),(103,'section')]),
                  'Reopen failed')
            check(all(r['sculpt']!=r['paint'] for n,r in rows.items() if n>110),'Expected exactly one stroke writer')
            check(sum(rows[n]['sculpt']!=rows[n-1]['sculpt'] for n in range(112,160))>=14,
                  'Repeated palette selection lost')
        elif case=='brush':
            check_brush(rows)
        elif case=='section':
            check(any(r['stroke']=='1' for r in rows.values()),'No routed section stroke')
        elif case=='box':
            check(any(r['captured']=='1' for r in rows.values()),'No routed box input')
        print('Passed',case,flush=True)
if __name__=='__main__':
    main()
