"""Focused release checks. Invoke only from the slot publisher under the adapter lock."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from analyze_vg_allocator import analyze
from distribution import check, read, sha, write


def verify(package, scene, preset):
    sculpt = preset == 'Sculpt'
    stride, allocator = (60, 0) if preset == 'Control' else (24, 2)
    folder = package/'checks'/preset
    folder.mkdir(parents=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith('ISOLITH_')}
    env.update(APPDATA=str(folder/'profile'), LOCALAPPDATA=str(folder/'profile'))
    frames = 180 if sculpt else 35
    launcher = 'LaunchCanyon' if sculpt else preset
    args = [os.environ['COMSPEC'], '/d', '/c', launcher+'.cmd', '--no-splash', '--headless-size',
            '1280', '720', '--exit-after-frame', str(frames), '--profile-dump', 'checks/'+preset+'/times.csv']
    if sculpt:
        # Exercise the actual editor defaults with profiling enabled, without preset overrides.
        env.update(ISOLITH_VG_TRACE=str(folder/'compute.csv'), ISOLITH_RASTER_TRACE=str(folder/'lod.csv'),
                   ISOLITH_TRACE_INPUT='1', ISOLITH_PROFILE='integrated')
        args.extend(['--headless-camera','0','544','-28','--headless-pitch','0.55','--headless-pivot','30',
                     '--exercise-sculpt-live','height','--sculpt-start','55','--stationary-sculpt',
                     '--capture-dir','checks/Sculpt'])
    with (folder/'console.log').open('wb') as console:
        result = subprocess.run(args,cwd=package,env=env,stdout=console,stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW,timeout=240)
    shutil.copyfile(package/'logs/engine.log',folder/'engine.log')
    log = (folder/'engine.log').read_text(encoding='utf-8-sig',errors='replace')
    check(result.returncode == 0 and (folder/'times.csv').stat().st_size>0, folder)
    check(not re.search(r'\[(critical|error)\]|device removed|ok=false',log,re.I), folder)
    markers = ['DX12 Compute |','profile=integrated','1280x720',scene+'.scene','[CSM] receiver plane=true',
               'DX12 grants | scratch 32 frame 32 camera 24 refresh 8 sculpt 8 target 0 us',
               f'DX12 terrain stride {stride} bytes | equal detail true | allocator {allocator} | headroom 0/8',
               'DX12 editor finished with status 0']
    # The editor drains outstanding terrain commits before honoring the frame limit.
    finished = re.search(r'Frame limit reached \((\d+)\)',log)
    check(finished and int(finished[1])>=frames, ('Premature shutdown',folder))
    actual = int(finished[1])
    if scene=='MountainCaves':
        markers += ['generation 288 ','Mountain.w6f','[Materials] Decoded atlas 65536 KiB']
    for marker in markers:
        check(marker in log, (folder,marker))
    draws = re.findall(r'GPU (\d+) \| pages \d+ vertices \d+ drawn ([1-9]\d*) in [1-9]\d* draws overflow 0',log)
    check(draws and int(draws[-1][0])>=actual-5, ('Missing terrain draw',folder))
    summary = dict(preset=preset, launcher=launcher, requested=frames, frames=actual, stride=stride, allocator=allocator,
                   drawnVertices=int(draws[-1][1]), logSHA256=sha(folder/'engine.log'))
    if sculpt:
        previews = re.findall(r'\[SculptPreview\] mode=height revision=(\d+).*? fine=[1-9]\d*',log)
        check(previews and re.search(r'Height stroke committed \| [1-9]\d* fine pages',log), folder)
        with (folder/'lod.csv').open() as f:
            samples=list(csv.DictReader(f))
        check(any(int(r['frame'])>165 and int(r['terrain'])>0 for r in samples), 'No terrain after release')
        with (folder/'compute.csv.pages.csv').open() as f:
            visible=max(int(r['revision']) for r in csv.DictReader(f)
                        if int(r['frame'])>165 and int(r['draw'])>0)
        check(visible>=int(previews[-1]), ('Stale geometry',visible,previews[-1]))
        analyze(folder/'compute.csv',folder)
        summary.update(previews=len(previews),lastPreview=int(previews[-1]),drawRevision=visible,
                       rasterSamples=len(samples))
    write(folder/'result.json',summary)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package',type=Path)
    parser.add_argument('scene',choices=['Canyon','MountainCaves'])
    args=parser.parse_args()
    root,scene = args.package.resolve(),args.scene
    presets = ['Control','Evaluate']
    if scene=='Canyon':
        presets.append('Sculpt')
    print(json.dumps(dict(scene=scene,build=read(root/'config/build.json'),
                          checks=[verify(root,scene,p) for p in presets])))
