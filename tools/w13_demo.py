"""Run in the integration checkout under the adapter lock."""
import argparse
from pathlib import Path
from w9_run import run
from w13_pages import EYE

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    base = args.out.resolve()
    runtime = Path('out/dev/src/editor').resolve()
    scene = base/'saved.scene'
    prefs = base/'prefs'
    if not run(runtime,base/'session','assets/scenes/Mountain.scene',650,EYE,
               save=scene,save_frame=440,shots=True,trace=True,section_input='materials',prefs=prefs):
        raise SystemExit(1)
    if not run(runtime,base/'reopened',scene,210,EYE,shots=True,trace=True,section_input='reopen',prefs=prefs):
        raise SystemExit(1)
