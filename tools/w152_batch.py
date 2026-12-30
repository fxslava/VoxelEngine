"""Run explicitly requested cases serially, retaining failures for the report."""
import sys, traceback
from PIL import Image
from w152_run import run, slot
from w152_survey import measure, DENSITIES
from w152_stats import probe, reports, json

if __name__=='__main__':
    failures=[]
    for case in sys.argv[1:]:
        try:
            run(case)
            folder=reports/case
            if 'visual' in case:
                outputs=list(folder.glob('frame-*.png'))
                if not outputs: raise ValueError('No frames')
                for file in outputs:
                    with Image.open(file) as image: image.verify()
                with Image.open(outputs[-1]) as image: image.load()
            if case.startswith('survey-'): measure(folder)
            if case.startswith(('vertical-', 'raking-')):
                for density in DENSITIES: measure(folder,'x'+str(density))
            if case.startswith(('mips-','vista-','coverflight-')):
                (folder/'coverage.json').write_text(json.dumps(probe(folder),indent=2))
        except Exception:
            traceback.print_exc()
            failures.append(case)
    if failures: raise SystemExit('Failed '+', '.join(failures))
