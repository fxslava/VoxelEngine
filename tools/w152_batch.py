"""Run explicitly requested cases serially, retaining failures for the report."""
import sys, traceback
from w152_run import run, slot
from w152_survey import measure
from w152_stats import probe, reports, json

if __name__=='__main__':
    failures=[]
    for case in sys.argv[1:]:
        try:
            run(case)
            folder=reports/case
            if case.startswith('survey-'): measure(folder)
            if case.startswith(('mips-','vista-','coverflight-')):
                (folder/'coverage.json').write_text(json.dumps(probe(folder),indent=2))
        except Exception:
            traceback.print_exc()
            failures.append(case)
    if failures: raise SystemExit('Failed '+', '.join(failures))
