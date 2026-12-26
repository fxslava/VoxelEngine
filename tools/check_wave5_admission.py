"""Locate control/edit divergence and look for admissions outside the camera closure."""
from collections import Counter
import csv
from itertools import product, zip_longest
import json
from pathlib import Path
import sys
from compare_wave5 import snapshots, FIELDS


def closure(keys, cuda):
    if not cuda:
        return set(keys)
    # Mirror visitDensityHalo and parentKeyOf. Include all positive corner
    # owners and the negative gradient faces. Unoccupied neighbors may be absent.
    offsets = [*product(range(2),repeat=3), (-1,0,0), (0,-1,0), (0,0,-1)]
    pages = {(l,x+a,y+b,z+c) for l,x,y,z in keys for a,b,c in offsets
             if min(x+a,y+b,z+c) >= 0}
    for l,x,y,z in tuple(pages):
        while l<10:
            l,x,y,z = l+1,x//2,y//2,z//2
            if (l,x,y,z) in pages:
                break
            pages.add((l,x,y,z))
    return pages


def check(root,backend):
    cuda = backend == "cu"
    traces = [snapshots(root/f"{backend}-decisions-{case}"/"events.csv",cuda) for case in ("control","voxel")]
    failures = Counter()
    rows, differences, outside = [], {}, []
    trailing = Counter()
    for frame, pair in enumerate(zip_longest(*traces),1):
        # Only the first 300 camera inputs are paired. Keep and validate
        # any extra Presents while the asynchronous save or commit drains.
        if frame > 300:
            for arm,item in zip(("control","edit"),pair):
                if item:
                    trailing[arm] += 1
                    failures.update(item[2])
            continue
        row = dict(present=frame)
        if any(s is None or s[0] is None for s in pair):
            raise ValueError(f"{backend} incomplete pair {frame}")
        for arm,(sets,stats,errors) in zip(("control","edit"),pair):
            failures.update(errors)
            grants = set(sets["allocation"])
            extra = grants - sets["need"].keys()
            unmatched = extra - closure(sets["need"],cuda) if extra else set()
            row[arm+"_grants"] = len(grants)
            row[arm+"_dependencies"] = len(extra)-len(unmatched)
            row[arm+"_unexplained"] = len(unmatched)
            if unmatched:
                outside.append(dict(present=frame, arm=arm, keys=sorted(unmatched)))
        for f in FIELDS:
            # Compare identities here. A changed revision of a retained page
            # is expected in the edit replay.
            a,b = (set(s[0][f]) for s in pair)
            row[f] = len(a^b)
            if a!=b and f not in differences:
                differences[f] = dict(present=frame,control_only=sorted(a-b),edit_only=sorted(b-a))
        rows.append(row)
    if len(rows)<300:
        raise ValueError("Incomplete run")
    with (root/f"{backend}-admissions.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report=dict(paired=len(rows),trailing=trailing,errors=failures,first=differences,outside=outside,
                counts={field:sum(r[field] for r in rows) for field in rows[0] if field!="present"})
    (root/f"{backend}-admissions.json").write_text(json.dumps(report,indent=2))
    print(backend,report["counts"],"errors",failures,"outside",len(outside))
    return not failures and not outside


if __name__=="__main__":
    results=[check(Path(sys.argv[1]),b) for b in ("dx","cu")]
    sys.exit(0 if all(results) else 1)
