"""Print a Wave 6 Markdown evidence report. Usage: python tools/w6_summary.py BENCH_DIR"""
import argparse
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(head, rows):
    print()
    print("| " + " | ".join(head.split(";")) + " |")
    print("|" + "---|" * (1+head.count(";")))
    for row in rows:
        print("| " + " | ".join(str(c).replace("|",r"\|").replace("\n"," ") for c in row) + " |")
    print()


def fmt(x, factor=1, digits=2):
    return "-" if x is None else f"{x*factor:,.{digits}f}"


def quantiles(q, factor=.001):
    return " / ".join(fmt(q[k],factor) for k in ("p50","p95","p99")) if q else "-"


def limits(path, case, m):
    """Independently verify the fixed warm window from actual frame observations."""
    with (path/"frames.csv").open(newline="",encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    full=m["full"]
    if len(rows)!=full["last"] or any(int(r["frame"])!=i for i,r in enumerate(rows,1)):
        raise ValueError("Missing or discontinuous frame sequence")
    enabled=case!="off"
    tail=0
    covered=False
    later=0
    missing=0
    overflow=0
    for r in rows:
        valid=r["holes"]=="0" and int(r["selected"])>0
        if covered and r["holes"] and int(r["holes"]):
            later+=1
        covered |= valid
        stable=valid and r["same"]=="True" and r["churn"]=="0"
        if enabled:
            material=all(r.get(k) for k in ("active","requested","hits","misses","pending",
                                            "generated","feedback_overflow"))
            if not material:
                missing+=1
                stable=False
            else:
                overflow+=int(r["feedback_overflow"])
                stable=stable and int(r["active"])>0 and int(r["requested"])>0 and (
                    r["hits"]==r["requested"] and r["misses"]==r["pending"]==
                    r["generated"]==r["feedback_overflow"]=="0")
        tail=tail+1 if stable else 0
    if tail!=m["stable_tail"] or (tail>=120 and len(rows)>=180)!=bool(m["converged"]):
        raise ValueError("Convergence disagrees with frame trace")
    if bool(m["warm"])!=m["converged"]:
        raise ValueError("Ambiguous warm report")
    if m["warm"] and (m["warm"]["last"]!=len(rows) or m["warm"]["first"]!=len(rows)-59):
        raise ValueError("Wrong warm measurement interval")
    issues=[]
    if len(rows)<60:
        issues.append("incomplete cold window")
    if not covered:
        issues.append("no coverage")
    if later:
        issues.append(f"{later} hole frames after coverage")
    if full["missing_coverage"]:
        issues.append(f'{full["missing_coverage"]} unknown coverage')
    if missing:
        issues.append(f"{missing} missing material rows")
    if overflow:
        issues.append(f"{overflow:,} overflow events")
    if not m["converged"]:
        issues.append("unconverged")
    if case=="freeze":
        ok=m.get("freeze_verified") and tail>=120 and all(
            int(r["hits"])>0 and r["misses"]==r["generated"]=="0" for r in rows[-80:])
        issues.append("freeze verified" if ok else "freeze FAILED")
    return issues


def comparable(root, arm, m):
    """The control pair must have identical scene, camera, run length and resolution."""
    files=[root/f"{arm}-{case}"/"run.json" for case in ("off","on")]
    if not all(p.is_file() for p in files):
        return False
    a,b=map(read,files)
    return (a["sha256"]==b["sha256"] and a["command"]==b["command"]
            and a["env"]["ISOLITH_MATERIALS"]=="0" and b["env"]["ISOLITH_MATERIALS"]=="1"
            and all(not m[f"{arm}-{c}"]["capture_overhead"] for c in ("off","on")))


def report(root):
    data=read(root/"summary.json")
    errors=dict(data["errors"])
    metrics={}
    status={}
    for key,m in data["metrics"].items():
        if key in errors:
            continue
        try:
            status[key]=limits(root/key,key.split("-",1)[1],m)
            metrics[key]=m
        except (OSError,ValueError,KeyError,TypeError) as e:
            errors[key]=f"Unverified trace. {e}"

    print("# Wave 6 editor measurements\n")
    print(f"{len(metrics)} completed cases. {len(errors)} incomplete or invalid. "
          f"{sum(m['converged'] for m in metrics.values())} reached the fixed warm window. "
          "The cu and dx prefixes identify forced CUDA and DX12 Compute runs.")
    if errors:
        table("Case;Error",errors.items())
    runs=set()
    for k,m in metrics.items():
        run=root/k/"run.json"
        if run.is_file():
            cmd=read(run)["command"]
            if "--headless-size" in cmd:
                i=cmd.index("--headless-size")
                runs.add(f"{cmd[i+1]} x {cmd[i+2]}, {m['full']['last']} frames")
    if runs:
        print("\nRecorded sizes and lengths include "+", ".join(sorted(runs))+".")
    print("\n## Frame cost without captures\n")
    print("Present intervals in ms, reported as p50 / p95 / p99. Cold covers frames 1-60 "
          "of a fresh process, with 59 intervals. Windows and driver caches remain intact.")
    controls=[]
    for arm in ("cu","dx"):
        for case in ("off","on"):
            key=f"{arm}-{case}"
            m=metrics.get(key)
            if not m or m["capture_overhead"]:
                controls.append((key,"UNVERIFIED","-","-"))
                continue
            controls.append((key,quantiles(m["cold"]["frame_us"]) if m["cold"]["last"]==60 else "incomplete",
                             quantiles(m["warm"]["frame_us"]) if m["warm"] else "unconverged",
                             m["stable_tail"]))
        if all(f"{arm}-{c}" in metrics for c in ("on","off")) and comparable(root,arm,metrics):
            def delta(window):
                a,b=(metrics[f"{arm}-{c}"][window] for c in ("off","on"))
                if not a or not b or not a["frame_us"] or not b["frame_us"] or a["last"]<60:
                    return "-"
                return " / ".join(f"{(b['frame_us'][p]-a['frame_us'][p])/1000:+.3f}"
                                  for p in ("p50","p95","p99"))
            controls.append((arm+" on minus off",delta("cold"),delta("warm"),"-"))
    table("Case;Cold ms;Warm ms;Stable tail, frames",controls)
    print("Warm requires 60 consecutive stable frames followed by 60 stable measurement frames at run end "
          "and at least 180 frames total. Every frame must select the same nonempty draw set with zero "
          "holes and churn. Enabled cases also require positive demand, resident bricks, all hits and zero "
          "generation, pending work, misses and feedback overflow. Missing observations break stability.")
    print("\n## Material generation and residency\n")
    print("Decode timing measures positive GPU batches. Throughput divides generated bricks by measured "
          "GPU decode time and excludes scheduling, transfer and shading. A dash means no complete "
          "measurement or no generation. Miss time sums intervals with unsatisfied demand and does "
          "not count pixel-visible fallback.")
    focus=[]
    for arm in ("cu","dx"):
        key=next((k for k in (arm+"-on",arm+"-mid",arm+"-close") if k in metrics),None)
        if key:
            focus.append(key)
    if any(metrics[k]["capture_overhead"] for k in focus):
        print("\nCapture routes below include synchronous image readbacks. Exclude them from control comparisons.")
    if focus:
        rates=[]
        memory=[]
        for key in focus:
            m=metrics[key]
            for label in ("cold","warm","full"):
                r=m[label]
                if not r or "material_frames" not in r:
                    continue
                rates.append((key+" "+label,r["generated_bricks"],quantiles(r["gpu_decode_us"],1),
                              fmt(r["gpu_bricks_s"],1e-6),fmt(r["cache_hit_rate"],100,3),
                              f'{r["miss_frames"]} / {fmt(r["miss_intervals_us"],.001)}',
                              r["pending"]["peak"],fmt(r["traffic_bytes"],2**-20)))
            r=m["full"]
            if "material_frames" in r:
                peak=[fmt(r[c+"_bytes"]["peak"],2**-20) for c in ("latent","decoded","index","scratch")]
                memory.append((key,*peak,r["requested"]["peak"],r["active"]["peak"],
                               fmt((r["active_payload_fraction"] or {}).get("peak"),100)))
        table("Case;New bricks;GPU us p50 / p95 / p99;M bricks/s;Hit %;Miss frames / ms;Peak queue;Traffic MiB",rates)
        print("Full-run component peaks in MiB. Fill is active 1 KiB payload divided by reserved decoded bytes. "
              "These counters exclude total process and adapter memory.")
        table("Case;Latent;Decoded;Index;Scratch;Peak demand;Peak active;Peak fill %",memory)
    else:
        print("\nMaterial timing and memory are UNVERIFIED.")
    peaks=[]
    for arm in ("cu","dx"):
        candidates=[(k,m["full"]) for k,m in metrics.items()
                    if k.startswith(arm+"-") and m["full"].get("active")]
        if candidates:
            k,r=max(candidates,key=lambda pair: pair[1]["active"]["peak"])
            peaks.append((k,r["active"]["peak"],fmt(r["active"]["peak"]/1024),
                          fmt(r["active_payload_fraction"]["peak"],100),r["pending"]["peak"],
                          fmt(r["cache_hit_rate"],100,3),r["miss_frames"]))
    if peaks:
        print("Largest active payload observed on each device path across all completed cases.")
        table("Case;Active bricks;Payload MiB;Fill %;Peak queue;Hit %;Miss frames",peaks)
    print("## Coverage and temporal stability\n")
    print("Require zero hole frames after first coverage and zero stale publications. "
          "The latter needs separate revision tests. Freeze requires 80 final frames with positive hits "
          "and no misses or generation in a converged run. LOD counts refer to geometry regions changing "
          "between finer and coarser selection. Image change compares frame 300 to the last capture.")
    later=[m["full"].get("holes_after_coverage") for m in metrics.values()]
    known=[v for v in later if v is not None]
    if known:
        print(f"\n{sum(known)} hole frames after coverage across {len(known)} cases with measured coverage. "
              "The table also counts initial gaps.")
    cases=[]
    for key,m in metrics.items():
        name=key.split("-",1)[1]
        if not status[key] and name not in ("off","on","mid","close","far","overview","ridge","cut","reopen",
                                           "travel","voxel","height","freeze","detail"):
            continue
        r=m["full"]
        d=m.get("change_since_300")
        cases.append((key,m["stable_tail"],r["hole_frames"],r["lod_transitions"],r["changed_draw_sets"],
                      r.get("miss_frames","-"),
                      f'{d["mae_rgb8"]:.5f} / {d["peak"]}' if d else "-",
                      ", ".join(status[key]) or "converged"))
    if cases:
        table("Case;Stable tail;All hole frames;LOD changes;Draw changes;Miss frames;RGB8 MAE / peak;Observations",cases)
    for arm in ("cu","dx"):
        if arm+"-freeze" not in metrics:
            print(f"\n{arm}-freeze UNVERIFIED.")
    print("\n## Matched captures\n")
    print("Final RGB8 absolute differences include geometry, lighting and capture effects. "
          "The isolated decoder tolerance of two byte levels per channel does not give a screenshot "
          "pass threshold. Inspect seam continuity, excavation, lighting and surface masks separately.")
    pairs=[]
    for key,d in data["comparisons"].items():
        a,b=key.split(" vs ")
        if a not in metrics or b not in metrics:
            continue
        cross=a.startswith("cu-") and b=="dx-"+a[3:]
        if not cross and not (a.endswith("-cut") and b.endswith("-reopen")) and not (
                a.endswith("-mid") and b.split("-",1)[1] in ("gain","freeze","lod5","lod6","lod7")):
            continue
        pairs.append((key,fmt(d["mae_rgb8"],1,5),d["peak"],
                      "yes" if metrics[a]["converged"] and metrics[b]["converged"] else "no"))
    for key,m in metrics.items():
        if d:=m.get("change_since_85"):
            pairs.append((key+" before vs after",fmt(d["mae_rgb8"],1,5),d["peak"],"-"))
    if pairs:
        table("Comparison;MAE;Peak;Both converged",pairs)
    if not any(row[0].startswith("cu-") and " vs dx-" in row[0] for row in pairs):
        print("\nCross-backend images UNVERIFIED.")
    print("\nThis report does not establish release readiness. Geometry regression, device parity, "
          "dense-reference memory efficiency and visual review remain separate gates.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    report(parser.parse_args().folder)
