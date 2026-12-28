"""Translate an ISOLITH_RESOURCE_TRACE snapshot into a live inventory and access ledger.

Use one snapshot per process. Report logical graph traffic separately from bytes in
live native allocations, including inactive ring elements and pooled targets.
"""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import struct

FORMATS = {
    0: ("BUFFER", 1), 2: ("R32G32B32A32_FLOAT", 16), 10: ("R16G16B16A16_FLOAT", 8),
    16: ("R32G32_FLOAT", 8), 26: ("R11G11B10_FLOAT", 4), 28: ("R8G8B8A8_UNORM", 4),
    29: ("R8G8B8A8_UNORM_SRGB", 4), 34: ("R16G16_FLOAT", 4), 39: ("R32_TYPELESS", 4),
    40: ("D32_FLOAT", 4), 41: ("R32_FLOAT", 4), 42: ("R32_UINT", 4), 49: ("R8G8_UNORM", 2),
    54: ("R16_FLOAT", 2), 56: ("R16_UNORM", 2), 61: ("R8_UNORM", 1), 87: ("B8G8R8A8_UNORM", 4),
}
# These bypass rgBuilder, often with indirect, partial, conditional or ring-buffer
# accesses. Their presence identifies capacity, not a byte count per invocation.
MANUAL = {
    "Sun cascades": ("sun clear and casters", "probe trace, lighting and shafts"),
    "Probe cells": ("surface clear and capture", "probe trace, gather and atmosphere"),
    "Probe atlas": ("probe trace", "probe trace, classification and lighting"),
    "Probe table": ("CPU schedule", "probe trace, classification and lighting"),
    "Probe jobs": ("CPU schedule", "probe trace"),
    "Probe classification": ("classification", "copy"),
    "Probe readback": ("copy", "CPU stats"),
    "Swap chain": ("editor clear and ImGui", "present and optional capture"),
    "EditorSceneTarget": ("tonemap", "ImGui and optional capture"),
    "Dynamic constants": ("CPU", "graphics and compute root CBVs or SRVs"),
    "Asset staging": ("CPU", "asset copy"),
    "Material pool": ("decode", "lighting and probe trace"),
    "Material table": ("copy", "lighting and probe trace"),
    "Material f.feedback": ("feedback copy", "CPU residency"),
    "Material f.table": ("CPU", "copy"),
    "Material f.jobs": ("CPU", "decode"),
    "Material f.staging": ("CPU", "copy"),
    "Material f.time": ("resolve", "CPU"),
    "Material latent": ("copy", "decode"),
    "Material dump": ("copy", "CPU"),
    "Density with positive halo": ("generate", "MC count, emit and caps"),
    "Density upload": ("CPU", "generate"),
    "Mesh pages": ("CPU", "MC"),
    "Mesh diagnostics": ("copy", "CPU"),
    "Mesh handle table": ("MC compact", "MC compact, copy and emit"),
    "MC scan": ("MC count, scan and caps", "MC compact and emit"),
    "Mesh counters": ("MC", "copy"),
    "Indirect MC draws": ("MC", "indirect raster, shadows, surface capture"),
    "Compacted MC vertices": ("MC emit and relocation", "survivor copy, raster, shadows and surface capture"),
    "Geometry timestamps and slices": ("resolve and copy", "CPU"),
    "Indirect proof": ("copy", "CPU"),
    "PageIdReadback_": ("feedback copy", "CPU Vista"),
    "PageIdTileReadback_": ("feedback copy", "CPU diagnostics"),
    "Grant feedback": ("resolve", "CPU"),
    "EditorThumbnail": ("thumbnail", "ImGui"),
    "EditorThumbnailDepth": ("thumbnail", "depth test"),
}


def uses(label, heap):
    if label in MANUAL:
        return MANUAL[label]
    if label.endswith("timestamps"):
        return "resolve", "CPU"
    for prefix in ("PageIdReadback_", "PageIdTileReadback_"):
        if label.startswith(prefix):
            return MANUAL[prefix]
    if label in ("Authoring", "Collision", "Brush", "Terrain sampler", "Offline bake", "Brush mask"):
        if heap == "readback":
            return label + " copy", "CPU"
        if heap == "upload":
            return "CPU", label
        return label, label + " or copy"
    return "", ""


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def depth_test():
    # Isolate D32 quantization, giving the inverse projection exact coefficients.
    # This intentionally excludes all matrix multiplication and FP32 shader error.
    n, f = .1, 5000.
    a, b = f / (f-n), f*n / (f-n)
    f32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
    for distance in (1, 10, 100, 500, 1000, 2500, 4000):
        z = f32(a-b/distance)
        index = struct.unpack("<I", struct.pack("<f", z))[0]
        nxt = struct.unpack("<f", struct.pack("<I", index+1))[0]
        restored = b / (a-z)
        yield dict(distance_m=distance, d32=z, restored_m=restored,
                   error_m=abs(distance-restored), next_code_spacing_m=b/(a-nxt)-restored)


def inventory(path):
    if path.suffix.lower() != ".tsv":
        raise ValueError("Provide the original .tsv snapshot")
    bindings, live, edges = defaultdict(list), {}, defaultdict(list)
    frame = None
    for line in path.read_text(encoding="utf-8").splitlines():
        kind, *data = line.split("\t")
        if kind == "resource":
            key, name, *numbers = data
            w, h, layers, mips, fmt, samples, physical, heap, created, managed = map(int, numbers)
            label, bpp = FORMATS.get(fmt, (f"DXGI_{fmt}", 0))
            texels = sum(max(1, w >> i) * max(1, h >> i) for i in range(mips)) * layers * samples
            live[key] = dict(id=key, native=name, width_or_bytes=w, height=h, layers=layers,
                             mips=mips, samples=samples, format=label, bytes_per_texel=bpp if fmt else "",
                             payload_bytes=texels*bpp, allocation_bytes=physical,
                             source="D3D12MA" if managed else "GetResourceAllocationInfo",
                             heap={1: "default", 2: "upload", 3: "readback", 4: "custom"}.get(heap, "external"),
                             created_after_graph=created)
        elif kind == "binding":
            key, name, imported = data
            lifetime = "history" if name.startswith(("EyeState", "TAA_History_")) else (
                "imported" if int(imported) else "transient")
            bindings[key].append((name, lifetime))
        elif kind == "edge":
            name, number, stage, role = data
            edges[name].append((int(number), stage, role))
        elif kind == "graph":
            frame = int(data[0])
        else:
            raise ValueError(f"Unknown record {kind}")
    if not frame or not edges or not bindings or not set(bindings).issubset(live):
        raise ValueError(f"Incomplete graph or untracked bindings {set(bindings)-set(live)}")
    dimensions = {name: (live[key]["width_or_bytes"], live[key]["height"])
                  for key, names in bindings.items() for name, _ in names}
    rows, ledger = [], []
    for key, r in sorted(live.items(), key=lambda item: (item[1]["native"], item[0])):
        labels = bindings.get(key, [])
        writers, readers = uses(r["native"], r["heap"])
        active = []
        weighted = 0
        for label, _ in labels:
            for i, stage, role in edges[label]:
                active.append((i, stage, role))
                amount, rule = r["payload_bytes"], "one payload"
                if role in ("transitionSRV", "present"):
                    amount, rule = 0, "transition only"
                elif stage == "PageId_Feedback" and label == "GBuffer_WorldPos":
                    w, h = dimensions[label]
                    amount, rule = ((w+7)//8)*((h+7)//8)*16, "one sample per 8x8, excluding optional raster proof"
                elif stage == "LuminanceHistogram" and label == "SceneColor":
                    w, h = dimensions[label]
                    amount, rule = ((w+3)//4)*((h+3)//4)*8, "one HDR sample per 4x4"
                elif stage == "Lighting_Pass" and label == "GBuffer_Velocity":
                    amount, rule = 0, "velocity diagnostic only"
                elif stage.startswith("CineBloom") and role == "readCS":
                    w, h = dimensions[stage]
                    fine = label.startswith("CineBloomDown") and stage.startswith("CineBloomUp") and label[13:] == stage[11:]
                    taps = 13 if stage.startswith("CineBloomDown") else 1 if fine else 9
                    amount, rule = w*h*taps*8, f"{taps} HDR sample returns per output"
                elif stage == "TAA_Pass" and label == "SceneColor":
                    amount, rule = 9*amount, "9 taps assuming valid history"
                elif stage == "CineAO" and role == "readCS":
                    w, h = dimensions[stage]
                    amount = w*h*(18 if label == "CineHorizon" else 40)
                    rule = "covered pixel, full 3x3 and separate center depth and normal"
                weighted += amount
                ledger.append(dict(order=i, stage=stage, role=role, resource=label, bytes_model=amount, assumption=rule))
        reads = [stage for _, stage, role in active if role.startswith("read")]
        writes = [stage for _, stage, role in active if role.startswith("write")]
        rows.append(dict(**r, graph="|".join(name for name, _ in labels),
                         lifetime="|".join(scope for _, scope in labels) or "outside active graph",
                         first=min((i for i, _, _ in active), default=""),
                         last=max((i for i, _, _ in active), default=""),
                         graph_writers="|".join(writes), graph_readers="|".join(reads),
                         manual_writers=writers, manual_readers=readers,
                         graph_bytes_model=weighted))
    save(path.with_suffix(".csv"), rows)
    save(path.with_suffix(".passes.csv"), sorted(ledger, key=lambda x: x["order"]))
    save(path.with_suffix(".depth.csv"), list(depth_test()))
    transients = [r for r in rows if r["lifetime"] == "transient"]
    peak = max(sum(r["allocation_bytes"] for r in transients if r["first"] and r["first"] <= i <= r["last"])
               for i in {e["order"] for e in ledger})
    summary = dict(graph_number=frame, tracked_count=len(rows),
                   tracked_bytes=sum(r["allocation_bytes"] for r in rows),
                   graph_bytes=sum(r["allocation_bytes"] for r in rows if r["graph"]),
                   transient_bytes=sum(r["allocation_bytes"] for r in transients),
                   transient_simultaneous_bytes=peak,
                   logical_graph_bytes_per_frame=sum(r["graph_bytes_model"] for r in rows),
                   unknown_formats=sorted({r["format"] for r in rows if not r["payload_bytes"]}))
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, nargs="+")
    for p in parser.parse_args().snapshot:
        print(p, inventory(p))
