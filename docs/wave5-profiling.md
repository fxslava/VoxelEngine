# Wave 5 GPU timeline methodology and diagnostic captures

## Source and alignment

The recorder uses Nsight Systems with `--sample=none --trace=dx12,cuda --dx12-wait-calls=true --export=sqlite`. The two editor processes run serially on the RTX 5070. Keep each exported `cap.sqlite`, `events.csv`, `args.json`, engine log and referenced scene together with the original capture. The trace reader opens SQLite read-only. No absolute host clock, machine path, process identifier or pointer is included in the chart.

Use Python 3.11+ and Node 22+ from the integration root. Pass the parent of the two `{cu,dx}-nsys-<route>` folders and a fresh destination. These commands reproduce the intermediate, pre-pacing captures.

```powershell
$w = 'artifacts/ISOLITH/Wave5'
python -B tools/wave5_gantt.py "$w/traces" "$w/pre-pacing" travel --check
python -B tools/wave5_gantt.py "$w/sculpt-traces" "$w/pre-pacing" height --check
```

The charts adapt the Blackwell Wave 13 template to editor workloads. Each route produces one offline HTML, a summary JSON and one CSV per backend. Durations in CSV are integer nanoseconds. H2D and D2H are CUDA transfer bytes. DX12 queue workloads aggregate commands, so their CSV transfer counters are unavailable placeholders and the chart uses a dash. Counts of Dispatch, Map and CopyBufferRegion describe selected API activity on the Present thread. Nested calls inside inclusive API intervals are omitted.

The reader checks the captured camera arguments, scene JSON, frame limit, 960 × 540 target and GPU model. Startup can produce thousands of splash Presents. The last N DXGI calls correspond to N editor `presentBegin` events. The reader fits a constant clock offset and rejects an absolute alignment residual over 0.5 ms. Only the requested frames enter the comparison. The first editor DXGI return is the opening boundary. The 390-frame route has 389 measured intervals and the 300-frame route has 299. Additional frames while a commit drains are reported separately. An editor `present` record can follow its DXGI return by a complete fence wait. The two interval distributions answer different questions.

## Schedule and bounds

The timeline partitions consecutive Present intervals into windows of up to five. Frame selection fits one interval within its window. Queue work crossing a window edge is clipped and transfer bytes are counted once at the start. The model respects measured host API order, same-stream nonoverlapping physical order and correlated submissions. If a workload starts before a submitting call returns, the preceding host event provides a lower bound. DX12 geometry-to-direct joins use same-frame submissions from the editor thread when execution order permits. Worker compute queues remain distinct from that geometry queue. CUDA wait-record associations use CUPTI context, event ID and event generation. They are displayed as associations. No CUDA semaphore fence value or external GPU completion is fabricated.

A Win32 wait beginning within 100 µs after a fence registration can join the direct queue if exactly one direct workload ends during the wait. This is a timing-based inference. The full wait is visible, but only the tail after a join contributes CPU service. Other delays from modeled readiness to observed execution enter as fitted nodes. These can include display pacing, omitted dependencies, earlier submissions, driver scheduling and other processes. The resulting graph is conditional on the inferred ordering.

For each node the forward pass adds duration to the maximum predecessor finish. The reverse pass propagates the minimum successor float plus the gap between the node's finish and the successor's modeled start. One predecessor chain is selected at ties. Its service plus fitted residuals must equal the measured window, all path nodes must have zero slack, and the per-frame slices must sum to the corresponding Present interval. Unconnected operations have no finite float to this sink. No speedup estimate follows directly from removing a fitted node.

GPU gaps are the complement of the union of captured DX12 workloads, CUDA kernels, copies and clears. Overlap is elapsed time covered by at least two such intervals, counted once. Neither API recording time nor repeated semantic lanes add to that union. No captured application work does not establish a physically idle device. CPU gaps include untraced work and scheduling. There is no CPU sampling in these captures.

## Intermediate measurements before changing presentation pacing

These are diagnostic runs in `traces` and `sculpt-traces`, separate from any later release-candidate runs. The travel case requests 384 MiB of mesh storage. Height requests 1,024 MiB. The physical density formats and capacities differ. The cuts occur at frames 135 and 250. The stationary drag occupies frames 55–164. Percentiles use nearest rank. All time columns are milliseconds.

| Scope | P50 / P95 frame | Mean wall | Mean GPU gap | Inclusive host wait | Mean selected L0 | Uncovered frames |
|---|---:|---:|---:|---:|---:|---:|
| Travel CUDA | 19.990 / 22.065 | 20.109 | 19.663 | 14.270 | 0 | 2 |
| Travel DX12 | 20.007 / 20.395 | 19.899 | 19.366 | 18.586 | 0 | 0 |
| Active height CUDA | 34.957 / 40.042 | 34.921 | 30.770 | 4.667 | 214.00 | 0 |
| Active height DX12 | 19.983 / 20.455 | 20.025 | 16.931 | 16.810 | 215.08 | 0 |

| Mean winning contribution | Host intervals | Other APIs | GPU service | Fitted delay | Wait tails |
|---|---:|---:|---:|---:|---:|
| Travel CUDA | 5.474 | 0.268 | 0.298 | 13.979 | 0.090 |
| Travel DX12 | 0.231 | 0.039 | 0.321 | 19.290 | 0.018 |
| Active height CUDA | 27.857 | 2.235 | 0.508 | 4.200 | 0.121 |
| Active height DX12 | 0.628 | 0.037 | 0.657 | 18.686 | 0.017 |

The CUDA drag's largest recurring host interval lies between `cuStreamWaitEvent` and `cuEventQuery`. It averaged 0.0036 ms at frames 40–54, 17.8853 ms at frames 55–164 and 0.0032 ms at frames 180–290. At frame 106 one such interval took 18.393 ms. Between the streaming fence and the geometry update, the editor sets the viewer and the cache manager can re-evaluate density, Vista occupancy and the governor. The log shows 65 Vista rebuilds at 121 ticks and 109 at 241 ticks with 744 roots in each sample. Rebuilding occupancy on publication deserves a direct scoped measurement. The timing brackets alone cannot isolate that function.

Active CUDA recorded 10,405 refresh submissions, 13,459 host kernel launches, 115,582,728 H2D bytes and 5,218,792 D2H bytes. Compact kernels averaged 2.230 ms per frame of 3.396 ms total physical kernel service. DX12 recorded 880 refresh submissions and 1,540 editor-thread Dispatch calls. The asynchronous publication of the final sample crossed the active window on both backends. Both complete traces contain 110 previews. CUDA continued two extra frames for commit. Input-to-visible latency needs the separate revision and image checks. These frame quantiles cannot substitute for that measurement.
