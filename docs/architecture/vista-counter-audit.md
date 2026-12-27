# Rechecking the Wave 6.2 Canyon counters

The eight archived runs in S03/verified identify revision
`39a218871dfca19eeaeb4b208faaafd98c1c482d`. Run the following in a fresh
output directory or redirect stdout to a new file. The tool reads the source
folders without writing to them. Extra run directories are optional.

~~~powershell
python -B tools/analyze_vista_requests.py E:/ISOLITH/Slots/S03/verified E:/ISOLITH/Slots/S05/evidence/cu-final-vista E:/ISOLITH/Slots/S05/evidence/dx-final-vista
~~~

## Admission and refresh

A request row is one nomination of a virtual key in one plan. A return row is
a `vistaAdd` after that key's `evict` in the same run. The grant bit comes from
`vistaTrace.h`. Zero-based ranks and epochs refer to planner work. The table
shows grants before staging and dispatches after deferral. Evictions count
mesh or coupled pages, excluding CUDA's separate density ledger. P95 is the
nearest-rank interval between adjacent Present returns in milliseconds.

| Backend and case | Return keys / rows | Evictions | Add grants / sent | Refresh grants / sent | Max age P0 / all | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA ridge | 0 / 0 | 0 | 1,784 / 878 | 1,228 / 1,183 | 15 / 15 | 25.288 |
| CUDA Vista | 4 / 4 | 13 | 2,084 / 1,025 | 1,352 / 1,276 | 18 / 18 | 25.842 |
| CUDA pressure | 4 / 4 | 38 | 1,350 / 661 | 1,208 / 1,167 | 14 / 14 | 48.765 |
| CUDA warm | 0 / 0 | 4 | 1,995 / 996 | 1,340 / 1,289 | 17 / 17 | 24.195 |
| DX12 ridge | 18 / 18 | 18 | 880 / 226 | 1,747 / 1,721 | 31 / 160 | 20.142 |
| DX12 Vista | 13 / 13 | 22 | 1,023 / 270 | 1,940 / 1,893 | 102 / 164 | 20.444 |
| DX12 pressure | 375 / 1,655 | 824 | 1,282 / 625 | 1,411 / 1,379 | 8 / 27 | 37.820 |
| DX12 warm | 13 / 13 | 13 | 1,008 / 272 | 1,977 / 1,929 | 13 / 49 | 20.119 |

The DX12 warm run failed its initial quiet-window criterion. It contributes
to the archived aggregate for reproducibility only. Frame pacing, backend
work and staging differ across runs. These timestamps cannot isolate GPU cost.

- Across four runs per backend, CUDA emitted 147,622 addition rows for 3,860
  distinct run/key pairs. DX12 emitted 73,943 for 3,842. Counting every
  appearance after the first gives 143,762 and 70,101 repeat rows, including
  ordinary waiting. Only 8 and 1,699 followed an eviction. None of the return
  rows had P0 at nomination.
- The reported **8 versus 419** counts distinct returned keys summed by run.
  The extra 1,280 DX12 rows were ungranted retries in pressure. DX12 reserved
  all 419 slots, installed 386 via additions and 33 later via refresh. CUDA
  published four returning meshes in Vista. The four pressure estimates
  submitted at tick 55 completed and were rejected at tick 56. CUDA separately
  recorded 253 density evictions and 44 density regrants.
- The reported CUDA P0 counts 167 / 3,964 are submitted additions / refreshes.
  Before deferrals there were 337 / 4,019 grants. DX12 submitted all 33 / 3,829
  P0 grants. A CUDA submission here starts estimation. A DX12 slot can be
  reserved before staging succeeds. The two counts represent different stages.

## Age and timing

`counts.p0_max_queue_age` measures plan epoch minus the original refresh batch
epoch for rows currently at priority zero. The same key may have waited as
ordinary work. The largest values were 18 on CUDA and 102 on DX12. Counting
only consecutive P0 nominations through a grant gave maxima of 18 and 14.
The all-priority `max_queue_age` reached 164 on DX12. In the separate
`8827c9561f6cb399e3534bc128846687b49a649a` Vista check, the 164-tick row was
priority 255 at plan 205, batch 41. The P0 row at plan 135, batch 33 remained
102 ticks old on L0(129,26,126).

S03's summary script sums all integer columns, including maxima. Its
`oldest_batch` totals of 64 / 154 and `max_pending` totals of 507 / 489
therefore cannot be read as maxima. The oldest preview-to-ack spans were
128 / 124 present intervals. These coalesced watermarks do not measure
individual visibility. Its `turnover` column tracks changes of a single
fringe key before frame 420. The archive's per-case queue counters agreed
with the independent recount.

## Upper ridge L0(119,25,128)

The reported 122 versus 116 are first edited upper **draw** ticks. Both
backends already held this key. Tick zero starts before the first Present.
CUDA recorded the bounded command upload. DX12 logged a nonzero argument
two ticks later against its producing `gpuTick` minus one. Neither captures
rasterized pixels.

- CUDA submitted the initial addition at tick 58 and installed an empty
  measurement at 59. At input 116, revision 63, the refresh ranked 46 in
  batch 93. Ranks fell to 38, 30, 22, 14 and 6. It was submitted at tick 121
  with revision 68 and published at 122. The lower cell remained at revision
  58 through tick 121. From input 116 to the upper packet's Present took
  140,597 µs. From revision 68's own input it took 40,027 µs.
- DX12 reserved slot 703 at tick 29. At tick 116 the refresh ranked 6 in
  batch 109. Revision 63 was submitted and published immediately. Its
  producing Present returned 8,739 µs after input. The readback arrived at
  tick 118. Comparing the log row's arrival directly to CUDA would mask
  two ticks of the difference.
