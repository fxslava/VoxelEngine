# Host residency replay

Use the tested revision's x64 Visual Studio developer prompt, a configured build's
`_deps` directory and Python 3.11+. The replay executable is CPU-only. Keep output
inside the session slot. Pick new output directories for each run.

~~~bat
call tools\build_residency_replay.cmd "%DEPS%" "%SLOT%\replay-build"
set "REPLAY=%SLOT%\replay-build\residency_replay.exe"
python -B tools\residency_replay.py --exe "%REPLAY%" --out "%SLOT%\fixtures"
python -B tools\residency_replay.py --exe "%REPLAY%" --out "%SLOT%\repeat" --input "%SLOT%\fixtures\snapshots.jsonl"
python -B tools\residency_replay.py --exe "%REPLAY%" --out "%SLOT%\capture" --trace "%SLOT%\events.csv" --limit 120
~~~

Capture the CUDA editor separately under the repository adapter lock with
`ISOLITH_PAGE_TRACE` pointing at a fresh CSV and `ISOLITH_DECISIONS=1`. Record
the exact editor commit, backend and scene alongside the CSV. Capture from
startup so refresh queue history and the focus cursor begin empty. The importer
requires complete `replayStart` through `replayEnd` blocks. Omit `--limit` for the
entire file. These verbose traces are for correctness checks and affect timing.

## What is compared

The replay point is **after Vista resolution**, at the input to geometry phase 1.
The harness supplies the same snapshot at each tick to three schedulers. Only
the refresh queue and focus cursor persist across snapshots. Captured state
overrides actual previous allocations so one divergent decision cannot change
another adapter's later inputs.

* The CUDA adapter reconstructs grouped macro anchors and resident child counts,
  calls production `VirtualGeometryFrame::phase1/phase2`, then applies the
  selected idle-retirement model. Its free IDs are deliberately permuted. The importer
  compares ordered additions and refreshes with the recorded CUDA batch.
* The DX12 adapter seeds `dxcompute::Residency` and runs `plan/apply/stage/flip`.
  Unused capacity is occupied by protected unrelated L0 keys to expose the same
  number of free positions. A requested dirty CUDA empty memo gets a DX slot.
  The DX adapter begins with no prior hidden-child handoff history. A capture
  with more than 1,536 owners plus free positions uses only the DX queue calls
  on the normalized ledger. `queueOnly` counts these frames. They cannot establish
  DX allocation feasibility or handoff behavior.
* The Python oracle independently ranks expanded 6.1.1 demand, checks leaf
  eligibility, temperature, free-first matching, 24-tick slack retention,
  dirty queue fairness and focus service. A later shared priority contract
  needs its own expected ordering. Do not waive mismatches on a new revision.
* The optional density fixture runs the CUDA host functions
  `buildAdditionQueue`, `buildEvictionQueue` and `zipDensity` separately. It
  supplies an ancestor-closed set, compatible free slots and protected keys.
  Under pressure four mesh requests fit, while only two density requests can
  be funded. The remaining two jobs carry explicit pending dependencies.

`summary.json` reports the first difference including frame, field and keys.
A physical-only count means logical decisions agree and free ID choices differ.
`decisions.jsonl` retains all ranked requests, eligible victims, admissions,
exchanges, idle retirements, retained keys, refreshes and dependency deferrals.
Case totals describe the oracle. The synthetic suite requires one deliberate
resource difference. With one dispatch place taken by an admission, CUDA has
no refresh space and DX has independent refresh staging. Policy and recorded
batch mismatches return a nonzero exit status.

## Pre-commit boundary and idle capacity

The default `--cuda-retirement keep` models the repaired CUDA sink. Use
`--cuda-retirement cold` for the 6.1.1 sink. Both runs can consume the same
snapshot bytes. DX applies cold retirement in either mode. The Python oracle
checks DX and historical CUDA against its cold-leaf list and repaired CUDA
against all owners except proposed exchanges. `unpairedKeeps` counts page-ticks
where DX retires a cold key and CUDA keeps the run. `firstUnpairedKeep` locates
the first such difference separately from policy failures.

`exchange` means a **proposed** pairing from phase 2. `retain` excludes these
paired keys. Actual CUDA may keep more pages if the estimated vertex count
fits without replacement or if publication is deferred. Check the physical
event trace to establish actual evictions. Replay models the documented sink
choice and compares recorded batch order. It cannot verify the sink's later
device-side commit from the queue snapshot alone.

## Input format and limits

`snapshots.jsonl` contains one object per decision, in input order. Use integer
JSON readers for 64-bit keys. The packed layout has X, Y, Z in three signed
20-bit fields starting at bit zero and LOD in bits 60–63. Coordinates are in
cascade units. The optional `grouped` bit mask identifies CUDA grouped LODs.

| Field | Meaning |
| --- | --- |
| case, reset, frame, tick | Case identifier, queue reset, optional update counter and mesh selection clock |
| need | Triples of key, squared distance and guarantee flag after dependency expansion and deduplication |
| live | Triples of key, last selected tick and vertex cost |
| empty, dirty | Pairs of key and baked or demanded revision |
| selected, focus | Prior visible keys and optional L0 focus |
| feedback, root, interest | Key and revision context since the preceding capture block |
| free, admit, dispatch, refresh, slack | Compatible mesh supply, scheduling budgets and idle retention permission |
| pending | Keys with a known unavailable dependency at staging |
| recorded | Optional ordered triples of batch index, operation and key from CUDA |
| density | Optional separate density snapshot with need, live, protected, free and budget |

The replay uses the recorded compatible supply. It does not derive headroom
from vertex costs. Context rows preserve observed inputs for inspection and
are not reprocessed as extra demand. Dependency readiness comes from explicit
pending entries when available. Without such entries, deferrals are unknown
in the editor and assumed absent in the queue model. Publication or completion
times, real device allocation, compaction, delayed feedback arrival and image
quality require independent editor traces. The 1,000 stationary fixture frames
verify absence of queue churn in a fixed three-key workload only.

## Concurrent preview publication

Use the decision stream from startup. The importer takes dirty membership
for demanded pages from phase one's dirtyNeed rows and preserves the later
replayDirty census in laterDirty when those observations disagree. A preview
can publish in between. In one 311-decision ridge trace, update 213 began
with no dirty queue, then the late census exposed 116 dirty owners. Treating
them as eligible one update early changed the reconstructed batch and queue
history. The phase-one import reproduced all recorded CUDA batches.

The independent DX refresh oracle additionally models the existing hidden
child service for a newly seeded DX ledger. Near a focus it can reserve up
to a quarter slice for children of selected parents. The replay still records
the first difference against the common oracle and returns nonzero on any
policy disagreement. verifiedHandoff counts only differing DX decisions for
which all fields agree with the separate model. This distinguishes a known
6.1.1 backend scheduling difference from an unexplained ordering error.
A zero firstCaptureMismatch concerns the CUDA input recording alone. Use
the Vista priority tests and audit on 6.2, which owns the new ordering.
