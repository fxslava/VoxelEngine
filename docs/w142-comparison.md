# Wave 14.2 comparison protocol

Use the leased integration checkout and two private checkouts named `baseline` and `before`. Their base commits are `164b3e7f` and `00a34547`. The two trees have the same diagnostic overlay recorded in `reports/instrumentation.patch`. It extends the existing retired observation, adds an opt-in frame clock to the flight, and routes requests to the editor's existing capture code. It contains no shader, planner or grant policy replacement. Build EditorApp in Release with native DX12, private dependency sources and private verified asset maps. Finish both builds before running the comparisons.

The comparison tool runs from integration under the workstation adapter lease. It uses Python 3.12 with NumPy and Pillow. Use the same lease and workstation tool as for checkout. A completed case has `ok.json`. An interrupted case is preserved for review. Do not retry a device removal on the same hypothesis.

```powershell
& $tool benchmark @lease -Run {
    py -3.12 -B -u tools/w142_cases.py 14,141:audit 14,141:flight 14,141:sequence 14,141:launch 14,141:fullFlight
    if ($LASTEXITCODE) {throw 'Inspect the first failure'}
    py -3.12 -B -u tools/w142_cases.py 14,141:grass 141:auto 14:lod 14,141:full 14,141:isolated 141:combined 14,141:caves
    if ($LASTEXITCODE) {throw 'Inspect the first failure'}
    py -3.12 -B -u tools/w142_cases.py 14,141:edit 14,141:clay 14,141:section 14,141:box 14,141:fieldUI
    if ($LASTEXITCODE) {throw 'Inspect the first failure'}
    py -3.12 -B -u tools/w142_cases.py 14,141:windowStock 14,141:windowSimple 14,141:windowFull 14,141:windowReopen
    if ($LASTEXITCODE) {throw 'Inspect the first failure'}
}
py -3.12 -B tools/w142_graphs.py ../reports
py -3.12 -B tools/w142_gallery.py ../reports --output audit.html
```

For the recovery run use revision 142, followed by the two report generators without the output override. The gallery reads optional human annotations from `notes.json`. Review the original PNGs at full resolution, including the UI companions. Green process receipts only certify the harness checks. In particular `fieldUI` preselects a target during replay. Compare with a fresh interactive selection in `windowChoose`.

## Controls and interpretation

* The input manifest checks the same 48 mapped asset identities and the hashes of the Mountain scenes, converted mask and color stores, and grass height seed. Historical saved scenes with additional geometry are kept out of the matched workload. Per-case receipts record the executable hash, asset map hash, arguments and overrides.
* The camera audit samples the composed terrain along every consecutive segment, before any flight. The C++ replay checks the binary points. All measured routes must emit identical float32 time, position and heading samples. The path has a 100-frame settling period, 15 seconds of simulated flight with acceleration and braking, then 2.5 seconds of recovery. The clock advances at 16 samples per simulated second. The GPU and CPU durations measure actual execution. Do not infer frame rate from the simulated clock. Use only retired samples and exclude screenshot runs from performance conclusions.
* `flight` holds the historical evaluation lighting constant. `fullFlight` holds full lighting constant. Both omit grass. `launch` isolates the actual sample launcher choices on that same route. Distinguish the launcher's lighting and distribution choice from unmodified scene startup in `windowStock`. The controlled rendering uses 1280 Ã— 720, Cinematic Landscape, quality 2, EV 0, camera light 1, P14b, CoverageFirst, 512 MiB of material pages, 8Ã— linear feedback reduction and a 600 Âµs target. Only `fixed` is a diagnostic exception to the grant controller.
* The grass view uses the accepted Wave 10.1 launcher pose (âˆ’105.47, 32.24, 17), pitch 0.22, pivot 3. Compare mode 3 with real suitability against automatic distribution, explicit mode 4 and terrain alone. The older reference uses the Wave 14 renderer with the accepted tint settings.
* `windowStock` uses normal editor initialization and a fresh user preferences directory. The live cases use the editor's actual scene target and ImGui swap chain. Window placement comes from Win32 client dimensions and IsZoomed. The engine logs scene target dimensions separately. The application stores ImGui docking in editorLayoutDx12.ini. A maximized reopen combines that layout with Windows startup placement. Compare both window and scene captures and the graphics event records.
* For `windowChoose`, inspect the current UI capture and write a client-coordinate pair to the case's `click` file for each real control. Use `shot` to capture without clicking and `close` to finish. The controller targets only its own editor process. The host desktop and saved production sessions are outside these tests.


## Blur checks

Run `py -3.12 -B tools/w142_sharpness.py ../reports` after the paired sequence. The script requires a complete sequence and an exact scene extent match. The harness independently compares frame time on the route, eye coordinates and yaw. Report the two-dimensional gradient magnitude and the RMS four-neighbour Laplacian in display luma, directly on the 8-bit scene output. A ratio below one indicates weaker edge contrast. Lighting, object position and new occlusion can also affect this statistic. Compare only the same lighting and camera here.

The 16 × 9 tile check excludes reference tiles with mean gradient at most one. Count tiles where the candidate loses or gains more than 10% contrast. The lower 252 rows and central 640 × 252 region isolate screen position. The GPU feedback bands give actual depth ranges. A low full-frame difference could still hide a local loss, so inspect the slider at the edge of the foreground, in fast camera turns and on the stationary tail. Keep separate still, moving and stopping phases. The PNG run includes readback work and contributes no timing statistics.

## Display interruption investigation

Use the private Wave 14.1 comparison checkout for the four instrumented cases. The original executable and launch receipt are retained under `reports/141/diagnostic-original` and `reports/141/windowManual`. The enhanced comparison overlay is `reports/present-comparison.patch` against 00a34547. It supersedes the earlier instrumentation patch. Rebuild only after the previous run exits. Never start multiple editor instances on this adapter.

```powershell
& $tool benchmark @lease -Run {
    py -3.12 -B -u tools/w142_cases.py 141:windowPresent00 141:windowPresent10 141:windowPresent11 141:windowPresent01
    if ($LASTEXITCODE) {throw 'Inspect device evidence before restarting'}
}
py -3.12 -B tools/w142_present.py ../reports
```

The suffix is VSync and the swap chain's ALLOW_TEARING option, in that order. The Present flag is set only at interval zero on a tearing-capable chain. Both synchronized runs use Present(1,0). Distinguish the creation flag from the per-call flag. A disjoint frame statistics query immediately after a mode change cannot be read as a failed presentation.

The desktop stays at native resolution. Reuse integrated profile quality, Mountain, automatic distributions, full lighting and the exact client sizes from the operator run. Use the same validated camera flight across flag combinations, keeping camera speed and timing samples identical. The manual log recorded only periodic camera positions and did not store continuous aim. The controlled flight reproduces the rendering workload and size changes without claiming an exact replay of that user's aim. The script posts Windows maximize/restore commands on the editor thread during the flight and sizes the restored client to 902 × 900 and 902 × 523. The docked scene target changes after the frame which referenced its previous SRV. This accounts for a single scene-size lag after a client transition.

The trace joins per-call HRESULT, device reason, pre/post fence values and query results to graphics elapsed time by frame. QPC anchors CPU calls, ring waits and system composition samples. DwmGetCompositionTimingInfo describes the desktop. It cannot certify light output at the panel. Keep exact human observations separate from inferred timing events. Do not infer a TDR from a dark screen alone or infer its absence solely from a clean Close.
