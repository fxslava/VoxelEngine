# ISOLITH 0.8.3 · Native DX12 evaluation

From the publication directory, start **LaunchCanyon.cmd** or **LaunchMountainCaves.cmd**. Each expands its adjacent ZIP on first use and starts the optimized integrated profile. Keep the ZIP and its launchers together in a writable location. Alternatively, extract the ZIP manually to a fresh directory. Both packages contain a standalone x64 DX12 Release editor, runtime libraries, shaders, Foundry, and the named scene with its pinned terrain. MountainCaves includes revision 288 and its Mountain material field. Press L to toggle camera fill in the cave.

| Configuration | Next to the ZIPs | Inside an extracted edition |
|---|---|---|
| Integrated defaults | EvaluateCanyon.cmd or EvaluateMountainCaves.cmd | Evaluate.cmd |
| Integrated reference | ControlCanyon.cmd or ControlMountainCaves.cmd | Control.cmd |
| Automatic profile and custom settings | Extract the desired edition first | LaunchCanyon.cmd or LaunchMountainCaves.cmd |

Both evaluation presets clear inherited ISOLITH overrides, request the integrated profile, select a 512 MiB reference mesh ceiling and preserve the original vertex limit. Evaluate uses the engine defaults of 24-byte FP32 position and normal with reusable geometry capacity. Control explicitly selects 60 bytes and exact ping-pong packing. Both have zero extra growth, the existing refresh policy and integrated receiver-plane PCF correction. Save personal work under a separate scene name and keep all snapshot and material dependencies.

## Custom settings

In a normal editor launch, auto selects integrated on UMA. The authored profile keeps the discrete defaults of 60 bytes, exact packing and the existing shadow path. Explicit profile selection still takes precedence. The [Wave 8.3 guide](wave83.md) records the historical controls and profiling workflow. Its allocator and vertex defaults apply to the historical control. On 0.8.3 integrated, the defaults are ISOLITH_VG_ALLOCATOR=2 and ISOLITH_VERTEX_BYTES=24. ISOLITH_VG_HEADROOM=0 and ISOLITH_VERTEX_EQUAL_DETAIL=1 remain unchanged. Set ISOLITH_SHADOW_PLANE=0 to disable receiver-plane correction for diagnosis.

One custom integrated run with append allocation and 32-byte vertices can be started from the extracted Canyon folder in PowerShell.

~~~powershell
$env:ISOLITH_PROFILE='integrated'
$env:ISOLITH_VG_ALLOCATOR='1'
$env:ISOLITH_VERTEX_BYTES='32'
./LaunchCanyon.cmd
~~~

## Validation scope

Reports/smoke.json in the publication records both launcher checks for each scene and the live Heightfield check. The latter requires a committed stroke, submitted terrain at the final preview revision, terrain pixels after release and an audited allocation trace. Each launch uses a disposable private editor profile. Prior performance data in [the findings](w83-results.md) belongs to the approved experimental revision 2d6b9e04. The integration checks do not repeat the benchmark matrix.

Keep the two intermittent GPU hangs, 13 MountainCaves flight coverage-loss frames, cold authoring stalls, low-memory churn and missing small hard-shadow contacts open. RTX 5070 and CUDA runtime validation remain outstanding. This package requires no CUDA installation.

## Reproducing the publication

Use a clean leased checkout at the local develop tip, 64-bit Visual Studio developer environment, PowerShell 7.3+, Ninja and the project Python dependencies. Define $slot, $session and $lease from the active lease. Use fresh output directories. The asset argument supplies read-only pinned assets from a materialized checkout. The publisher runs the extracted smoke checks under the shared adapter lock and records the final hashes.

~~~powershell
cmake -S . -B out/w4-dx -G Ninja -DCMAKE_BUILD_TYPE=Release -DVOXEL_ENABLE_CUDA=OFF
cmake --build out/w4-dx --target EditorApp
./tools/package_wave4.ps1 -DxOnly -Destination "$lease/release"
python -B tools/vg83_package.py "$lease/release/DX12" "$lease/stage" --develop-assets C:/VoxelEngine/assets
./tools/vg83_publish.ps1 -Develop -Slot $slot -Session $session -Stage "$lease/stage"
~~~
