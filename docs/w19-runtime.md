# Driving in ISOLITH Wave 19

Extract the entire Native DX12 archive into a writable folder on a Windows DX12 machine. Run one of these files from that folder. The first launch compiles shaders and prepares the landscape. Wait for the viewport and local collision coverage.

| Launcher | Starting point |
| --- | --- |
| LaunchMountainVehicle.cmd | Play on a grassy descent. Hold W for the downhill run. |
| LaunchMountainCavesVehicle.cmd | Play underground with the camera light on. Feather W and steer between the rocks. |
| LaunchVehiclePhysics.cmd | Play on a flat course. This launcher also ships in the smaller TestTrack archive. |
| LaunchVehicleDiagnostics.cmd | Mountain in Edit with Physics & Vehicle open. Select Play or Simulate. |

## Controls

| Key | Action |
| --- | --- |
| F5 / Alt+S | Play with driver input / Simulate with free camera |
| F9 / F7 | Pause or resume / advance one step while paused. F6 retains the terrain capsule. |
| Shift+F5 / Ctrl+F5 | Stop and restore / restart from spawn |
| F8 | Eject to inspect or edit, press again to possess |
| W / S | Accelerate / brake, then reverse when held |
| A / D / Space | Steer left / right / rear handbrake |
| R | Recover upright. With unsafe terrain coverage this restarts the simulation at spawn. |
| C | Chase, cockpit, hood, front wheel, then chase |
| Mouse / wheel / Home | Orbit, change chase distance, reset orbit |
| Escape / left click viewport | Release mouse and driving input / recapture |

The toolbar sits at the bottom of the viewport. Press Escape to use it while driving. The spawn parking brake releases on a pedal or Space. A released vehicle can coast after ejection. Pause to hold it still. Render, camera and streaming continue while paused.

## Experiments

* Open **Physics → Setup** in Edit. Change mass, centre of mass, torque, gearing, steering angle, tire friction, contact tester, springs, damping, travel, anti-roll, step frequency, catch-up limit and collision budgets before the next start. Setup is per loaded scene in memory. Loading a scene resets it.
* **Use camera position** sets the chassis origin at the eye and copies heading. Place the eye about a metre above a clear floor. Toggle the test track off to use authored voxels in other supported scenes. Track spawns use Y 301.1 m and heading 0. Start at Z 0 and use X 0 for speed, −12 for ridges, 12 for a jump or 24 for the incline. The track is a separate runtime fixture.
* **Live** shows vehicle motion, physics cost and terrain cache status. **Wheels** gives individual tire and suspension data. **Overlays** controls the debug lines independently. Start with wheel contacts, suspension travel and load. Terrain wireframe is local and bounded.
* To sculpt, pause, eject, edit the authored terrain and watch stale and pending counts. Resume when coverage is ready. Remove the ground to see the car fall. Undo after a fall can enclose the car in solid matter. Possess and press R, or restart. If spawn is also obstructed, stop and choose a clear spawn. Terrain changes remain in the editor after Stop. Use normal Undo or Save As for authored work.
* The main package includes a Mountain input tape. Use **Live → Replay** from Mountain. Playback pauses at the end and displays maximum position error. **Record** restarts from spawn and replaces vehicle-replay.jsonl in the working directory. **Finish recording** closes the tape. Keep a separate copy before recording over the sample. The archive's external Reports folder contains the original. Replay requires the same scene path and equivalent terrain. It does not undo your edits.

## Building and checking

Use the registry-aware ISOLITH slot workflow and the shared asset resolver. Run the following in a leased worktree through the managed build and benchmark callbacks, serializing all adapter runs. These are PowerShell examples. Use a fresh results directory.

```powershell
python -B tools/isolith_dev.py
./tools/isolith_build.ps1 -Jobs 7 -Targets EditorApp,NativeVoxelTests,TerrainPhysicsTests,GraphTests,MeshGpuTests,NativeDensityTest
./out/dev/NativeVoxelTests.exe
./out/dev/TerrainPhysicsTests.exe
python -B tools/w19_drive.py ../drive-check --case fast,Mountain,play,fast,570 --case cave,MountainCaves,play,cave,580 --case sculpt,Mountain,play,edit,590
python -B tools/w19_drive.py ../drive-check --case controls,Untitled,track,keys,260 --case lifecycle,Untitled,track,lifecycle,480 --debug --shots
python -B tools/w19_report.py ../drive-check
```

Each case is name, scene stem, startup mode, route and frame count. Additional track routes are straight, slalom, incline, downhill, rough, jump and reload. Mountain routes include boundary and eject. Use off/idle, simulate/idle, play/straight, record/fast then replay/idle for comparisons. The runner sets a private preferences directory per case. Recording writes to the selected runtime. Use a dedicated test runtime if it contains a tape you want to keep. The runner accepts --runtime for an extracted package and --spawn X,Y,Z,yawRadians for placement. Run manifests and the performance report specify the exact qualification settings.

For distribution, re-resolve verified inputs and rebuild Release at the clean commit. Use tools/package_wave4.ps1 with -DxOnly -DxBuild out/dev -VerifiedInputs out/dev/src/editor/inputs.json -Destination <fresh seed>. Run python -B tools/w19_package.py <fresh stage> <seed>/DX12 --tape <Mountain tape>, add evidence under Reports, then run tools/w19_publish.ps1 with the leased slot, session and stage. It checks hashes and runs extracted launchers under the adapter lock before advancing the local Wave19 pointer.
