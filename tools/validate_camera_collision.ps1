#requires -Version 7.3
# Run under isolith_slot.ps1 benchmark on an extracted, writable test package.
# The editor owns logs/engine.log and imgui.ini in that package.
param([Parameter(Mandatory)][string]$Package,
      [Parameter(Mandatory)][string]$Output,
      [Parameter(Mandatory)][ValidateSet('LaunchEditor','LaunchCUDA','LaunchDX12')][string]$Launcher,
      [switch]$Disabled)

$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath $Package).Path
$dir=(New-Item $Output -ItemType Directory).FullName
if (Get-ChildItem Env:ISOLITH_CONTACT*) { throw 'Clear physics overrides before exercising standard launchers' }
$old=@($env:APPDATA,$env:LOCALAPPDATA,$env:TMP,$env:TEMP)
Push-Location $root
try {
    $env:APPDATA=$env:LOCALAPPDATA=$env:TMP=$env:TEMP=$dir
    if ($Disabled) {
        New-Item "$dir/ISOLITH" -ItemType Directory | Out-Null
        '{"collision":false}' | Set-Content "$dir/ISOLITH/camera.json"
    }
    # Reuse the initial Foundry grid and change the sphere radius from 15 to 13.
    # A stale collider after this asynchronous open would stop the eye at -15.35.
    $scene=Get-Content assets/scenes/Foundry.scene -Raw | ConvertFrom-Json
    $sphere=@($scene.entities | Where-Object name -eq 'Crucible')
    if ($sphere.Count -ne 1 -or $sphere[0].voxelSphere.radius -ne 15) { throw 'Unexpected Foundry scene' }
    $sphere[0].voxelSphere.radius=13
    $scene | ConvertTo-Json -Depth 30 | Set-Content "$dir/second.scene"
    '[{"op":"teleport","eye":[0,32,-10],"atFrame":150}]' | Set-Content "$dir/fly.json"
    # --exit-after-frame implies headless. Finish via Save As to exercise normal
    # viewport initialization, scene replacement and the interactive controller.
    & ".\$Launcher.cmd" --initial-camera 0 32 -21 0 15 --switch-scene "$dir/second.scene" --terrain-script "$dir/fly.json" --capture-dir "$dir" --save-scene "$dir/final.scene" --save-after 210 *> "$dir/output.log"
    $code=$LASTEXITCODE
    Copy-Item logs/engine.log "$dir/engine.log"
    $log=Get-Content "$dir/engine.log" -Raw
    if ($code -or $log -match '\[error\]|failures=[1-9]' -or $log -notmatch 'teleport ok=true' -or
        !(Test-Path "$dir/final.scene") -or !(Test-Path "$dir/frame-210.png.ui.png")) {
        throw "$Launcher failed. Check $dir"
    }
    if ($Disabled) {
        if ($log -notmatch 'camera collision requested=false' -or $log -match '\[Contact\] frame=') {
            throw "Explicit off preference ignored in $dir"
        }
    } else {
        foreach ($pattern in 'camera collision requested=true','binding scene=.*Foundry.scene',
                 'binding scene=.*second.scene','On. Capsule collision is active',
                 'mode=nested pos=0\.00000,32\.00000,-13\.3[0-9]+ .*blocks=[1-9]') {
            if ($log -notmatch $pattern) { throw "$Launcher missing $pattern in $dir" }
        }
    }
    Write-Output "Passed $Launcher with disabled=$Disabled in $dir"
} finally {
    Pop-Location
    $env:APPDATA,$env:LOCALAPPDATA,$env:TMP,$env:TEMP=$old
}
