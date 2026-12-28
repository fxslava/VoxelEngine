#requires -Version 7.3
param([Parameter(Mandatory)][string]$Slot,[Parameter(Mandatory)][string]$Session,
      [Parameter(Mandatory)][string]$Package,[Parameter(Mandatory)][string]$OutputRoot,
      [Parameter(Mandatory)][string[]]$Experiments,
      [string[]]$Cases=@('Height'),[switch]$Shots,[switch]$DeltaProfiles)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$pkg=(Resolve-Path $Package).Path
$out=[IO.Path]::GetFullPath($OutputRoot)
$settings=Get-Content "$pkg/config/build.json" -Raw | ConvertFrom-Json
if ($settings.cuda -or !$settings.release -or (Get-FileHash "$pkg/EditorDx12.exe").Hash -ne $settings.sha256) {
    throw 'Expected a writable Release DX12 evaluation copy with matching receipt'
}
$variants=@{
    Control=@{}; Append=@{VG_ALLOCATOR=1}; Fit=@{VG_ALLOCATOR=2}
    Slack=@{VG_ALLOCATOR=2;VG_HEADROOM=1}
    V48=@{VERTEX_BYTES=48};V32=@{VERTEX_BYTES=32}
    V24=@{VERTEX_BYTES=24};V16=@{VERTEX_BYTES=16}
    Wide=@{VG_SCRATCH=64;VG_FRAME=64;VG_CAMERA=48;VG_SCULPT=16;VG_REFRESH=16}
    Adaptive=@{VG_SCRATCH=64;VG_FRAME=64;VG_CAMERA=48;VG_SCULPT=16;VG_REFRESH=16;VG_TARGET_US=16000}
    Combined=@{VG_ALLOCATOR=2;VERTEX_BYTES=24}
    Focus=@{VG_ALLOCATOR=2;VERTEX_BYTES=24;VG_SCRATCH=48;VG_SCULPT=24}
    FocusPhysical=@{VG_ALLOCATOR=2;VERTEX_BYTES=24;VERTEX_EQUAL_DETAIL=0;VG_SCRATCH=48;VG_SCULPT=24}
    Physical=@{VG_ALLOCATOR=2;VERTEX_BYTES=24;VERTEX_EQUAL_DETAIL=0}
    Clean=@{};Timed=@{};Repeat=@{}
    Fast=@{VG_ALLOCATOR=2;VERTEX_BYTES=24}
    NoShot=@{VG_ALLOCATOR=2;VERTEX_BYTES=24}
}
$runner="$PSScriptRoot/vg821_run.py"
$recovery="$PSScriptRoot/vg83_recovery.py"
& "$PSScriptRoot/isolith_slot.ps1" benchmark -Slot $Slot -Session $Session -Run {
    foreach ($experiment in $Experiments) {
        if (!$variants.ContainsKey($experiment)) {throw "Unknown experiment $experiment"}
        $flags=@()
        foreach ($opt in $variants[$experiment].GetEnumerator()) {
            $flags+=@('--set',$opt.Key,$opt.Value)
        }
        if ($Shots) {$flags+='--shots'}
        $trace=switch ($experiment) {'Clean' {'off'} 'Fast' {'off'} 'Timed' {'time'} default {'full'}}
        foreach ($route in $Cases) {
            python -B $runner $pkg "$out/$experiment" $trace $route @flags
            if ($DeltaProfiles) {
                python -B $recovery $pkg "$out/$experiment/$route" --session $Session
            }
        }
    }
}
