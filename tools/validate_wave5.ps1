# Run in a fresh checkout after tools/build_wave41.ps1. Keep all failed runs.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Destination,
    [Parameter(Mandatory)][string]$Canyon,
    [Parameter(Mandatory)][string]$Mountain,
    [Parameter(Mandatory)][string]$Baseline,
    [Parameter(Mandatory)][string]$TraceDir,
    [Parameter(Mandatory)][string]$Nsight
)
$ErrorActionPreference='Stop'
$failed=[Collections.Generic.List[string]]::new()
function Invoke-EvidenceStep([string]$Name,[scriptblock]$Run) {
    try {
        Write-Host "Running $Name"
        $global:LASTEXITCODE=0
        & $Run
        if ($LASTEXITCODE) {throw "Exit $LASTEXITCODE"}
    } catch {
        $failed.Add($Name)
        Write-Warning "$Name $_"
    }
}
function Invoke-Route([string]$Group,[int]$Mesh,[string[]]$Cases,[string[]]$Flags=@()) {
    Invoke-EvidenceStep "$Group $Cases" {
        python -B tools/bench_wave41.py "$w/$Group" $Canyon --wave5 --mesh $Mesh @Flags @Cases
    }
}
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    if (Test-Path out/w4-cu/assets) {throw 'Use a fresh build tree. An assets folder above the binary changes content discovery.'}
    $w=(New-Item -ItemType Directory $Destination).FullName
    Start-Transcript "$w/run.log"
    & ./tools/package_wave4.ps1 -Wave5 -Destination "$w/editors" -Example $Canyon -Mountain $Mountain
    Invoke-EvidenceStep Archives { python -B tools/archive_wave41.py "$w/editors" --wave5 }
    Invoke-Route comparison 384 cu-baseline-travel,dx-baseline-travel @('--baseline',$Baseline)
    Invoke-Route frame 1024 cu-profile-voxel,dx-profile-voxel,cu-profile-height,dx-profile-height
    Invoke-Route camera 384 cu-profile-travel,dx-profile-travel
    Invoke-Route isolation 1024 dx-decisions-control,dx-decisions-voxel,cu-decisions-control,cu-decisions-voxel @('--decisions')
    Invoke-Route camera 384 cu-decisions-travel,dx-decisions-travel @('--decisions')
    Invoke-EvidenceStep UI { python -B tools/capture_wave5_sculpt.py $Canyon "$w/palette" --packages "$w/editors" }
    Invoke-EvidenceStep Mountain {
        python -B tools/bench_wave41.py "$w/packaged" $Canyon --packages "$w/editors" cu-package-mountain dx-package-mountain
    }
    Invoke-Route camera 384 cu-nsys-travel,dx-nsys-travel @('--nsys',$Nsight)
    Invoke-Route frame 1024 cu-nsys-height,dx-nsys-height @('--nsys',$Nsight)
    Invoke-Route frame 1024 cu-final-voxel,dx-final-voxel,cu-final-height,dx-final-height,cu-final-control,dx-final-control
    Invoke-Route camera 384 cu-profile-rapid,dx-profile-rapid,cu-final-travel,dx-final-travel
    Invoke-Route frame 1024 cu-profile-moving-control,dx-profile-moving-control,cu-profile-moving,dx-profile-moving
    Invoke-Route frame 1024 cu-final-history-height,dx-final-history-height,cu-final-history-voxel,dx-final-history-voxel
    Invoke-Route frame 1024 cu-final-cancel-height,dx-final-cancel-height,cu-final-cancel-voxel,dx-final-cancel-voxel
    Invoke-Route repeat 1024 cu-profile-height,dx-profile-height,cu-profile-voxel,dx-profile-voxel
    Invoke-Route frame 1024 cu-nsys-voxel,dx-nsys-voxel @('--nsys',$Nsight)
    foreach ($group in 'comparison','camera','frame','repeat') {
        Invoke-EvidenceStep "Analyze $group" { python -B tools/analyze_wave41.py "$w/$group" }
    }
    foreach ($group in 'frame','repeat') {
        foreach ($case in 'cu-profile-height','dx-profile-height','cu-profile-voxel','dx-profile-voxel') {
            Invoke-EvidenceStep "$group $case" {
                python -B tools/check_wave5_sculpt.py "$w/$group/$case" "$w/$group/analysis/$case"
            }
        }
    }
    foreach ($case in 'cu-profile-moving','dx-profile-moving') {
        Invoke-EvidenceStep $case {
            python -B tools/check_wave5_sculpt.py "$w/frame/$case" "$w/frame/analysis/$case"
        }
    }
    Invoke-EvidenceStep Decisions {
        python -B tools/compare_wave5.py "$w/camera/cu-decisions-travel/events.csv" "$w/camera/dx-decisions-travel/events.csv" "$w/camera/parity"
    }
    Invoke-EvidenceStep Admissions { python -B tools/check_wave5_admission.py "$w/isolation" }
    Invoke-EvidenceStep Controls { python -B tools/compare_wave41_routes.py "$w/frame" }
    Invoke-EvidenceStep Gallery { python -B tools/report_wave5.py $w }
    foreach ($pair in 'camera travel','frame height','frame voxel') {
        $folder,$route=$pair.Split(' ')
        $destinationDir=if($folder -eq 'frame'){'final-charts'}else{'timelines'}
        Invoke-EvidenceStep $route {python -B tools/wave5_gantt.py "$w/$folder" "$w/$destinationDir" $route --check}
    }
    Invoke-EvidenceStep Native { ./tools/test_wave5.ps1 -Destination "$w/tests" -TraceDir $TraceDir }
    Invoke-EvidenceStep Legacy { ./tools/validate_dx12.ps1 -Build out/w4-dx -Output "$w/legacy" }
    if ($failed.Count) {throw "Failed steps $($failed -join ', ')"}
    Write-Host 'Evidence collected. Review parity, latency and rendered quality separately.'
} finally {
    if ($w -and (Test-Path "$w/run.log")) {Stop-Transcript}
    Pop-Location
}
