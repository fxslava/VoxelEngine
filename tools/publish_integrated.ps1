#requires -Version 7.3
param([Parameter(Mandatory)][string]$Slot,
      [Parameter(Mandatory)][string]$Session,
      [Parameter(Mandatory)][string]$Stage,
      [ValidateSet('Wave8.2','Wave8.2.1')][string]$PublicationWave='Wave8.2')
$ErrorActionPreference='Stop'
$stagePath=(Resolve-Path -LiteralPath $Stage).Path
$smoke={
    param($extraction,$zipName)
    if ($zipName -notmatch '^ISOLITH-DX12-(Full|Modeling)\.zip$') {throw "Unknown archive $zipName"}
    $edition=$Matches[1]
    $catalog=Get-Content -LiteralPath "$stagePath/Reports/$edition.json" -Raw | ConvertFrom-Json -AsHashtable
    foreach ($item in $catalog.GetEnumerator()) {
        if ((Get-FileHash -LiteralPath (Join-Path $extraction $item.Key)).Hash -ne $item.Value) {
            throw "Extraction mismatch $($item.Key)"
        }
    }
    $launch=if ($edition -eq 'Full') {'LaunchCinematicMountainCaves.cmd'} else {'LaunchCanyon.cmd'}
    $psi=[Diagnostics.ProcessStartInfo]::new($env:ComSpec, "/d /c $launch --no-splash --headless-size 1280 720 --exit-after-frame 64 --capture-dir proof")
    $psi.WorkingDirectory=$extraction
    $psi.UseShellExecute=$false
    $psi.CreateNoWindow=$true
    foreach ($name in @($psi.Environment.Keys)) {
        if ($name -like 'ISOLITH_*') { [void]$psi.Environment.Remove($name) }
    }
    $psi.Environment['LOCALAPPDATA']=$psi.Environment['APPDATA']="$extraction/prefs"
    [void][IO.Directory]::CreateDirectory("$extraction/proof")
    $p=[Diagnostics.Process]::Start($psi)
    try {
        if (!$p.WaitForExit(240000)) { $p.Kill($true); $p.WaitForExit(); throw "$zipName timed out" }
        if ($p.ExitCode) { throw "$zipName failed with exit code $($p.ExitCode)" }
    } finally { $p.Dispose() }
    $log=Get-Content "$extraction/logs/engine.log" -Raw
    if ($log -notmatch 'DX12 Compute \|' -or $log -notmatch 'Frame limit reached \(64\)' -or
        $log -notmatch 'GPU 64 .* drawn [1-9]' -or $log -notmatch 'DX12 editor finished with status 0' -or
        $log -match '\[error\]|\[critical\]|device (lost|removed)|overflow [1-9]|rejected visible [1-9]' -or
        ($edition -eq 'Full' -and ($log -notmatch 'generation 288 ' -or $log -notmatch 'Mountain\.w6f')) -or
        ($edition -eq 'Modeling' -and $log -notmatch 'Canyon\.scene')) { throw "Editor verification failed in $extraction" }
    foreach ($file in 'frame-64.png','frame-64.png.ui.png') {
        if ((Get-Item "$extraction/proof/$file").Length -lt 10000) {throw "Missing or empty capture $file"}
    }
}
& "$PSScriptRoot/isolith_slot.ps1" publish -Slot $Slot -Session $Session -Stage $stagePath -PublicationWave $PublicationWave -Smoke $smoke
