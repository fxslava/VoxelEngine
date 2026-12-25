[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$pkg = Join-Path $root 'artifacts\Editor\DX12'
$results = Join-Path $root ('artifacts\Validation\Startup-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
if (Get-Process -Name VoxelEditor -ErrorAction SilentlyContinue | Where-Object Path -EQ "$pkg\VoxelEditor.exe") {
    throw 'Close the packaged editor before running the startup tests.'
}
$receipt = Get-Content -LiteralPath "$pkg\config\package.json" -Raw | ConvertFrom-Json
foreach ($file in $receipt.runtimeSha256.PSObject.Properties) {
    if ((Get-FileHash -LiteralPath (Join-Path $pkg $file.Name)).Hash -ne $file.Value) {
        throw "Unexpected runtime file $($file.Name)"
    }
}
$scene = "$pkg\assets\scenes\Foundry.scene"
$original = (Get-FileHash -LiteralPath $scene).Hash
if ($original -ne (Get-FileHash -LiteralPath "$root\assets\scenes\Foundry.scene").Hash) {
    throw 'The packaged Foundry scene has been edited. This check requires the reference scene.'
}
[void][IO.Directory]::CreateDirectory($results)
$report = Join-Path $results 'results.log'
"Working directory $env:TEMP. NVIDIA driver present $(Test-Path -LiteralPath "$env:SystemRoot\System32\nvcuda.dll")" |
    Tee-Object -FilePath $report
foreach ($route in 'direct','launcher') {
    # Deliberately omit the debug layer to exercise normal Release startup.
    $opts = "--headless-size 960 540 --exit-after-frame 240 --capture-dir ""$results\$route"""
    $start = [Diagnostics.ProcessStartInfo]::new()
    $start.FileName = "$pkg\VoxelEditor.exe"
    if ($route -eq 'launcher') {
        $start.FileName = $env:ComSpec
        $opts = "/d /s /c """"$pkg\LaunchEditor.cmd"" $opts --exercise-authoring --save-scene ""$results\brush.scene"" --save-after 190"""
    }
    $start.Arguments = $opts
    $start.WorkingDirectory = $env:TEMP
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $start.EnvironmentVariables.Clear()
    foreach ($key in 'SystemRoot','SystemDrive','WINDIR','TEMP','TMP','USERPROFILE','LOCALAPPDATA','APPDATA','ComSpec','ProgramData') {
        $start.EnvironmentVariables[$key] = [Environment]::GetEnvironmentVariable($key)
    }
    $start.EnvironmentVariables['PATH'] = "$env:SystemRoot\System32;$env:SystemRoot"
    $process = [Diagnostics.Process]::Start($start)
    $outTask = $process.StandardOutput.ReadToEndAsync()
    $errTask = $process.StandardError.ReadToEndAsync()
    $process.WaitForExit()
    $log = $outTask.Result
    [IO.File]::WriteAllText("$results\$route.log",$log)
    [IO.File]::WriteAllText("$results\$route.err",$errTask.Result)
    "$route exit code $($process.ExitCode)" | Tee-Object -FilePath $report -Append
    if ($process.ExitCode -or !$log.Contains("Content root: $pkg") -or !$log.Contains('DX12 Compute') -or
        !$log.Contains('EditorApp ready') -or !$log.Contains('finished with status 0') -or
        $log -notmatch '\[Vista\].*new [1-9]' -or $log -notmatch 'GPU 240 .*drawn [1-9]' -or
        $log -match 'uncovered [1-9]|broken chains [1-9]|overflow [1-9]|device lost|failed to' -or
        !(Test-Path -LiteralPath "$results\$route\frame-240.png")) {
        throw "Startup check failed. Inspect $results\$route.log"
    }
}
$snapshot = (Get-Content -LiteralPath "$results\brush.scene" -Raw | ConvertFrom-Json).voxelSnapshot
if ($snapshot.revision -ne 38 -or !(Test-Path -LiteralPath "$results\brush.layers\$($snapshot.id)\edits.vxd")) {
    throw 'Expected 38 brush transactions and a saved journal.'
}
if ($original -ne (Get-FileHash -LiteralPath $scene).Hash) { throw 'Reference scene changed during validation.' }
"Both launch paths passed, including 38 committed brush transactions. Evidence in $results" |
    Tee-Object -FilePath $report -Append
