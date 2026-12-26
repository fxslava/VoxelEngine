# Requires a built Wave 4.1 CUDA-free editor, Git LFS assets and Python 3.11 + NumPy.
[CmdletBinding()]
param([string]$Destination="artifacts/ISOLITH/Wave41/mountain",[string]$Build='out/w4-dx')
$ErrorActionPreference='Stop'
$previousLocal=$env:LOCALAPPDATA
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $out=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
    if(Test-Path -LiteralPath $out){throw 'Use a fresh destination to preserve the original and previous evidence'}
    $app=(Resolve-Path "$Build/src/editor/EditorApp.exe").Path
    python -B tools/migrate_mountain.py prepare $out
    if($LASTEXITCODE){throw 'Mountain source preparation failed'}
    $env:LOCALAPPDATA=(New-Item -ItemType Directory -Path "$out/session").FullName
    $opts=@('--backend','dx12','--scene',"$out/seed.scene",'--headless-size','960','540',
        '--exit-after-frame','300','--headless-camera','0','240','-800','--headless-pitch','0.35',
        '--headless-pivot','840','--terrain-script',"$out/import.json",'--save-scene',
        "$out/MountainVirtual.scene",'--save-after','85','--capture-dir',"$out/captures")
    $opts | ConvertTo-Json | Set-Content "$out/args.json"
    $process=Start-Process -FilePath $app -ArgumentList (($opts | ForEach-Object { '"'+$_+'"' }) -join ' ') -PassThru -Wait -WindowStyle Hidden -RedirectStandardError "$out/selection.txt"
    Copy-Item logs/engine.log "$out/import.log"
    if($process.ExitCode -or !(Select-String -Path "$out/import.log" -Pattern 'import ok=true') -or
       !(Select-String -Path "$out/import.log" -Pattern 'save-scene: wrote')) {throw 'Virtual import or save failed'}
    python -B tools/migrate_mountain.py verify "$out/MountainVirtual.scene" | Tee-Object "$out/verification.txt"
    if($LASTEXITCODE){throw 'Independent Mountain verification failed'}
} finally {
    $env:LOCALAPPDATA=$previousLocal
    Pop-Location
}
