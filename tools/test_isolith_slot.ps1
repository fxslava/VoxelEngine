#requires -Version 7.3
param([Parameter(Mandatory)][string]$FixtureParent)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$script=Join-Path $PSScriptRoot 'isolith_slot.ps1'
$fixture=Join-Path ([IO.Path]::GetFullPath($FixtureParent)) "test-$([guid]::NewGuid())"
$slots=Join-Path $fixture 'slots'
$repo=Join-Path $fixture 'repo'
$session=[guid]::NewGuid().ToString()
$opts=@{Root=$slots;Session=$session;Slot='S01'}
function Confirm-Rejection([scriptblock]$Test,[string]$Reason) {
    try {& $Test}
    catch {
        if ($_.Exception.Message -notmatch $Reason) {throw}
        "Rejected $Reason"
        return
    }
    throw "Not rejected ($Reason)"
}
[void][IO.Directory]::CreateDirectory($repo)
Push-Location $repo
try {
    git init -q -b fixture/base
    git config user.name Fixture
    git config user.email fixture@example.invalid
    '*.tmp' | Set-Content .gitignore
    [void][IO.Directory]::CreateDirectory("$repo/assets")
    'demo' | Set-Content "$repo/assets/example"
    git add .gitignore assets/example
    git commit -q -m init
    $homeDir=& $script acquire @opts -Branch fixture/integration
    if ((& $script status -Root $slots -Slot S01).state -ne 'active') {throw 'Bad state'}
    Confirm-Rejection {& $script acquire @opts -Branch fixture/integration} 'No verified free slot'
    Confirm-Rejection {& $script hold -Root $slots -Session wrong -Slot S01} 'foreign lease'
    Confirm-Rejection {& $script retire @opts -Worker '../old' -IdleVerified} 'validate'
    $worker="$homeDir\workers\example"
    $integration="$homeDir\integration"
    & $script checkout @opts
    & $script checkout @opts -Worker example
    foreach ($tree in @($integration,$worker)) {
        if ((Test-Path "$tree/assets") -or !(Test-Path "$tree/.gitignore")) {throw 'Expected sparse tree'}
    }
    Confirm-Rejection {& $script release @opts -IdleVerified} 'not empty|directory|каталог'
    Confirm-Rejection {& $script retire @opts -Worker example} 'Idle verification'
    $retire={& $script retire @opts -Worker example -IdleVerified}
    'ignore' | Set-Content "$worker\test.tmp"
    Confirm-Rejection $retire 'local content'
    Remove-Item -LiteralPath "$worker\test.tmp"
    'new data' | Set-Content "$worker\new"
    Confirm-Rejection $retire 'local content'
    git -C "$worker" add new
    git -C "$worker" commit -q -m pending
    Confirm-Rejection $retire 'merge-base'
    git -C "$integration" merge -q --ff-only fixture/integration-example
    'edited' | Set-Content "$worker\new"
    Confirm-Rejection $retire 'local content'
    'new data' | Set-Content "$worker\new"
    $junction="$worker\link"
    [void](New-Item -ItemType Junction -Path $junction -Target $integration)
    Confirm-Rejection $retire 'Unsafe link'
    [IO.Directory]::Delete($junction,$false)
    & $retire
    if ((Test-Path -LiteralPath $worker) -or !(Test-Path -LiteralPath "$integration\new")) {throw 'Bad retirement'}
    git worktree remove -- "$integration"
    [IO.Directory]::Delete("$homeDir\workers",$false)
    & $script hold @opts
    if ((& $script status -Root $slots -Slot S01).state -ne 'held') {throw 'Hold failed'}
    & $script release @opts -IdleVerified
    if ((& $script status -Root $slots -Slot S01).state -ne 'free') {throw 'Release failed'}
    "PASS, inspection fixture $fixture"
} finally {Pop-Location}
