#requires -Version 7.3
[CmdletBinding()]
param(
    [Parameter(Position=0,Mandatory)][ValidateSet('status','build','checkout','acquire','hold','release','cleanup','retire','publish','benchmark')]
    [string]$Action,
    [ValidatePattern('^S0[1-6]$')][string]$Slot,
    [string]$Session, [string]$Branch, [string]$Base='HEAD',
    [string]$Stage, [scriptblock]$Smoke, [scriptblock]$Run,
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]*$')][string]$Worker,
    [switch]$IdleVerified,
    [ValidateSet('Wave6','Wave8.2','Wave8.2.1','Wave8.3','0.8.3')][string]$PublicationWave='Wave6',
    [string]$Root=$(if (Test-Path -LiteralPath 'E:\') {'E:\ISOLITH\Slots'} else {'C:\ISOLITH\Slots'})
)
$ErrorActionPreference='Stop'
$Root=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Root)

function Assert-PlainPath([string]$Path) {
    $part=[IO.Path]::GetFullPath($Path)
    while ($part) {
        $item=Get-Item -LiteralPath $part -Force -ErrorAction SilentlyContinue
        if ($item -and ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Refuse reparse point $part"
        }
        $part=[IO.Path]::GetDirectoryName($part)
    }
}
function Get-PlainFiles([string]$Directory) {
    Assert-PlainPath $Directory
    foreach ($entry in Get-ChildItem -LiteralPath $Directory -Force) {
        if ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) {throw "Unsafe link $entry"}
        if ($entry.PSIsContainer) {Get-PlainFiles $entry.FullName} else {$entry}
    }
}
function Invoke-ProjectGit {
    $PSNativeCommandUseErrorActionPreference=$false
    $output=git --no-optional-locks @args
    if ($LASTEXITCODE) {throw "git $args failed"}
    $output
}
function Invoke-Exclusive([string]$Path,[scriptblock]$Task) {
    Assert-PlainPath $Path
    $guard=[IO.File]::Open($Path,'OpenOrCreate','ReadWrite','None')
    try {& $Task} finally {$guard.Dispose()}
}
function Write-AtomicJson($Path,$Value,[bool]$Replace) {
    $temp="$Path.$([guid]::NewGuid()).tmp"
    [IO.File]::WriteAllText($temp,($Value | ConvertTo-Json -Depth 10))
    [IO.File]::Move($temp,$Path,$Replace)
}
function Get-FileMap($Directory) {
    $map=[ordered]@{}
    foreach ($item in Get-PlainFiles $Directory) {
        $name=[IO.Path]::GetRelativePath($Directory,$item.FullName).Replace('\','/')
        $map[$name]=(Get-FileHash -LiteralPath $item.FullName).Hash
    }
    $map
}
function Assert-Matches($Directory,$Expected) {
    $actual=Get-FileMap $Directory
    if ($actual.Count -ne $Expected.Count) {throw 'File count mismatch'}
    foreach ($key in $Expected.Keys) {
        if ($actual[$key] -ne $Expected[$key]) {throw "Checksum mismatch $key"}
    }
}
function Publish-Isolith {
    if (!$Smoke -or !$Stage) {throw 'Stage and extracted-package Smoke script block required'}
    $inputPath=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Stage)
    if (!$inputPath.StartsWith("$homePath\",[StringComparison]::OrdinalIgnoreCase)) {throw 'Stage outside slot'}
    Assert-PlainPath $inputPath
    $checkout=Join-Path $homePath 'integration'
    Assert-PlainPath $checkout
    $head=Invoke-ProjectGit -C $checkout rev-parse HEAD
    if ((Invoke-ProjectGit -C $checkout branch --show-current) -ne $lease.branch -or
        (Invoke-ProjectGit -C $checkout status --porcelain)) {throw 'Integration must be clean on leased branch'}
    $packages=@(Get-ChildItem -LiteralPath $inputPath -File -Filter '*.zip')
    if ($packages.Count -ne 2) {throw 'Stage must include exactly two top-level ZIPs'}
    $files=Get-FileMap $inputPath
    $manifestName=$PublicationWave.ToLowerInvariant()+'-manifest.json'
    if ($files.Contains($manifestName)) {throw 'Reserved manifest name'}
    $dest=Join-Path 'C:\VoxelEngine\artifacts\ISOLITH' $PublicationWave
    Assert-PlainPath $dest
    [void][IO.Directory]::CreateDirectory($dest)
    $published=Join-Path $dest $head
    if (Test-Path -LiteralPath $published) {throw 'Revision already published'}
    $key=[guid]::NewGuid().ToString()
    $staging=Join-Path $dest ".stage-$key"
    $checks=Join-Path $homePath ".checks-$key"
    Copy-Item -LiteralPath $inputPath -Destination $staging -Recurse -Force
    Assert-Matches $staging $files
    $results=@()
    foreach ($zip in $packages) {
        $testPath=Join-Path $checks $zip.BaseName
        [IO.Compression.ZipFile]::ExtractToDirectory((Join-Path $staging $zip.Name),$testPath)
        if ($PublicationWave -eq '0.8.3') {
            $result=& $Smoke $testPath $zip.Name
            if (!$result -or $result.build.commit -ne $head) {throw "Invalid smoke receipt for $($zip.Name)"}
            $results+=$result
        } else {
            & $Smoke $testPath $zip.Name
        }
    }
    if ($results.Count) {
        $report='Reports/smoke.json'
        if ($files.Contains($report)) {throw 'Reserved smoke report name'}
        Write-AtomicJson "$staging/$report" $results $false
        $files[$report]=(Get-FileHash -LiteralPath "$staging/$report").Hash
    }
    Write-AtomicJson "$staging\$manifestName" ([ordered]@{commit=$head;base=$lease.base;sha256=$files;
        packages=$packages.Name;smoke='passed';utc=[datetime]::UtcNow}) $false
    $files[$manifestName]=(Get-FileHash -LiteralPath "$staging\$manifestName").Hash
    [IO.Directory]::Move($staging,$published)
    Assert-Matches $published $files
    $pointer=Join-Path $dest 'latest.json'
    Assert-PlainPath $pointer
    Write-AtomicJson $pointer @{commit=$head;manifest="$head/$manifestName";
        sha256=$files[$manifestName]} $true
    [pscustomobject]@{published=$published;verifiedExtractions=$checks}
}

Assert-PlainPath $Root
if ($Action -eq 'cleanup') {
    python -B "$PSScriptRoot/isolith_inventory.py" $Base
    if ($LASTEXITCODE) {throw 'Incomplete inventory'}
    return
}
function Get-IsolithWorktreePaths {
    Invoke-ProjectGit worktree list --porcelain | Where-Object { $_ -like 'worktree *' } |
            ForEach-Object {$_.Substring(9).Replace('/','\')}
}
function Update-IsolithRegistry {
    [void][IO.Directory]::CreateDirectory($Root)
    $registry=Join-Path $Root 'registry.json'
    Assert-PlainPath $registry
    $guard=Join-Path $Root 'registry.lock'
    Assert-PlainPath $guard
    for ($i=0;;$i++) {
        try {$handle=[IO.File]::Open($guard,'OpenOrCreate','ReadWrite','None'); break}
        catch [IO.IOException] {if ($i -ge 100) {throw}; Start-Sleep -Milliseconds 50}
    }
    try {
        $paths=@(Get-IsolithWorktreePaths)
        $rows=foreach ($id in 'S01','S02','S03','S04','S05','S06') {
            $dir=Join-Path $Root $id
            $file="$dir.lease.json"
            Assert-PlainPath $file
            Assert-PlainPath $dir
            $trees=@($paths | Where-Object { $_ -eq $dir -or $_.StartsWith("$dir\",[StringComparison]::OrdinalIgnoreCase) })
            $entry=if (Test-Path -LiteralPath $file) {Get-Content -Raw -LiteralPath $file | ConvertFrom-Json}
            $state=if ($entry.state -eq 'active') {'LEASED'}
                elseif ($entry.state) {$entry.state.ToUpperInvariant()}
                elseif ($trees.Count -or (Test-Path -LiteralPath $dir)) {'UNMANAGED'} else {'FREE'}
            [ordered]@{
                slot=$id; path=$dir; state=$state; repository=$entry.repository
                owner=$entry.owner; session=$entry.session; branch=$entry.branch; base=$entry.base
                worktrees=$trees; created=$entry.utc
                updated=if ($entry) {(Get-Item -LiteralPath $file).LastWriteTimeUtc}
                build="$dir\integration\out"; evidence=if ($entry.layout -eq 2) {"$dir\reports"} else {$dir}
                sharedAssets="$($paths[0])\assets"; commonGit=$common
                gpuOwner=if ($state -eq 'BENCHMARKING') {$entry.session}
            }
        }
        Write-AtomicJson $registry ([ordered]@{updated=[datetime]::UtcNow; slots=$rows
            worktrees=$paths; adapterLock="$Root\adapter.lock"; gpuOwner=@($rows.gpuOwner | Where-Object {$_})}) $true
    } finally {$handle.Dispose()}
}
function Invoke-LeasePhase([string]$State,[scriptblock]$Body) {
    $old=$lease.state
    try {
        $lease.state=$State
        Write-AtomicJson $record $lease $true
        Update-IsolithRegistry
        & $Body
    } finally {
        $lease.state=$old
        Write-AtomicJson $record $lease $true
    }
}
$common=Invoke-ProjectGit rev-parse --path-format=absolute --git-common-dir
try {

$names=if ($Slot) {$Slot.ToUpperInvariant()} else {'S01','S02','S03','S04','S05','S06'}
if ($Action -eq 'status') {
    $registered=@(Get-IsolithWorktreePaths)
    foreach ($id in $names) {
        $record=Join-Path $Root "$id.lease.json"
        $dir=Join-Path $Root $id
        Assert-PlainPath $record
        Assert-PlainPath $dir
        $hasTree=$registered | Where-Object { $_ -eq $dir -or $_.StartsWith("$dir\",[StringComparison]::OrdinalIgnoreCase) }
        if (Test-Path -LiteralPath $record) {
            $data=Get-Content -LiteralPath $record -Raw | ConvertFrom-Json
            [pscustomobject]@{slot=$id;state=$data.state;owner=$data.owner;session=$data.session;branch=$data.branch;base=$data.base}
        } else {
            [pscustomobject]@{slot=$id;state=$(if ($hasTree -or (Test-Path -LiteralPath $dir)) {'unmanaged'} else {'free'})}
        }
    }
    return
}
if (!$Session) {throw 'Session required'}
if ($Action -eq 'acquire') {
    if (!$Branch) {throw 'Branch required'}
    [void](Invoke-ProjectGit check-ref-format --branch $Branch)
    $baseId=Invoke-ProjectGit rev-parse --verify --end-of-options "$Base^{commit}"
    [void][IO.Directory]::CreateDirectory($Root)
    $registered=@(Get-IsolithWorktreePaths)
    foreach ($id in $names) {
        $record=Join-Path $Root "$id.lease.json"
        $dir=Join-Path $Root $id
        Assert-PlainPath $record
        Assert-PlainPath $dir
        if ((Test-Path -LiteralPath $record) -or (Test-Path -LiteralPath $dir)) {continue}
        if ($registered | Where-Object { $_ -eq $dir -or $_.StartsWith("$dir\",[StringComparison]::OrdinalIgnoreCase) }) {continue}
        $data=[ordered]@{layout=2;repository=$common;owner=$env:USERNAME;session=$Session;branch=$Branch;base=$baseId;state='active';utc=[datetime]::UtcNow}
        $guard="$Root\$id.lock"
        try {
            Invoke-Exclusive $guard {
                if ((Test-Path -LiteralPath $dir) -or (Test-Path -LiteralPath $record)) {throw [IO.IOException]::new('occupied')}
                Write-AtomicJson $record $data $false
                [void](New-Item -Path $dir -ItemType Directory)
            }
        } catch [IO.IOException] {continue}
        $dir
        return
    }
    throw 'No verified free slot'
}
if (!$Slot) {throw 'Specify a slot'}
$record=Join-Path $Root "$Slot.lease.json"
$homePath=Join-Path $Root $Slot
Assert-PlainPath $record
Assert-PlainPath $homePath
Invoke-Exclusive "$Root\$Slot.lock" {
    $lease=Get-Content -LiteralPath $record -Raw | ConvertFrom-Json
    if (($lease.repository -and $lease.repository.Replace("\","/") -ne $common.Replace("\","/")) -or $lease.owner -cne $env:USERNAME -or $lease.session -cne $Session -or $lease.state -notin 'active','held') {
        throw 'Unknown or foreign lease'
    }
    switch ($Action) {
        'checkout' {
            $integration=Join-Path $homePath 'integration'
            $target=$integration
            $ref=$lease.branch
            $start=$lease.base
            if ($Worker) {
                Assert-PlainPath $integration
                if ((Invoke-ProjectGit -C $integration branch --show-current) -ne $lease.branch) {throw 'Foreign integration'}
                $target=Join-Path $homePath "workers\$Worker"
                $ref="$($lease.branch)-$Worker"
                $start=Invoke-ProjectGit -C $integration rev-parse HEAD
                Invoke-ProjectGit merge-base --is-ancestor $lease.base $start
            }
            Assert-PlainPath $target
            $prior=$env:GIT_LFS_SKIP_SMUDGE
            try {
                $env:GIT_LFS_SKIP_SMUDGE='1'
                Invoke-ProjectGit worktree add --no-checkout -b $ref $target $start
                Invoke-ProjectGit -C $target sparse-checkout set --no-cone '/*' '!/assets/'
                Invoke-ProjectGit -C $target checkout
            } finally { $env:GIT_LFS_SKIP_SMUDGE=$prior }
        }
        'build' {
            if (!$Run) {throw 'Supply a Run script block'}
            Invoke-Exclusive "$Root\adapter.lock" {Invoke-LeasePhase BUILDING $Run}
        }
        'hold' {
            $lease.state='held'
            Write-AtomicJson $record $lease $true
        }
        'release' {
            if (!$IdleVerified) {throw 'Idle verification required'}
            # Never recursively clear a slot or delete the lease history.
            [IO.Directory]::Delete($homePath,$false)
            [IO.File]::Move($record,"$record.$([guid]::NewGuid()).released")
        }
        'retire' {
            if (!$Worker -or !$IdleVerified) {throw 'Worker and idle verification required'}
            $work=Join-Path $homePath "workers\$Worker"
            $integration=Join-Path $homePath 'integration'
            Assert-PlainPath $integration
            [void](Get-PlainFiles $work)
            $prefix=$lease.branch -replace '/integration$',''
            $registered=Invoke-ProjectGit worktree list --porcelain
            foreach ($target in @($integration,$work)) {
                if ($registered -notcontains "worktree $($target.Replace('\','/'))") {throw 'Unregistered worktree'}
            }
            if ((Invoke-ProjectGit -C $work branch --show-current) -notin @("$prefix/$Worker","$($lease.branch)-$Worker") -or
                (Invoke-ProjectGit -C $integration branch --show-current) -ne $lease.branch) {throw 'Branch mismatch'}
            if (Invoke-ProjectGit -C $work status --porcelain --ignored -uall) {throw 'Worktree holds local content'}
            $tip=Invoke-ProjectGit -C $work rev-parse HEAD
            Invoke-ProjectGit merge-base --is-ancestor $lease.base $tip
            Invoke-ProjectGit merge-base --is-ancestor $tip $lease.branch
            Invoke-LeasePhase RETIRING {Invoke-ProjectGit worktree remove -- $work}
        }
        'benchmark' {
            if (!$Run) {throw 'Supply a Run script block'}
            Invoke-Exclusive "$Root\adapter.lock" {Invoke-LeasePhase BENCHMARKING $Run}
        }
        'publish' {Invoke-Exclusive "$Root\adapter.lock" {Publish-Isolith}}
    }
}



} finally { Update-IsolithRegistry }
