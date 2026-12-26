#requires -Version 7.3
[CmdletBinding()]
param(
    [Parameter(Position=0,Mandatory)][ValidateSet('status','acquire','hold','release','cleanup','retire','publish','benchmark','operate','close')]
    [string]$Action,
    [ValidatePattern('^S0[1-4]$')][string]$Slot,
    [string]$Session, [string]$Branch, [string]$Base='HEAD',
    [ValidatePattern('^[a-z][a-z0-9-]*$')][string]$Topic,
    [ValidatePattern('^[0-9]+(\.[0-9]+)*$')][string]$Wave,
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9._-]*$')][string]$Series,
    [string]$ExpectedCommit, [string]$Stage, [scriptblock]$Smoke, [scriptblock]$Run,
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]*$')][string]$Worker,
    [switch]$IdleVerified,
    [string]$Root='E:\ISOLITH\Slots'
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
    if ($ExpectedCommit -and $head -cne $ExpectedCommit) {throw 'Expected commit changed'}
    if ($lease.topic -and !$Series) {throw 'Specify a review series for topic leases'}
    $packages=@(Get-ChildItem -LiteralPath $inputPath -File -Filter '*.zip')
    if ($packages.Count -ne 2) {throw 'Stage must include exactly two top-level ZIPs'}
    foreach ($zip in $packages) {
        if ($zip.BaseName -notmatch '^[A-Za-z0-9][A-Za-z0-9_.-]*$') {throw 'Unsafe archive name'}
    }
    $files=Get-FileMap $inputPath
    $manifestName=if ($Series) {'manifest.json'} else {'wave6-manifest.json'}
    if ($files.Contains($manifestName)) {throw 'Reserved manifest name'}
    if ($Series) {
        $primary=(Invoke-ProjectGit worktree list --porcelain | Select-Object -First 1).Substring(9)
        $dest=Join-Path $primary "artifacts/ISOLITH/$Series"
    } else {
        # Compatibility with the original Wave 6 review command.
        $dest='C:\VoxelEngine\artifacts\ISOLITH\Wave6'
    }
    Assert-PlainPath $dest
    if ($Series -and ((Test-Path -LiteralPath "$dest/build-manifest.json") -or
                      (Test-Path -LiteralPath "$dest/SHA256SUMS.txt"))) {
        throw 'Review series would modify an existing distribution'
    }
    [void][IO.Directory]::CreateDirectory($dest)
    $published=Join-Path $dest $head
    if (Test-Path -LiteralPath $published) {throw 'Revision already published'}
    $key=[guid]::NewGuid().ToString()
    $staging=Join-Path $dest ".stage-$key"
    $checks=Join-Path $dest ".checks-$key"
    Copy-Item -LiteralPath $inputPath -Destination $staging -Recurse -Force
    Assert-Matches $staging $files
    foreach ($zip in $packages) {
        $testPath=Join-Path $checks $zip.BaseName
        [IO.Compression.ZipFile]::ExtractToDirectory((Join-Path $staging $zip.Name),$testPath)
        $result=@(& $Smoke $testPath $zip.Name)
        if ($Series -and (!$result.Count -or $result[-1] -isnot [bool] -or !$result[-1])) {
            throw 'Smoke must explicitly return true on success'
        }
        $result
    }
    if ((Invoke-ProjectGit -C $checkout rev-parse HEAD) -ne $head) {throw 'Integration advanced'}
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
$names=if ($Slot) {$Slot.ToUpperInvariant()} else {'S01','S02','S03','S04'}
if ($Action -eq 'status') {
    foreach ($id in $names) {
        $record=Join-Path $Root "$id.lease.json"
        $dir=Join-Path $Root $id
        Assert-PlainPath $record
        Assert-PlainPath $dir
        if (Test-Path -LiteralPath $record) {
            $data=Get-Content -LiteralPath $record -Raw | ConvertFrom-Json
            [pscustomobject]@{slot=$id;state=$data.state;owner=$data.owner;session=$data.session;branch=$data.branch;base=$data.base}
        } else {
            [pscustomobject]@{slot=$id;state=$(if (Test-Path -LiteralPath $dir) {'unmanaged'} else {'free'})}
        }
    }
    return
}
if (!$Session) {throw 'Session required'}
if ($Action -eq 'acquire') {
    if (!$Branch) {throw 'Branch required'}
    [void](Invoke-ProjectGit check-ref-format --branch $Branch)
    if ($Topic -and (!$Wave -or $Branch -cne "work/$Topic/$Wave/integration")) {throw 'Topic mismatch'}
    $baseId=Invoke-ProjectGit rev-parse --verify --end-of-options "$Base^{commit}"
    [void][IO.Directory]::CreateDirectory($Root)
    foreach ($id in $names) {
        $record=Join-Path $Root "$id.lease.json"
        $dir=Join-Path $Root $id
        Assert-PlainPath $record
        Assert-PlainPath $dir
        if ((Test-Path -LiteralPath $record) -or (Test-Path -LiteralPath $dir)) {continue}
        $data=[ordered]@{owner=$env:USERNAME;session=$Session;branch=$Branch;base=$baseId;state='active';utc=[datetime]::UtcNow}
        $data.repository=Invoke-ProjectGit rev-parse --path-format=absolute --git-common-dir
        if ($Topic) {$data.topic=$Topic; $data.wave=$Wave}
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
    if ($lease.owner -cne $env:USERNAME -or $lease.session -cne $Session -or $lease.state -notin 'active','held') {
        throw 'Unknown or foreign lease'
    }
    if ($lease.repository -and $lease.repository -ne (Invoke-ProjectGit rev-parse --path-format=absolute --git-common-dir)) {
        throw 'Foreign repository'
    }
    Assert-PlainPath $homePath
    switch ($Action) {
        'operate' {
            if (!$Run -or !$lease.topic) {throw 'Topic lease and operation required'}
            & $Run $lease $homePath
        }
        'close' {
            if (!$IdleVerified -or !$lease.topic -or $lease.topic -cne $Topic -or $lease.branch -cne "work/$Topic/$($lease.wave)/integration") {
                throw 'Expected an idle owned topic lease'
            }
            $tree=Join-Path $homePath 'integration'
            $registered=Invoke-ProjectGit worktree list --porcelain
            if ($registered -notcontains "worktree $($tree.Replace('\','/'))") {throw 'Unregistered integration'}
            [void](Get-PlainFiles $homePath)
            $entries=@(Get-ChildItem -LiteralPath $homePath -Force)
            if ($entries.Count -ne 1 -or $entries[0].FullName -ne $tree) {throw 'Archive outputs and retire workers first'}
            if ((Invoke-ProjectGit -C $tree branch --show-current) -cne $lease.branch -or
                (Invoke-ProjectGit -C $tree status --porcelain --ignored -uall)) {throw 'Unexpected branch or local content'}
            $tip=Invoke-ProjectGit -C $tree rev-parse HEAD
            Invoke-ProjectGit merge-base --is-ancestor $lease.base $tip
            Invoke-ProjectGit merge-base --is-ancestor $tip "refs/heads/feature/$Topic"
            Invoke-ProjectGit worktree remove -- $tree
            [IO.Directory]::Delete($homePath,$false)
            [IO.File]::Move($record,"$record.$([guid]::NewGuid()).released")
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
            if ((Invoke-ProjectGit -C $work branch --show-current) -ne "$prefix/$Worker" -or
                (Invoke-ProjectGit -C $integration branch --show-current) -ne $lease.branch) {throw 'Branch mismatch'}
            if (Invoke-ProjectGit -C $work status --porcelain --ignored -uall) {throw 'Worktree holds local content'}
            $tip=Invoke-ProjectGit -C $work rev-parse HEAD
            Invoke-ProjectGit merge-base --is-ancestor $lease.base $tip
            Invoke-ProjectGit merge-base --is-ancestor $tip $lease.branch
            Invoke-ProjectGit worktree remove -- $work
            $workers=Join-Path $homePath 'workers'
            if (!(Get-ChildItem -LiteralPath $workers -Force)) {[IO.Directory]::Delete($workers,$false)}
        }
        'benchmark' {
            if (!$Run) {throw 'Supply a Run script block'}
            Invoke-Exclusive "$Root\adapter.lock" $Run
        }
        'publish' {Invoke-Exclusive "$Root\adapter.lock" {Publish-Isolith}}
    }
}


