# Run in an interactive, disposable Windows profile. This exercises the actual
# per-user uninstall key and shell shortcuts, even with a custom /DIR.
[CmdletBinding(DefaultParameterSetName='Install')]
param(
    [Parameter(Mandatory,ParameterSetName='Install')]
    [Parameter(Mandatory,ParameterSetName='Preview')][string]$Setup,
    [Parameter(ParameterSetName='Install')][string]$PreviousSetup,
    [Parameter(ParameterSetName='Install')][switch]$SilentFirst,
    [Parameter(Mandatory,ParameterSetName='Preview')][switch]$PreviewOnly,
    [Parameter(Mandatory,ParameterSetName='Portable')][string]$PortableOnly
)
$ErrorActionPreference = 'Stop'
if ($PortableOnly) {
    $portable = (Resolve-Path -LiteralPath $PortableOnly).Path
} else {
    $Setup = (Resolve-Path -LiteralPath $Setup).Path
    $portable = Join-Path (Split-Path -Parent $Setup) 'portable'
}
$version = (Get-Content -LiteralPath "$portable\config\isolith.version" -Raw).Trim()
$initialSetup = $Setup
$initialPackage = $portable
$initialVersion = $version
if ($PreviousSetup) {
    $initialSetup = (Resolve-Path -LiteralPath $PreviousSetup).Path
    $initialPackage = Join-Path (Split-Path -Parent $initialSetup) 'portable'
    $initialVersion = (Get-Content -LiteralPath "$initialPackage\config\isolith.version" -Raw).Trim()
    if ([version]$initialVersion -ge [version]$version) { throw 'Expected an older setup and its portable folder.' }
}
$reg = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\ISOLITH.Editor_is1'
$start = Join-Path ([Environment]::GetFolderPath('Programs')) 'ISOLITH Editor.lnk'
$desktop = Join-Path ([Environment]::GetFolderPath('DesktopDirectory')) 'ISOLITH Editor.lnk'
$existing = @($start,$desktop,$reg,$reg.Replace('HKCU:', 'HKLM:'),"$env:LOCALAPPDATA\Programs\ISOLITH",
    "$env:LOCALAPPDATA\ISOLITH", "$env:APPDATA\ISOLITH")
foreach ($path in $existing) {
    if (Test-Path -LiteralPath $path) { throw "Existing ISOLITH data or installation at $path. Use a fresh profile." }
}
if (![Environment]::Is64BitProcess -or (Get-Process -Name VoxelEditor -ErrorAction SilentlyContinue)) {
    throw 'Use x64 PowerShell. Ensure no VoxelEditor processes are running.'
}
$test = Join-Path (Split-Path -Parent $PSScriptRoot) ('artifacts\wave3-validation\' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
$nonAscii = 'Essai ' + [char]0x5C71 + [char]0x00E9
$app = if ($PortableOnly) { $portable } else { "$test\$nonAscii\ISOLITH Editor" }
$exe = "$app\VoxelEditor.exe"
$userDir = "$test\Local $nonAscii"
$data = "$userDir\ISOLITH\Editor"
$cwd = "$test\Unrelated directory"
$project = "$test\Project $nonAscii"
$scene = "$project\Brush.scene"
[void](New-Item -ItemType Directory -Path $test)
[void](New-Item -ItemType Directory -Path $userDir,$cwd,$project)
function Write-Result([string]$Text) {
    $Text | Tee-Object -FilePath "$test\results.log" -Append
}
if ($Setup) { Write-Result "Testing $Setup SHA256 $((Get-FileHash -LiteralPath $Setup).Hash)" }
if ($PreviousSetup) { Write-Result "Upgrading from $initialSetup SHA256 $((Get-FileHash -LiteralPath $initialSetup).Hash)" }
Write-Result "Destination $app, local data $userDir, working directory $cwd"

# Only send window messages to windows belonging to the processes under test.
Add-Type -AssemblyName System.Drawing
if (!('DeploymentWindow' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Text;
using System.Runtime.InteropServices;
public static class DeploymentWindow {
    private delegate bool Visitor(IntPtr hwnd, IntPtr param);
    [DllImport("user32")] static extern bool EnumWindows(Visitor callback, IntPtr param);
    [DllImport("user32")] static extern bool EnumChildWindows(IntPtr window, Visitor callback, IntPtr param);
    [DllImport("user32")] static extern bool IsWindowVisible(IntPtr hwnd);
    [DllImport("user32")] static extern bool IsWindowEnabled(IntPtr hwnd);
    [DllImport("user32")] static extern int GetWindowThreadProcessId(IntPtr hwnd, out int pid);
    [DllImport("user32", CharSet=CharSet.Unicode)] static extern int GetClassName(IntPtr hwnd, StringBuilder s, int max);
    [DllImport("user32", CharSet=CharSet.Unicode)] static extern int GetWindowText(IntPtr hwnd, StringBuilder s, int max);
    [DllImport("user32", CharSet=CharSet.Unicode)] static extern IntPtr SendMessage(IntPtr hwnd, uint msg, int w, StringBuilder text);
    [DllImport("user32")] static extern bool PostMessage(IntPtr hwnd, uint msg, int w, int l);
    [DllImport("user32")] static extern IntPtr GetDlgItem(IntPtr hwnd, int id);
    [DllImport("user32")] static extern bool GetWindowRect(IntPtr hwnd, [Out] int[] rect);
    [DllImport("user32")] public static extern bool PrintWindow(IntPtr hwnd, IntPtr dc, int flags);
    [DllImport("user32")] public static extern IntPtr SetThreadDpiAwarenessContext(IntPtr context);
    public static IntPtr Find(int id, string name, string title) {
        IntPtr found = IntPtr.Zero;
        EnumWindows(delegate(IntPtr h, IntPtr param) {
            int pid;
            GetWindowThreadProcessId(h, out pid);
            if (pid != id || !IsWindowVisible(h)) return true;
            var s = new StringBuilder(512);
            GetClassName(h, s, s.Capacity);
            if (s.ToString() != name) return true;
            GetWindowText(h, s, s.Capacity);
            if (!s.ToString().Contains(title)) return true;
            found = h;
            return false;
        }, IntPtr.Zero);
        return found;
    }
    public static int[] Rect(IntPtr h) {
        var r = new int[4];
        if (!GetWindowRect(h, r)) throw new Exception("Window unavailable");
        return r;
    }
    public static bool Advance(IntPtr wizard) {
        bool clicked = false;
        EnumChildWindows(wizard, delegate(IntPtr h, IntPtr param) {
            if (!IsWindowVisible(h) || !IsWindowEnabled(h)) return true;
            var s = new StringBuilder(256);
            GetClassName(h, s, s.Capacity);
            if (!s.ToString().EndsWith("Button")) return true;
            SendMessage(h, 13, s.Capacity, s);
            string text = s.ToString().Replace("&","").Trim();
            if (text == "Next >" || text == "Next" || text == "Install" || text == "Finish")
                clicked = PostMessage(h, 0xF5, 0, 0);
            return !clicked;
        }, IntPtr.Zero);
        return clicked;
    }
    public static void Close(IntPtr h) { PostMessage(h, 0x10, 0, 0); }
    public static bool ConfirmCancel(int pid) {
        IntPtr dialog = Find(pid, "#32770", "ISOLITH");
        if (dialog == IntPtr.Zero) dialog = Find(pid, "#32770", "Exit Setup");
        if (dialog == IntPtr.Zero) return false;
        var yes = GetDlgItem(dialog, 6);
        return yes != IntPtr.Zero && PostMessage(yes, 0xF5, 0, 0);
    }
}
'@
}
function Save-Window([IntPtr]$Window,[string]$Name) {
    $old = [DeploymentWindow]::SetThreadDpiAwarenessContext([IntPtr](-4))
    try {
        $rect = [DeploymentWindow]::Rect($Window)
        $image = [Drawing.Bitmap]::new(($rect[2]-$rect[0]),($rect[3]-$rect[1]),[Drawing.Imaging.PixelFormat]::Format24bppRgb)
        $graphics = [Drawing.Graphics]::FromImage($image)
        $dc = $graphics.GetHdc()
        try {
            if (![DeploymentWindow]::PrintWindow($Window,$dc,2)) { throw "Could not capture $Name" }
        } finally {
            $graphics.ReleaseHdc($dc)
            $graphics.Dispose()
        }
        $image.Save("$test\$Name.png",[Drawing.Imaging.ImageFormat]::Png)
    } finally {
        if ($image) { $image.Dispose() }
        [void][DeploymentWindow]::SetThreadDpiAwarenessContext($old)
    }
}
function Confirm-Exit($Process,[string]$Name) {
    if (!$Process.WaitForExit(90000)) { throw "$Name timed out" }
    Write-Result "$Name exit code $($Process.ExitCode)"
    if ($Process.ExitCode -ne 0) { throw "$Name failed" }
}
function Invoke-Wizard {
    $setupProcess = Start-Process $initialSetup "/DIR=""$app"" /LOG=""$test\interactive.log""" -PassThru
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $clicks = 0
    $child = $null
    while (!$setupProcess.HasExited -and $timer.Elapsed.TotalSeconds -lt 60) {
        if (!$child) {
            $child = Get-CimInstance Win32_Process -Filter "ParentProcessId=$($setupProcess.Id)" |
                Where-Object Name -Like '*.tmp' | Select-Object -First 1
        }
        if ($child) {
            $wizard = [DeploymentWindow]::Find($child.ProcessId,'TWizardForm','ISOLITH')
            if ($wizard -ne [IntPtr]::Zero) {
                if (!$clicks) { Save-Window $wizard 'setup' }
                if ($PreviewOnly) {
                    if (!$clicks) { [DeploymentWindow]::Close($wizard); $clicks++ }
                    else { [void][DeploymentWindow]::ConfirmCancel($child.ProcessId) }
                } elseif ([DeploymentWindow]::Advance($wizard)) { $clicks++ }
            }
        }
        Start-Sleep -Milliseconds 400
    }
    if ($PreviewOnly) {
        if (!$setupProcess.HasExited -or $setupProcess.ExitCode -ne 2 -or $clicks -ne 1 -or
            (Test-Path -LiteralPath $reg) -or (Test-Path -LiteralPath $app)) { throw 'Preview cancellation failed' }
        Write-Result 'Setup preview cancelled before installation, exit 2'
        return
    }
    Confirm-Exit $setupProcess 'Interactive setup'
    if ($clicks -lt 2) { throw 'Expected to navigate the wizard' }
}
function Confirm-Installed([bool]$DesktopIcon, [string]$Package, [string]$ExpectedVersion) {
    $entry = Get-ItemProperty -LiteralPath $reg
    if ($entry.DisplayName -ne 'ISOLITH Editor' -or $entry.DisplayVersion -ne $ExpectedVersion -or
        $entry.InstallLocation.TrimEnd('\') -ne $app) { throw 'Unexpected Installed Apps entry' }
    if (Get-Process -Name VoxelEditor -ErrorAction SilentlyContinue) { throw 'Unexpected editor launch' }
    if ((Test-Path -LiteralPath $desktop) -ne $DesktopIcon) { throw 'Unexpected desktop icon state' }
    # WScript.Shell converts some Unicode characters to '?' when reading
    # TargetPath. Inspect the same Unicode link that Explorer launches.
    $shell = New-Object -ComObject Shell.Application
    foreach ($link in $start,$desktop) {
        if (!$DesktopIcon -and $link -eq $desktop) { continue }
        $folder = $shell.Namespace((Split-Path -Parent $link))
        $target = $folder.ParseName((Split-Path -Leaf $link)).GetLink
        if ($target.Path -ne $exe -or $target.Arguments -or $target.WorkingDirectory -ne $app) {
            throw "Unexpected shortcut $link"
        }
        Write-Result "$link -> $($target.Path)"
    }
    foreach ($file in Get-ChildItem -LiteralPath $Package -Recurse -File) {
        $dest = $app + $file.FullName.Substring($Package.Length)
        if ((Get-FileHash -LiteralPath $file.FullName).Hash -ne (Get-FileHash -LiteralPath $dest).Hash) {
            throw "Installation differs from portable distribution at $dest"
        }
    }
    Write-Result "Installed Apps $($entry.DisplayName) $ExpectedVersion, payload verified, editor SHA256 $((Get-FileHash -LiteralPath $exe).Hash)"
}
function Invoke-DeploymentEditor([string]$Name,[string]$Options) {
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $interactive = $Name -in 'shortcut','portable','no-splash'
    $expectSplash = $Name -in 'shortcut','portable'
    $oldPath = $env:PATH
    $oldData = $env:LOCALAPPDATA
    $cuda = $env:CUDA_PATH
    $cudaHome = $env:CUDA_HOME
    try {
        $env:LOCALAPPDATA = $userDir
        $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
        $env:CUDA_PATH = $env:CUDA_HOME = $null
        if ($Name -eq 'shortcut') {
            $editor = Start-Process -FilePath $start -WorkingDirectory $cwd -PassThru
        } elseif ($Name -eq 'portable') {
            $editor = Start-Process -FilePath $exe -WorkingDirectory $cwd -PassThru
        } elseif ($Name -eq 'no-splash') {
            $editor = Start-Process -FilePath $exe -ArgumentList '--no-splash' -WorkingDirectory $cwd -PassThru
        } else {
            $flags = "--headless-size 960 540 --exit-after-frame 300 --capture-dir ""$test\$Name"" $Options"
            $editor = Start-Process -FilePath $exe -ArgumentList $flags -WorkingDirectory $cwd -PassThru
        }
    } finally {
        $env:LOCALAPPDATA = $oldData
        $env:PATH = $oldPath
        $env:CUDA_PATH = $cuda
        $env:CUDA_HOME = $cudaHome
    }
    if (!$editor -or $editor.Path -ne $exe) { throw 'Expected the staged editor to launch' }
    try {
        $sawSplash = $false
        while (!$editor.HasExited -and $timer.Elapsed.TotalSeconds -lt 90) {
            $splash = [DeploymentWindow]::Find($editor.Id,'ISOLITHStartup','ISOLITH')
            if ($splash -ne [IntPtr]::Zero -and !$sawSplash) {
                if (!$expectSplash) { throw "Unexpected splash in $Name run" }
                Save-Window $splash 'splash'
                $sawSplash = $true
            }
            if ($interactive -and $splash -eq [IntPtr]::Zero) {
                $window = [DeploymentWindow]::Find($editor.Id,'DX12WindowClass','ISOLITH Editor')
                if ($window -ne [IntPtr]::Zero) {
                    if ($expectSplash -and !$sawSplash) { throw 'Did not see the startup splash' }
                    if (!$expectSplash -and $timer.Elapsed.TotalSeconds -lt 12) {
                        Start-Sleep -Milliseconds 50
                        continue
                    }
                    Write-Result "Splash observed $sawSplash, editor visible at $($timer.ElapsedMilliseconds) ms"
                    Start-Sleep -Seconds 4
                    if ($expectSplash) { Save-Window $window 'editor' }
                    [DeploymentWindow]::Close($window)
                    break
                }
            }
            Start-Sleep -Milliseconds 40
        }
        Confirm-Exit $editor $Name
    } finally {
        if (!$editor.HasExited) { $editor.Kill(); $editor.WaitForExit() }
    }
    Copy-Item -LiteralPath "$data\logs\engine.log" -Destination "$test\$Name.log"
    $log = Get-Content -LiteralPath "$test\$Name.log" -Raw -Encoding UTF8
    if ($expectSplash -ne $log.Contains('First editor frame presented.')) {
        throw "Unexpected splash handoff in $Name"
    }
    if ($log -notmatch 'DX12 Compute' -or $log -notmatch 'EditorApp ready' -or
        !$log.Contains("Content root: $data") -or
        $log -notmatch 'finished with status 0' -or $log -match 'uncovered [1-9]|broken chains [1-9]|overflow [1-9]|device lost|failed to') {
        throw "Unexpected log for $Name"
    }
    if (!$interactive -and ($log -notmatch 'GPU 300 .*drawn [1-9]' -or !(Test-Path -LiteralPath "$test\$Name\frame-300.png"))) {
        throw "Missing GPU draws or capture for $Name"
    }
}
function Get-PreservedFiles {
    Get-ChildItem -LiteralPath $project,$data -File -Recurse | Get-FileHash
}
function Confirm-PreservedFiles($Files) {
    foreach ($file in $Files) {
        if ((Get-FileHash -LiteralPath $file.Path).Hash -ne $file.Hash) { throw "Changed $($file.Path)" }
    }
    Write-Result "Verified preservation of $($Files.Count) files"
}
function Save-BrushProject {
    Invoke-DeploymentEditor 'save' "--exercise-authoring --voxelize-layer 100 --voxelize-after 18 --save-scene ""$scene"" --save-after 210"
    $snapshot = (Get-Content -LiteralPath $scene -Raw -Encoding UTF8 | ConvertFrom-Json).voxelSnapshot
    $files = $snapshot.files.PSObject.Properties.Name
    if ($snapshot.revision -ne 38 -or 'edits.vxd' -notin $files -or !($files -match '\.voxel$')) {
        throw 'Missing brush revision, journal or voxel sidecar'
    }
    Write-Result "Saved revision $($snapshot.revision), $files"
}
function Confirm-BrushProject {
    Invoke-DeploymentEditor 'reload' "--scene ""$scene"""
    $hash = (Get-FileHash -LiteralPath "$test\save\frame-300.png").Hash
    if ((Get-FileHash -LiteralPath "$test\reload\frame-300.png").Hash -ne $hash) { throw 'Reopened scene pixels changed' }
    Write-Result "Reopened project rendered identical frame 300, SHA256 $hash"
    if (Get-ChildItem -LiteralPath $cwd -Force) { throw 'Unexpected files in launch directory' }
}
if ($PortableOnly) {
    Write-Result "Portable editor SHA256 $((Get-FileHash -LiteralPath $exe).Hash)"
    Invoke-DeploymentEditor 'portable'
    Invoke-DeploymentEditor 'no-splash'
    Save-BrushProject
    Confirm-BrushProject
    Write-Result 'PASS. Portable startup, --no-splash, save and reload.'
    return
}
if ($PreviewOnly) {
    Invoke-Wizard
    return
}
$silent = '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART'
try {
    if ($SilentFirst) {
        $install = Start-Process $initialSetup "$silent /SP- /DIR=""$app"" /LOG=""$test\silent.log""" -PassThru
        Confirm-Exit $install 'Fresh silent setup'
    } else {
        Invoke-Wizard
    }
    Confirm-Installed $false $initialPackage $initialVersion
    Invoke-DeploymentEditor 'shortcut'
    Save-BrushProject
    # Check that the installer owns only its own files, even inside {app}.
    $unmanaged = "$app\unmanaged.scene"
    Copy-Item -LiteralPath $scene -Destination $unmanaged
    $expectedHash = (Get-FileHash -LiteralPath $unmanaged).Hash
    $before = Get-PreservedFiles
    $before | Export-Csv -LiteralPath "$test\before-upgrade.csv" -NoTypeInformation -Encoding UTF8
    $upgrade = Start-Process $Setup "$silent /SP- /TASKS=desktopicon /LOG=""$test\upgrade.log""" -PassThru
    Confirm-Exit $upgrade "Silent in-place setup $initialVersion to $version"
    Confirm-Installed $true $portable $version
    Confirm-PreservedFiles $before
    Confirm-BrushProject
    $before = Get-PreservedFiles
    $before | Export-Csv -LiteralPath "$test\before-uninstall.csv" -NoTypeInformation -Encoding UTF8
} finally {
    if (Test-Path -LiteralPath "$app\unins000.exe") {
        $uninstaller = Start-Process "$app\unins000.exe" "$silent /LOG=""$test\uninstall.log""" -PassThru
        Confirm-Exit $uninstaller 'Silent uninstall'
        Start-Sleep -Seconds 2
    }
}
Confirm-PreservedFiles $before
foreach ($path in $existing) {
    if (Test-Path -LiteralPath $path) { throw "Unexpected residue at $path" }
}
if ((Get-FileHash -LiteralPath $unmanaged).Hash -ne $expectedHash -or
    @(Get-ChildItem -LiteralPath $app -Force -Recurse -File).Count -ne 1) {
    throw 'Uninstall changed an unmanaged file or left installed files behind.'
}
Write-Result "PASS. Installation and shortcuts removed, user data retained in $test"
