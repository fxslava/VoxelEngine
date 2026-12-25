[CmdletBinding()]
param(
    [switch]$Clean,
    [ValidateRange(1,64)][int]$Jobs = 4,
    [string]$DependencyCache,
    [switch]$Package
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root 'out\build\editor-dx12'
$logs = Join-Path $root 'artifacts\Logs'
[void][IO.Directory]::CreateDirectory($logs)
$log = Join-Path $logs ("build-{0}.log" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
if ($DependencyCache) { $DependencyCache = (Resolve-Path -LiteralPath $DependencyCache).Path }

# Import the VS x64 toolchain only for this invocation. CMake and Ninja can
# come from the Visual Studio C++ CMake tools component.
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (!(Test-Path -LiteralPath $vswhere)) { throw 'Install Visual Studio with Desktop development with C++.' }
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'No x64 MSVC installation found.' }
$setup = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$original = @{}
function Invoke-EditorCMake([string[]]$Arguments) {
    # Windows PowerShell 5 treats CMake warnings on stderr as ErrorRecords.
    # Let the process finish and check its actual exit code.
    $ErrorActionPreference = 'Continue'
    & cmake.exe @Arguments 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE) { throw "CMake exited with $LASTEXITCODE. See $log" }
}
Push-Location -LiteralPath $root
try {
    $vars = & $env:ComSpec /d /c ('call "{0}" >nul && set' -f $setup)
    if ($LASTEXITCODE) { throw 'MSVC initialization failed.' }
    foreach ($line in $vars) {
        if ($line -match '^([^=]+)=(.*)$') {
            $name = $Matches[1]
            if (!$original.ContainsKey($name)) { $original[$name] = [Environment]::GetEnvironmentVariable($name) }
            [Environment]::SetEnvironmentVariable($name, $Matches[2])
        }
    }
    foreach ($tool in 'cmake.exe','ninja.exe','cl.exe','dxc.exe') {
        (Get-Command $tool -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source |
            Tee-Object -FilePath $log -Append
    }
    $options = @('--preset','release','-B',$build,'-DVOXEL_ENABLE_CUDA=OFF','-DENABLE_PROFILING=ON')
    if ($DependencyCache) {
        foreach ($dep in 'agilitysdk','cgltf','d3d12memoryallocator','entt','googletest','imgui','imguizmo',
                          'joltphysics','json','spdlog','stb','winpixeventruntime') {
            $source = Join-Path $DependencyCache $dep
            if (!(Test-Path -LiteralPath $source -PathType Container)) { throw "Missing dependency $source" }
            $options += "-DFETCHCONTENT_SOURCE_DIR_$($dep.ToUpperInvariant())=$source"
        }
    }
    $targets = @('--build',$build,'--target','EditorApp','--parallel',"$Jobs")
    if ($Clean) { $targets += '--clean-first' }
    Invoke-EditorCMake $options
    Invoke-EditorCMake $targets
    if ($Package) { & (Join-Path $PSScriptRoot 'package_editor.ps1') }
} finally {
    foreach ($key in $original.Keys) { [Environment]::SetEnvironmentVariable($key,$original[$key]) }
    Pop-Location
}
