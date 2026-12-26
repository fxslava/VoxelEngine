# Run from the checkout root. An existing FetchContent source cache is optional.
param([ValidateSet("dx","cu")][string[]]$Modes=@("dx","cu"),[int]$Jobs=8,[string]$DependencyCache)
$ErrorActionPreference='Stop'
$root=(Get-Location).Path
$out="$root/out"
[void](New-Item $out -ItemType Directory -Force)
function Invoke-Build([string]$Mode) {
    $build="out/w4-$Mode"
    $flag=if ($Mode -eq 'dx') {'OFF'} else {'ON'}
    if (!(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        $locator=Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio/Installer/vswhere.exe'
        $vs=& $locator -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        $setup=Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
        foreach ($line in (& $env:ComSpec /d /c ('call "{0}" >nul && set' -f $setup))) {
            if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1],$Matches[2]) }
        }
    }
    $deps=@()
    if ($DependencyCache) {
        $deps=@(Get-ChildItem -LiteralPath $DependencyCache -Directory -Filter '*-src' | ForEach-Object {
            "-DFETCHCONTENT_SOURCE_DIR_$($_.Name.Replace('-src','').ToUpperInvariant())=$($_.FullName.Replace('\','/'))"
        })
    }
    cmake --preset release -B $build "-DVOXEL_ENABLE_CUDA=$flag" @deps *> "$out/configure-$Mode.log"
    if ($LASTEXITCODE) { throw "CMake configure failed" }
    $targets=if ($Mode -eq 'dx') {'VoxelRelease'} else {'EditorApp','CudaAlgoTests','deploy_ptx_CudaAlgoTests','deploy_hlsl_CudaAlgoTests'}
    cmake --build $build --parallel $Jobs --target $targets *> "$out/build-$Mode.log"
    if ($LASTEXITCODE) { throw "Build failed" }
    $cache=Get-Content "$build/CMakeCache.txt"
    if ($cache -notcontains "VOXEL_ENABLE_CUDA:STRING=$flag" -or $cache -notcontains 'CMAKE_BUILD_TYPE:STRING=Release' -or
        $cache -notcontains ('CMAKE_HOME_DIRECTORY:INTERNAL=' + $root.Replace('\','/')) -or
        !(Test-Path "$build/src/editor/EditorApp.exe")) { throw "Wrong build tree" }
    Copy-Item "$build/CMakeCache.txt" "$out/cache-$Mode.txt"
}
foreach ($mode in $Modes) {Invoke-Build $mode}
