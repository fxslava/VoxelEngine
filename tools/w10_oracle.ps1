# Run inside an existing ISOLITH slot build lock. Output stays in this checkout.
#requires -Version 7.3
param([string]$ZoneSource='src',[string]$PoolSource='src')
$ErrorActionPreference='Stop'
$vs=& "${env:ProgramFiles(x86)}/Microsoft Visual Studio/Installer/vswhere.exe" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
Import-Module "$vs/Common7/Tools/Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
$PSNativeCommandUseErrorActionPreference=$true
New-Item -ItemType Directory -Force out/w10-oracle | Out-Null
cl.exe /nologo /std:c++17 /EHsc /O2 /W4 /WX /Isrc "/I$ZoneSource" "/I$PoolSource" /Foout/w10-oracle/ /Feout/w10-oracle/oracle.exe tests/w10_oracle.cpp
./out/w10-oracle/oracle.exe
